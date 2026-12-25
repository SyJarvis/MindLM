"""Online SFT records and shared MindLM chat supervision."""

import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import random
import threading

import torch
from torch.utils.data import IterableDataset, get_worker_info


RENDERER_VERSION = 4
REASONING_POLICY = "final_answer_and_tool_calls_only"
ASSISTANT_HEADER = "<s>assistant\n"
TURN_END = "</s>"

# Transformers' Jinja AssistantTracker stores per-render state on the shared
# compiled template's environment, so concurrent apply_chat_template calls from
# the prefetch thread pool race and raise "AssistantTracker should not be
# reused before closed". Serialize the template render while keeping tokenizer
# encoding concurrent (the Rust tokenizer releases the GIL).
_CHAT_TEMPLATE_LOCK = threading.Lock()


class ToolsParseError(ValueError):
    """A tools value is not a non-empty OpenAI function-schema list."""


class EmptyAssistantAnswerError(ValueError):
    """Removing reasoning left neither an assistant answer nor a tool call."""


class UnknownToolCallError(ValueError):
    """A structured call references a function absent from this conversation's schemas."""


def parse_tools(raw):
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    try:
        tools = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError) as exc:
        raise ToolsParseError("tools must be valid JSON") from exc
    if not isinstance(tools, list) or not tools:
        raise ToolsParseError("tools must be a non-empty list")
    normalized = []
    for tool in tools:
        if (not isinstance(tool, dict) or tool.get("type", "function") != "function"
                or not isinstance(tool.get("function"), dict)
                or not isinstance(tool["function"].get("name"), str)
                or not tool["function"]["name"]):
            raise ToolsParseError("tools must contain named OpenAI function schemas")
        normalized.append({"type": "function", **tool})
    return normalized


def normalize_messages(messages):
    if isinstance(messages, str):
        messages = json.loads(messages)
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages/conversations must be a non-empty list")
    normalized = []
    for index, original in enumerate(messages):
        if not isinstance(original, dict):
            raise ValueError("each message must be an object")
        message = dict(original)
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"unsupported message role: {role!r}")
        if role == "system" and index != 0:
            raise ValueError("system message must be first")
        # Train the final answer and tool calls, retaining the conversation.
        message.pop("reasoning_content", None)
        content = message.get("content")
        calls = message.get("tool_calls")
        if isinstance(calls, str):
            calls = json.loads(calls) if calls.strip() else []
            message["tool_calls"] = calls
        if calls is not None and not isinstance(calls, list):
            raise ValueError("tool_calls must be a list or serialized JSON list")
        if not calls:
            message.pop("tool_calls", None)
        if content is None and role == "assistant" and calls:
            content = ""
        if not isinstance(content, str):
            raise ValueError("message content must be a string")
        message["content"] = content
        if calls:
            if role != "assistant" or not isinstance(calls, list):
                raise ValueError("tool_calls must be an assistant list")
            normalized_calls = []
            for call in calls:
                if not isinstance(call, dict):
                    raise ValueError("tool call must be an object")
                if call.get("type", "function") != "function":
                    raise ValueError("only function tool calls are supported")
                function = call.get("function", call)
                if (not isinstance(function, dict) or not isinstance(function.get("name"), str)
                        or not function["name"]):
                    raise ValueError("tool call requires a function name")
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("tool call arguments must be a JSON object")
                normalized_call = {"function": {"name": function["name"], "arguments": arguments}}
                if call.get("id"):
                    normalized_call["id"] = call["id"]
                normalized_calls.append(normalized_call)
            message["tool_calls"] = normalized_calls
        normalized.append(message)
    return normalized


def prepare_messages(messages, tools=None):
    """Unify top-level tools and schemas stored in system messages."""
    messages = normalize_messages(messages)
    schemas = parse_tools(tools) or []
    for message in messages:
        embedded = message.pop("tools", None)
        if embedded is not None and embedded != "":
            if message["role"] != "system":
                raise ToolsParseError("message-level tools must belong to the system message")
            schemas.extend(parse_tools(embedded) or [])
    unique = {}
    for schema in schemas:
        name = schema["function"]["name"]
        if name in unique and unique[name] != schema:
            raise ToolsParseError(f"conflicting definitions for tool {name!r}")
        unique[name] = schema
    unknown = {call["function"]["name"] for message in messages
               for call in message.get("tool_calls", [])
               if call["function"]["name"] not in unique}
    if unknown:
        raise UnknownToolCallError(f"tool calls reference undeclared functions: {sorted(unknown)}")
    return messages, list(unique.values()) or None


def render_row(tokenizer, messages, tools=None):
    messages, tools = prepare_messages(messages, tools)
    text = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=False)
    return text, tokenizer(text, add_special_tokens=False).input_ids


@lru_cache(maxsize=4)
def supervision_chat_template(template):
    """Annotate the frozen Qwen3 template in memory without changing its text.

    Fail closed for unknown unannotated templates: role-boundary rewrites are
    specific to this reviewed template, never searches for answer text.
    """
    if "{% generation" in template or "{%- generation" in template:
        return template
    expected = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
    if hashlib.sha256(template.encode()).hexdigest() != expected:
        raise ValueError("unsupported SFT chat template without generation annotations")
    replacements = [
        ("{{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}",
         "{{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' }}{% generation %}{{- content.lstrip('\\n') }}{% endgeneration %}"),
        ("{{- '<|im_start|>' + message.role + '\\n' + content }}",
         "{{- '<|im_start|>' + message.role + '\\n' }}{% generation %}{{- content }}{% endgeneration %}"),
        ("{%- if message.tool_calls %}", "{% generation %}{%- if message.tool_calls %}"),
        ("{{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}",
         "{{- '<|im_end|>' }}{% endgeneration %}{{- '\\n' }}\n    {%- elif message.role == \"tool\" %}"),
    ]
    for old, new in replacements:
        if old not in template:
            raise ValueError("Qwen3 supervision annotation anchor missing")
        template = template.replace(old, new)
    return template


def encode_sft_record(tokenizer, messages, tools=None):
    """Return tokens and target-coordinate assistant spans from template roles.

    Generation spans come from the template, not a search for header text in
    content. User/tool text containing an assistant header stays unsupervised.
    """
    messages, tools = prepare_messages(messages, tools)
    if not any(message["role"] == "assistant" and (message["content"].strip() or message.get("tool_calls"))
               for message in messages):
        raise EmptyAssistantAnswerError("record contains no non-empty assistant answer or tool call")
    with _CHAT_TEMPLATE_LOCK:
        encoded = tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=True, add_generation_prompt=False,
            chat_template=supervision_chat_template(tokenizer.chat_template),
            return_dict=True, return_assistant_tokens_mask=True,
        )
    ids = encoded["input_ids"]
    mask = encoded["assistant_masks"][1:]
    spans = []
    for position, supervised in enumerate(mask):
        if supervised:
            if spans and spans[-1][0] + spans[-1][1] == position:
                spans[-1][1] += 1
            else:
                spans.append([position, 1])
    if not spans:
        raise ValueError("record contains no supervised assistant tokens")
    return ids, spans


def conversation_is_heldout(messages, tools, seed=1337, heldout_ppm=5000):
    """Assign normalized messages/tools independently of rank, epoch and reasoning."""
    content = json.dumps([seed, messages, tools], sort_keys=True, ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(content.encode()).digest()[:8], "big") % 1_000_000 < heldout_ppm


class StreamingSFTDataset(IterableDataset):
    """Shard source rows, tokenize online, and replay a deterministic cursor.

    JSONL accepts ``messages`` or ``conversations``. CSV accepts the same JSON
    columns; its shard index counts CSV records, including quoted newlines.
    Overlong conversations are dropped whole, retaining complete tool exchanges.
    """

    def __init__(self, data_path, tokenizer, max_length, rank=0, world_size=1,
                 seed=1337, window_rows=1024, split="train", heldout_ppm=5000,
                 max_records=None):
        super().__init__()
        if type(world_size) is not int or world_size < 1 or type(rank) is not int or not 0 <= rank < world_size:
            raise ValueError("rank must be within a positive world_size")
        if type(max_length) is not int or max_length < 1 or type(window_rows) is not int or window_rows < 1:
            raise ValueError("max_length and window_rows must be positive integers")
        if type(seed) is not int or type(heldout_ppm) is not int or not 0 <= heldout_ppm < 1_000_000:
            raise ValueError("seed must be integer and heldout_ppm in [0, 1000000)")
        if split not in {"train", "heldout"}:
            raise ValueError("split must be train or heldout")
        if max_records is not None and (type(max_records) is not int or max_records < 1):
            raise ValueError("max_records must be positive or None")
        self.corpus_path = Path(data_path)
        if not self.corpus_path.is_file():
            raise FileNotFoundError(self.corpus_path)
        if self.corpus_path.suffix not in {".csv", ".jsonl"}:
            raise ValueError("online SFT requires a .jsonl or .csv file")
        self.tokenizer, self.max_length = tokenizer, max_length
        self.rank, self.world_size = rank, world_size
        self.seed, self.window_rows = seed, window_rows
        self.split, self.heldout_ppm, self.max_records = split, heldout_ppm, max_records
        self.epoch = self.start_record = 0
        self.stats = {}

    def set_epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self.epoch = epoch

    def set_start_record(self, count):
        if type(count) is not int or count < 0:
            raise ValueError("start record must be a non-negative integer")
        self.start_record = count

    def _rows(self):
        with self.corpus_path.open(encoding="utf-8", newline="") as stream:
            if self.corpus_path.suffix == ".csv":
                rows = csv.DictReader(stream)
                if not {"messages", "conversations"}.intersection(rows.fieldnames or []):
                    raise ValueError("CSV requires messages or conversations column")
            else:
                rows = stream
            for index, raw in enumerate(rows):
                if index % self.world_size != self.rank:
                    continue
                self.stats["rows_read"] += 1
                try:
                    row = json.loads(raw) if isinstance(raw, str) else raw
                    if not isinstance(row, dict):
                        raise ValueError("source row must be an object")
                    source_messages = row.get("messages", row.get("conversations"))
                    if isinstance(source_messages, str):
                        source_messages = json.loads(source_messages)
                    messages, tools = prepare_messages(source_messages, row.get("tools"))
                    heldout = conversation_is_heldout(messages, tools, self.seed, self.heldout_ppm)
                    if heldout != (self.split == "heldout"):
                        continue
                    tool_row = bool(tools or any(m["role"] == "tool" or m.get("tool_calls") for m in messages))
                    categories = ["tool" if tool_row else "plain"]
                    if any(m.get("reasoning_content") not in (None, "") for m in source_messages):
                        categories.append("reasoning")
                    for category in categories:
                        self.stats[f"{category}_rows"] += 1
                    ids, spans = encode_sft_record(self.tokenizer, messages, tools)
                except ToolsParseError:
                    self.stats["tools_parse_errors"] += 1
                    continue
                except EmptyAssistantAnswerError:
                    self.stats["empty_answers"] += 1
                    continue
                except UnknownToolCallError:
                    self.stats["undefined_tool_call_rows"] += 1
                    continue
                except (ValueError, TypeError, KeyError):
                    self.stats["errors"] += 1
                    continue
                if len(ids) > self.max_length + 1:
                    self.stats["over_long"] += 1
                    for category in categories:
                        self.stats[f"{category}_over_long"] += 1
                    continue
                mask = torch.zeros(len(ids) - 1, dtype=torch.uint8)
                for start, length in spans:
                    mask[start:start + length] = 1
                self.stats["records"] += 1
                for category in categories:
                    self.stats[f"{category}_kept"] += 1
                yield torch.tensor(ids[:-1], dtype=torch.int64), torch.tensor(ids[1:], dtype=torch.int64), mask

    def __iter__(self):
        if get_worker_info() is not None:
            raise ValueError("StreamingSFTDataset requires num_workers=0")
        keys = ["rows_read", "errors", "tools_parse_errors", "empty_answers", "undefined_tool_call_rows", "over_long", "records"]
        keys += [f"{category}_{metric}" for category in ("plain", "tool", "reasoning")
                 for metric in ("rows", "kept", "over_long")]
        self.stats = dict.fromkeys(keys, 0)
        randomizer = random.Random(self.seed + self.epoch)
        window, seen = [], 0
        # Heldout selection is fixed and reads only as far as its record limit.
        window_size = self.window_rows if self.split == "train" else 1
        records = self._rows()
        try:
            exhausted = False
            while not exhausted:
                for _ in range(window_size):
                    record = next(records, None)
                    if record is None:
                        exhausted = True
                        break
                    window.append(record)
                if self.split == "train":
                    randomizer.shuffle(window)
                for record in window:
                    seen += 1
                    if seen > self.start_record:
                        yield record
                    if self.max_records is not None and seen >= self.max_records:
                        if seen < self.start_record:
                            raise ValueError("start record exceeds max_records")
                        return
                window.clear()
            if seen < self.start_record:
                raise ValueError(f"start record {self.start_record} exceeds {seen} available {self.split} records")
        finally:
            records.close()
