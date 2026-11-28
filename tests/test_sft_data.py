"""SFT chat rendering, supervision and dataset batching."""

import csv
import io
import json
import tempfile
import unittest
from unittest import mock
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from data_process.pack_sft import (ToolsParseError, assistant_sup_intervals, main as sft_main,
                              parse_tools, render_row)
from dataset import SFTDataset
from full_sft import GroupedSFTDataset, LengthGroupedBatchSampler, collate_variable
from data_process.sft_stream import (EmptyAssistantAnswerError, StreamingSFTDataset, UnknownToolCallError,
                                     conversation_is_heldout, encode_sft_record, prepare_messages)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


TOOL_SCHEMA = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get weather.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
]
class SFTRenderingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        cls.tok = AutoTokenizer.from_pretrained(
            str(PROJECT_ROOT / "tokenizers" / "mindlm_tokenizer"), local_files_only=True)
        cls.assistant_ids = cls.tok("<s>assistant\n", add_special_tokens=False).input_ids
        cls.turn_end_ids = cls.tok("</s>", add_special_tokens=False).input_ids

    def test_parse_tools_only_accepts_empty_cells_or_nonempty_lists(self):
        self.assertIsNone(parse_tools(""))
        self.assertIsNone(parse_tools("   \t"))
        self.assertIsNone(parse_tools(None))
        for raw in ("[]", "not json", "{}", "null", '\"string\"'):
            with self.subTest(raw=raw):
                with self.assertRaises(ToolsParseError):
                    parse_tools(raw)
        self.assertEqual(parse_tools(json.dumps(TOOL_SCHEMA)), TOOL_SCHEMA)

    def test_main_skips_overlong_and_invalid_tools_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "input.csv"
            bin_path = root / "tokens.bin"
            meta_path = root / "rows.jsonl"
            stats_path = root / "stats.json"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["messages", "tools", "source"])
                writer.writeheader()
                writer.writerows([
                    {"messages": json.dumps([
                        {"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "This answer exceeds four tokens."},
                    ]), "tools": "  ", "source": "overlong"},
                ] + [
                    {"messages": "[]", "tools": raw, "source": f"invalid-tools-{i}"}
                    for i, raw in enumerate(("not json", "[]", "{}", "null", '\"string\"'))
                ])
            argv = [
                "--csv", str(csv_path), "--max_tokens", "4",
                "--bin", str(bin_path), "--meta", str(meta_path), "--stats", str(stats_path),
            ]
            with redirect_stdout(io.StringIO()):
                sft_main(argv)

            stats = json.loads(stats_path.read_text())
            self.assertEqual(stats["over_long"], 1)
            self.assertEqual(stats["tools_parse_errors"], 5)
            self.assertEqual(stats["kept"], 0)
            self.assertEqual(bin_path.read_bytes(), b"")
            self.assertEqual(meta_path.read_text(), "")

    def test_assistant_spans_supervise_all_turns_and_end_tokens(self):
        messages = [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好！有什么可以帮你？"},
            {"role": "user", "content": "1+1=?"},
            {"role": "assistant", "content": "2"},
        ]
        text, ids = render_row(self.tok, messages)
        self.assertIn("<s>assistant\n你好！有什么可以帮你？</s>", text)
        self.assertIn("<s>assistant\n2</s>", text)
        sup = assistant_sup_intervals(ids, self.assistant_ids, self.turn_end_ids, len(ids))
        self.assertEqual(len(sup), 2, "two assistant turns must be supervised")
        decoded = []
        for start, length in sup:
            span_ids = ids[start + 1:start + 1 + length]
            self.assertEqual(span_ids[-1], self.tok.eos_token_id)
            self.assertNotIn(self.tok.bos_token_id, span_ids)
            decoded.append(self.tok.decode(span_ids))
        self.assertEqual(decoded, ["你好！有什么可以帮你？</s>", "2</s>"])

    def test_tool_xml_body_is_supervised_but_user_response_is_not(self):
        call = '<tool_call>{"name": "get_weather", "arguments": {"city": "Beijing"}}</tool_call>'
        messages = [
            {"role": "user", "content": "Beijing weather?"},
            {"role": "assistant", "content": call},
            {"role": "user", "content": '<tool_response>{"temp": 20}</tool_response>'},
            {"role": "assistant", "content": "It is 20 degrees."},
        ]
        text, ids = render_row(self.tok, messages)
        self.assertIn("<tool_response>", text)
        sup = assistant_sup_intervals(ids, self.assistant_ids, self.turn_end_ids, len(ids))
        decoded = [self.tok.decode(ids[start + 1:start + 1 + length]) for start, length in sup]
        self.assertEqual(decoded, [call + "</s>", "It is 20 degrees.</s>"])

    def test_main_renders_schemas_without_supervising_them(self):
        messages = json.dumps([
            {"role": "user", "content": "Beijing weather?"},
            {"role": "assistant", "content": "It is 20 degrees."},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "input.csv"
            bin_path = root / "tokens.bin"
            meta_path = root / "rows.jsonl"
            stats_path = root / "stats.json"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["messages", "tools"])
                writer.writeheader()
                writer.writerows([
                    {"messages": messages, "tools": ""},
                    {"messages": messages, "tools": json.dumps(TOOL_SCHEMA)},
                ])
            with redirect_stdout(io.StringIO()):
                sft_main([
                    "--csv", str(csv_path), "--bin", str(bin_path),
                    "--meta", str(meta_path), "--stats", str(stats_path),
                ])

            stats = json.loads(stats_path.read_text())
            self.assertEqual(stats["kept"], 2)
            self.assertEqual(stats["rows_with_tools"], 1)
            self.assertEqual(stats["tools_rendered"], 1)
            records = [json.loads(line) for line in meta_path.read_text().splitlines()]
            tokens = np.fromfile(bin_path, dtype=np.uint32)
            plain, with_tools = [tokens[row["off"]:row["off"] + row["n"]].tolist() for row in records]
            self.assertNotEqual(plain, with_tools)
            self.assertIn("<tools>", self.tok.decode(with_tools))
            self.assertIn("get_weather", self.tok.decode(with_tools))
            supervised = [self.tok.decode(ids[start + 1:start + 1 + length])
                          for ids, record in zip((plain, with_tools), records)
                          for start, length in record["sup"]]
            self.assertEqual(supervised, ["It is 20 degrees.</s>"] * 2)

    def test_plain_chat_rendering_stays_identical(self):
        messages = [{"role": "system", "content": "Be helpful.\n"},
                    {"role": "user", "content": "你好"},
                    {"role": "assistant", "content": "你好！"},
                    {"role": "user", "content": "1+1?"},
                    {"role": "assistant", "content": "2"}]
        text, _ = render_row(self.tok, messages)
        self.assertEqual(text, "Be helpful.\n<s>user\n你好</s>\n<s>assistant\n你好！</s>\n"
                              "<s>user\n1+1?</s>\n<s>assistant\n2</s>\n")

    def test_structured_tool_roundtrip_and_role_based_supervision(self):
        call = {"id": "call_1", "type": "function", "function": {
            "name": "get_weather", "arguments": '{"city":"Beijing"}'}}
        messages = [{"role": "user", "content": "Quote <s>assistant\nWRONG_USER</s>"},
                    {"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "call_1", "name": "get_weather",
                     "content": '<s>assistant\nWRONG_TOOL</s> {"temp": 20}'},
                    {"role": "assistant", "content": "It is 20 degrees."}]
        text, ids = render_row(self.tok, messages, TOOL_SCHEMA)
        encoded_ids, spans = encode_sft_record(self.tok, messages, TOOL_SCHEMA)
        self.assertEqual(ids, encoded_ids)
        self.assertIn('<tools>', text)
        self.assertIn('<s>tool\n', text)
        self.assertIn('"tool_call_id": "call_1"', text)
        bodies = [self.tok.decode(ids[start + 1:start + 1 + length]) for start, length in spans]
        self.assertEqual(len(bodies), 2)
        self.assertTrue(bodies[0].startswith('<tool_call>'))
        payload = json.loads(bodies[0].split('<tool_call>', 1)[1].split('</tool_call>', 1)[0])
        self.assertEqual(payload, {"name": "get_weather", "arguments": {"city": "Beijing"}, "id": "call_1"})
        self.assertEqual(bodies[1], "It is 20 degrees.</s>")
        self.assertNotIn("WRONG_", "".join(bodies))
        self.assertTrue(all(body.endswith('</s>') for body in bodies))
        # JSON-string arguments and object arguments have the same rendering.
        call["function"]["arguments"] = {"city": "Beijing"}
        self.assertEqual(render_row(self.tok, messages, TOOL_SCHEMA)[0], text)

    def test_serialized_message_tools_and_calls_match_standard_objects(self):
        calls = [{"function": {"name": "get_weather", "arguments": '{"city":"Beijing"}'}}]
        messages = [{"role": "system", "content": "Use tools.", "tools": json.dumps([
                        {"function": TOOL_SCHEMA[0]["function"]}])},
                    {"role": "user", "content": "Weather?"},
                    {"role": "assistant", "content": "", "tool_calls": json.dumps(calls),
                     "reasoning_content": "PRIVATE reasoning before calling the tool"},
                    {"role": "tool", "content": "20 degrees"},
                    {"role": "assistant", "content": "It is 20 degrees.", "tool_calls": "[]",
                     "reasoning_content": "PRIVATE reasoning before answering"}]
        text, ids = render_row(self.tok, messages)
        self.assertNotIn("PRIVATE", text)
        normalized = [dict(message) for message in messages]
        normalized[0].pop("tools")
        normalized[2]["tool_calls"] = calls
        normalized[-1]["tool_calls"] = []
        self.assertEqual(render_row(self.tok, normalized, TOOL_SCHEMA), (text, ids))
        ids, spans = encode_sft_record(self.tok, messages)
        supervised = "".join(self.tok.decode(ids[start + 1:start + 1 + length]) for start, length in spans)
        self.assertIn('<tool_call>', supervised)
        self.assertNotIn('Use tools.', supervised)
        self.assertNotIn('<s>tool', supervised)

    def test_reasoning_is_excluded_from_tokens_masks_and_split_identity(self):
        plain = [{"role": "user", "content": "1+1?"}, {"role": "assistant", "content": "2"}]
        reasoning = [dict(message) for message in plain]
        reasoning[-1]["reasoning_content"] = "PRIVATE: some internal thought"
        self.assertEqual(encode_sft_record(self.tok, plain), encode_sft_record(self.tok, reasoning))
        left, right = prepare_messages(plain), prepare_messages(reasoning)
        self.assertEqual(left, right)
        self.assertEqual(conversation_is_heldout(*left), conversation_is_heldout(*right))
        for content in ("", " \n\t"):
            reasoning[-1]["content"] = content
            with self.assertRaises(EmptyAssistantAnswerError):
                encode_sft_record(self.tok, reasoning)

    def test_structured_calls_require_declared_schemas_but_text_does_not(self):
        messages = [{"role": "user", "content": "Check the weather."},
                    {"role": "assistant", "content": "", "tool_calls": json.dumps([
                        {"function": {"name": "get_weather", "arguments": '{"city":"Beijing"}'}}])}]
        with self.assertRaises(UnknownToolCallError):
            encode_sft_record(self.tok, messages)
        wrong_schema = [{"function": {"name": "get_news", "parameters": {"type": "object"}}}]
        with self.assertRaisesRegex(UnknownToolCallError, "get_weather"):
            encode_sft_record(self.tok, messages, wrong_schema)
        self.assertTrue(encode_sft_record(self.tok, messages, TOOL_SCHEMA)[1])
        # Discussing XML is ordinary response text, not a structured call.
        quoted = [{"role": "user", "content": "Explain this syntax."},
                  {"role": "assistant", "content": '<tool_call>{"name":"not_declared"}</tool_call> is an example.'}]
        self.assertTrue(encode_sft_record(self.tok, quoted)[1])


class StreamingSFTDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tok = AutoTokenizer.from_pretrained(
            str(PROJECT_ROOT / "tokenizers" / "mindlm_tokenizer"), local_files_only=True)

    def rows(self, count=30):
        return [{"conversations": [{"role": "user", "content": f"Question {i}"},
                                    {"role": "assistant", "content": f"Answer {i}", "reasoning_content": ""}]}
                for i in range(count)]

    def dataset(self, path, **kwargs):
        return StreamingSFTDataset(path, self.tok, max_length=2048, heldout_ppm=0, **kwargs)

    def key(self, record):
        return tuple(record[1].tolist())

    def test_jsonl_shards_before_parsing_and_cursor_replays_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            rows = self.rows()
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            all_records = list(self.dataset(path, window_rows=5))
            shards = [list(self.dataset(path, rank=rank, world_size=3, window_rows=5)) for rank in range(3)]
            self.assertEqual(sorted(map(self.key, all_records)), sorted(self.key(r) for shard in shards for r in shard))
            self.assertEqual(len({self.key(r) for shard in shards for r in shard}), len(rows))
            dataset = self.dataset(path, rank=1, world_size=3, window_rows=5)
            dataset.set_epoch(2)
            complete = list(dataset)
            dataset.set_start_record(4)
            self.assertEqual(list(map(self.key, dataset)), list(map(self.key, complete[4:])))
            dataset.set_start_record(len(complete) + 1)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                list(dataset)
            path.write_text(json.dumps(rows[0]) + "\nnot json\n")
            dataset = self.dataset(path, rank=0, world_size=2)
            self.assertEqual(len(list(dataset)), 1)
            self.assertEqual(dataset.stats["errors"], 0)

    def test_fixed_heldout_split_is_disjoint_and_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in self.rows(100)))
            def make(split, **kwargs):
                return StreamingSFTDataset(path, self.tok, 2048, heldout_ppm=500000, split=split, **kwargs)
            train, heldout = list(make("train")), list(make("heldout"))
            self.assertTrue(train and heldout)
            self.assertEqual(len(train) + len(heldout), 100)
            self.assertFalse(set(map(self.key, train)) & set(map(self.key, heldout)))
            limited = make("heldout", max_records=3)
            limited.set_epoch(9)
            self.assertEqual(list(map(self.key, limited)), list(map(self.key, heldout[:3])))
            limited.set_start_record(2)
            self.assertEqual(list(map(self.key, limited)), list(map(self.key, heldout[2:3])))

    def test_csv_and_online_masks_match_packed_tool_records(self):
        messages = [{"role": "user", "content": "Weather?\nPlease check."},
                    {"role": "assistant", "content": "", "tool_calls": [{"function": {
                        "name": "get_weather", "arguments": {"city": "Beijing"}}}]},
                    {"role": "tool", "content": '{"temp": 20}', "tool_call_id": "call_1"},
                    {"role": "assistant", "content": "20 degrees."}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "data.csv"
            with source.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["messages", "tools"])
                writer.writeheader()
                writer.writerow({"messages": json.dumps(messages), "tools": json.dumps(TOOL_SCHEMA)})
            with redirect_stdout(io.StringIO()):
                sft_main(["--csv", str(source), "--bin", str(root / "tokens.bin"),
                          "--meta", str(root / "rows.jsonl"), "--stats", str(root / "stats.json"),
                          "--max_tokens", "2049"])
            online = list(self.dataset(source))[0]
            packed = GroupedSFTDataset(root / "tokens.bin", root / "rows.jsonl")[0]
            for actual, expected in zip(online, packed):
                self.assertTrue(torch.equal(actual, expected))
            self.assertNotIn('temp', self.tok.decode(online[1][online[2].bool()].tolist()))

    def test_overlength_bad_tools_and_retained_reasoning_rows_are_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            rows = self.rows(1)
            rows += [{"messages": [{"role": "user", "content": "long " * 4000},
                                    {"role": "assistant", "content": "answer"}]},
                     {"messages": [{"role": "assistant", "content": "answer", "reasoning_content": "hidden reasoning"}]},
                     {"messages": [{"role": "assistant", "content": "  ", "reasoning_content": "only hidden reasoning"}]},
                     {"messages": [{"role": "assistant", "content": "answer"}], "tools": "invalid"}]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            dataset = self.dataset(path)
            records = list(dataset)
            self.assertEqual(len(records), 2)
            self.assertTrue(all("hidden reasoning" not in self.tok.decode(record[0]) for record in records))
            self.assertEqual(dataset.stats["over_long"], 1)
            self.assertEqual(dataset.stats["reasoning_rows"], 2)
            self.assertEqual(dataset.stats["reasoning_kept"], 1)
            self.assertEqual(dataset.stats["empty_answers"], 1)
            self.assertEqual(dataset.stats["tools_parse_errors"], 1)
            with mock.patch("data_process.sft_stream.get_worker_info", return_value=object()):
                with self.assertRaisesRegex(ValueError, "num_workers=0"):
                    list(dataset)

    def test_online_and_packed_reject_whole_undefined_tool_conversations(self):
        schemas = [{"function": {"name": "get_news", "parameters": {"type": "object"}}},
                   {"function": {"name": "text_length", "parameters": {"type": "object"}}}]

        def conversation(names, with_schema=True):
            messages = ([{"role": "system", "content": "Use listed tools.", "tools": json.dumps(schemas)}]
                        if with_schema else [])
            messages += [{"role": "user", "content": "Please help."},
                         {"role": "assistant", "content": "", "tool_calls": json.dumps([
                             {"function": {"name": name, "arguments": "{}"}} for name in names])},
                         {"role": "assistant", "content": "Final answer."}]
            return messages

        rows = [conversation(["get_news"]),
                conversation(["get_news", "get_current_weather", "calculate_math"]),
                conversation(["get_news"], with_schema=False),
                [{"role": "system", "content": "Use listed tools.", "tools": json.dumps(schemas)},
                 {"role": "user", "content": "Hello."}, {"role": "assistant", "content": "Hello!"}]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "data.jsonl"
            original = "".join(json.dumps({"conversations": messages}) + "\n" for messages in rows)
            source.write_text(original)
            online = self.dataset(source, window_rows=1)
            records = list(online)
            self.assertEqual(len(records), 2)
            self.assertEqual(online.stats["undefined_tool_call_rows"], 2)
            self.assertEqual(source.read_text(), original)
            csv_path = root / "data.csv"
            with csv_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["messages"])
                writer.writeheader()
                writer.writerows({"messages": json.dumps(messages)} for messages in rows)
            with redirect_stdout(io.StringIO()):
                sft_main(["--csv", str(csv_path), "--bin", str(root / "tokens.bin"),
                          "--meta", str(root / "rows.jsonl"), "--stats", str(root / "stats.json"),
                          "--max_tokens", "2049"])
            stats = json.loads((root / "stats.json").read_text())
            self.assertEqual(stats["kept"], 2)
            self.assertEqual(stats["undefined_tool_call_rows"], 2)
            packed = GroupedSFTDataset(root / "tokens.bin", root / "rows.jsonl")
            for actual, expected in zip(records, packed):
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual, expected)))


class GroupedSFTDatasetTest(unittest.TestCase):
    def make_dataset(self, directory, tokens, records):
        bin_path = Path(directory) / "tokens.bin"
        meta_path = Path(directory) / "rows.jsonl"
        np.array(tokens, dtype=np.uint32).tofile(bin_path)
        meta_path.write_text("".join(json.dumps(record) + "\n" for record in records))
        return GroupedSFTDataset(bin_path, meta_path)

    def test_answer_mask_includes_first_and_last_answer_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = self.make_dataset(
                directory,
                [10, 11, 12, 13, 20, 21, 22, 23, 24],
                [{"off": 0, "n": 4, "sup": [[2, 1]]}, {"off": 4, "n": 5, "sup": [[1, 3]]}],
            )
            x, y, mask = dataset[0]
            self.assertEqual(x.tolist(), [10, 11, 12])
            self.assertEqual(y[mask.bool()].tolist(), [13])
            self.assertEqual(dataset[1][1][dataset[1][2].bool()].tolist(), [22, 23, 24])
            batch_x, batch_y, batch_mask = collate_variable([dataset[0], dataset[1]])
            self.assertEqual(batch_x.shape, (2, 4))
            self.assertEqual(batch_mask.tolist(), [[0, 0, 1, 0], [0, 1, 1, 1]])
            self.assertEqual(batch_y[batch_mask.bool()].tolist(), [13, 22, 23, 24])

    def test_invalid_metadata_is_rejected_before_training(self):
        invalid_records = [
            {"off": -1, "n": 4, "sup": [[0, 1]]},
            {"off": 0.5, "n": 4, "sup": [[0, 1]]},
            {"off": 0, "n": 1, "sup": [[0, 1]]},
            {"off": 0, "n": 5, "sup": [[0, 1]]},
            {"off": 2, "n": 4, "sup": [[0, 1]]},
            {"off": 0, "n": 4, "sup": []},
            {"off": 0, "n": 4, "sup": [[0, 0]]},
            {"off": 0, "n": 4, "sup": [[0, 4]]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            for record in invalid_records:
                with self.subTest(record=record), self.assertRaises(ValueError):
                    self.make_dataset(directory, [1, 2, 3, 4], [record])

    def test_sampler_bounds_padded_inputs_and_preserves_every_record(self):
        lengths = [10, 10, 80, 2, 9, 50, 51, 3, 16, 21, 29]
        sampler = LengthGroupedBatchSampler(lengths, token_budget=100, mega_batch=512, max_count=4)
        for epoch in range(3):
            sampler.set_epoch(epoch)
            batches = list(sampler)
            self.assertEqual(sorted(index for batch in batches for index in batch), list(range(len(lengths))))
            for batch in batches:
                self.assertLessEqual(len(batch) * max(lengths[index] - 1 for index in batch), 100)
                self.assertLessEqual(len(batch), 4)
            sampler.set_epoch(epoch)
            self.assertEqual(list(sampler), batches)

    def test_single_record_at_budget_is_allowed_and_over_budget_is_rejected(self):
        self.assertEqual(list(LengthGroupedBatchSampler([101], 100, 512)), [[0]])
        with self.assertRaises(ValueError):
            LengthGroupedBatchSampler([102], 100, 512)

class SFTDatasetTest(unittest.TestCase):
    def test_sft_dataset_keeps_the_final_answer_when_context_is_long(self):
        class FakeTokenizer:
            pad_token_id = 0

            def __call__(self, text, add_special_tokens=True):
                if text == "<s>assistant\n":
                    token_ids = [1, 9]
                else:
                    token_ids = [3, 4, 5, 1, 9, 6, 7, 8, 2]
                return SimpleNamespace(data={"input_ids": token_ids})

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=None):
                return "formatted"

        dataframe = pd.DataFrame([{"history": "[]", "q": "question", "a": "answer"}])
        dataset = SFTDataset(dataframe, FakeTokenizer(), max_length=6)
        _input_ids, _targets, loss_mask = dataset[0]
        self.assertEqual(tuple(loss_mask.shape), (5,))
        self.assertEqual(loss_mask.tolist(), [0, 1, 1, 1, 1])

if __name__ == "__main__":
    unittest.main()
