"""OpenAI 兼容的 MindLM 聊天接口。

提供以下端点：
  GET  /v1/models
  POST /v1/chat/completions   （支持 stream=true 的 SSE 流式输出）
  GET  /health

示例：
  python scripts/chat_api.py --port 8000
  curl http://127.0.0.1:8000/v1/chat/completions \\
    -H 'Content-Type: application/json' \\
    -d '{"model":"mindlm","messages":[{"role":"user","content":"你好"}]}'

说明：
  - 解码循环在本文件中实现（而不是调用模型自带的 generate），因为模型的
    generate 不支持 streamer，无法流式输出。
  - 支持 tools / function calling；工具由客户端执行。
"""

import argparse
import json
import queue
import re
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "runs" / "weights" / "mindlm-sft-lr1e5-epoch2-20261128-hf"
)
MAX_CONTEXT = 2048
DEFAULT_MAX_TOKENS = 512
VALID_ROLES = {"system", "user", "assistant", "tool"}
_END = object()


class ChatEngine:
    """加载一次模型，串行执行生成请求。"""

    def __init__(self, model_path, device, dtype):
        self.model_name = "mindlm-0.3b-sft"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True, dtype=dtype
        )
        self.model.to(device)
        self.model.eval()
        self.device = device
        self.eos_token_id = self.tokenizer.eos_token_id
        # 同一时间只允许一个生成任务占用模型
        self.lock = threading.Lock()

    def build_prompt_ids(self, messages, tools=None, tool_choice="auto"):
        if tools:
            instruction = (
                'When calling a tool, output <tool_call>{"name": "FUNCTION_NAME", '
                '"arguments": {}}</tool_call> with the actual JSON object arguments. '
                'Use only the supplied functions; do not invent argument values.'
            )
            if tool_choice == "none":
                instruction = "Do not call tools. Answer with ordinary text only."
            elif tool_choice == "required":
                instruction += " You must call at least one supplied function."
            elif isinstance(tool_choice, dict):
                instruction += " You must call only " + tool_choice["function"]["name"] + "."
            messages = [dict(m) for m in messages]
            if messages[0]["role"] == "system":
                messages[0]["content"] += "\n" + instruction
            else:
                messages.insert(0, {"role": "system", "content": instruction})
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            tools=tools if tool_choice != "none" else None
        )
        # 模板已经包含 <s> 等特殊 token，不再额外添加
        return self.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]

    def _next_token(self, logits, temperature, top_p):
        if temperature <= 0:
            return int(logits.argmax(dim=-1).item())
        probs = F.softmax(logits / temperature, dim=-1)
        if top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            # 保留累计概率首次超过 top_p 之前的所有 token（至少保留一个）
            remove = (cumulative - sorted_probs) > top_p
            sorted_probs = sorted_probs.masked_fill(remove, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            choice = torch.multinomial(sorted_probs, num_samples=1)
            return int(sorted_idx.gather(-1, choice).item())
        return int(torch.multinomial(probs, num_samples=1).item())

    def iter_tokens(self, input_ids, max_tokens, temperature, top_p):
        """逐个产出新生成的 token id（包含结束用的 eos）。调用方需持有 self.lock。"""
        generated = input_ids.to(self.device)
        past = None
        with torch.no_grad():
            for _ in range(max_tokens):
                if generated.shape[1] >= MAX_CONTEXT:
                    break
                model_input = generated[:, -1:] if past is not None else generated
                result = self.model(model_input, past_key_values=past, use_cache=True)
                past = result.past_key_values
                logits = result.logits[0, -1, :].float()
                token = self._next_token(logits, temperature, top_p)
                yield token
                if token == self.eos_token_id:
                    break
                next_tensor = torch.tensor([[token]], device=self.device)
                generated = torch.cat((generated, next_tensor), dim=1)

    def complete(self, messages, max_tokens, temperature, top_p, tools=None, tool_choice="auto"):
        input_ids = self.build_prompt_ids(messages, tools, tool_choice)
        with self.lock:
            new_ids = list(self.iter_tokens(input_ids, max_tokens, temperature, top_p))
        if new_ids and new_ids[-1] == self.eos_token_id:
            finish = "stop"
            new_ids = new_ids[:-1]
        else:
            finish = "length"
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return text, finish, input_ids.shape[1], len(new_ids)

    def stream(self, messages, max_tokens, temperature, top_p, tools=None, tool_choice="auto"):
        """后台线程生成，返回 (队列, 线程)。队列中依次是文本片段，最后是 _END 或异常对象。"""
        input_ids = self.build_prompt_ids(messages, tools, tool_choice)
        out = queue.Queue()

        def run():
            token_ids = []
            emitted = ""
            finish = "length"
            try:
                with self.lock:
                    for token in self.iter_tokens(input_ids, max_tokens, temperature, top_p):
                        if token == self.eos_token_id:
                            finish = "stop"
                            break
                        token_ids.append(token)
                        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
                        # 字符尚未完整（UTF-8 多字节）时先等待下一个 token
                        if text.endswith("�") or not text.startswith(emitted):
                            continue
                        piece = text[len(emitted):]
                        emitted = text
                        if piece:
                            out.put(piece)
                out.put((_END, finish))
            except Exception as exc:
                traceback.print_exc()
                out.put(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return out, thread


def valid_function_name(name):
    return isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) is not None


def parse_tool_output(text, tools, choice):
    """Convert native tags, rejecting malformed or disallowed calls atomically."""
    allowed = {tool["function"]["name"] for tool in tools}
    if isinstance(choice, dict):
        allowed = {choice["function"]["name"]}
    calls = []
    pieces = []
    cursor = 0
    for match in re.finditer(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL):
        pieces.append(text[cursor:match.start()])
        cursor = match.end()
        try:
            function = json.loads(match.group(1))
        except ValueError as exc:
            raise ValueError("model generated malformed tool call JSON") from exc
        if (not isinstance(function, dict) or not isinstance(function.get("name"), str)
                or function["name"] not in allowed
                or choice == "none" or not isinstance(function.get("arguments"), dict)):
            raise ValueError("model generated an invalid or disallowed tool call")
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": function["name"],
                                   "arguments": json.dumps(function["arguments"], ensure_ascii=False)}})
    pieces.append(text[cursor:])
    content = "".join(pieces)
    if "<tool_call" in content or "</tool_call" in content:
        raise ValueError("model generated incomplete or malformed tool call tags")
    if (choice == "required" or isinstance(choice, dict)) and not calls:
        raise ValueError("model did not generate the required tool call")
    message = {"role": "assistant", "content": (content.strip() or None) if calls else text}
    if calls:
        message["tool_calls"] = calls
    return message


def validate_request(body):
    """返回 (参数字典, 错误信息)。"""
    if not isinstance(body, dict):
        return None, "request body must be a JSON object"
    tools = body.get("tools", [])
    if tools is None:
        tools = []
    if not isinstance(tools, list):
        return None, "`tools` must be a list"
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            return None, "each tool must have type function"
        function = tool.get("function")
        if not isinstance(function, dict) or not valid_function_name(function.get("name")):
            return None, "each tool needs a valid function name"
        if function["name"] in names:
            return None, "tool function names must be unique"
        names.add(function["name"])
        if "description" in function and not isinstance(function["description"], str):
            return None, "function description must be a string"
        schema = function.get("parameters", {})
        if not isinstance(schema, dict) or schema.get("type", "object") != "object":
            return None, "function parameters must be an object schema"
        if not isinstance(schema.get("properties", {}), dict):
            return None, "function parameter properties must be an object"
        required = schema.get("required", [])
        if not isinstance(required, list) or any(not isinstance(key, str) for key in required):
            return None, "function parameter required must be a list of strings"
    choice = body.get("tool_choice", "auto" if tools else "none")
    if isinstance(choice, dict):
        if (choice.get("type") != "function" or not isinstance(choice.get("function"), dict)
                or not isinstance(choice["function"].get("name"), str)
                or choice["function"]["name"] not in names):
            return None, "named tool_choice must refer to a supplied function"
    elif not isinstance(choice, str) or choice not in {"auto", "none", "required"}:
        return None, "tool_choice must be auto, none, required, or a named function"
    if not tools and choice != "none":
        return None, "tool_choice requires tools"
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return None, "`messages` must be a non-empty list"
    pending = set()
    seen_ids = set()
    for m in messages:
        if (not isinstance(m, dict) or not isinstance(m.get("role"), str)
                or m["role"] not in VALID_ROLES):
            return None, "each message needs a role in system/user/assistant/tool"
        calls = m.get("tool_calls")
        if calls is not None and (m["role"] != "assistant" or not isinstance(calls, list) or not calls):
            return None, "tool_calls must be a non-empty list on an assistant message"
        if not isinstance(m.get("content"), str) and not (calls and m.get("content") is None):
            return None, "message content must be a string (or null for assistant tool_calls)"
        if pending and m["role"] != "tool":
            return None, "assistant tool_calls must be followed by their tool results"
        for call in calls or []:
            if not isinstance(call, dict) or call.get("type") != "function":
                return None, "assistant tool_calls must have type function"
            call_id = call.get("id")
            function = call.get("function")
            if not isinstance(call_id, str) or not call_id or call_id in seen_ids:
                return None, "tool call ids must be non-empty unique strings"
            if not isinstance(function, dict) or not valid_function_name(function.get("name")):
                return None, "tool call needs a valid function name"
            try:
                arguments = json.loads(function.get("arguments", ""))
            except (TypeError, ValueError):
                return None, "tool call arguments must be a JSON object string"
            if not isinstance(arguments, dict):
                return None, "tool call arguments must be a JSON object string"
            seen_ids.add(call_id)
            pending.add(call_id)
        if m["role"] == "tool":
            call_id = m.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in pending:
                return None, "tool_call_id must match a pending assistant tool call"
            pending.remove(call_id)
    if pending:
        return None, "missing tool results for assistant tool_calls"
    max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or DEFAULT_MAX_TOKENS
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        return None, "`max_tokens` must be a positive integer"
    try:
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
    except (TypeError, ValueError):
        return None, "`temperature` and `top_p` must be numbers"
    if temperature < 0 or not (0 < top_p <= 1):
        return None, "`temperature` must be >= 0 and `top_p` in (0, 1]"
    return {
        "tools": tools,
        "tool_choice": choice,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": bool(body.get("stream", False)),
    }, None


def make_handler(engine):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MindLMChatAPI/0.1"

        def log_message(self, fmt, *args):
            print("[%s] %s" % (self.log_date_time_string(), fmt % args), flush=True)

        def _send_json(self, status, payload):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status, message):
            self._send_json(status, {"error": {"message": message, "type": "invalid_request_error"}})

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": engine.model_name, "object": "model",
                              "created": 0, "owned_by": "local"}],
                })
            else:
                self._error(404, "not found")

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._error(404, "not found")
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self._error(400, "request body must be valid JSON")

            params, err = validate_request(body)
            if err:
                return self._error(400, err)

            prompt_len = engine.build_prompt_ids(params["messages"], params["tools"], params["tool_choice"]).shape[1]
            if prompt_len + params["max_tokens"] > MAX_CONTEXT:
                return self._error(
                    400,
                    f"prompt ({prompt_len} tokens) + max_tokens ({params['max_tokens']}) "
                    f"exceeds the {MAX_CONTEXT}-token context",
                )

            completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            if params["stream"]:
                self._stream_response(engine, params, completion_id, created)
                return
            try:
                text, finish, n_prompt, n_completion = engine.complete(
                    params["messages"], params["max_tokens"],
                    params["temperature"], params["top_p"], params["tools"], params["tool_choice"],
                )
                message = (parse_tool_output(text, params["tools"], params["tool_choice"])
                           if params["tools"] else {"role": "assistant", "content": text})
            except ValueError as exc:
                return self._send_json(502, {"error": {"message": str(exc), "type": "server_error"}})
            if message.get("tool_calls"):
                finish = "tool_calls"
            self._send_json(200, {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": engine.model_name,
                "choices": [{
                    "index": 0,
                    "message": message,
                    "finish_reason": finish,
                }],
                "usage": {
                    "prompt_tokens": n_prompt,
                    "completion_tokens": n_completion,
                    "total_tokens": n_prompt + n_completion,
                },
            })

        def _sse(self, payload):
            self.wfile.write(b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n")
            self.wfile.flush()

        def _stream_response(self, engine, params, completion_id, created):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def chunk(delta, finish=None):
                return {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": engine.model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }

            try:
                out, _ = engine.stream(
                    params["messages"], params["max_tokens"],
                    params["temperature"], params["top_p"], params["tools"], params["tool_choice"],
                )
                buffered = []
                self._sse(chunk({"role": "assistant"}))
                while True:
                    item = out.get()
                    if isinstance(item, tuple) and item[0] is _END:
                        finish = item[1]
                        if params["tools"]:
                            try:
                                message = parse_tool_output("".join(buffered), params["tools"], params["tool_choice"])
                            except ValueError as exc:
                                self._sse({"error": {"message": str(exc), "type": "server_error"}})
                                break
                            if message["content"]:
                                self._sse(chunk({"content": message["content"]}))
                            if message.get("tool_calls"):
                                self._sse(chunk({"tool_calls": [dict(call, index=i)
                                                              for i, call in enumerate(message["tool_calls"])]}))
                                finish = "tool_calls"
                        self._sse(chunk({}, finish))
                        break
                    if isinstance(item, Exception):
                        self._sse({"error": {"message": str(item) or type(item).__name__,
                                             "type": "server_error"}})
                        break
                    if params["tools"]:
                        buffered.append(item)
                    else:
                        self._sse(chunk({"content": item}))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                # 客户端中途断开：生成线程会继续跑完当前请求，不影响后续请求
                pass

    return Handler


def parse_args():
    p = argparse.ArgumentParser(description="OpenAI-compatible chat API for MindLM")
    p.add_argument("--model_path", default=str(DEFAULT_MODEL_PATH),
                   help="HF 格式模型目录（含 config.json 与 model.safetensors）")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    return p.parse_args()


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    args = parse_args()
    device = pick_device(args.device)
    dtype = getattr(torch, args.dtype)
    print(f"loading {args.model_path} on {device} ({args.dtype}) ...", flush=True)
    engine = ChatEngine(args.model_path, device, dtype)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"serving model '{engine.model_name}' at http://{args.host}:{args.port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
