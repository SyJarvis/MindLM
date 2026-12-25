"""Tool-calling protocol checks without model loading or tool execution."""

import http.client
import json
import queue
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from scripts import chat_api


TOOLS = [{"type": "function", "function": {
    "name": "get_current_time", "parameters": {
        "type": "object", "properties": {"timezone": {"type": "string"}},
        "required": ["timezone"],
    },
}}]
CALL = '<tool_call>{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}</tool_call>'


class FakeEngine:
    model_name = "mindlm-0.3b-sft"

    def __init__(self):
        self.text = CALL
        self.received = []
        self.streaming = False

    def build_prompt_ids(self, messages, tools=None, tool_choice="auto"):
        self.received.append((messages, tools, tool_choice))
        return SimpleNamespace(shape=(1, 20))

    def complete(self, messages, max_tokens, temperature, top_p, tools=None, tool_choice="auto"):
        self.build_prompt_ids(messages, tools, tool_choice)
        return self.text, "stop", 20, 10

    def stream(self, messages, max_tokens, temperature, top_p, tools=None, tool_choice="auto"):
        self.streaming = True
        self.build_prompt_ids(messages, tools, tool_choice)
        out = queue.Queue()
        for piece in (self.text[:5], self.text[5:]):
            out.put(piece)
        out.put((chat_api._END, "stop"))
        return out, None


class ChatAPITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = FakeEngine()
        handler = chat_api.make_handler(cls.engine)
        handler.log_message = lambda *args: None
        cls.server = chat_api.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.engine.text = CALL
        self.engine.received.clear()
        self.engine.streaming = False

    def request(self, **kwargs):
        body = {"model": "mindlm-0.3b-sft", "messages": [{"role": "user", "content": "现在几点？"}],
                "max_tokens": 100, **kwargs}
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        connection.request("POST", "/v1/chat/completions", json.dumps(body),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        raw = response.read().decode()
        status = response.status
        connection.close()
        if kwargs.get("stream") and status == 200:
            events = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
            self.assertEqual(events.pop(), "[DONE]")
            return status, [json.loads(event) for event in events]
        return status, json.loads(raw)

    def test_nonstream_tool_call_and_roundtrip_without_tools(self):
        status, result = self.request(tools=TOOLS)
        self.assertEqual(status, 200)
        self.assertEqual(result["model"], "mindlm-0.3b-sft")
        self.assertEqual(result["usage"]["total_tokens"], 30)
        choice = result["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        message = choice["message"]
        self.assertIsNone(message["content"])
        call = message["tool_calls"][0]
        self.assertTrue(call["id"].startswith("call_"))
        self.assertEqual(call["type"], "function")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"timezone": "Asia/Shanghai"})
        self.assertEqual(self.engine.received[-1][1], TOOLS)
        self.engine.text = "现在是十二点。"
        messages = [{"role": "user", "content": "现在几点？"}, message,
                    {"role": "tool", "tool_call_id": call["id"], "content": "12:00"}]
        status, result = self.request(messages=messages)
        self.assertEqual(status, 200)
        self.assertEqual(result["choices"][0]["message"]["content"], self.engine.text)
        self.assertEqual(self.engine.received[-1][0], messages)

    def test_tool_sse(self):
        status, events = self.request(tools=TOOLS, stream=True)
        self.assertEqual(status, 200)
        self.assertTrue(self.engine.streaming)
        deltas = [event["choices"][0]["delta"] for event in events]
        self.assertEqual(deltas[0], {"role": "assistant"})
        call = next(delta["tool_calls"][0] for delta in deltas if "tool_calls" in delta)
        self.assertEqual(call["index"], 0)
        self.assertEqual(call["type"], "function")
        self.assertTrue(call["id"])
        self.assertEqual(json.loads(call["function"]["arguments"]), {"timezone": "Asia/Shanghai"})
        self.assertFalse(any("content" in delta for delta in deltas))
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_plain_chat_stream_preserves_pieces(self):
        self.engine.text = "Hello world"
        status, events = self.request(stream=True)
        self.assertEqual(status, 200)
        pieces = [event["choices"][0]["delta"]["content"] for event in events
                  if "content" in event["choices"][0]["delta"]]
        self.assertEqual(pieces, ["Hello", " world"])
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")

    def test_auto_text_and_none(self):
        self.engine.text = "无需工具。"
        for choice in ("auto", "none"):
            with self.subTest(choice=choice):
                status, result = self.request(tools=TOOLS, tool_choice=choice)
                self.assertEqual(status, 200)
                self.assertNotIn("tool_calls", result["choices"][0]["message"])
                self.assertEqual(result["choices"][0]["finish_reason"], "stop")
        self.engine.text = CALL
        status, result = self.request(tools=TOOLS, tool_choice="none")
        self.assertEqual(status, 502)
        self.assertEqual(result["error"]["type"], "server_error")

    def test_required_and_named(self):
        named = {"type": "function", "function": {"name": "get_current_time"}}
        for choice in ("required", named):
            with self.subTest(choice=choice):
                status, result = self.request(tools=TOOLS, tool_choice=choice)
                self.assertEqual(status, 200)
                self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
                self.engine.text = "I cannot call it."
                status, result = self.request(tools=TOOLS, tool_choice=choice)
                self.assertEqual(status, 502)
                self.assertIn("required tool call", result["error"]["message"])
                self.engine.text = CALL

    def test_invalid_model_calls_are_not_exposed_as_calls(self):
        malformed = [CALL[:-3], '<tool_call>not JSON</tool_call>',
                     CALL.replace("get_current_time", "unknown"),
                     '<tool_call>{"name":"get_current_time","arguments":"bad"}</tool_call>',
                     '<tool_call>{"name":"get_current_time"}</tool_call>',
                     CALL + '<tool_call>bad</tool_call>',
                     '<tool_call>{"name":[],"arguments":{}}</tool_call>']
        for text in malformed:
            with self.subTest(text=text):
                self.engine.text = text
                status, result = self.request(tools=TOOLS)
                self.assertEqual(status, 502)
                self.assertNotIn("choices", result)
                status, events = self.request(tools=TOOLS, stream=True)
                self.assertEqual(status, 200)
                self.assertIn("error", events[-1])
                self.assertFalse(any("tool_calls" in event.get("choices", [{}])[0].get("delta", {})
                                     for event in events))

    def test_multiple_calls_and_content(self):
        self.engine.text = "Checking.\n" + CALL + "\n" + CALL
        status, result = self.request(tools=TOOLS)
        self.assertEqual(status, 200)
        message = result["choices"][0]["message"]
        self.assertEqual(message["content"], "Checking.")
        self.assertEqual(len(message["tool_calls"]), 2)
        self.assertNotEqual(message["tool_calls"][0]["id"], message["tool_calls"][1]["id"])

    def test_invalid_request_payloads(self):
        invalid = [
            {"messages": [{"role": [], "content": "x"}]},
            {"tools": {}}, {"tools": "bad"}, {"tools": [{"type": "web_search"}]},
            {"tools": TOOLS * 2},
            {"tools": [{"type": "function", "function": {"name": "bad name"}}]},
            {"tools": [{"type": "function", "function": {"name": "f", "parameters": []}}]},
            {"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": []}}},
            {"tool_choice": "required"}, {"tools": TOOLS, "tool_choice": "bad"},
            {"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "unknown"}}},
            {"messages": [{"role": "assistant", "content": None}]},
            {"messages": [{"role": "user", "content": "x", "tool_calls": []}]},
            {"messages": [{"role": "tool", "content": "x", "tool_call_id": "missing"}]},
        ]
        for payload in invalid:
            with self.subTest(payload=payload):
                status, result = self.request(**payload)
                self.assertEqual(status, 400)
                self.assertIn("error", result)
        params, error = chat_api.validate_request([])
        self.assertIsNone(params)
        self.assertIn("JSON object", error)

    def test_invalid_history_arguments_and_missing_results(self):
        call = {"id": "call_1", "type": "function", "function": {
            "name": "get_current_time", "arguments": "{}"}}
        assistant = {"role": "assistant", "content": None, "tool_calls": [call]}
        status, _ = self.request(messages=[assistant])
        self.assertEqual(status, 400)
        for arguments in ({}, "[]", "not JSON"):
            with self.subTest(arguments=arguments):
                call["function"]["arguments"] = arguments
                status, _ = self.request(messages=[assistant, {
                    "role": "tool", "tool_call_id": "call_1", "content": "result"}])
                self.assertEqual(status, 400)


class PromptTest(unittest.TestCase):
    def test_template_tools_and_choice_instruction(self):
        engine = chat_api.ChatEngine.__new__(chat_api.ChatEngine)
        engine.tokenizer = mock.Mock()
        engine.tokenizer.apply_chat_template.return_value = "prompt"
        engine.tokenizer.return_value = {"input_ids": "ids"}
        messages = [{"role": "user", "content": "time?"}]
        for choice in ("auto", "none", "required", {
                "type": "function", "function": {"name": "get_current_time"}}):
            with self.subTest(choice=choice):
                self.assertEqual(engine.build_prompt_ids(messages, TOOLS, choice), "ids")
                args, kwargs = engine.tokenizer.apply_chat_template.call_args
                self.assertEqual(kwargs["tools"], None if choice == "none" else TOOLS)
                self.assertEqual(args[0][0]["role"], "system")
                self.assertIn("Do not call" if choice == "none" else "<tool_call>", args[0][0]["content"])
        self.assertEqual(messages, [{"role": "user", "content": "time?"}])

    def test_native_exported_template_roundtrip(self):
        from transformers import AutoTokenizer
        tokenizer_path = chat_api.DEFAULT_MODEL_PATH
        if not tokenizer_path.is_dir():
            tokenizer_path = chat_api.PROJECT_ROOT / "tokenizers" / "mindlm_tokenizer"
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, trust_remote_code=True)
        engine = chat_api.ChatEngine.__new__(chat_api.ChatEngine)
        engine.tokenizer = tokenizer
        call = {"id": "call_1", "type": "function", "function": {
            "name": "get_current_time", "arguments": '{"timezone":"Asia/Shanghai"}'}}
        messages = [{"role": "user", "content": "time?"},
                    {"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "12:00"}]
        ids = engine.build_prompt_ids(messages, TOOLS)
        text = tokenizer.decode(ids[0], skip_special_tokens=False)
        self.assertIn("<tools>", text)
        self.assertIn('<tool_call>{"name": "get_current_time", "arguments": {"timezone":"Asia/Shanghai"}', text)
        self.assertIn('"tool_call_id": "call_1"', text)
        self.assertTrue(text.endswith("<s>assistant\n"))


if __name__ == "__main__":
    unittest.main()
