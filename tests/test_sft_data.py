"""SFT chat rendering, supervision and dataset batching."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from data_process.pack_sft import (ToolsParseError, assistant_sup_intervals, main as sft_main,
                              parse_tools, render_row)
from dataset import SFTDataset
from full_sft import GroupedSFTDataset, LengthGroupedBatchSampler, collate_variable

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

    def test_main_counts_unrendered_schemas_without_changing_tokens(self):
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
            self.assertEqual(stats["tools_unrendered"], 1)
            records = [json.loads(line) for line in meta_path.read_text().splitlines()]
            tokens = np.fromfile(bin_path, dtype=np.uint32)
            plain, with_tools = [tokens[row["off"]:row["off"] + row["n"]].tolist() for row in records]
            self.assertEqual(plain, with_tools)
            self.assertEqual(records[0]["sup"], records[1]["sup"])
            self.assertNotIn("<tools>", self.tok.decode(with_tools))
            self.assertNotIn("get_weather", self.tok.decode(with_tools))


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
