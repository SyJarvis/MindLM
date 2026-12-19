"""JSONL preprocessing, packing, and pretraining dataset contracts."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from data_process import pack_pretrain
from data_process.pretrain_stream import StreamPacker, StreamingPretrainLoader, document_keys
from dataset import PackedPretrainDataset, StreamingPretrainDataset


class JSONLByteTokenizer:
    vocab_size = 256
    eos_token = "</s>"
    eos_token_id = 256

    def __init__(self):
        self.calls = []

    def __len__(self):
        return 258  # Includes the EOS and an added token beyond vocab_size.

    def get_vocab(self):
        return {"</s>": 256, "<extra>": 257}

    def convert_tokens_to_ids(self, token):
        return self.get_vocab().get(token)

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        self.calls.append(text)
        if text == "<empty>":
            return {"input_ids": []}
        ids = []
        for index, part in enumerate(text.split("<extra>")):
            if index:
                ids.append(257)
            ended = part.endswith("</s>")
            ids.extend((part[:-4] if ended else part).encode("utf-8"))
            if ended:
                ids.append(256)
        return {"input_ids": ids}


def materialize(dataset):
    return [(x.tolist(), y.tolist(), mask.tolist()) for x, y, mask in dataset]


class JSONLPretrainDataTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mindlm-jsonl-test-")
        self.root = Path(self.temporary.name)
        self.input_path = self.root / "input.jsonl"
        self.tokenizer_path = self.root / "tokenizer"
        self.tokenizer_path.mkdir()
        (self.tokenizer_path / "tokenizer.json").write_text('{"test": true}')
        self.rows = [{"text": f"document {i:03d} 中文 <extra> " + "abcdef" * (i % 5 + 1)} for i in range(40)]
        self.write_rows()

    def tearDown(self):
        self.temporary.cleanup()

    def write_rows(self):
        self.input_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.rows))

    def args(self, output="packed", **overrides):
        args = pack_pretrain.parse_args([
            "--input_jsonl", str(self.input_path), "--tokenizer_path", str(self.tokenizer_path),
            "--output_dir", str(self.root / output), "--max_seq_len", "7",
            "--seed", "17", "--heldout_ppm", "500000", "--shuffle_window", "3",
        ])
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def prepare(self, output="packed", **overrides):
        with mock.patch.object(pack_pretrain, "load_tokenizer", return_value=JSONLByteTokenizer()), \
                contextlib.redirect_stdout(io.StringIO()):
            return pack_pretrain.prepare(self.args(output, **overrides))

    def online(self, split="train", **overrides):
        options = dict(max_length=7, split=split, seed=17, heldout_ppm=500000, window_rows=3)
        options.update(overrides)
        return StreamingPretrainDataset(self.input_path, JSONLByteTokenizer(), **options)

    def test_offline_online_records_targets_masks_and_fingerprints_match(self):
        manifest = self.prepare()
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["input"]["sha256"], hashlib.sha256(self.input_path.read_bytes()).hexdigest())
        self.assertNotIn("source_sha256", manifest)
        self.assertEqual(len(manifest["tokenizer"]["sha256"]), 64)
        for split in ("train", "heldout"):
            with self.subTest(split=split):
                offline = PackedPretrainDataset(self.root / "packed" / split, 7, 258, boundary_token="</s>")
                online = self.online(split)
                self.assertEqual(materialize(offline), materialize(online))
                metadata = manifest["splits"][split]
                self.assertEqual(metadata["tokenizer_vocab_size"], 258)
                self.assertEqual(metadata["discarded_tail_tokens"], online.stats["discarded_tail_tokens"])
                self.assertEqual(metadata["stream_tokens"], metadata["packed_tokens"] + metadata["discarded_tail_tokens"])
                self.assertEqual(offline[0][0].dtype, torch.int64)
                self.assertEqual(online.loss_mask.dtype, torch.uint8)
                packed_bytes = (self.root / "packed" / f"{split}.bin").read_bytes()
                self.assertEqual(metadata["sha256"], hashlib.sha256(packed_bytes).hexdigest())
                self.assertIn(257, np.frombuffer(packed_bytes, dtype="<u4").tolist())

    def test_construction_is_lazy_and_resume_counts_from_split_start(self):
        tokenizer = JSONLByteTokenizer()
        dataset = StreamingPretrainDataset(self.input_path, tokenizer, 7, "train", seed=17,
                                          heldout_ppm=500000, window_rows=3)
        self.assertEqual(tokenizer.calls, [])
        with self.assertRaises(TypeError):
            len(dataset)
        untouched_metadata = dict(dataset.metadata)
        all_records = materialize(dataset)
        self.assertGreater(len(all_records), 4)
        self.assertEqual(dataset.metadata, untouched_metadata)
        dataset.set_start_record(2)
        self.assertEqual(materialize(dataset), all_records[2:])
        dataset.set_start_record(len(all_records))
        self.assertEqual(materialize(dataset), [])
        dataset.set_start_record(len(all_records) + 1)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            materialize(dataset)
        limited = self.online(max_records=3)
        limited.set_start_record(2)
        self.assertEqual(materialize(limited), all_records[2:3])
        limited.set_start_record(4)
        with self.assertRaisesRegex(ValueError, "exceeds 3"):
            materialize(limited)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            dataset.set_start_record(-1)

    def test_split_grouping_and_epochs_are_deterministic(self):
        prefix = "shared-prefix-for-grouping-" * 3
        self.rows += [{"text": prefix + "first"}, {"text": prefix + "second", "source": {"ignored": True}}]
        self.write_rows()
        observed = {}
        for split in ("train", "heldout"):
            tokenizer = JSONLByteTokenizer()
            loader = StreamingPretrainLoader(self.input_path, tokenizer, seq_len=7, seed=17,
                                              heldout_ppm=500000, window_rows=3)
            records = list(loader.stream(split))
            observed[split] = set(tokenizer.calls)
            tokenizer.calls.clear()
            self.assertEqual(records, list(loader.stream(split)))
            self.assertEqual(observed[split], set(tokenizer.calls))
            self.assertEqual(materialize(self.online(split)), materialize(self.online(split)))
        self.assertFalse(observed["train"] & observed["heldout"])
        self.assertEqual(observed["train"] | observed["heldout"], {row["text"] for row in self.rows})
        self.assertEqual(prefix + "first" in observed["train"], prefix + "second" in observed["train"])
        self.assertNotEqual(materialize(self.online()), materialize(self.online(seed=18)))

    def test_long_documents_are_not_truncated_and_short_tail_is_counted(self):
        text = "long document " + "x" * 251 + "<extra>"
        self.rows = [{"text": text}]
        self.write_rows()
        heldout = document_keys(text, 17, 30, 500000)[2]
        split = "heldout" if heldout else "train"
        loader = StreamingPretrainLoader(self.input_path, JSONLByteTokenizer(), seq_len=7, seed=17,
                                          heldout_ppm=500000, window_rows=1)
        records = list(loader.stream(split))
        expected = list(("long document " + "x" * 251).encode()) + [257, 256]
        full_length = len(expected) // 8 * 8
        self.assertGreater(len(records), 30)
        self.assertEqual([token for row in records for token in row], expected[:full_length])
        self.assertEqual(loader.stats["discarded_tail_tokens"], len(expected) - full_length)
        self.assertGreater(loader.stats["discarded_tail_tokens"], 0)

    def test_empty_tokens_and_existing_eos_do_not_add_spurious_boundaries(self):
        packer = StreamPacker(2, 258, 256)
        packer.append([])
        self.assertEqual(list(packer.take_records()), [])
        packer.append([7, 256])
        packer.append([8, 9])
        self.assertEqual(list(packer.take_records()), [[7, 256, 8]])
        self.assertEqual(packer.stats["boundary_appended"], 1)
        self.assertEqual(packer.tail_tokens, 2)
        for invalid in ([258], [-1], [True], [1.5]):
            with self.subTest(tokens=invalid), self.assertRaisesRegex(ValueError, "vocabulary"):
                packer.append(invalid)

    def test_malformed_rows_include_line_number_and_never_publish_output(self):
        good = b'{"text":"valid first row with enough tokens"}\n'
        invalid_rows = (b'not json\n', b'{"text": null}\n', b'{"text": 3}\n',
                        b'{"text": []}\n', b'{}\n', b'[]\n', b'\xff\n', b'\n')
        for index, bad in enumerate(invalid_rows):
            with self.subTest(raw=bad):
                self.input_path.write_bytes(good + bad)
                with self.assertRaisesRegex(ValueError, "line 2"):
                    self.prepare(f"invalid-{index}")
                self.assertFalse((self.root / f"invalid-{index}").exists())

    def test_empty_split_and_invalid_tokens_never_publish_output(self):
        text = next(row["text"] for row in self.rows if not document_keys(row["text"], 17, 30, 500000)[2])
        self.rows = [{"text": text}]
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "heldout contains no full"):
            self.prepare("empty-heldout")
        self.assertFalse((self.root / "empty-heldout").exists())
        with mock.patch.object(JSONLByteTokenizer, "__call__", return_value={"input_ids": [258]}), \
                self.assertRaisesRegex(ValueError, "line 1.*vocabulary"):
            self.prepare("bad-token")
        self.assertFalse((self.root / "bad-token").exists())

    def test_existing_output_is_never_overwritten(self):
        directory = self.root / "existing"
        directory.mkdir()
        marker = directory / "keep"
        marker.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            self.prepare("existing")
        self.assertEqual(marker.read_bytes(), b"original")
        self.assertEqual(list(directory.iterdir()), [marker])

    def test_parameters_and_worker_use_are_rejected(self):
        for options in ({"max_length": 0}, {"seed": True}, {"heldout_ppm": 0},
                        {"heldout_ppm": 1000000}, {"prefix_chars": 0}, {"window_rows": 0},
                        {"split": "other"}, {"max_records": 0}, {"boundary_token": "missing"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.online(**options)
        with mock.patch("dataset.get_worker_info", return_value=object()), \
                self.assertRaisesRegex(ValueError, "num_workers=0"):
            materialize(self.online())

    def test_real_tokenizer_additional_tokens_are_accepted(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        backend = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "hello": 2}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[EOS]", unk_token="[UNK]")
        tokenizer.add_tokens(["extra"])
        tokenizer.save_pretrained(self.tokenizer_path)
        self.rows = [{"text": f"item{i} hello extra " * 5} for i in range(30)]
        self.write_rows()
        args = self.args("real")
        with contextlib.redirect_stdout(io.StringIO()):
            pack_pretrain.prepare(args)
        for split in ("train", "heldout"):
            offline = PackedPretrainDataset(self.root / "real" / split, 7, len(tokenizer), boundary_token="[EOS]")
            online = StreamingPretrainDataset(self.input_path, tokenizer, 7, split, seed=17,
                                              heldout_ppm=500000, window_rows=3)
            self.assertEqual(materialize(offline), materialize(online))
            self.assertIn(3, offline.tokens.reshape(-1).tolist())


class PackedPretrainDatasetTest(unittest.TestCase):
    def test_packed_pretrain_dataset_reads_padding_free_token_blocks(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = f"{directory}/packed"
            records = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=np.uint32)
            records.tofile(f"{prefix}.bin")
            with open(f"{prefix}.json", "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "format": "mindlm_packed_pretrain_v1",
                        "dtype": "uint32",
                        "loss_mask_dtype": "uint8",
                        "sequence_length": 4,
                        "tokens_per_record": 5,
                        "num_sequences": 2,
                        "tokenizer_vocab_size": 32,
                        "boundary_token": "</s>",
                        "boundary_token_id": 8,
                    },
                    file,
                )

            dataset = PackedPretrainDataset(prefix, max_length=4, tokenizer_vocab_size=32)
            input_ids, targets, loss_mask = dataset[1]

        self.assertEqual(len(dataset), 2)
        self.assertEqual(input_ids.tolist(), [6, 7, 8, 9])
        self.assertEqual(targets.tolist(), [7, 8, 9, 10])
        self.assertEqual(loss_mask.tolist(), [1, 1, 1, 1])


class QwenPretrainTokenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained(
            Path(__file__).resolve().parents[1] / "tokenizers/qwen3_tokenizer",
            local_files_only=True,
        )

    def test_document_boundary_is_not_chat_eos_and_override_remains_explicit(self):
        from data_process.pretrain_stream import resolve_boundary_token
        tokenizer = self.tokenizer
        token, token_id = resolve_boundary_token(tokenizer)
        self.assertEqual(token, "<|endoftext|>")
        self.assertNotEqual(token_id, tokenizer.eos_token_id)
        self.assertEqual(resolve_boundary_token(tokenizer, "<|im_end|>"),
                         (tokenizer.eos_token, tokenizer.eos_token_id))
        with self.assertRaises(ValueError):
            resolve_boundary_token(tokenizer, "<|missing_document_boundary|>")

    def test_config_uses_qwen_ids_without_overwriting_chat_eos(self):
        from training_utils import build_model_config
        tokenizer = self.tokenizer
        config = build_model_config("mindlm_0.3b", tokenizer)
        self.assertEqual(config.vocab_size, len(tokenizer))
        self.assertEqual(config.eos_token_id, tokenizer.eos_token_id)
        self.assertEqual(config.pad_token_id, tokenizer.pad_token_id)
        self.assertEqual(config.bos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>"))
        self.assertGreater(config.vocab_size, 65536)

    def test_real_qwen_offline_online_uint32_records_and_no_duplicate_boundary(self):
        from data_process.pretrain_stream import resolve_boundary_token
        tokenizer = self.tokenizer
        boundary, boundary_id = resolve_boundary_token(tokenizer)
        ids = tokenizer("Hello world", add_special_tokens=False)["input_ids"]
        packer = StreamPacker(3, len(tokenizer), boundary_id)
        packer.append(ids + [boundary_id])
        self.assertEqual(packer.stats["boundary_appended"], 0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "input.jsonl"
            corpus.write_text("".join(json.dumps({"text": f"Document {i}: Hello 中文 world " * 4}) + "\n"
                                      for i in range(40)))
            args = pack_pretrain.parse_args([
                "--input_jsonl", str(corpus), "--output_dir", str(root / "packed"),
                "--max_seq_len", "7", "--heldout_ppm", "500000", "--shuffle_window", "3",
            ])
            self.assertEqual(Path(args.tokenizer_path).name, "qwen3_tokenizer")
            with contextlib.redirect_stdout(io.StringIO()):
                manifest = pack_pretrain.prepare(args)
            for split in ("train", "heldout"):
                offline = PackedPretrainDataset(root / "packed" / split, 7, len(tokenizer), boundary)
                online = StreamingPretrainDataset(corpus, tokenizer, max_length=7, split=split,
                                                  heldout_ppm=500000, window_rows=3)
                self.assertEqual(materialize(offline), materialize(online))
                self.assertEqual(manifest["splits"][split]["boundary_token_id"], boundary_id)
                self.assertEqual(np.dtype(manifest["splits"][split]["dtype"]), np.dtype("uint32"))
            direct = StreamingPretrainLoader(corpus, tokenizer, seq_len=7)
            self.assertEqual(direct.boundary_token_id, boundary_id)


if __name__ == "__main__":
    unittest.main()
