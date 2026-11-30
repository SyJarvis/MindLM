import ast
import json
from pathlib import Path

import pandas as pd
import numpy as np
from torch.utils.data import Dataset, IterableDataset, get_worker_info
import torch
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class PackedPretrainDataset(Dataset):
    """Memory-map fixed-length token blocks separated by the tokenizer EOS.

    ``python -m data_process.pack_pretrain`` writes ``<prefix>.bin`` and ``<prefix>.json``.
    Every stored record has ``max_length + 1`` real tokens, so this dataset avoids
    padding and its loss mask is always one. It is intended for pretraining only;
    answer-only SFT masking remains in ``SFTDataset``.
    """

    FORMAT = "mindlm_packed_pretrain_v1"
    BOUNDARY_TOKEN = "</s>"

    def __init__(self, prefix, max_length, tokenizer_vocab_size=None, boundary_token=None):
        super().__init__()
        self.boundary_token = boundary_token or self.BOUNDARY_TOKEN
        prefix = Path(prefix)
        self.tokens_path = prefix.with_suffix(".bin")
        metadata_path = prefix.with_suffix(".json")
        if not self.tokens_path.is_file():
            raise FileNotFoundError(f"Packed token file not found: {self.tokens_path}")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Packed metadata file not found: {metadata_path}")

        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
        if metadata.get("format") != self.FORMAT:
            raise ValueError(f"Unsupported packed dataset format in {metadata_path}")
        if metadata.get("sequence_length") != max_length:
            raise ValueError(
                f"Packed sequence length is {metadata.get('sequence_length')}, "
                f"but the model requires {max_length}."
            )
        if metadata.get("boundary_token") != self.boundary_token:
            raise ValueError(
                "Packed dataset boundary token mismatch: expected "
                f"{self.boundary_token!r}, found {metadata.get('boundary_token')!r}"
            )
        boundary_token_id = metadata.get("boundary_token_id")
        if (
            not isinstance(boundary_token_id, int)
            or isinstance(boundary_token_id, bool)
            or boundary_token_id < 0
        ):
            raise ValueError("Packed dataset boundary_token_id must be a non-negative integer")
        if metadata.get("loss_mask_dtype") != "uint8":
            raise ValueError("Packed dataset loss_mask_dtype must be uint8")
        if tokenizer_vocab_size is not None and metadata.get("tokenizer_vocab_size") != tokenizer_vocab_size:
            raise ValueError(
                "Packed dataset tokenizer vocabulary does not match the selected tokenizer: "
                f"{metadata.get('tokenizer_vocab_size')} != {tokenizer_vocab_size}."
            )

        self.max_length = max_length
        self.tokens_per_record = metadata.get("tokens_per_record")
        self.num_sequences = metadata.get("num_sequences")
        dtype = np.dtype(metadata.get("dtype", "uint32"))
        if dtype != np.dtype("uint32"):
            raise ValueError("Packed dataset token dtype must be uint32")
        if self.tokens_per_record != max_length + 1:
            raise ValueError("Packed dataset record width must be max_length + 1")
        if not isinstance(self.num_sequences, int) or self.num_sequences < 1:
            raise ValueError("Packed dataset contains no full token sequences")
        expected_bytes = self.num_sequences * self.tokens_per_record * dtype.itemsize
        if self.tokens_path.stat().st_size != expected_bytes:
            raise ValueError(
                f"Packed token file size does not match metadata: expected {expected_bytes}, "
                f"got {self.tokens_path.stat().st_size}."
            )

        self.metadata = metadata
        self.tokens = np.memmap(
            self.tokens_path,
            mode="r",
            dtype=dtype,
            shape=(self.num_sequences, self.tokens_per_record),
        )
        # Packed pretraining has no padding. Keep the in-memory mask compact
        # and match the v1 on-disk ``uint8`` contract; the loss helper promotes
        # it to fp32 when computing the weighted token mean.
        self.loss_mask = torch.ones(max_length, dtype=torch.uint8)

    def __len__(self):
        return self.num_sequences

    def __getitem__(self, index: int):
        record = self.tokens[index]
        # Copy before converting because a read-only memmap cannot safely back a
        # mutable torch Tensor in a DataLoader worker.
        input_ids = torch.from_numpy(np.asarray(record[:-1], dtype=np.int64).copy())
        targets = torch.from_numpy(np.asarray(record[1:], dtype=np.int64).copy())
        return input_ids, targets, self.loss_mask


class StreamingPretrainDataset(IterableDataset):
    """Tokenize JSONL lazily with the same X/Y/mask contract as packed data.

    A resume cursor skips records from the deterministic split start. The
    optional max_records also counts from that start, including skipped records.
    Each epoch reopens the source; no record count or token cache is precomputed.
    """

    def __init__(self, corpus_path, tokenizer, max_length, split, seed=1337,
                 heldout_ppm=5000, prefix_chars=30, window_rows=1024,
                 boundary_token=None, max_records=None, rank=0, world_size=1):
        super().__init__()
        from data_process.pretrain_stream import StreamingPretrainLoader, resolve_boundary_token

        if split not in ("train", "heldout"):
            raise ValueError("split must be train or heldout")
        if max_records is not None and (type(max_records) is not int or max_records < 1):
            raise ValueError("max_records must be a positive integer or None")
        self.corpus_path = Path(corpus_path)
        if not self.corpus_path.is_file():
            raise FileNotFoundError(self.corpus_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split
        self.seed = seed
        self.heldout_ppm = heldout_ppm
        self.prefix_chars = prefix_chars
        self.window_rows = window_rows
        self.max_records = max_records
        self.rank = rank
        self.world_size = world_size
        self.boundary_token, boundary_id = resolve_boundary_token(tokenizer, boundary_token)
        # Validate all packing parameters without reading or tokenizing rows.
        StreamingPretrainLoader(self.corpus_path, tokenizer, seq_len=max_length,
                                seed=seed, prefix_chars=prefix_chars, heldout_ppm=heldout_ppm,
                                boundary_token_id=boundary_id, window_rows=window_rows,
                                rank=rank, world_size=world_size)
        self.metadata = {
            "format": PackedPretrainDataset.FORMAT,
            "sequence_length": max_length,
            "tokens_per_record": max_length + 1,
            "tokenizer_vocab_size": len(tokenizer),
            "boundary_token": self.boundary_token,
            "boundary_token_id": boundary_id,
            "dtype": "uint32",
            "loss_mask_dtype": "uint8",
        }
        self.loss_mask = torch.ones(max_length, dtype=torch.uint8)
        self.start_record = 0
        self.stats = {}

    def set_start_record(self, count):
        if type(count) is not int or count < 0:
            raise ValueError("start record must be a non-negative integer")
        self.start_record = count

    def __iter__(self):
        from data_process.pretrain_stream import StreamingPretrainLoader

        if get_worker_info() is not None:
            raise ValueError("StreamingPretrainDataset requires num_workers=0")
        loader = StreamingPretrainLoader(
            self.corpus_path, self.tokenizer, seq_len=self.max_length, seed=self.seed,
            prefix_chars=self.prefix_chars, heldout_ppm=self.heldout_ppm,
            boundary_token_id=self.metadata["boundary_token_id"], window_rows=self.window_rows,
            rank=self.rank, world_size=self.world_size,
        )
        self.stats = loader.stats
        records = loader.stream(self.split, max_records=self.max_records)
        seen = 0
        try:
            for record in records:
                seen += 1
                if seen <= self.start_record:
                    continue
                yield (torch.tensor(record[:-1], dtype=torch.int64),
                       torch.tensor(record[1:], dtype=torch.int64), self.loss_mask)
            if seen < self.start_record:
                raise ValueError(f"start record {self.start_record} exceeds {seen} available {self.split} records")
        finally:
            records.close()


class SFTDataset(Dataset):
    """Chat SFT with assistant-only loss.

    Two CSV schemas are supported:
      - legacy: ``history, q, a`` columns (q/a become the final exchange)
      - unified: ``messages`` column holding an OpenAI-style JSON list,
        rendered verbatim with the tokenizer's chat template

    The chat template must end every assistant turn with the same marker
    (``<|im_start|>assistant\\n`` for the Qwen3 tokenizer); loss is applied
    from the final marker up to (and including) the closing ``<|im_end|>``.
    """

    def __init__(self, df, tokenizer, max_length=1024, prompt_max_len=512, answer_max_len=256):
        super().__init__()
        if max_length < 2:
            raise ValueError("max_length must be at least 2")
        if tokenizer.pad_token_id is None:
            raise ValueError("The tokenizer must define a pad token")
        self.df = df
        self.max_length = max_length
        self.prompt_max_len = prompt_max_len
        self.answer_max_len = answer_max_len
        self.has_messages_column = "messages" in getattr(df, "columns", [])
        self.tokenizer = tokenizer
        self.padding = tokenizer.pad_token_id
        marker = "<|im_start|>assistant\n" if "<|im_start|>" in getattr(
            tokenizer, "all_special_tokens", []
        ) else "<s>assistant\n"
        self.bos_id = self.tokenizer(marker, add_special_tokens=False).data['input_ids']
        if len(self.bos_id) >= max_length:
            raise ValueError("max_length must leave room for at least one assistant token")

    def __len__(self):
        return self.df.shape[0]

    def find_sublist_index(self, main_list, sub_list) -> int:
        last_index = -1
        for i in range(len(main_list) - len(sub_list) + 1):
            if main_list[i:i + len(sub_list)] == sub_list:
                last_index = i
        return last_index

    def safe_eval(self, s):
        if isinstance(s, list):
            return s
        if not isinstance(s, str):
            return []
        try:
            res = ast.literal_eval(s)
        except (SyntaxError, ValueError):
            return []
        return res if isinstance(res, list) else []

    def _messages_from_row(self, sample, index: int) -> list:
        """Parse a unified ``messages`` JSON row and keep the rendering contract.

        The Qwen3 template renders system/turn/tool blocks before the final
        assistant marker and expects string contents; thinking is disabled so
        the template prepends an empty ``<think></think>`` block to the
        supervised answer, which is also what ``eval/eval_sft.py`` uses.
        """
        raw = sample['messages']
        try:
            messages = json.loads(raw) if isinstance(raw, str) else raw
        except (json.JSONDecodeError, ValueError):
            raise ValueError(f"Sample {index} has an invalid messages JSON string") from None
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Sample {index} has an empty messages list")

        normalized = []
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError(f"Sample {index} has a non-dict message entry")
            content = message.get("content")
            if not isinstance(content, str):
                # Tool calls carry arguments outside ``content``; flatten them
                # so the template still renders an assistant turn.
                if message.get("tool_calls"):
                    content = json.dumps(message.get("tool_calls"), ensure_ascii=False)
                else:
                    raise ValueError(f"Sample {index} has a message without string content")
            entry = {"role": message.get("role", "user"), "content": content[:self.max_length]}
            if message.get("tool_calls"):
                entry["tool_calls"] = message["tool_calls"]
            normalized.append(entry)
        return normalized

    def __getitem__(self, index: int):
        sample = self.df.iloc[index]
        if self.has_messages_column:
            messages = self._messages_from_row(sample, index)
        else:
            history = self.safe_eval(sample['history'])
            q = str(sample['q'])
            a = str(sample['a'])

            messages = []
            for history_message in history:
                if len(history_message) <= 1:
                    continue
                messages.append(
                    {"role": 'user', "content": str(history_message[0])[:self.max_length // 2]}
                )
                messages.append(
                    {"role": 'assistant', "content": str(history_message[1])[:self.max_length // 2]}
                )

            messages += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ]

        new_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            # The final assistant message is part of the supervised sample;
            # appending a second generation marker would hide its boundary.
            add_generation_prompt=False,
            # Qwen3 wraps the answer in <think></think> when thinking is off,
            # matching the rendering used by eval/eval_sft.py at inference.
            enable_thinking=False,
        )
        full_input_ids = self.tokenizer(new_prompt).data['input_ids']
        marker_index = self.find_sublist_index(full_input_ids, self.bos_id)
        if marker_index < 0:
            raise ValueError(f"Sample {index} has no final assistant marker in its chat template")

        answer_start = marker_index + len(self.bos_id)
        answer_ids = full_input_ids[answer_start:]
        max_answer_length = self.max_length - len(self.bos_id)
        if len(answer_ids) > max_answer_length:
            input_id = self.bos_id + answer_ids[:max_answer_length]
        else:
            context_length = self.max_length - len(self.bos_id) - len(answer_ids)
            context_ids = full_input_ids[:marker_index][-context_length:] if context_length else []
            input_id = context_ids + self.bos_id + answer_ids

        question_length = len(input_id) - len(answer_ids[:max_answer_length])
        if question_length >= len(input_id):
            raise ValueError(f"Sample {index} has no assistant tokens after truncation")

        padding_len = self.max_length - len(input_id)
        input_id = input_id + [self.padding] * padding_len
        mask_len = self.max_length - question_length - padding_len
        loss_mask = [0] * question_length + [1] * (mask_len) + [0] * padding_len

        input_id = np.array(input_id)
        X = np.array(input_id[:-1]).astype(np.int64)
        Y = np.array(input_id[1:]).astype(np.int64)
        loss_mask = np.array(loss_mask[1:]).astype(np.int64)

        X_tensor = torch.from_numpy(X)
        Y_tensor = torch.from_numpy(Y)
        loss_mask_tensor = torch.from_numpy(loss_mask)

        return X_tensor, Y_tensor, loss_mask_tensor
