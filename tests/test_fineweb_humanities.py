"""CPU-only real-tokenizer fixture for lexical selection, alignment and recovery."""
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

from scripts import fineweb_humanities as h

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "runs/records/fineweb-content-audit-20261209/results.json"
TOKENIZER = ROOT / "tokenizers/qwen3_tokenizer"


class HumanitiesTests(unittest.TestCase):
    def test_classifier_exact_reference(self):
        cues = json.loads(RULES.read_text())["classification_cues"]
        patterns = [(k, [re.compile(p, re.I) for p in v]) for k, v in cues.items()]
        samples = ["history education", "history history", "history education physics biology", "algebra geometry programming python", "python programming education history", "shopping cart buy now", "nothing", "HISTORY EDUCATION"]
        for text in samples:
            scores = {k: sum(bool(p.search(text)) for p in ps) for k, ps in patterns}
            expected = next((k for k in cues if scores[k] >= 2), "uncertain")
            self.assertEqual(h.classify(text, patterns), expected)

    def fixture(self, root):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(TOKENIZER/"tokenizer.json"))
        tok.no_truncation()
        tok.no_padding()
        source = root/"source.jsonl"
        prefix = root/"base"
        meta = dict(seed=1337, prefix_chars=30, heldout_ppm=200000, boundary_token_id=151643, empty_text_rows=1)
        texts = [f"history education literature lesson number {i}: 世界 e\u0301\r\n" for i in range(120)] + ["", "physics biology history education", "algebra geometry history education", "programming python history education", "unclassified"]
        source.write_bytes(b"".join((json.dumps(dict(text=t), ensure_ascii=False)+"\n").encode() for t in texts))
        splits = {s: [] for s in ("train", "heldout")}
        for t in texts:
            if t:
                splits["heldout" if h.heldout(t, meta) else "train"].append(tok.encode(t, add_special_tokens=False).ids+[151643])
        meta.update(source_sha256=h.sha(source), source_size_bytes=source.stat().st_size, rows_read=len(texts), splits={})
        for split, docs in splits.items():
            path = Path(str(prefix)+"_"+split)
            data = b"".join(struct.pack("<"+"i"*len(d), *d) for d in docs)
            Path(str(path)+".bin").write_bytes(data)
            h.write_index(str(path)+".idx", [len(d) for d in docs])
            meta["splits"][split] = dict(documents=len(docs), tokens=sum(map(len, docs)), bin_bytes=len(data), bin_sha256=hashlib.sha256(data).hexdigest())
        tokfiles = {p.relative_to(TOKENIZER).as_posix(): dict(size_bytes=p.stat().st_size, sha256=h.sha(p)) for p in sorted(TOKENIZER.rglob('*')) if p.is_file()}
        meta["tokenizer_sha256"] = hashlib.sha256(json.dumps(tokfiles, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        Path(str(prefix)+"_meta.json").write_text(json.dumps(meta))
        return source, prefix, texts, meta

    def invoke(self, source, prefix, work, *extra, ok=True):
        cmd = [sys.executable, str(ROOT/"scripts/fineweb_humanities.py"), "--source", str(source), "--prefix", str(prefix), "--rules", str(RULES), "--tokenizer", str(TOKENIZER), "--work", str(work), "--tokens", "103", "--checkpoint", "10", *extra]
        result = subprocess.run(cmd, text=True, capture_output=True)
        if ok:
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def test_resume_random_exact_tokens_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, prefix, texts, meta = self.fixture(root)
            self.invoke(source, prefix, root/"resume", "--stop-after", "30", "--scan-only")
            self.assertFalse((root/"resume/published").exists())
            self.invoke(source, prefix, root/"resume")
            self.invoke(source, prefix, root/"fresh")
            pub = root/"resume/published"
            self.assertEqual((pub/"train10bt.bin").read_bytes(), (root/"fresh/published/train10bt.bin").read_bytes())
            result = json.loads((pub/"meta.json").read_text())
            self.assertEqual(result["tokens"], 103)
            self.assertEqual((pub/"train10bt.bin").stat().st_size, 412)
            records = [json.loads(x) for x in (pub/"selection.jsonl").read_text().splitlines()]
            rows = [r["source_row"] for r in records]
            self.assertEqual(len(set(rows)), len(rows))
            self.assertNotEqual(rows, sorted(rows))
            self.assertTrue(all(not h.heldout(texts[i], meta) for i in rows))
            self.assertTrue(all("history education" in texts[i] and "physics" not in texts[i] and "algebra" not in texts[i] and "programming" not in texts[i] for i in rows))
            eligible = [i for i in range(120) if not h.heldout(texts[i], meta)]
            self.assertEqual(rows, sorted(eligible, key=lambda i: (h.rank(20261210, i), i))[:len(rows)])
            idx = h.Index(pub/"train10bt", dict(documents=len(rows), tokens=103, bin_bytes=412))
            self.addCleanup(idx.close)
            self.assertEqual(sum(idx.doc(i)[0] for i in range(len(rows))), 103)
            self.assertIsNotNone(result["truncated_document"])
            verify = subprocess.run([sys.executable, str(ROOT/"scripts/verify_fineweb_humanities.py"), "--work", str(root/"resume")], text=True, capture_output=True)
            self.assertEqual(verify.returncode, 0, verify.stdout+verify.stderr)
            self.assertTrue(json.loads((root/"resume/verification.json").read_text())["passed"])
            before = h.sha(pub/"train10bt.bin")
            self.invoke(source, prefix, root/"resume", ok=False)
            self.assertEqual(before, h.sha(pub/"train10bt.bin"))

    def test_corrupt_alignment_and_changed_resume_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, prefix, texts, meta = self.fixture(root)
            self.invoke(source, prefix, root/"work", "--stop-after", "30", "--scan-only")
            with source.open("ab") as f:
                f.write(b"\n")
            self.invoke(source, prefix, root/"work", ok=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, prefix, texts, meta = self.fixture(root)
            path = Path(str(prefix)+"_train.bin")
            with path.open("r+b") as f:
                f.write(struct.pack("<i", 42))
            failure = self.invoke(source, prefix, root/"work", ok=False)
            self.assertIn("token alignment mismatch", failure.stderr)

    def test_insufficient_pool_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, prefix, texts, meta = self.fixture(root)
            failure = self.invoke(source, prefix, root/"work", "--tokens", "10000000000", ok=False)
            self.assertIn("pool insufficient", failure.stderr)
            self.assertFalse((root/"work/published").exists())


if __name__ == "__main__":
    unittest.main()
