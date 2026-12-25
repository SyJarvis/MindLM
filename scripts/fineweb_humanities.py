#!/usr/bin/env python3
"""Train-only lexical subset of a completed indexed corpus; never retokenize the pool."""
import argparse
import collections
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import sqlite3
import struct
import time
import unicodedata

MAGIC = b"MMIDIDX\0\0"
TARGET = "general-education-humanities"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stable(path):
    s = Path(path).stat()
    return [s.st_size, s.st_mtime_ns, s.st_ino]


def heldout(text, meta):
    norm = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()
    group = hashlib.sha256(" ".join(norm.split())[:meta["prefix_chars"]].encode()).digest()
    digest = hashlib.sha256(str(meta["seed"]).encode() + b"/heldout/" + group).digest()
    return int.from_bytes(digest[:8], "big") < meta["heldout_ppm"] * 2**64 // 1_000_000


def rank(seed, row):
    return hashlib.sha256(b"fineweb-humanities-v1/" + str(seed).encode() + b"/" + struct.pack(">Q", row)).digest()


class Index:
    def __init__(self, stem, expected):
        self.file = open(str(stem) + ".idx", "rb")
        self.raw = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        if self.raw[:9] != MAGIC or struct.unpack_from("<QB", self.raw, 9) != (1, 4):
            raise ValueError("unsupported index header")
        self.n, nd = struct.unpack_from("<QQ", self.raw, 18)
        if self.n != expected["documents"] or nd != self.n + 1 or len(self.raw) != 34 + 12*self.n + 8*nd:
            raise ValueError("index shape mismatch")
        self.bin = open(str(stem) + ".bin", "rb")
        if os.fstat(self.bin.fileno()).st_size != expected["bin_bytes"] or expected["bin_bytes"] != expected["tokens"]*4:
            raise ValueError("bin size mismatch")

    def close(self):
        self.raw.close()
        self.file.close()
        self.bin.close()

    def doc(self, i):
        if not 0 <= i < self.n:
            raise ValueError("ordinal outside index")
        n = struct.unpack_from("<i", self.raw, 34+4*i)[0]
        p = struct.unpack_from("<q", self.raw, 34+4*self.n+8*i)[0]
        d = struct.unpack_from("<q", self.raw, 34+12*self.n+8*i)[0]
        end = struct.unpack_from("<q", self.raw, 34+12*self.n+8*(i+1))[0]
        if n <= 0 or d != i or end != i+1:
            raise ValueError("invalid document index")
        return n, p

    def read(self, p, n):
        data = os.pread(self.bin.fileno(), n*4, p)
        if len(data) != n*4:
            raise ValueError("short bin read")
        return data


def classify(text, patterns):
    for name, cues in patterns:
        hits = 0
        for cue in cues:
            if cue.search(text):
                hits += 1
                if hits == 2:
                    return name
    return "uncertain"


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def scan(args, db, identity, meta, indexes, patterns):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(args.tokenizer)/"tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    saved = db.execute("SELECT value FROM state WHERE key='progress'").fetchone()
    state = json.loads(saved[0]) if saved else dict(offset=0, rows=0, train=0, heldout=0, empty=0, tokens_train=0, tokens_heldout=0, candidates=0, candidate_tokens=0, checks=0, classes={})
    if state.get("complete"):
        return state
    digest = hashlib.sha256()
    start = time.monotonic()
    initial = state["offset"]
    with open(args.source, "rb", buffering=8 << 20) as source:
        # Rehash committed prefix on resume: source SHA remains exact, not a concatenation of hashes.
        remain = initial
        while remain:
            block = source.read(min(remain, 8 << 20))
            if not block:
                raise ValueError("source shortened")
            digest.update(block)
            remain -= len(block)
        while True:
            raw = source.readline()
            if not raw:
                break
            offset = state["offset"]
            digest.update(raw)
            state["offset"] += len(raw)
            row = state["rows"]
            state["rows"] += 1
            obj = json.loads(raw)
            if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
                raise ValueError("invalid text row")
            text = obj["text"]
            if not text:
                state["empty"] += 1
                continue
            split = "heldout" if heldout(text, meta) else "train"
            ordinal = state[split]
            n, p = indexes[split].doc(ordinal)
            if p != state["tokens_"+split]*4:
                raise ValueError("nonconsecutive source/index mapping")
            state[split] += 1
            state["tokens_"+split] += n
            # All boundaries checked. Distributed deterministic full-token checks (~1/100k).
            if indexes[split].read(p+4*(n-1), 1) != struct.pack("<i", meta["boundary_token_id"]):
                raise ValueError("document boundary mismatch")
            if ordinal < 8 or int.from_bytes(rank(8675309, row)[:8], "big") % 100000 == 0:
                ids = tok.encode(text, add_special_tokens=False).ids + [meta["boundary_token_id"]]
                if len(ids) != n or struct.pack("<"+"i"*n, *ids) != indexes[split].read(p, n):
                    raise ValueError(f"token alignment mismatch row={row} split={split} ordinal={ordinal}")
                state["checks"] += 1
            primary = classify(text, patterns)
            state["classes"][primary] = state["classes"].get(primary, 0)+1
            if split == "train" and primary == TARGET:
                db.execute("INSERT INTO candidates VALUES(?,?,?,?,?,?,?)", (row, ordinal, offset, n, p, rank(args.seed, row), hashlib.sha256(text.encode()).hexdigest()))
                state["candidates"] += 1
                state["candidate_tokens"] += n
            if state["rows"] % args.checkpoint == 0:
                if any(stable(p) != s for p, s in identity["files"].items()):
                    raise ValueError("source asset changed")
                db.execute("INSERT OR REPLACE INTO state VALUES('progress',?)", (json.dumps(state),))
                db.commit()
                elapsed = time.monotonic()-start
                speed = (state["offset"]-initial)/max(elapsed, .001)
                print(json.dumps(dict(state, elapsed_seconds=elapsed, bytes_per_second=speed, eta_seconds=(identity["files"][args.source][0]-state["offset"])/max(speed, 1))), flush=True)
                write_json(Path(args.work)/"status.json", state)
                if args.stop_after and state["rows"] >= args.stop_after:
                    return state
    if digest.hexdigest() != meta["source_sha256"] or state["rows"] != meta["rows_read"] or state["empty"] != meta["empty_text_rows"]:
        raise ValueError("full source hash/rows mismatch")
    for split in indexes:
        if state[split] != meta["splits"][split]["documents"] or state["tokens_"+split] != meta["splits"][split]["tokens"]:
            raise ValueError("split totals mismatch")
    if any(stable(p) != s for p, s in identity["files"].items()):
        raise ValueError("source asset changed")
    state.update(complete=True, source_sha256=digest.hexdigest())
    db.execute("INSERT OR REPLACE INTO state VALUES('progress',?)", (json.dumps(state),))
    db.commit()
    write_json(Path(args.work)/"status.json", state)
    return state


def export(args, db, state, identity, meta, train):
    if not state.get("complete"):
        raise ValueError("scan incomplete")
    if state["candidate_tokens"] < args.tokens:
        raise ValueError("candidate pool insufficient; no other categories allowed")
    final = Path(args.work)/"published"
    if final.exists():
        raise FileExistsError(final)
    partial = Path(args.work)/"publication.partial"
    partial.mkdir()  # Do not overwrite a failed export; inspect it first.
    # Verify completed source bin before copying. Low-priority sequential I/O, no GPU.
    if sha(str(args.prefix)+"_train.bin") != meta["splits"]["train"]["bin_sha256"]:
        raise ValueError("source train bin SHA mismatch")
    db.execute("CREATE INDEX IF NOT EXISTS random_order ON candidates(random_key,row)")
    db.commit()
    lengths = []
    total = 0
    h = hashlib.sha256()
    truncated = None
    with (partial/"train10bt.bin").open("xb") as out, (partial/"selection.jsonl").open("x") as selection:
        for row, ordinal, offset, n, p, key, textsha in db.execute("SELECT * FROM candidates ORDER BY random_key,row"):
            take = min(n, args.tokens-total)
            data = train.read(p, take)
            out.write(data)
            h.update(data)
            lengths.append(take)
            record = dict(source_row=row, train_ordinal=ordinal, source_jsonl_offset=offset, source_pointer=p, original_tokens=n, selected_tokens=take, text_sha256=textsha, random_key=key.hex())
            selection.write(json.dumps(record)+"\n")
            total += take
            if take != n:
                truncated = dict(record, last_token=struct.unpack_from("<i", data, len(data)-4)[0], boundary_preserved=False)
            if total == args.tokens:
                break
        out.flush()
        os.fsync(out.fileno())
    if total != args.tokens:
        raise ValueError("incorrect output token count")
    write_index(partial/"train10bt.idx", lengths)
    result = dict(format="mindlm_indexed_pretrain_v1", dtype="int32", tokens=total, documents=len(lengths), bin_bytes=total*4, bin_sha256=h.hexdigest(), idx_sha256=sha(partial/"train10bt.idx"), selection_sha256=sha(partial/"selection.jsonl"), seed=args.seed, algorithm="SHA256(domain/seed/source_row uint64be), ascending digest,row; document permutation without replacement, final document prefix truncated", lexical_primary=TARGET, semantic_labels=False, truncated_document=truncated, scan=state, provenance=identity, source_metadata=meta, heldout_readonly_reference=str(args.prefix)+"_heldout", boundary_token_id=meta["boundary_token_id"])
    write_json(partial/"meta.json", result)
    if any(stable(p) != s for p, s in identity["files"].items()):
        raise ValueError("source asset changed before publication")
    os.rename(partial, final)
    print(json.dumps(dict(published=str(final), tokens=total, documents=len(lengths))), flush=True)


def write_index(path, lengths):
    with open(path, "xb") as f:
        n = len(lengths)
        f.write(MAGIC+struct.pack("<QBQQ", 1, 4, n, n+1))
        for length in lengths:
            f.write(struct.pack("<i", length))
        p = 0
        for length in lengths:
            f.write(struct.pack("<q", p))
            p += length*4
        for i in range(n+1):
            f.write(struct.pack("<q", i))


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "prefix", "rules", "tokenizer", "work"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--tokens", type=int, default=10_000_000_000)
    parser.add_argument("--checkpoint", type=int, default=10000)
    parser.add_argument("--stop-after", type=int, default=0, help="test-only resumable scan bound")
    parser.add_argument("--scan-only", action="store_true")
    args = parser.parse_args()
    if args.tokens <= 0 or args.checkpoint <= 0:
        parser.error("tokens/checkpoint must be positive")
    Path(args.work).mkdir(parents=True, exist_ok=True)
    with open(Path(args.work)/"job.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = json.loads(Path(args.prefix+"_meta.json").read_text())
        rules = json.loads(Path(args.rules).read_text())["classification_cues"]
        if list(rules) != ["math-core", "programming", "STEM-nonmath", TARGET, "other"]:
            raise ValueError("rule priority mismatch")
        paths = [args.source, args.prefix+"_meta.json", args.rules, str(Path(args.tokenizer)/"tokenizer.json")]
        for split in ("train", "heldout"):
            paths += [args.prefix+"_"+split+ext for ext in (".idx", ".bin")]
        tokfiles = {p.relative_to(args.tokenizer).as_posix(): dict(size_bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(Path(args.tokenizer).rglob('*')) if p.is_file()}
        tokenizer_fingerprint = hashlib.sha256(json.dumps(tokfiles, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if tokenizer_fingerprint != meta["tokenizer_sha256"]:
            raise ValueError("tokenizer directory fingerprint mismatch")
        identity = dict(tokenizer_fingerprint=tokenizer_fingerprint, files={p: stable(p) for p in paths}, rules_sha256=sha(args.rules), script_sha256=sha(__file__), seed=args.seed, tokens=args.tokens, source_metadata_sha256=sha(args.prefix+"_meta.json"), tokenizer_json_sha256=sha(Path(args.tokenizer)/"tokenizer.json"))
        if stable(args.source)[0] != meta["source_size_bytes"]:
            raise ValueError("source size mismatch")
        db = sqlite3.connect(Path(args.work)/"candidates.sqlite")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS candidates(row INTEGER PRIMARY KEY,ordinal INTEGER UNIQUE,offset INTEGER,n INTEGER,p INTEGER,random_key BLOB,textsha TEXT)")
        old = db.execute("SELECT value FROM state WHERE key='identity'").fetchone()
        if old and json.loads(old[0]) != identity:
            raise ValueError("resume identity mismatch")
        db.execute("INSERT OR REPLACE INTO state VALUES('identity',?)", (json.dumps(identity),))
        db.commit()
        indexes = {s: Index(args.prefix+"_"+s, meta["splits"][s]) for s in ("train", "heldout")}
        patterns = [(k, [re.compile(p, re.I) for p in v]) for k, v in rules.items()]
        try:
            state = scan(args, db, identity, meta, indexes, patterns)
            if not args.scan_only and state.get("complete"):
                export(args, db, state, identity, meta, indexes["train"])
        finally:
            for index in indexes.values():
                index.close()
            db.close()


if __name__ == "__main__":
    main()
