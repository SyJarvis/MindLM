#!/usr/bin/env python3
"""Independent streaming verification of a published selection against source tokens."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import struct

from fineweb_humanities import Index, rank, sha, stable, write_json


def verify(work):
    pub = Path(work)/"published"
    meta = json.loads((pub/"meta.json").read_text())
    source_meta = meta["source_metadata"]
    provenance = meta["provenance"]
    for path, expected in provenance["files"].items():
        if stable(path) != expected:
            raise ValueError("source changed after scan")
    db = sqlite3.connect(f"file:{Path(work)/'candidates.sqlite'}?mode=ro", uri=True)
    progress = json.loads(db.execute("SELECT value FROM state WHERE key='progress'").fetchone()[0])
    if not progress.get("complete") or progress != meta["scan"]:
        raise ValueError("scan not complete or metadata mismatch")
    # Original source metadata is bound to provenance; do not trust a substituted prefix.
    original = next(p for p in provenance["files"] if p.endswith("_train.idx"))[:-4]
    source = Index(original, source_meta["splits"]["train"])
    output = Index(pub/"train10bt", dict(documents=meta["documents"], tokens=meta["tokens"], bin_bytes=meta["bin_bytes"]))
    seen = 0
    total = 0
    digest = hashlib.sha256()
    previous = None
    boundary_count = 0
    ordered = iter(db.execute("SELECT row FROM candidates ORDER BY random_key,row"))
    with (pub/"selection.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if next(ordered, None) != (r["source_row"],):
                raise ValueError("selection skips a candidate in random order")
            key = (bytes.fromhex(r["random_key"]), r["source_row"])
            if previous is not None and key <= previous:
                raise ValueError("random permutation order or uniqueness mismatch")
            previous = key
            if key[0] != rank(meta["seed"], r["source_row"]):
                raise ValueError("wrong random key")
            candidate = db.execute("SELECT ordinal,offset,n,p,random_key,textsha FROM candidates WHERE row=?", (r["source_row"],)).fetchone()
            expected = (r["train_ordinal"], r["source_jsonl_offset"], r["original_tokens"], r["source_pointer"], key[0], r["text_sha256"])
            if candidate != expected:
                raise ValueError("selection is not in completed train candidate pool")
            n, p = source.doc(r["train_ordinal"])
            take, op = output.doc(seen)
            if (n, p) != (r["original_tokens"], r["source_pointer"]) or take != r["selected_tokens"] or op != total*4:
                raise ValueError("index mapping mismatch")
            if take != n and seen != meta["documents"]-1:
                raise ValueError("nonfinal document truncated")
            original_bytes = source.read(p, take)
            actual = output.read(op, take)
            if original_bytes != actual:
                raise ValueError("output tokens differ from source")
            digest.update(actual)
            if take == n:
                if struct.unpack_from("<i", actual, len(actual)-4)[0] != meta["boundary_token_id"]:
                    raise ValueError("complete document has no boundary")
                boundary_count += 1
            elif meta["truncated_document"] != dict(r, last_token=struct.unpack_from("<i", actual, len(actual)-4)[0], boundary_preserved=False):
                raise ValueError("truncation record mismatch")
            total += take
            seen += 1
    if seen != meta["documents"] or total != meta["tokens"] or total != provenance["tokens"]:
        raise ValueError("document/token totals mismatch")
    if digest.hexdigest() != meta["bin_sha256"] or sha(pub/"train10bt.idx") != meta["idx_sha256"] or sha(pub/"selection.jsonl") != meta["selection_sha256"]:
        raise ValueError("output SHA mismatch")
    # Check selection starts at the true first random key, not a sorted source-prefix subset.
    first = db.execute("SELECT random_key,row FROM candidates ORDER BY random_key,row LIMIT 1").fetchone()
    with (pub/"selection.jsonl").open() as f:
        r = json.loads(next(f))
    if first != (bytes.fromhex(r["random_key"]), r["source_row"]):
        raise ValueError("selection is not the pool random permutation prefix")
    source.close()
    output.close()
    db.close()
    return dict(passed=True, documents=seen, tokens=total, complete_boundaries=boundary_count, bin_sha256=digest.hexdigest(), checks="all selected source byte ranges, indexed lengths/pointers, train candidate membership, seed/order/uniqueness, exact tokens, boundaries/truncation, hashes", not_verified="semantic topic accuracy; source duplicate text removal; independent full classification of selected texts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--work", required=True)
    args = parser.parse_args()
    result = verify(args.work)
    write_json(Path(args.work)/"verification.json", result)
    print(json.dumps(result), flush=True)
