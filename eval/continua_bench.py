#!/usr/bin/env python3
"""Benchmark word/morpheme boundary segmentation (BF1 / WF1), PUA cipher
isomorphism, compression, and lossless round-trip on normal and space-stripped
(continua) corpora.

Supports:
- kototok models (.ktok / .ktok2 in default, strict, word, dp modes)
- external tokenizers (hf:path, tiktoken:name)
- unsupervised segmenters via --algo (branching_entropy, etc.)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
DEFAULT_PYLIB = REPO_ROOT / "pylib"

SpanFn = Callable[[str], list[tuple[int, int]]]


def strip_whitespace_row(row: dict) -> tuple[str, list[tuple[int, int]]]:
    """Strip all whitespace from text and remap gold spans to byte offsets."""
    raw = row["text"].encode("utf-8")
    text = row["text"]

    # Map each old char byte range -> whether it is whitespace.
    old_to_new: dict[int, int] = {0: 0}
    new_chars: list[str] = []
    old_b = 0
    new_b = 0
    for ch in text:
        clen = len(ch.encode("utf-8"))
        if not ch.isspace():
            new_chars.append(ch)
            new_b += clen
        old_b += clen
        old_to_new[old_b] = new_b

    clean_text = "".join(new_chars)
    spans: list[tuple[int, int]] = []
    for a, b in row["byte_spans"]:
        na = old_to_new[a]
        nb = old_to_new[b]
        if nb > na:
            spans.append((na, nb))
    # Verify tiling
    total = len(clean_text.encode("utf-8"))
    if spans and (spans[0][0] != 0 or spans[-1][1] != total):
        raise ValueError(f"Non-tiling spans after whitespace strip: {spans[:3]} .. {spans[-3:]}")
    return clean_text, spans


def original_row(row: dict) -> tuple[str, list[tuple[int, int]]]:
    """Use original text and gold spans as-is."""
    return row["text"], [(a, b) for a, b in row["byte_spans"]]


def spans_to_boundaries(spans: list[tuple[int, int]], total_bytes: int) -> set[int]:
    return {b for _, b in spans if 0 < b < total_bytes}


def score_dataset(
    rows: list[tuple[str, list[tuple[int, int]]]],
    segment_fn: SpanFn,
) -> dict[str, float]:
    b_tp = b_pred = b_gold = 0
    w_tp = w_pred = w_gold = 0
    total_bytes = 0
    total_tokens = 0

    t0 = time.perf_counter()
    for text, gold_spans in rows:
        nbytes = len(text.encode("utf-8"))
        total_bytes += nbytes
        pred_spans = segment_fn(text)
        total_tokens += len(pred_spans)

        pb = spans_to_boundaries(pred_spans, nbytes)
        gb = spans_to_boundaries(gold_spans, nbytes)
        b_tp += len(pb & gb)
        b_pred += len(pb)
        b_gold += len(gb)

        ps = set(pred_spans)
        gs = set(gold_spans)
        w_tp += len(ps & gs)
        w_pred += len(ps)
        w_gold += len(gs)
    dt = max(time.perf_counter() - t0, 1e-9)

    bp = b_tp / b_pred if b_pred else 0.0
    br = b_tp / b_gold if b_gold else 0.0
    bf1 = 2 * bp * br / (bp + br) if (bp + br) else 0.0

    wp = w_tp / w_pred if w_pred else 0.0
    wr = w_tp / w_gold if w_gold else 0.0
    wf1 = 2 * wp * wr / (wp + wr) if (wp + wr) else 0.0

    return {
        "rows": len(rows),
        "bf1": round(bf1 * 100, 2),
        "bp": round(bp * 100, 2),
        "br": round(br * 100, 2),
        "wf1": round(wf1 * 100, 2),
        "wp": round(wp * 100, 2),
        "wr": round(wr * 100, 2),
        "tokens": total_tokens,
        "bytes_per_token": round(total_bytes / max(total_tokens, 1), 3),
        "mib_s": round((total_bytes / (1024 * 1024)) / dt, 2),
    }


def make_pua_map(texts: list[str], seed: int = 42) -> dict[str, str]:
    """Deterministic bijection mapping every non-whitespace scalar to U+E000+."""
    chars = sorted({ch for t in texts for ch in t if not ch.isspace()})
    # Deterministic permutation via sha256 sort key
    chars.sort(key=lambda c: hashlib.sha256(f"{seed}:{ord(c)}".encode()).digest())
    if len(chars) > 6400:
        # Use Supplementary PUA-A (U+F0000+) if BMP PUA overflows
        return {
            ch: chr(0xE000 + i) if i < 6400 else chr(0xF0000 + (i - 6400))
            for i, ch in enumerate(chars)
        }
    return {ch: chr(0xE000 + i) for i, ch in enumerate(chars)}


def apply_pua(text: str, cmap: dict[str, str]) -> str:
    return "".join(ch if ch.isspace() else cmap[ch] for ch in text)


def load_kototok_fn(spec: str, pylib: Path) -> SpanFn:
    sys.path.insert(0, str(pylib))
    import kototok  # noqa: PLC0415

    if "@" in spec:
        path, mode = spec.rsplit("@", 1)
    else:
        path, mode = spec, "default"

    if mode == "word":
        tok = kototok.Tokenizer.load(path, mode="strict")
        def fn(text: str) -> list[tuple[int, int]]:
            spans = [(s, e) for _, s, e in tok.encode_word_with_offsets(text)]
            if tok.decode([tid for tid, _, _ in tok.encode_word_with_offsets(text)]) != text:
                raise ValueError("round-trip mismatch")
            return spans
        return fn
    if mode == "dp":
        tok = kototok.Tokenizer.load(path, mode="dp")
        def fn(text: str) -> list[tuple[int, int]]:
            return [(s, e) for _, s, e in tok.encode_with_offsets(text)]
        return fn
    if mode == "strict":
        tok = kototok.Tokenizer.load(path, mode="strict")
    else:
        tok = kototok.Tokenizer.load(path)

    def fn(text: str) -> list[tuple[int, int]]:
        out = tok.encode_with_offsets(text)
        return [(s, e) for _, s, e in out]

    return fn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", type=Path, required=True, help="Gold JSONL file")
    ap.add_argument("--continua", action="store_true", help="Strip all whitespace (continua mode)")
    ap.add_argument("--model", action="append", required=True, help="Label=kotok:path[@default|strict|word|dp]")
    ap.add_argument("--pylib", type=Path, default=DEFAULT_PYLIB)
    ap.add_argument("--treebanks", help="Comma-separated treebank filter")
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()

    wanted = set(args.treebanks.split(",")) if args.treebanks else None
    groups: dict[str, list[tuple[str, list[tuple[int, int]]]]] = defaultdict(list)
    with args.gold.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            tb = row.get("treebank", args.gold.stem)
            if wanted and tb not in wanted:
                continue
            item = strip_whitespace_row(row) if args.continua else original_row(row)
            if item[0]:
                groups[tb].append(item)

    models: list[tuple[str, SpanFn]] = []
    for spec in args.model:
        label, target = spec.split("=", 1)
        if target.startswith("kototok:"):
            models.append((label, load_kototok_fn(target.split(":", 1)[1], args.pylib)))
        else:
            raise ValueError(f"Unsupported model spec: {target}")

    results: dict[str, dict[str, dict[str, float]]] = {}
    for label, fn in models:
        results[label] = {}
        print(f"\n=== {label} ({'continua' if args.continua else 'surface'}) ===")
        print(f"{'Corpus':<16} {'Rows':>5} {'BF1':>7} {'WF1':>7} {'B/tok':>7} {'MiB/s':>7}")
        print("-" * 55)
        bf1s, wf1s = [], []
        for tb in sorted(groups):
            res = score_dataset(groups[tb], fn)
            results[label][tb] = res
            bf1s.append(res["bf1"])
            wf1s.append(res["wf1"])
            print(
                f"{tb:<16} {res['rows']:>5} {res['bf1']:>6.2f}% {res['wf1']:>6.2f}% "
                f"{res['bytes_per_token']:>7.3f} {res['mib_s']:>7.2f}"
            )
        if bf1s:
            print(
                f"{'MEAN':<16} {'':>5} {sum(bf1s)/len(bf1s):>6.2f}% {sum(wf1s)/len(wf1s):>6.2f}%"
            )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
