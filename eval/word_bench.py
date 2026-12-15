#!/usr/bin/env python3
"""Compare default, strict and strict word encoding on ICU and Sudachi.

Sample up to 100 lines per non-Japanese language before overlap removal.
ICU metrics pool the remaining rows across languages, without attaching spaces.
"""

import argparse
import ctypes.util
import json
from pathlib import Path

from boundary_holdout import boundary_metrics
from global_boundary_bench import input_provenance, invalid_utf8_pieces, sha256
from global_boundary_gold import IcuWordBreaks, normalize, sample_lines, word_row


def icu_soname() -> str:
    name = ctypes.util.find_library("icuuc")
    if name is None:
        raise RuntimeError("ICU's libicuuc is required")
    return Path(name).name


def find_overlaps(paths, candidates):
    overlaps = set()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    text = json.loads(line)["text"] if path.suffix == ".jsonl" else line
                    key = normalize(text)
                    if key in candidates:
                        overlaps.add(key)
    return overlaps


def measure(rows, encode, decode):
    tokens = invalid = 0

    def lengths(text):
        nonlocal tokens, invalid
        raw = text.encode("utf-8")
        spans = encode(text)
        cursor = 0
        for _, start, end in spans:
            if start != cursor or not start < end <= len(raw):
                raise ValueError("non-contiguous or invalid byte offsets")
            cursor = end
        if cursor != len(raw) or decode([i for i, _, _ in spans]) != text:
            raise ValueError("incomplete byte coverage or failed ID round-trip")
        tokens += len(spans)
        invalid += invalid_utf8_pieces(raw, spans)
        return [end - start for _, start, end in spans]

    metrics = boundary_metrics(rows, lengths)
    # A gold boundary is overmerged when a token spans it.
    metrics["overmerge_pct"] = round(100 * (1 - metrics["recall"]), 2)
    return dict(metrics, tokens=tokens, invalid_utf8_pieces=invalid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "eval-dir", "gold", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    args = parser.parse_args()

    import kototok

    sources = [
        path for path in sorted(args.eval_dir.glob("*.txt"))
        if not path.stem.startswith("Code-") and path.stem not in {"Mathematics", "jpn_Jpan"}
    ]
    if not sources:
        parser.error("no non-Japanese natural language files")
    samples = {p.stem: sample_lines(p, 100, set()) for p in sources}
    with args.gold.open(encoding="utf-8") as stream:
        gold = [json.loads(line) for line in stream if line.strip()]
    candidates = {normalize(text) for lines in samples.values() for text in lines}
    candidates.update(normalize(row["text"]) for row in gold)
    overlaps = find_overlaps(args.exclude, candidates)

    breaks = IcuWordBreaks()
    icu = []
    languages = {}
    for path in sources:
        lines = samples[path.stem]
        usable = [text for text in lines if normalize(text) not in overlaps]
        if not usable:
            parser.error(f"{path.stem}: empty sample after exclusion")
        icu.extend(word_row(text, breaks, attach_space=False) for text in usable)
        languages[path.stem] = dict(
            sha256=sha256(path), rows=len(usable), excluded=len(lines) - len(usable)
        )
    ja = [row for row in gold if normalize(row["text"]) not in overlaps]
    if not ja:
        parser.error("empty Japanese gold after exclusion")

    default = kototok.Tokenizer.load(str(args.model))
    strict = kototok.Tokenizer.load(str(args.model), mode="strict")
    excluded_inputs = [input_provenance(path) for path in args.exclude]
    result = {
        "model_sha256": sha256(args.model),
        "gold_sha256": sha256(args.gold),
        "icu_soname": icu_soname(),
        "excluded_inputs": excluded_inputs,
        "exclude_sha256": [item["sha256"] for item in excluded_inputs],
        "languages": languages,
    }
    for name, rows, total in (
        ("icu", icu, sum(map(len, samples.values()))),
        ("ja", ja, len(gold)),
    ):
        if not any(row["word_boundaries"] if "word_boundaries" in row else len(row["byte_spans"]) > 1 for row in rows):
            parser.error(f"{name}: no gold boundaries")
        result[name] = {
            "rows": len(rows),
            "excluded": total - len(rows),
            "default": measure(rows, default.encode_with_offsets, default.decode),
            "strict": measure(rows, strict.encode_with_offsets, strict.decode),
            "word": measure(rows, strict.encode_word_with_offsets, strict.decode),
        }
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
