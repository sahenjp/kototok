#!/usr/bin/env python3
"""Measure global boundary refinement and verify exact compression-mode IDs.

Put the built kototok Python extension on PYTHONPATH. Name each holdout file
with --gold NAME=PATH. Rows can use contiguous byte spans or explicit
``word_boundaries`` offsets from ICU. UD JSONL can contain several treebanks.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from boundary_holdout import boundary_metrics
from global_boundary_gold import normalize


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_provenance(path: Path) -> dict[str, str]:
    return {"name": path.name, "sha256": sha256(path)}


def boundary_result(tokenizer, rows):
    def byte_lengths(text):
        return [end - start for _, start, end in tokenizer.encode_with_offsets(text)]

    return boundary_metrics(rows, byte_lengths)


def invalid_utf8_pieces(raw, spans):
    return sum(
        (raw[start] & 0xC0) == 0x80
        or (end < len(raw) and (raw[end] & 0xC0) == 0x80)
        for _, start, end in spans
    )


def check_domains(base, default, strict, directory: Path):
    result = {}
    for path in sorted(directory.glob("*.txt")):
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        base_spans = base.encode_with_offsets(text)
        base_ids = [token for token, _, _ in base_spans]
        if default.encode(text) != base_ids:
            raise ValueError(f"{path.stem}: default token IDs differ from the base")
        if default.decode(base_ids) != text:
            raise ValueError(f"{path.stem}: default round-trip failed")
        spans = strict.encode_with_offsets(text)
        if strict.decode([token for token, _, _ in spans]) != text:
            raise ValueError(f"{path.stem}: strict round-trip failed")
        result[path.stem] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "base_tokens": len(base_ids),
            "strict_tokens": len(spans),
            "base_invalid_utf8_pieces": invalid_utf8_pieces(raw, base_spans),
            "strict_invalid_utf8_pieces": invalid_utf8_pieces(raw, spans),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gold", action="append", required=True)
    parser.add_argument("--eval-dir", type=Path)
    parser.add_argument("--exclude-corpus", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import kototok

    groups = defaultdict(list)
    gold_sources = {}
    for spec in args.gold:
        name, path = spec.split("=", 1)
        gold_sources[name] = sha256(Path(path))
        with Path(path).open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                groups[row.get("treebank", name)].append(row)

    overlaps = set()
    if args.exclude_corpus:
        heldout = {normalize(row["text"]) for rows in groups.values() for row in rows}
        for path in args.exclude_corpus:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    text = json.loads(line)["text"] if path.suffix == ".jsonl" else line
                    normalized = normalize(text)
                    if normalized in heldout:
                        overlaps.add(normalized)

    base = kototok.Tokenizer.load(str(args.base))
    default = kototok.Tokenizer.load(str(args.model))
    strict = kototok.Tokenizer.load(str(args.model), mode="strict")
    boundary = {}
    for name, rows in sorted(groups.items()):
        usable = [row for row in rows if normalize(row["text"]) not in overlaps]
        if not usable:
            raise ValueError(f"{name}: no gold sentences after overlap exclusion")
        boundary[name] = {
            "rows": len(usable),
            "excluded": len(rows) - len(usable),
            "base": boundary_result(base, usable),
            "strict": boundary_result(strict, usable),
        }

    domains = check_domains(base, default, strict, args.eval_dir) if args.eval_dir else {}
    excluded_inputs = [input_provenance(path) for path in args.exclude_corpus]
    result = {
        "base": {
            "name": args.base.name,
            "sha256": sha256(args.base),
            "vocab_size": base.vocab_size,
        },
        "strict": {
            "name": args.model.name,
            "sha256": sha256(args.model),
            "vocab_size": strict.vocab_size,
        },
        "gold_sha256": gold_sources,
        "excluded_inputs": excluded_inputs,
        "exclude_sha256": [item["sha256"] for item in excluded_inputs],
        "boundary": boundary,
        "domains": domains,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
