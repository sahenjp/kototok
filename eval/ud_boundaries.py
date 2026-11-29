#!/usr/bin/env python3
"""Convert Universal Dependencies CoNLL-U test files to boundary gold JSONL.

The input files are local UD test files named ``<name>-ud-test.conllu``.
Every output row uses the shared boundary schema, plus the source treebank::

    {"text": str, "byte_spans": [[start, end], ...],
     "okurigana_words": [], "noun_particles": [], "treebank": str}

UD multi-word token surface rows are retained and their covered component
rows are ignored. Empty nodes are ignored as well. FORM values are aligned
exactly against the sentence's ``# text`` comment; no Unicode or case
normalization is performed. Sentences whose forms do not tile the text modulo
whitespace are skipped and counted.

Whitespace is not represented by UD forms, but boundary consumers need spans
that tile the original UTF-8 text. A whitespace gap consisting of exactly one
ASCII space is attached to the following non-punctuation token, matching the
leading-space word-boundary convention. Spaces before punctuation and all
other whitespace remain standalone spans.

Usage::

    python3 eval/ud_boundaries.py \
        --output /tmp/ud_boundary_gold.jsonl \
        /path/to/ja_gsd-ud-test.conllu /path/to/en_ewt-ud-test.conllu

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

TEST_SUFFIX = "-ud-test.conllu"


@dataclass
class RawSentence:
    text: str | None
    rows: list[list[str]]
    malformed: bool = False


@dataclass
class SurfaceToken:
    form: str
    upos: str
    start: int = 0
    end: int = 0


@dataclass
class ConvertStats:
    sentences: int = 0
    rows: int = 0
    skipped_missing_text: int = 0
    skipped_malformed: int = 0
    skipped_inconsistent: int = 0
    empty_nodes_skipped: int = 0
    mwt_components_skipped: int = 0


class AlignmentError(ValueError):
    """FORM sequence does not exactly tile the sentence text modulo whitespace."""


def treebank_name(path: Path) -> str:
    name = path.name
    if name.endswith(TEST_SUFFIX):
        return name[: -len(TEST_SUFFIX)]
    if name.endswith(".conllu"):
        return name[: -len(".conllu")]
    return path.stem


def parse_text_comment(line: str) -> str | None:
    """Parse a ``# text = ...`` comment while preserving the sentence text.

    Only the single ASCII space that conventionally separates ``=`` from the
    sentence is removed. Any additional leading whitespace belongs to the
    sentence itself and is preserved.
    """
    if not line.startswith("#"):
        return None
    key, sep, value = line[1:].partition("=")
    if not sep or key.strip() != "text":
        return None
    if value.startswith(" "):
        value = value[1:]
    return value


def iter_sentences(handle: TextIO) -> list[RawSentence]:
    sentences: list[RawSentence] = []
    text: str | None = None
    rows: list[list[str]] = []
    malformed = False

    def flush() -> None:
        nonlocal text, rows, malformed
        if text is not None or rows or malformed:
            sentences.append(RawSentence(text=text, rows=rows, malformed=malformed))
        text = None
        rows = []
        malformed = False

    for raw_line in handle:
        line = raw_line.removesuffix("\n").removesuffix("\r")
        if not line.strip():
            flush()
            continue
        if line.startswith("#"):
            comment_text = parse_text_comment(line)
            if comment_text is not None:
                text = comment_text
            continue
        cols = line.split("\t")
        if len(cols) < 4:
            malformed = True
            continue
        rows.append(cols)
    flush()
    return sentences


def parse_range(token_id: str) -> tuple[int, int] | None:
    if "-" not in token_id:
        return None
    left, right = token_id.split("-", 1)
    try:
        start = int(left)
        end = int(right)
    except ValueError as exc:
        raise ValueError(f"invalid multi-word token id: {token_id}") from exc
    if start < 1 or end < start:
        raise ValueError(f"invalid multi-word token range: {token_id}")
    return start, end


def select_surface_tokens(
    rows: list[list[str]],
) -> tuple[list[SurfaceToken], int, int]:
    """Keep surface rows, skipping empty nodes and MWT-covered components."""
    ranges: list[tuple[int, int]] = []
    for cols in rows:
        token_id = cols[0]
        if "." in token_id:
            continue
        token_range = parse_range(token_id)
        if token_range is not None:
            ranges.append(token_range)

    tokens: list[SurfaceToken] = []
    empty_nodes = 0
    covered_components = 0
    for cols in rows:
        token_id, form, upos = cols[0], cols[1], cols[3]
        if "." in token_id:
            empty_nodes += 1
            continue
        token_range = parse_range(token_id)
        if token_range is not None:
            tokens.append(SurfaceToken(form=form, upos=upos))
            continue
        try:
            position = int(token_id)
        except ValueError as exc:
            raise ValueError(f"invalid token id: {token_id}") from exc
        if any(start <= position <= end for start, end in ranges):
            covered_components += 1
            continue
        tokens.append(SurfaceToken(form=form, upos=upos))
    return tokens, empty_nodes, covered_components


def align_tokens(text: str, tokens: list[SurfaceToken]) -> list[SurfaceToken]:
    """Align exact FORM values in order against text, allowing whitespace gaps."""
    aligned: list[SurfaceToken] = []
    pos = 0
    for token in tokens:
        if not token.form.strip():
            raise AlignmentError("empty FORM")
        idx = text.find(token.form, pos)
        if idx < 0:
            raise AlignmentError("FORM not found")
        if any(not ch.isspace() for ch in text[pos:idx]):
            raise AlignmentError("non-whitespace text is not covered by a FORM")
        end = idx + len(token.form)
        aligned.append(
            SurfaceToken(form=token.form, upos=token.upos, start=idx, end=end)
        )
        pos = end
    if any(not ch.isspace() for ch in text[pos:]):
        raise AlignmentError("trailing non-whitespace text is not covered by a FORM")
    return aligned


def is_punctuation(token: SurfaceToken) -> bool:
    if token.upos == "PUNCT":
        return True
    if token.upos and token.upos != "_":
        return False
    return bool(token.form) and all(
        unicodedata.category(ch).startswith("P") for ch in token.form
    )


def byte_offsets(text: str) -> list[int]:
    offsets = [0]
    total = 0
    for ch in text:
        total += len(ch.encode("utf-8"))
        offsets.append(total)
    return offsets


def build_byte_spans(text: str, tokens: list[SurfaceToken]) -> list[list[int]]:
    """Build UTF-8 byte spans tiling text with single-space attachment."""
    char_spans: list[tuple[int, int]] = []
    cursor = 0
    for token in tokens:
        gap = text[cursor : token.start]
        attach_space = gap == " " and not is_punctuation(token)
        if gap and not attach_space:
            char_spans.append((cursor, token.start))
        token_start = cursor if attach_space else token.start
        char_spans.append((token_start, token.end))
        cursor = token.end
    if cursor < len(text):
        char_spans.append((cursor, len(text)))

    offsets = byte_offsets(text)
    return [[offsets[start], offsets[end]] for start, end in char_spans]


def convert_sentence(sentence: RawSentence) -> tuple[dict[str, object] | None, str, int, int]:
    """Convert one sentence.

    Returns ``(row, skip_reason, empty_nodes, covered_components)``.
    """
    empty_nodes = 0
    covered_components = 0
    if sentence.malformed:
        return None, "malformed", empty_nodes, covered_components
    if sentence.text is None:
        return None, "missing_text", empty_nodes, covered_components
    try:
        tokens, empty_nodes, covered_components = select_surface_tokens(sentence.rows)
        if not tokens:
            raise AlignmentError("sentence has no surface tokens")
        aligned = align_tokens(sentence.text, tokens)
    except (AlignmentError, ValueError):
        return None, "inconsistent", empty_nodes, covered_components

    return (
        {
            "text": sentence.text,
            "byte_spans": build_byte_spans(sentence.text, aligned),
            "okurigana_words": [],
            "noun_particles": [],
        },
        "",
        empty_nodes,
        covered_components,
    )


def convert_file(
    path: Path, limit: int | None
) -> tuple[str, list[dict[str, object]], ConvertStats]:
    name = treebank_name(path)
    stats = ConvertStats()
    rows_out: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as handle:
        sentences = iter_sentences(handle)

    for sentence in sentences:
        stats.sentences += 1
        row, skip_reason, empty_nodes, covered_components = convert_sentence(sentence)
        stats.empty_nodes_skipped += empty_nodes
        stats.mwt_components_skipped += covered_components
        if row is None:
            if skip_reason == "missing_text":
                stats.skipped_missing_text += 1
            elif skip_reason == "malformed":
                stats.skipped_malformed += 1
            else:
                stats.skipped_inconsistent += 1
            continue
        if limit is None or len(rows_out) < limit:
            row["treebank"] = name
            rows_out.append(row)
    stats.rows = len(rows_out)
    return name, rows_out, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert UD CoNLL-U test files to boundary gold JSONL.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        metavar="CONLLU",
        help="Local <name>-ud-test.conllu file; repeatable.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
        help="Destination JSONL file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Deterministically cap emitted rows per treebank.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")

    all_rows: list[dict[str, object]] = []
    for path in args.inputs:
        try:
            name, rows, stats = convert_file(path, args.limit)
        except OSError as exc:
            sys.exit(f"{path}: {exc}")
        all_rows.extend(rows)
        print(
            f"{name}: rows={stats.rows} sentences={stats.sentences} "
            f"skipped_inconsistent={stats.skipped_inconsistent} "
            f"skipped_missing_text={stats.skipped_missing_text} "
            f"skipped_malformed={stats.skipped_malformed} "
            f"empty_nodes_skipped={stats.empty_nodes_skipped} "
            f"mwt_components_skipped={stats.mwt_components_skipped}",
            file=sys.stderr,
        )

    try:
        with args.output.open("w", encoding="utf-8") as out:
            for row in all_rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError as exc:
        sys.exit(f"{args.output}: {exc}")
    print(f"wrote {len(all_rows)} rows -> {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
