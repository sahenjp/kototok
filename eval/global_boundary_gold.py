#!/usr/bin/env python3
"""Annotate the global training slices for tagged boundary refinement.

Japanese uses Sudachi SplitMode.C. Other languages use ICU word boundaries
(including dictionary-based segmentation for scripts such as Thai and Han).
Pass all available holdout files to exclude their exact normalized lines.
"""

from __future__ import annotations

import argparse
import ctypes as c
import ctypes.util
import json
import random
import re
import unicodedata
from pathlib import Path

from gold_unidic import is_okuri


class IcuWordBreaks:
    """Read native UTF-8 byte offsets through ICU's UText interface."""

    def __init__(self):
        name = ctypes.util.find_library("icuuc")
        if name is None:
            raise RuntimeError("ICU's libicuuc is required")
        lib = c.CDLL(name)
        version = re.search(r"(?:\.so\.|\.)(\d+)(?:\.dylib)?$", name)

        def bind(symbol, result, *arguments):
            func = getattr(lib, symbol, None)
            if func is None and version:
                func = getattr(lib, f"{symbol}_{version[1]}")
            func.restype = result
            func.argtypes = arguments
            return func

        ptr, integer, error = c.c_void_p, c.c_int32, c.POINTER(c.c_int32)
        self.open = bind("ubrk_open", ptr, integer, c.c_char_p, ptr, integer, error)
        self.close = bind("ubrk_close", None, ptr)
        self.open_text = bind("utext_openUTF8", ptr, ptr, c.c_char_p, c.c_int64, error)
        self.close_text = bind("utext_close", ptr, ptr)
        self.set_text = bind("ubrk_setUText", None, ptr, ptr, error)
        self.first = bind("ubrk_first", integer, ptr)
        self.next = bind("ubrk_next", integer, ptr)
        self.status = bind("ubrk_getRuleStatus", integer, ptr)

    def spans(self, raw: bytes):
        err = c.c_int32()
        it = self.open(1, b"root", None, 0, c.byref(err))  # UBRK_WORD
        if err.value > 0:
            raise RuntimeError(f"ICU could not open word iterator ({err.value})")
        utext = None
        try:
            err.value = 0
            utext = self.open_text(None, raw, len(raw), c.byref(err))
            if err.value <= 0:
                self.set_text(it, utext, c.byref(err))
            if err.value > 0:
                raise RuntimeError(f"ICU could not read UTF-8 text ({err.value})")
            start = self.first(it)
            while (end := self.next(it)) >= 0:
                yield start, end, self.status(it) >= 100  # UBRK_WORD_NUMBER et seq.
                start = end
        finally:
            self.close(it)
            if utext:
                self.close_text(utext)


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def japanese_row(text, segmenter, mode):
    morphemes = segmenter.tokenize(text, mode)
    spans, oku, particles = [], [], []
    offset = 0
    previous_noun = False
    for morpheme in morphemes:
        surface = morpheme.surface()
        end = offset + len(surface.encode("utf-8"))
        pos = morpheme.part_of_speech()[0]
        if not surface.isspace():
            spans.append([offset, end])
        if is_okuri(surface):
            oku.append({"byte_span": [offset, end]})
        if previous_noun and pos == "助詞" and len(surface) <= 2:
            particles.append({"boundary_byte": offset})
        offset = end
        previous_noun = pos == "名詞"
    return dict(text=text, byte_spans=spans, okurigana_words=oku, noun_particles=particles)


def word_row(text: str, breaks: IcuWordBreaks, attach_space: bool):
    raw = text.encode("utf-8")
    spans = []
    boundaries = set()
    single_space = False
    for start, end, lexical in breaks.spans(raw):
        if lexical:
            if attach_space and single_space:
                start -= 1
            spans.append([start, end])
            boundaries.update((start, end))
        single_space = raw[start:end] == b" "
    boundaries.difference_update((0, len(raw)))
    return dict(text=text, byte_spans=spans, word_boundaries=sorted(boundaries))


def sample_lines(path: Path, limit: int, excluded: set[str]) -> list[str]:
    rng = random.Random(path.stem)
    sample = []
    seen = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not 20 <= len(line) <= 512 or normalize(line) in excluded:
                continue
            if sum(ch.isalpha() for ch in line) < 10:
                continue
            seen += 1
            if len(sample) < limit:
                sample.append(line)
            elif (index := rng.randrange(seen)) < limit:
                sample[index] = line
    return list(dict.fromkeys(sample))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lines-per-domain", type=int, default=1000)
    parser.add_argument("--ja-lines", type=int)
    args = parser.parse_args()
    ja_lines = args.lines_per_domain if args.ja_lines is None else args.ja_lines
    if min(args.lines_per_domain, ja_lines) <= 0:
        parser.error("line limits must be positive")
    sources = sorted(args.train_dir.glob("*.txt"))
    if not sources:
        parser.error(f"no training slices in {args.train_dir}")

    from sudachipy import dictionary, tokenizer

    excluded = set()
    for path in args.holdout:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    text = json.loads(line)["text"] if path.suffix == ".jsonl" else line
                    excluded.add(normalize(text))
    breaks = IcuWordBreaks()
    sudachi = dictionary.Dictionary().tokenizer()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "ja.jsonl").open("w", encoding="utf-8") as ja_file, (
        args.output_dir / "words.jsonl"
    ).open("w", encoding="utf-8") as word_file:
        for source in sources:
            domain = source.stem
            if domain.startswith("Code-") or domain == "Mathematics":
                continue
            lines = sample_lines(
                source, ja_lines if domain == "jpn_Jpan" else args.lines_per_domain, excluded
            )
            for text in lines:
                if domain == "jpn_Jpan":
                    row = japanese_row(text, sudachi, tokenizer.Tokenizer.SplitMode.C)
                    target = ja_file
                else:
                    row = word_row(text, breaks, attach_space=domain != "cmn_Hani")
                    target = word_file
                print(json.dumps(row, ensure_ascii=False), file=target)
            print(domain, len(lines))


if __name__ == "__main__":
    main()
