"""Filter held-out lines while preserving retained text and line endings."""

import sys
from pathlib import Path

from global_boundary_gold import normalize


def filter_corpus(block: Path, source: Path, output: Path) -> None:
    with block.open(encoding="utf-8") as rows:
        excluded = {normalize(row) for row in rows} - {""}
    if not excluded:
        raise ValueError("empty holdout")
    kept = removed = 0
    # Recognize bare CR as well as LF and CRLF, without translating the bytes.
    with source.open(encoding="utf-8", newline="") as rows, output.open(
        "x", encoding="utf-8", newline=""
    ) as out:
        for row in rows:
            key = normalize(row)
            if key in excluded:
                removed += 1
                continue
            out.write(row)
            kept += int(bool(key))
    if not kept:
        raise ValueError(f"empty filtered corpus: {source}")
    with output.open(encoding="utf-8") as rows:
        if any(normalize(row) in excluded for row in rows):
            raise ValueError(f"remaining holdout overlap: {output}")
    print(f"{output}: removed {removed}, kept {kept} nonblank rows, 0 matches")


if __name__ == "__main__":
    filter_corpus(*map(Path, sys.argv[1:]))
