#!/usr/bin/env python3
"""Build a 68-domain multilingual + math + code training corpus and evaluation slices.

The assembled corpus excludes nonblank lines matching any evaluation domain
under NFC normalization with whitespace collapsed. Cached slices are raw inputs
and may overlap. This does not exclude substrings or near duplicates.

Sources (all public, ungated HuggingFace datasets):
- English-Edu: HuggingFaceFW/fineweb-edu (sample/10BT shard 0 train, shard 1 eval)
- 57 languages (jpn_Jpan .. swh_Latn): HuggingFaceFW/fineweb-2 (train and test, or a train prefix for evaluation)
- Mathematics: HuggingFaceTB/finemath (finemath-4plus shard 0 train, shard 1 eval)
- 9 Code languages: bigcode/the-stack-smol-xl (prefix eval vs subsequent docs train)

Uses HTTP Range reads on Parquet files so only the required row groups are transferred.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any


LANGS_57 = [
    "jpn_Jpan", "cmn_Hani", "kor_Hang", "rus_Cyrl", "deu_Latn", "spa_Latn",
    "fra_Latn", "ita_Latn", "por_Latn", "pol_Latn", "nld_Latn", "ind_Latn",
    "vie_Latn", "fas_Arab", "arb_Arab", "tur_Latn", "tha_Thai", "ukr_Cyrl",
    "ell_Grek", "ces_Latn", "swe_Latn", "hun_Latn", "ron_Latn", "nob_Latn",
    "dan_Latn", "bul_Cyrl", "fin_Latn", "hin_Deva", "ben_Beng", "slk_Latn",
    "heb_Hebr", "lit_Latn", "bos_Latn", "slv_Latn", "ekk_Latn", "cat_Latn",
    "tam_Taml", "hrv_Latn", "lvs_Latn", "zsm_Latn", "azj_Latn", "srp_Cyrl",
    "kat_Geor", "npi_Deva", "mar_Deva", "mal_Mlym", "kaz_Cyrl", "urd_Arab",
    "als_Latn", "mkd_Cyrl", "tel_Telu", "kan_Knda", "mya_Mymr", "guj_Gujr",
    "khm_Khmr", "lao_Laoo", "swh_Latn",
]

CODE_9 = [
    ("Code-Python", "python", 320_000, 7_000_000),
    ("Code-C", "c", 160_000, 4_500_000),
    ("Code-C++", "c++", 140_000, 4_500_000),
    ("Code-Rust", "rust", 140_000, 4_500_000),
    ("Code-Java", "java", 260_000, 5_500_000),
    ("Code-JavaScript", "javascript", 200_000, 5_000_000),
    ("Code-Go", "go", 180_000, 4_500_000),
    ("Code-HTML", "html", 160_000, 4_500_000),
    ("Code-SQL", "sql", 180_000, 4_500_000),
]

EVAL_BYTES_LANG = {
    "jpn_Jpan": 700_000,
    "cmn_Hani": 700_000,
    "kor_Hang": 450_000,
}
DEFAULT_EVAL_BYTES_LANG = 90_000

TRAIN_BYTES_LANG = {
    "jpn_Jpan": 20_000_000,  # supplemented with 14MB local jawiki -> 34MB total JA
    "cmn_Hani": 26_000_000,
    "kor_Hang": 20_000_000,
}
DEFAULT_TRAIN_BYTES_LANG = 2_200_000

# Tier-1 balanced global mixture.
BALANCED_TRAIN_BYTES_LANG = {
    "cmn_Hani": 155_000_000,  # ~120MB Simplified + ~35MB Traditional
    "jpn_Jpan": 142_000_000,  # + 8MB jawiki -> 150MB total JA
    "kor_Hang": 64_000_000,
    "ben_Beng": 45_000_000,
    "tha_Thai": 32_000_000,
    "hin_Deva": 26_000_000,
    "rus_Cyrl": 25_000_000,
    "deu_Latn": 23_000_000,
    "tam_Taml": 21_500_000,
    "arb_Arab": 21_000_000,
    "mar_Deva": 16_000_000,
    "spa_Latn": 15_500_000,
    "por_Latn": 15_000_000,
    "fra_Latn": 14_500_000,
    "nld_Latn": 14_000_000,
    "kat_Geor": 11_800_000,
    "tur_Latn": 11_000_000,
    "swh_Latn": 10_500_000,
    "ell_Grek": 10_500_000,
    "ind_Latn": 10_000_000,
    "ukr_Cyrl": 10_000_000,
    "ita_Latn": 10_000_000,
    "ces_Latn": 9_500_000,
    "mkd_Cyrl": 9_000_000,
    "kaz_Cyrl": 9_000_000,
    "pol_Latn": 9_000_000,
    "heb_Hebr": 9_000_000,
    "lit_Latn": 9_000_000,
    "tel_Telu": 8_500_000,
    "fas_Arab": 8_500_000,
    "slk_Latn": 8_500_000,
    "bos_Latn": 8_500_000,
    "fin_Latn": 8_500_000,
    "hun_Latn": 8_000_000,
    "lvs_Latn": 8_000_000,
    "azj_Latn": 8_000_000,
    "ekk_Latn": 7_800_000,
    "zsm_Latn": 7_500_000,
    "guj_Gujr": 7_500_000,
    "vie_Latn": 7_500_000,
    "mal_Mlym": 7_200_000,
    "slv_Latn": 7_000_000,
    "als_Latn": 6_800_000,
    "ron_Latn": 6_800_000,
    "swe_Latn": 6_800_000,
    "urd_Arab": 6_500_000,
    "hrv_Latn": 5_800_000,
    "npi_Deva": 5_200_000,
    "bul_Cyrl": 5_200_000,
    "srp_Cyrl": 5_000_000,
    "kan_Knda": 5_000_000,
    "dan_Latn": 4_800_000,
    "nob_Latn": 4_800_000,
    "cat_Latn": 4_500_000,
}

ENGLISH_EVAL_BYTES = 1_100_000
ENGLISH_TRAIN_BYTES = 24_000_000
MATH_EVAL_BYTES = 850_000
MATH_TRAIN_BYTES = 18_000_000

# Reproducibility pins verified through the Hugging Face API and byte-range
# probes on 2026-12-15. They pin future downloads only; they are not
# retroactive provenance for existing caches or previously trained models.
FINEWEB2_REVISION = "af9c13333eb981300149d5ca60a8e9d659b276b9"
FINEWEB_EDU_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEMATH_REVISION = "e92b25a616738fe95dc186b64dfb19f9c8525594"
THE_STACK_SMOL_XL_REVISION = "e782ebf35c7e4cafccb08ca680b0a76706533067"

CMN_BALANCED_MIN_BYTES = 130_000_000
CMN_TRADITIONAL_CAP_BYTES = 36_000_000


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP Range requests for Parquet reading."""

    def __init__(self, url: str, timeout: int = 45) -> None:
        import requests

        self.url = url
        self.timeout = timeout
        self.sess = requests.Session()
        h = self.sess.head(url, allow_redirects=True, timeout=timeout)
        h.raise_for_status()
        self.url = h.url
        self.size = int(h.headers["Content-Length"])
        self.pos = 0
        self.bytes_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b: Any) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        for attempt in range(4):
            try:
                r = self.sess.get(
                    self.url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=self.timeout,
                )
                r.raise_for_status()
                data = r.content
                n = len(data)
                b[:n] = data
                self.pos += n
                self.bytes_fetched += n
                return n
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return 0


def read_parquet_texts(
    url: str,
    target_bytes: int,
    column: str = "text",
    skip_docs: int = 0,
    max_doc_bytes: int = 120_000,
) -> tuple[list[str], int]:
    """Stream text documents from a remote Parquet file up to `target_bytes`."""
    import pyarrow.parquet as pq

    raw = HttpRangeFile(url)
    pf = pq.ParquetFile(io.BufferedReader(raw, buffer_size=256 * 1024))
    docs: list[str] = []
    total = 0
    seen = 0
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=[column])
        for val in tbl[column].to_pylist():
            if not isinstance(val, str) or not val.strip():
                continue
            seen += 1
            if seen <= skip_docs:
                continue
            b = val.encode("utf-8", errors="ignore")
            if len(b) > max_doc_bytes:
                val = b[:max_doc_bytes].decode("utf-8", errors="ignore")
                b = val.encode("utf-8")
            docs.append(val)
            total += len(b) + 1
            if total >= target_bytes:
                return docs, seen
    return docs, seen


def write_docs(path: Path, docs: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(d)
            if not d.endswith("\n"):
                f.write("\n")
    tmp.replace(path)
    return path.stat().st_size


def fetch_fineweb2_lang(
    lang: str,
    eval_dir: Path,
    train_dir: Path,
    train_bytes_map: dict[str, int] | None = None,
) -> str:
    ev_path = eval_dir / f"{lang}.txt"
    tr_path = train_dir / f"{lang}.txt"
    ev_target = EVAL_BYTES_LANG.get(lang, DEFAULT_EVAL_BYTES_LANG)
    tb_map = train_bytes_map if train_bytes_map is not None else TRAIN_BYTES_LANG
    tr_target = tb_map.get(lang, DEFAULT_TRAIN_BYTES_LANG)

    if ev_path.is_file() and ev_path.stat().st_size >= ev_target * 0.5 and tr_path.is_file() and tr_path.stat().st_size >= tr_target * 0.85:
        return f"cached {lang} (ev={ev_path.stat().st_size//1024}KB tr={tr_path.stat().st_size//1024}KB)"

    base = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/{FINEWEB2_REVISION}/data/{lang}"
    train_url = f"{base}/train/000_00000.parquet"
    test_url = f"{base}/test/000_00000.parquet"

    split_path = ev_path.with_suffix(".split.json")
    skip_train = 0
    if ev_path.is_file() and ev_path.stat().st_size >= ev_target * 0.5:
        ev_sz = ev_path.stat().st_size
        # Older caches lack provenance. Assembly still filters their actual lines.
        if split_path.is_file():
            try:
                split = json.loads(split_path.read_text(encoding="utf-8"))
                if (
                    split["eval_sha256"] == hashlib.sha256(ev_path.read_bytes()).hexdigest()
                    and isinstance(split["skip_train"], int)
                    and split["skip_train"] >= 0
                ):
                    skip_train = split["skip_train"]
            except (OSError, json.JSONDecodeError, KeyError, TypeError):
                pass
    else:
        import requests

        try:
            ev_docs, _ = read_parquet_texts(test_url, ev_target)
        except requests.HTTPError as exc:
            if getattr(exc.response, "status_code", None) != 404:
                raise
            # Only a missing test shard may use the disjoint train prefix.
            ev_docs, skip_train = read_parquet_texts(train_url, ev_target)
        ev_sz = write_docs(ev_path, ev_docs)
        write_docs(split_path, [json.dumps({
            "eval_sha256": hashlib.sha256(ev_path.read_bytes()).hexdigest(),
            "skip_train": skip_train,
        })])

    tr_docs, _ = read_parquet_texts(train_url, tr_target, skip_docs=skip_train)
    # If shard 0 was smaller than tr_target, pull subsequent shards
    shard_idx = 1
    while sum(len(d.encode()) for d in tr_docs) < tr_target * 0.85 and shard_idx <= 6:
        try:
            rem = tr_target - sum(len(d.encode()) for d in tr_docs)
            more, _ = read_parquet_texts(f"{base}/train/000_{shard_idx:05d}.parquet", rem)
            if not more:
                break
            tr_docs.extend(more)
            shard_idx += 1
        except Exception:
            break
    # For large cmn_Hani balanced targets, keep Simplified Chinese dominant (~78%)
    # while retaining strong Traditional Chinese coverage (~35MB) so both scripts excel.
    if lang == "cmn_Hani" and tr_target >= CMN_BALANCED_MIN_BYTES:
        simp_chars = set("这国发经为们时进说还")
        trad_chars = set("這國發經為們時進說還")
        trad_cap = CMN_TRADITIONAL_CAP_BYTES
        kept: list[str] = []
        trad_bytes = 0
        kept_bytes = 0
        for d in tr_docs:
            b = len(d.encode("utf-8")) + 1
            sc = sum(1 for c in d[:1000] if c in simp_chars)
            tc = sum(1 for c in d[:1000] if c in trad_chars)
            if tc > sc:
                if trad_bytes < trad_cap:
                    kept.append(d)
                    trad_bytes += b
                    kept_bytes += b
            else:
                kept.append(d)
                kept_bytes += b
        # Continue at the first unread shard if trimming Traditional left room;
        # restarting an already consumed shard would duplicate documents.
        if kept_bytes < tr_target * 0.92 and shard_idx <= 6:
            try:
                more, _ = read_parquet_texts(
                    f"{base}/train/000_{shard_idx:05d}.parquet", int((tr_target - kept_bytes) * 1.6)
                )
                for d in more:
                    if kept_bytes >= tr_target:
                        break
                    sc = sum(1 for c in d[:1000] if c in simp_chars)
                    tc = sum(1 for c in d[:1000] if c in trad_chars)
                    if sc >= tc:
                        kept.append(d)
                        kept_bytes += len(d.encode("utf-8")) + 1
            except Exception:
                pass
        tr_docs = kept
    tr_sz = write_docs(tr_path, tr_docs)
    return f"ok {lang} (ev={ev_sz//1024}KB tr={tr_sz//1024}KB)"


def fetch_english_edu(eval_dir: Path, train_dir: Path) -> str:
    ev_path = eval_dir / "English-Edu.txt"
    tr_path = train_dir / "English-Edu.txt"
    if ev_path.is_file() and tr_path.is_file() and tr_path.stat().st_size >= ENGLISH_TRAIN_BYTES * 0.8:
        return f"cached English-Edu (ev={ev_path.stat().st_size//1024}KB tr={tr_path.stat().st_size//1024}KB)"
    base = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/{FINEWEB_EDU_REVISION}/sample/10BT"
    ev_docs, _ = read_parquet_texts(f"{base}/001_00000.parquet", ENGLISH_EVAL_BYTES)
    tr_docs, _ = read_parquet_texts(f"{base}/000_00000.parquet", ENGLISH_TRAIN_BYTES)
    return f"ok English-Edu (ev={write_docs(ev_path, ev_docs)//1024}KB tr={write_docs(tr_path, tr_docs)//1024}KB)"


def fetch_math(eval_dir: Path, train_dir: Path) -> str:
    ev_path = eval_dir / "Mathematics.txt"
    tr_path = train_dir / "Mathematics.txt"
    if ev_path.is_file() and tr_path.is_file() and tr_path.stat().st_size >= MATH_TRAIN_BYTES * 0.8:
        return f"cached Mathematics (ev={ev_path.stat().st_size//1024}KB tr={tr_path.stat().st_size//1024}KB)"
    base = f"https://huggingface.co/datasets/HuggingFaceTB/finemath/resolve/{FINEMATH_REVISION}/finemath-4plus"
    ev_docs, _ = read_parquet_texts(f"{base}/train-00001-of-00064.parquet", MATH_EVAL_BYTES)
    tr_docs, _ = read_parquet_texts(f"{base}/train-00000-of-00064.parquet", MATH_TRAIN_BYTES)
    return f"ok Mathematics (ev={write_docs(ev_path, ev_docs)//1024}KB tr={write_docs(tr_path, tr_docs)//1024}KB)"


def fetch_code_lang(domain: str, folder: str, ev_target: int, tr_target: int, eval_dir: Path, train_dir: Path) -> str:
    ev_path = eval_dir / f"{domain}.txt"
    tr_path = train_dir / f"{domain}.txt"
    if ev_path.is_file() and tr_path.is_file() and tr_path.stat().st_size >= tr_target * 0.8:
        return f"cached {domain} (ev={ev_path.stat().st_size//1024}KB tr={tr_path.stat().st_size//1024}KB)"

    url = f"https://huggingface.co/datasets/bigcode/the-stack-smol-xl/resolve/{THE_STACK_SMOL_XL_REVISION}/data/{folder}/data.json"
    ev_docs: list[str] = []
    tr_docs: list[str] = []
    ev_bytes = 0
    tr_bytes = 0
    import requests

    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        for raw_line in r.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            try:
                obj = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            text = obj.get("content") or obj.get("code") or obj.get("text") or ""
            if not text.strip():
                continue
            b = text.encode("utf-8", errors="ignore")
            if len(b) > 80_000:
                text = b[:80_000].decode("utf-8", errors="ignore")
                b = text.encode("utf-8")
            if ev_bytes < ev_target:
                ev_docs.append(text)
                ev_bytes += len(b) + 1
            elif tr_bytes < tr_target:
                tr_docs.append(text)
                tr_bytes += len(b) + 1
            else:
                break
    return f"ok {domain} (ev={write_docs(ev_path, ev_docs)//1024}KB tr={write_docs(tr_path, tr_docs)//1024}KB)"


def domain_names() -> list[str]:
    return ["English-Edu", "Mathematics", *(item[0] for item in CODE_9), *LANGS_57]


def exclusion_key(line: str) -> str:
    """Canonical key used for every held-out row comparison."""
    return unicodedata.normalize("NFC", " ".join(line.split()))


def copy_filtered_rows(source: Path, out: Any, held_out: set[str], cap: int | None) -> int:
    """Write whole UTF-8 lines only. The cap applies to the source prefix."""
    kept = 0
    with source.open(encoding="utf-8", newline="") as stream:
        for line in stream:
            data = line.encode("utf-8")
            if cap is not None:
                if len(data) > cap:
                    break
                cap -= len(data)
            key = exclusion_key(line)
            if key and key in held_out:
                continue
            out.write(data)
            if not data.endswith(b"\n"):
                out.write(b"\n")
            if key:
                kept += 1
    return kept


def assemble_train_corpus(
    train_dir: Path,
    out_file: Path,
    jawiki_extra: Path | None,
    jawiki_bytes: int = 14_000_000,
    max_bytes_map: dict[str, int] | None = None,
    *,
    eval_dir: Path | None = None,
) -> int:
    """Filter raw slices at assembly, including cache hits and balanced hardlinks."""
    if eval_dir is None:
        eval_dir = train_dir.parent / "eval"
    with tempfile.TemporaryDirectory(dir=out_file.parent) as staging:
        tmp = Path(staging) / "corpus"
        held_out = set()
        for domain in domain_names():
            rows = set()
            with (eval_dir / f"{domain}.txt").open(encoding="utf-8") as stream:
                for line in stream:
                    key = exclusion_key(line)
                    if key:
                        rows.add(key)
            if not rows:
                raise ValueError(f"{domain}: empty evaluation slice")
            held_out.update(rows)
        with tmp.open("wb") as out:
            for domain in sorted(domain_names()):
                name = f"{domain}.txt"
                cap = max_bytes_map.get(domain) if max_bytes_map else None
                if not copy_filtered_rows(train_dir / name, out, held_out, cap):
                    raise ValueError(f"{domain}: no training rows after filtering and byte cap")
            if jawiki_extra is not None:
                if not jawiki_extra.is_file():
                    raise FileNotFoundError(
                        f"requested jawiki corpus not found: {jawiki_extra} (use --no-jawiki to disable it)"
                    )
                if jawiki_bytes > 0 and not copy_filtered_rows(jawiki_extra, out, held_out, jawiki_bytes):
                    raise ValueError("jawiki: no training rows after filtering and byte cap")
            total = out.tell()
        tmp.replace(out_file)
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("eval/global_68"))
    ap.add_argument("--workers", type=int, default=8)
    jawiki_group = ap.add_mutually_exclusive_group()
    jawiki_group.add_argument(
        "--jawiki",
        type=Path,
        default=Path("eval/artifacts_real/data/train_corpus_jw.txt"),
        help="Additional jawiki training corpus; the file must exist when requested",
    )
    jawiki_group.add_argument(
        "--no-jawiki", action="store_true", help="Explicitly disable the additional jawiki corpus"
    )
    ap.add_argument("--balanced", action="store_true", help="Build Tier-1 balanced 68-domain corpus")
    args = ap.parse_args()
    if not args.no_jawiki and not args.jawiki.is_file():
        ap.error(f"--jawiki file not found: {args.jawiki} (use --no-jawiki to disable it)")

    eval_dir = args.out_dir / "eval"
    train_dir = args.out_dir / ("train_slices_balanced" if args.balanced else "train_slices")
    eval_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    # In balanced mode, reuse existing unchanged slices from train_slices/ via hardlink/copy
    if args.balanced:
        base_train = args.out_dir / "train_slices"
        if base_train.is_dir():
            for domain in domain_names():
                src = base_train / f"{domain}.txt"
                if not src.is_file():
                    continue
                dst = train_dir / src.name
                if not dst.exists():
                    lang_key = src.stem
                    need = BALANCED_TRAIN_BYTES_LANG.get(lang_key, DEFAULT_TRAIN_BYTES_LANG)
                    if lang_key not in BALANCED_TRAIN_BYTES_LANG or src.stat().st_size >= need * 0.85:
                        os.link(src, dst)

    train_map = BALANCED_TRAIN_BYTES_LANG if args.balanced else TRAIN_BYTES_LANG
    t0 = time.time()
    tasks: list[tuple[str, Any, tuple[Any, ...]]] = [
        ("English-Edu", fetch_english_edu, (eval_dir, train_dir)),
        ("Mathematics", fetch_math, (eval_dir, train_dir)),
    ]
    for domain, folder, ev_b, tr_b in CODE_9:
        tasks.append((domain, fetch_code_lang, (domain, folder, ev_b, tr_b, eval_dir, train_dir)))
    for lang in LANGS_57:
        tasks.append((lang, fetch_fineweb2_lang, (lang, eval_dir, train_dir, train_map)))

    ok = 0
    failed: list[tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fn, *fargs): name for name, fn, fargs in tasks}
        for fut in concurrent.futures.as_completed(futs):
            name = futs[fut]
            try:
                msg = fut.result()
                ok += 1
                print(f"[{ok:2d}/{len(tasks)}] {msg}", flush=True)
            except Exception as e:
                failed.append((name, str(e)))
                print(f"[ERR] {name}: {e}", file=sys.stderr, flush=True)

    if failed:
        print(f"FAILED {len(failed)} domains: {failed}", file=sys.stderr)
        sys.exit(1)

    train_out = args.out_dir / ("train_global_68_balanced.txt" if args.balanced else "train_global_68.txt")
    jawiki_bytes = 8_000_000 if args.balanced else 14_000_000
    total_train = assemble_train_corpus(
        train_dir,
        train_out,
        None if args.no_jawiki else args.jawiki,
        eval_dir=eval_dir,
        jawiki_bytes=jawiki_bytes,
        max_bytes_map=train_map if args.balanced else None,
    )
    total_eval = sum((eval_dir / f"{name}.txt").stat().st_size for name in domain_names())
    print(
        f"DONE in {time.time()-t0:.1f}s: {len(tasks)} domains built | "
        f"eval={total_eval/1e6:.2f}MB | train={total_train/1e6:.2f}MB -> {train_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
