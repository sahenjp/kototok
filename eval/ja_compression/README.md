# Japanese compression model evaluation

This directory contains the portable offline recipe for the opt-in Japanese
compression model `models/kototok_ja_dp262k.ktok2`. The model is not selected
implicitly: load it through the native `Model::load_auto` path and encode with
`Tokenizer::encode_dp`; verify losslessness with `Tokenizer::decode`.

## Data prerequisites

The scripts never download data. They require these local inputs:

1. UTF-8 LF files `jnli_valid.txt` and `jsts_valid.txt`.
   Put both in `eval/ja_compression/data/jglue/`, or set `JGLUE_DIR` to the
   directory containing them. Each file must contain one validation-row string
   per LF-terminated line, in dataset order, with no trimming and no
   deduplication.
2. A model to score. The default is `models/kototok_ja_dp262k.ktok2`.
3. To reproduce the prose score in `FINAL_SCORE.txt`, provide
   `eval/artifacts_real/data/test_ja_prose.txt` or set `PROSE_FILE` to its path.
4. Retraining requires the local Japanese corpus at
   `eval/global_68/train_slices_balanced/jpn_Jpan.txt` and the prose file
   as a blocklist. Use `TRAIN_INPUT` and `PROSE_BLOCKLIST` to override these
   training inputs independently of scoring.
5. Rust/Cargo plus the crate dependencies in the local Cargo cache. Offline
   builds require a populated cache.

Create the two JGLUE LF files from the `shunk031/JGLUE` validation rows like
this. This preparation step requires the Python `datasets` package and network
access; the Rust training/scoring scripts do not.

```sh
python3 - <<'PY'
from pathlib import Path
from datasets import load_dataset

out = Path("eval/ja_compression/data/jglue")
out.mkdir(parents=True, exist_ok=True)
for cfg, name in (("JNLI", "jnli_valid.txt"), ("JSTS", "jsts_valid.txt")):
    ds = load_dataset("shunk031/JGLUE", cfg, split="validation")
    rows = []
    for example in ds:
        rows.append(example["sentence1"])
        rows.append(example["sentence2"])
    (out / name).write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(cfg, len(rows), "rows")
PY
```

The expected row counts are 4,868 for JNLI and 2,914 for JSTS. The LF bytes are
delimiters only. Spaces, empty middle rows if any, carriage returns, and all
other row bytes are part of the row and must not be normalized away.

## Evaluate a model

```sh
JGLUE_DIR=eval/ja_compression/data/jglue \
  eval/ja_compression/score_kototok_ja.sh models/kototok_ja_dp262k.ktok2
```

The score script performs an offline release build of `kototok` and the
`ja_compression_score` helper before executing either binary, so it does not
reuse a stale CLI. It honors `CARGO_TARGET_DIR` when locating build products.
Scratch logs are written under `target/ja-worker/` and temporary files under
`target/ja-worker/temp/`.

The `combined` result includes only JNLI and JSTS. When the default prose
file exists, the script passes it to the scorer as `--prose PATH`. The
`prose_single_document` result counts the entire UTF-8 file in one encoding,
including all newlines. Set `PROSE_FILE` to select a different file or
`PROSE_FILE=''` to score JGLUE alone. With no override and no default file,
the script scores JGLUE alone.

The scorer validates every requested input before printing any ratios. Missing,
empty or invalid UTF-8 input, zero total IDs, encoding errors and round-trip
failures cause a nonzero exit. Compare the score report with the reference
after removing elapsed time from both files.

```sh
sed '/^elapsed_secs:/d' eval/ja_compression/FINAL_SCORE.txt > target/expected-score.txt
sed '/^elapsed_secs:/d' target/ja-worker/score_latest.txt | cmp target/expected-score.txt -
```

## Encode text and repeat the prose benchmark

From the repository root, use the release CLI built by the scoring script.
The second command repeats the run recorded in `FINAL_BENCH_DP.json`.
Expect 373,190 bytes and 59,127 tokens. Timing and throughput vary by run.

```sh
export PATH="$(cd "${CARGO_TARGET_DIR:-target}/release" && pwd):$PATH"
kototok encode --model models/kototok_ja_dp262k.ktok2 --text '日本語を試す。' --mode dp --ids
kototok bench --model models/kototok_ja_dp262k.ktok2 --input eval/artifacts_real/data/test_ja_prose.txt --threads 1 --iters 3 --mode dp --json
```

## Retrain or regression-test training

Retraining is not needed to evaluate the checked model. To run the training
pipeline while preserving an existing model, override the output path and keep
it in ignored scratch space:

```sh
OUTPUT_MODEL=target/rebuilt.ktok2 \
JGLUE_DIR=eval/ja_compression/data/jglue \
  eval/ja_compression/train_kototok_ja_dp262k.sh
sha256sum target/rebuilt.ktok2 models/kototok_ja_dp262k.ktok2
cmp target/rebuilt.ktok2 models/kototok_ja_dp262k.ktok2
```

Both files should match the digest in `FINAL_SHA256.txt` and `cmp` should
exit with status 0. Compare the packaged model because packaging adds metadata.

The first positional argument is also accepted as the output path, but
`OUTPUT_MODEL` takes precedence. The train script builds `kototok` and all
helper examples offline, filters exact evaluation-row overlap from the training
corpus, trains a 262,144-entry UTF-8-valid vocabulary, and packages the result
with `Model::save_auto` metadata. The filter never prints evaluation text; it
prints aggregate counts only. It also refuses identical input/output paths and
checks line/byte conservation so a filter invocation cannot silently truncate
its input.

Run the Rust regression tests for the helper interfaces with:

```sh
cargo test --offline -p kototok-train --examples
```

These cover LF splitting without trimming, empty middle rows, empty files,
suffix and duplicate exact-overlap patterns, byte-preserving filter output,
same input/output rejection, and evaluator validation failures.

## Measured comparison

All three local measurements cover all 7,782 JNLI and JSTS validation rows
(178,061 Unicode characters). No rows were trimmed, deduplicated or excluded.
Prose is scored separately.

| tokenizer / model | token IDs | chars/token |
| --- | ---: | ---: |
| CTOK v5, 262,144 vocab | 79,737 | 2.233104 |
| `kototok_global_264k` DP | 85,748 | 2.076562 |
| `kototok_ja_dp262k` DP, 262,144 vocab | 63,816 | 2.790225 |

CTOK also emitted 29 codepoint payload items. Its 79,737 token IDs exclude
those extra items. The Japanese model used 19.97% fewer IDs than CTOK and
25.58% fewer than the global DP model, with zero encode errors and zero
round-trip failures.

Measured aggregate outputs and overlap-filter reports are preserved in
`FINAL_SCORE.txt`, `FINAL_INSPECT.txt`, `FINAL_SHA256.txt`,
`BASELINE_KOTOTOK_GLOBAL264K_SCORE.txt`, `OVERLAP_FILTER_REPORT.txt`,
`OVERLAP_REFILTER_CHECK.txt`, `REPRODUCTION_CHECK.txt`, `RESOURCE_CHECK.txt`,
and `FINAL_BENCH_DP.json`.
