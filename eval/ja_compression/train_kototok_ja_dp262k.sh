#!/usr/bin/env bash
# Reproduce the opt-in Japanese compression model offline from local training text.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

export CARGO_NET_OFFLINE=true
export RUSTC_WRAPPER=''
TARGET_DIR="${CARGO_TARGET_DIR:-target}"
SCRATCH_DIR="$ROOT/target/ja-worker"
export TMPDIR="$ROOT/target/ja-worker/temp"
JOBS="${CARGO_BUILD_JOBS:-4}"
mkdir -p "$TMPDIR" "$SCRATCH_DIR"

JGLUE_DIR="${JGLUE_DIR:-eval/ja_compression/data/jglue}"
JNLI="$JGLUE_DIR/jnli_valid.txt"
JSTS="$JGLUE_DIR/jsts_valid.txt"
TRAIN_INPUT="${TRAIN_INPUT:-eval/global_68/train_slices_balanced/jpn_Jpan.txt}"
PROSE_BLOCKLIST="${PROSE_BLOCKLIST:-eval/artifacts_real/data/test_ja_prose.txt}"
OUTPUT_MODEL="${OUTPUT_MODEL:-${1:-models/kototok_ja_dp262k.ktok2}}"

require_nonempty_file() {
  local path="$1"
  local description="$2"
  if [[ ! -s "$path" ]]; then
    echo "missing or empty $description: $path" >&2
    echo "prepare the data prerequisites in eval/ja_compression/README.md" >&2
    exit 2
  fi
}

require_nonempty_file "$JNLI" "JNLI validation LF file"
require_nonempty_file "$JSTS" "JSTS validation LF file"
require_nonempty_file "$TRAIN_INPUT" "Japanese training corpus"
require_nonempty_file "$PROSE_BLOCKLIST" "prose blocklist"

cargo build --release --offline -p kototok-cli --bin kototok -j "$JOBS"
cargo build --release --offline -p kototok-train \
  --example ja_compression_filter \
  --example ja_compression_package \
  --example ja_compression_score \
  -j "$JOBS"

FILTER="$TARGET_DIR/release/examples/ja_compression_filter"
PACKAGE="$TARGET_DIR/release/examples/ja_compression_package"
CLI="$TARGET_DIR/release/kototok"
FILTERED="$SCRATCH_DIR/jpn_Jpan.filtered.txt"
SCRATCH_MODEL="$SCRATCH_DIR/kototok_ja_dp262k_scratch.ktok2"

# Evaluation text is used only as a byte-exact blocklist. Rows are split on LF;
# no row text is printed or inspected. Any training line containing a non-empty
# unique JNLI/JSTS/prose evaluation row as an exact substring is dropped.
"$FILTER" \
  --input "$TRAIN_INPUT" \
  --output "$FILTERED" \
  --blocklist "$JNLI" \
  --blocklist "$JSTS" \
  --blocklist "$PROSE_BLOCKLIST" \
  > "$SCRATCH_DIR/filter_jpn.report.txt"

# Compression-oriented, unconstrained UTF-8 atomic BPE: no ACSG/BEG/picky
# gates and no effective Phase-2 NPMI floor. Phase 2 supplies cross-script and
# noun+particle/auxiliary surface ngrams that the DP encoder can tile exactly.
"$CLI" train \
  --input "$FILTERED" \
  --output "$SCRATCH_MODEL" \
  --format ktok-v2 \
  --vocab-size 262144 \
  --preset asym-no-acsg \
  --beta 0 \
  --picky-enabled 0 \
  --beg-strength 0 \
  --phase1-ratio 0.40 \
  --phase2-min-npmi=-100 \
  --phase2-min-npmi-ascii=-100 \
  --phase2-min-npmi-okuri=-100 \
  --phase2-ascii-quota 1.0 \
  --min-pair-freq 3 \
  --min-char-freq 2 \
  --min-segment-freq 1 \
  --phase2-max-seg 16 \
  --threads 4 \
  > "$SCRATCH_DIR/train_jpn262k_p040.log" 2>&1

# Keep the stock runtime segment window (64). Packaging only writes descriptive
# metadata and validates the active-vocab/UTF-8 invariants before serialization.
"$PACKAGE" \
  --input "$SCRATCH_MODEL" \
  --output "$OUTPUT_MODEL" \
  --name kototok_ja_dp262k \
  --max-segment-chunks 64 \
  --max-active-vocab 262144 \
  > "$SCRATCH_DIR/package_final.report.txt"

echo "wrote $OUTPUT_MODEL"
