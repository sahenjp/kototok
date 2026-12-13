#!/usr/bin/env bash
# Score a kototok model with native load_auto + encode_dp/decode and run the CLI smoke check.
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

MODEL="${1:-${MODEL:-models/kototok_ja_dp262k.ktok2}}"
JGLUE_DIR="${JGLUE_DIR:-eval/ja_compression/data/jglue}"
JNLI="$JGLUE_DIR/jnli_valid.txt"
JSTS="$JGLUE_DIR/jsts_valid.txt"

require_nonempty_file() {
  local path="$1"
  local description="$2"
  if [[ ! -s "$path" ]]; then
    echo "missing or empty $description: $path" >&2
    echo "prepare non-empty UTF-8 LF files; see eval/ja_compression/README.md" >&2
    exit 2
  fi
}

require_nonempty_file "$MODEL" "model"
require_nonempty_file "$JNLI" "JNLI validation LF file"
require_nonempty_file "$JSTS" "JSTS validation LF file"

prose_args=()
if [[ ! -v PROSE_FILE && -f eval/artifacts_real/data/test_ja_prose.txt ]]; then
  PROSE_FILE=eval/artifacts_real/data/test_ja_prose.txt
fi
if [[ -n "${PROSE_FILE:-}" ]]; then
  require_nonempty_file "$PROSE_FILE" "prose document"
  prose_args=(--prose "$PROSE_FILE")
fi

cargo build --release --offline -p kototok-cli --bin kototok -j "$JOBS"
cargo build --release --offline -p kototok-train --example ja_compression_score -j "$JOBS"

"$TARGET_DIR/release/examples/ja_compression_score" \
  --model "$MODEL" \
  --jnli "$JNLI" \
  --jsts "$JSTS" \
  "${prose_args[@]}" \
  | tee "$SCRATCH_DIR/score_latest.txt"

"$TARGET_DIR/release/kototok" inspect --model "$MODEL" \
  | tee "$SCRATCH_DIR/inspect_latest.txt"
