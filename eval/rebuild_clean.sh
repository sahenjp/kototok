#!/usr/bin/env bash
# Usage: eval/rebuild_clean.sh NEW_OUTPUT_DIR [--filter-only|--full]
set -euo pipefail
export LC_ALL=C RAYON_NUM_THREADS=4

if (( $# < 1 || $# > 2 )) || [[ -z $1 || $1 == -* || ( $# == 2 && $2 != --filter-only && $2 != --full ) ]]; then
    echo "Usage: $0 NEW_OUTPUT_DIR [--filter-only|--full]" >&2
    exit 2
fi
out=$1
[[ $out == /* ]] || out=$PWD/$out
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
p=eval/artifacts_real/data
shopt -s nullglob
tests=("$p"/test_*.txt)
domains=(eval/global_68/eval/*.txt)
jglue=(eval/ja_compression/data/jglue/*.txt)
if (( ${#tests[@]} == 0 || ${#domains[@]} != 68 || ${#jglue[@]} == 0 )); then
    echo "Expected test files, 68 domains and JGLUE files. Found ${#tests[@]}, ${#domains[@]}, ${#jglue[@]}." >&2
    exit 1
fi

mkdir -- "$out"
gold=$out/gold.txt
block=$out/block.txt
train200=$p/train_corpus_s3o.txt
global=eval/global_68/train_global_68_balanced.txt
python3 -X utf8 - "$p/gold_sudachi_holdout.jsonl" "$p/gold_unidic_holdout.jsonl" "$p/ja_boundary_gold.jsonl" > "$gold" <<'PY'
import json
import sys

for path in sys.argv[1:]:
    with open(path, encoding="utf-8") as rows:
        texts = [json.loads(row)["text"] for row in rows]
    if not texts or not all(text.strip() for text in texts):
        raise ValueError(f"missing gold text: {path}")
    for text in texts:
        print(text)
PY

inputs=("${tests[@]}" "$gold" "${domains[@]}" "${jglue[@]}")
for file in "${inputs[@]}" "$train200" "$global"; do
    if [[ ! -s $file ]] || ! tail -c 1 -- "$file" | cmp -s - <(printf '\n'); then
        echo "Expected a nonempty LF-terminated file: $file" >&2
        exit 1
    fi
done
cat -- "${inputs[@]}" > "$block"
grep -q . "$block" || { echo "No nonempty evaluation rows" >&2; exit 1; }

filter_corpus() {
    python3 -X utf8 eval/clean_filter.py "$block" "$1" "$2"
}

filter_corpus "$train200" "$out/clean200.txt"
filter_corpus "$global" "$out/clean_global.txt"
(cd "$out" && sha256sum gold.txt block.txt clean200.txt clean_global.txt)
if [[ ${2:-} == --filter-only ]]; then
    exit 0
fi

cargo build --release -p kototok-cli
cli=${CARGO_TARGET_DIR:-target}/release/kototok
"$cli" train --input "$out/clean200.txt" --output "$out/clean200.ktok2" \
    --format ktok-v2 --vocab-size 200000 --phase2-min-npmi 0.30 \
    --phase2-min-npmi-okuri 0.0 --beg-okuri-boost 20 --threads 4
"$cli" train --preset global --vocab-size 264498 --threads 4 \
    --input "$out/clean_global.txt" --output "$out/clean_global.ktok"
(cd "$out" && sha256sum clean200.ktok2 clean_global.ktok)
if [[ ${2:-} != --full ]]; then
    exit 0
fi

d=$out
py=${EVAL_PYTHON:-eval/.venv/bin/python}
"$py" -X utf8 eval/global_boundary_gold.py --train-dir eval/global_68/train_slices_balanced \
  --holdout "$d/block.txt" --output-dir "$d/refine" --lines-per-domain 300 --ja-lines 10000
for kind in 200 global; do
  src=$d/clean_global.ktok
  if [ "$kind" = 200 ]; then src=$d/clean200.ktok2; fi
  for pass in 1 2; do
    dst=$d/${kind}_ja_$pass.ktok2
    "$cli" refine --model "$src" --output "$dst" --format ktok-v2 \
      --gold "$d/refine/ja.jsonl" --prune-oku-edges --tag ja --strict-opt-in --min-graft-freq 1
    src=$dst
  done
done
"$cli" refine --model "$d/global_ja_2.ktok2" --output "$d/global_words.ktok2" \
  --format ktok-v2 --gold "$d/refine/words.jsonl" --prune-word-boundaries \
  --tag words --strict-opt-in --min-graft-freq 2
