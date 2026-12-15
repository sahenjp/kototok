#!/usr/bin/env bash
# Usage: eval/score_clean.sh REBUILD_OUTPUT_DIR
set -euo pipefail
export LC_ALL=C

if (( $# != 1 )) || [[ -z ${1:-} || $1 == -* ]]; then
    echo "Usage: $0 REBUILD_OUTPUT_DIR" >&2
    exit 2
fi

origin=$PWD
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
dir=$1
[[ $dir == /* ]] || dir=$origin/$dir
if [[ ! -d $dir ]]; then
    echo "Missing rebuild output directory: $1" >&2
    exit 1
fi

gold_dir=eval/artifacts_real/data
eval_dir=eval/global_68/eval
sudachi=$gold_dir/gold_sudachi_holdout.jsonl
unidic=$gold_dir/gold_unidic_holdout.jsonl
required=(
    "$dir/clean200.ktok2"
    "$dir/clean_global.ktok"
    "$dir/200_ja_2.ktok2"
    "$dir/global_words.ktok2"
    "$dir/clean200.txt"
    "$dir/clean_global.txt"
    "$dir/refine/ja.jsonl"
    "$dir/refine/words.jsonl"
    "$sudachi"
    "$unidic"
)
for file in "${required[@]}"; do
    if [[ ! -s $file ]]; then
        echo "Missing or empty required input: $file" >&2
        exit 1
    fi
done
shopt -s nullglob
domains=("$eval_dir"/*.txt)
if (( ${#domains[@]} != 68 )); then
    echo "Expected 68 evaluation domains, found ${#domains[@]}" >&2
    exit 1
fi
outputs=("$dir/200.json" "$dir/global.json" "$dir/word.json")
for file in "${outputs[@]}"; do
    if [[ -e $file ]]; then
        echo "Refusing to overwrite existing output: $file" >&2
        exit 1
    fi
done

tmp=$(mktemp -d "$dir/.score.XXXXXX")
cleanup() {
    rm -f -- "$tmp/200.json" "$tmp/global.json" "$tmp/word.json"
    rmdir -- "$tmp" 2>/dev/null || true
}
trap cleanup EXIT

export PYTHONPATH="pylib${PYTHONPATH:+:$PYTHONPATH}"
python3.13 eval/global_boundary_bench.py \
    --base "$dir/clean200.ktok2" \
    --model "$dir/200_ja_2.ktok2" \
    --gold "Japanese-Sudachi=$sudachi" \
    --gold "Japanese-UniDic=$unidic" \
    --eval-dir "$eval_dir" \
    --exclude-corpus "$dir/clean200.txt" \
    --exclude-corpus "$dir/refine/ja.jsonl" \
    --output "$tmp/200.json"

python3.13 eval/global_boundary_bench.py \
    --base "$dir/clean_global.ktok" \
    --model "$dir/global_words.ktok2" \
    --gold "Japanese-Sudachi=$sudachi" \
    --gold "Japanese-UniDic=$unidic" \
    --eval-dir "$eval_dir" \
    --exclude-corpus "$dir/clean_global.txt" \
    --exclude-corpus "$dir/refine/ja.jsonl" \
    --exclude-corpus "$dir/refine/words.jsonl" \
    --output "$tmp/global.json"

python3.13 eval/word_bench.py \
    --model "$dir/global_words.ktok2" \
    --eval-dir "$eval_dir" \
    --gold "$sudachi" \
    --exclude "$dir/clean_global.txt" \
    --exclude "$dir/refine/ja.jsonl" \
    --exclude "$dir/refine/words.jsonl" \
    --output "$tmp/word.json"

for kind in 200 global word; do
    mv -- "$tmp/$kind.json" "$dir/$kind.json"
done
trap - EXIT
rmdir -- "$tmp"
