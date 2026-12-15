# Language-specific minimum-token models

Choose the model explicitly with `--model models/kototok_ko_dp262k.ktok2 --mode dp`.
Replace `ko` with a code below. Keep the model with any saved IDs. IDs are specific
to a vocabulary. For mixed inputs use Global 264k. In Python, call
`tok.encode_dp(text)` after loading the model. `tok.encode(text)` keeps BPE.

## Measured token counts

Each FineWeb-2 evaluation file was encoded as one UTF-8 document with original
line endings. Both columns use the same native minimum-token DP algorithm.
Each model decoded every document exactly. The total weights documents by their
token counts. These measurements cover one sample per language and do not
establish downstream accuracy or word boundary quality.

| Language | Global 264k DP | Dedicated DP | Reduction |
| --- | ---: | ---: | ---: |
| Arabic (ar) | 18,192 | 12,925 | 28.95% |
| German (de) | 20,011 | 14,664 | 26.72% |
| French (fr) | 21,704 | 14,389 | 33.70% |
| Hindi (hi) | 13,534 | 11,234 | 16.99% |
| Korean (ko) | 86,439 | 75,090 | 13.13% |
| Portuguese (pt) | 21,386 | 14,227 | 33.48% |
| Russian (ru) | 16,086 | 12,498 | 22.31% |
| Thai (th) | 10,910 | 8,003 | 26.65% |
| Total | 208,262 | 163,030 | 21.72% |

[Results and SHA-256 digests](results.csv) include the actual vocabulary sizes
(90,804 to 202,423). The training limit is 262,144. All eight models have zero
invalid UTF-8 learned tokens. Byte fallback can still split an unknown character.

## Reproduction

Run from the repository root. Prepare the balanced slices and evaluation files
with [global_corpus_builder.py](../global_corpus_builder.py) as described in the
[root guide](../../README.md). Data files are excluded from Git. Upstream data
can change. Compare both input hashes with the CSV before interpreting a mismatch.
Check [FineWeb-2 terms](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
before redistributing data or models.

The filter drops a training line if it contains any nonempty LF-delimited
evaluation row as an exact byte substring. Short rows can remove many lines.
A second pass removed zero additional lines in every language. This procedure
does not detect paraphrases or normalized variants. Retraining on the same
filtered inputs produced byte-identical files for all eight languages.

```bash
set -eu
cargo build --release -p kototok-cli
cargo build --release -p kototok-train --example ja_compression_filter --example ja_compression_score
tmp=$(mktemp -d)
for pair in ar:arb_Arab de:deu_Latn fr:fra_Latn hi:hin_Deva ko:kor_Hang pt:por_Latn ru:rus_Cyrl th:tha_Thai; do
  code=${pair%:*}
  domain=${pair#*:}
  train=eval/global_68/train_slices_balanced/$domain.txt
  test_file=eval/global_68/eval/$domain.txt
  model=kototok_${code}_dp262k.ktok2
  target/release/examples/ja_compression_filter --input "$train" \
    --blocklist "$test_file" --output "$tmp/$domain.txt"
  target/release/kototok train --input "$tmp/$domain.txt" --output "$tmp/$model" \
    --format ktok-v2 --vocab-size 262144 --preset asym-no-acsg --beta 0 \
    --picky-enabled 0 --beg-strength 0 --phase1-ratio 0.40 \
    --phase2-min-npmi=-100 --phase2-min-npmi-ascii=-100 --phase2-min-npmi-okuri=-100 \
    --phase2-ascii-quota 1.0 --min-pair-freq 3 --min-char-freq 2 \
    --min-segment-freq 1 --phase2-max-seg 16 --threads 4
  sha256sum "$train" "$tmp/$domain.txt" "$test_file" "$tmp/$model"
  cmp "$tmp/$model" "models/$model"
  for candidate in models/kototok_global_264k.ktok "$tmp/$model"; do
    target/release/examples/ja_compression_score --model "$candidate" \
      --jnli "$test_file" --jsts "$test_file" --prose "$test_file"
  done
done
```

Read only the `prose_single_document` result. The scorer requires two additional
row inputs, so the example supplies the same file twice. Its combined row score
double-counts the file and excludes line separators.

## Global model audit

[Overlap counts](global_overlap.txt) compare distinct nonempty LF-separated byte
strings in each evaluation file with its corresponding balanced training slice.
65 of 68 domains shared at least one line. The sum across domains was 5,776
shared lines, including 280 of at least 100 bytes in 29 domains. Shared boilerplate
and code fragments count too. These counts do not establish document duplication.

Across 68 files (11,156,995 bytes), native Global, native strict, HF Global and HF
strict decoded all 272 inputs exactly. Raw counts were 2,262,395, 2,312,808,
2,273,373 and 2,323,643 respectively. The published [benchmark](../global_68/bench_final.json)
uses Python text-mode newline conversion. Repeating that procedure reproduced
all 68 native Global counts and the total of 2,261,563.

Native `inspect` reports 661 invalid learned UTF-8 entries for each reimported HF
directory and 2 to 1,681 for the five older 200k models. The zero-invalid result
for the new models applies to native learned vocabulary entries. It cannot be
generalized to arbitrary exports or individual fallback bytes.
