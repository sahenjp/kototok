# Retraining and boundary evaluation

The six models in [models/clean](../../models/clean/) are separate vocabularies.
Use the file path and [SHA-256 digest](../../models/SHA256SUMS.txt) together.
Keep older models for decoding previously persisted IDs. No pretrained vocabulary
or third-party segmentation runtime is required by the native encoder.

## Measurements

| Sample and metric | Default | Strict | Word |
| --- | ---: | ---: | ---: |
| Japanese, Sudachi F1 (500 rows) | 0.7450 | 0.8468 | 0.8942 |
| Japanese, noun-particle overmerge | 43.8% | 1.0% | 1.0% |
| Japanese, okurigana kept intact | 72.3% | 85.7% | 85.7% |
| 57 languages, ICU F1 (5,605 rows) | 0.5292 | 0.5644 | 0.7510 |
| 57 languages, ICU recall | 0.5148 | 0.5731 | 0.9980 |
| 57 languages, ICU precision | 0.5445 | 0.5561 | 0.6020 |
| Tokens in the 68 full files | 2,276,559 | 2,561,758 | 4,053,982 |

[Word results](word.json) use the same strict-capable Global model in all
three modes. ICU labels both edges of lexical spans, without leading spaces.
Consequently separate whitespace tokens improve recall. Additional boundaries
inside words count against precision. The multilingual score pools boundaries
across languages. Samples come from the benchmark domains and are not an
independent estimate of performance on arbitrary text. ICU and Sudachi also
supply training annotations. The independent UniDic reference gives an F1 of
0.7580 before and 0.8493 after strict refinement on the same Japanese sample.

[Global](global.json) and [200k](200.json) record per-domain counts and
Japanese scores. Each default strict-capable model reproduced the corresponding
base IDs in all 68 files. The 200k rebuild used an s3o snapshot. Its Sudachi
F1 changed from 0.7859 to 0.8472 on all 500 rows, with zero normalized matches.
It does not recreate every historical 200k variant.

All six native files report zero invalid learned UTF-8 entries. A byte fallback
ID may represent part of an unknown character. On the 57-language sample,
54 pieces cut through a UTF-8 character in every mode. Decode the complete ID
sequence to restore the input. All evaluated sequences decoded exactly.

## Rebuild inputs

From the repository root, run `bash eval/rebuild_clean.sh target/rebuild`
using a new output directory. Add `--filter-only` to skip training.
The original snapshots are local research inputs, excluded from Git. The
following hashes identify the exact files. Fresh downloads can differ.
The corpus builder now filters every domain against all evaluation slices
during assembly. That changes its output relative to the historical snapshot.

| Input | SHA-256 |
| --- | --- |
| train_corpus_s3o.txt | `354a0af9f4a843a79e33967403835b3aff8b78b8ed1e26a8b8374a21b04833df` |
| train_global_68_balanced.txt | `bffb663b12e984c20ae27ad87dfb46488146d0c2c3161384b74ad65be52e6387` |
| block.txt | `402b0b75fa0266f02e9de15b116254001dbdef8e56869f4e6de5525560542c63` |
| clean200.txt | `739bdd85aad3fb3776732d0c1424305d83af7fc6a64f0fa0e0b8f03bd1fc3561` |
| clean_global.txt | `7b243f1d3d5a4bcc41ecde6260d3d21655aa762d4359e24b0c692c45bc4e48ff` |

The rebuild compares nonempty lines after NFC normalization and whitespace
collapse. It checks four real-text tests, Sudachi, UniDic and hand-labeled
Japanese boundaries, 68 domains and two JGLUE files. Both filtered inputs
had zero remaining matches. Full-file counts retain the original line endings.
These checks cannot rule out near duplicates,
partial passages or other forms of contamination.

## Reproduce the scores

The full rebuild needs the historical inputs above, the original balanced
training slices, SudachiPy 0.7.0, SudachiDict-core 20261015 and ICU 78.
Use a new directory. The reports record rebuild filenames. Compare SHA-256
digests to map them to the six distributed model paths. The 68 domain hashes
cover unmodified bytes, including CRLF. Filtering recognizes LF, CRLF and
standalone CR. The score script refuses to overwrite existing reports.

```bash
set -eu
d=target/rebuild
(cd eval && uv sync --locked)
bash eval/rebuild_clean.sh "$d" --full
cmp "$d/clean200.ktok2" models/clean/kototok_200k.ktok2
cmp "$d/clean_global.ktok" models/clean/kototok_global_264k.ktok
cmp "$d/200_ja_2.ktok2" models/clean/kototok_200k_strict.ktok2
cmp "$d/global_words.ktok2" models/clean/kototok_global_264k_strict.ktok2
PYO3_PYTHON="$(command -v python3.13)" cargo build --locked --release -p kototok-py
mkdir -p pylib
cp target/release/libkototok.so "pylib/kototok$(python3.13 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
bash eval/score_clean.sh "$d"
for name in 200 global word; do
  cmp "$d/$name.json" "eval/clean/$name.json"
done
```

## Dedicated Chinese and Spanish models

Use the [specialist training flags](../language_dp/README.md) with the
following input preparation. The Chinese blocklist also contains very short
strings. Substring matching all of them removed 84.7% of the training bytes,
so the final model excludes normalized whole-line matches of any length and
exact substrings of at least 40 bytes. The choice was made during development
on this benchmark. Both final training files have zero normalized line matches
against their respective evaluation files.

```bash
export LC_ALL=C
d=target/rebuild
s=eval/global_68/train_slices_balanced
e=eval/global_68/eval
filter=target/release/examples/ja_compression_filter
cargo build --release -p kototok-train --example ja_compression_filter
"$filter" --input "$s/spa_Latn.txt" --blocklist "$e/spa_Latn.txt" --output "$d/spa_Latn.txt"
awk 'length($0)>=40' "$e/cmn_Hani.txt" > "$d/long.txt"
python3 -X utf8 - "$e/cmn_Hani.txt" "$s/cmn_Hani.txt" > "$d/lines.txt" <<'PY'
import sys
from unicodedata import normalize

def key(row):
    return " ".join(normalize("NFC", row.decode()).split())

with open(sys.argv[1], "rb") as test:
    blocked = {key(row) for row in test} - {""}
with open(sys.argv[2], "rb") as train:
    for row in train:
        if key(row) not in blocked:
            sys.stdout.buffer.write(row)
PY
"$filter" --input "$d/lines.txt" --blocklist "$d/long.txt" --output "$d/cmn_Hani.txt"
```

Using DP on each complete evaluation file gave **137,258** Chinese and
**12,960** Spanish tokens versus 157,557 and 19,325 with the rebuilt Global
DP encoder. On English-Edu, the dedicated models instead used 274,157 and
269,590 tokens versus 207,569. Choose by language and workload.
See the [data notices](../../docs/DATA_SOURCES.md) before redistribution.
