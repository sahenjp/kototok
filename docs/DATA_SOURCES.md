# Model data and distribution notes

The Rust implementation trains merge rules from text. Encoding does not call a
third-party tokenizer, download a model, or require a morphological dictionary.
Optional boundary refinement uses annotations. The Japanese annotations here
come from Sudachi and the multilingual annotations from ICU. Their decisions
can affect the resulting vocabulary. UniDic is an additional evaluation
reference. External BPE tokenizers are comparison tools or interchange formats.

## Attribution

Global and language-specific models use subsets of these databases, as applicable.

| Database | Creator | Use |
| --- | --- | --- |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | Hugging Face | Language slices, including the dedicated models |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | Hugging Face | Global English slice |
| [FineMath-4plus](https://huggingface.co/datasets/HuggingFaceTB/finemath) | Hugging Face | Global mathematics slice |

These databases are made available under the
[Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/).
The dataset cards also point to the [Common Crawl terms](https://commoncrawl.org/terms-of-use).
The database license does not establish rights in every underlying document.

Global includes code from [BigCode's The Stack Smol XL](https://huggingface.co/datasets/bigcode/the-stack-smol-xl),
a subset of [The Stack](https://huggingface.co/datasets/bigcode/the-stack).
The source files have individual terms. Global also uses text from
[Japanese Wikipedia contributors](https://ja.wikipedia.org/) under the
[Wikimedia terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use).
Text was extracted, cleaned and sampled before training.

Historical 200k mixtures include Wikipedia, Aozora Bunko and source code.
The exact file list, source revisions, rights and notices for every historical
component have not been recovered. The filtered 200k rebuild uses the local
s3o training snapshot and inherits this provenance limitation.

## Scope

The repository's MIT or Apache-2.0 choice covers its original software.
These notices do not relicense upstream content or certify model redistribution.
Before distributing model files, verify the source revisions, per-file terms
and required notices for the intended distribution. Cached training corpora and
evaluation texts are excluded from the repository. The [rebuild record](../eval/clean/README.md)
identifies the measured snapshots and the limits of the overlap checks.
