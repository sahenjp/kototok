//! `kototok` CLI: train / encode / decode / inspect / viz / bench.

use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Instant;

use clap::{Parser, Subcommand};

use kototok_core::{
    EncodeMode, InternalToken, KototokError, Model, ModelFormat, TagRange, TokenKind, Tokenizer,
    VocabEvent,
};

/// Selectable-segmentation policy: which provenance-tagged graft layers
/// are active. `strict` keeps every layer; `compress` drops all tagged
/// events; `--tags a,b` enables exactly the listed tags.
#[derive(clap::Args, Clone, Default, Debug)]
struct PolicyArgs {
    /// Segmentation policy. If omitted, use the model's default.
    #[arg(long, value_parser = ["strict", "compress"])]
    mode: Option<String>,
    /// Comma-separated graft tags to enable.
    #[arg(long)]
    tags: Option<String>,
}

impl PolicyArgs {
    fn apply(&self, mut model: Model) -> Model {
        if self.mode.as_deref() == Some("compress") {
            return model.filtered_by_tags(&std::collections::HashSet::new());
        }
        if let Some(t) = &self.tags {
            let set: std::collections::HashSet<String> =
                t.split(',').map(|s| s.trim().to_string()).collect();
            return model.filtered_by_tags(&set);
        }
        if self.mode.as_deref() == Some("strict") {
            model.metadata.strict_opt_in = false;
            model
        } else {
            model.with_default_segmentation()
        }
    }
}

/// `--mode` value that selects the exact minimum-token DP encoder instead of a
/// vocabulary segmentation policy.
const MODE_DP: &str = "dp";
const MODE_WORD: &str = "word";

/// `--mode`/`--tags` for commands that actually encode text: the segmentation
/// policies plus the `dp` and `word` encoders.
#[derive(clap::Args, Clone, Default, Debug)]
struct EncodePolicyArgs {
    /// Segmentation policy (`strict`, `compress`) or encoder (`dp` for minimum
    /// token count, `word` for strict layers with word boundaries).
    #[arg(long, value_parser = ["strict", "compress", MODE_DP, MODE_WORD])]
    mode: Option<String>,
    /// Comma-separated graft tags to enable.
    #[arg(long)]
    tags: Option<String>,
}

impl EncodePolicyArgs {
    /// Word replay uses all layers unless explicit tags select a subset.
    fn policy(&self) -> PolicyArgs {
        PolicyArgs {
            mode: match self.mode.as_deref() {
                Some(MODE_DP) => None,
                Some(MODE_WORD) => Some("strict".into()),
                _ => self.mode.clone(),
            },
            tags: self.tags.clone(),
        }
    }

    fn encode_mode(&self) -> EncodeMode {
        match self.mode.as_deref() {
            Some(MODE_DP) => EncodeMode::MinTokenDp,
            Some(MODE_WORD) => EncodeMode::Word,
            _ => EncodeMode::Bpe,
        }
    }
}
use kototok_train::{TrainPreset, train};

#[derive(Parser)]
#[command(name = "kototok", version, about = "kototok: AsymScript-BPE tokenizer")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Command {
    /// Train a tokenizer model on a UTF-8 corpus and save it in any supported format.
    Train {
        /// Corpus text file.
        #[arg(long)]
        input: PathBuf,
        /// Output model path (`.ktok`, `tokenizer.json`, `.tiktoken`, `.json`, or a format directory).
        #[arg(long)]
        output: PathBuf,
        /// Optional kototok JSON export of the model.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Explicit output format (`ktok`, `ktok-v2`, `json`, `hf`, `hf-dir`, `tiktoken`, `bpe`).
        #[arg(long, value_parser = parse_format)]
        format: Option<ModelFormat>,
        /// Maximum vocabulary size.
        #[arg(long, default_value_t = 4096)]
        vocab_size: usize,
        /// Ablation preset.
        #[arg(long, default_value = "asym-full", value_parser = parse_preset)]
        preset: TrainPreset,
        /// Override ACSG NPMI exponent (`0` disables ACSG).
        #[arg(long)]
        beta: Option<f64>,
        /// Override PickyBPE IoS threshold.
        #[arg(long)]
        picky_threshold: Option<f64>,
        /// Override Phase-1 vocabulary ratio.
        #[arg(long)]
        phase1_ratio: Option<f64>,
        /// Override Phase-2 minimum NPMI.
        #[arg(long)]
        phase2_min_npmi: Option<f64>,
        /// Override Phase-2 minimum NPMI for pure-ASCII pairs.
        #[arg(long)]
        phase2_min_npmi_ascii: Option<f64>,
        /// Override Phase-2 minimum NPMI for low-gate Kanji->Hiragana
        /// (inflection/okurigana-shaped) pairs.
        #[arg(long)]
        phase2_min_npmi_okuri: Option<f64>,
        /// Override the pure-ASCII share of the Phase-2 vocab budget.
        #[arg(long)]
        phase2_ascii_quota: Option<f64>,
        /// Override minimum char frequency for `AtomicChar`.
        #[arg(long)]
        min_char_freq: Option<u64>,
        /// Override minimum pair frequency.
        #[arg(long)]
        min_pair_freq: Option<u64>,
        /// Enable multilingual script-aware pre-tokenization.
        #[arg(long)]
        multilingual: bool,
        /// Attach single leading spaces to hard ASCII punctuation.
        #[arg(long)]
        attach_space_to_punct: bool,
        /// Cap the number of atomic non-ASCII characters.
        #[arg(long)]
        max_atomic_chars: Option<usize>,
        /// Minimum frequency for Phase-2 segments.
        #[arg(long)]
        min_segment_freq: Option<u64>,
        /// Maximum chunks per Phase-2 training segment window (1..=16).
        #[arg(long)]
        phase2_max_seg: Option<usize>,
        /// Fallback sub-window length for dropped low-frequency Phase-2 segments (`0` disables).
        #[arg(long)]
        phase2_fallback_window: Option<usize>,
        /// Use the loose ASCII NPMI floor for non-Japanese Phase-2 pairs.
        #[arg(long)]
        phase2_non_ja_loose: bool,
        /// Override PickyBPE pruning enablement (`0` disables, nonzero enables).
        #[arg(long)]
        picky_enabled: Option<u8>,
        /// BEG max NPMI exponent for high-entropy Kanji prefixes (`0` disables).
        #[arg(long)]
        beg_strength: Option<f64>,
        /// BEG right-entropy (nats) below which a Kanji run counts as a stem.
        #[arg(long)]
        beg_stem_max: Option<f64>,
        /// BEG right-entropy (nats) above which a Kanji run counts as a noun.
        #[arg(long)]
        beg_noun_min: Option<f64>,
        /// BEG ln(prefix count) below which a Hiragana run counts as inflection.
        #[arg(long)]
        beg_particle_lo: Option<f64>,
        /// BEG ln(prefix count) above which a Hiragana run counts as particle.
        #[arg(long)]
        beg_particle_hi: Option<f64>,
        /// Apply the BEG gate to Phase-2 merges too (default on, `0` disables).
        #[arg(long)]
        beg_phase2: Option<u8>,
        /// Okurigana boost multiplier for low-gate Kanji->Hiragana pairs.
        #[arg(long)]
        beg_okuri_boost: Option<f64>,
        /// Enable script-agnostic unsupervised `UniBEG` pre-chunking during Phase 1.
        #[arg(long)]
        unibeg: bool,
        /// Rayon worker threads (0 = default pool size).
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Encode text to token ids / pieces using any supported model format.
    Encode {
        /// Model path (`.ktok`, HF `tokenizer.json`/dir, `.tiktoken`, `vocab.json`+`merges.txt` dir, or `.json`).
        #[arg(long)]
        model: PathBuf,
        /// Input text file (stdin when `--text` is absent too).
        #[arg(long)]
        input: Option<PathBuf>,
        /// Literal text to encode.
        #[arg(long)]
        text: Option<String>,
        /// Print space-separated ids.
        #[arg(long)]
        ids: bool,
        /// Print `|`-separated pieces.
        #[arg(long)]
        pieces: bool,
        /// Emit the eval JSON schema.
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        policy: EncodePolicyArgs,
    },
    /// Decode comma-separated final token ids using any supported model format.
    Decode {
        /// Model path (`.ktok`, HF `tokenizer.json`/dir, `.tiktoken`, `vocab.json`+`merges.txt` dir, or `.json`).
        #[arg(long)]
        model: PathBuf,
        /// e.g. `--ids 104,105,256`.
        #[arg(long)]
        ids: String,
        #[command(flatten)]
        policy: PolicyArgs,
    },
    /// Dump any supported model format as kototok JSON (kept for compatibility).
    Dump {
        /// Model path (`.ktok`, HF `tokenizer.json`/dir, `.tiktoken`, `vocab.json`+`merges.txt` dir, or `.json`).
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Export or convert a model between all supported formats.
    #[command(visible_alias = "convert")]
    Export {
        /// Input model path (`.ktok`, HF `tokenizer.json`/dir, `.tiktoken`, `vocab.json`+`merges.txt` dir, or `.json`).
        #[arg(long)]
        model: PathBuf,
        /// Output file or directory.
        #[arg(long)]
        output: PathBuf,
        /// Explicit output format (`ktok`, `ktok-v2`, `json`, `hf`, `hf-dir`, `tiktoken`, `bpe`).
        #[arg(long, value_parser = parse_format)]
        format: Option<ModelFormat>,
        #[command(flatten)]
        policy: PolicyArgs,
    },
    /// Print the UTF-8 audit report for any supported model format.
    Inspect {
        /// Model path (`.ktok`, HF `tokenizer.json`/dir, `.tiktoken`, `vocab.json`+`merges.txt` dir, or `.json`).
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Visualize tokenization pieces for a text using any supported model format.
    Viz {
        /// Model path (`.ktok`, HF `tokenizer.json`/dir, `.tiktoken`, `vocab.json`+`merges.txt` dir, or `.json`).
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        text: String,
        #[command(flatten)]
        policy: PolicyArgs,
    },
    /// Boundary-aligned merge surgery: prune learned merges that cross gold
    /// morphological boundaries (Aligned BPE-Knockout).
    Refine {
        /// Model path (`.ktok`, HF `tokenizer.json`/dir, `.tiktoken`, `vocab.json`+`merges.txt` dir, or `.json`).
        #[arg(long)]
        model: PathBuf,
        /// Gold boundary JSONL (`text`, `byte_spans`, `okurigana_words`).
        #[arg(long)]
        gold: PathBuf,
        /// Output refined model path (`.ktok`, `tokenizer.json`, `.tiktoken`, `.json`, or a format directory).
        #[arg(long)]
        output: PathBuf,
        /// Explicit output format (`ktok`, `ktok-v2`, `json`, `hf`, `hf-dir`, `tiktoken`, `bpe`).
        #[arg(long, value_parser = parse_format)]
        format: Option<ModelFormat>,
        /// Minimum boundary violations before pruning a merge.
        #[arg(long, default_value_t = 1)]
        min_violations: usize,
        /// Minimum occurrences of an under-merged gold token before grafting
        /// new merge events that produce it (`0` disables grafting).
        #[arg(long, default_value_t = 1)]
        min_graft_freq: usize,
        /// Provenance tag for this graft layer. Tagged layers can be
        /// enabled/disabled at encode time via `--mode`/`--tags`.
        #[arg(long)]
        tag: Option<String>,
        /// Also treat okurigana word edges as prune boundaries. Pieces
        /// crossing a word edge can never be tiled, so they block grafting;
        /// pruning only these edges repairs okurigana without the compound
        /// destruction that full-boundary pruning caused.
        #[arg(long)]
        prune_oku_edges: bool,
        /// Treat explicit `word_boundaries` byte offsets in the gold JSONL
        /// as prune boundaries instead of the legacy noun-particle and
        /// okurigana boundary sets.
        #[arg(long, conflicts_with = "prune_oku_edges")]
        prune_word_boundaries: bool,
        /// Keep tagged layers disabled unless they are explicitly selected.
        #[arg(long, requires = "tag")]
        strict_opt_in: bool,
    },
    /// Time `encode` throughput on an input file using any supported model format.
    Bench {
        /// Model path (`.ktok`, HF `tokenizer.json`/dir, `.tiktoken`, `vocab.json`+`merges.txt` dir, or `.json`).
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        input: PathBuf,
        /// Parallel chunk encoding workers (1 = single-threaded).
        #[arg(long, default_value_t = 1)]
        threads: usize,
        /// Timed iterations after one warmup.
        #[arg(long, default_value_t = 5)]
        iters: usize,
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        policy: EncodePolicyArgs,
    },
    /// Unsupervised script-agnostic word segmentation (`UniBEG`, 0-ML, cipher-invariant)
    /// and optional lossless `kototok` token encoding.
    Continua {
        /// Input text file (stdin when `--text` is absent too).
        #[arg(long)]
        input: Option<PathBuf>,
        /// Literal text to segment.
        #[arg(long)]
        text: Option<String>,
        /// Optional external unlabeled corpus to induce `UniBEG` boundaries from
        /// (defaults to inducing from the input text itself).
        #[arg(long)]
        train_corpus: Option<PathBuf>,
        /// Maximum UTF-8 bytes streamed from `--train-corpus` (or input when self-fitting)
        /// for `UniBEG` boundary induction.
        #[arg(long, default_value_t = 2 * 1024 * 1024)]
        max_train_bytes: usize,
        /// Optional `kototok` model path for lossless token ID encoding inside induced spans.
        #[arg(long)]
        model: Option<PathBuf>,
        /// Print space-separated token ids (requires `--model`).
        #[arg(long, requires = "model")]
        ids: bool,
        /// Print `|`-delimited spans or token pieces.
        #[arg(long)]
        pieces: bool,
        #[command(flatten)]
        policy: EncodePolicyArgs,
    },
}

fn parse_preset(s: &str) -> Result<TrainPreset, String> {
    TrainPreset::from_str(s)
}

fn parse_format(s: &str) -> Result<ModelFormat, String> {
    ModelFormat::from_str(s).map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

type DynError = Box<dyn std::error::Error>;

fn run() -> Result<(), DynError> {
    let cli = Cli::parse();
    match cli.command {
        Command::Train {
            input,
            output,
            json_out,
            format,
            vocab_size,
            preset,
            beta,
            picky_threshold,
            phase1_ratio,
            phase2_min_npmi,
            phase2_min_npmi_ascii,
            phase2_min_npmi_okuri,
            phase2_ascii_quota,
            min_char_freq,
            min_pair_freq,
            multilingual,
            attach_space_to_punct,
            max_atomic_chars,
            min_segment_freq,
            phase2_max_seg,
            phase2_fallback_window,
            phase2_non_ja_loose,
            picky_enabled,
            beg_strength,
            beg_stem_max,
            beg_noun_min,
            beg_particle_lo,
            beg_particle_hi,
            beg_phase2,
            beg_okuri_boost,
            unibeg,
            threads,
        } => {
            if let Some(t) = threads
                && t > 0
            {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(t)
                    .build_global()
                    .ok();
            }
            let bytes = fs::read(&input)?;
            let corpus = String::from_utf8_lossy(&bytes);
            let mut cfg = preset.config(vocab_size);
            if let Some(v) = beta {
                cfg.acsg_npmi_beta = v;
            }
            if let Some(v) = picky_threshold {
                cfg.picky_ios_threshold = v;
            }
            if let Some(v) = phase1_ratio {
                cfg.phase1_vocab_ratio = v;
            }
            if let Some(v) = phase2_min_npmi {
                cfg.phase2_min_npmi = v;
            }
            if let Some(v) = phase2_min_npmi_ascii {
                cfg.phase2_min_npmi_ascii = v;
            }
            if let Some(v) = phase2_min_npmi_okuri {
                cfg.phase2_min_npmi_okuri = v;
            }
            if let Some(v) = phase2_ascii_quota {
                cfg.phase2_ascii_quota = v;
            }
            if let Some(v) = min_char_freq {
                cfg.min_char_freq = v;
            }
            if let Some(v) = min_pair_freq {
                cfg.min_pair_freq = v;
            }
            if multilingual {
                cfg.pretok.multilingual_scripts = true;
            }
            if attach_space_to_punct {
                cfg.pretok.attach_space_to_punct = true;
            }
            if let Some(v) = max_atomic_chars {
                cfg.max_atomic_chars = Some(v);
            }
            if let Some(v) = min_segment_freq {
                cfg.min_segment_freq = v;
            }
            if let Some(v) = phase2_max_seg {
                cfg.phase2_max_segment_chunks = v;
            }
            if let Some(v) = phase2_fallback_window {
                cfg.phase2_fallback_window = v;
            }
            if phase2_non_ja_loose {
                cfg.phase2_non_ja_loose = true;
            }
            if let Some(v) = picky_enabled {
                cfg.picky_enabled = v != 0;
            }
            if let Some(v) = beg_strength {
                cfg.beg_strength = v;
            }
            if let Some(v) = beg_stem_max {
                cfg.beg_stem_max = v;
            }
            if let Some(v) = beg_noun_min {
                cfg.beg_noun_min = v;
            }
            if let Some(v) = beg_particle_lo {
                cfg.beg_particle_lo = v;
            }
            if let Some(v) = beg_particle_hi {
                cfg.beg_particle_hi = v;
            }
            if let Some(v) = beg_phase2 {
                cfg.beg_phase2 = v != 0;
            }
            if let Some(v) = beg_okuri_boost {
                cfg.beg_okuri_boost = v;
            }
            if unibeg {
                cfg.unibeg_enabled = true;
            }
            let model = train(&corpus, &cfg)?;
            if let Some(format) = format {
                model.save_with_format(&output, format)?;
            } else {
                model.save_auto(&output)?;
            }
            if let Some(path) = &json_out {
                model.save_json(path)?;
            }
            let audit = model.audit_utf8_validity();
            eprintln!(
                "trained '{}': alive={} pruned={} events={} phase1_vocab={} phase2_rank={} invalid_utf8={}",
                cfg.name,
                audit.alive_vocab_size,
                audit.pruned_tokens,
                model.events.len(),
                model.metadata.phase1_vocab_size,
                model.metadata.phase2_start_rank,
                audit.invalid_utf8_learned_tokens,
            );
            Ok(())
        }
        Command::Encode {
            model,
            input,
            text,
            ids,
            pieces,
            json,
            policy,
        } => {
            let mode = policy.encode_mode();
            let tok = load_tokenizer_for(&model, &policy)?;
            let text = read_text(input.as_deref(), text)?;
            if json {
                let spans = tok.encode_with_offsets_mode(&text, mode)?;
                let ids: Vec<u32> = spans.iter().map(|s| s.0).collect();
                let byte_lens: Vec<usize> = spans.iter().map(|s| s.2 - s.1).collect();
                let mut pieces = Vec::with_capacity(ids.len());
                for &id in &ids {
                    pieces.push(String::from_utf8_lossy(&tok.decode_bytes(&[id])?).into_owned());
                }
                println!(
                    "{}",
                    serde_json::json!({
                        "ids": ids,
                        "pieces": pieces,
                        "byte_lens": byte_lens,
                        "token_count": ids.len(),
                        "byte_count": text.len(),
                        "char_count": text.chars().count(),
                    })
                );
            } else if pieces {
                println!("{}", tok.tokenize_pieces_mode(&text, mode)?.join("|"));
            } else {
                let _ = ids; // `--ids` is the default human output.
                let out: Vec<String> = tok
                    .encode_with_mode(&text, mode)?
                    .iter()
                    .map(u32::to_string)
                    .collect();
                println!("{}", out.join(" "));
            }
            Ok(())
        }
        Command::Decode { model, ids, policy } => {
            // Word mode can emit opt-in graft IDs. With no explicit filter,
            // decode the full vocabulary shared by all encoder modes.
            let tok = if policy.mode.is_none() && policy.tags.is_none() {
                Tokenizer::from_model_with_all_layers(Model::load_auto(&model)?)?
            } else {
                load_tokenizer_policy(&model, &policy)?
            };
            let ids: Vec<u32> = ids
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<u32>())
                .collect::<Result<_, _>>()?;
            println!("{}", tok.decode(&ids)?);
            Ok(())
        }
        Command::Dump { model, output } => {
            Model::load_auto(&model)?.save_json(&output)?;
            println!("dumped -> {}", output.display());
            Ok(())
        }
        Command::Export {
            model,
            output,
            format,
            policy,
        } => {
            let model = Model::load_auto(&model)?;
            let format = format.unwrap_or_else(|| ModelFormat::infer_from_save_path(&output));
            let model = if matches!(
                format,
                ModelFormat::Ktok | ModelFormat::KtokV2 | ModelFormat::KototokJson
            ) && policy.mode.is_none()
                && policy.tags.is_none()
            {
                model
            } else {
                policy.apply(model)
            };
            model.save_with_format(&output, format)?;
            println!("exported ({format}) -> {}", output.display());
            Ok(())
        }
        Command::Inspect { model, json } => {
            let format = Model::detect_format(&model)?;
            let model = Model::load_auto(&model)?;
            let audit = model.audit_utf8_validity();
            if json {
                println!("{}", serde_json::to_string_pretty(&audit)?);
            } else {
                println!("name: {}", model.metadata.name);
                println!("format: {format}");
                println!("events: {}", model.events.len());
                println!("{audit:#?}");
            }
            Ok(())
        }
        Command::Viz {
            model,
            text,
            policy,
        } => {
            let tok = load_tokenizer_policy(&model, &policy)?;
            let pieces = tok.tokenize_pieces(&text)?;
            let chars = text.chars().count();
            println!("{}", pieces.join("|"));
            println!("tokens: {}", pieces.len());
            println!("chars: {chars}");
            println!(
                "chars/token: {:.4}",
                if pieces.is_empty() {
                    0.0
                } else {
                    chars as f64 / pieces.len() as f64
                }
            );
            Ok(())
        }
        Command::Refine {
            model,
            gold,
            output,
            format,
            min_violations,
            min_graft_freq,
            tag,
            prune_oku_edges,
            prune_word_boundaries,
            strict_opt_in,
        } => refine_model(
            &model,
            &gold,
            RefineOutput {
                path: &output,
                format,
                strict_opt_in,
            },
            min_violations,
            min_graft_freq,
            tag,
            if prune_word_boundaries {
                RefineBoundaries::Words
            } else if prune_oku_edges {
                RefineBoundaries::OkuriganaEdges
            } else {
                RefineBoundaries::NounParticles
            },
        ),
        Command::Bench {
            model,
            input,
            threads,
            iters,
            json,
            policy,
        } => {
            if threads > 1 {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build_global()
                    .ok();
            }
            let mode = policy.encode_mode();
            let tok = load_tokenizer_for(&model, &policy)?;
            let text = fs::read_to_string(&input)?;

            // Warmup (also produces the reference token count).
            let tokens = tok.encode_with_mode(&text, mode)?.len();

            let iters = iters.max(1);
            let start = Instant::now();
            if threads > 1 {
                let blocks = line_blocks(&text, threads * 8);
                std::thread::scope(|scope| -> Result<(), KototokError> {
                    let mut workers = Vec::with_capacity(threads);
                    for worker in 0..threads {
                        let blocks = &blocks;
                        let tok = &tok;
                        workers.push(scope.spawn(move || -> Result<(), KototokError> {
                            for _ in 0..iters {
                                for idx in (worker..blocks.len()).step_by(threads) {
                                    std::hint::black_box(tok.encode_with_mode(blocks[idx], mode)?);
                                }
                            }
                            Ok(())
                        }));
                    }
                    for worker in workers {
                        worker.join().expect("bench worker panicked")?;
                    }
                    Ok(())
                })?;
            } else {
                for _ in 0..iters {
                    std::hint::black_box(tok.encode_with_mode(&text, mode)?);
                }
            }
            let total_secs = start.elapsed().as_secs_f64();
            let mb_per_sec = text.len() as f64 * iters as f64 / total_secs / 1e6;
            let tokens_per_sec = tokens as f64 * iters as f64 / total_secs;
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "mode": mode.as_str(),
                        "threads": threads,
                        "bytes": text.len(),
                        "tokens": tokens,
                        "iters": iters,
                        "total_secs": total_secs,
                        "mb_per_sec": mb_per_sec,
                        "tokens_per_sec": tokens_per_sec,
                    })
                );
            } else {
                println!("mode: {}", mode.as_str());
                println!("threads: {threads}");
                println!("bytes: {}", text.len());
                println!("tokens: {tokens}");
                println!(
                    "bytes_per_token: {:.4}",
                    if tokens == 0 {
                        0.0
                    } else {
                        text.len() as f64 / tokens as f64
                    }
                );
                println!("iters: {iters}");
                println!("total_secs: {total_secs:.4}");
                println!("mb_per_sec: {mb_per_sec:.2}");
                println!("tokens_per_sec: {tokens_per_sec:.0}");
            }
            Ok(())
        }
        Command::Continua {
            input,
            text,
            train_corpus,
            max_train_bytes,
            model,
            ids,
            pieces,
            policy,
        } => {
            use std::io::BufRead;
            let input_text = read_text(input.as_deref(), text)?;
            let mut train_lines: Vec<String> = Vec::new();
            let mut bytes_acc = 0usize;
            if let Some(train_path) = train_corpus {
                let reader = io::BufReader::new(fs::File::open(train_path)?);
                for line in reader.lines() {
                    let line = line?;
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    bytes_acc += trimmed.len();
                    train_lines.push(trimmed.to_string());
                    if bytes_acc >= max_train_bytes {
                        break;
                    }
                }
            } else {
                for line in input_text.lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    bytes_acc += trimmed.len();
                    train_lines.push(trimmed.to_string());
                    if bytes_acc >= max_train_bytes {
                        break;
                    }
                }
            }
            let ub = kototok_core::unibeg::UniBegModel::fit(
                &train_lines,
                true,
                &kototok_core::unibeg::UniBegConfig::default(),
            );
            if let Some(model_path) = model {
                let tok = load_tokenizer_for(&model_path, &policy)?;
                let tok_ids = tok.encode_continua(&input_text, &ub)?;
                if ids || !pieces {
                    let s: Vec<String> = tok_ids.iter().map(|id| id.to_string()).collect();
                    println!("{}", s.join(" "));
                }
                if pieces {
                    let spans = tok.encode_continua_with_offsets(&input_text, &ub)?;
                    let ps: Vec<String> = spans
                        .into_iter()
                        .map(|(id, _, _)| {
                            tok.decode_lossy(&[id])
                        })
                        .collect();
                    println!("{}", ps.join("|"));
                }
            } else {
                for line in input_text.lines() {
                    let spans = ub.segment_text_bytes(line);
                    let words: Vec<&str> = spans
                        .into_iter()
                        .map(|(a, b)| &line[a..b])
                        .filter(|s| !s.chars().all(char::is_whitespace))
                        .collect();
                    if pieces {
                        println!("{}", words.join("|"));
                    } else {
                        println!("{}", words.join(" "));
                    }
                }
            }
            Ok(())
        }
    }
}

fn load_tokenizer_policy(path: &Path, policy: &PolicyArgs) -> Result<Tokenizer, KototokError> {
    Tokenizer::from_model(policy.apply(Model::load_auto(path)?))
}

fn load_tokenizer_for(path: &Path, policy: &EncodePolicyArgs) -> Result<Tokenizer, KototokError> {
    load_tokenizer_policy(path, &policy.policy())
}

fn read_text(input: Option<&Path>, text: Option<String>) -> io::Result<String> {
    if let Some(t) = text {
        return Ok(t);
    }
    if let Some(p) = input {
        return fs::read_to_string(p);
    }
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf)?;
    Ok(buf)
}

struct RefineOutput<'a> {
    path: &'a Path,
    format: Option<ModelFormat>,
    strict_opt_in: bool,
}

enum RefineBoundaries {
    NounParticles,
    OkuriganaEdges,
    Words,
}

fn shift_tag_ranges_for_insertions(tag_ranges: &mut Vec<TagRange>, insertions: &[usize]) {
    if insertions.is_empty() {
        return;
    }
    let left_shifted = |pos: usize| {
        pos + insertions
            .iter()
            .take_while(|&&insert_at| insert_at <= pos)
            .count()
    };
    let right_shifted = |pos: usize| {
        pos + insertions
            .iter()
            .take_while(|&&insert_at| insert_at < pos)
            .count()
    };
    let mut shifted = Vec::with_capacity(tag_ranges.len());
    for range in tag_ranges.drain(..) {
        let start = range.start as usize;
        let end = range.end as usize;
        if start >= end {
            shifted.push(TagRange {
                start: left_shifted(start) as u32,
                end: right_shifted(end) as u32,
                tag: range.tag,
            });
            continue;
        }
        let mut segment_start = start;
        for &split_at in insertions
            .iter()
            .filter(|&&insert_at| start < insert_at && insert_at < end)
        {
            if segment_start < split_at {
                shifted.push(TagRange {
                    start: left_shifted(segment_start) as u32,
                    end: right_shifted(split_at) as u32,
                    tag: range.tag.clone(),
                });
            }
            segment_start = split_at;
        }
        if segment_start < end {
            shifted.push(TagRange {
                start: left_shifted(segment_start) as u32,
                end: right_shifted(end) as u32,
                tag: range.tag,
            });
        }
    }
    *tag_ranges = shifted;
}

/// Boundary-aligned bidirectional merge surgery (Aligned BPE-Knockout).
///
/// Phase A (prune): attributes every predicted piece that strictly contains
/// a gold internal boundary to the merge event that produced it, and
/// inserts a `Prune` event right after that merge.
/// Phase B (graft): finds gold tokens the model under-merges (predicted
/// pieces strictly inside a gold token span) and appends merge events that
/// produce the whole word — a post-hoc vocabulary *repair*, not just
/// deletion. Post-hoc: no retraining needed.
fn refine_model(
    model_path: &Path,
    gold_path: &Path,
    output: RefineOutput<'_>,
    min_violations: usize,
    min_graft_freq: usize,
    tag: Option<String>,
    boundaries: RefineBoundaries,
) -> Result<(), DynError> {
    let mut model = Model::load_auto(model_path)?;
    let tok = Tokenizer::from_model_with_all_layers(model.clone())?;

    let mut fid_to_internal = std::collections::HashMap::new();
    for t in &model.internal_tokens {
        if let Some(fid) = t.final_id {
            fid_to_internal.insert(fid, t.internal_id);
        }
    }
    let mut internal_to_merge: std::collections::HashMap<u32, (usize, u32, u32)> =
        std::collections::HashMap::new();
    for (i, ev) in model.events.iter().enumerate() {
        if let VocabEvent::Merge {
            left,
            right,
            result,
        } = ev
        {
            internal_to_merge.insert(*result, (i, *left, *right));
        }
    }
    let existing_prune_targets: std::collections::HashSet<u32> = model
        .events
        .iter()
        .filter_map(|ev| {
            if let VocabEvent::Prune { target, .. } = ev {
                Some(*target)
            } else {
                None
            }
        })
        .collect();

    // internal_id -> (occurrences, violations)
    let mut stats: std::collections::HashMap<u32, (usize, usize)> =
        std::collections::HashMap::new();
    // token bytes -> distinct observed split chains -> frequency.
    // A word can split differently by context; keeping only one chain
    // leaves other patterns unrepaired, so up to MAX_CHAINS patterns
    // are grafted per word (multi-chain graft).
    let mut graft_map: std::collections::HashMap<
        Vec<u8>,
        std::collections::HashMap<Vec<u32>, usize>,
    > = std::collections::HashMap::new();
    const MAX_CHAINS: usize = 8;
    let mut n_lines = 0usize;
    for line in fs::read_to_string(gold_path)?
        .lines()
        .filter(|l| !l.trim().is_empty())
    {
        let v: serde_json::Value = serde_json::from_str(line)?;
        let Some(text) = v["text"].as_str() else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        n_lines += 1;
        let _text_len = text.len();

        let gold_tokens: Vec<(usize, usize)> = v["byte_spans"]
            .as_array()
            .map(|spans| {
                spans
                    .iter()
                    .filter_map(|s| Some((s[0].as_u64()? as usize, s[1].as_u64()? as usize)))
                    .collect()
            })
            .unwrap_or_default();

        // Violations = predicted pieces covering a linguistically meaningful
        // over-merge boundary. The legacy policy uses noun+particle boundaries
        // (plus optional okurigana word edges); `--prune-word-boundaries`
        // switches to the explicit multilingual byte offsets in the JSONL.
        let mut gbounds: Vec<usize> = if matches!(boundaries, RefineBoundaries::Words) {
            v["word_boundaries"]
                .as_array()
                .map(|bounds| {
                    bounds
                        .iter()
                        .filter_map(|b| b.as_u64().map(|b| b as usize))
                        .collect()
                })
                .unwrap_or_default()
        } else {
            v["noun_particles"]
                .as_array()
                .map(|nps| {
                    nps.iter()
                        .filter_map(|n| n["boundary_byte"].as_u64().map(|b| b as usize))
                        .collect()
                })
                .unwrap_or_default()
        };
        if matches!(boundaries, RefineBoundaries::OkuriganaEdges)
            && let Some(okus) = v["okurigana_words"].as_array()
        {
            for o in okus {
                if let Some(sp) = o["byte_span"].as_array()
                    && let (Some(a), Some(b)) = (sp[0].as_u64(), sp[1].as_u64())
                {
                    gbounds.push(a as usize);
                    gbounds.push(b as usize);
                }
            }
        }
        gbounds.sort_unstable();
        gbounds.dedup();

        let Ok(pieces) = tok.encode_with_offsets(text) else {
            continue;
        };
        for (fid, s, e) in &pieces {
            let Some(&iid) = fid_to_internal.get(fid) else {
                continue;
            };
            let ent = stats.entry(iid).or_default();
            ent.0 += 1;
            // Over-merge: the piece strictly contains a gold boundary. Under-
            // merging (splitting inside oku words) is NOT prunable — it needs
            // more merges, not fewer.
            let crosses = gbounds.iter().any(|&b| *s < b && b < *e);
            if crosses {
                ent.1 += 1;
            }
        }

        // Phase B collection: gold tokens the model under-merges — covered
        // by >=2 predicted pieces that tile the span exactly.
        if min_graft_freq > 0 {
            for &(gs, ge) in &gold_tokens {
                let mut expect = gs;
                let mut inside: Vec<u32> = Vec::new();
                let mut tiled = true;
                for (fid, s, e) in &pieces {
                    if *s < gs || *e > ge {
                        continue;
                    }
                    if *s != expect {
                        tiled = false;
                        break;
                    }
                    expect = *e;
                    match fid_to_internal.get(fid) {
                        Some(&iid) => inside.push(iid),
                        None => {
                            tiled = false;
                            break;
                        }
                    }
                }
                if tiled && expect == ge && inside.len() >= 2 {
                    let key = text.as_bytes()[gs..ge].to_vec();
                    let ent = graft_map.entry(key).or_default();
                    *ent.entry(inside).or_insert(0) += 1;
                }
            }
        }
    }

    let mut inserts: Vec<(usize, VocabEvent)> = Vec::new();
    for (&iid, &(_, viol)) in &stats {
        if viol < min_violations || existing_prune_targets.contains(&iid) {
            continue;
        }
        let Some(&(rank, left, right)) = internal_to_merge.get(&iid) else {
            continue;
        };
        let child_alive = |id: u32| {
            model
                .internal_tokens
                .get(id as usize)
                .and_then(|t| t.final_id)
                .is_some()
        };
        if !(child_alive(left) && child_alive(right)) {
            continue;
        }
        inserts.push((
            rank + 1,
            VocabEvent::Prune {
                target: iid,
                split_into: vec![left, right].into_boxed_slice(),
            },
        ));
    }
    inserts.sort_by(|(a_idx, a_ev), (b_idx, b_ev)| {
        let target = |ev: &VocabEvent| match ev {
            VocabEvent::Prune { target, .. } => *target,
            VocabEvent::Merge { result, .. } => *result,
        };
        b_idx
            .cmp(a_idx)
            .then_with(|| target(a_ev).cmp(&target(b_ev)))
    });
    let mut insertion_positions: Vec<usize> = inserts.iter().map(|(idx, _)| *idx).collect();
    insertion_positions.sort_unstable();

    let pruned_targets: std::collections::HashSet<u32> = inserts
        .iter()
        .filter_map(|(_, ev)| {
            if let VocabEvent::Prune { target, .. } = ev {
                Some(*target)
            } else {
                None
            }
        })
        .collect();

    let phase2 = model.metadata.phase2_start_rank as usize;
    let before_phase2 = insertion_positions
        .iter()
        .filter(|&&idx| idx <= phase2)
        .count();
    let n_pruned = inserts.len();
    // Prunes are rank-sensitive: always insert mid-list at rank+1 so
    // dependent merges cannot consume the target first. Tagged passes
    // record each pruned target in `tagged_prunes` (sparse tags) so the
    // layer stays toggleable without moving the events.
    if let Some(t) = &tag {
        for (_, ev) in &inserts {
            if let VocabEvent::Prune { target, .. } = ev
                && !model
                    .tagged_prunes
                    .iter()
                    .any(|(existing, existing_tag)| existing == target && existing_tag == t)
            {
                model.tagged_prunes.push((*target, t.clone()));
            }
        }
    }
    for (idx, ev) in inserts {
        model.events.insert(idx, ev);
    }
    shift_tag_ranges_for_insertions(&mut model.tag_ranges, &insertion_positions);
    model.metadata.phase2_start_rank += before_phase2 as u32;
    model.metadata.pruned_count += n_pruned;
    let graft_start = model.events.len() as u32;

    // Phase B (graft): append merge events producing under-merged gold
    // tokens. Appended at the end so they only fire where nothing else
    // merges — surgical, never competing with learned vocab.
    let mut pair_to_result: std::collections::HashMap<(u32, u32), u32> =
        std::collections::HashMap::new();
    for ev in &model.events {
        if let VocabEvent::Merge {
            left,
            right,
            result,
        } = ev
        {
            pair_to_result.insert((*left, *right), *result);
        }
    }
    let mut next_iid = model.internal_tokens.len() as u32;
    let mut next_fid = model
        .internal_tokens
        .iter()
        .filter_map(|t| t.final_id)
        .max()
        .map_or(0, |m| m + 1);
    // Flatten word -> [(freq, chain)] sorted by frequency, capped at
    // MAX_CHAINS distinct split patterns per word.
    let mut graft_list: Vec<(usize, Vec<u8>, Vec<u32>)> = Vec::new();
    for (bytes, chains) in graft_map {
        let mut cs: Vec<(usize, Vec<u32>)> = chains.into_iter().map(|(c, f)| (f, c)).collect();
        cs.sort_by(|(a_freq, a_chain), (b_freq, b_chain)| {
            b_freq.cmp(a_freq).then_with(|| a_chain.cmp(b_chain))
        });
        graft_list.extend(
            cs.into_iter()
                .take(MAX_CHAINS)
                .map(|(freq, chain)| (freq, bytes.clone(), chain)),
        );
    }
    graft_list.sort_by(|(a_freq, a_bytes, a_chain), (b_freq, b_bytes, b_chain)| {
        b_freq
            .cmp(a_freq)
            .then_with(|| a_bytes.cmp(b_bytes))
            .then_with(|| a_chain.cmp(b_chain))
    });
    let mut n_grafts = 0usize;
    for (freq, _bytes, chain) in graft_list {
        if freq < min_graft_freq || chain.len() < 2 {
            continue;
        }
        if chain.iter().any(|c| pruned_targets.contains(c)) {
            continue;
        }
        // Every graft prefix can surface independently. Reject the whole chain
        // before adding any merges if it contains part of a fallback scalar.
        if chain
            .iter()
            .any(|&id| std::str::from_utf8(&model.internal_tokens[id as usize].bytes).is_err())
        {
            continue;
        }
        let mut cur = chain[0];
        for &r in &chain[1..] {
            if let Some(&res) = pair_to_result.get(&(cur, r)) {
                cur = res;
                continue;
            }
            let bytes = [
                model.internal_tokens[cur as usize].bytes.as_slice(),
                model.internal_tokens[r as usize].bytes.as_slice(),
            ]
            .concat();
            model.internal_tokens.push(InternalToken {
                internal_id: next_iid,
                bytes: bytes.into(),
                kind: TokenKind::MergedPhase2,
                // Real final_id: a partial chain may surface this token in
                // other contexts, and emitting it must be legal.
                final_id: Some(next_fid),
            });
            pair_to_result.insert((cur, r), next_iid);
            model.events.push(VocabEvent::Merge {
                left: cur,
                right: r,
                result: next_iid,
            });
            cur = next_iid;
            next_iid += 1;
            next_fid += 1;
            n_grafts += 1;
        }
    }
    if let Some(tag) = &tag {
        let end = model.events.len() as u32;
        if end > graft_start {
            model.tag_ranges.push(TagRange {
                start: graft_start,
                end,
                tag: tag.clone(),
            });
        }
    }
    model.metadata.vocab_size = next_fid as usize;
    model.metadata.strict_opt_in |= output.strict_opt_in;

    model.metadata.name = format!("{}-refined", model.metadata.name);
    model.metadata.train_notes =
        format!("aligned-BKO: {n_pruned} prunes + {n_grafts} grafts via {n_lines} gold sentences");
    if let Some(format) = output.format {
        model.save_with_format(output.path, format)?;
    } else {
        model.save_auto(output.path)?;
    }
    println!(
        "refined: {n_pruned} prunes + {n_grafts} grafts ({n_lines} gold lines) -> {}",
        output.path.display()
    );
    Ok(())
}

/// Line-aligned, char-boundary-safe block splitter for parallel bench.
fn line_blocks(text: &str, max_blocks: usize) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let target = (text.len() / max_blocks.max(1)).max(1);
    let mut blocks = Vec::new();
    let mut start = 0usize;
    while start < text.len() {
        let mut want = (start + target).min(text.len());
        while want < text.len() && !text.is_char_boundary(want) {
            want += 1;
        }
        let end = match text[want..].find('\n') {
            Some(off) => want + off + 1,
            None => text.len(),
        };
        blocks.push(&text[start..end]);
        start = end;
    }
    blocks
}
