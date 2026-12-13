use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use thiserror::Error;

/// Binary magic header for `.ktok` serialized tokenizer models.
pub const KTOK_MAGIC: [u8; 4] = *b"KTOK";

/// Binary and metadata format version.
pub const KTOK_FORMAT_VERSION: u32 = 1;

/// Compact little-endian binary `.ktok` payload version.
pub const KTOK_FORMAT_VERSION_V2: u32 = 2;

/// Pre-tokenization strategy controlling boundary splits before BPE merges.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizerMode {
    /// Asymmetric Japanese script-transition DFA: allows `Kanji -> Hiragana`
    /// okurigana inside a chunk while splitting `Hiragana -> Kanji` and other
    /// script transitions.
    AsymScript,
    /// Strict script-boundary baseline: splits on every script transition,
    /// including `Kanji | Hiragana`.
    StrictScript,
    /// GPT-style pre-tokenization baseline: groups all Unicode letters
    /// together regardless of CJK script boundaries.
    StandardGpt,
}

/// Byte representation strategy during vocabulary initialization and merging.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteMode {
    /// IDs `0..128` are mergeable ASCII, IDs `128..256` are non-mergeable
    /// `ByteFallback`, and IDs `>= 256` are complete valid UTF-8 characters
    /// or merged tokens.
    Utf8Atomic,
    /// Standard BBPE baseline where all `0..256` raw bytes are mergeable.
    RawBytes,
}

/// Configuration parameters for DFA pre-tokenization and Phase 2 segments.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct PreTokenizerConfig {
    pub mode: PreTokenizerMode,
    pub byte_mode: ByteMode,
    pub attach_ascii_leading_space: bool,
    pub max_digit_run: usize,
    pub max_chunk_chars: usize,
    pub max_segment_chunks: usize,
    /// Enable multilingual script-aware runs and combining-mark continuation.
    #[serde(default)]
    pub multilingual_scripts: bool,
    /// Attach a single leading ASCII space to hard punctuation chunks.
    #[serde(default)]
    pub attach_space_to_punct: bool,
}

impl Default for PreTokenizerConfig {
    fn default() -> Self {
        Self {
            mode: PreTokenizerMode::AsymScript,
            byte_mode: ByteMode::Utf8Atomic,
            attach_ascii_leading_space: true,
            max_digit_run: 3,
            max_chunk_chars: 128,
            max_segment_chunks: 64,
            multilingual_scripts: false,
            attach_space_to_punct: false,
        }
    }
}

/// Semantic origin of an internal token entry.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Ascii,
    ByteFallback,
    Special,
    AtomicChar,
    MergedPhase1,
    MergedPhase2,
}

/// Inline byte storage for internal tokens. Most learned pieces fit in
/// sixteen bytes, avoiding hundreds of thousands of heap allocations while
/// loading large vocabularies.
pub type TokenBytes = SmallVec<[u8; 16]>;

/// Builds inline token byte storage from a slice.
#[inline]
pub fn token_bytes(bytes: &[u8]) -> TokenBytes {
    SmallVec::from_slice(bytes)
}

/// Entry in the internal token table, indexed by `internal_id`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct InternalToken {
    pub internal_id: u32,
    pub bytes: TokenBytes,
    pub kind: TokenKind,
    /// `Some(0..vocab_size)` if active in the exported vocabulary, `None` if pruned.
    pub final_id: Option<u32>,
}

/// Chronological vocabulary mutation event recorded during training.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub enum VocabEvent {
    Merge { left: u32, right: u32, result: u32 },
    Prune { target: u32, split_into: Box<[u32]> },
}

/// Metadata summarizing a trained `kototok` model.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ModelMetadata {
    pub name: String,
    pub version: u32,
    pub vocab_size: usize,
    pub phase1_vocab_size: usize,
    pub phase2_start_rank: u32,
    pub pruned_count: usize,
    pub invalid_utf8_learned_tokens: usize,
    pub train_notes: String,
    /// Enable tagged refinement layers only when a caller selects them.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub strict_opt_in: bool,
}

/// Script composition breakdown across active vocabulary tokens.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct ScriptBreakdown {
    pub ascii: usize,
    pub hiragana: usize,
    pub katakana: usize,
    pub kanji: usize,
    pub kanji_hiragana: usize,
    pub mixed_utf8: usize,
    pub byte_fallback: usize,
    pub invalid_utf8: usize,
}

/// UTF-8 validity and vocabulary composition audit report.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Utf8AuditReport {
    pub total_internal_tokens: usize,
    pub alive_vocab_size: usize,
    pub alive_non_fallback_tokens: usize,
    pub byte_fallback_tokens: usize,
    pub pruned_tokens: usize,
    pub atomic_char_alive: usize,
    pub phase1_merged_alive: usize,
    pub phase2_merged_alive: usize,
    pub valid_utf8_learned_tokens: usize,
    pub invalid_utf8_learned_tokens: usize,
    pub invalid_utf8_rate: f64,
    pub script_breakdown: ScriptBreakdown,
}

/// A contiguous range of `events` carrying a provenance tag. Grafted
/// merge layers (e.g. `okuri`, `kozh`, `casual`) record their event span
/// so a load-time policy can enable/disable whole layers — one `.ktok`
/// file serves multiple deterministic segmentation policies.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct TagRange {
    pub start: u32,
    pub end: u32,
    pub tag: String,
}

/// Derived DP index, excluded from serialization and logical model equality.
/// Use `Default::default()` when constructing a model from scratch.
#[derive(Clone, Default)]
pub struct DpCache(pub(crate) Option<std::sync::Arc<crate::dp::ByteTrie>>);

impl std::fmt::Debug for DpCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DpCache")
            .field("present", &self.0.is_some())
            .finish()
    }
}

impl PartialEq for DpCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for DpCache {}

/// Complete serialized representation of a trained `kototok` tokenizer.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Model {
    pub metadata: ModelMetadata,
    pub pretok: PreTokenizerConfig,
    pub special_tokens: Vec<(String, u32)>,
    pub internal_tokens: Vec<InternalToken>,
    pub events: Vec<VocabEvent>,
    /// Provenance-tagged event ranges (appended graft layers). Empty for
    /// models produced before tagging existed.
    #[serde(default)]
    pub tag_ranges: Vec<TagRange>,
    /// Sparse tag assignments for `Prune` events, keyed by target
    /// internal id. Prunes are rank-sensitive and must stay mid-list,
    /// so they cannot live inside a `tag_ranges` span; this sparse map
    /// makes them toggleable without moving them.
    #[serde(default)]
    pub tagged_prunes: Vec<(u32, String)>,
    /// Optional acceleration data supplied by the v2 binary reader.
    #[serde(skip)]
    pub dp_cache: DpCache,
}

impl Model {
    /// Selects the default segmentation policy declared by the model.
    pub fn with_default_segmentation(self) -> Self {
        if self.metadata.strict_opt_in {
            self.filtered_by_tags(&std::collections::HashSet::new())
        } else {
            self
        }
    }

    /// Merge events inside a `tag_ranges` span whose tag is disabled are
    /// dropped; the produced tokens simply become unreachable (graceful
    /// degradation to smaller pieces). Tagged prunes are dropped when their
    /// provenance tag is disabled. Event indices, `phase2_start_rank`, and
    /// surviving tag ranges are compacted to match the filtered event list.
    /// Opt-in models also drop the final IDs of disabled grafts.
    pub fn filtered_by_tags(&self, enabled: &std::collections::HashSet<String>) -> Model {
        let mut m = self.clone();
        m.metadata.strict_opt_in = false;
        let disabled: Vec<&TagRange> = m
            .tag_ranges
            .iter()
            .filter(|r| !enabled.contains(&r.tag))
            .collect();
        let disabled_prunes: std::collections::HashSet<u32> = m
            .tagged_prunes
            .iter()
            .filter(|(_, t)| !enabled.contains(t))
            .map(|(id, _)| *id)
            .collect();
        if disabled.is_empty() && disabled_prunes.is_empty() {
            return m;
        }
        let old_len = m.events.len();
        let mut kept_before = Vec::with_capacity(old_len + 1);
        kept_before.push(0u32);
        let mut new_events = Vec::with_capacity(old_len);
        let mut disabled_grafts = std::collections::HashSet::new();
        for (i, ev) in m.events.iter().enumerate() {
            let i = i as u32;
            let in_disabled_range = disabled.iter().any(|r| r.start <= i && i < r.end);
            let disabled_prune =
                matches!(ev, VocabEvent::Prune { target, .. } if disabled_prunes.contains(target));
            if !in_disabled_range && !disabled_prune {
                new_events.push(ev.clone());
            } else if self.metadata.strict_opt_in
                && let VocabEvent::Merge { result, .. } = ev
            {
                disabled_grafts.insert(*result);
            }
            kept_before.push(new_events.len() as u32);
        }

        let old_phase2 = m.metadata.phase2_start_rank;
        let phase2_pos = usize::min(old_phase2 as usize, old_len);
        let removed_before_phase2 = (phase2_pos as u32).saturating_sub(kept_before[phase2_pos]);
        m.metadata.phase2_start_rank = old_phase2.saturating_sub(removed_before_phase2);
        if !disabled_grafts.is_empty() {
            for event in &new_events {
                if let VocabEvent::Merge { result, .. } = event {
                    disabled_grafts.remove(result);
                }
            }
            for token in &mut m.internal_tokens {
                if disabled_grafts.contains(&token.internal_id) {
                    token.final_id = None;
                }
            }
            m.metadata.vocab_size = m.vocab_size();
        }
        m.events = new_events;
        m.tag_ranges = m
            .tag_ranges
            .iter()
            .filter(|r| enabled.contains(&r.tag))
            .map(|r| {
                let start = usize::min(r.start as usize, old_len);
                let end = usize::min(r.end as usize, old_len);
                TagRange {
                    start: kept_before[start],
                    end: kept_before[end],
                    tag: r.tag.clone(),
                }
            })
            .collect();
        m.tagged_prunes.retain(|(_, tag)| enabled.contains(tag));
        m
    }

    /// All tag names present in the model.
    pub fn tags(&self) -> Vec<String> {
        let mut v: Vec<String> = self.tag_ranges.iter().map(|r| r.tag.clone()).collect();
        v.extend(self.tagged_prunes.iter().map(|(_, t)| t.clone()));
        v.sort();
        v.dedup();
        v
    }
}

/// Errors returned by `kototok-core` encoding, decoding, and serialization APIs.
#[derive(Error, Debug)]
pub enum KototokError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid model format: {0}")]
    InvalidFormat(String),
    #[error("invalid token id: {0}")]
    InvalidTokenId(u32),
    #[error("decoded bytes are not valid UTF-8: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),
    #[error("pruned internal token {0} survived encoding")]
    PrunedTokenEmitted(u32),
}

pub(crate) const MAX_SPARSE_ID_GAP: u64 = 1_048_576;

impl Model {
    /// Validates that sparse `final_id`s cannot force an enormous decode table.
    pub(crate) fn validate_final_id_sparsity(&self) -> Result<(), KototokError> {
        let mut alive_count = 0;
        let mut slots = 0;
        for tok in &self.internal_tokens {
            if let Some(id) = tok.final_id {
                alive_count += 1;
                slots = slots.max(u64::from(id) + 1);
            }
        }
        Self::check_final_id_range(alive_count, slots)
    }

    pub(crate) fn check_final_id_range(alive_count: u64, slots: u64) -> Result<(), KototokError> {
        if slots > alive_count + MAX_SPARSE_ID_GAP || slots > usize::MAX as u64 {
            return Err(KototokError::InvalidFormat(
                "model token IDs are too sparse for the decode table".into(),
            ));
        }
        Ok(())
    }

    /// Returns the number of active tokens in the final vocabulary.
    pub fn vocab_size(&self) -> usize {
        let count = self
            .internal_tokens
            .iter()
            .filter(|tok| tok.final_id.is_some())
            .count();
        if count > 0 {
            count
        } else {
            self.metadata.vocab_size
        }
    }

    /// Maps each `final_id` (`0..vocab_size()`) to its byte slice.
    pub fn final_id_to_bytes(&self) -> Vec<&[u8]> {
        let size = self
            .internal_tokens
            .iter()
            .filter_map(|tok| tok.final_id)
            .map(|id| id as usize + 1)
            .max()
            .unwrap_or(0);
        let mut table: Vec<&[u8]> = vec![&[]; size];
        for tok in &self.internal_tokens {
            if let Some(fid) = tok.final_id {
                table[fid as usize] = tok.bytes.as_slice();
            }
        }
        table
    }

    /// Audits UTF-8 validity, pruning counts, and script breakdown across the vocabulary.
    pub fn audit_utf8_validity(&self) -> Utf8AuditReport {
        let mut alive_vocab_size = 0usize;
        let mut alive_non_fallback_tokens = 0usize;
        let mut byte_fallback_tokens = 0usize;
        let mut pruned_tokens = 0usize;
        let mut atomic_char_alive = 0usize;
        let mut phase1_merged_alive = 0usize;
        let mut phase2_merged_alive = 0usize;
        let mut valid_utf8_learned_tokens = 0usize;
        let mut invalid_utf8_learned_tokens = 0usize;
        let mut breakdown = ScriptBreakdown::default();

        for tok in &self.internal_tokens {
            if tok.final_id.is_none() {
                pruned_tokens += 1;
                continue;
            }
            alive_vocab_size += 1;

            if tok.kind == TokenKind::ByteFallback {
                byte_fallback_tokens += 1;
                breakdown.byte_fallback += 1;
                continue;
            }

            alive_non_fallback_tokens += 1;
            let is_learned = matches!(
                tok.kind,
                TokenKind::AtomicChar | TokenKind::MergedPhase1 | TokenKind::MergedPhase2
            );
            match tok.kind {
                TokenKind::AtomicChar => atomic_char_alive += 1,
                TokenKind::MergedPhase1 => phase1_merged_alive += 1,
                TokenKind::MergedPhase2 => phase2_merged_alive += 1,
                TokenKind::Ascii | TokenKind::Special | TokenKind::ByteFallback => {}
            }

            match std::str::from_utf8(&tok.bytes) {
                Ok(text) => {
                    if is_learned {
                        valid_utf8_learned_tokens += 1;
                    }
                    classify_token_script(text, &mut breakdown);
                }
                Err(_) => {
                    invalid_utf8_learned_tokens += 1;
                    breakdown.invalid_utf8 += 1;
                }
            }
        }

        let invalid_utf8_rate = if alive_non_fallback_tokens == 0 {
            0.0
        } else {
            invalid_utf8_learned_tokens as f64 / alive_non_fallback_tokens as f64
        };

        Utf8AuditReport {
            total_internal_tokens: self.internal_tokens.len(),
            alive_vocab_size,
            alive_non_fallback_tokens,
            byte_fallback_tokens,
            pruned_tokens,
            atomic_char_alive,
            phase1_merged_alive,
            phase2_merged_alive,
            valid_utf8_learned_tokens,
            invalid_utf8_learned_tokens,
            invalid_utf8_rate,
            script_breakdown: breakdown,
        }
    }
}

fn is_hiragana(ch: char) -> bool {
    matches!(ch as u32, 0x3041..=0x3096 | 0x309D..=0x309F | 0x30FC)
}

fn is_katakana(ch: char) -> bool {
    matches!(ch as u32, 0x30A1..=0x30FA | 0x30FD..=0x30FF | 0xFF66..=0xFF9F | 0x30FC)
}

fn is_kanji(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F | 0x3005..=0x3007
    )
}

fn classify_token_script(text: &str, breakdown: &mut ScriptBreakdown) {
    if text.is_empty() {
        breakdown.mixed_utf8 += 1;
        return;
    }
    if text.is_ascii() {
        breakdown.ascii += 1;
        return;
    }

    let mut has_hira = false;
    let mut has_kata = false;
    let mut has_kanji = false;
    let mut has_other = false;

    for ch in text.chars() {
        if is_kanji(ch) {
            has_kanji = true;
        } else if ch == 'ー' {
            if has_kata {
                has_kata = true;
            } else if has_hira {
                has_hira = true;
            } else {
                has_other = true;
            }
        } else if is_hiragana(ch) {
            has_hira = true;
        } else if is_katakana(ch) {
            has_kata = true;
        } else {
            has_other = true;
        }
    }

    match (has_kanji, has_hira, has_kata, has_other) {
        (true, false, false, false) => breakdown.kanji += 1,
        (false, true, false, false) => breakdown.hiragana += 1,
        (false, false, true, false) => breakdown.katakana += 1,
        (true, true, false, false) => breakdown.kanji_hiragana += 1,
        _ => breakdown.mixed_utf8 += 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(i: u32) -> VocabEvent {
        VocabEvent::Merge {
            left: i,
            right: i,
            result: i,
        }
    }

    #[test]
    fn filtered_by_tags_compacts_phase2_rank_ranges_and_prunes() {
        let mut model = Model {
            metadata: ModelMetadata {
                name: "tags".into(),
                version: 1,
                vocab_size: 0,
                phase1_vocab_size: 0,
                phase2_start_rank: 3,
                pruned_count: 0,
                invalid_utf8_learned_tokens: 0,
                train_notes: String::new(),
                strict_opt_in: false,
            },
            pretok: PreTokenizerConfig::default(),
            special_tokens: vec![],
            internal_tokens: vec![],
            events: vec![
                event(0),
                VocabEvent::Prune {
                    target: 77,
                    split_into: vec![1, 2].into_boxed_slice(),
                },
                event(2),
                event(3),
                event(4),
                event(5),
            ],
            tag_ranges: vec![
                TagRange {
                    start: 3,
                    end: 5,
                    tag: "drop".into(),
                },
                TagRange {
                    start: 5,
                    end: 6,
                    tag: "keep".into(),
                },
            ],
            tagged_prunes: vec![(77, "drop-prune".into()), (88, "keep-prune".into())],
            dp_cache: Default::default(),
        };
        model.events[1] = VocabEvent::Prune {
            target: 77,
            split_into: vec![1, 2].into_boxed_slice(),
        };

        let filtered = model.filtered_by_tags(&std::collections::HashSet::from([
            "keep".to_string(),
            "keep-prune".to_string(),
        ]));
        assert_eq!(filtered.events, vec![event(0), event(2), event(5),]);
        assert_eq!(filtered.metadata.phase2_start_rank, 2);
        assert_eq!(
            filtered.tag_ranges,
            vec![TagRange {
                start: 2,
                end: 3,
                tag: "keep".into(),
            }]
        );
        assert_eq!(filtered.tagged_prunes, vec![(88, "keep-prune".into())]);

        assert_eq!(model.clone().with_default_segmentation(), model);
        let mut opt_in = model.clone();
        opt_in.metadata.strict_opt_in = true;
        assert_eq!(
            opt_in.with_default_segmentation(),
            model.filtered_by_tags(&std::collections::HashSet::new())
        );
    }
}
