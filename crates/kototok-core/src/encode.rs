//! Event-ordered tokenizer encoder.
//!
//! Replay semantics are strictly chronological (PickyBPE): merge and prune
//! events are executed in rank order off a min-heap over a doubly-linked node
//! arena, and executing an event at rank `r` may only enqueue events with
//! `rank > r`. This makes merge/prune cycles mathematically impossible and
//! gives worst-case `O(N)` behavior per Phase-1 chunk plus per Phase-2
//! segment.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, OnceLock};

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::decode::{self as dec, FinalByteTable};
use crate::dp::ByteTrie;
use crate::model::{ByteMode, KototokError, Model, TokenKind, VocabEvent};
use crate::pretok::{PreToken, pretokenize_into};

const NIL: usize = usize::MAX;
const KIND_MERGE: u8 = 0;
const KIND_PRUNE: u8 = 1;
const PHASE1_CACHE_CAP: usize = 32_768;
const PHASE1_CACHE_MAX_CHUNK: usize = 128;
const PHASE2_CACHE_CAP: usize = 32_768;
const PHASE2_CACHE_MAX_IDS: usize = 256;
/// Upper bound on per-call pre-reserved spans/tokens (4 MiB worth).
const RESERVE_CAP: usize = 1 << 20;

static NEXT_UID: AtomicU64 = AtomicU64::new(1);

/// Phase-1 result cache: tokenizer uid -> (chunk bytes -> internal ids).
///
/// Keys are inline `SmallVec`s rather than boxed slices: pre-token chunks are
/// short, so fills stay off the heap. Keys longer than the inline capacity are
/// still correct, they just allocate.
type Phase1Key = SmallVec<[u8; 16]>;
type Phase2Key = SmallVec<[u32; 12]>;
type Phase1Cache = FxHashMap<u64, FxHashMap<Phase1Key, SmallVec<[u32; 8]>>>;
type Phase2Cache = FxHashMap<u64, FxHashMap<Phase2Key, SmallVec<[u32; 8]>>>;

thread_local! {
    /// Per-thread Phase-1 chunk cache, namespaced by `Tokenizer::uid`.
    static PHASE1_CACHE: RefCell<Phase1Cache> = RefCell::new(FxHashMap::default());
    static PHASE2_CACHE: RefCell<Phase2Cache> = RefCell::new(FxHashMap::default());
}

type Heap = BinaryHeap<Reverse<(u32, usize, u8, usize)>>;

const EMPTY_MERGE_KEY: u64 = u64::MAX;

/// Encoder algorithm selection.
///
/// `Bpe` is the trained merge/prune event replay and the default everywhere.
/// `MinTokenDp` is the optional exact minimum-token tiling over the same alive
/// final vocabulary (CLI `--mode dp`): it never emits more tokens than `Bpe`
/// and stays lossless, but it is slower because it searches a byte trie at
/// every input position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EncodeMode {
    /// Chronological merge-event replay (default).
    #[default]
    Bpe,
    /// Exact minimum-token dynamic programming over the final vocabulary.
    MinTokenDp,
    /// Replay within dictionary-free word boundaries.
    Word,
}

impl EncodeMode {
    /// CLI / logging name.
    pub fn as_str(self) -> &'static str {
        match self {
            EncodeMode::Bpe => "bpe",
            EncodeMode::MinTokenDp => "dp",
            EncodeMode::Word => "word",
        }
    }
}

#[derive(Clone, Copy)]
struct MergeSlot {
    key: u64,
    rank_result: u64,
}

#[derive(Clone, Copy)]
struct MergeItem {
    left: u32,
    right: u32,
    rank: u32,
    result: u32,
}

struct MergeShardTable {
    slots: Vec<MergeSlot>,
    mask: usize,
}

impl MergeShardTable {
    fn with_entries(capacity_hint: usize) -> Self {
        let capacity = (capacity_hint.max(16) * 3 / 2).next_power_of_two();
        Self {
            slots: vec![
                MergeSlot {
                    key: EMPTY_MERGE_KEY,
                    rank_result: 0,
                };
                capacity
            ],
            mask: capacity - 1,
        }
    }

    fn insert(&mut self, key: u64, hash: usize, rank: u32, result: u32) {
        let mut pos = (hash >> MERGE_SHARD_BITS) & self.mask;
        loop {
            let slot = &mut self.slots[pos];
            if slot.key == EMPTY_MERGE_KEY || slot.key == key {
                slot.key = key;
                slot.rank_result = (u64::from(rank) << 32) | u64::from(result);
                return;
            }
            pos = (pos + 1) & self.mask;
        }
    }
}

const MERGE_SHARD_BITS: usize = 3;
const MERGE_SHARDS: usize = 1 << MERGE_SHARD_BITS;

/// Cache-friendly open-addressed merge table keyed by `(left, right)`.
/// Merge lookup is the encoder's hottest operation, so unlike a general-purpose
/// hash map this stores exactly one flat 16-byte slot per probe position. Eight
/// independent shards also let model compilation populate the table in parallel.
struct MergeTable {
    shards: Vec<MergeShardTable>,
}

impl MergeTable {
    fn build(buckets: Vec<Vec<MergeItem>>) -> Self {
        let total: usize = buckets.iter().map(Vec::len).sum();
        let build_shard = |items: Vec<MergeItem>| {
            let mut shard = MergeShardTable::with_entries(items.len());
            for item in items {
                let key = Self::key(item.left, item.right);
                shard.insert(key, Self::hash(key), item.rank, item.result);
            }
            shard
        };
        // For small tables thread launch costs more than the inserts.
        let shards = if total < 65_536 {
            buckets.into_iter().map(build_shard).collect()
        } else {
            std::thread::scope(|scope| {
                let handles: Vec<_> = buckets
                    .into_iter()
                    .map(|items| scope.spawn(move || build_shard(items)))
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().expect("merge table builder panicked"))
                    .collect()
            })
        };
        Self { shards }
    }

    #[inline]
    fn key(left: u32, right: u32) -> u64 {
        (u64::from(left) << 32) | u64::from(right)
    }

    #[inline]
    fn hash(key: u64) -> usize {
        let mixed = key.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_right(32);
        mixed as usize
    }

    #[inline]
    fn shard_index_hash(hash: usize) -> usize {
        hash & (MERGE_SHARDS - 1)
    }

    #[inline]
    fn shard_index_key(key: u64) -> usize {
        Self::shard_index_hash(Self::hash(key))
    }

    fn buckets(events: usize) -> Vec<Vec<MergeItem>> {
        // Leave some room for uneven hash distribution between shards.
        let capacity = events.div_ceil(MERGE_SHARDS);
        (0..MERGE_SHARDS)
            .map(|_| Vec::with_capacity(capacity + capacity / 8))
            .collect()
    }

    #[inline]
    fn push_bucket(buckets: &mut [Vec<MergeItem>], left: u32, right: u32, rank: u32, result: u32) {
        let key = Self::key(left, right);
        buckets[Self::shard_index_key(key)].push(MergeItem {
            left,
            right,
            rank,
            result,
        });
    }

    #[inline]
    fn get(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let key = Self::key(left, right);
        let hash = Self::hash(key);
        let shard = &self.shards[Self::shard_index_hash(hash)];
        let mut pos = (hash >> MERGE_SHARD_BITS) & shard.mask;
        loop {
            let slot = shard.slots[pos];
            if slot.key == key {
                let rank = (slot.rank_result >> 32) as u32;
                let result = slot.rank_result as u32;
                return Some((rank, result));
            }
            if slot.key == EMPTY_MERGE_KEY {
                return None;
            }
            pos = (pos + 1) & shard.mask;
        }
    }
}

struct EngineScratch {
    nodes: Vec<Node>,
    heap: Heap,
}

thread_local! {
    static ENGINE_SCRATCH: RefCell<EngineScratch> = const {
        RefCell::new(EngineScratch {
            nodes: Vec::new(),
            heap: BinaryHeap::new(),
        })
    };
    static ENCODE_SCRATCH: RefCell<EncodeScratch> = const {
        RefCell::new(EncodeScratch {
            pts: Vec::new(),
            segment: Vec::new(),
        })
    };
}

struct EncodeScratch {
    pts: Vec<PreToken>,
    segment: Vec<u32>,
}

#[derive(Clone, Copy)]
struct Node {
    id: u32,
    order: usize,
    prev: usize,
    next: usize,
    alive: bool,
}

struct TokenIndex {
    char_to_id: FxHashMap<char, u32>,
    internal_to_final: Vec<Option<u32>>,
    final_to_internal: Vec<usize>,
}

impl TokenIndex {
    fn inverse(model: &Model, slots: usize) -> Vec<usize> {
        let mut inverse = vec![usize::MAX; slots];
        for (index, token) in model.internal_tokens.iter().enumerate() {
            if let Some(id) = token.final_id {
                inverse[id as usize] = index;
            }
        }
        inverse
    }

    fn build(model: &Model) -> Result<Self, KototokError> {
        let n_internal = model.internal_tokens.len();
        if n_internal < 256 {
            return Err(KototokError::InvalidFormat(
                "internal token table must contain at least 256 byte-level entries".into(),
            ));
        }
        let mut internal_to_final = Vec::with_capacity(n_internal);
        let mut slots = 0;
        let mut alive_count = 0;
        let mut total_bytes = 0;
        let mut atomic_count = 0;
        for (idx, tok) in model.internal_tokens.iter().enumerate() {
            atomic_count += usize::from(tok.kind == TokenKind::AtomicChar);
            internal_to_final.push(tok.final_id);
            if let Some(id) = tok.final_id {
                slots = slots.max(u64::from(id) + 1);
                alive_count += 1;
                total_bytes += tok.bytes.len() as u64;
            }
            if tok.internal_id as usize != idx {
                return Err(KototokError::InvalidFormat(format!(
                    "internal token table index {idx} has mismatched internal_id {}",
                    tok.internal_id
                )));
            }
        }
        for (b, tok) in model.internal_tokens.iter().enumerate().take(256) {
            if tok.bytes.as_slice() != [b as u8] {
                return Err(KototokError::InvalidFormat(format!(
                    "byte-level entry {b} does not map to its raw byte"
                )));
            }
        }

        Model::check_final_id_range(alive_count, slots)?;
        // Preserve the original decode table's 32-bit byte limit.
        if total_bytes > u64::from(u32::MAX) {
            return Err(KototokError::InvalidFormat(
                "final token byte arena exceeds u32 offsets".into(),
            ));
        }
        let final_to_internal = Self::inverse(model, slots as usize);

        let mut char_to_id = FxHashMap::with_capacity_and_hasher(atomic_count, Default::default());
        for tok in model
            .internal_tokens
            .iter()
            .filter(|tok| tok.kind == TokenKind::AtomicChar)
            .take(atomic_count)
        {
            let s = std::str::from_utf8(&tok.bytes).map_err(|_| {
                KototokError::InvalidFormat(format!(
                    "AtomicChar {} has invalid UTF-8 bytes",
                    tok.internal_id
                ))
            })?;
            let mut chars = s.chars();
            match (chars.next(), chars.next()) {
                (Some(ch), None) => {
                    char_to_id.insert(ch, tok.internal_id);
                }
                _ => {
                    return Err(KototokError::InvalidFormat(format!(
                        "AtomicChar {} is not exactly one character",
                        tok.internal_id
                    )));
                }
            }
        }

        Ok(Self {
            char_to_id,
            internal_to_final,
            final_to_internal,
        })
    }
}

struct EventIndex {
    merge_phase1: MergeTable,
    merge_phase2: MergeTable,
    prune_index: Vec<u32>,
    prune_entries: Vec<(u32, Box<[u32]>)>,
}

impl EventIndex {
    fn build(model: &Model) -> Result<Self, KototokError> {
        let n_internal = model.internal_tokens.len();
        let phase2_start_rank = model.metadata.phase2_start_rank;
        let phase1_len = model.events.len().min(phase2_start_rank as usize);
        let mut merge_buckets_phase1 = MergeTable::buckets(phase1_len);
        let mut merge_buckets_phase2 = MergeTable::buckets(model.events.len() - phase1_len);
        let mut prune_index = Vec::new();
        let mut prune_entries: Vec<(u32, Box<[u32]>)> = Vec::new();
        for (rank, ev) in model.events.iter().enumerate() {
            let rank = rank as u32;
            match ev {
                VocabEvent::Merge {
                    left,
                    right,
                    result,
                } => {
                    for id in [*left, *right, *result] {
                        if id as usize >= n_internal {
                            return Err(KototokError::InvalidFormat(format!(
                                "merge event {rank} references internal id {id} out of range"
                            )));
                        }
                    }
                    if rank < phase2_start_rank {
                        MergeTable::push_bucket(
                            &mut merge_buckets_phase1,
                            *left,
                            *right,
                            rank,
                            *result,
                        );
                    } else {
                        MergeTable::push_bucket(
                            &mut merge_buckets_phase2,
                            *left,
                            *right,
                            rank,
                            *result,
                        );
                    }
                }
                VocabEvent::Prune { target, split_into } => {
                    if *target as usize >= n_internal
                        || split_into.iter().any(|id| *id as usize >= n_internal)
                    {
                        return Err(KototokError::InvalidFormat(format!(
                            "prune event {rank} references internal id out of range"
                        )));
                    }
                    if prune_index.is_empty() {
                        prune_index.resize(n_internal, u32::MAX);
                    }
                    let slot = &mut prune_index[*target as usize];
                    if *slot == u32::MAX {
                        *slot = u32::try_from(prune_entries.len()).map_err(|_| {
                            KototokError::InvalidFormat("too many prune entries".into())
                        })?;
                        prune_entries.push((rank, split_into.clone()));
                    } else {
                        // Keep the earliest chronological prune for a target.
                        let entry = &mut prune_entries[*slot as usize];
                        if entry.0 > rank {
                            *entry = (rank, split_into.clone());
                        }
                    }
                }
            }
        }

        let merge_phase1 = MergeTable::build(merge_buckets_phase1);
        let merge_phase2 = MergeTable::build(merge_buckets_phase2);

        Ok(Self {
            merge_phase1,
            merge_phase2,
            prune_index,
            prune_entries,
        })
    }
}

type CompileLayers = Box<dyn FnOnce() -> Result<Tokenizer, KototokError> + Send + Sync>;

/// The default policy removes opt-in events and graft IDs. Keep the original
/// model for word mode without compiling a second set of merge tables until
/// requested. Its inverse vocabulary is needed even for decode-only callers.
struct WordLayers {
    source_model: Arc<Model>,
    final_to_internal: Vec<usize>,
    compiled: LazyLock<Result<Tokenizer, KototokError>, CompileLayers>,
}

/// A compiled `kototok` tokenizer. Cheap to share: it is `Send + Sync` and
/// keeps no mutable state, so `&Tokenizer` is safe across Rayon threads.
pub struct Tokenizer {
    model: Arc<Model>,
    char_to_id: FxHashMap<char, u32>,
    /// Phase-1 and Phase-2 `(left, right) -> (rank, result)` merge tables.
    merge_phase1: MergeTable,
    merge_phase2: MergeTable,
    /// internal_id -> sparse `prune_entries` index for `VocabEvent::Prune`.
    prune_index: Vec<u32>,
    /// (rank, split_into) entries for pruned internal ids.
    prune_entries: Vec<(u32, Box<[u32]>)>,
    internal_to_final: Vec<Option<u32>>,
    final_to_internal: Vec<usize>,
    /// Validate the v2 index or build a new one on the first DP encode.
    dp_trie: OnceLock<Arc<ByteTrie>>,
    word_layers: Option<Box<WordLayers>>,
    phase2_start_rank: u32,
    has_phase2: bool,
    has_prunes: bool,
    uid: u64,
}

impl Tokenizer {
    /// Compiles a `Model` using its default segmentation policy. Opt-in
    /// refinements remain available to [`Tokenizer::encode_word`].
    pub fn from_model(model: Model) -> Result<Self, KototokError> {
        if !model.metadata.strict_opt_in
            || (model.tag_ranges.is_empty() && model.tagged_prunes.is_empty())
        {
            return Self::from_model_with_all_layers(model.with_default_segmentation());
        }
        let default = model.filtered_by_tags(&Default::default());
        let mut tok = Self::from_model_with_all_layers(default)?;
        model.validate_final_id_sparsity()?;
        let source_model = Arc::new(model);
        let slots = source_model
            .internal_tokens
            .iter()
            .filter_map(|t| t.final_id)
            .max()
            .map_or(0, |id| id as usize + 1);
        let final_to_internal = TokenIndex::inverse(&source_model, slots);
        let compiled_model = Arc::clone(&source_model);
        tok.word_layers = Some(Box::new(WordLayers {
            source_model,
            final_to_internal,
            compiled: LazyLock::new(Box::new(move || {
                Self::from_model_with_all_layers_shared(compiled_model)
            })),
        }));
        Ok(tok)
    }

    /// Compiles a `Model` with all retained refinement layers enabled.
    pub fn from_model_with_all_layers(model: Model) -> Result<Self, KototokError> {
        Self::from_model_with_all_layers_shared(Arc::new(model))
    }

    fn from_model_with_all_layers_shared(model: Arc<Model>) -> Result<Self, KototokError> {
        // On large models the token and event tables are independent scans.
        // Keep small compilations local to avoid paying for thread startup.
        let (tokens, events) = if model.events.len() >= 32_768 {
            std::thread::scope(|scope| {
                let worker = scope.spawn(|| TokenIndex::build(&model));
                let events = EventIndex::build(&model);
                let tokens = worker.join().expect("token index builder panicked")?;
                Ok::<_, KototokError>((tokens, events?))
            })?
        } else {
            (TokenIndex::build(&model)?, EventIndex::build(&model)?)
        };
        let phase2_start_rank = model.metadata.phase2_start_rank;
        let has_prunes = !events.prune_entries.is_empty();
        let has_phase2 = phase2_start_rank < model.events.len() as u32;
        let uid = NEXT_UID.fetch_add(1, Ordering::Relaxed);

        Ok(Self {
            model,
            char_to_id: tokens.char_to_id,
            merge_phase1: events.merge_phase1,
            merge_phase2: events.merge_phase2,
            prune_index: events.prune_index,
            prune_entries: events.prune_entries,
            internal_to_final: tokens.internal_to_final,
            final_to_internal: tokens.final_to_internal,
            dp_trie: OnceLock::new(),
            word_layers: None,
            phase2_start_rank,
            has_phase2,
            has_prunes,
            uid,
        })
    }

    /// The underlying model compiled with the default segmentation policy.
    pub fn model(&self) -> &Model {
        self.model.as_ref()
    }

    /// The model to use for native-format round-trips. For a default-loaded
    /// strict opt-in model this retains the disabled refinement layers and
    /// the opt-in policy metadata that [`Tokenizer::model`] intentionally
    /// filters out of the default encoder.
    pub fn native_model(&self) -> &Model {
        self.word_layers
            .as_ref()
            .map_or(self.model.as_ref(), |layers| layers.source_model.as_ref())
    }

    /// One more than the maximum final ID reachable from [`Tokenizer::encode_word`].
    ///
    /// This can exceed the default vocabulary size when strict opt-in layers
    /// use final IDs that the default policy disables.
    pub fn word_vocab_size(&self) -> usize {
        self.word_layers
            .as_ref()
            .map_or(self.final_to_internal.len(), |layers| {
                layers.final_to_internal.len()
            })
    }

    #[inline]
    fn merge_table(&self, rank_min: u32) -> &MergeTable {
        if rank_min >= self.phase2_start_rank {
            &self.merge_phase2
        } else {
            &self.merge_phase1
        }
    }

    #[inline]
    fn try_enqueue_merge(
        &self,
        nodes: &[Node],
        heap: &mut Heap,
        idx: usize,
        min_rank: u32,
        rank_limit: u32,
    ) {
        let n = &nodes[idx];
        let m = n.next;
        if m == NIL {
            return;
        }
        if let Some((rank, _result)) = self.merge_table(min_rank).get(n.id, nodes[m].id)
            && rank >= min_rank
            && rank < rank_limit
        {
            heap.push(Reverse((rank, n.order, KIND_MERGE, idx)));
        }
    }

    #[inline]
    fn try_enqueue_prune(
        &self,
        nodes: &[Node],
        heap: &mut Heap,
        idx: usize,
        min_rank: u32,
        rank_limit: u32,
    ) {
        if !self.has_prunes {
            return;
        }
        if let Some(&entry_idx) = self.prune_index.get(nodes[idx].id as usize)
            && entry_idx != u32::MAX
        {
            let rank = self.prune_entries[entry_idx as usize].0;
            if rank >= min_rank && rank < rank_limit {
                heap.push(Reverse((rank, nodes[idx].order, KIND_PRUNE, idx)));
            }
        }
    }

    /// Runs the monotonic event engine over `initial` internal ids.
    ///
    /// Only events with `rank_min <= rank < rank_limit` execute; events created
    /// while executing rank `r` must have `rank > r`, guaranteeing
    /// chronological termination.
    fn run_engine(&self, initial: &[u32], rank_min: u32, rank_limit: u32) -> SmallVec<[u32; 8]> {
        ENGINE_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let EngineScratch { nodes, heap } = &mut *scratch;
            self.run_engine_with_scratch(initial, rank_min, rank_limit, nodes, heap)
        })
    }

    fn run_engine_with_scratch(
        &self,
        initial: &[u32],
        rank_min: u32,
        rank_limit: u32,
        nodes: &mut Vec<Node>,
        heap: &mut Heap,
    ) -> SmallVec<[u32; 8]> {
        nodes.clear();
        heap.clear();
        nodes.reserve(initial.len().saturating_mul(2) + 8);
        for (pos, &id) in initial.iter().enumerate() {
            nodes.push(Node {
                id,
                order: pos,
                prev: if pos == 0 { NIL } else { pos - 1 },
                next: if pos + 1 == initial.len() {
                    NIL
                } else {
                    pos + 1
                },
                alive: true,
            });
        }
        let mut head = if initial.is_empty() { NIL } else { 0 };
        for idx in 0..initial.len() {
            self.try_enqueue_merge(nodes, heap, idx, rank_min, rank_limit);
            self.try_enqueue_prune(nodes, heap, idx, rank_min, rank_limit);
        }

        while let Some(Reverse((rank, _order, kind, idx))) = heap.pop() {
            match kind {
                KIND_MERGE => {
                    let n = nodes[idx];
                    if !n.alive || n.next == NIL {
                        continue;
                    }
                    let m = n.next;
                    if !nodes[m].alive {
                        continue;
                    }
                    let Some((r, result)) = self.merge_table(rank_min).get(n.id, nodes[m].id)
                    else {
                        continue;
                    };
                    if r != rank {
                        continue;
                    }
                    // Splice merged node in place of (idx, m).
                    let p = n.prev;
                    let nx = nodes[m].next;
                    let new_idx = nodes.len();
                    nodes.push(Node {
                        id: result,
                        order: n.order,
                        prev: p,
                        next: nx,
                        alive: true,
                    });
                    nodes[idx].alive = false;
                    nodes[m].alive = false;
                    if p != NIL {
                        nodes[p].next = new_idx;
                    } else {
                        head = new_idx;
                    }
                    if nx != NIL {
                        nodes[nx].prev = new_idx;
                    }
                    // Chronological enqueue: only rank > cur_rank.
                    let min = rank + 1;
                    self.try_enqueue_merge(nodes, heap, new_idx, min, rank_limit);
                    if p != NIL {
                        self.try_enqueue_merge(nodes, heap, p, min, rank_limit);
                    }
                    self.try_enqueue_prune(nodes, heap, new_idx, min, rank_limit);
                }
                _ => {
                    // KIND_PRUNE
                    let n = nodes[idx];
                    if !n.alive {
                        continue;
                    }
                    let Some(&entry_idx) = self.prune_index.get(n.id as usize) else {
                        continue;
                    };
                    if entry_idx == u32::MAX {
                        continue;
                    }
                    let (r, split) = &self.prune_entries[entry_idx as usize];
                    if *r != rank {
                        continue;
                    }
                    let split = split.clone();
                    let p = n.prev;
                    let nx = n.next;
                    nodes[idx].alive = false;

                    let mut prev_link = p;
                    let mut first_new = NIL;
                    let mut last_new = NIL;
                    for &sid in &split {
                        let ni = nodes.len();
                        nodes.push(Node {
                            id: sid,
                            order: n.order,
                            prev: prev_link,
                            next: NIL,
                            alive: true,
                        });
                        if prev_link != NIL {
                            nodes[prev_link].next = ni;
                        }
                        if first_new == NIL {
                            first_new = ni;
                        }
                        prev_link = ni;
                        last_new = ni;
                    }
                    if first_new == NIL {
                        // Empty split: node just disappears.
                        if p != NIL {
                            nodes[p].next = nx;
                        } else {
                            head = nx;
                        }
                        if nx != NIL {
                            nodes[nx].prev = p;
                        }
                    } else {
                        nodes[last_new].next = nx;
                        if nx != NIL {
                            nodes[nx].prev = last_new;
                        }
                        if p == NIL {
                            head = first_new;
                        }
                    }

                    let min = rank + 1;
                    if p != NIL {
                        self.try_enqueue_merge(nodes, heap, p, min, rank_limit);
                    }
                    // Enqueue pair events for each spliced node and any prunes
                    // that now apply to them.
                    let mut cur = first_new;
                    while cur != NIL {
                        self.try_enqueue_merge(nodes, heap, cur, min, rank_limit);
                        self.try_enqueue_prune(nodes, heap, cur, min, rank_limit);
                        cur = nodes[cur].next;
                        if cur == nx {
                            break;
                        }
                    }
                }
            }
        }

        let mut out = SmallVec::new();
        let mut cur = head;
        while cur != NIL {
            out.push(nodes[cur].id);
            cur = nodes[cur].next;
        }
        out
    }

    /// Phase-1 encode of a single pre-token chunk into internal ids.
    ///
    /// Results are memoized in a bounded thread-local cache keyed by this
    /// tokenizer's `uid`; chunks over 128 bytes bypass the cache.
    pub fn encode_phase1_internal(&self, chunk: &[u8]) -> Result<SmallVec<[u32; 8]>, KototokError> {
        if chunk.len() > PHASE1_CACHE_MAX_CHUNK {
            return Ok(self.phase1_uncached(chunk));
        }
        if let Some(hit) = PHASE1_CACHE.with(|c| {
            c.borrow()
                .get(&self.uid)
                .and_then(|inner| inner.get(chunk))
                .cloned()
        }) {
            return Ok(hit);
        }
        let result = self.phase1_uncached(chunk);
        PHASE1_CACHE.with(|c| {
            let mut cache = c.borrow_mut();
            let inner = cache.entry(self.uid).or_default();
            if inner.len() >= PHASE1_CACHE_CAP {
                inner.clear();
            }
            inner.insert(Phase1Key::from_slice(chunk), result.clone());
        });
        Ok(result)
    }

    /// Appends a Phase-1 chunk encoding without cloning cache hits first.
    fn encode_phase1_internal_into(
        &self,
        chunk: &[u8],
        dst: &mut Vec<u32>,
    ) -> Result<(), KototokError> {
        if chunk.len() > PHASE1_CACHE_MAX_CHUNK {
            dst.extend_from_slice(&self.phase1_uncached(chunk));
            return Ok(());
        }
        let hit = PHASE1_CACHE.with(|c| {
            let cache = c.borrow();
            if let Some(ids) = cache.get(&self.uid).and_then(|inner| inner.get(chunk)) {
                dst.extend_from_slice(ids);
                true
            } else {
                false
            }
        });
        if hit {
            return Ok(());
        }
        let result = self.phase1_uncached(chunk);
        PHASE1_CACHE.with(|c| {
            let mut cache = c.borrow_mut();
            let inner = cache.entry(self.uid).or_default();
            if inner.len() >= PHASE1_CACHE_CAP {
                inner.clear();
            }
            inner.insert(Phase1Key::from_slice(chunk), result.clone());
        });
        dst.extend_from_slice(&result);
        Ok(())
    }

    /// Initial internal ids for a chunk + Phase-1 event replay
    /// (`rank < phase2_start_rank`).
    fn phase1_uncached(&self, chunk: &[u8]) -> SmallVec<[u32; 8]> {
        let mut ids: SmallVec<[u32; 8]> = SmallVec::with_capacity(chunk.len());
        match self.model.pretok.byte_mode {
            ByteMode::Utf8Atomic => match std::str::from_utf8(chunk) {
                Ok(s) => {
                    for ch in s.chars() {
                        let c = ch as u32;
                        if c < 128 {
                            ids.push(c);
                        } else if let Some(&id) = self.char_to_id.get(&ch) {
                            ids.push(id);
                        } else {
                            let mut buf = [0u8; 4];
                            for &b in ch.encode_utf8(&mut buf).as_bytes() {
                                ids.push(b as u32);
                            }
                        }
                    }
                }
                // Not valid UTF-8: degrade cleanly to raw bytes.
                Err(_) => ids.extend(chunk.iter().map(|&b| b as u32)),
            },
            ByteMode::RawBytes => ids.extend(chunk.iter().map(|&b| b as u32)),
        }
        self.run_engine(&ids, 0, self.phase2_start_rank)
    }

    fn phase2_segment_uncached(&self, ids: &[u32]) -> SmallVec<[u32; 8]> {
        if !self.has_phase2 && !self.has_prunes {
            return SmallVec::from_slice(ids);
        }
        let limit = self.model.events.len() as u32;
        self.run_engine(ids, self.phase2_start_rank, limit)
    }

    /// Phase-2 encode: concatenated Phase-1 ids within a soft-bounded segment.
    /// Segments are context-independent, so memoize them like Phase-1 chunks.
    fn phase2_segment(&self, ids: &[u32]) -> SmallVec<[u32; 8]> {
        if ids.len() > PHASE2_CACHE_MAX_IDS {
            return self.phase2_segment_uncached(ids);
        }
        if let Some(hit) = PHASE2_CACHE.with(|c| {
            c.borrow()
                .get(&self.uid)
                .and_then(|inner| inner.get(ids))
                .cloned()
        }) {
            return hit;
        }
        let result = self.phase2_segment_uncached(ids);
        PHASE2_CACHE.with(|c| {
            let mut cache = c.borrow_mut();
            let inner = cache.entry(self.uid).or_default();
            if inner.len() >= PHASE2_CACHE_CAP {
                inner.clear();
            }
            inner.insert(Phase2Key::from_slice(ids), result.clone());
        });
        result
    }

    /// Appends final ids for one Phase-2 segment without cloning cache hits.
    fn append_phase2_final(&self, ids: &[u32], out: &mut Vec<u32>) -> Result<(), KototokError> {
        if ids.len() <= PHASE2_CACHE_MAX_IDS
            && let Some(result) = PHASE2_CACHE.with(|c| {
                c.borrow()
                    .get(&self.uid)
                    .and_then(|inner| inner.get(ids))
                    .map(|segment| {
                        for &id in segment.iter() {
                            out.push(self.internal_to_final_id(id)?);
                        }
                        Ok::<(), KototokError>(())
                    })
            })
        {
            return result;
        }

        let result = self.phase2_segment_uncached(ids);
        if ids.len() <= PHASE2_CACHE_MAX_IDS {
            PHASE2_CACHE.with(|c| {
                let mut cache = c.borrow_mut();
                let inner = cache.entry(self.uid).or_default();
                if inner.len() >= PHASE2_CACHE_CAP {
                    inner.clear();
                }
                inner.insert(Phase2Key::from_slice(ids), result.clone());
            });
        }
        for id in result.iter().copied() {
            out.push(self.internal_to_final_id(id)?);
        }
        Ok(())
    }

    #[inline]
    fn internal_to_final_id(&self, internal: u32) -> Result<u32, KototokError> {
        match self.internal_to_final.get(internal as usize) {
            Some(Some(fid)) => Ok(*fid),
            Some(None) => Err(KototokError::PrunedTokenEmitted(internal)),
            None => Err(KototokError::InvalidTokenId(internal)),
        }
    }

    /// Runs pretokenize + Phase 1 + Phase 2 and returns final token ids.
    fn encode_final_ids(&self, text: &str) -> Result<Vec<u32>, KototokError> {
        ENCODE_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let EncodeScratch { pts, segment } = &mut *scratch;
            self.encode_final_ids_scratch(text, pts, segment)
        })
    }

    fn encode_final_ids_scratch(
        &self,
        text: &str,
        pts: &mut Vec<PreToken>,
        segment: &mut Vec<u32>,
    ) -> Result<Vec<u32>, KototokError> {
        // Pre-token density sits near one span per four bytes on mixed text;
        // reserve once per thread and then reuse that allocation across calls.
        let reserve = (text.len() / 4 + 8).min(RESERVE_CAP);
        if pts.capacity() < reserve {
            pts.reserve(reserve - pts.capacity());
        }
        pretokenize_into(text, &self.model.pretok, pts);
        let max_seg = self.model.pretok.max_segment_chunks.max(1);

        // Pre-size the output: typical corpora land near one token per four
        // bytes, so this avoids the reallocation cascade per encode call.
        let mut out = Vec::with_capacity(reserve);
        segment.clear();
        let mut seg_chunks = 0usize;

        let flush_segment = |tok: &Tokenizer, segment: &mut Vec<u32>, out: &mut Vec<u32>| {
            if segment.is_empty() {
                return Ok(());
            }
            tok.append_phase2_final(segment, out)?;
            segment.clear();
            Ok::<(), KototokError>(())
        };

        for pt in pts.iter() {
            self.encode_phase1_internal_into(&text.as_bytes()[pt.start..pt.end], &mut *segment)?;
            seg_chunks += 1;
            if pt.hard_break_after || seg_chunks >= max_seg {
                flush_segment(self, &mut *segment, &mut out)?;
                seg_chunks = 0;
            }
        }
        flush_segment(self, &mut *segment, &mut out)?;
        Ok(out)
    }

    /// Encodes text to final token ids.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, KototokError> {
        self.encode_final_ids(text)
    }

    fn encode_span_slices<'a>(
        &self,
        spans: impl Iterator<Item = &'a str>,
    ) -> Result<Vec<u32>, KototokError> {
        ENCODE_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let EncodeScratch { pts, segment } = &mut *scratch;
            let mut out = Vec::with_capacity(256);
            let cfg = &self.model.pretok;
            for span in spans {
                pretokenize_into(span, cfg, pts);
                for window in pts.chunks(cfg.max_segment_chunks.max(1)) {
                    segment.clear();
                    for pt in window {
                        self.encode_phase1_internal_into(
                            &span.as_bytes()[pt.start..pt.end],
                            segment,
                        )?;
                    }
                    self.append_phase2_final(segment, &mut out)?;
                }
            }
            Ok(out)
        })
    }

    /// Replays the retained model layers within word-like spans. Whitespace
    /// and punctuation cannot absorb adjacent words. The model still decides
    /// how to split each span, including mixed kanji and kana.
    ///
    /// Includes opt-in refinements. Explicitly filtering a model by tags
    /// before compilation limits word mode to the selected layers.
    pub fn encode_word(&self, text: &str) -> Result<Vec<u32>, KototokError> {
        if let Some(layers) = &self.word_layers {
            return layers
                .compiled
                .as_ref()
                .map_err(|e| KototokError::InvalidFormat(e.to_string()))?
                .encode_word(text);
        }
        self.encode_span_slices(crate::word::spans(text))
    }

    /// Encodes text within unsupervised `UniBEG` word-boundary spans, guaranteeing
    /// lossless byte round-trip across any script or space-stripped continua.
    pub fn encode_continua(
        &self,
        text: &str,
        unibeg: &crate::unibeg::UniBegModel,
    ) -> Result<Vec<u32>, KototokError> {
        if let Some(layers) = &self.word_layers {
            return layers
                .compiled
                .as_ref()
                .map_err(|e| KototokError::InvalidFormat(e.to_string()))?
                .encode_continua(text, unibeg);
        }
        let spans = unibeg.segment_text_bytes(text);
        self.encode_span_slices(spans.into_iter().map(|(a, b)| &text[a..b]))
    }

    /// [`Tokenizer::encode_continua`] with `(final_id, byte_start, byte_end)` offsets.
    pub fn encode_continua_with_offsets(
        &self,
        text: &str,
        unibeg: &crate::unibeg::UniBegModel,
    ) -> Result<Vec<(u32, usize, usize)>, KototokError> {
        let ids = self.encode_continua(text, unibeg)?;
        self.offsets_for(&ids)
    }

    fn final_bytes(&self) -> FinalByteTable<'_> {
        FinalByteTable {
            tokens: &self.model.internal_tokens,
            final_to_internal: self
                .word_layers
                .as_ref()
                .map_or(&self.final_to_internal, |layers| &layers.final_to_internal),
        }
    }

    /// The lazily built byte trie over the alive final vocabulary.
    fn dp_trie(&self) -> &ByteTrie {
        self.dp_trie.get_or_init(|| {
            // Word-only graft IDs are decodable, but must stay out of DP.
            let table = FinalByteTable {
                tokens: &self.model.internal_tokens,
                final_to_internal: &self.final_to_internal,
            };
            if let Some(trie) = &self.model.dp_cache.0
                && trie.matches(&table)
            {
                return Arc::clone(trie);
            }
            Arc::new(ByteTrie::from_table(&table))
        })
    }

    /// Emits the minimum-token tiling of one Phase-2 segment.
    ///
    /// Pre-token spans are the model's own soft boundaries, so a segment is
    /// exactly one Phase-2 merge window. If the vocabulary cannot tile the
    /// segment (a byte with no alive final token), replay the segment's merge
    /// events instead, which keeps `dp` total on any model.
    fn flush_dp_segment(
        &self,
        text_bytes: &[u8],
        chunks: &[(usize, usize)],
        out: &mut Vec<u32>,
    ) -> Result<(), KototokError> {
        let start = chunks.first().map(|c| c.0).unwrap_or(0);
        let end = chunks.last().map(|c| c.1).unwrap_or(0);
        if self.dp_trie().encode_min_tokens(
            &self.model.internal_tokens,
            &text_bytes[start..end],
            out,
        ) {
            return Ok(());
        }
        let mut ids: Vec<u32> = Vec::with_capacity(end - start);
        for &(chunk_start, chunk_end) in chunks {
            ids.extend_from_slice(
                &self.encode_phase1_internal(&text_bytes[chunk_start..chunk_end])?,
            );
        }
        for id in self.phase2_segment(&ids).iter().copied() {
            out.push(self.internal_to_final_id(id)?);
        }
        Ok(())
    }

    /// Runs pretokenize + exact minimum-token DP and returns final token ids.
    ///
    /// Segments are the same Phase-2 windows the merge replay uses (hard
    /// pre-token breaks and `max_segment_chunks`), so `dp` never emits a token
    /// that crosses a boundary the model declares absolute.
    fn encode_dp_ids(&self, text: &str) -> Result<Vec<u32>, KototokError> {
        let mut pts = Vec::with_capacity((text.len() / 4 + 8).min(RESERVE_CAP));
        pretokenize_into(text, &self.model.pretok, &mut pts);
        let text_bytes = text.as_bytes();
        let max_seg = self.model.pretok.max_segment_chunks.max(1);

        let mut out = Vec::with_capacity((text.len() / 4 + 8).min(RESERVE_CAP));
        let mut chunks: Vec<(usize, usize)> = Vec::with_capacity(max_seg);
        for pt in &pts {
            chunks.push((pt.start, pt.end));
            if pt.hard_break_after || chunks.len() >= max_seg {
                self.flush_dp_segment(text_bytes, &chunks, &mut out)?;
                chunks.clear();
            }
        }
        if !chunks.is_empty() {
            self.flush_dp_segment(text_bytes, &chunks, &mut out)?;
        }
        Ok(out)
    }

    /// Exact minimum-token encode (`--mode dp`).
    ///
    /// Token count is never larger than [`Tokenizer::encode`] on the same text,
    /// and `decode(encode_dp(text)) == text` for any valid UTF-8 input.
    pub fn encode_dp(&self, text: &str) -> Result<Vec<u32>, KototokError> {
        self.encode_dp_ids(text)
    }

    /// Encodes text with an explicit encoder algorithm.
    pub fn encode_with_mode(&self, text: &str, mode: EncodeMode) -> Result<Vec<u32>, KototokError> {
        match mode {
            EncodeMode::Bpe => self.encode_final_ids(text),
            EncodeMode::MinTokenDp => self.encode_dp_ids(text),
            EncodeMode::Word => self.encode_word(text),
        }
    }

    fn offsets_for(&self, ids: &[u32]) -> Result<Vec<(u32, usize, usize)>, KototokError> {
        let mut pos = 0usize;
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            let len = self
                .final_bytes()
                .get(id)
                .map(|b| b.len())
                .ok_or(KototokError::InvalidTokenId(id))?;
            out.push((id, pos, pos + len));
            pos += len;
        }
        Ok(out)
    }

    fn pieces_for(&self, ids: Vec<u32>) -> Result<Vec<String>, KototokError> {
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            let bytes = self
                .final_bytes()
                .get(id)
                .ok_or(KototokError::InvalidTokenId(id))?;
            out.push(String::from_utf8_lossy(bytes).into_owned());
        }
        Ok(out)
    }

    /// Encodes text to `(final_id, byte_start, byte_end)` spans computed from
    /// each token's byte length.
    pub fn encode_with_offsets(
        &self,
        text: &str,
    ) -> Result<Vec<(u32, usize, usize)>, KototokError> {
        self.encode_with_offsets_mode(text, EncodeMode::Bpe)
    }

    /// [`Tokenizer::encode_with_offsets`] with an explicit encoder algorithm.
    pub fn encode_with_offsets_mode(
        &self,
        text: &str,
        mode: EncodeMode,
    ) -> Result<Vec<(u32, usize, usize)>, KototokError> {
        let ids = self.encode_with_mode(text, mode)?;
        self.offsets_for(&ids)
    }

    /// Encodes text and returns each token's bytes as lossy strings.
    pub fn tokenize_pieces(&self, text: &str) -> Result<Vec<String>, KototokError> {
        self.tokenize_pieces_mode(text, EncodeMode::Bpe)
    }

    /// [`Tokenizer::tokenize_pieces`] with an explicit encoder algorithm.
    pub fn tokenize_pieces_mode(
        &self,
        text: &str,
        mode: EncodeMode,
    ) -> Result<Vec<String>, KototokError> {
        self.pieces_for(self.encode_with_mode(text, mode)?)
    }

    /// Encodes a batch of texts.
    pub fn encode_batch(&self, texts: &[&str]) -> Result<Vec<Vec<u32>>, KototokError> {
        texts.iter().map(|t| self.encode(t)).collect()
    }

    /// Decodes final ids to raw bytes.
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>, KototokError> {
        dec::decode_bytes_table(&self.final_bytes(), ids)
    }

    /// Decodes final ids to a `String`.
    pub fn decode(&self, ids: &[u32]) -> Result<String, KototokError> {
        dec::decode_table(&self.final_bytes(), ids)
    }

    /// Lossy decode that never fails; unknown ids are skipped.
    pub fn decode_lossy(&self, ids: &[u32]) -> String {
        dec::decode_lossy_table(&self.final_bytes(), ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{InternalToken, ModelMetadata, PreTokenizerConfig, TokenKind, token_bytes};
    use crate::script::is_kanji_to_hiragana_cross;

    fn byte_tokens() -> Vec<InternalToken> {
        (0..256u32)
            .map(|b| InternalToken {
                internal_id: b,
                bytes: token_bytes(&[b as u8]),
                kind: if b < 128 {
                    TokenKind::Ascii
                } else {
                    TokenKind::ByteFallback
                },
                final_id: Some(b),
            })
            .collect()
    }

    fn base_model(mut extra: Vec<InternalToken>, events: Vec<VocabEvent>, phase2: u32) -> Model {
        let mut internal = byte_tokens();
        internal.append(&mut extra);
        let vocab = internal.iter().filter(|t| t.final_id.is_some()).count();
        Model {
            metadata: ModelMetadata {
                name: "test".into(),
                version: 1,
                vocab_size: vocab,
                phase1_vocab_size: 256,
                phase2_start_rank: phase2,
                pruned_count: internal.iter().filter(|t| t.final_id.is_none()).count(),
                invalid_utf8_learned_tokens: 0,
                train_notes: String::new(),
                strict_opt_in: false,
            },
            pretok: PreTokenizerConfig::default(),
            special_tokens: vec![],
            internal_tokens: internal,
            events,
            tag_ranges: Vec::new(),
            tagged_prunes: Vec::new(),
            dp_cache: Default::default(),
        }
    }

    fn merged(id: u32, bytes: &[u8], kind: TokenKind, alive: bool) -> InternalToken {
        InternalToken {
            internal_id: id,
            bytes: token_bytes(bytes),
            kind,
            final_id: if alive { Some(id) } else { None },
        }
    }

    fn atomic(id: u32, s: &str) -> InternalToken {
        InternalToken {
            internal_id: id,
            bytes: token_bytes(s.as_bytes()),
            kind: TokenKind::AtomicChar,
            final_id: Some(id),
        }
    }

    #[test]
    fn tokenizer_rejects_sparse_final_id() {
        let mut model = base_model(vec![], vec![], 0);
        model.internal_tokens[0].final_id = Some(u32::MAX - 1);
        assert!(matches!(
            Tokenizer::from_model(model),
            Err(KototokError::InvalidFormat(_))
        ));
    }

    #[test]
    fn inverse_index_preserves_gaps_and_duplicate_ids() {
        let mut model = base_model(vec![], vec![], 0);
        model.internal_tokens[1].final_id = None;
        model.internal_tokens[2].final_id = Some(0);
        model.internal_tokens[3].final_id = Some(258);
        let tok = Tokenizer::from_model(model).unwrap();
        assert_eq!(
            tok.decode_bytes(&[0, 1, 2, 3, 256, 257, 258]).unwrap(),
            [2, 3]
        );
        assert!(matches!(
            tok.decode_bytes(&[259]),
            Err(KototokError::InvalidTokenId(259))
        ));
        assert_eq!(tok.decode_lossy(&[259, 65]), "A");
    }

    #[test]
    fn dp_handles_equal_prefixes_and_duplicate_bytes() {
        let pieces: &[&[u8]] = &[b"ab", b"ab\0", b"ab\0c", b"abcdefghij", b"abcdefghi", b"ab"];
        let extra = pieces
            .iter()
            .enumerate()
            .map(|(i, bytes)| merged(256 + i as u32, bytes, TokenKind::MergedPhase1, true))
            .collect();
        let tok = Tokenizer::from_model(base_model(extra, vec![], 0)).unwrap();
        for (i, bytes) in pieces[..5].iter().enumerate() {
            let mut out = Vec::new();
            assert!(
                tok.dp_trie()
                    .encode_min_tokens(&tok.model.internal_tokens, bytes, &mut out)
            );
            assert_eq!(out, [256 + i as u32]);
        }
    }

    #[test]
    fn dp_v2_cache_covers_branches_duplicates_and_sparse_ids() {
        let pieces: &[&[u8]] = &[
            b"abcdefgh",
            b"abcdxyz",
            b"abcdefgh",
            b"abcdxyz123",
            b"",
            b"abcde",
        ];
        let mut model = base_model(
            pieces
                .iter()
                .enumerate()
                .map(|(i, &bytes)| merged(256 + i as u32, bytes, TokenKind::MergedPhase1, true))
                .collect(),
            vec![],
            0,
        );
        model.internal_tokens[260].final_id = Some(270);
        let loaded = Model::from_binary_bytes(&model.to_binary_v2_bytes().unwrap()).unwrap();
        let tok = Tokenizer::from_model(loaded.clone()).unwrap();
        assert!(tok.dp_trie.get().is_none());
        assert!(std::ptr::eq(
            tok.dp_trie(),
            loaded.dp_cache.0.as_deref().unwrap()
        ));
        for (text, expected) in [
            ("abcdefgh", vec![256]),
            ("abcdxyz", vec![257]),
            ("abcdxyz123", vec![259]),
            ("abcde", vec![261]),
            ("abcdeQ", vec![261, 81]),
            ("abc", vec![97, 98, 99]),
        ] {
            assert_eq!(tok.encode_dp(text).unwrap(), expected);
        }
        // Edit a token inside a compressed path without changing its length.
        let mut edited = loaded.clone();
        edited.internal_tokens[256].bytes = token_bytes(b"abQQQQQQ");
        let tok = Tokenizer::from_model(edited).unwrap();
        assert!(tok.dp_trie.get().is_none());
        assert_eq!(tok.encode_dp("abcdefgh").unwrap(), [258]);
        assert_eq!(tok.encode_dp("abQQQQQQ").unwrap(), [256]);

        let mut filtered = loaded;
        filtered.metadata.strict_opt_in = true;
        filtered.events.push(VocabEvent::Merge {
            left: 97,
            right: 98,
            result: 256,
        });
        filtered.tag_ranges.push(crate::TagRange {
            start: 0,
            end: 1,
            tag: "extra".into(),
        });
        let tok = Tokenizer::from_model(filtered).unwrap();
        assert!(tok.dp_trie.get().is_none());
        assert_eq!(tok.encode_dp("abcdefgh").unwrap(), [258]);
    }

    #[test]
    fn dp_invalid_cached_edges_rebuild_without_emitting_wrong_ids() {
        let mut model = base_model(vec![], vec![], 0);
        let bytes = model.to_binary_v2_bytes().unwrap();
        model = Model::from_binary_bytes(&bytes).unwrap();
        let trie = Arc::get_mut(model.dp_cache.0.as_mut().unwrap()).unwrap();
        trie.labels.swap(98, 99);
        let tok = Tokenizer::from_model(model).unwrap();
        assert!(tok.dp_trie.get().is_none());
        assert_eq!(tok.encode_dp("ab").unwrap(), [97, 98]);
    }

    #[test]
    fn ascii_and_fallback_roundtrip() {
        let tok = Tokenizer::from_model(base_model(vec![], vec![], 0)).unwrap();
        let ids = tok.encode("hello あ").unwrap();
        // 'h','e','l','l','o',' ' as ascii ids; あ falls back to its UTF-8 bytes
        let mut expect: Vec<u32> = b"hello ".iter().map(|&b| b as u32).collect();
        expect.extend("あ".as_bytes().iter().map(|&b| b as u32));
        assert_eq!(ids, expect);
        assert_eq!(tok.decode(&ids).unwrap(), "hello あ");
    }

    #[test]
    fn atomic_char_used_when_known() {
        let model = base_model(vec![atomic(256, "あ")], vec![], 0);
        let tok = Tokenizer::from_model(model).unwrap();
        let ids = tok.encode("あ").unwrap();
        assert_eq!(ids, vec![256]);
        assert_eq!(tok.decode(&ids).unwrap(), "あ");
    }

    #[test]
    fn merge_prune_merge_replay_is_monotonic() {
        // Chronology: merge a+b -> AB (rank 0), prune AB -> [a,b] (rank 1),
        // merge b+c -> BC (rank 2).
        let model = base_model(
            vec![
                merged(256, b"ab", TokenKind::MergedPhase1, false), // pruned
                merged(257, b"bc", TokenKind::MergedPhase1, true),
            ],
            vec![
                VocabEvent::Merge {
                    left: 97,
                    right: 98,
                    result: 256,
                },
                VocabEvent::Prune {
                    target: 256,
                    split_into: vec![97, 98].into_boxed_slice(),
                },
                VocabEvent::Merge {
                    left: 98,
                    right: 99,
                    result: 257,
                },
            ],
            3, // all events are phase 1
        );
        let tok = Tokenizer::from_model(model).unwrap();
        // "ab": a,b -> AB(256) at rank 0; prune at rank 1 splices back -> [97,98]
        let ids = tok.encode("ab").unwrap();
        assert_eq!(ids, vec![97, 98]);
        // "abc": a,b->AB rank0; AB pruned rank1 -> a,b,c; b,c->BC rank2 -> a,BC
        let ids = tok.encode("abc").unwrap();
        assert_eq!(ids, vec![97, 257]);
        assert_eq!(tok.decode(&ids).unwrap(), "abc");
    }

    #[test]
    fn pruned_token_survival_errors() {
        // A merge produces a token with no final_id and no prune event.
        let model = base_model(
            vec![merged(256, b"ab", TokenKind::MergedPhase1, false)],
            vec![VocabEvent::Merge {
                left: 97,
                right: 98,
                result: 256,
            }],
            1,
        );
        let tok = Tokenizer::from_model(model).unwrap();
        let err = tok.encode("ab").unwrap_err();
        assert!(matches!(err, KototokError::PrunedTokenEmitted(256)));
    }

    #[test]
    fn phase2_merges_across_soft_not_hard() {
        // Phase 1 (ranks 0-1): "1"+"2" -> "12" (256), "12"+"3" -> "123" (257)
        // Phase 2 (rank 2):    "123"+"4" -> "1234" (258)
        let model = base_model(
            vec![
                merged(256, b"12", TokenKind::MergedPhase1, true),
                merged(257, b"123", TokenKind::MergedPhase1, true),
                merged(258, b"1234", TokenKind::MergedPhase2, true),
            ],
            vec![
                VocabEvent::Merge {
                    left: 49,
                    right: 50,
                    result: 256,
                },
                VocabEvent::Merge {
                    left: 256,
                    right: 51,
                    result: 257,
                },
                VocabEvent::Merge {
                    left: 257,
                    right: 52,
                    result: 258,
                },
            ],
            2,
        );
        let tok = Tokenizer::from_model(model).unwrap();
        // "1234" pretokenizes as "123"|"4" (soft): phase2 merges across.
        assert_eq!(tok.encode("1234").unwrap(), vec![258]);
        // "123.4": '.' hard-splits, phase2 can never merge across it.
        let dot = b'.' as u32;
        assert_eq!(tok.encode("123.4").unwrap(), vec![257, dot, 52]);
        // "123\n4": newline hard-splits.
        assert_eq!(tok.encode("123\n4").unwrap(), vec![257, 10, 52]);
    }

    #[test]
    fn japanese_phase2_segment_boundaries() {
        // Phase1: h(104)+i(105) -> "hi" (256)
        // Phase2: "hi" + '!'(33) -> "hi!" (257)  -- '!' is AsciiPunctHard
        // Also test crossing 。 never allowed: use merge "hi"+x.
        let model = base_model(
            vec![
                merged(256, b"hi", TokenKind::MergedPhase1, true),
                merged(257, b"hi!", TokenKind::MergedPhase2, true),
                merged(258, b"hix", TokenKind::MergedPhase2, true),
                atomic(259, "。"),
            ],
            vec![
                VocabEvent::Merge {
                    left: 104,
                    right: 105,
                    result: 256,
                },
                VocabEvent::Merge {
                    left: 256,
                    right: 33,
                    result: 257,
                },
                VocabEvent::Merge {
                    left: 256,
                    right: 120,
                    result: 258,
                },
            ],
            1,
        );
        let tok = Tokenizer::from_model(model).unwrap();
        // '!' is hard punctuation: "hi!" can never merge into 257.
        let ids = tok.encode("hi!").unwrap();
        assert_eq!(ids, vec![256, 33]);
        // 'x' shares a soft boundary: "hix" merges across the pretok split.
        // ("hi" then "x" are actually one ident run, so phase1 sees "hix";
        //  phase1 merges h+i -> 256, then phase2 256+x -> 258)
        let ids = tok.encode("hix").unwrap();
        assert_eq!(ids, vec![258]);
        // '。' hard-splits: "hi。x" -> [256, 259, 'x']
        let ids = tok.encode("hi。x").unwrap();
        assert_eq!(ids, vec![256, 259, 120]);
    }

    #[test]
    fn word_keeps_strict_grafts_and_prunes_out_of_default_and_dp() {
        let mut model = base_model(
            vec![
                merged(256, b"ab", TokenKind::MergedPhase1, true),
                merged(257, b"cd", TokenKind::MergedPhase2, true),
            ],
            vec![
                VocabEvent::Merge {
                    left: 97,
                    right: 98,
                    result: 256,
                },
                VocabEvent::Prune {
                    target: 256,
                    split_into: Box::new([97, 98]),
                },
                VocabEvent::Merge {
                    left: 99,
                    right: 100,
                    result: 257,
                },
            ],
            2,
        );
        model.metadata.strict_opt_in = true;
        model.tagged_prunes.push((256, "split".into()));
        model.tag_ranges.push(crate::TagRange {
            start: 2,
            end: 3,
            tag: "join".into(),
        });
        let tok = Tokenizer::from_model(model.clone()).unwrap();
        let strict = Tokenizer::from_model_with_all_layers(model.clone()).unwrap();
        let filtered = Tokenizer::from_model(model.with_default_segmentation()).unwrap();
        let text = "ab cd";
        assert_eq!(tok.encode(text).unwrap(), [256, 32, 99, 100]);
        assert_eq!(filtered.encode_word(text).unwrap(), [256, 32, 99, 100]);
        assert_eq!(strict.encode(text).unwrap(), [97, 98, 32, 257]);
        let ids = tok.encode_word(text).unwrap();
        assert_eq!(ids, strict.encode(text).unwrap());
        assert_eq!(tok.decode(&ids).unwrap(), text);
        assert_eq!(
            tok.encode_with_offsets_mode(text, EncodeMode::Word)
                .unwrap(),
            [(97, 0, 1), (98, 1, 2), (32, 2, 3), (257, 3, 5)]
        );
        assert_eq!(
            tok.tokenize_pieces_mode(text, EncodeMode::Word).unwrap(),
            ["a", "b", " ", "cd"]
        );
        assert_eq!(tok.encode_dp(text).unwrap(), [256, 32, 99, 100]);
        assert_eq!(tok.encode(text).unwrap(), [256, 32, 99, 100]);
    }

    #[test]
    fn word_vocab_size_covers_opt_in_grafts_and_native_model_roundtrip() {
        let mut model = base_model(
            vec![merged(256, b"zz", TokenKind::MergedPhase2, true)],
            vec![VocabEvent::Merge {
                left: 122,
                right: 122,
                result: 256,
            }],
            0,
        );
        model.metadata.strict_opt_in = true;
        model.tag_ranges.push(crate::TagRange {
            start: 0,
            end: 1,
            tag: "join".into(),
        });

        let tok = Tokenizer::from_model(model).unwrap();
        assert_eq!(tok.model().vocab_size(), 256);
        assert_eq!(tok.encode("zz").unwrap(), [122, 122]);
        assert_eq!(tok.encode_word("zz").unwrap(), [256]);
        assert_eq!(tok.word_vocab_size(), 257);
        assert!(tok.encode_word("zz").unwrap()[0] >= tok.model().vocab_size() as u32);

        let native = tok.native_model();
        assert!(native.metadata.strict_opt_in);
        assert_eq!(native.tag_ranges.len(), 1);
        assert_eq!(native.events.len(), 1);
        let json = serde_json::to_string(native).unwrap();
        let roundtrip: Model = serde_json::from_str(&json).unwrap();
        assert!(roundtrip.metadata.strict_opt_in);
        assert_eq!(roundtrip.tag_ranges.len(), 1);
        let reloaded = Tokenizer::from_model(roundtrip).unwrap();
        assert_eq!(reloaded.encode("zz").unwrap(), [122, 122]);
        assert_eq!(reloaded.encode_word("zz").unwrap(), [256]);
        assert_eq!(reloaded.word_vocab_size(), 257);
    }

    #[test]
    fn word_seals_both_merge_phases_and_preserves_japanese() {
        let mut model = base_model(
            vec![
                merged(256, b" b", TokenKind::MergedPhase1, true),
                merged(257, b"a b", TokenKind::MergedPhase2, true),
                merged(258, b",b", TokenKind::MergedPhase2, true),
                atomic(259, "書"),
                atomic(260, "く"),
                merged(261, "書く".as_bytes(), TokenKind::MergedPhase2, true),
                merged(262, "a書く".as_bytes(), TokenKind::MergedPhase2, true),
            ],
            vec![
                VocabEvent::Merge {
                    left: 32,
                    right: 98,
                    result: 256,
                },
                VocabEvent::Merge {
                    left: 97,
                    right: 256,
                    result: 257,
                },
                VocabEvent::Merge {
                    left: 44,
                    right: 98,
                    result: 258,
                },
                VocabEvent::Merge {
                    left: 259,
                    right: 260,
                    result: 261,
                },
                VocabEvent::Merge {
                    left: 97,
                    right: 261,
                    result: 262,
                },
            ],
            1,
        );
        model.pretok.mode = crate::PreTokenizerMode::StrictScript;
        let tok = Tokenizer::from_model(model).unwrap();
        assert_eq!(tok.encode("a b,b").unwrap(), [257, 258]);
        assert_eq!(tok.encode_word("a b,b").unwrap(), [97, 32, 98, 44, 98]);
        assert_eq!(tok.encode("a書く").unwrap(), [262]);
        assert_eq!(tok.encode_word("a書く").unwrap(), [97, 261]);
        assert!(tok.encode_word("").unwrap().is_empty());
    }

    #[test]
    fn word_allows_internal_apostrophes_and_decimal_points_in_phase_two() {
        let mut model = base_model(vec![], vec![], 0);
        for (id, left, right, bytes) in [
            (256, 73, 39, &b"I'"[..]),
            (257, 256, 109, b"I'm"),
            (258, 49, 46, b"1."),
            (259, 258, 53, b"1.5"),
        ] {
            model
                .internal_tokens
                .push(merged(id, bytes, TokenKind::MergedPhase2, true));
            model.events.push(VocabEvent::Merge {
                left,
                right,
                result: id,
            });
        }
        model.metadata.vocab_size = model.internal_tokens.len();
        let tok = Tokenizer::from_model(model).unwrap();
        assert_eq!(tok.encode_word("I'm 1.5").unwrap(), [257, 32, 259]);
        assert_eq!(tok.encode_word("I' 1.").unwrap(), [73, 39, 32, 49, 46]);
    }

    #[test]
    fn word_limits_replay_windows_inside_long_runs() {
        let mut model = base_model(
            vec![merged(256, b"aa", TokenKind::MergedPhase2, true)],
            vec![VocabEvent::Merge {
                left: 97,
                right: 97,
                result: 256,
            }],
            0,
        );
        model.pretok.max_chunk_chars = 1;
        model.pretok.max_segment_chunks = 1;
        let tok = Tokenizer::from_model(model).unwrap();
        let text = "a".repeat(65536);
        assert_eq!(tok.encode_word(&text).unwrap(), vec![97; text.len()]);
    }

    #[test]
    fn encode_with_offsets_and_pieces() {
        let model = base_model(vec![atomic(256, "あ")], vec![], 0);
        let tok = Tokenizer::from_model(model).unwrap();
        let spans = tok.encode_with_offsets("aあb").unwrap();
        assert_eq!(spans, vec![(97, 0, 1), (256, 1, 4), (98, 4, 5)]);
        let pieces = tok.tokenize_pieces("aあb").unwrap();
        assert_eq!(pieces, vec!["a", "あ", "b"]);
    }

    #[test]
    fn batch_and_lossy() {
        let tok = Tokenizer::from_model(base_model(vec![], vec![], 0)).unwrap();
        let batch = tok.encode_batch(&["ab", "cd"]).unwrap();
        assert_eq!(batch, vec![vec![97, 98], vec![99, 100]]);
        assert_eq!(tok.decode_lossy(&[97, 98]), "ab");
        assert_eq!(tok.decode_lossy(&[9999]), ""); // unknown ids skipped
    }

    #[test]
    fn kanji_hiragana_cross_helper() {
        assert!(is_kanji_to_hiragana_cross(
            "新".as_bytes(),
            "しい".as_bytes()
        ));
    }

    /// ASCII, Japanese, emoji and control bytes on a byte-only vocabulary:
    /// `dp` must reproduce the input byte-for-byte and never use more tokens
    /// than the merge replay.
    #[test]
    fn dp_roundtrip_and_bound_on_byte_model() {
        let tok = Tokenizer::from_model(base_model(vec![], vec![], 0)).unwrap();
        assert!(tok.dp_trie.get().is_none(), "trie must build lazily");
        for text in [
            "",
            "hello world",
            "日本語のテキスト",
            "🎉🎊🀄",
            "\0\t\n\r",
            "a🎉あ1 ２。",
            "combining e\u{0301} and \u{FE0F}",
        ] {
            let bpe = tok.encode(text).unwrap();
            let dp = tok.encode_dp(text).unwrap();
            assert_eq!(tok.decode(&dp).unwrap(), text, "text {text:?}");
            assert!(dp.len() <= bpe.len(), "text {text:?}");
        }
        assert!(tok.dp_trie.get().is_some(), "trie built on first dp encode");
        // Root plus one leaf per byte-level token.
        assert!(tok.dp_trie.get().unwrap().node_count() > 256);
    }

    /// A live vocabulary token whose byte string crosses a pre-token chunk
    /// boundary is unreachable by the merge replay (no merge event produces
    /// it), yet the DP tiling can spend it. This is the compression win `dp`
    /// exists for.
    #[test]
    fn dp_uses_token_unreachable_by_merge_replay() {
        let ghost = merged(257, "あb".as_bytes(), TokenKind::MergedPhase2, true);
        let tok =
            Tokenizer::from_model(base_model(vec![atomic(256, "あ"), ghost], vec![], 0)).unwrap();
        let bpe = tok.encode("あb").unwrap();
        assert_eq!(bpe.len(), 2, "replay falls back to atomic char + byte");
        let dp = tok.encode_dp("あb").unwrap();
        assert_eq!(dp, vec![257]);
        assert_eq!(tok.decode(&dp).unwrap(), "あb");
    }

    #[test]
    fn dp_offsets_tile_the_input() {
        let tok = Tokenizer::from_model(base_model(
            vec![merged(256, b"ab", TokenKind::MergedPhase1, true)],
            vec![VocabEvent::Merge {
                left: 97,
                right: 98,
                result: 256,
            }],
            1,
        ))
        .unwrap();
        let text = "abab x";
        let spans = tok
            .encode_with_offsets_mode(text, EncodeMode::MinTokenDp)
            .unwrap();
        let mut pos = 0;
        for &(id, start, end) in &spans {
            assert_eq!(start, pos);
            assert_eq!(
                &text.as_bytes()[start..end],
                tok.decode_bytes(&[id]).unwrap()
            );
            pos = end;
        }
        assert_eq!(pos, text.len());
        let pieces = tok
            .tokenize_pieces_mode(text, EncodeMode::MinTokenDp)
            .unwrap();
        assert_eq!(pieces.len(), spans.len());
        // `EncodeMode::Bpe` is exactly the default path.
        assert_eq!(
            tok.encode_with_mode(text, EncodeMode::Bpe).unwrap(),
            tok.encode(text).unwrap()
        );
    }

    mod proptests {
        use super::*;
        use proptest::prelude::*;

        fn any_string() -> impl Strategy<Value = String> {
            prop_oneof![
                any::<String>(),
                "[あ-んア-ンー一-龯々〆〇a-zA-Z0-9 .,;:!?()\\[\\]{}+\\-*/=<>\n\r\t　。、・「」]*",
                "[\\u{20000}-\\u{2FA1F}あア🎉🎊x1 ]*",
            ]
        }

        proptest! {
            /// Byte-level model: no atomic chars, no merges -> lossless
            /// decode(encode(s)) == s for arbitrary Unicode.
            #[test]
            fn encode_decode_roundtrip_byte_model(s in any_string()) {
                let tok = Tokenizer::from_model(base_model(vec![], vec![], 0)).unwrap();
                let ids = tok.encode(&s).unwrap();
                prop_assert_eq!(tok.decode(&ids).unwrap(), s);
            }

            #[test]
            fn word_offsets_cover_arbitrary_utf8(s in any_string()) {
                let tok = Tokenizer::from_model(base_model(vec![], vec![], 0)).unwrap();
                let spans = tok.encode_with_offsets_mode(&s, EncodeMode::Word).unwrap();
                prop_assert_eq!(spans.len(), s.len());
                for (i, (id, start, end)) in spans.into_iter().enumerate() {
                    prop_assert_eq!((id, start, end), (u32::from(s.as_bytes()[i]), i, i + 1));
                }
            }

            /// `dp` is lossless on the same arbitrary Unicode inputs.
            #[test]
            fn dp_decode_roundtrip_byte_model(s in any_string()) {
                let tok = Tokenizer::from_model(base_model(vec![], vec![], 0)).unwrap();
                let ids = tok.encode_dp(&s).unwrap();
                prop_assert_eq!(tok.decode(&ids).unwrap(), s);
            }

            /// `dp` is lossless and never spends more tokens than the replay,
            /// including across pre-token chunk boundaries.
            #[test]
            fn dp_never_exceeds_replay(s in any_string()) {
                let model = base_model(
                    vec![
                        atomic(256, "あ"),
                        atomic(257, "。"),
                        merged(258, b"ab", TokenKind::MergedPhase1, true),
                        merged(259, "あb".as_bytes(), TokenKind::MergedPhase2, true),
                    ],
                    vec![VocabEvent::Merge {
                        left: 97,
                        right: 98,
                        result: 258,
                    }],
                    1,
                );
                let tok = Tokenizer::from_model(model).unwrap();
                let bpe = tok.encode(&s).unwrap();
                let dp = tok.encode_dp(&s).unwrap();
                prop_assert_eq!(tok.decode(&dp).unwrap(), s);
                prop_assert!(dp.len() <= bpe.len());
            }

            /// With atomic chars + a phase1 merge, still lossless.
            #[test]
            fn encode_decode_roundtrip_with_merges(s in any_string()) {
                let model = base_model(
                    vec![
                        atomic(256, "あ"),
                        atomic(257, "。"),
                        merged(258, b"ab", TokenKind::MergedPhase1, true),
                    ],
                    vec![VocabEvent::Merge {
                        left: 97,
                        right: 98,
                        result: 258,
                    }],
                    1,
                );
                let tok = Tokenizer::from_model(model).unwrap();
                let ids = tok.encode(&s).unwrap();
                prop_assert_eq!(tok.decode(&ids).unwrap(), s);
            }
        }

        #[test]
        fn continua_encode_roundtrips_and_respects_boundaries() {
            let corpus = vec![
                "新しいトークナイザーは日本語を扱う".to_string(),
                "新しいモデルの境界を理解する".to_string(),
                "日本語のトークナイザーを試す".to_string(),
            ];
            let ub = crate::unibeg::UniBegModel::fit(
                &corpus,
                true,
                &crate::unibeg::UniBegConfig::default(),
            );
            let tok = Tokenizer::from_model(base_model(vec![], vec![], 0)).unwrap();
            let text = "新しい日本語を扱う。";
            let ids = tok.encode_continua(text, &ub).unwrap();
            assert_eq!(tok.decode(&ids).unwrap(), text);
            let spans = tok.encode_continua_with_offsets(text, &ub).unwrap();
            assert_eq!(spans.last().unwrap().2, text.len());
        }
    }
}
