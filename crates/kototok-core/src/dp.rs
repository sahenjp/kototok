//! Exact minimum-token encoding by dynamic programming over the final vocab.
//!
//! `encode.rs` replays the learned merge/prune events chronologically. That is
//! fast and deterministic, but it is a greedy process: at each rank it commits
//! a merge that scored well during training, which can leave a tail that a
//! different tiling covers with fewer tokens.
//!
//! This module provides an optional exact alternative for a segment of bytes.
//! Every alive final token is indexed in a byte trie, and the segment is tiled
//! with the minimum number of vocabulary tokens:
//!
//! ```text
//! dp[0]    = 0
//! dp[i+len] = min(dp[i+len], dp[i] + 1)   for every token matching at i
//! ```
//!
//! Ties are broken toward the smaller token id: in an AsymScript-BPE vocabulary
//! the smaller id is the earlier (higher-frequency) merge. The tiling is exact
//! over the reachable vocabulary, so its token count is never larger than the
//! merge-replay count, and concatenating the chosen tokens' bytes reproduces
//! the segment byte-for-byte, which keeps decoding lossless.

use std::cell::RefCell;

use crate::decode::FinalByteTable;

const NO_TOKEN: u32 = u32::MAX;
/// Above this child count a node binary-searches its edge range.
const BINARY_SEARCH_MIN_EDGES: usize = 8;

/// A node names a token whose bytes spell the entire path from the root.
/// A zero prefix length denotes the complete token, otherwise the path
/// stops at a branch inside it. This avoids storing long unary suffixes.
#[derive(Clone, Copy)]
pub(crate) struct TrieNode {
    pub first: u32,
    pub key: u32,
    pub prefix: u32,
}

/// Breadth-first radix trie. Node indices double as incoming edge indices.
/// Children of node i occupy first[i]..first[i+1], sorted by leading byte.
pub(crate) struct ByteTrie {
    pub nodes: Vec<TrieNode>,
    pub labels: Vec<u8>,
}

impl ByteTrie {
    /// The inverse index is last-wins, including when a later entry is empty.
    pub(crate) fn from_model(model: &crate::Model) -> Self {
        let slots = model
            .internal_tokens
            .iter()
            .filter_map(|t| t.final_id)
            .max()
            .map_or(0, |id| id as usize + 1);
        let mut indices = vec![usize::MAX; slots];
        for (i, t) in model.internal_tokens.iter().enumerate() {
            if let Some(id) = t.final_id {
                indices[id as usize] = i;
            }
        }
        Self::from_table(&FinalByteTable {
            tokens: &model.internal_tokens,
            final_to_internal: &indices,
        })
    }

    pub(crate) fn from_table(table: &FinalByteTable<'_>) -> Self {
        struct Key<'a> {
            prefix: u64,
            id: u32,
            index: u32,
            bytes: &'a [u8],
        }
        let mut keys = Vec::with_capacity(table.slots());
        for id in 0..table.slots() as u32 {
            if let Some(bytes) = table.get(id)
                && !bytes.is_empty()
            {
                let index = table.final_to_internal[id as usize] as u32;
                let mut prefix = [0; 8];
                let n = bytes.len().min(8);
                prefix[..n].copy_from_slice(&bytes[..n]);
                keys.push(Key {
                    prefix: u64::from_be_bytes(prefix),
                    id,
                    index,
                    bytes,
                });
            }
        }
        keys.sort_unstable_by(|a, b| {
            a.prefix
                .cmp(&b.prefix)
                .then_with(|| a.bytes.cmp(b.bytes))
                .then(a.id.cmp(&b.id))
        });
        keys.dedup_by(|a, b| a.bytes == b.bytes);

        // In the queue, first and key temporarily hold the range of sorted
        // keys. Overwrite them as each parent is processed.
        let mut nodes = Vec::with_capacity(keys.len() + 1);
        let mut labels = Vec::with_capacity(keys.len() + 1);
        nodes.push(TrieNode {
            first: 0,
            key: keys.len() as u32,
            prefix: 0,
        });
        labels.push(0);
        let mut parent = 0;
        while parent < nodes.len() {
            let task = nodes[parent];
            let mut i = task.first as usize;
            let hi = task.key as usize;
            let depth = task.prefix as usize;
            nodes[parent].first = nodes.len() as u32;
            nodes[parent].key = if parent == 0 { NO_TOKEN } else { keys[i].index };
            if i < hi && keys[i].bytes.len() == depth {
                nodes[parent].prefix = 0;
                i += 1;
            }
            while i < hi {
                let first = keys[i].bytes;
                let byte = first[depth];
                let mut j = i + 1;
                while j < hi && keys[j].bytes[depth] == byte {
                    j += 1;
                }
                // The first and last keys bound the common prefix of a
                // sorted range. A singleton consumes its entire suffix.
                let mut end = first.len();
                if j > i + 1 {
                    let last = keys[j - 1].bytes;
                    end = depth + 1;
                    while end < first.len() && last.get(end) == Some(&first[end]) {
                        end += 1;
                    }
                }
                nodes.push(TrieNode {
                    first: i as u32,
                    key: j as u32,
                    prefix: end as u32,
                });
                labels.push(byte);
                i = j;
            }
            parent += 1;
        }
        Self { nodes, labels }
    }

    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    fn children(&self, node: usize) -> std::ops::Range<usize> {
        let start = self.nodes[node].first as usize;
        let end = self
            .nodes
            .get(node + 1)
            .map_or(self.nodes.len(), |next| next.first as usize);
        start..end
    }

    /// Check all offsets before exposing an index from an untrusted file.
    pub(crate) fn well_formed(&self, token_count: usize) -> bool {
        let Some(root) = self.nodes.first() else {
            return false;
        };
        if root.first != 1 || root.key != NO_TOKEN || root.prefix != 0 || self.labels[0] != 0 {
            return false;
        }
        // Check the shape in a single sequential pass. The order and bytes
        // of siblings are checked together against the current vocabulary.
        let mut start = 1;
        for (i, node) in self.nodes.iter().enumerate().skip(1) {
            let end = node.first as usize;
            if end <= i
                || end > self.nodes.len()
                || end.wrapping_sub(start) > 256
                || node.key as usize >= token_count
            {
                return false;
            }
            start = end;
        }
        start == self.nodes.len()
    }

    /// Models are editable after load. Check the actual vocabulary before
    /// using a cached index, including the prefix of every compressed edge.
    /// Never trust a checksum as evidence that token IDs still match.
    pub(crate) fn matches(&self, table: &FinalByteTable<'_>) -> bool {
        let path = |i: usize| -> Option<&[u8]> {
            if i == 0 {
                return Some(&[]);
            }
            let node = self.nodes[i];
            let token = table.tokens.get(node.key as usize)?;
            if node.prefix == 0 {
                Some(&token.bytes)
            } else {
                token.bytes.get(..node.prefix as usize)
            }
        };
        let check = |i: usize| {
            let children = self.children(i);
            if children.is_empty() {
                return i == 0 || self.nodes[i].prefix == 0;
            }
            let Some(prefix) = path(i) else { return false };
            let mut previous = None;
            for child in children {
                let label = self.labels[child];
                if previous.is_some_and(|prev| prev >= label) {
                    return false;
                }
                previous = Some(label);
                let node = self.nodes[child];
                let Some(token) = table.tokens.get(node.key as usize) else {
                    return false;
                };
                let bytes = &token.bytes;
                if bytes.get(prefix.len()) != Some(&label)
                    || (node.prefix != 0 && node.prefix as usize <= prefix.len())
                    || !bytes.starts_with(prefix)
                {
                    return false;
                }
            }
            true
        };
        let n = self.nodes.len();
        let valid = if n < 32768 {
            (0..n).all(check)
        } else {
            std::thread::scope(|scope| {
                let chunk = n.div_ceil((n / 16384).min(8));
                let workers: Vec<_> = (0..n)
                    .step_by(chunk)
                    .map(|start| scope.spawn(move || (start..(start + chunk).min(n)).all(check)))
                    .collect();
                workers
                    .into_iter()
                    .all(|w| w.join().expect("trie validation worker panicked"))
            })
        };
        if !valid {
            return false;
        }
        let mut seen = vec![false; table.tokens.len()];
        for node in &self.nodes[1..] {
            // Every key was bounds-checked against the current table above.
            seen[node.key as usize] |= node.prefix == 0;
        }
        // Only an empty token or a byte-identical lower ID can legitimately
        // leave an active entry without its own terminal.
        for (index, (token, present)) in table.tokens.iter().zip(seen).enumerate() {
            let active = token
                .final_id
                .filter(|&id| table.final_to_internal[id as usize] == index);
            if present {
                if active.is_none() {
                    return false;
                }
                continue;
            }
            let Some(id) = active else { continue };
            let bytes = &token.bytes;
            if bytes.is_empty() {
                continue;
            }
            let mut node = 0;
            let mut depth = 0;
            while depth < bytes.len() {
                let Some(child) = self.child(node, bytes[depth]) else {
                    return false;
                };
                node = child;
                depth = path(node).unwrap().len();
            }
            let terminal = self.nodes[node];
            if terminal.prefix != 0
                || path(node) != Some(bytes.as_slice())
                || table.tokens[terminal.key as usize]
                    .final_id
                    .is_none_or(|other| other >= id)
            {
                return false;
            }
        }
        true
    }

    #[inline]
    fn child(&self, node: usize, byte: u8) -> Option<usize> {
        let range = self.children(node);
        let start = range.start;
        let edges = &self.labels[range];
        if edges.len() == 256 {
            return Some(start + byte as usize);
        }
        if edges.len() >= BINARY_SEARCH_MIN_EDGES {
            let idx = edges.partition_point(|&b| b < byte);
            (edges.get(idx) == Some(&byte)).then_some(start + idx)
        } else {
            edges.iter().position(|&b| b == byte).map(|idx| start + idx)
        }
    }

    /// Appends the minimum-token tiling of `seg` to `out`.
    ///
    /// Returns `false` without touching `out` when no vocabulary tiling covers
    /// the whole segment (a byte the vocab cannot express), which lets the
    /// caller fall back to merge replay for exactly that segment.
    pub(crate) fn encode_min_tokens(
        &self,
        tokens: &[crate::InternalToken],
        seg: &[u8],
        out: &mut Vec<u32>,
    ) -> bool {
        let n = seg.len();
        if n == 0 {
            return true;
        }
        DP_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let DpScratch { counts, prev, toks } = &mut *scratch;
            counts.clear();
            prev.clear();
            toks.clear();
            counts.resize(n + 1, NO_TOKEN);
            prev.resize(n + 1, NO_TOKEN);
            toks.resize(n + 1, NO_TOKEN);
            counts[0] = 0;

            for i in 0..n {
                let base = counts[i];
                if base == NO_TOKEN {
                    continue;
                }
                let base = base + 1;
                let mut node = 0;
                let mut depth = 0;
                let suffix = &seg[i..];
                while depth < suffix.len() {
                    let Some(child) = self.child(node, suffix[depth]) else {
                        break;
                    };
                    node = child;
                    let next = self.nodes[node];
                    let key = &tokens[next.key as usize];
                    let end = if next.prefix == 0 {
                        key.bytes.len()
                    } else {
                        next.prefix as usize
                    };
                    if end > depth + 1
                        && suffix.get(depth + 1..end) != Some(&key.bytes[depth + 1..end])
                    {
                        break;
                    }
                    depth = end;
                    if next.prefix != 0 {
                        continue;
                    }
                    let token = key.final_id.unwrap();
                    let j = i + depth;
                    if base < counts[j] || (base == counts[j] && token < toks[j]) {
                        counts[j] = base;
                        prev[j] = i as u32;
                        toks[j] = token;
                    }
                }
            }

            if counts[n] == NO_TOKEN {
                return false;
            }
            let start_len = out.len();
            let mut j = n;
            while j > 0 {
                out.push(toks[j]);
                j = prev[j] as usize;
            }
            out[start_len..].reverse();
            true
        })
    }
}

struct DpScratch {
    /// Minimum token count covering `seg[0..i]`, `NO_TOKEN` when unreachable.
    counts: Vec<u32>,
    /// Start offset of the token that ends at `i`.
    prev: Vec<u32>,
    /// Final token id ending at `i` (also the tie-break key).
    toks: Vec<u32>,
}

thread_local! {
    static DP_SCRATCH: RefCell<DpScratch> = const {
        RefCell::new(DpScratch {
            counts: Vec::new(),
            prev: Vec::new(),
            toks: Vec::new(),
        })
    };
}
