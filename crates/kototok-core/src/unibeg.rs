//! Universal script-agnostic unsupervised boundary & word induction (`UniBEG`).
//!
//! Operates purely on corpus-interned symbol IDs assigned in order of first
//! appearance, making every computation invariant to any bijective character
//! substitution (100% PUA cipher span isomorphism), with zero ML and zero
//! Unicode script heuristics.

use rustc_hash::FxHashMap;

const MAX_CTX: usize = 5;
const MAX_WORD_LEN: usize = 24;
const BOUNDARY_SYM: u32 = u32::MAX;
const OOV_SYM: u32 = u32::MAX - 1;

/// Configuration for universal unsupervised boundary induction and segmentation.
#[derive(Clone, Debug)]
pub struct UniBegConfig {
    /// Minimum boundary z-score to seed initial spans.
    pub seed_threshold: f64,
    /// Number of Viterbi-MDL EM iterations.
    pub viterbi_iters: usize,
    /// Weight of boundary z-score bonus at span edges in Viterbi DP.
    pub lambda_bnd: f64,
    /// Weight of penalty for swallowing high-score internal boundaries.
    pub lambda_in: f64,
    /// Internal boundary threshold above which swallowing incurs penalty.
    pub internal_tau: f64,
    /// Per-word insertion (MDL) penalty.
    pub lambda_word: f64,
    /// Enable unsupervised vowel/symbol harmony detection (`H+`).
    pub enable_harmony: bool,
    /// Enable Kober-style stem-by-affix paradigm vs particle asymmetry adjustment.
    pub enable_paradigm: bool,
}

impl Default for UniBegConfig {
    fn default() -> Self {
        Self {
            seed_threshold: 0.45,
            viterbi_iters: 4,
            lambda_bnd: 1.25,
            lambda_in: 1.90,
            internal_tau: 0.15,
            lambda_word: 1.15,
            enable_harmony: true,
            enable_paradigm: true,
        }
    }
}

#[derive(Default)]
struct CtxNode {
    count: u32,
    depth: u8,
    children: Vec<(u32, u32)>,
    targets: Vec<(u32, u32)>,
    entropy: f32,
    av: u32,
}

struct CtxTrie {
    nodes: Vec<CtxNode>,
    depth_mean_h: [f64; MAX_CTX + 1],
    depth_std_h: [f64; MAX_CTX + 1],
    depth_mean_av: [f64; MAX_CTX + 1],
    depth_std_av: [f64; MAX_CTX + 1],
}

impl CtxTrie {
    fn new() -> Self {
        Self {
            nodes: vec![CtxNode::default()],
            depth_mean_h: [0.0; MAX_CTX + 1],
            depth_std_h: [1.0; MAX_CTX + 1],
            depth_mean_av: [0.0; MAX_CTX + 1],
            depth_std_av: [1.0; MAX_CTX + 1],
        }
    }

    fn get_or_insert_child(&mut self, parent: usize, sym: u32, depth: u8) -> usize {
        let next_id = self.nodes.len() as u32;
        match self.nodes[parent].children.binary_search_by_key(&sym, |&(k, _)| k) {
            Ok(idx) => self.nodes[parent].children[idx].1 as usize,
            Err(idx) => {
                self.nodes[parent].children.insert(idx, (sym, next_id));
                self.nodes.push(CtxNode {
                    depth,
                    ..CtxNode::default()
                });
                next_id as usize
            }
        }
    }

    #[inline]
    fn add_target(&mut self, node: usize, target: u32) {
        let targets = &mut self.nodes[node].targets;
        match targets.binary_search_by_key(&target, |&(k, _)| k) {
            Ok(idx) => targets[idx].1 += 1,
            Err(idx) => targets.insert(idx, (target, 1)),
        }
        self.nodes[node].count += 1;
    }

    fn finalize(&mut self) {
        let mut sum_h = [0.0f64; MAX_CTX + 1];
        let mut sum_h2 = [0.0f64; MAX_CTX + 1];
        let mut sum_av = [0.0f64; MAX_CTX + 1];
        let mut sum_av2 = [0.0f64; MAX_CTX + 1];
        let mut weight_sum = [0.0f64; MAX_CTX + 1];

        for node in &mut self.nodes {
            if node.depth == 0 || node.count == 0 {
                continue;
            }
            let total = node.count as f64;
            let mut h = 0.0f64;
            for &(_, c) in &node.targets {
                let p = c as f64 / total;
                if p > 0.0 {
                    h -= p * p.ln();
                }
            }
            node.entropy = h as f32;
            node.av = node.targets.len() as u32;
            node.targets = Vec::new();

            if node.count >= 2 {
                let d = node.depth as usize;
                let w = total;
                let lav = (node.av as f64).ln();
                sum_h[d] += w * h;
                sum_h2[d] += w * h * h;
                sum_av[d] += w * lav;
                sum_av2[d] += w * lav * lav;
                weight_sum[d] += w;
            }
        }

        for d in 1..=MAX_CTX {
            if weight_sum[d] > 0.0 {
                let mh = sum_h[d] / weight_sum[d];
                let vh = (sum_h2[d] / weight_sum[d] - mh * mh).max(1e-6);
                self.depth_mean_h[d] = mh;
                self.depth_std_h[d] = vh.sqrt();

                let ma = sum_av[d] / weight_sum[d];
                let va = (sum_av2[d] / weight_sum[d] - ma * ma).max(1e-6);
                self.depth_mean_av[d] = ma;
                self.depth_std_av[d] = va.sqrt();
            }
        }
    }

    #[inline]
    fn child(&self, node: usize, sym: u32) -> Option<usize> {
        self.nodes[node]
            .children
            .binary_search_by_key(&sym, |&(k, _)| k)
            .ok()
            .map(|idx| self.nodes[node].children[idx].1 as usize)
    }
}

/// Sukhotin's algorithm (1962): induces vowel-like vs consonant-like symbol
/// classes purely from adjacent co-occurrence asymmetry (cipher-invariant).
fn induce_sukhotin_vowels(sentences: &[Vec<u32>], vocab_size: usize) -> Vec<bool> {
    let mut is_vowel = vec![false; vocab_size];
    if vocab_size < 8 || vocab_size > 256 {
        return is_vowel;
    }
    let mut adj = vec![0i64; vocab_size * vocab_size];
    let mut row_sum = vec![0i64; vocab_size];
    for s in sentences {
        for i in 1..s.len() {
            let a = s[i - 1] as usize;
            let b = s[i] as usize;
            if a != b && a < vocab_size && b < vocab_size {
                adj[a * vocab_size + b] += 1;
                adj[b * vocab_size + a] += 1;
                row_sum[a] += 1;
                row_sum[b] += 1;
            }
        }
    }
    let mut scores = row_sum;
    let max_vowels = (vocab_size / 3).clamp(3, 18);
    for _ in 0..max_vowels {
        let mut best_sym = None;
        let mut best_val = 0i64;
        for (sym, &sc) in scores.iter().enumerate() {
            if !is_vowel[sym] && sc > best_val {
                best_val = sc;
                best_sym = Some(sym);
            }
        }
        let Some(v) = best_sym else {
            break;
        };
        is_vowel[v] = true;
        for u in 0..vocab_size {
            scores[u] -= 2 * adj[v * vocab_size + u];
        }
    }
    is_vowel
}

struct HarmonyModel {
    active: bool,
    polarity: Vec<i8>,
}

impl HarmonyModel {
    fn fit(sentences: &[Vec<u32>], vocab_size: usize) -> Self {
        let mut unigram = vec![0u64; vocab_size];
        let mut total_syms = 0u64;
        for s in sentences {
            for &c in s {
                if (c as usize) < vocab_size {
                    unigram[c as usize] += 1;
                    total_syms += 1;
                }
            }
        }
        if total_syms < 500 || vocab_size < 6 {
            return Self {
                active: false,
                polarity: vec![0; vocab_size],
            };
        }

        let sukhotin = induce_sukhotin_vowels(sentences, vocab_size);
        let sukhotin_count = sukhotin.iter().filter(|&&v| v).count();
        let use_vowels = sukhotin_count >= 4;

        let mut freq_syms: Vec<(u64, u32)> = unigram
            .iter()
            .enumerate()
            .filter(|&(i, &c)| c >= 10 && (!use_vowels || sukhotin[i]))
            .map(|(i, &c)| (c, i as u32))
            .collect();
        freq_syms.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        freq_syms.truncate(48);
        let k = freq_syms.len();
        if k < 4 {
            return Self {
                active: false,
                polarity: vec![0; vocab_size],
            };
        }

        let mut sym_to_idx = vec![usize::MAX; vocab_size];
        for (idx, &(_, sym)) in freq_syms.iter().enumerate() {
            sym_to_idx[sym as usize] = idx;
        }

        let mut cooc = vec![0.0f64; k * k];
        let mut marg = vec![0.0f64; k];
        let mut pair_total = 0.0f64;
        for s in sentences {
            for i in 0..s.len() {
                let si = s[i] as usize;
                if si >= vocab_size {
                    continue;
                }
                let ix = sym_to_idx[si];
                if ix == usize::MAX {
                    continue;
                }
                for d in 2..=4 {
                    if i + d < s.len() {
                        let sj = s[i + d] as usize;
                        if sj >= vocab_size {
                            continue;
                        }
                        let iy = sym_to_idx[sj];
                        if iy == usize::MAX {
                            continue;
                        }
                        cooc[ix * k + iy] += 1.0;
                        cooc[iy * k + ix] += 1.0;
                        marg[ix] += 1.0;
                        marg[iy] += 1.0;
                        pair_total += 2.0;
                    }
                }
            }
        }
        if pair_total < 200.0 {
            return Self {
                active: false,
                polarity: vec![0; vocab_size],
            };
        }

        let mut mat = vec![0.0f64; k * k];
        for i in 0..k {
            for j in 0..k {
                let expected = (marg[i] * marg[j]) / pair_total;
                let obs = cooc[i * k + j];
                if expected > 1.0 && obs > 0.0 {
                    mat[i * k + j] = (obs / expected).ln().clamp(-2.5, 2.5);
                }
            }
            mat[i * k + i] = 0.0;
        }

        let mut v: Vec<f64> = (0..k)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        for _ in 0..24 {
            let mut next = vec![0.0f64; k];
            for i in 0..k {
                let mut acc = 0.0;
                for j in 0..k {
                    acc += mat[i * k + j] * v[j];
                }
                next[i] = acc;
            }
            let mean = next.iter().sum::<f64>() / k as f64;
            for x in &mut next {
                *x -= mean;
            }
            let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm < 1e-9 {
                return Self {
                    active: false,
                    polarity: vec![0; vocab_size],
                };
            }
            for x in &mut next {
                *x /= norm;
            }
            v = next;
        }

        let mut abs_vals: Vec<f64> = v.iter().map(|x| x.abs()).collect();
        abs_vals.sort_unstable_by(|a, b| a.total_cmp(b));
        let thresh = abs_vals[(k * 35) / 100].max(0.08);
        let mut polarity = vec![0i8; vocab_size];
        let mut n_pos = 0usize;
        let mut n_neg = 0usize;
        for (idx, &(_, sym)) in freq_syms.iter().enumerate() {
            if v[idx] >= thresh {
                polarity[sym as usize] = 1;
                n_pos += 1;
            } else if v[idx] <= -thresh {
                polarity[sym as usize] = -1;
                n_neg += 1;
            }
        }
        if n_pos < 2 || n_neg < 2 {
            return Self {
                active: false,
                polarity: vec![0; vocab_size],
            };
        }

        let mut same = 0.0f64;
        let mut diff = 0.0f64;
        let mut cnt_pos = 0.0f64;
        let mut cnt_neg = 0.0f64;
        for s in sentences {
            for i in 0..s.len() {
                let si = s[i] as usize;
                if si >= vocab_size {
                    continue;
                }
                let pa = polarity[si];
                if pa == 0 {
                    continue;
                }
                if pa > 0 {
                    cnt_pos += 1.0;
                } else {
                    cnt_neg += 1.0;
                }
                for d in 2..=4 {
                    if i + d < s.len() {
                        let sj = s[i + d] as usize;
                        if sj >= vocab_size {
                            continue;
                        }
                        let pb = polarity[sj];
                        if pb != 0 {
                            if pa == pb {
                                same += 1.0;
                            } else {
                                diff += 1.0;
                            }
                        }
                    }
                }
            }
        }
        let tot_pol = cnt_pos + cnt_neg;
        let tot_pairs = same + diff;
        if tot_pol == 0.0 || tot_pairs < 150.0 {
            return Self {
                active: false,
                polarity: vec![0; vocab_size],
            };
        }
        let p_pos = cnt_pos / tot_pol;
        let p_neg = cnt_neg / tot_pol;
        let chance_same = p_pos * p_pos + p_neg * p_neg;
        let obs_same = same / tot_pairs;
        Self {
            active: (obs_same - chance_same) > 0.07,
            polarity,
        }
    }

    fn mismatch_at(&self, s: &[u32], i: usize) -> f64 {
        if !self.active || i == 0 || i >= s.len() {
            return 0.0;
        }
        let pol_of = |sym: u32| -> i8 {
            self.polarity.get(sym as usize).copied().unwrap_or(0)
        };
        let left_pol = (1..=3.min(i))
            .find_map(|d| {
                let p = pol_of(s[i - d]);
                (p != 0).then_some(p)
            })
            .unwrap_or(0);
        let right_pol = (0..3.min(s.len() - i))
            .find_map(|d| {
                let p = pol_of(s[i + d]);
                (p != 0).then_some(p)
            })
            .unwrap_or(0);
        if left_pol != 0 && right_pol != 0 && left_pol != right_pol {
            1.0
        } else {
            0.0
        }
    }
}

/// Interns text lines (stripping whitespace if `strip_whitespace`) into cipher-invariant symbol IDs.
pub fn intern_corpus(
    texts: &[String],
    strip_whitespace: bool,
) -> (Vec<Vec<u32>>, Vec<Vec<usize>>, usize) {
    let mut char_to_id: FxHashMap<char, u32> = FxHashMap::default();
    let mut sentences = Vec::with_capacity(texts.len());
    let mut byte_offsets = Vec::with_capacity(texts.len());

    for text in texts {
        let mut syms = Vec::new();
        let mut offs = Vec::new();
        let mut b = 0usize;
        for ch in text.chars() {
            let clen = ch.len_utf8();
            if strip_whitespace && ch.is_whitespace() {
                b += clen;
                continue;
            }
            offs.push(b);
            let next_id = char_to_id.len() as u32;
            let id = *char_to_id.entry(ch).or_insert(next_id);
            syms.push(id);
            b += clen;
        }
        offs.push(b);
        sentences.push(syms);
        byte_offsets.push(offs);
    }

    (sentences, byte_offsets, char_to_id.len())
}

#[derive(Clone, Debug)]
struct LexEntry {
    log_prob: f64,
    paradigm_adj: f64,
}

/// Fitted, reusable unsupervised `UniBEG` word-boundary model.
///
/// Can segment unseen text inductively with zero ML, zero dictionaries, and
/// exact invariance under arbitrary character bijections.
pub struct UniBegModel {
    cfg: UniBegConfig,
    char_to_id: FxHashMap<char, u32>,
    left_trie: CtxTrie,
    right_trie: CtxTrie,
    uni_counts: Vec<u64>,
    bi_counts: FxHashMap<(u32, u32), u64>,
    di_counts: FxHashMap<(u32, u32), u64>,
    quad_counts: FxHashMap<(u32, u32, u32, u32), u64>,
    total_uni: u64,
    total_bi: u64,
    total_quad: u64,
    delimiters: Vec<bool>,
    joiners: Vec<bool>,
    left_marks: Vec<bool>,
    harmony: HarmonyModel,
    mean: f64,
    std: f64,
    h_mean: f64,
    h_std: f64,
    char_lp: Vec<f64>,
    oov_char_lp: f64,
    vocab: FxHashMap<Vec<u32>, LexEntry>,
    standalone_1char: Vec<u64>,
    eff_lambda_word: f64,
}

impl UniBegModel {
    /// Fits an unsupervised `UniBegModel` on raw `texts`.
    pub fn fit(texts: &[String], strip_whitespace: bool, cfg: &UniBegConfig) -> Self {
        let mut char_to_id: FxHashMap<char, u32> = FxHashMap::default();
        let mut sentences = Vec::with_capacity(texts.len());
        for text in texts {
            let mut syms = Vec::new();
            for ch in text.chars() {
                if strip_whitespace && ch.is_whitespace() {
                    continue;
                }
                let next_id = char_to_id.len() as u32;
                let id = *char_to_id.entry(ch).or_insert(next_id);
                syms.push(id);
            }
            sentences.push(syms);
        }
        let vocab_size = char_to_id.len();
        Self::fit_interned(char_to_id, &sentences, vocab_size, cfg)
    }

    /// Fits from pre-interned sentences (used when testing PUA isomorphism directly on IDs).
    pub fn fit_from_sentences(
        sentences: &[Vec<u32>],
        vocab_size: usize,
        cfg: &UniBegConfig,
    ) -> Self {
        Self::fit_interned(FxHashMap::default(), sentences, vocab_size, cfg)
    }

    fn fit_interned(
        char_to_id: FxHashMap<char, u32>,
        sentences: &[Vec<u32>],
        vocab_size: usize,
        cfg: &UniBegConfig,
    ) -> Self {
        let mut left_trie = CtxTrie::new();
        let mut right_trie = CtxTrie::new();
        let mut uni_counts = vec![0u64; vocab_size];
        let mut bos_counts = vec![0u64; vocab_size];
        let mut eos_counts = vec![0u64; vocab_size];
        let mut bi_counts: FxHashMap<(u32, u32), u64> = FxHashMap::default();
        let mut di_counts: FxHashMap<(u32, u32), u64> = FxHashMap::default();
        let mut quad_counts: FxHashMap<(u32, u32, u32, u32), u64> = FxHashMap::default();
        let mut total_uni = 0u64;
        let mut total_bi = 0u64;
        let mut total_quad = 0u64;

        for s in sentences {
            let n = s.len();
            if n == 0 {
                continue;
            }
            bos_counts[s[0] as usize] += 1;
            eos_counts[s[n - 1] as usize] += 1;
            for &c in s {
                uni_counts[c as usize] += 1;
                total_uni += 1;
            }
            for i in 1..n {
                *bi_counts.entry((s[i - 1], s[i])).or_default() += 1;
                total_bi += 1;
            }
            for i in 0..n.saturating_sub(1) {
                *di_counts.entry((s[i], s[i + 1])).or_default() += 1;
            }
            for i in 2..n.saturating_sub(1) {
                *quad_counts
                    .entry((s[i - 2], s[i - 1], s[i], s[i + 1]))
                    .or_default() += 1;
                total_quad += 1;
            }
            for i in 0..=n {
                let next_sym = if i < n { s[i] } else { BOUNDARY_SYM };
                let prev_sym = if i > 0 { s[i - 1] } else { BOUNDARY_SYM };

                if i > 0 {
                    let mut node = 0usize;
                    for k in 1..=MAX_CTX.min(i) {
                        node = left_trie.get_or_insert_child(node, s[i - k], k as u8);
                        left_trie.add_target(node, next_sym);
                    }
                }
                if i < n {
                    let mut node = 0usize;
                    for k in 1..=MAX_CTX.min(n - i) {
                        node = right_trie.get_or_insert_child(node, s[i + k - 1], k as u8);
                        right_trie.add_target(node, prev_sym);
                    }
                }
            }
        }

        left_trie.finalize();
        right_trie.finalize();

        let mut h1 = 0.0f64;
        if total_uni > 0 {
            for &c in &uni_counts {
                if c > 0 {
                    let p = c as f64 / total_uni as f64;
                    h1 -= p * p.ln();
                }
            }
        }

        let mut delimiters = vec![false; vocab_size];
        let mut joiners = vec![false; vocab_size];
        let mut left_marks = vec![false; vocab_size];
        for sym in 0..vocab_size {
            let tot = uni_counts[sym];
            if tot >= 5 {
                let eos_ratio = eos_counts[sym] as f64 / tot as f64;
                let bos_ratio = bos_counts[sym] as f64 / tot as f64;
                if eos_ratio > 0.14 || bos_ratio > 0.25 {
                    delimiters[sym] = true;
                }
            }
        }
        if total_uni >= 500 && h1 > 1.0 {
            for sym in 0..vocab_size {
                if delimiters[sym] {
                    continue;
                }
                let tot = uni_counts[sym];
                let freq = tot as f64 / total_uni as f64;
                if tot >= 10
                    && freq < 0.025
                    && bos_counts[sym] == 0
                    && eos_counts[sym] == 0
                    && bi_counts.get(&(sym as u32, sym as u32)).copied().unwrap_or(0) == 0
                {
                    let mut left_dist: Vec<u64> = Vec::new();
                    let mut right_dist: Vec<u64> = Vec::new();
                    let mut l_sum = 0u64;
                    let mut r_sum = 0u64;
                    let mut npmi_sum = 0.0f64;
                    let mut npmi_w = 0.0f64;
                    for (&(a, b), &c) in &bi_counts {
                        if b == sym as u32 {
                            left_dist.push(c);
                            l_sum += c;
                            let p_ab = c as f64 / total_bi as f64;
                            let p_a = uni_counts[a as usize] as f64 / total_uni as f64;
                            let p_b = tot as f64 / total_uni as f64;
                            let den = -p_ab.ln();
                            if den > 1e-9 {
                                npmi_sum += c as f64 * ((p_ab / (p_a * p_b)).ln() / den);
                                npmi_w += c as f64;
                            }
                        }
                        if a == sym as u32 {
                            right_dist.push(c);
                            r_sum += c;
                            let p_ab = c as f64 / total_bi as f64;
                            let p_a = tot as f64 / total_uni as f64;
                            let p_b = uni_counts[b as usize] as f64 / total_uni as f64;
                            let den = -p_ab.ln();
                            if den > 1e-9 {
                                npmi_sum += c as f64 * ((p_ab / (p_a * p_b)).ln() / den);
                                npmi_w += c as f64;
                            }
                        }
                    }
                    if l_sum > 0 && r_sum > 0 && npmi_w > 0.0 {
                        let hl_sym: f64 = -left_dist
                            .iter()
                            .map(|&c| {
                                let p = c as f64 / l_sum as f64;
                                p * p.ln()
                            })
                            .sum::<f64>();
                        let hr_sym: f64 = -right_dist
                            .iter()
                            .map(|&c| {
                                let p = c as f64 / r_sum as f64;
                                p * p.ln()
                            })
                            .sum::<f64>();
                        let mean_npmi = npmi_sum / npmi_w;
                        if hl_sym > 0.78 * h1 && hr_sym > 0.78 * h1 && mean_npmi < 0.05 {
                            delimiters[sym] = true;
                        }
                    }
                }
            }
        }
        for sym in 0..vocab_size {
            if delimiters[sym] {
                continue;
            }
            let tot = uni_counts[sym];
            if total_uni >= 500
                && (tot as f64 / total_uni as f64) > 0.06
                && bos_counts[sym] == 0
                && eos_counts[sym] == 0
                && bi_counts.get(&(sym as u32, sym as u32)).copied().unwrap_or(0) == 0
            {
                let delim_touches: u64 = (0..vocab_size)
                    .filter(|&d| delimiters[d])
                    .map(|d| {
                        bi_counts.get(&(sym as u32, d as u32)).copied().unwrap_or(0)
                            + bi_counts.get(&(d as u32, sym as u32)).copied().unwrap_or(0)
                    })
                    .sum();
                if (delim_touches as f64 / tot as f64) <= 0.01 {
                    joiners[sym] = true;
                } else {
                    left_marks[sym] = true;
                }
            }
        }

        let harmony = if cfg.enable_harmony {
            HarmonyModel::fit(sentences, vocab_size)
        } else {
            HarmonyModel {
                active: false,
                polarity: vec![0; vocab_size],
            }
        };

        let char_lp: Vec<f64> = uni_counts
            .iter()
            .map(|&c| ((c as f64 + 0.5) / (total_uni as f64 + 0.5 * vocab_size as f64)).ln())
            .collect();
        let oov_char_lp = (0.5 / (total_uni as f64 + 0.5 * vocab_size.max(1) as f64)).ln();

        let mut model = Self {
            cfg: cfg.clone(),
            char_to_id,
            left_trie,
            right_trie,
            uni_counts,
            bi_counts,
            di_counts,
            quad_counts,
            total_uni,
            total_bi,
            total_quad,
            delimiters,
            joiners,
            left_marks,
            harmony,
            mean: 0.0,
            std: 1.0,
            h_mean: 0.0,
            h_std: 1.0,
            char_lp,
            oov_char_lp,
            vocab: FxHashMap::default(),
            standalone_1char: vec![0; vocab_size],
            eff_lambda_word: cfg.lambda_word,
        };

        // Pass 1: score corpus to establish standardization moments.
        let mut raw_scores = Vec::with_capacity(sentences.len());
        let mut raw_h = Vec::with_capacity(sentences.len());
        let mut all_vals = Vec::new();
        let mut all_h = Vec::new();
        for s in sentences {
            let (s_row, h_row) = model.raw_sentence_scores(s);
            if s_row.len() >= 2 {
                all_vals.extend_from_slice(&s_row[1..s_row.len() - 1]);
                all_h.extend_from_slice(&h_row[1..h_row.len() - 1]);
            }
            raw_scores.push(s_row);
            raw_h.push(h_row);
        }

        let (mean, std) = mean_std(&all_vals);
        let (h_mean, h_std) = mean_std(&all_h);
        model.mean = mean;
        model.std = std;
        model.h_mean = h_mean;
        model.h_std = h_std;

        for (si, s) in sentences.iter().enumerate() {
            model.finalize_sentence_scores(s, &mut raw_scores[si]);
        }

        // Adapt granularity to symbol inventory entropy H1 AND empirical high-confidence peak spacing.
        let h1_excess = (h1 - 4.0).max(0.0);
        let mut high_cuts = 0usize;
        let mut total_internal = 0usize;
        for s_row in &raw_scores {
            if s_row.len() >= 3 {
                for i in 1..s_row.len() - 1 {
                    total_internal += 1;
                    if s_row[i] > 0.90
                        && s_row[i] >= s_row[i - 1]
                        && s_row[i] >= s_row[i + 1]
                    {
                        high_cuts += 1;
                    }
                }
            }
        }
        let peak_spacing = if high_cuts > 0 {
            (total_internal as f64 / high_cuts as f64).clamp(2.5, 16.0)
        } else {
            6.0
        };
        // Only tighten cut penalty on genuinely sparse-peak polysynthetic corpora (`peak_spacing > 9.0`).
        let spacing_adj = ((peak_spacing - 9.0) * 0.14).clamp(0.0, 0.70);
        let eff_seed_tau = (cfg.seed_threshold + 0.35 * spacing_adj - 0.30 * h1_excess).max(-0.10);
        model.eff_lambda_word = (cfg.lambda_word + spacing_adj - 0.22 * h1_excess).max(0.65);
        let use_coarse_seed = h1_excess < 0.8;

        model.induce_lexicon(sentences, &raw_scores, eff_seed_tau, use_coarse_seed);
        model
    }

    /// Returns whether unsupervised harmony (`H+`) was detected on the corpus.
    pub fn harmony_active(&self) -> bool {
        self.harmony.active
    }

    #[inline]
    fn is_delim(&self, sym: u32) -> bool {
        self.delimiters.get(sym as usize).copied().unwrap_or(false)
    }

    #[inline]
    fn is_joiner(&self, sym: u32) -> bool {
        self.joiners.get(sym as usize).copied().unwrap_or(false)
    }

    #[inline]
    fn is_left_mark(&self, sym: u32) -> bool {
        self.left_marks.get(sym as usize).copied().unwrap_or(false)
    }

    fn raw_sentence_scores(&self, s: &[u32]) -> (Vec<f64>, Vec<f64>) {
        const DEPTH_W: [f64; MAX_CTX + 1] = [0.0, 0.25, 0.65, 1.25, 1.75, 2.10];
        let ln12 = 12.0f64.ln();
        let n = s.len();
        if n < 2 {
            return (vec![0.0; n + 1], vec![0.0; n + 1]);
        }
        let mut hr = vec![0.0f64; n + 1];
        let mut hl = vec![0.0f64; n + 1];
        let mut npmi_arr = vec![0.0f64; n + 1];

        for i in 1..n {
            let mut node = 0usize;
            let mut sum_w = 0.0;
            let mut sum_z = 0.0;
            let mut det_veto_r = false;
            for k in 1..=MAX_CTX.min(i) {
                let Some(next) = self.left_trie.child(node, s[i - k]) else {
                    break;
                };
                node = next;
                let cnt = self.left_trie.nodes[node].count;
                let av = self.left_trie.nodes[node].av;
                if k >= 4 && cnt >= 3 && av == 1 {
                    det_veto_r = true;
                }
                if cnt >= 2 {
                    let zh = (self.left_trie.nodes[node].entropy as f64
                        - self.left_trie.depth_mean_h[k])
                        / self.left_trie.depth_std_h[k];
                    let zav = ((av as f64).ln() - self.left_trie.depth_mean_av[k])
                        / self.left_trie.depth_std_av[k];
                    let w = DEPTH_W[k] * ((cnt as f64).ln() / ln12).clamp(0.2, 1.0);
                    sum_z += w * (0.65 * zh + 0.35 * zav);
                    sum_w += w;
                }
            }
            hr[i] = if sum_w > 0.0 { sum_z / sum_w } else { 0.0 };
            if det_veto_r {
                hr[i] = hr[i].min(-0.65);
            }

            let mut node = 0usize;
            let mut sum_w = 0.0;
            let mut sum_z = 0.0;
            let mut det_veto_l = false;
            for k in 1..=MAX_CTX.min(n - i) {
                let Some(next) = self.right_trie.child(node, s[i + k - 1]) else {
                    break;
                };
                node = next;
                let cnt = self.right_trie.nodes[node].count;
                let av = self.right_trie.nodes[node].av;
                if k >= 4 && cnt >= 3 && av == 1 {
                    det_veto_l = true;
                }
                if cnt >= 2 {
                    let zh = (self.right_trie.nodes[node].entropy as f64
                        - self.right_trie.depth_mean_h[k])
                        / self.right_trie.depth_std_h[k];
                    let zav = ((av as f64).ln() - self.right_trie.depth_mean_av[k])
                        / self.right_trie.depth_std_av[k];
                    let w = DEPTH_W[k] * ((cnt as f64).ln() / ln12).clamp(0.2, 1.0);
                    sum_z += w * (0.65 * zh + 0.35 * zav);
                    sum_w += w;
                }
            }
            hl[i] = if sum_w > 0.0 { sum_z / sum_w } else { 0.0 };
            if det_veto_l {
                hl[i] = hl[i].min(-0.65);
            }

            let f_ab = self.bi_counts.get(&(s[i - 1], s[i])).copied().unwrap_or(0);
            let f_a = self.uni_counts.get(s[i - 1] as usize).copied().unwrap_or(0);
            let f_b = self.uni_counts.get(s[i] as usize).copied().unwrap_or(0);
            let mut npmi1 = 0.0;
            if f_ab > 0 && f_a > 0 && f_b > 0 && self.total_bi > 0 && self.total_uni > 0 {
                let p_ab = f_ab as f64 / self.total_bi as f64;
                let p_a = f_a as f64 / self.total_uni as f64;
                let p_b = f_b as f64 / self.total_uni as f64;
                let denom = -p_ab.ln();
                if denom > 1e-9 {
                    npmi1 = ((p_ab / (p_a * p_b)).ln() / denom).clamp(-1.0, 1.0);
                }
            }
            let mut npmi2 = npmi1;
            if i >= 2 && i + 1 < n && self.total_quad > 0 {
                let f_q = self
                    .quad_counts
                    .get(&(s[i - 2], s[i - 1], s[i], s[i + 1]))
                    .copied()
                    .unwrap_or(0);
                let f_l2 = self.di_counts.get(&(s[i - 2], s[i - 1])).copied().unwrap_or(0);
                let f_r2 = self.di_counts.get(&(s[i], s[i + 1])).copied().unwrap_or(0);
                if f_q >= 2 && f_l2 > 0 && f_r2 > 0 {
                    let p_q = f_q as f64 / self.total_quad as f64;
                    let p_l2 = f_l2 as f64 / self.total_bi as f64;
                    let p_r2 = f_r2 as f64 / self.total_bi as f64;
                    let denom = -p_q.ln();
                    if denom > 1e-9 {
                        npmi2 = ((p_q / (p_l2 * p_r2)).ln() / denom).clamp(-1.0, 1.0);
                    }
                }
            }
            npmi_arr[i] = 0.45 * npmi1 + 0.55 * npmi2;
        }

        let mut h_row = vec![0.0f64; n + 1];
        let mut s_row = vec![0.0f64; n + 1];
        for i in 1..n {
            let peak_r = (hr[i] - hr[i - 1]).max(0.0)
                + if i + 1 < n {
                    0.6 * (hr[i] - hr[i + 1]).max(0.0)
                } else {
                    0.0
                };
            let peak_l = (hl[i] - hl[i + 1]).max(0.0)
                + if i > 1 {
                    0.6 * (hl[i] - hl[i - 1]).max(0.0)
                } else {
                    0.0
                };
            let harm = self.harmony.mismatch_at(s, i);
            let delim_boost = if self.is_delim(s[i - 1]) || self.is_delim(s[i]) {
                1.8
            } else {
                0.0
            };
            let joiner_pen = if self.is_joiner(s[i - 1])
                || self.is_joiner(s[i])
                || self.is_left_mark(s[i])
            {
                -2.2
            } else {
                0.0
            };
            h_row[i] = 0.5 * (hr[i] + hl[i]);
            s_row[i] = 0.35 * (hr[i] + hl[i])
                + 0.50 * (peak_r + peak_l)
                - 0.45 * npmi_arr[i]
                + 0.35 * harm
                + delim_boost
                + joiner_pen;
        }
        (s_row, h_row)
    }

    fn finalize_sentence_scores(&self, s: &[u32], row: &mut [f64]) {
        let m = row.len();
        if m >= 2 {
            for x in &mut row[1..m - 1] {
                *x = (*x - self.mean) / self.std;
            }
            row[0] = 3.0;
            row[m - 1] = 3.0;
            for i in 1..s.len() {
                if self.is_delim(s[i - 1]) || self.is_delim(s[i]) {
                    row[i] = row[i].max(2.5);
                } else if self.is_joiner(s[i - 1])
                    || self.is_joiner(s[i])
                    || self.is_left_mark(s[i])
                {
                    row[i] = row[i].min(-2.0);
                }
            }
        }
    }

    fn induce_lexicon(
        &mut self,
        sentences: &[Vec<u32>],
        scores: &[Vec<f64>],
        eff_seed_tau: f64,
        use_coarse_seed: bool,
    ) {
        let mut lex_counts: FxHashMap<Vec<u32>, f64> = FxHashMap::default();
        let mut left_ctx: FxHashMap<Vec<u32>, FxHashMap<u32, u32>> = FxHashMap::default();
        let mut right_ctx: FxHashMap<Vec<u32>, FxHashMap<u32, u32>> = FxHashMap::default();

        let scales: &[(f64, f64)] = if use_coarse_seed {
            &[(eff_seed_tau, 1.0f64), (eff_seed_tau + 0.45, 0.85f64)]
        } else {
            &[(eff_seed_tau, 1.0f64)]
        };

        for (si, s) in sentences.iter().enumerate() {
            let n = s.len();
            if n == 0 {
                continue;
            }
            let b = &scores[si];
            for &(tau, wt) in scales {
                let mut start = 0;
                for i in 1..=n {
                    let cut = if i == n {
                        true
                    } else if self.is_delim(s[i - 1]) || self.is_delim(s[i]) {
                        true
                    } else {
                        let is_peak = b[i] >= b[i - 1] && (i + 1 >= n || b[i] >= b[i + 1]);
                        b[i] > tau && (is_peak || b[i] > tau + 0.75)
                    };
                    if cut {
                        let w = &s[start..i];
                        if !w.is_empty() && w.len() <= MAX_WORD_LEN {
                            let max_in =
                                (start + 1..i).map(|k| b[k]).fold(f64::NEG_INFINITY, f64::max);
                            let min_out = b[start].min(b[i]);
                            if w.len() == 1 || max_in <= min_out + 0.25 {
                                if w.len() == 1 && wt >= 0.99 && b[start] > 0.2 && b[i] > 0.2 {
                                    self.standalone_1char[w[0] as usize] += 1;
                                }
                                *lex_counts.entry(w.to_vec()).or_default() += wt;
                                let lc = if start > 0 { s[start - 1] } else { BOUNDARY_SYM };
                                let rc = if i < n { s[i] } else { BOUNDARY_SYM };
                                *left_ctx.entry(w.to_vec()).or_default().entry(lc).or_default() +=
                                    1;
                                *right_ctx.entry(w.to_vec()).or_default().entry(rc).or_default() +=
                                    1;
                            }
                        }
                        start = i;
                    }
                }
            }
        }

        let total_seed: f64 = lex_counts
            .iter()
            .filter(|(w, c)| **c >= 1.5 && (w.len() > 1 || **c >= 4.0))
            .map(|(_, c)| *c)
            .sum::<f64>()
            .max(1.0);

        for (w, &c) in &lex_counts {
            if c < 1.5 {
                continue;
            }
            let av_l = left_ctx.get(w).map_or(1, |m| m.len()) as f64;
            let av_r = right_ctx.get(w).map_or(1, |m| m.len()) as f64;
            let av_bonus = 0.22 * (av_l.min(av_r)).ln().max(0.0);

            let mut p_adj = av_bonus;
            if self.cfg.enable_paradigm && w.len() >= 3 {
                let mut best_split_penalty = 0.0f64;
                for cut in 1..w.len() {
                    let left = &w[..cut];
                    let right = &w[cut..];
                    let l_l = left_ctx.get(left).map_or(0, |m| m.len());
                    let l_r = right_ctx.get(left).map_or(0, |m| m.len());
                    let r_l = left_ctx.get(right).map_or(0, |m| m.len());
                    let r_r = right_ctx.get(right).map_or(0, |m| m.len());
                    if l_l >= 5 && l_r >= 5 && r_l >= 5 && r_r >= 5 {
                        let ratio = (l_r.min(r_l) as f64).ln();
                        best_split_penalty = best_split_penalty.max((ratio * 0.35).min(1.4));
                    }
                }
                p_adj -= best_split_penalty;
            }

            self.vocab.insert(
                w.clone(),
                LexEntry {
                    log_prob: (c / total_seed).ln(),
                    paradigm_adj: p_adj,
                },
            );
        }

        // Iterated Viterbi-MDL EM.
        let iters = self.cfg.viterbi_iters.max(1);
        for iter in 0..iters {
            let mut next_counts: FxHashMap<Vec<u32>, f64> = FxHashMap::default();
            let mut total_toks = 0.0f64;
            let mut iter_spans = Vec::with_capacity(sentences.len());

            for (si, s) in sentences.iter().enumerate() {
                let spans = self.viterbi_decode_scored(s, &scores[si]);
                for &(prev, cur) in &spans {
                    *next_counts.entry(s[prev..cur].to_vec()).or_default() += 1.0;
                    total_toks += 1.0;
                }
                iter_spans.push(spans);
            }

            if iter + 1 == iters {
                break;
            }

            let denom = (total_toks + 0.5 * self.vocab.len() as f64).max(1.0);
            for (w, entry) in &mut self.vocab {
                let c = next_counts.get(w).copied().unwrap_or(0.0);
                entry.log_prob = ((c + 0.15) / denom).ln();
            }
            for (w, &c) in &next_counts {
                if c >= 2.0 && !self.vocab.contains_key(w) {
                    self.vocab.insert(
                        w.clone(),
                        LexEntry {
                            log_prob: ((c + 0.15) / denom).ln(),
                            paradigm_adj: 0.0,
                        },
                    );
                }
            }

            if self.cfg.enable_paradigm {
                self.fuse_bound_pairs(sentences, scores, &iter_spans, denom);
            }
        }
    }

    fn fuse_bound_pairs(
        &mut self,
        sentences: &[Vec<u32>],
        scores: &[Vec<f64>],
        iter_spans: &[Vec<(usize, usize)>],
        denom: f64,
    ) {
        let mut seg_pair_counts: FxHashMap<(Vec<u32>, Vec<u32>), (u64, f64)> = FxHashMap::default();
        let mut seg_r_dist: FxHashMap<Vec<u32>, FxHashMap<Vec<u32>, u64>> = FxHashMap::default();
        let mut seg_l_dist: FxHashMap<Vec<u32>, FxHashMap<Vec<u32>, u64>> = FxHashMap::default();
        let mut total_seg_pairs = 0u64;

        for (si, sp) in iter_spans.iter().enumerate() {
            let s = &sentences[si];
            let b = &scores[si];
            for win in sp.windows(2) {
                let (a, mid) = win[0];
                let (_, b_end) = win[1];
                if b_end - a > MAX_WORD_LEN {
                    continue;
                }
                let u = &s[a..mid];
                let v = &s[mid..b_end];
                if (u.len() == 1 && self.is_delim(u[0])) || (v.len() == 1 && self.is_delim(v[0])) {
                    continue;
                }
                let uv = (u.to_vec(), v.to_vec());
                let entry = seg_pair_counts.entry(uv).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += b[mid];
                *seg_r_dist
                    .entry(u.to_vec())
                    .or_default()
                    .entry(v.to_vec())
                    .or_default() += 1;
                *seg_l_dist
                    .entry(v.to_vec())
                    .or_default()
                    .entry(u.to_vec())
                    .or_default() += 1;
                total_seg_pairs += 1;
            }
        }

        let entropy_of = |m: &FxHashMap<Vec<u32>, u64>| -> (f64, u64) {
            let tot: u64 = m.values().sum();
            if tot == 0 {
                return (0.0, 0);
            }
            let h = -m
                .values()
                .map(|&c| {
                    let p = c as f64 / tot as f64;
                    p * p.ln()
                })
                .sum::<f64>();
            (h, tot)
        };

        for ((u, v), (f_uv, sum_b)) in &seg_pair_counts {
            if *f_uv < 2 || total_seg_pairs == 0 {
                continue;
            }
            let mean_b_mid = sum_b / *f_uv as f64;
            if mean_b_mid > 0.70 {
                continue;
            }
            let (hr_u, tot_u) = entropy_of(&seg_r_dist[u]);
            let (hl_v, tot_v) = entropy_of(&seg_l_dist[v]);
            let p_uv = *f_uv as f64 / total_seg_pairs as f64;
            let p_u = tot_u as f64 / total_seg_pairs as f64;
            let p_v = tot_v as f64 / total_seg_pairs as f64;
            let npmi_uv = if p_uv > 0.0 && p_u > 0.0 && p_v > 0.0 && -p_uv.ln() > 1e-9 {
                (p_uv / (p_u * p_v)).ln() / (-p_uv.ln())
            } else {
                0.0
            };
            if npmi_uv > 0.25 && hr_u.min(hl_v) < 1.25 {
                let mut fused = u.clone();
                fused.extend_from_slice(v);
                let lp = ((*f_uv as f64 + 0.5) / denom).ln();
                let bonus = 0.60 * npmi_uv;
                self.vocab
                    .entry(fused)
                    .and_modify(|e| {
                        e.log_prob = e.log_prob.max(lp);
                        e.paradigm_adj = e.paradigm_adj.max(bonus);
                    })
                    .or_insert(LexEntry {
                        log_prob: lp,
                        paradigm_adj: bonus,
                    });
            }
        }

        // Kober bound-affix paradigm fusion (handles hapax `f_uv == 1` stem+affix combinations):
        // an affix `v` whose right outer boundary is consistently stronger than its left stem-cut
        // fuses with stems `u` when `b[mid] < b[end]` and `u+v` fits `MAX_WORD_LEN`.
        let mut affix_stats: FxHashMap<Vec<u32>, (u64, f64, f64)> = FxHashMap::default();
        let mut prefix_stats: FxHashMap<Vec<u32>, (u64, f64, f64)> = FxHashMap::default();
        for (si, sp) in iter_spans.iter().enumerate() {
            let s = &sentences[si];
            let b = &scores[si];
            for win in sp.windows(2) {
                let (a, mid) = win[0];
                let (_, end) = win[1];
                let u = &s[a..mid];
                let v = &s[mid..end];
                if !((u.len() == 1 && self.is_delim(u[0])) || (v.len() == 1 && self.is_delim(v[0]))) {
                    if v.len() <= 6 {
                        let e = affix_stats.entry(v.to_vec()).or_insert((0, 0.0, 0.0));
                        e.0 += 1;
                        e.1 += b[mid];
                        e.2 += b[end];
                    }
                    if u.len() <= 5 {
                        let e = prefix_stats.entry(u.to_vec()).or_insert((0, 0.0, 0.0));
                        e.0 += 1;
                        e.1 += b[a];
                        e.2 += b[mid];
                    }
                }
            }
        }

        let mut bound_suffixes: FxHashMap<Vec<u32>, f64> = FxHashMap::default();
        for (v, (cnt, sum_in, sum_out)) in affix_stats {
            if cnt >= 4 {
                let mean_in = sum_in / cnt as f64;
                let gap = (sum_out - sum_in) / cnt as f64;
                let av_l = seg_l_dist.get(&v).map_or(0, |m| m.len());
                if gap > 0.45 && mean_in < 0.65 && av_l >= 3 {
                    bound_suffixes.insert(v, gap);
                }
            }
        }
        let mut bound_prefixes: FxHashMap<Vec<u32>, f64> = FxHashMap::default();
        for (u, (cnt, sum_out, sum_in)) in prefix_stats {
            if cnt >= 4 {
                let mean_in = sum_in / cnt as f64;
                let gap = (sum_out - sum_in) / cnt as f64;
                let av_r = seg_r_dist.get(&u).map_or(0, |m| m.len());
                if gap > 0.45 && mean_in < 0.65 && av_r >= 3 {
                    bound_prefixes.insert(u, gap);
                }
            }
        }

        for (si, sp) in iter_spans.iter().enumerate() {
            let s = &sentences[si];
            let b = &scores[si];
            for win in sp.windows(2) {
                let (a, mid) = win[0];
                let (_, end) = win[1];
                if end - a > MAX_WORD_LEN {
                    continue;
                }
                let u = &s[a..mid];
                let v = &s[mid..end];
                if let Some(&gap) = bound_suffixes.get(v)
                    && b[mid] < b[end] - 0.15
                    && b[mid] < 1.15
                {
                    let mut fused = u.to_vec();
                    fused.extend_from_slice(v);
                    let lp = (1.5 / denom).ln();
                    let bonus = (0.35 * gap).min(0.8);
                    self.vocab
                        .entry(fused)
                        .and_modify(|e| e.paradigm_adj = e.paradigm_adj.max(bonus))
                        .or_insert(LexEntry {
                            log_prob: lp,
                            paradigm_adj: bonus,
                        });
                } else if let Some(&gap) = bound_prefixes.get(u)
                    && b[mid] < b[a] - 0.15
                    && b[mid] < 1.15
                {
                    let mut fused = u.to_vec();
                    fused.extend_from_slice(v);
                    let lp = (1.5 / denom).ln();
                    let bonus = (0.35 * gap).min(0.8);
                    self.vocab
                        .entry(fused)
                        .and_modify(|e| e.paradigm_adj = e.paradigm_adj.max(bonus))
                        .or_insert(LexEntry {
                            log_prob: lp,
                            paradigm_adj: bonus,
                        });
                }
            }
        }
    }

    fn viterbi_decode_scored(&self, s: &[u32], b: &[f64]) -> Vec<(usize, usize)> {
        let n = s.len();
        if n == 0 {
            return Vec::new();
        }
        let mut dp = vec![f64::NEG_INFINITY; n + 1];
        let mut back = vec![0usize; n + 1];
        dp[0] = 0.0;

        let mut pen_pref = vec![0.0f64; n + 1];
        let mut char_pref = vec![0.0f64; n + 1];
        for k in 0..n {
            let clp = self
                .char_lp
                .get(s[k] as usize)
                .copied()
                .unwrap_or(self.oov_char_lp);
            char_pref[k + 1] = char_pref[k] + clp;
            if k > 0 {
                let excess = (b[k] - self.cfg.internal_tau).max(0.0);
                pen_pref[k] = pen_pref[k - 1] + excess;
            }
        }
        pen_pref[n] = pen_pref[n - 1];

        for i in 0..n {
            if !dp[i].is_finite() {
                continue;
            }
            if self.is_delim(s[i]) {
                let j = i + 1;
                let bnd_bonus = 0.5 * self.cfg.lambda_bnd * (b[i] + b[j]);
                let null_lp = char_pref[j] - char_pref[i];
                let lp = self
                    .vocab
                    .get(&s[i..j])
                    .map_or(null_lp, |e| (e.log_prob + e.paradigm_adj).max(null_lp));
                let cand = dp[i] + lp + bnd_bonus - self.eff_lambda_word;
                if cand > dp[j] {
                    dp[j] = cand;
                    back[j] = i;
                }
                continue;
            }

            if i > 0 && (self.is_joiner(s[i - 1]) || self.is_joiner(s[i])) {
                continue;
            }
            let left_cut_pen = if i > 0 && b[i] < 0.0 { 1.8 * b[i] } else { 0.0 };
            let max_j = (i + MAX_WORD_LEN).min(n);
            for j in (i + 1)..=max_j {
                if j > i + 1 && self.is_delim(s[j - 1]) {
                    break;
                }
                if j < n && (self.is_joiner(s[j - 1]) || self.is_joiner(s[j])) {
                    continue;
                }
                let w = &s[i..j];
                let int_pen = if j > i + 1 {
                    self.cfg.lambda_in * (pen_pref[j - 1] - pen_pref[i])
                } else {
                    0.0
                };
                let right_cut_pen = if j < n && b[j] < 0.0 { 1.8 * b[j] } else { 0.0 };
                let bnd_bonus =
                    0.5 * self.cfg.lambda_bnd * (b[i] + b[j]) + 0.5 * (left_cut_pen + right_cut_pen);
                let null_lp = char_pref[j] - char_pref[i];

                let mut span_lp = if let Some(entry) = self.vocab.get(w) {
                    (entry.log_prob + entry.paradigm_adj).max(null_lp)
                } else {
                    null_lp
                };
                if j - i == 1
                    && !self.is_delim(s[i])
                    && self
                        .standalone_1char
                        .get(s[i] as usize)
                        .copied()
                        .unwrap_or(0)
                        < 4
                {
                    span_lp -= 1.05;
                }
                let cand = dp[i] + span_lp + bnd_bonus - int_pen - self.eff_lambda_word;

                if cand > dp[j] {
                    dp[j] = cand;
                    back[j] = i;
                }
            }
        }

        let mut spans = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let prev = back[cur];
            spans.push((prev, cur));
            cur = prev;
        }
        spans.reverse();
        spans
    }

    /// Segments a pre-interned symbol slice inductively using the fitted model.
    pub fn segment_syms(&self, syms: &[u32]) -> Vec<(usize, usize)> {
        if syms.is_empty() {
            return Vec::new();
        }
        let (mut scores, _) = self.raw_sentence_scores(syms);
        self.finalize_sentence_scores(syms, &mut scores);
        self.viterbi_decode_scored(syms, &scores)
    }

    /// Segments an arbitrary UTF-8 chunk into byte ranges `(start, end)` that tile `text`.
    /// Intended for sub-splitting spaceless multi-character chunks during Phase-1 BPE counting.
    pub fn segment_chunk_bytes(&self, text: &str) -> Vec<(usize, usize)> {
        let mut syms = Vec::new();
        let mut offs = Vec::new();
        for (b, ch) in text.char_indices() {
            offs.push(b);
            syms.push(self.char_to_id.get(&ch).copied().unwrap_or(OOV_SYM));
        }
        offs.push(text.len());
        if syms.len() < 2 {
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![(0, text.len())]
            };
        }
        self.segment_syms(&syms)
            .into_iter()
            .map(|(a, b)| (offs[a], offs[b]))
            .collect()
    }

    /// Segments arbitrary text into byte spans `(start, end)` tiling `0..text.len()`,
    /// isolating whitespace runs and applying `UniBEG` to each non-whitespace run.
    pub fn segment_text_bytes(&self, text: &str) -> Vec<(usize, usize)> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut start = 0usize;
        let mut cur_ws: Option<bool> = None;
        for (i, ch) in text.char_indices() {
            let ws = ch.is_whitespace();
            match cur_ws {
                Some(prev) if prev != ws => {
                    if prev {
                        out.push((start, i));
                    } else {
                        for (sa, sb) in self.segment_chunk_bytes(&text[start..i]) {
                            out.push((start + sa, start + sb));
                        }
                    }
                    start = i;
                    cur_ws = Some(ws);
                }
                None => cur_ws = Some(ws),
                _ => {}
            }
        }
        if start < text.len() {
            if cur_ws == Some(true) {
                out.push((start, text.len()));
            } else {
                for (sa, sb) in self.segment_chunk_bytes(&text[start..]) {
                    out.push((start + sa, start + sb));
                }
            }
        }
        out
    }

    /// Segments an unseen text line (stripping whitespace if `strip_whitespace`) and returns
    /// character-index spans matching `intern_corpus`.
    pub fn segment_unseen(&self, text: &str, strip_whitespace: bool) -> Vec<(usize, usize)> {
        let mut syms = Vec::new();
        for ch in text.chars() {
            if strip_whitespace && ch.is_whitespace() {
                continue;
            }
            syms.push(self.char_to_id.get(&ch).copied().unwrap_or(OOV_SYM));
        }
        self.segment_syms(&syms)
    }
}

fn mean_std(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 1.0);
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = (vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n).max(1e-6);
    (mean, var.sqrt())
}

/// Simple branching-entropy threshold baseline: split wherever `entropy_only[i] > tau`.
pub fn segment_entropy_baseline(
    sentences: &[Vec<u32>],
    vocab_size: usize,
    tau: f64,
) -> Vec<Vec<(usize, usize)>> {
    let cfg = UniBegConfig {
        enable_harmony: false,
        ..UniBegConfig::default()
    };
    let model = UniBegModel::fit_from_sentences(sentences, vocab_size, &cfg);
    let mut all_h = Vec::new();
    let mut rows = Vec::with_capacity(sentences.len());
    for s in sentences {
        let (_, h) = model.raw_sentence_scores(s);
        if h.len() >= 2 {
            all_h.extend_from_slice(&h[1..h.len() - 1]);
        }
        rows.push(h);
    }
    let (hm, hs) = mean_std(&all_h);
    for row in &mut rows {
        let m = row.len();
        if m >= 2 {
            for x in &mut row[1..m - 1] {
                *x = (*x - hm) / hs;
            }
            row[0] = 3.0;
            row[m - 1] = 3.0;
        }
    }
    segment_by_threshold(sentences, &rows, tau)
}

/// Local peak/threshold segmentation directly on the combined `UniBEG` boundary field.
pub fn segment_field_only(
    sentences: &[Vec<u32>],
    vocab_size: usize,
    cfg: &UniBegConfig,
    tau: f64,
) -> Vec<Vec<(usize, usize)>> {
    let model = UniBegModel::fit_from_sentences(sentences, vocab_size, cfg);
    let rows: Vec<Vec<f64>> = sentences
        .iter()
        .map(|s| {
            let (mut r, _) = model.raw_sentence_scores(s);
            model.finalize_sentence_scores(s, &mut r);
            r
        })
        .collect();
    segment_by_threshold(sentences, &rows, tau)
}

fn segment_by_threshold(
    sentences: &[Vec<u32>],
    scores: &[Vec<f64>],
    tau: f64,
) -> Vec<Vec<(usize, usize)>> {
    sentences
        .iter()
        .enumerate()
        .map(|(si, s)| {
            let n = s.len();
            if n == 0 {
                return Vec::new();
            }
            let row = &scores[si];
            let mut spans = Vec::new();
            let mut start = 0;
            for i in 1..n {
                let is_peak = row[i] >= row[i - 1] && (i + 1 >= n || row[i] >= row[i + 1]);
                if row[i] > tau && (is_peak || row[i] > tau + 0.75) {
                    spans.push((start, i));
                    start = i;
                }
            }
            spans.push((start, n));
            spans
        })
        .collect()
}

/// Runs UniBEG + Kober-Paradigm + Iterated Viterbi-MDL segmentation.
/// Returns `(spans_per_sentence, harmony_active)`.
pub fn segment_unibeg(
    sentences: &[Vec<u32>],
    vocab_size: usize,
    cfg: &UniBegConfig,
) -> (Vec<Vec<(usize, usize)>>, bool) {
    let model = UniBegModel::fit_from_sentences(sentences, vocab_size, cfg);
    let spans = sentences.iter().map(|s| model.segment_syms(s)).collect();
    (spans, model.harmony_active())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pua_cipher_isomorphism_is_exact() {
        let raw = vec![
            "tokiponaliponatoki".to_string(),
            "miwiletokiepona".to_string(),
            "onaliwiletokipona".to_string(),
            "tokiponaepali".to_string(),
        ];
        let pua: Vec<String> = raw
            .iter()
            .map(|s| {
                s.chars()
                    .map(|c| char::from_u32(0xE000 + (c as u32) * 7 % 500).unwrap())
                    .collect()
            })
            .collect();

        let (s1, _, v1) = intern_corpus(&raw, true);
        let (s2, _, v2) = intern_corpus(&pua, true);
        assert_eq!(s1, s2);
        assert_eq!(v1, v2);

        let cfg = UniBegConfig::default();
        let (out1, h1) = segment_unibeg(&s1, v1, &cfg);
        let (out2, h2) = segment_unibeg(&s2, v2, &cfg);
        assert_eq!(h1, h2);
        assert_eq!(out1, out2);
    }

    #[test]
    fn inductive_chunk_bytes_tile_input() {
        let corpus = vec![
            "これには賛成できない".to_string(),
            "これには反対する".to_string(),
            "住民は反対した".to_string(),
        ];
        let model = UniBegModel::fit(&corpus, true, &UniBegConfig::default());
        let sample = "住民は賛成した";
        let spans = model.segment_chunk_bytes(sample);
        assert_eq!(spans.first().unwrap().0, 0);
        assert_eq!(spans.last().unwrap().1, sample.len());
        let rebuilt: String = spans.iter().map(|&(a, b)| &sample[a..b]).collect();
        assert_eq!(rebuilt, sample);
    }
}
