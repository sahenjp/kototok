//! Benchmark `UniBEG` vs Branching-Entropy Baseline on space-stripped UD continua.
//!
//! Usage:
//!   cargo run --release -p kototok-train --example continua_eval -- \
//!     eval/artifacts/.fetch_cache/ud/ud_gold.jsonl [--inductive tb=path]...

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::time::Instant;

use kototok_train::unibeg::{
    UniBegConfig, UniBegModel, intern_corpus, segment_entropy_baseline, segment_field_only,
    segment_unibeg,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct GoldRow {
    text: String,
    byte_spans: Vec<[usize; 2]>,
    #[serde(default)]
    treebank: Option<String>,
}

fn strip_whitespace_spans(row: &GoldRow) -> (String, Vec<(usize, usize)>) {
    let mut old_to_new: HashMap<usize, usize> = HashMap::new();
    old_to_new.insert(0, 0);
    let mut clean = String::new();
    let mut old_b = 0usize;
    let mut new_b = 0usize;
    for ch in row.text.chars() {
        let clen = ch.len_utf8();
        if !ch.is_whitespace() {
            clean.push(ch);
            new_b += clen;
        }
        old_b += clen;
        old_to_new.insert(old_b, new_b);
    }
    let mut spans = Vec::new();
    for &[a, b] in &row.byte_spans {
        let na = old_to_new[&a];
        let nb = old_to_new[&b];
        if nb > na {
            spans.push((na, nb));
        }
    }
    (clean, spans)
}

fn score_spans(
    gold_rows: &[Vec<(usize, usize)>],
    pred_char_spans: &[Vec<(usize, usize)>],
    byte_offsets: &[Vec<usize>],
) -> (f64, f64, f64, f64) {
    let mut b_tp = 0usize;
    let mut b_pred = 0usize;
    let mut b_gold = 0usize;
    let mut w_tp = 0usize;
    let mut w_pred = 0usize;
    let mut w_gold = 0usize;

    for (si, g_spans) in gold_rows.iter().enumerate() {
        let offs = &byte_offsets[si];
        let max_b = *offs.last().unwrap_or(&0);
        let p_spans: Vec<(usize, usize)> = pred_char_spans[si]
            .iter()
            .map(|&(a, b)| (offs[a], offs[b]))
            .collect();

        let pb: HashSet<usize> = p_spans
            .iter()
            .map(|&(_, b)| b)
            .filter(|&b| b > 0 && b < max_b)
            .collect();
        let gb: HashSet<usize> = g_spans
            .iter()
            .map(|&(_, b)| b)
            .filter(|&b| b > 0 && b < max_b)
            .collect();

        b_tp += pb.intersection(&gb).count();
        b_pred += pb.len();
        b_gold += gb.len();

        let ps: HashSet<(usize, usize)> = p_spans.into_iter().collect();
        let gs: HashSet<(usize, usize)> = g_spans.iter().copied().collect();
        w_tp += ps.intersection(&gs).count();
        w_pred += ps.len();
        w_gold += gs.len();
    }

    let bp = if b_pred > 0 { b_tp as f64 / b_pred as f64 } else { 0.0 };
    let br = if b_gold > 0 { b_tp as f64 / b_gold as f64 } else { 0.0 };
    let bf1 = if bp + br > 0.0 { 2.0 * bp * br / (bp + br) } else { 0.0 };

    let wp = if w_pred > 0 { w_tp as f64 / w_pred as f64 } else { 0.0 };
    let wr = if w_gold > 0 { w_tp as f64 / w_gold as f64 } else { 0.0 };
    let wf1 = if wp + wr > 0.0 { 2.0 * wp * wr / (wp + wr) } else { 0.0 };

    (bf1 * 100.0, bp * 100.0, br * 100.0, wf1 * 100.0)
}

fn load_inductive_lines(path: &str, max_bytes: usize) -> Vec<String> {
    let raw = fs::read(path).expect("read inductive train file");
    let text = String::from_utf8_lossy(&raw);
    let mut lines = Vec::new();
    let mut acc = 0usize;
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        acc += t.len();
        lines.push(t.to_string());
        if acc >= max_bytes {
            break;
        }
    }
    lines
}

fn main() {
    let mut args = env::args().skip(1);
    let path = args
        .next()
        .unwrap_or_else(|| "eval/artifacts/.fetch_cache/ud/ud_gold.jsonl".to_string());

    let mut verbose = false;
    let mut inductive: HashMap<String, String> = HashMap::new();
    while let Some(arg) = args.next() {
        if arg == "--verbose" {
            verbose = true;
        } else if arg == "--inductive" {
            if let Some(spec) = args.next()
                && let Some((tb, fpath)) = spec.split_once('=')
            {
                inductive.insert(tb.to_string(), fpath.to_string());
            }
        }
    }

    let file = File::open(&path).expect("open gold jsonl");
    let reader = BufReader::new(file);

    let mut groups: BTreeMap<String, (Vec<String>, Vec<Vec<(usize, usize)>>)> = BTreeMap::new();
    for line in reader.lines() {
        let line = line.expect("read line");
        if line.trim().is_empty() {
            continue;
        }
        let row: GoldRow = serde_json::from_str(&line).expect("parse gold row");
        let tb = row.treebank.clone().unwrap_or_else(|| "default".to_string());
        let (clean, spans) = strip_whitespace_spans(&row);
        if clean.is_empty() {
            continue;
        }
        let entry = groups.entry(tb).or_default();
        entry.0.push(clean);
        entry.1.push(spans);
    }

    let cfg = UniBegConfig::default();

    if !inductive.is_empty() {
        println!("\n=== INDUCTIVE OOD EVALUATION (Train on external slice -> Test on unseen UD) ===");
        println!(
            "{:<14} {:>5} | {:>14} | {:>14} {:>13} | {:>4} {:>7}",
            "Corpus", "Rows", "Transductive", "Inductive", "(BP/BR)", "H+", "MiB/s"
        );
        println!("{}", "-".repeat(86));
        for (tb, train_path) in &inductive {
            let Some((texts, gold_spans)) = groups.get(tb) else {
                continue;
            };
            let total_bytes: usize = texts.iter().map(|t| t.len()).sum();
            let (sents, offs, vocab_size) = intern_corpus(texts, true);
            let (trans_spans, _) = segment_unibeg(&sents, vocab_size, &cfg);
            let (tr_b, _, _, tr_w) = score_spans(gold_spans, &trans_spans, &offs);

            let train_lines = load_inductive_lines(train_path, 2 * 1024 * 1024);
            let model = UniBegModel::fit(&train_lines, true, &cfg);
            let t0 = Instant::now();
            let ind_spans: Vec<_> = texts
                .iter()
                .map(|t| model.segment_unseen(t, true))
                .collect();
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            let (in_b, in_bp, in_br, in_w) = score_spans(gold_spans, &ind_spans, &offs);
            let mib_s = (total_bytes as f64 / (1024.0 * 1024.0)) / dt;
            println!(
                "{:<14} {:>5} | {:>6.2}% / {:>5.2}% | {:>6.2}% / {:>5.2}% ({:>4.1}/{:>4.1}) | {:>4} {:>7.2}",
                tb,
                texts.len(),
                tr_b,
                tr_w,
                in_b,
                in_w,
                in_bp,
                in_br,
                if model.harmony_active() { "H+" } else { "-" },
                mib_s
            );
        }
        return;
    }

    println!(
        "{:<14} {:>5} | {:>14} | {:>14} | {:>14} {:>13} | {:>4} {:>7}",
        "Corpus", "Rows", "BE-Base BF1/WF1", "FieldPeak BF1/W", "UniBEG BF1/WF1", "(BP/BR)", "H+", "MiB/s"
    );
    println!("{}", "-".repeat(104));

    let mut sum_base_b = 0.0;
    let mut sum_base_w = 0.0;
    let mut sum_fld_b = 0.0;
    let mut sum_fld_w = 0.0;
    let mut sum_uni_b = 0.0;
    let mut sum_uni_w = 0.0;
    let mut count = 0usize;

    for (tb, (texts, gold_spans)) in &groups {
        let total_bytes: usize = texts.iter().map(|t| t.len()).sum();
        let (sents, offs, vocab_size) = intern_corpus(texts, true);

        let base_spans = segment_entropy_baseline(&sents, vocab_size, 0.35);
        let (base_bf1, _, _, base_wf1) = score_spans(gold_spans, &base_spans, &offs);

        let fld_spans = segment_field_only(&sents, vocab_size, &cfg, 0.55);
        let (fld_bf1, _, _, fld_wf1) = score_spans(gold_spans, &fld_spans, &offs);

        let t0 = Instant::now();
        let (uni_spans, harmony) = segment_unibeg(&sents, vocab_size, &cfg);
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let (uni_bf1, uni_bp, uni_br, uni_wf1) = score_spans(gold_spans, &uni_spans, &offs);

        // Verify exact PUA cipher isomorphism with a guaranteed bijection.
        let mut pua_map: HashMap<char, char> = HashMap::new();
        for t in texts {
            for c in t.chars() {
                if !pua_map.contains_key(&c) {
                    let idx = pua_map.len() as u32;
                    let code = if idx < 6400 {
                        0xE000 + idx
                    } else {
                        0xF0000 + (idx - 6400)
                    };
                    pua_map.insert(c, char::from_u32(code).unwrap());
                }
            }
        }
        let pua_texts: Vec<String> = texts
            .iter()
            .map(|t| t.chars().map(|c| pua_map[&c]).collect())
            .collect();
        let (pua_sents, _, pua_v) = intern_corpus(&pua_texts, true);
        assert_eq!(sents, pua_sents, "PUA interning collision in {tb}");
        let (pua_spans, _) = segment_unibeg(&pua_sents, pua_v, &cfg);
        assert_eq!(uni_spans, pua_spans, "PUA cipher mismatch in {tb}");

        let mib_s = (total_bytes as f64 / (1024.0 * 1024.0)) / dt;
        println!(
            "{:<14} {:>5} | {:>6.2}% / {:>5.2}% | {:>6.2}% / {:>5.2}% | {:>6.2}% / {:>5.2}% ({:>4.1}/{:>4.1}) | {:>4} {:>7.2}",
            tb,
            texts.len(),
            base_bf1,
            base_wf1,
            fld_bf1,
            fld_wf1,
            uni_bf1,
            uni_wf1,
            uni_bp,
            uni_br,
            if harmony { "H+" } else { "-" },
            mib_s
        );
        if verbose {
            let g0: Vec<&str> = gold_spans[0]
                .iter()
                .take(12)
                .map(|&(a, b)| &texts[0][a..b])
                .collect();
            let p0: Vec<&str> = uni_spans[0]
                .iter()
                .take(12)
                .map(|&(a, b)| &texts[0][offs[0][a]..offs[0][b]])
                .collect();
            eprintln!("  [{tb}] GOLD: {g0:?}\n  [{tb}] PRED: {p0:?}");
        }

        sum_base_b += base_bf1;
        sum_base_w += base_wf1;
        sum_fld_b += fld_bf1;
        sum_fld_w += fld_wf1;
        sum_uni_b += uni_bf1;
        sum_uni_w += uni_wf1;
        count += 1;
    }

    if count > 0 {
        println!("{}", "-".repeat(104));
        println!(
            "{:<14} {:>5} | {:>6.2}% / {:>5.2}% | {:>6.2}% / {:>5.2}% | {:>6.2}% / {:>5.2}% | 100% PUA iso verified",
            "MEAN",
            "",
            sum_base_b / count as f64,
            sum_base_w / count as f64,
            sum_fld_b / count as f64,
            sum_fld_w / count as f64,
            sum_uni_b / count as f64,
            sum_uni_w / count as f64,
        );
    }
}
