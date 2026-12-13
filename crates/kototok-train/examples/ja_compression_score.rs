//! Reproducible Japanese compression scorer for kototok models.
//!
//! Uses the native model loader and the exact minimum-token DP encoder:
//! `Model::load_auto` -> `Tokenizer::from_model` -> `encode_dp`/`decode`.
//! JGLUE rows are split on LF only: no trimming and no deduplication. Only
//! the LF delimiter is removed; any other bytes, including CR, stay intact.
//! Optional prose is one separate document, including all line endings.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use kototok_core::{Model, Tokenizer};
use rayon::prelude::*;

#[derive(Default)]
struct Totals {
    rows: usize,
    chars: usize,
    ids: usize,
    roundtrip_failures: usize,
    encode_errors: usize,
    max_row_chars: usize,
    max_row_ids: usize,
}

impl Totals {
    fn add_assign(&mut self, other: &Totals) {
        self.rows += other.rows;
        self.chars += other.chars;
        self.ids += other.ids;
        self.roundtrip_failures += other.roundtrip_failures;
        self.encode_errors += other.encode_errors;
        self.max_row_chars = self.max_row_chars.max(other.max_row_chars);
        self.max_row_ids = self.max_row_ids.max(other.max_row_ids);
    }
}

fn split_lf_rows(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut rows: Vec<&str> = text.split('\n').collect();
    if text.ends_with('\n') {
        rows.pop();
    }
    rows
}

fn score_rows(tok: &Tokenizer, rows: &[&str]) -> Totals {
    rows.par_iter()
        .map(|row| {
            let mut t = Totals {
                rows: 1,
                chars: row.chars().count(),
                ..Totals::default()
            };
            t.max_row_chars = t.chars;
            match tok.encode_dp(row) {
                Ok(ids) => {
                    t.ids = ids.len();
                    t.max_row_ids = ids.len();
                    match tok.decode(&ids) {
                        Ok(decoded) if decoded == *row => {}
                        _ => t.roundtrip_failures = 1,
                    }
                }
                Err(_) => t.encode_errors = 1,
            }
            t
        })
        .reduce(Totals::default, |mut a, b| {
            a.add_assign(&b);
            a
        })
}

fn score_inputs(
    tok: &Tokenizer,
    jnli: &str,
    jsts: &str,
    prose: Option<&str>,
) -> Result<Vec<(&'static str, Totals)>, String> {
    let jnli = score_rows(tok, &split_lf_rows(jnli));
    let jsts = score_rows(tok, &split_lf_rows(jsts));
    let mut combined = Totals::default();
    combined.add_assign(&jnli);
    combined.add_assign(&jsts);
    let mut scores = vec![("jnli", jnli), ("jsts", jsts), ("combined", combined)];
    if let Some(document) = prose {
        scores.push(("prose_single_document", score_rows(tok, &[document])));
    }
    for (label, totals) in &scores {
        validate_totals(label, totals)?;
    }
    Ok(scores)
}

fn validate_totals(label: &str, t: &Totals) -> Result<(), String> {
    if t.rows == 0 || t.chars == 0 {
        return Err(format!("{label}: empty evaluation data"));
    }
    if t.encode_errors != 0 {
        return Err(format!("{label}: {} encode errors", t.encode_errors));
    }
    if t.roundtrip_failures != 0 {
        return Err(format!(
            "{label}: {} non-lossless rows",
            t.roundtrip_failures
        ));
    }
    if t.ids == 0 {
        return Err(format!("{label}: zero token IDs"));
    }
    Ok(())
}

fn print_totals(label: &str, t: &Totals) {
    println!(
        "{label}: rows={} chars={} ids={} chars_per_token={:.6} roundtrip_failures={} encode_errors={} max_row_chars={} max_row_ids={}",
        t.rows,
        t.chars,
        t.ids,
        t.chars as f64 / t.ids as f64,
        t.roundtrip_failures,
        t.encode_errors,
        t.max_row_chars,
        t.max_row_ids
    );
}

fn default_jglue_file(file_name: &str) -> PathBuf {
    let base = std::env::var_os("JGLUE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("eval/ja_compression/data/jglue"));
    base.join(file_name)
}

fn usage() -> ! {
    eprintln!(
        "usage: ja_compression_score --model MODEL [--jnli PATH] [--jsts PATH] [--prose PATH]\n\
         defaults: files jnli_valid.txt and jsts_valid.txt under JGLUE_DIR,\n\
         or eval/ja_compression/data/jglue when JGLUE_DIR is unset"
    );
    std::process::exit(2)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build_global()
        .ok();
    let mut model_path: Option<PathBuf> = None;
    let mut jnli = default_jglue_file("jnli_valid.txt");
    let mut jsts = default_jglue_file("jsts_valid.txt");
    let mut prose = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model_path = args.next().map(PathBuf::from),
            "--jnli" => {
                jnli = args
                    .next()
                    .map(PathBuf::from)
                    .ok_or("missing --jnli value")?
            }
            "--jsts" => {
                jsts = args
                    .next()
                    .map(PathBuf::from)
                    .ok_or("missing --jsts value")?
            }
            "--prose" => prose = Some(PathBuf::from(args.next().ok_or("missing --prose value")?)),
            _ => usage(),
        }
    }
    let Some(model_path) = model_path else {
        usage()
    };

    let started = Instant::now();
    let model = Model::load_auto(&model_path)?;
    let audit = model.audit_utf8_validity();
    let tok = Tokenizer::from_model(model)?;
    eprintln!(
        "loaded {} in {:.3}s",
        model_path.display(),
        started.elapsed().as_secs_f64()
    );

    let prose = prose.map(fs::read_to_string).transpose()?;
    let scores = score_inputs(
        &tok,
        &fs::read_to_string(jnli)?,
        &fs::read_to_string(jsts)?,
        prose.as_deref(),
    )?;

    println!("model: {}", model_path.display());
    println!("active_vocab: {}", audit.alive_vocab_size);
    println!("total_internal_tokens: {}", audit.total_internal_tokens);
    println!(
        "invalid_utf8_learned_tokens: {}",
        audit.invalid_utf8_learned_tokens
    );
    println!("pruned_tokens: {}", audit.pruned_tokens);
    for (label, totals) in scores {
        print_totals(label, &totals);
    }

    println!("elapsed_secs: {:.3}", started.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_totals() -> Totals {
        Totals {
            rows: 2,
            chars: 10,
            ids: 4,
            roundtrip_failures: 0,
            encode_errors: 0,
            max_row_chars: 6,
            max_row_ids: 3,
        }
    }

    #[test]
    fn split_lf_rows_does_not_trim_and_preserves_empty_middle_rows() {
        let rows = split_lf_rows(" first \n\nsecond\r\nlast\n");
        assert_eq!(rows, vec![" first ", "", "second\r", "last"]);
    }

    #[test]
    fn split_lf_rows_empty_file_has_no_rows() {
        assert!(split_lf_rows("").is_empty());
        assert_eq!(split_lf_rows("\n"), vec![""]);
    }

    #[test]
    fn prose_preserves_line_endings_and_stays_out_of_combined() {
        let model = Model::from_tiktoken_str("YQ== 0\n").unwrap();
        let tok = Tokenizer::from_model(model).unwrap();
        let document = "日\r\n\n本\n";
        let scores = score_inputs(&tok, "a\n", "aa\n", Some(document)).unwrap();
        assert_eq!(scores.len(), 4);
        let (label, combined) = &scores[2];
        assert_eq!(*label, "combined");
        assert_eq!((combined.rows, combined.chars, combined.ids), (2, 3, 3));
        let (label, prose) = &scores[3];
        assert_eq!(*label, "prose_single_document");
        assert_eq!((prose.rows, prose.chars, prose.ids), (1, 6, document.len()));
        assert_eq!(score_inputs(&tok, "a", "a", None).unwrap().len(), 3);
        assert!(score_inputs(&tok, "a", "a", Some("")).is_err());
    }

    #[test]
    fn validate_totals_rejects_zero_ids() {
        let totals = Totals {
            ids: 0,
            ..valid_totals()
        };
        assert!(validate_totals("invalid", &totals).is_err());
    }

    #[test]
    fn validate_totals_accepts_lossless_nonempty_data() {
        assert!(validate_totals("valid", &valid_totals()).is_ok());
    }

    #[test]
    fn validate_totals_rejects_empty_data() {
        let empty = Totals::default();
        assert!(
            validate_totals("empty", &empty)
                .unwrap_err()
                .contains("empty evaluation data")
        );
        let only_empty_rows = Totals {
            rows: 2,
            ..Totals::default()
        };
        assert!(
            validate_totals("empty", &only_empty_rows)
                .unwrap_err()
                .contains("empty evaluation data")
        );
    }

    #[test]
    fn validate_totals_rejects_encode_errors() {
        let mut totals = valid_totals();
        totals.encode_errors = 1;
        assert!(
            validate_totals("errors", &totals)
                .unwrap_err()
                .contains("encode errors")
        );
    }

    #[test]
    fn validate_totals_rejects_non_lossless_rows() {
        let mut totals = valid_totals();
        totals.roundtrip_failures = 1;
        assert!(
            validate_totals("lossy", &totals)
                .unwrap_err()
                .contains("non-lossless")
        );
    }
}
