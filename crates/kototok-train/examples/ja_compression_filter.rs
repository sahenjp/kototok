//! Exact-overlap filter for Japanese compression training corpora.
//!
//! Rows in blocklist files are split on LF only and are never printed.
//! A corpus line is dropped when it contains any non-empty blocklist row as an
//! exact byte substring. Matches are never printed; only aggregate counts are
//! reported, so evaluation text cannot leak into training logs.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use rustc_hash::FxHashMap;

#[derive(Default)]
struct Node {
    next: FxHashMap<u8, u32>,
    fail: u32,
    out: bool,
}

struct Automaton {
    nodes: Vec<Node>,
}

impl Automaton {
    fn new() -> Self {
        Self {
            nodes: vec![Node::default()],
        }
    }

    fn insert(&mut self, pat: &[u8]) {
        if pat.is_empty() {
            return;
        }
        let mut node = 0u32;
        for &byte in pat {
            let next = if let Some(&next) = self.nodes[node as usize].next.get(&byte) {
                next
            } else {
                let id = self.nodes.len() as u32;
                self.nodes.push(Node::default());
                self.nodes[node as usize].next.insert(byte, id);
                id
            };
            node = next;
        }
        self.nodes[node as usize].out = true;
    }

    fn build(&mut self) {
        let mut queue = VecDeque::new();
        for &child in self.nodes[0].next.values() {
            queue.push_back(child);
        }
        while let Some(node) = queue.pop_front() {
            let fail = self.nodes[node as usize].fail;
            let fail_out = self.nodes[fail as usize].out;
            if fail_out {
                self.nodes[node as usize].out = true;
            }
            let edges: Vec<(u8, u32)> = self.nodes[node as usize]
                .next
                .iter()
                .map(|(&b, &c)| (b, c))
                .collect();
            for (byte, child) in edges {
                let mut f = self.nodes[node as usize].fail;
                loop {
                    if let Some(&trans) = self.nodes[f as usize].next.get(&byte)
                        && trans != child
                    {
                        self.nodes[child as usize].fail = trans;
                        break;
                    }
                    if f == 0 {
                        self.nodes[child as usize].fail = 0;
                        break;
                    }
                    f = self.nodes[f as usize].fail;
                }
                queue.push_back(child);
            }
        }
    }

    fn contains_match(&self, text: &[u8]) -> bool {
        let mut node = 0u32;
        for &byte in text {
            loop {
                if let Some(&next) = self.nodes[node as usize].next.get(&byte) {
                    node = next;
                    break;
                }
                if node == 0 {
                    break;
                }
                node = self.nodes[node as usize].fail;
            }
            if self.nodes[node as usize].out {
                return true;
            }
        }
        false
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

#[derive(Debug, Default)]
struct FilterStats {
    block_rows: usize,
    nonempty_block_rows: usize,
    empty_block_rows: usize,
    duplicate_block_rows: usize,
    automaton_nodes: usize,
    lines_in: usize,
    lines_out: usize,
    lines_dropped: usize,
    bytes_in: usize,
    bytes_out: usize,
    bytes_dropped: usize,
}

fn canonical_or_absolute(path: &Path) -> std::io::Result<PathBuf> {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return Ok(canonical);
    }
    let absolute = std::path::absolute(path)?;
    let Some(parent) = absolute.parent() else {
        return Ok(absolute);
    };
    let Some(file_name) = absolute.file_name() else {
        return Ok(absolute);
    };
    if let Ok(canonical_parent) = std::fs::canonicalize(parent) {
        Ok(canonical_parent.join(file_name))
    } else {
        Ok(absolute)
    }
}

fn ensure_distinct_input_output(
    input: &Path,
    output: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    if canonical_or_absolute(input)? == canonical_or_absolute(output)? {
        return Err("input and output must be different files; refusing to truncate input".into());
    }
    Ok(())
}

fn filter_file(
    input: &Path,
    output: &Path,
    blocklists: &[PathBuf],
) -> Result<FilterStats, Box<dyn std::error::Error>> {
    ensure_distinct_input_output(input, output)?;

    let mut automaton = Automaton::new();
    let mut stats = FilterStats::default();
    let mut seen = std::collections::HashSet::new();
    for path in blocklists {
        let mut bytes = Vec::new();
        File::open(path)?.read_to_end(&mut bytes)?;
        let text = String::from_utf8(bytes)?;
        for row in split_lf_rows(&text) {
            stats.block_rows += 1;
            if row.is_empty() {
                stats.empty_block_rows += 1;
                continue;
            }
            if !seen.insert(row.as_bytes().to_vec()) {
                stats.duplicate_block_rows += 1;
                continue;
            }
            stats.nonempty_block_rows += 1;
            automaton.insert(row.as_bytes());
        }
    }
    automaton.build();
    stats.automaton_nodes = automaton.nodes.len();

    let mut reader = BufReader::with_capacity(1 << 20, File::open(input)?);
    let mut writer = BufWriter::with_capacity(1 << 20, File::create(output)?);
    let mut line = Vec::with_capacity(4096);
    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line)?;
        if n == 0 {
            break;
        }
        stats.lines_in += 1;
        stats.bytes_in += n;
        let scan_len = n - usize::from(line.last() == Some(&b'\n'));
        if automaton.contains_match(&line[..scan_len]) {
            stats.lines_dropped += 1;
            stats.bytes_dropped += n;
        } else {
            writer.write_all(&line)?;
            stats.lines_out += 1;
            stats.bytes_out += n;
        }
    }
    writer.flush()?;

    if stats.lines_in != stats.lines_out + stats.lines_dropped
        || stats.bytes_in != stats.bytes_out + stats.bytes_dropped
    {
        return Err("filter conservation check failed; output may be incomplete".into());
    }
    Ok(stats)
}

fn usage() -> ! {
    eprintln!(
        "usage: ja_compression_filter --input IN --output OUT --blocklist PATH [--blocklist PATH ...]"
    );
    std::process::exit(2)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut blocklists = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--input" => input = args.next().map(PathBuf::from),
            "--output" => output = args.next().map(PathBuf::from),
            "--blocklist" => blocklists.push(
                args.next()
                    .map(PathBuf::from)
                    .ok_or("missing --blocklist value")?,
            ),
            _ => usage(),
        }
    }
    let (Some(input), Some(output)) = (input, output) else {
        usage()
    };
    if blocklists.is_empty() {
        usage();
    }

    let stats = filter_file(&input, &output, &blocklists)?;
    println!("input: {}", input.display());
    println!("output: {}", output.display());
    println!("blocklist_files: {}", blocklists.len());
    println!("blocklist_rows_total_no_dedup: {}", stats.block_rows);
    println!(
        "blocklist_rows_nonempty_unique: {}",
        stats.nonempty_block_rows
    );
    println!("blocklist_rows_empty: {}", stats.empty_block_rows);
    println!("blocklist_rows_duplicate: {}", stats.duplicate_block_rows);
    println!("automaton_nodes: {}", stats.automaton_nodes);
    println!("lines_in: {}", stats.lines_in);
    println!("lines_out: {}", stats.lines_out);
    println!("lines_dropped_exact_overlap: {}", stats.lines_dropped);
    println!("bytes_in_exact: {}", stats.bytes_in);
    println!("bytes_out_exact: {}", stats.bytes_out);
    println!("bytes_dropped_exact: {}", stats.bytes_dropped);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);

    fn temp_path(name: &str) -> PathBuf {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ja_compression_filter_test_{}_{}_{}",
            std::process::id(),
            id,
            name
        ))
    }

    #[test]
    fn split_lf_rows_preserves_empty_middle_rows_cr_and_space() {
        let rows = split_lf_rows(" first \n\nsecond\r\nlast");
        assert_eq!(rows, vec![" first ", "", "second\r", "last"]);
    }

    #[test]
    fn split_lf_rows_empty_file_has_no_rows() {
        assert!(split_lf_rows("").is_empty());
        assert_eq!(split_lf_rows("\n"), vec![""]);
    }

    #[test]
    fn automaton_matches_suffix_and_duplicate_patterns() {
        let mut automaton = Automaton::new();
        automaton.insert(b"he");
        automaton.insert(b"he");
        automaton.insert(b"the");
        automaton.build();
        assert!(automaton.contains_match(b"the"));
        assert!(automaton.contains_match(b"heat"));
        assert!(!automaton.contains_match(b"at"));
    }

    #[test]
    fn filter_file_drops_exact_overlap_without_rewriting_survivors() {
        let input = temp_path("input.txt");
        let output = temp_path("output.txt");
        let blocklist = temp_path("blocklist.txt");
        std::fs::write(&input, "alpha\n\n beta \nlast-no-newline").unwrap();
        std::fs::write(&blocklist, "alpha\nalpha\nmissing\r\n\n").unwrap();

        let stats = filter_file(&input, &output, &[blocklist.clone()]).unwrap();
        assert_eq!(
            std::fs::read(&output).unwrap(),
            b"\n beta \nlast-no-newline"
        );
        assert_eq!(stats.lines_in, 4);
        assert_eq!(stats.lines_out, 3);
        assert_eq!(stats.lines_dropped, 1);
        assert_eq!(stats.block_rows, 4);
        assert_eq!(stats.nonempty_block_rows, 2);
        assert_eq!(stats.duplicate_block_rows, 1);
        assert_eq!(stats.empty_block_rows, 1);

        std::fs::remove_file(input).ok();
        std::fs::remove_file(output).ok();
        std::fs::remove_file(blocklist).ok();
    }

    #[test]
    fn filter_file_rejects_same_input_output_without_truncating() {
        let input = temp_path("same.txt");
        let blocklist = temp_path("same-blocklist.txt");
        std::fs::write(&input, "keep me\n").unwrap();
        std::fs::write(&blocklist, "absent\n").unwrap();

        let err = filter_file(&input, &input, &[blocklist.clone()]).unwrap_err();
        assert!(err.to_string().contains("refusing to truncate input"));
        assert_eq!(std::fs::read(&input).unwrap(), b"keep me\n");

        std::fs::remove_file(input).ok();
        std::fs::remove_file(blocklist).ok();
    }
}
