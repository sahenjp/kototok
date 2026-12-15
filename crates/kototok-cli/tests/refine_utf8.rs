use std::{env, fs, path::PathBuf, process::Command};

struct TestDir(PathBuf);

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn refine_skips_entire_fallback_chain_but_keeps_valid_grafts() {
    let path = env::temp_dir().join(format!("kototok-refine-utf8-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let dir = TestDir(path);
    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_kototok"))
            .current_dir(&dir.0)
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "{args:?}: {output:?}");
        String::from_utf8(output.stdout).unwrap()
    };
    fs::write(dir.0.join("corpus.txt"), "日本語\n".repeat(16)).unwrap();
    run(&[
        "train",
        "--input",
        "corpus.txt",
        "--output",
        "base.ktok2",
        "--vocab-size",
        "320",
        "--threads",
        "1",
    ]);

    // Even the valid prefix xy must not be grafted before discovering the fallback bytes.
    let text = "xy🦀 ab";
    let gold = serde_json::json!({"text": text, "byte_spans": [[0, 6], [7, 9]]});
    fs::write(dir.0.join("gold.jsonl"), format!("{gold}\n")).unwrap();
    let report = run(&[
        "refine",
        "--model",
        "base.ktok2",
        "--gold",
        "gold.jsonl",
        "--output",
        "out.ktok2",
        "--min-graft-freq",
        "1",
    ]);
    let audit: serde_json::Value =
        serde_json::from_str(&run(&["inspect", "--model", "out.ktok2", "--json"])).unwrap();
    assert_eq!(audit["invalid_utf8_learned_tokens"], 0);
    assert!(report.contains("0 prunes + 1 grafts"), "{report}");
    let encode = |s: &str| run(&["encode", "--model", "out.ktok2", "--text", s]);
    assert_eq!(encode("ab").split_whitespace().count(), 1);
    assert_eq!(encode("xy").split_whitespace().count(), 2);
    let ids = encode(text)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(",");
    let decoded = run(&["decode", "--model", "out.ktok2", "--ids", &ids]);
    assert_eq!(decoded.trim_end_matches('\n'), text);
}
