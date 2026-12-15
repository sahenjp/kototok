use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const TEXT: &str = "新しいトークナイザーの設計を調べる。hello world 123";

struct TestDir(PathBuf);

impl TestDir {
    fn new(label: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::SeqCst);
        let path = env::temp_dir().join(format!(
            "kototok-cli-formats-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_kototok(args: Vec<String>) -> Output {
    let output = Command::new(env!("CARGO_BIN_EXE_kototok"))
        .args(&args)
        .output()
        .expect("spawn kototok");
    assert!(
        output.status.success(),
        "kototok {:?} failed\nstdout:\n{}\nstderr:\n{}",
        args,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn stdout(output: Output) -> String {
    String::from_utf8(output.stdout).unwrap()
}

fn path_string(path: &Path) -> String {
    path.to_str().unwrap().to_owned()
}

fn write_corpus(dir: &TestDir) -> PathBuf {
    let path = dir.path().join("corpus.txt");
    let mut corpus = String::new();
    for _ in 0..16 {
        corpus.push_str(TEXT);
        corpus.push('\n');
        corpus.push_str("トークナイザーは日本語とASCIIを分けて学習する。hello world\n");
    }
    fs::write(&path, corpus).unwrap();
    path
}

fn train_model(dir: &TestDir, output: &Path, format: Option<&str>) {
    let corpus = write_corpus(dir);
    let mut args = vec![
        "train".to_owned(),
        "--input".to_owned(),
        path_string(&corpus),
        "--output".to_owned(),
        path_string(output),
        "--vocab-size".to_owned(),
        "320".to_owned(),
        "--threads".to_owned(),
        "1".to_owned(),
    ];
    if let Some(format) = format {
        args.push("--format".to_owned());
        args.push(format.to_owned());
    }
    run_kototok(args);
}

fn encode_text(model: &Path) -> Vec<String> {
    let output = run_kototok(vec![
        "encode".to_owned(),
        "--model".to_owned(),
        path_string(model),
        "--text".to_owned(),
        TEXT.to_owned(),
    ]);
    let ids = stdout(output);
    let ids: Vec<String> = ids.split_whitespace().map(str::to_owned).collect();
    assert!(!ids.is_empty(), "{} produced no token ids", model.display());
    ids
}

fn assert_roundtrip_and_inspect(model: &Path, expected_format: &str) {
    let ids = encode_text(model);
    let decoded = run_kototok(vec![
        "decode".to_owned(),
        "--model".to_owned(),
        path_string(model),
        "--ids".to_owned(),
        ids.join(","),
    ]);
    assert_eq!(stdout(decoded).trim_end_matches('\n'), TEXT);

    let inspect = run_kototok(vec![
        "inspect".to_owned(),
        "--model".to_owned(),
        path_string(model),
    ]);
    let inspect = stdout(inspect);
    let expected_line = format!("format: {expected_format}");
    assert!(
        inspect.lines().any(|line| line.trim() == expected_line),
        "human inspect output lacks `{expected_line}`:\n{inspect}"
    );

    let inspect_json = run_kototok(vec![
        "inspect".to_owned(),
        "--model".to_owned(),
        path_string(model),
        "--json".to_owned(),
    ]);
    let audit: serde_json::Value = serde_json::from_str(&stdout(inspect_json)).unwrap();
    assert!(audit.get("alive_vocab_size").is_some());
    assert!(audit.get("format").is_none());
}

#[test]
fn export_all_formats_roundtrip_and_convert_alias() {
    let dir = TestDir::new("exports");
    let model = dir.path().join("model.ktok");
    train_model(&dir, &model, None);

    let hf = dir.path().join("tokenizer.json");
    run_kototok(vec![
        "export".to_owned(),
        "--model".to_owned(),
        path_string(&model),
        "--output".to_owned(),
        path_string(&hf),
    ]);
    assert!(hf.is_file());

    let hf_dir = dir.path().join("hf-dir");
    run_kototok(vec![
        "export".to_owned(),
        "--model".to_owned(),
        path_string(&model),
        "--output".to_owned(),
        path_string(&hf_dir),
        "--format".to_owned(),
        "hf-dir".to_owned(),
    ]);
    assert!(hf_dir.join("tokenizer.json").is_file());
    assert!(hf_dir.join("tokenizer_config.json").is_file());

    let tiktoken = dir.path().join("model.tiktoken");
    run_kototok(vec![
        "export".to_owned(),
        "--model".to_owned(),
        path_string(&model),
        "--output".to_owned(),
        path_string(&tiktoken),
    ]);
    assert!(tiktoken.is_file());

    let bpe = dir.path().join("bpe");
    run_kototok(vec![
        "export".to_owned(),
        "--model".to_owned(),
        path_string(&model),
        "--output".to_owned(),
        path_string(&bpe),
        "--format".to_owned(),
        "bpe".to_owned(),
    ]);
    assert!(bpe.join("vocab.json").is_file());
    assert!(bpe.join("merges.txt").is_file());

    let json = dir.path().join("model.json");
    run_kototok(vec![
        "convert".to_owned(),
        "--model".to_owned(),
        path_string(&model),
        "--output".to_owned(),
        path_string(&json),
    ]);
    assert!(json.is_file());

    for (exported, expected_format) in [
        (&model, "ktok"),
        (&hf, "hf"),
        (&hf_dir, "hf-dir"),
        (&tiktoken, "tiktoken"),
        (&bpe, "bpe"),
        (&json, "json"),
    ] {
        assert_roundtrip_and_inspect(exported, expected_format);
    }

    let compress = dir.path().join("compress.hf.json");
    run_kototok(vec![
        "export".to_owned(),
        "--model".to_owned(),
        path_string(&model),
        "--output".to_owned(),
        path_string(&compress),
        "--mode".to_owned(),
        "compress".to_owned(),
    ]);
    assert!(compress.is_file());
    assert_roundtrip_and_inspect(&compress, "hf");

    let tagged = dir.path().join("tagged.tiktoken");
    run_kototok(vec![
        "export".to_owned(),
        "--model".to_owned(),
        path_string(&model),
        "--output".to_owned(),
        path_string(&tagged),
        "--tags".to_owned(),
        "ja,casual,kozh,okuri".to_owned(),
    ]);
    assert!(tagged.is_file());
    assert_roundtrip_and_inspect(&tagged, "tiktoken");
}

#[test]
fn train_infers_hf_tokenizer_json_from_output_name() {
    let dir = TestDir::new("train-hf");
    let output = dir.path().join("tokenizer.json");
    train_model(&dir, &output, None);

    let text = fs::read_to_string(&output).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value["model"]["type"], "BPE");
    assert!(value["model"]["vocab"].is_object());
    assert!(value.get("internal_tokens").is_none());
    assert_roundtrip_and_inspect(&output, "hf");
}

#[test]
fn train_explicit_tiktoken_format() {
    let dir = TestDir::new("train-tiktoken");
    let output = dir.path().join("model.tiktoken");
    train_model(&dir, &output, Some("tiktoken"));

    let text = fs::read_to_string(&output).unwrap();
    assert!(
        text.lines()
            .next()
            .is_some_and(|line| line.split_whitespace().count() == 2)
    );
    assert_roundtrip_and_inspect(&output, "tiktoken");
}

fn merge_event(left: u32, right: u32, result: u32) -> serde_json::Value {
    serde_json::json!({"Merge": {"left": left, "right": right, "result": result}})
}

fn prune_event(target: u32, split_into: &[u32]) -> serde_json::Value {
    serde_json::json!({"Prune": {"target": target, "split_into": split_into}})
}

fn write_refine_model(
    path: &Path,
    merged_tokens: &[(u32, &[u8])],
    events: Vec<serde_json::Value>,
    tag_ranges: Vec<serde_json::Value>,
    tagged_prunes: Vec<serde_json::Value>,
) {
    let mut internal_tokens: Vec<serde_json::Value> = (0u32..=255)
        .map(|byte| {
            serde_json::json!({
                "internal_id": byte,
                "bytes": [byte],
                "kind": if byte < 128 { "Ascii" } else { "ByteFallback" },
                "final_id": byte,
            })
        })
        .collect();
    for (offset, (internal_id, bytes)) in merged_tokens.iter().enumerate() {
        assert_eq!(*internal_id, 256 + offset as u32);
        internal_tokens.push(serde_json::json!({
            "internal_id": internal_id,
            "bytes": bytes,
            "kind": "MergedPhase1",
            "final_id": internal_id,
        }));
    }
    let event_len = events.len() as u32;
    let model = serde_json::json!({
        "metadata": {
            "name": "refine-test",
            "version": 1,
            "vocab_size": 256 + merged_tokens.len(),
            "phase1_vocab_size": 256,
            "phase2_start_rank": event_len,
            "pruned_count": 0,
            "invalid_utf8_learned_tokens": 0,
            "train_notes": "",
        },
        "pretok": {
            "mode": "StandardGpt",
            "byte_mode": "RawBytes",
            "attach_ascii_leading_space": false,
            "max_digit_run": 3,
            "max_chunk_chars": 128,
            "max_segment_chunks": 64,
            "multilingual_scripts": false,
            "attach_space_to_punct": false,
        },
        "special_tokens": [],
        "internal_tokens": internal_tokens,
        "events": events,
        "tag_ranges": tag_ranges,
        "tagged_prunes": tagged_prunes,
    });
    fs::write(path, serde_json::to_string_pretty(&model).unwrap()).unwrap();
}

fn write_gold(path: &Path, row: serde_json::Value) {
    fs::write(path, format!("{}\n", serde_json::to_string(&row).unwrap())).unwrap();
}

fn refine_output(model: &Path, gold: &Path, output: &Path, extra_args: &[&str]) -> String {
    let mut args = vec![
        "refine".to_owned(),
        "--model".to_owned(),
        path_string(model),
        "--gold".to_owned(),
        path_string(gold),
        "--output".to_owned(),
        path_string(output),
    ];
    args.extend(extra_args.iter().map(|arg| (*arg).to_owned()));
    stdout(run_kototok(args))
}

fn read_model_json(path: &Path) -> serde_json::Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn prune_targets(model: &serde_json::Value) -> Vec<u64> {
    model["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|event| event["Prune"]["target"].as_u64())
        .collect()
}

fn japanese_refinement_model(path: &Path) {
    write_refine_model(
        path,
        &[
            (256, b"\xE6\x97"),
            (257, b"\xE6\x97\xA5"),
            (258, b"\xE6\x9C"),
            (259, b"\xE6\x9C\xAC"),
            (260, b"\xE6\x97\xA5\xE6\x9C\xAC"),
        ],
        vec![
            merge_event(230, 151, 256),
            merge_event(256, 165, 257),
            merge_event(230, 156, 258),
            merge_event(258, 172, 259),
            merge_event(257, 259, 260),
        ],
        vec![],
        vec![],
    );
}

#[test]
fn refine_word_boundaries_multilingual_and_legacy_policies() {
    let dir = TestDir::new("refine-boundaries");
    let model = dir.path().join("base.json");
    japanese_refinement_model(&model);
    let gold = dir.path().join("gold.jsonl");

    write_gold(
        &gold,
        serde_json::json!({
            "text": "日本",
            "byte_spans": [[0, 3], [3, 6]],
            "word_boundaries": [3],
            "noun_particles": [],
            "okurigana_words": [],
        }),
    );
    let legacy = dir.path().join("legacy.json");
    let legacy_output = refine_output(&model, &gold, &legacy, &["--min-graft-freq", "0"]);
    assert!(legacy_output.contains("0 prunes + 0 grafts"));
    assert!(prune_targets(&read_model_json(&legacy)).is_empty());

    let word = dir.path().join("word.json");
    let word_output = refine_output(
        &model,
        &gold,
        &word,
        &["--min-graft-freq", "0", "--prune-word-boundaries"],
    );
    assert!(word_output.contains("1 prunes + 0 grafts"));
    assert_eq!(prune_targets(&read_model_json(&word)), vec![260]);
    let pieces = run_kototok(vec![
        "encode".to_owned(),
        "--model".to_owned(),
        path_string(&word),
        "--text".to_owned(),
        "日本".to_owned(),
        "--pieces".to_owned(),
    ]);
    assert_eq!(stdout(pieces).trim_end_matches('\n'), "日|本");

    write_gold(
        &gold,
        serde_json::json!({
            "text": "日本",
            "byte_spans": [[0, 3], [3, 6]],
            "word_boundaries": [],
            "noun_particles": [{"boundary_byte": 3}],
            "okurigana_words": [],
        }),
    );
    let noun_particle = dir.path().join("noun-particle.json");
    let noun_particle_output =
        refine_output(&model, &gold, &noun_particle, &["--min-graft-freq", "0"]);
    assert!(noun_particle_output.contains("1 prunes + 0 grafts"));

    write_gold(
        &gold,
        serde_json::json!({
            "text": "日本",
            "byte_spans": [[0, 3], [3, 6]],
            "word_boundaries": [],
            "noun_particles": [],
            "okurigana_words": [{"text": "日本", "byte_span": [1, 5]}],
        }),
    );
    let oku = dir.path().join("oku.json");
    let oku_output = refine_output(
        &model,
        &gold,
        &oku,
        &["--min-graft-freq", "0", "--prune-oku-edges"],
    );
    assert!(oku_output.contains("1 prunes + 0 grafts"));
}

#[test]
fn refine_tagged_reapplication_shifts_ranges_and_skips_existing_prunes() {
    let dir = TestDir::new("refine-reapply");
    let model = dir.path().join("base.json");
    write_refine_model(
        &model,
        &[
            (256, b"ab"),
            (257, b"xy"),
            (258, b"wz"),
            (259, b"ef"),
            (260, b"cd"),
            (261, b"ij"),
        ],
        vec![
            prune_event(261, &[105, 106]),
            merge_event(97, 98, 256),
            merge_event(120, 121, 257),
            merge_event(119, 122, 258),
            merge_event(101, 102, 259),
            merge_event(99, 100, 260),
            merge_event(105, 106, 261),
        ],
        vec![serde_json::json!({"start": 4, "end": 5, "tag": "old"})],
        vec![],
    );
    let gold = dir.path().join("gold.jsonl");
    write_gold(
        &gold,
        serde_json::json!({
            "text": "ab cd ij",
            "byte_spans": [[0, 2], [3, 5], [6, 8]],
            "word_boundaries": [1, 4, 7],
            "noun_particles": [],
            "okurigana_words": [],
        }),
    );

    let first = dir.path().join("first.json");
    let first_output = refine_output(
        &model,
        &gold,
        &first,
        &[
            "--min-graft-freq",
            "0",
            "--prune-word-boundaries",
            "--tag",
            "new",
        ],
    );
    assert!(first_output.contains("2 prunes + 0 grafts"));
    let first_model = read_model_json(&first);
    assert_eq!(
        first_model["tag_ranges"],
        serde_json::json!([{"start": 5, "end": 6, "tag": "old"}])
    );
    let mut targets = prune_targets(&first_model);
    targets.sort_unstable();
    assert_eq!(targets, vec![256, 260, 261]);
    assert_eq!(
        prune_targets(&first_model)
            .iter()
            .filter(|target| **target == 261)
            .count(),
        1
    );
    let mut tagged: Vec<(u64, String)> = first_model["tagged_prunes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            (
                entry[0].as_u64().unwrap(),
                entry[1].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    tagged.sort();
    assert_eq!(
        tagged,
        vec![(256, "new".to_owned()), (260, "new".to_owned())]
    );

    let second = dir.path().join("second.json");
    let second_output = refine_output(
        &first,
        &gold,
        &second,
        &[
            "--min-graft-freq",
            "0",
            "--prune-word-boundaries",
            "--tag",
            "new",
        ],
    );
    assert!(second_output.contains("0 prunes + 0 grafts"));
    let second_model = read_model_json(&second);
    assert_eq!(second_model["events"], first_model["events"]);
    assert_eq!(second_model["tag_ranges"], first_model["tag_ranges"]);
    assert_eq!(second_model["tagged_prunes"], first_model["tagged_prunes"]);
}

#[test]
fn refine_graft_tie_order_is_deterministic() {
    let dir = TestDir::new("refine-graft-order");
    let model = dir.path().join("base.json");
    write_refine_model(&model, &[], vec![], vec![], vec![]);
    let gold = dir.path().join("gold.jsonl");
    write_gold(
        &gold,
        serde_json::json!({
            "text": "ab cd",
            "byte_spans": [[0, 2], [3, 5]],
            "word_boundaries": [],
            "noun_particles": [],
            "okurigana_words": [],
        }),
    );

    let first = dir.path().join("first.json");
    let second = dir.path().join("second.json");
    for output in [&first, &second] {
        let refine = refine_output(&model, &gold, output, &["--tag", "grafts"]);
        assert!(refine.contains("0 prunes + 2 grafts"));
    }
    assert_eq!(fs::read(&first).unwrap(), fs::read(&second).unwrap());
    let model = read_model_json(&first);
    let events = model["events"].as_array().unwrap();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0], merge_event(97, 98, 256));
    assert_eq!(events[1], merge_event(99, 100, 257));
    assert_eq!(
        model["tag_ranges"],
        serde_json::json!([{"start": 0, "end": 2, "tag": "grafts"}])
    );
}

#[test]
fn word_mode_loads_strict_layers_and_bench_reports_the_same_count() {
    let dir = TestDir::new("word");
    let model = dir.path().join("model.json");
    write_refine_model(
        &model,
        &[(256, b"ab"), (257, b",ab")],
        vec![merge_event(97, 98, 256), merge_event(44, 256, 257)],
        vec![serde_json::json!({"start": 0, "end": 2, "tag": "extra"})],
        vec![],
    );
    let mut fixture = read_model_json(&model);
    fixture["metadata"]["strict_opt_in"] = true.into();
    fixture["metadata"]["phase2_start_rank"] = 0.into();
    fs::write(&model, fixture.to_string()).unwrap();
    let encode = |args: &[&str]| {
        let mut command = vec![
            "encode".into(),
            "--model".into(),
            path_string(&model),
            "--text".into(),
            ",ab ab".into(),
            "--json".into(),
        ];
        command.extend(args.iter().map(|s| s.to_string()));
        serde_json::from_str::<serde_json::Value>(&stdout(run_kototok(command))).unwrap()
    };
    let default = encode(&[]);
    assert_eq!(default["ids"], serde_json::json!([44, 97, 98, 32, 97, 98]));
    assert_eq!(encode(&["--mode", "dp"]), default);
    assert_eq!(
        encode(&["--mode", "strict"])["ids"],
        serde_json::json!([257, 32, 256])
    );
    assert_eq!(encode(&["--mode", "word", "--tags", "none"]), default);
    let word = encode(&["--mode", "word"]);
    assert_eq!(word["ids"], serde_json::json!([44, 256, 32, 256]));
    assert_eq!(word["byte_lens"], serde_json::json!([1, 2, 1, 2]));
    let decoded = run_kototok(vec![
        "decode".into(),
        "--model".into(),
        path_string(&model),
        "--ids".into(),
        "44,256,32,256".into(),
    ]);
    assert_eq!(stdout(decoded), ",ab ab\n");

    let input = dir.path().join("input.txt");
    fs::write(&input, ",ab ab").unwrap();
    let bench = run_kototok(vec![
        "bench".into(),
        "--model".into(),
        path_string(&model),
        "--input".into(),
        path_string(&input),
        "--mode".into(),
        "word".into(),
        "--iters".into(),
        "1".into(),
        "--json".into(),
    ]);
    let report: serde_json::Value = serde_json::from_str(&stdout(bench)).unwrap();
    assert_eq!(report["mode"], "word");
    assert_eq!(report["tokens"], word["token_count"]);
}
