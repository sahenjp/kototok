//! Packages a scratch-trained Japanese compression model into its final form.
//!
//! This tool performs no evaluation and learns no tokens. It only rewrites
//! descriptive metadata, sets the DP runtime segment window, validates the
//! active-vocabulary and UTF-8 invariants, and saves through the native
//! `Model::save_auto` serializer.

use std::path::PathBuf;

use kototok_core::Model;

fn usage() -> ! {
    eprintln!(
        "usage: ja_compression_package --input SCRATCH_MODEL --output FINAL_MODEL --name NAME [--max-segment-chunks N] [--max-active-vocab N]"
    );
    std::process::exit(2)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut name: Option<String> = None;
    let mut max_segment_chunks = 64usize;
    let mut max_active_vocab = 262_144usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--input" => input = args.next().map(PathBuf::from),
            "--output" => output = args.next().map(PathBuf::from),
            "--name" => name = args.next(),
            "--max-segment-chunks" => {
                max_segment_chunks = args
                    .next()
                    .ok_or("missing --max-segment-chunks value")?
                    .parse()?
            }
            "--max-active-vocab" => {
                max_active_vocab = args
                    .next()
                    .ok_or("missing --max-active-vocab value")?
                    .parse()?
            }
            _ => usage(),
        }
    }
    let (Some(input), Some(output), Some(name)) = (input, output, name) else {
        usage()
    };

    let mut model = Model::load_auto(&input)?;
    let audit = model.audit_utf8_validity();
    if audit.alive_vocab_size > max_active_vocab {
        return Err(format!(
            "active vocab {} exceeds cap {}",
            audit.alive_vocab_size, max_active_vocab
        )
        .into());
    }
    if audit.invalid_utf8_learned_tokens != 0 {
        return Err(format!(
            "invalid UTF-8 learned tokens: {}",
            audit.invalid_utf8_learned_tokens
        )
        .into());
    }
    model.metadata.name = name.clone();
    model.metadata.train_notes = format!(
        "opt-in Japanese compression vocabulary trained offline on exact-overlap-filtered local Japanese text; use Tokenizer::encode_dp/decode; active_vocab={}",
        audit.alive_vocab_size
    );
    model.pretok.max_segment_chunks = max_segment_chunks;
    model.save_auto(&output)?;

    println!("input: {}", input.display());
    println!("output: {}", output.display());
    println!("name: {name}");
    println!("active_vocab: {}", audit.alive_vocab_size);
    println!(
        "invalid_utf8_learned_tokens: {}",
        audit.invalid_utf8_learned_tokens
    );
    println!("max_segment_chunks: {max_segment_chunks}");
    Ok(())
}
