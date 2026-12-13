use kototok_core::{Model, Tokenizer};
use kototok_cuda::CudaEncoder;
use std::{fs::File, io::Read, time::Instant};

fn median_rate(bytes: usize, mut ms: Vec<f64>) -> f64 {
    ms.sort_by(f64::total_cmp);
    bytes as f64 / ms[ms.len() / 2] / 1e6
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = Vec::new();
    File::open("eval/global_68/train_global_68.txt")?
        .take(16 << 20)
        .read_to_end(&mut input)?;
    if let Err(e) = std::str::from_utf8(&input) {
        if e.error_len().is_some() {
            return Err(e.into());
        }
        input.truncate(e.valid_up_to());
    }
    let train = std::str::from_utf8(&input)?;
    let prose = std::fs::read_to_string("eval/artifacts_real/data/test_ja_prose.txt")?;
    for name in [
        "global_8k.ktok2",
        "global_64k.ktok2",
        "global_264k.ktok",
        "ja_dp262k.ktok2",
    ] {
        let cpu = Tokenizer::from_model(Model::load_auto(format!("models/kototok_{name}"))?)?;
        let mut gpu = CudaEncoder::new(&cpu)?;
        for (label, text) in [("prose", prose.as_str()), ("train", train)] {
            let expected = cpu.encode_dp(text)?;
            let mut samples = vec![];
            let mut cpu_ms = vec![];
            let mut segments = 0;
            for trial in 0..6 {
                let start = Instant::now();
                let batch = gpu.encode_batch(&[text])?;
                let elapsed = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(batch.fallback_rows, 0);
                let actual = &batch.ids[0];
                let diffs = actual.len().abs_diff(expected.len())
                    + actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
                assert_eq!(diffs, 0, "{name} {label}");
                segments = batch.segments;
                if trial == 0 {
                    assert!(cpu.decode(actual)? == text, "{name} {label} decode");
                    continue;
                }
                samples.push((
                    elapsed,
                    batch.segment_ms,
                    batch.prepare_ms,
                    batch.kernel_ms as f64,
                    batch.transfer_and_kernel_ms,
                ));
                let start = Instant::now();
                let ids = cpu.encode_dp(text)?;
                cpu_ms.push(start.elapsed().as_secs_f64() * 1000.);
                assert!(ids == expected);
            }
            let n = text.len();
            // Take all stages from the median wall-time trial so they add up.
            // The residual includes D2H, synchronization and host reassembly.
            samples.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (full, a, b, c, pcie) = samples[samples.len() / 2];
            let d = full - a - b - c;
            let rate = |ms| n as f64 / ms / 1e6;
            println!(
                "{name} {label} bytes={n} segments={segments} tokens={} diffs=0 fallback=0 decode=ok median5 full_ms={full:.3} segment_ms={a:.3} prepare_ms={b:.3} kernel_ms={c:.3} output_ms={d:.3} GB/s cpu_1t={:.5} segment={:.5} prepare={:.5} kernel={:.5} output={:.5} pcie={:.5} full={:.5}",
                expected.len(),
                median_rate(n, cpu_ms),
                rate(a),
                rate(b),
                rate(c),
                rate(d),
                rate(pcie),
                rate(full)
            );
        }
    }
    Ok(())
}
