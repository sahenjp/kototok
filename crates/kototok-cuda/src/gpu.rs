use crate::trie::{Node, build};
use kototok_core::{PreToken, PreTokenizerConfig, Tokenizer, pretokenize_into};
use rayon::prelude::*;
use std::ffi::{CStr, c_char, c_void};
use std::time::Instant;

unsafe extern "C" {
    fn kt_new(out: *mut *mut c_void, nodes: *const Node, n: usize) -> *const c_char;
    fn kt_free(e: *mut c_void);
    fn kt_prepare(
        e: *mut c_void,
        size: u32,
        n: u32,
        staging: *mut *mut u32,
        ranges: *mut *mut [u32; 2],
    ) -> *const c_char;
    fn kt_run(
        e: *mut c_void,
        size: u32,
        ends: *const u32,
        order: *const u32,
        n: u32,
        used: *mut u32,
        kernel: *mut f32,
        total: *mut f64,
        prepare: *mut f64,
    ) -> *const c_char;
}

// CUDA splits this descending order at power-of-two capacities to select
// shared memory sizes. Ranges are returned in original segment order.
fn schedule(ends: &[u32]) -> Vec<u32> {
    let buckets = || {
        ends.iter().scan(0u32, |prev, &end| {
            let len = end - *prev;
            *prev = end;
            Some(len.leading_zeros() as usize)
        })
    };
    let mut offsets = [0usize; 33];
    for bucket in buckets() {
        offsets[bucket] += 1;
    }
    let mut next = 0;
    for slot in &mut offsets {
        let count = *slot;
        *slot = next;
        next += count;
    }
    let mut order = vec![0; ends.len()];
    for (i, bucket) in buckets().enumerate() {
        order[offsets[bucket]] = i as u32;
        offsets[bucket] += 1;
    }
    order
}

const PARALLEL_SEGMENT_MIN_BYTES: usize = 1 << 20;
const PARALLEL_CHUNKS_PER_THREAD: usize = 8;

// Only a sealed newline resets both the pre-tokenizer and the DP chunk
// counter. Keep CRLF intact, and don't cut before indentation or another LF.
// Searching bytes lets the target land inside a UTF-8 scalar safely.
fn split_row(text: &str, target: usize) -> Vec<(usize, &str)> {
    let mut pieces = Vec::new();
    let mut start = 0;
    while text.len() - start > target {
        let from = start + target - 1;
        let Some(i) = text.as_bytes()[from..]
            .windows(2)
            .position(|w| w[0] == b'\n' && !matches!(w[1], b' ' | b'\t' | b'\n'))
        else {
            break;
        };
        let end = from + i + 1;
        pieces.push((start, &text[start..end]));
        start = end;
    }
    pieces.push((start, &text[start..]));
    pieces
}

fn scan_text(
    text: &str,
    cfg: &PreTokenizerConfig,
    offset: usize,
    pts: &mut Vec<PreToken>,
    ends: &mut Vec<u32>,
) {
    pretokenize_into(text, cfg, pts);
    let mut chunks = 0;
    for pt in pts.iter() {
        chunks += 1;
        if pt.hard_break_after || chunks >= cfg.max_segment_chunks.max(1) {
            ends.push((offset + pt.end) as u32);
            chunks = 0;
        }
    }
    if chunks != 0 {
        ends.push((offset + text.len()) as u32);
    }
}

fn scan_rows(texts: &[&str], cfg: &PreTokenizerConfig) -> (usize, Vec<u32>, Vec<usize>) {
    let mut size = 0usize;
    let mut ends = Vec::new();
    let mut rows = Vec::with_capacity(texts.len());
    let mut pts = Vec::new();
    for text in texts {
        let offset = size;
        size += text.len();
        if text.len() >= PARALLEL_SEGMENT_MIN_BYTES && rayon::current_num_threads() > 1 {
            let target = text
                .len()
                .div_ceil(rayon::current_num_threads() * PARALLEL_CHUNKS_PER_THREAD)
                .max(32 << 10);
            let pieces = split_row(text, target);
            let parts: Vec<_> = pieces
                .par_iter()
                .map_init(Vec::new, |scratch, &(start, piece)| {
                    let mut local = Vec::new();
                    scan_text(piece, cfg, offset + start, scratch, &mut local);
                    local
                })
                .collect();
            ends.reserve(parts.iter().map(Vec::len).sum());
            for part in parts {
                ends.extend(part);
            }
        } else {
            scan_text(text, cfg, offset, &mut pts, &mut ends);
        }
        rows.push(ends.len());
    }
    (size, ends, rows)
}

fn segment_rows(
    texts: &[&str],
    cfg: &PreTokenizerConfig,
) -> Result<(usize, Vec<u32>, Vec<usize>), String> {
    let mut size = 0usize;
    for text in texts {
        if text.len() >= u32::MAX as usize - size {
            return Err("batch exceeds CUDA offset range".into());
        }
        size += text.len();
    }
    if size < PARALLEL_SEGMENT_MIN_BYTES || texts.len() < 2 {
        let (_, ends, rows) = scan_rows(texts, cfg);
        return Ok((size, ends, rows));
    }

    let chunk_count = (rayon::current_num_threads() * PARALLEL_CHUNKS_PER_THREAD)
        .min(texts.len())
        .max(1);
    let chunk_size = texts.len().div_ceil(chunk_count);
    let parts: Vec<_> = texts
        .par_chunks(chunk_size)
        .map(|chunk| scan_rows(chunk, cfg))
        .collect();
    let mut ends = Vec::with_capacity(parts.iter().map(|part| part.1.len()).sum());
    let mut rows = Vec::with_capacity(texts.len());
    let mut merged_size = 0usize;
    for (chunk_bytes, local_ends, local_rows) in parts {
        let end_base = ends.len();
        let byte_base = merged_size;
        ends.extend(
            local_ends
                .iter()
                .map(|&end| (byte_base + end as usize) as u32),
        );
        rows.extend(local_rows.iter().map(|&count| end_base + count));
        merged_size += chunk_bytes;
    }
    debug_assert_eq!(merged_size, size);
    Ok((size, ends, rows))
}

// GPU ranges are in text order, but their packed token spans are in warp
// completion order. Assign each group a disjoint destination before copying.
fn assemble_row(ids: &[u32], ranges: &[[u32; 2]]) -> Vec<u32> {
    const GROUP: usize = 8192;
    let count = |group: &[[u32; 2]]| group.iter().map(|r| r[1] as usize).sum::<usize>();
    let span = |[offset, len]: [u32; 2]| &ids[offset as usize..offset as usize + len as usize];
    if ranges.len() < 4 * GROUP || rayon::current_num_threads() == 1 {
        let mut row = Vec::with_capacity(count(ranges));
        for &range in ranges {
            row.extend_from_slice(span(range));
        }
        return row;
    }

    let sizes: Vec<_> = ranges.chunks(GROUP).map(count).collect();
    let mut row = vec![0; sizes.iter().sum()];
    let mut rest = row.as_mut_slice();
    let mut jobs = Vec::with_capacity(sizes.len());
    for (group, size) in ranges.chunks(GROUP).zip(sizes) {
        let (dst, tail) = rest.split_at_mut(size);
        jobs.push((group, dst));
        rest = tail;
    }
    jobs.into_par_iter().for_each(|(group, mut dst)| {
        for &range in group {
            let src = span(range);
            let (head, tail) = dst.split_at_mut(src.len());
            head.copy_from_slice(src);
            dst = tail;
        }
    });
    row
}

fn check(err: *const c_char) -> Result<(), String> {
    if err.is_null() {
        Ok(())
    } else {
        // CUDA returns a static, NUL-terminated error description.
        Err(unsafe { CStr::from_ptr(err) }
            .to_string_lossy()
            .into_owned())
    }
}

/// Owns a resident vocabulary and reusable device buffers on the current GPU.
pub struct CudaEncoder<'a> {
    cpu: &'a Tokenizer,
    handle: *mut c_void,
}

impl Drop for CudaEncoder<'_> {
    fn drop(&mut self) {
        unsafe { kt_free(self.handle) }
    }
}

#[derive(Default)]
pub struct Batch {
    pub ids: Vec<Vec<u32>>,
    /// CPU pre-tokenization and segment collection.
    pub segment_ms: f64,
    /// Scheduling, allocation, input staging and H2D copies.
    pub prepare_ms: f64,
    pub kernel_ms: f32,
    /// Host wall time from input copies through output copies, excluding segmentation.
    pub transfer_and_kernel_ms: f64,
    pub segments: usize,
    pub fallback_rows: usize,
}

impl<'a> CudaEncoder<'a> {
    pub fn new(cpu: &'a Tokenizer) -> Result<Self, String> {
        let nodes = build(&cpu.model().final_id_to_bytes())?;
        let mut enc = Self {
            cpu,
            handle: std::ptr::null_mut(),
        };
        // kt_new copies the trie synchronously. Drop handles partial initialization.
        check(unsafe { kt_new(&mut enc.handle, nodes.as_ptr(), nodes.len()) })?;
        Ok(enc)
    }

    pub fn encode_batch(&mut self, texts: &[&str]) -> Result<Batch, String> {
        let start = Instant::now();
        let cfg = &self.cpu.model().pretok;
        let (size, ends, rows) = segment_rows(texts, cfg)?;
        let prepare = Instant::now();
        let mut batch = Batch {
            segment_ms: (prepare - start).as_secs_f64() * 1000.,
            segments: ends.len(),
            ..Batch::default()
        };
        if ends.is_empty() {
            batch.ids.resize_with(texts.len(), Vec::new);
            return Ok(batch);
        }
        let order = schedule(&ends);
        let mut staging = std::ptr::null_mut();
        let mut ranges = std::ptr::null_mut();
        let mut used = 0;
        // The encoder owns both pinned buffers until the next mutable call or
        // drop. Staging holds at least one u32 per byte. Only the input prefix
        // is read before kt_run overwrites it with the packed output IDs.
        let (ids, ranges) = unsafe {
            check(kt_prepare(
                self.handle,
                size as u32,
                ends.len() as u32,
                &mut staging,
                &mut ranges,
            ))?;
            let mut dst = staging.cast::<u8>();
            for text in texts {
                std::ptr::copy_nonoverlapping(text.as_ptr(), dst, text.len());
                dst = dst.add(text.len());
            }
            let host_ms = prepare.elapsed().as_secs_f64() * 1000.;
            check(kt_run(
                self.handle,
                size as u32,
                ends.as_ptr(),
                order.as_ptr(),
                ends.len() as u32,
                &mut used,
                &mut batch.kernel_ms,
                &mut batch.transfer_and_kernel_ms,
                &mut batch.prepare_ms,
            ))?;
            batch.prepare_ms += host_ms;
            // Synchronous copies initialized every range and exactly used IDs.
            (
                std::slice::from_raw_parts(staging, used as usize),
                std::slice::from_raw_parts(ranges, ends.len()),
            )
        };
        let mut seg = 0;
        for (text, last) in texts.iter().zip(rows) {
            let row = if ranges[seg..last].iter().any(|r| r[1] == u32::MAX) {
                // Replay on the complete row to preserve the original pre-token context.
                batch.fallback_rows += 1;
                self.cpu.encode_dp(text).map_err(|e| e.to_string())?
            } else {
                assemble_row(ids, &ranges[seg..last])
            };
            batch.ids.push(row);
            seg = last;
        }
        Ok(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kototok_core::Model;

    #[test]
    fn sealed_splits_preserve_serial_segments() {
        let text = "x\n  y\n\t😀\n\n東京、。\r\nabc123\n\r\n  z\n".repeat(10);
        for multilingual in [false, true] {
            let cfg = PreTokenizerConfig {
                multilingual_scripts: multilingual,
                attach_space_to_punct: multilingual,
                max_segment_chunks: 3,
                ..Default::default()
            };
            let mut expected = Vec::new();
            scan_text(&text, &cfg, 17, &mut Vec::new(), &mut expected);
            for target in 1..=64 {
                let mut actual = Vec::new();
                for (start, piece) in split_row(&text, target) {
                    scan_text(piece, &cfg, 17 + start, &mut Vec::new(), &mut actual);
                }
                assert_eq!(actual, expected, "target={target}");
            }
        }
        let unsealed = "😀\n abc\n\txyz\n\n";
        assert_eq!(split_row(unsealed, 1), [(0, unsealed)]);
    }

    #[test]
    fn gpu_roundtrips_dp_boundaries_across_vocabularies() {
        let chunks = "a1".repeat(33);
        let long = "a".repeat(8193);
        let large = "東京、Rust\r\n\n  indented\n次の行。😀\n".repeat(30000);
        assert!(large.len() >= PARALLEL_SEGMENT_MIN_BYTES);
        let texts = [
            "",
            "a",
            &chunks[..63],
            &chunks[..64],
            &chunks[..65],
            &long,
            "é東京😀\0",
            &large,
            "",
            "end",
        ];
        for name in [
            "global_8k.ktok2",
            "global_64k.ktok2",
            "global_264k.ktok",
            "ja_dp262k.ktok2",
        ] {
            let model = Model::load_auto(format!("../../models/kototok_{name}")).unwrap();
            let mut pts = Vec::new();
            pretokenize_into(&chunks[..64], &model.pretok, &mut pts);
            assert_eq!(pts.len(), 64, "{name}");
            assert!(pts.iter().all(|pt| !pt.hard_break_after));
            let cpu = Tokenizer::from_model(model).unwrap();
            let mut gpu = CudaEncoder::new(&cpu).unwrap();
            let batch = gpu.encode_batch(&texts).unwrap();
            assert_eq!(batch.fallback_rows, 0);
            assert_eq!(batch.ids.len(), texts.len());
            for (i, (text, ids)) in texts.iter().zip(batch.ids).enumerate() {
                assert!(ids == cpu.encode_dp(text).unwrap(), "{name} row {i}");
                assert!(cpu.decode(&ids).unwrap() == *text, "{name} row {i}");
            }
        }
    }

    #[test]
    fn gpu_matches_dp_across_tile_and_kernel_boundaries() {
        let mut model = Model::load_auto("../../models/kototok_global_264k.ktok").unwrap();
        model.pretok.max_chunk_chars = 4096;
        model.pretok.max_segment_chunks = 4096;
        let cpu = Tokenizer::from_model(model).unwrap();
        let mut gpu = CudaEncoder::new(&cpu).unwrap();
        // Overlapping suffixes, repeated bytes and non-aligned segment starts.
        let lengths = [
            1, 32, 31, 33, 513, 127, 128, 129, 2047, 2048, 2049, 511, 512, 63, 64, 65,
        ];
        let input = "aaaaaaaaaaaaaatokenizationinternationalization".repeat(50);
        let texts: Vec<_> = lengths.iter().map(|&n| &input[..n]).collect();
        let batch = gpu.encode_batch(&texts).unwrap();
        assert_eq!(batch.segments, texts.len());
        assert_eq!(batch.fallback_rows, 0);
        for (text, actual) in texts.iter().zip(batch.ids) {
            assert_eq!(actual, cpu.encode_dp(text).unwrap(), "len={}", text.len());
        }
    }

    #[test]
    fn gpu_parallel_segmentation_matches_dp_and_decode() {
        let model = Model::load_auto("../../models/kototok_global_264k.ktok").unwrap();
        let cpu = Tokenizer::from_model(model).unwrap();
        let mut gpu = CudaEncoder::new(&cpu).unwrap();
        let mixed = |chars: usize, seed: usize| {
            let base = "東京abcかなカナ123xyz😀、test ";
            let mut row: String = base.chars().take(chars).collect();
            let mut i = row.chars().count();
            while i < chars {
                row.push((b'a' + ((i + seed) % 26) as u8) as char);
                i += 1;
            }
            row
        };
        let mut rows = vec![String::new(), mixed(1, 0)];
        for &chars in &[127, 128, 129, 8191, 8192, 8193] {
            rows.push(mixed(chars, chars));
        }
        for i in 0..7500 {
            if i % 97 == 0 {
                rows.push(String::new());
            }
            rows.push(mixed(150, i));
        }
        assert!(
            rows.iter().map(String::len).sum::<usize>() >= PARALLEL_SEGMENT_MIN_BYTES,
            "test must exercise the parallel segmentation branch"
        );
        let texts: Vec<_> = rows.iter().map(String::as_str).collect();
        let batch = gpu.encode_batch(&texts).unwrap();
        assert_eq!(batch.fallback_rows, 0);
        assert_eq!(batch.ids.len(), texts.len());
        for (text, actual) in texts.iter().zip(&batch.ids) {
            assert_eq!(actual, &cpu.encode_dp(text).unwrap());
            assert_eq!(cpu.decode(actual).unwrap(), *text);
        }

        let empty: Vec<&str> = vec![];
        let empty_batch = gpu.encode_batch(&empty).unwrap();
        assert!(empty_batch.ids.is_empty());
        assert_eq!(empty_batch.segments, 0);
    }

    #[test]
    fn gpu_matches_dp_and_reuses_buffers() {
        let model = Model::load_auto("../../models/kototok_global_264k.ktok").unwrap();
        let cpu = Tokenizer::from_model(model).unwrap();
        let mut gpu = CudaEncoder::new(&cpu).unwrap();
        let long = "東京abc1234😀\n".repeat(512);
        for texts in [
            vec!["", long.as_str(), "\0\t👋", ""],
            vec!["テスト"],
            vec![""],
            vec![],
        ] {
            let result = gpu.encode_batch(&texts).unwrap();
            assert_eq!(result.fallback_rows, 0);
            assert_eq!(
                result.ids,
                texts
                    .iter()
                    .map(|s| cpu.encode_dp(s).unwrap())
                    .collect::<Vec<_>>()
            );
        }
    }
}
