//! Model serialization: `.ktok` binary containers and JSON.
//!
//! Binary container layout (little-endian):
//! ```text
//! [0..4]   KTOK_MAGIC          "KTOK"
//! [4..8]   u32                 format version (1 or 2)
//! [8..16]  u64                 payload length in bytes
//! [16..]   payload             v1: serde_json `Model`; v2: compact binary `Model`
//! ```
//! All load paths validate lengths before slicing — truncated or corrupt
//! input produces `KototokError::InvalidFormat`, never a panic.

use std::path::Path;

use crate::dp::{ByteTrie, TrieNode};
use crate::model::{
    ByteMode, DpCache, InternalToken, KTOK_FORMAT_VERSION, KTOK_FORMAT_VERSION_V2, KTOK_MAGIC,
    KototokError, Model, ModelMetadata, PreTokenizerConfig, PreTokenizerMode, TagRange, TokenBytes,
    TokenKind, VocabEvent, token_bytes,
};

/// Reuse one bounded input allocation across small model loads. Always read
/// the current file to EOF. Concurrent loads do not wait for the buffer.
pub(crate) fn load_model_bytes(
    path: &Path,
    parse: impl FnOnce(&[u8]) -> Result<Model, KototokError>,
) -> Result<Model, KototokError> {
    use std::io::Read;
    use std::sync::Mutex;
    const MIB: u64 = 1024 * 1024;
    const SCRATCH_LIMIT: u64 = 4 * MIB;
    static SCRATCH: Mutex<Vec<u8>> = Mutex::new(Vec::new());

    let mut file = std::fs::File::open(path)?;
    let meta = file.metadata()?;
    let len = meta.len();
    if meta.is_file()
        && len < SCRATCH_LIMIT
        && let Ok(mut bytes) = SCRATCH.try_lock()
    {
        bytes.clear();
        // Leave room for the EOF probe to avoid doubling a full buffer.
        bytes.reserve_exact(len as usize + 1);
        let result = file.read_to_end(&mut bytes);
        if bytes.capacity() > SCRATCH_LIMIT as usize {
            let oversized = std::mem::take(&mut *bytes);
            drop(bytes);
            result?;
            return parse(&oversized);
        }
        result?;
        return parse(&bytes);
    }
    // Parallel positional reads avoid serial page faults on large inputs.
    #[cfg(unix)]
    if meta.is_file() && (8 * MIB..=256 * MIB).contains(&len) {
        use std::os::unix::fs::FileExt;
        let mut bytes = vec![0; len as usize];
        let chunk = bytes.len().div_ceil(4);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (i, part) in bytes.chunks_mut(chunk).enumerate() {
                let file = &file;
                handles.push(
                    std::thread::Builder::new().spawn_scoped(scope, move || {
                        file.read_exact_at(part, (i * chunk) as u64)
                    })?,
                );
            }
            for handle in handles {
                handle.join().expect("model reader panicked")?;
            }
            Ok::<_, std::io::Error>(())
        })?;
        if file.metadata()?.len() == len {
            return parse(&bytes);
        }
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    parse(&bytes)
}

const HEADER_LEN: usize = 4 + 4 + 8;

fn invalid(msg: impl Into<String>) -> KototokError {
    KototokError::InvalidFormat(msg.into())
}

fn u32_len(len: usize, what: &str) -> Result<u32, KototokError> {
    u32::try_from(len).map_err(|_| invalid(format!("{what} length exceeds u32")))
}

fn write_u32(buf: &mut Vec<u8>, value: u32) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn write_u64(buf: &mut Vec<u8>, value: u64) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn write_bytes(buf: &mut Vec<u8>, bytes: &[u8], what: &str) -> Result<(), KototokError> {
    write_u32(buf, u32_len(bytes.len(), what)?);
    buf.extend_from_slice(bytes);
    Ok(())
}

fn write_string(buf: &mut Vec<u8>, value: &str, what: &str) -> Result<(), KototokError> {
    write_bytes(buf, value.as_bytes(), what)
}

fn write_count(buf: &mut Vec<u8>, len: usize, what: &str) -> Result<(), KototokError> {
    write_u32(buf, u32_len(len, what)?);
    Ok(())
}

fn mode_tag(mode: PreTokenizerMode) -> u8 {
    match mode {
        PreTokenizerMode::AsymScript => 0,
        PreTokenizerMode::StrictScript => 1,
        PreTokenizerMode::StandardGpt => 2,
    }
}

fn byte_mode_tag(mode: ByteMode) -> u8 {
    match mode {
        ByteMode::Utf8Atomic => 0,
        ByteMode::RawBytes => 1,
    }
}

fn kind_tag(kind: TokenKind) -> u8 {
    match kind {
        TokenKind::Ascii => 0,
        TokenKind::ByteFallback => 1,
        TokenKind::Special => 2,
        TokenKind::AtomicChar => 3,
        TokenKind::MergedPhase1 => 4,
        TokenKind::MergedPhase2 => 5,
    }
}

fn encode_v2_payload(model: &Model) -> Result<Vec<u8>, KototokError> {
    let mut buf = Vec::new();
    write_string(&mut buf, &model.metadata.name, "metadata name")?;
    write_u32(&mut buf, model.metadata.version);
    write_u64(&mut buf, model.metadata.vocab_size as u64);
    write_u64(&mut buf, model.metadata.phase1_vocab_size as u64);
    write_u32(&mut buf, model.metadata.phase2_start_rank);
    write_u64(&mut buf, model.metadata.pruned_count as u64);
    write_u64(&mut buf, model.metadata.invalid_utf8_learned_tokens as u64);
    write_string(
        &mut buf,
        &model.metadata.train_notes,
        "metadata train notes",
    )?;
    buf.push(u8::from(model.metadata.strict_opt_in));

    buf.push(mode_tag(model.pretok.mode));
    buf.push(byte_mode_tag(model.pretok.byte_mode));
    buf.push(u8::from(model.pretok.attach_ascii_leading_space));
    write_u64(&mut buf, model.pretok.max_digit_run as u64);
    write_u64(&mut buf, model.pretok.max_chunk_chars as u64);
    write_u64(&mut buf, model.pretok.max_segment_chunks as u64);
    buf.push(u8::from(model.pretok.multilingual_scripts));
    buf.push(u8::from(model.pretok.attach_space_to_punct));

    write_count(&mut buf, model.special_tokens.len(), "special token count")?;
    for (text, id) in &model.special_tokens {
        write_string(&mut buf, text, "special token text")?;
        write_u32(&mut buf, *id);
    }

    write_count(
        &mut buf,
        model.internal_tokens.len(),
        "internal token count",
    )?;
    let token_blob_len = model.internal_tokens.iter().try_fold(0u32, |acc, token| {
        let len = u32_len(token.bytes.len(), "internal token bytes")?;
        if len >= (1 << 24) {
            return Err(invalid("internal token bytes exceed KTOK v2 inline length"));
        }
        acc.checked_add(len)
            .ok_or_else(|| invalid("internal token byte blob exceeds u32"))
    })?;
    write_u32(&mut buf, token_blob_len);
    let mut token_offset = 0u32;
    for token in &model.internal_tokens {
        let len = token.bytes.len() as u32;
        write_u32(&mut buf, token.internal_id);
        write_u32(&mut buf, token.final_id.unwrap_or(u32::MAX));
        write_u32(&mut buf, token_offset);
        write_u32(&mut buf, (u32::from(kind_tag(token.kind)) << 24) | len);
        token_offset += len;
    }
    for token in &model.internal_tokens {
        buf.extend_from_slice(&token.bytes);
    }

    write_count(&mut buf, model.events.len(), "event count")?;
    let split_blob_len = model
        .events
        .iter()
        .try_fold(0u32, |acc, event| match event {
            VocabEvent::Merge { .. } => Ok(acc),
            VocabEvent::Prune { split_into, .. } => {
                let len = u32_len(split_into.len(), "prune split count")?;
                let bytes = len
                    .checked_mul(4)
                    .ok_or_else(|| invalid("prune split byte blob exceeds u32"))?;
                acc.checked_add(bytes)
                    .ok_or_else(|| invalid("prune split byte blob exceeds u32"))
            }
        })?;
    write_u32(&mut buf, split_blob_len);
    let mut split_offset = 0u32;
    for event in &model.events {
        match event {
            VocabEvent::Merge {
                left,
                right,
                result,
            } => {
                write_u32(&mut buf, 0);
                write_u32(&mut buf, *left);
                write_u32(&mut buf, *right);
                write_u32(&mut buf, *result);
            }
            VocabEvent::Prune { target, split_into } => {
                write_u32(&mut buf, 1);
                write_u32(&mut buf, *target);
                write_u32(&mut buf, split_offset);
                write_u32(&mut buf, u32_len(split_into.len(), "prune split count")?);
                split_offset += split_into.len() as u32 * 4;
            }
        }
    }
    for event in &model.events {
        if let VocabEvent::Prune { split_into, .. } = event {
            for id in split_into {
                write_u32(&mut buf, *id);
            }
        }
    }

    write_count(&mut buf, model.tag_ranges.len(), "tag range count")?;
    for range in &model.tag_ranges {
        write_u32(&mut buf, range.start);
        write_u32(&mut buf, range.end);
        write_string(&mut buf, &range.tag, "tag range tag")?;
    }

    write_count(&mut buf, model.tagged_prunes.len(), "tagged prune count")?;
    for (target, tag) in &model.tagged_prunes {
        write_u32(&mut buf, *target);
        write_string(&mut buf, tag, "tagged prune tag")?;
    }
    Ok(buf)
}

const TRIE_MAGIC: &[u8; 4] = b"DPT1";

fn append_trie(buf: &mut Vec<u8>, model: &Model) -> Result<(), KototokError> {
    model.validate_final_id_sparsity()?;
    let trie = ByteTrie::from_model(model);
    buf.extend_from_slice(TRIE_MAGIC);
    write_count(buf, trie.nodes.len(), "DP trie nodes")?;
    for node in trie.nodes {
        write_u32(buf, node.first);
        write_u32(buf, node.key);
        write_u32(buf, node.prefix);
    }
    buf.extend_from_slice(&trie.labels);
    Ok(())
}

fn read_trie(reader: &mut Reader<'_>, token_count: usize) -> Result<DpCache, KototokError> {
    if reader.remaining() == 0 {
        return Ok(DpCache::default());
    }
    if reader.take(4, "DP trie magic")? != TRIE_MAGIC {
        return Err(invalid("trailing bytes inside KTOK v2 payload"));
    }
    let count = reader.count(13, "DP trie nodes")?;
    if count == 0
        || count > token_count.saturating_mul(2).saturating_add(1)
        || reader.remaining() != count * 13
    {
        return Err(invalid("invalid KTOK v2 DP trie length"));
    }
    let records = reader.take(count * 12, "DP trie records")?;
    let nodes = records
        .as_chunks::<12>()
        .0
        .iter()
        .map(|r| TrieNode {
            first: u32::from_le_bytes(r[..4].try_into().unwrap()),
            key: u32::from_le_bytes(r[4..8].try_into().unwrap()),
            prefix: u32::from_le_bytes(r[8..].try_into().unwrap()),
        })
        .collect();
    let labels = reader.take(count, "DP trie labels")?.to_vec();
    let trie = ByteTrie { nodes, labels };
    if !trie.well_formed(token_count) {
        return Err(invalid("invalid KTOK v2 DP trie"));
    }
    Ok(DpCache(Some(std::sync::Arc::new(trie))))
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    #[inline(always)]
    fn take(&mut self, len: usize, what: &str) -> Result<&'a [u8], KototokError> {
        if self.remaining() < len {
            return Err(invalid(format!("truncated KTOK v2 {what}")));
        }
        let start = self.pos;
        self.pos += len;
        Ok(&self.bytes[start..self.pos])
    }

    #[inline(always)]
    fn u8(&mut self, what: &str) -> Result<u8, KototokError> {
        Ok(self.take(1, what)?[0])
    }

    fn bool(&mut self, what: &str) -> Result<bool, KototokError> {
        match self.u8(what)? {
            0 => Ok(false),
            1 => Ok(true),
            value => Err(invalid(format!(
                "invalid KTOK v2 boolean {value} in {what}"
            ))),
        }
    }

    #[inline(always)]
    fn u32(&mut self, what: &str) -> Result<u32, KototokError> {
        Ok(u32::from_le_bytes(self.take(4, what)?.try_into().unwrap()))
    }

    fn u64(&mut self, what: &str) -> Result<u64, KototokError> {
        Ok(u64::from_le_bytes(self.take(8, what)?.try_into().unwrap()))
    }

    fn usize64(&mut self, what: &str) -> Result<usize, KototokError> {
        usize::try_from(self.u64(what)?)
            .map_err(|_| invalid(format!("KTOK v2 {what} does not fit usize")))
    }

    fn count(&mut self, min_entry_bytes: usize, what: &str) -> Result<usize, KototokError> {
        let count = self.u32(what)? as usize;
        if count
            .checked_mul(min_entry_bytes)
            .is_none_or(|minimum| minimum > self.remaining())
        {
            return Err(invalid(format!("truncated KTOK v2 {what}")));
        }
        Ok(count)
    }

    fn string(&mut self, what: &str) -> Result<String, KototokError> {
        let len = self.u32(what)? as usize;
        let bytes = self.take(len, what)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|_| invalid(format!("invalid UTF-8 in KTOK v2 {what}")))
    }
}

fn read_mode(tag: u8) -> Result<PreTokenizerMode, KototokError> {
    match tag {
        0 => Ok(PreTokenizerMode::AsymScript),
        1 => Ok(PreTokenizerMode::StrictScript),
        2 => Ok(PreTokenizerMode::StandardGpt),
        _ => Err(invalid(format!("invalid KTOK v2 pretokenizer mode {tag}"))),
    }
}

fn read_byte_mode(tag: u8) -> Result<ByteMode, KototokError> {
    match tag {
        0 => Ok(ByteMode::Utf8Atomic),
        1 => Ok(ByteMode::RawBytes),
        _ => Err(invalid(format!("invalid KTOK v2 byte mode {tag}"))),
    }
}

#[inline(always)]
fn read_kind(tag: u8) -> Result<TokenKind, KototokError> {
    match tag {
        0 => Ok(TokenKind::Ascii),
        1 => Ok(TokenKind::ByteFallback),
        2 => Ok(TokenKind::Special),
        3 => Ok(TokenKind::AtomicChar),
        4 => Ok(TokenKind::MergedPhase1),
        5 => Ok(TokenKind::MergedPhase2),
        _ => Err(invalid(format!("invalid KTOK v2 token kind {tag}"))),
    }
}

// Copy a full inline buffer when the input has room. Only the first
// len bytes are visible. At the end of the input use the exact slice.
#[inline(always)]
fn read_token_bytes(tail: &[u8], len: usize) -> Result<TokenBytes, KototokError> {
    if len <= 16
        && let Some(buf) = tail.first_chunk::<16>()
    {
        return Ok(TokenBytes::from_buf_and_len(*buf, len));
    }
    let bytes = tail
        .get(..len)
        .ok_or_else(|| invalid("truncated KTOK v2 internal token bytes"))?;
    Ok(token_bytes(bytes))
}

// The reader has already checked both fixed tables are exactly count * 16 bytes.
#[inline]
fn fixed_fields(record: &[u8; 16]) -> [u32; 4] {
    std::array::from_fn(|i| u32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap()))
}

#[inline]
fn parse_v2_token_fixed(record: &[u8; 16], blob: &[u8]) -> Result<InternalToken, KototokError> {
    let [internal_id, final_raw, byte_offset, len_kind] = fixed_fields(record);
    let byte_offset = byte_offset as usize;
    let byte_len = (len_kind & 0x00ff_ffff) as usize;
    let kind = read_kind((len_kind >> 24) as u8)?;
    let bytes = read_token_bytes(
        blob.get(byte_offset..)
            .ok_or_else(|| invalid("truncated KTOK v2 internal token byte blob"))?,
        byte_len,
    )?;
    let final_id = if final_raw == u32::MAX {
        None
    } else {
        Some(final_raw)
    };
    Ok(InternalToken {
        internal_id,
        bytes,
        kind,
        final_id,
    })
}

#[inline]
fn parse_v2_event_fixed(record: &[u8; 16], split_blob: &[u8]) -> Result<VocabEvent, KototokError> {
    match fixed_fields(record) {
        [0, left, right, result] => Ok(VocabEvent::Merge {
            left,
            right,
            result,
        }),
        [1, target, byte_offset, split_count] => {
            let byte_offset = byte_offset as usize;
            let split_count = split_count as usize;
            let byte_len = split_count
                .checked_mul(4)
                .ok_or_else(|| invalid("KTOK v2 prune split range overflow"))?;
            let end = byte_offset
                .checked_add(byte_len)
                .ok_or_else(|| invalid("KTOK v2 prune split range overflow"))?;
            let bytes = split_blob
                .get(byte_offset..end)
                .ok_or_else(|| invalid("truncated KTOK v2 prune split blob"))?;
            let mut split_into = Vec::with_capacity(split_count);
            for &chunk in bytes.as_chunks::<4>().0 {
                split_into.push(u32::from_le_bytes(chunk));
            }
            Ok(VocabEvent::Prune {
                target,
                split_into: split_into.into_boxed_slice(),
            })
        }
        [tag, ..] => Err(invalid(format!("invalid KTOK v2 event kind {tag}"))),
    }
}

#[inline(always)]
fn read_legacy_token(reader: &mut Reader<'_>) -> Result<InternalToken, KototokError> {
    let header = reader.take(8, "internal token header")?;
    let internal_id = u32::from_le_bytes(header[..4].try_into().unwrap());
    let byte_len = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
    let bytes = read_token_bytes(&reader.bytes[reader.pos..], byte_len)?;
    reader.pos += byte_len;
    let flags = reader.take(2, "internal token flags")?;
    let kind = read_kind(flags[0])?;
    let final_id = match flags[1] {
        0 => None,
        1 => Some(reader.u32("internal token final id")?),
        value => {
            return Err(invalid(format!(
                "invalid KTOK v2 final-id presence {value}"
            )));
        }
    };
    Ok(InternalToken {
        internal_id,
        bytes,
        kind,
        final_id,
    })
}

#[inline(always)]
fn read_legacy_event(reader: &mut Reader<'_>) -> Result<VocabEvent, KototokError> {
    match reader.u8("event kind")? {
        0 => {
            let ids = reader.take(12, "merge ids")?;
            let left = u32::from_le_bytes(ids[..4].try_into().unwrap());
            let right = u32::from_le_bytes(ids[4..8].try_into().unwrap());
            let result = u32::from_le_bytes(ids[8..].try_into().unwrap());
            Ok(VocabEvent::Merge {
                left,
                right,
                result,
            })
        }
        1 => {
            let target = reader.u32("prune target")?;
            let split_count = reader.count(4, "prune split table")?;
            let mut split_into = Vec::with_capacity(split_count);
            for _ in 0..split_count {
                split_into.push(reader.u32("prune split id")?);
            }
            Ok(VocabEvent::Prune {
                target,
                split_into: split_into.into_boxed_slice(),
            })
        }
        tag => Err(invalid(format!("invalid KTOK v2 event kind {tag}"))),
    }
}

fn decode_v2_payload_legacy(payload: &[u8]) -> Result<Model, KototokError> {
    let mut reader = Reader::new(payload);
    let metadata = ModelMetadata {
        name: reader.string("metadata name")?,
        version: reader.u32("metadata version")?,
        vocab_size: reader.usize64("metadata vocab size")?,
        phase1_vocab_size: reader.usize64("metadata phase1 vocab size")?,
        phase2_start_rank: reader.u32("metadata phase2 start rank")?,
        pruned_count: reader.usize64("metadata pruned count")?,
        invalid_utf8_learned_tokens: reader
            .usize64("metadata invalid UTF-8 learned token count")?,
        train_notes: reader.string("metadata train notes")?,
        strict_opt_in: reader.bool("metadata strict opt-in")?,
    };

    let mode_tag = reader.u8("pretokenizer mode")?;
    let byte_mode_tag = reader.u8("byte mode")?;
    let pretok = PreTokenizerConfig {
        mode: read_mode(mode_tag)?,
        byte_mode: read_byte_mode(byte_mode_tag)?,
        attach_ascii_leading_space: reader.bool("pretokenizer ASCII space attachment")?,
        max_digit_run: reader.usize64("pretokenizer max digit run")?,
        max_chunk_chars: reader.usize64("pretokenizer max chunk chars")?,
        max_segment_chunks: reader.usize64("pretokenizer max segment chunks")?,
        multilingual_scripts: reader.bool("pretokenizer multilingual scripts")?,
        attach_space_to_punct: reader.bool("pretokenizer punctuation space attachment")?,
    };

    let special_count = reader.count(8, "special token table")?;
    let mut special_tokens = Vec::with_capacity(special_count);
    for _ in 0..special_count {
        let text = reader.string("special token text")?;
        let id = reader.u32("special token id")?;
        special_tokens.push((text, id));
    }

    let token_count = reader.count(10, "internal token table")?;
    // Legacy records have variable widths. Decode them as we advance
    // rather than keeping a separate offset table and scanning twice.
    let mut internal_tokens = Vec::with_capacity(token_count);
    for _ in 0..token_count {
        internal_tokens.push(read_legacy_token(&mut reader)?);
    }

    let event_count = reader.count(9, "event table")?;
    let mut events = Vec::with_capacity(event_count);
    for _ in 0..event_count {
        events.push(read_legacy_event(&mut reader)?);
    }

    let tag_range_count = reader.count(12, "tag range table")?;
    let mut tag_ranges = Vec::with_capacity(tag_range_count);
    for _ in 0..tag_range_count {
        let start = reader.u32("tag range start")?;
        let end = reader.u32("tag range end")?;
        let tag = reader.string("tag range tag")?;
        tag_ranges.push(TagRange { start, end, tag });
    }

    let tagged_prune_count = reader.count(8, "tagged prune table")?;
    let mut tagged_prunes = Vec::with_capacity(tagged_prune_count);
    for _ in 0..tagged_prune_count {
        let target = reader.u32("tagged prune target")?;
        let tag = reader.string("tagged prune tag")?;
        tagged_prunes.push((target, tag));
    }

    if reader.remaining() != 0 {
        return Err(invalid("trailing bytes inside KTOK v2 payload"));
    }

    Ok(Model {
        metadata,
        pretok,
        special_tokens,
        internal_tokens,
        events,
        tag_ranges,
        tagged_prunes,
        dp_cache: DpCache::default(),
    })
}

#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);

// The ranges passed to parallel_fixed_map are disjoint, so sending one base
// pointer per worker cannot produce aliasing mutable references. Workers write
// through raw pointers and the vector length is only published after all joins.
unsafe impl<T> Send for SendPtr<T> {}

const RECORDS_PER_WORKER: usize = 16_384;
const PARALLEL_THRESHOLD: usize = 2 * RECORDS_PER_WORKER;

fn parallel_fixed_map<T, F>(count: usize, parse: F) -> Result<Vec<T>, KototokError>
where
    T: Send,
    F: Fn(usize) -> Result<T, KototokError> + Copy + Send + Sync,
{
    if count < PARALLEL_THRESHOLD {
        let mut out = Vec::with_capacity(count);
        for index in 0..count {
            out.push(parse(index)?);
        }
        return Ok(out);
    }

    let workers = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(count / RECORDS_PER_WORKER)
        .min(8);
    let chunk_len = count.div_ceil(workers);
    let mut out: Vec<T> = Vec::with_capacity(count);
    let base = out.as_mut_ptr();
    let results = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..count)
            .step_by(chunk_len)
            .map(|start| {
                let end = (start + chunk_len).min(count);
                let ptr = SendPtr(base);
                scope.spawn(move || {
                    let ptr = ptr;
                    let mut written = 0usize;
                    for index in start..end {
                        match parse(index) {
                            Ok(value) => {
                                // SAFETY: `index` is unique to this worker's
                                // disjoint range and is within the allocation
                                // reserved by `out`.
                                unsafe { ptr.0.add(index).write(value) };
                                written += 1;
                            }
                            Err(error) => return (start, written, Err(error)),
                        }
                    }
                    (start, written, Ok(()))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("KTOK v2 parser worker panicked"))
            .collect::<Vec<_>>()
    });

    if results.iter().any(|(_, _, result)| result.is_err()) {
        let mut first_error = None;
        for (start, written, result) in results {
            if let Err(error) = result
                && first_error.is_none()
            {
                first_error = Some(error);
            }
            if written != 0 {
                // SAFETY: each worker reported the exact prefix length it
                // initialized in its disjoint range.
                unsafe {
                    std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(
                        base.add(start),
                        written,
                    ));
                }
            }
        }
        return Err(first_error.expect("error presence checked"));
    }

    // SAFETY: every worker succeeded, so all `count` elements in the reserved
    // allocation have been initialized exactly once.
    unsafe { out.set_len(count) };
    Ok(out)
}

/// Decodes a v2 payload. Current writers use the fixed-layout representation;
/// the legacy fallback reads artifacts produced by the first experimental v2
/// writer before that layout was finalized.
fn decode_v2_payload(payload: &[u8]) -> Result<Model, KototokError> {
    match decode_v2_payload_fixed(payload) {
        Ok(model) => Ok(model),
        Err(fixed_error) => decode_v2_payload_legacy(payload).map_err(|_| fixed_error),
    }
}

fn decode_v2_payload_fixed(payload: &[u8]) -> Result<Model, KototokError> {
    let mut reader = Reader::new(payload);
    let metadata = ModelMetadata {
        name: reader.string("metadata name")?,
        version: reader.u32("metadata version")?,
        vocab_size: reader.usize64("metadata vocab size")?,
        phase1_vocab_size: reader.usize64("metadata phase1 vocab size")?,
        phase2_start_rank: reader.u32("metadata phase2 start rank")?,
        pruned_count: reader.usize64("metadata pruned count")?,
        invalid_utf8_learned_tokens: reader
            .usize64("metadata invalid UTF-8 learned token count")?,
        train_notes: reader.string("metadata train notes")?,
        strict_opt_in: reader.bool("metadata strict opt-in")?,
    };

    let mode_tag = reader.u8("pretokenizer mode")?;
    let byte_mode_tag = reader.u8("byte mode")?;
    let pretok = PreTokenizerConfig {
        mode: read_mode(mode_tag)?,
        byte_mode: read_byte_mode(byte_mode_tag)?,
        attach_ascii_leading_space: reader.bool("pretokenizer ASCII space attachment")?,
        max_digit_run: reader.usize64("pretokenizer max digit run")?,
        max_chunk_chars: reader.usize64("pretokenizer max chunk chars")?,
        max_segment_chunks: reader.usize64("pretokenizer max segment chunks")?,
        multilingual_scripts: reader.bool("pretokenizer multilingual scripts")?,
        attach_space_to_punct: reader.bool("pretokenizer punctuation space attachment")?,
    };

    let special_count = reader.count(8, "special token table")?;
    let mut special_tokens = Vec::with_capacity(special_count);
    for _ in 0..special_count {
        let text = reader.string("special token text")?;
        let id = reader.u32("special token id")?;
        special_tokens.push((text, id));
    }

    let token_count = reader.u32("internal token table")? as usize;
    let token_blob_len = reader.u32("internal token byte blob")? as usize;
    let token_fixed_len = token_count
        .checked_mul(16)
        .and_then(|fixed| fixed.checked_add(token_blob_len))
        .ok_or_else(|| invalid("KTOK v2 internal token table length overflow"))?;
    if token_fixed_len > reader.remaining() {
        return Err(invalid("truncated KTOK v2 internal token table"));
    }
    let token_fixed = reader.take(token_count * 16, "internal token fixed table")?;
    let token_blob = reader.take(token_blob_len, "internal token byte blob")?;

    let event_count = reader.u32("event table")? as usize;
    let split_blob_len = reader.u32("prune split byte blob")? as usize;
    let event_fixed_len = event_count
        .checked_mul(16)
        .and_then(|fixed| fixed.checked_add(split_blob_len))
        .ok_or_else(|| invalid("KTOK v2 event table length overflow"))?;
    if event_fixed_len > reader.remaining() {
        return Err(invalid("truncated KTOK v2 event table"));
    }
    let event_fixed = reader.take(event_count * 16, "event fixed table")?;
    let split_blob = reader.take(split_blob_len, "prune split byte blob")?;

    let tag_range_count = reader.count(12, "tag range table")?;
    let mut tag_ranges = Vec::with_capacity(tag_range_count);
    for _ in 0..tag_range_count {
        let start = reader.u32("tag range start")?;
        let end = reader.u32("tag range end")?;
        let tag = reader.string("tag range tag")?;
        tag_ranges.push(TagRange { start, end, tag });
    }

    let tagged_prune_count = reader.count(8, "tagged prune table")?;
    let mut tagged_prunes = Vec::with_capacity(tagged_prune_count);
    for _ in 0..tagged_prune_count {
        let target = reader.u32("tagged prune target")?;
        let tag = reader.string("tagged prune tag")?;
        tagged_prunes.push((target, tag));
    }

    let mut parse_trie = || read_trie(&mut reader, token_count);

    let tokens = token_fixed.as_chunks::<16>().0;
    let records = event_fixed.as_chunks::<16>().0;
    let parse_tokens = || {
        parallel_fixed_map(token_count, |i| {
            parse_v2_token_fixed(&tokens[i], token_blob)
        })
    };
    let parse_events = || {
        parallel_fixed_map(event_count, |i| {
            parse_v2_event_fixed(&records[i], split_blob)
        })
    };
    let (internal_tokens, events, dp_cache) =
        if token_count < PARALLEL_THRESHOLD || event_count < PARALLEL_THRESHOLD {
            (parse_tokens()?, parse_events()?, parse_trie()?)
        } else {
            std::thread::scope(|scope| {
                let worker = scope.spawn(parse_tokens);
                let trie = scope.spawn(parse_trie);
                let events = parse_events();
                let tokens = worker.join().expect("KTOK v2 token parser panicked")?;
                let dp_cache = trie.join().expect("KTOK v2 trie parser panicked")?;
                Ok::<_, KototokError>((tokens, events?, dp_cache))
            })?
        };

    Ok(Model {
        metadata,
        pretok,
        special_tokens,
        internal_tokens,
        events,
        tag_ranges,
        tagged_prunes,
        dp_cache,
    })
}

fn container(version: u32, payload: &[u8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(HEADER_LEN + payload.len());
    buf.extend_from_slice(&KTOK_MAGIC);
    buf.extend_from_slice(&version.to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(payload);
    buf
}

impl Model {
    /// Serializes this model to the backward-compatible v1 `.ktok` container.
    pub fn save_binary(&self, path: impl AsRef<Path>) -> Result<(), KototokError> {
        let payload = serde_json::to_vec(self)?;
        std::fs::write(path, container(KTOK_FORMAT_VERSION, &payload))?;
        Ok(())
    }

    /// Serializes this model to compact little-endian v2 binary bytes.
    pub fn to_binary_v2_bytes(&self) -> Result<Vec<u8>, KototokError> {
        let mut payload = encode_v2_payload(self)?;
        append_trie(&mut payload, self)?;
        Ok(container(KTOK_FORMAT_VERSION_V2, &payload))
    }

    /// Serializes this model to the compact v2 `.ktok` container.
    pub fn save_binary_v2(&self, path: impl AsRef<Path>) -> Result<(), KototokError> {
        std::fs::write(path, self.to_binary_v2_bytes()?)?;
        Ok(())
    }

    /// Loads a `.ktok` binary container. Errors (never panics) on short,
    /// truncated, or malformed input.
    pub fn load_binary(path: impl AsRef<Path>) -> Result<Self, KototokError> {
        load_model_bytes(path.as_ref(), Self::from_binary_bytes)
    }

    /// Parses a `.ktok` container from raw bytes.
    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self, KototokError> {
        if bytes.len() < HEADER_LEN {
            return Err(invalid("file too short for KTOK header"));
        }
        if bytes[0..4] != KTOK_MAGIC {
            return Err(invalid("missing KTOK magic header"));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != KTOK_FORMAT_VERSION && version != KTOK_FORMAT_VERSION_V2 {
            return Err(invalid(format!(
                "unsupported KTOK format version {version} (expected {KTOK_FORMAT_VERSION} or {KTOK_FORMAT_VERSION_V2})"
            )));
        }
        let payload_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let rest = &bytes[HEADER_LEN..];
        if rest.len() < payload_len {
            return Err(invalid("truncated KTOK payload"));
        }
        if rest.len() > payload_len {
            return Err(invalid("trailing bytes after KTOK payload"));
        }
        let payload = &rest[..payload_len];
        let model = if version == KTOK_FORMAT_VERSION {
            serde_json::from_slice(payload)?
        } else {
            decode_v2_payload(payload)?
        };
        model.validate_final_id_sparsity()?;
        Ok(model)
    }

    /// Serializes this model as pretty-printed JSON.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), KototokError> {
        let file = std::fs::File::create(path)?;
        serde_json::to_writer_pretty(std::io::BufWriter::new(file), self)?;
        Ok(())
    }

    /// Loads a model from a JSON file.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, KototokError> {
        let bytes = std::fs::read(path)?;
        let model: Model = serde_json::from_slice(&bytes)?;
        model.validate_final_id_sparsity()?;
        Ok(model)
    }

    /// Loads a model, detecting its native or interoperable format.
    pub fn load_auto(path: impl AsRef<Path>) -> Result<Self, KototokError> {
        crate::formats::load_auto(path.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_model() -> Model {
        Model {
            metadata: ModelMetadata {
                name: "toy".into(),
                version: 1,
                vocab_size: 256,
                phase1_vocab_size: 256,
                phase2_start_rank: 0,
                pruned_count: 0,
                invalid_utf8_learned_tokens: 0,
                train_notes: "test".into(),
                strict_opt_in: false,
            },
            pretok: PreTokenizerConfig::default(),
            special_tokens: vec![("<|eos|>".into(), 999)],
            internal_tokens: (0..256u32)
                .map(|b| InternalToken {
                    internal_id: b,
                    bytes: token_bytes(&[b as u8]),
                    kind: if b < 128 {
                        TokenKind::Ascii
                    } else {
                        TokenKind::ByteFallback
                    },
                    final_id: Some(b),
                })
                .collect(),
            events: vec![VocabEvent::Merge {
                left: 97,
                right: 98,
                result: 256,
            }],
            tag_ranges: Vec::new(),
            tagged_prunes: Vec::new(),
            dp_cache: Default::default(),
        }
    }

    #[test]
    fn binary_roundtrip() {
        let dir = std::env::temp_dir();
        let path = dir.join("kototok_test_roundtrip.ktok");
        let mut model = toy_model();
        model.metadata.strict_opt_in = true;
        model.save_binary(&path).unwrap();
        let loaded = Model::load_auto(&path).unwrap();
        assert_eq!(model, loaded);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn legacy_v2_variable_records_and_truncation() {
        let mut model = toy_model();
        model.internal_tokens.clear();
        model.events.clear();
        let mut payload = encode_v2_payload(&model).unwrap();
        // Keep the shared header through the special-token table. Replace
        // the six empty fixed-layout counts with legacy records.
        payload.truncate(payload.len() - 6 * 4);
        write_u32(&mut payload, 3);
        for (id, len, final_id) in [(0, 1, Some(0)), (1, 16, None), (2, 17, Some(1))] {
            let bytes = vec![id as u8; len];
            write_u32(&mut payload, id);
            write_bytes(&mut payload, &bytes, "token bytes").unwrap();
            payload.push(kind_tag(TokenKind::MergedPhase1));
            payload.push(u8::from(final_id.is_some()));
            if let Some(fid) = final_id {
                write_u32(&mut payload, fid);
            }
            model.internal_tokens.push(InternalToken {
                internal_id: id,
                bytes: token_bytes(&bytes),
                kind: TokenKind::MergedPhase1,
                final_id,
            });
        }
        write_u32(&mut payload, 2);
        payload.push(0);
        for id in [0, 1, 2] {
            write_u32(&mut payload, id);
        }
        model.events.push(VocabEvent::Merge {
            left: 0,
            right: 1,
            result: 2,
        });
        payload.push(1);
        for value in [1, 2, 0, 0] {
            write_u32(&mut payload, value);
        }
        model.events.push(VocabEvent::Prune {
            target: 1,
            split_into: Box::new([0, 0]),
        });
        write_u32(&mut payload, 0);
        write_u32(&mut payload, 0);
        let bytes = container(KTOK_FORMAT_VERSION_V2, &payload);
        assert_eq!(Model::from_binary_bytes(&bytes).unwrap(), model);
        for len in 0..payload.len() {
            assert!(decode_v2_payload_legacy(&payload[..len]).is_err());
        }
    }

    #[test]
    fn repeated_file_reads_observe_replacements_and_truncation() {
        let path =
            std::env::temp_dir().join(format!("kototok_reload_{}.ktok2", std::process::id()));
        let mut model = toy_model();
        model.save_binary_v2(&path).unwrap();
        assert_eq!(Model::load_auto(&path).unwrap(), model);
        model.metadata.name = "new".into();
        model.save_binary_v2(&path).unwrap();
        assert_eq!(Model::load_binary(&path).unwrap(), model);
        std::fs::write(&path, b"KTOK").unwrap();
        assert!(Model::load_binary(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn fixed_v2_optional_trie_and_malformed_extensions() {
        let mut model = toy_model();
        model.events.clear();
        let mut payload = encode_v2_payload(&model).unwrap();
        let old = Model::from_binary_bytes(&container(KTOK_FORMAT_VERSION_V2, &payload)).unwrap();
        assert!(old.dp_cache.0.is_none());
        let offset = payload.len();
        append_trie(&mut payload, &model).unwrap();
        let cached = decode_v2_payload(&payload).unwrap();
        assert!(cached.dp_cache.0.is_some());
        assert_eq!(cached, old);
        assert_eq!(
            serde_json::to_vec(&cached).unwrap(),
            serde_json::to_vec(&old).unwrap()
        );
        for len in [offset + 1, offset + 4, offset + 7, payload.len() - 1] {
            assert!(decode_v2_payload(&payload[..len]).is_err());
        }
        for (pos, value) in [
            (0, 0),
            (4, 0),
            (4, u32::MAX),
            (8, 0),
            (20, 1),
            (24, u32::MAX),
        ] {
            let mut bad = payload.clone();
            bad[offset + pos..offset + pos + 4].copy_from_slice(&value.to_le_bytes());
            assert!(decode_v2_payload(&bad).is_err(), "extension byte {pos}");
        }
        payload.push(0);
        assert!(decode_v2_payload(&payload).is_err());
    }

    #[test]
    fn fixed_token_blob_bounds_and_inline_tail() {
        let mut record = [0u8; 16];
        let blob = [1; 17];
        for (offset, len) in [(0u32, 16u32), (0, 17), (16, 1), (17, 0)] {
            record[8..12].copy_from_slice(&offset.to_le_bytes());
            record[12..].copy_from_slice(&len.to_le_bytes());
            let token = parse_v2_token_fixed(&record, &blob).unwrap();
            assert_eq!(token.bytes.as_slice(), &blob[..len as usize]);
        }
        record[8..12].copy_from_slice(&18u32.to_le_bytes());
        assert!(parse_v2_token_fixed(&record, &blob).is_err());
        record[8..12].copy_from_slice(&16u32.to_le_bytes());
        record[12..].copy_from_slice(&2u32.to_le_bytes());
        assert!(parse_v2_token_fixed(&record, &blob).is_err());
    }

    #[test]
    fn binary_v2_roundtrip_bytes_and_file() {
        let dir = std::env::temp_dir();
        let path = dir.join("kototok_test_roundtrip_v2.ktok");
        let mut model = toy_model();
        model.metadata.strict_opt_in = true;
        model.pretok.multilingual_scripts = true;
        model.pretok.attach_space_to_punct = true;
        model.events.push(VocabEvent::Prune {
            target: 250,
            split_into: vec![1, 2, 3].into_boxed_slice(),
        });
        model.tag_ranges.push(TagRange {
            start: 0,
            end: 1,
            tag: "layer".into(),
        });
        model.tagged_prunes.push((250, "layer".into()));
        let bytes = model.to_binary_v2_bytes().unwrap();
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            KTOK_FORMAT_VERSION_V2
        );
        assert_eq!(Model::from_binary_bytes(&bytes).unwrap(), model);
        model.save_binary_v2(&path).unwrap();
        assert_eq!(Model::load_auto(&path).unwrap(), model);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn json_roundtrip() {
        let dir = std::env::temp_dir();
        let path = dir.join("kototok_test_roundtrip.json");
        let model = toy_model();
        model.save_json(&path).unwrap();
        let loaded = Model::load_auto(&path).unwrap();
        assert_eq!(model, loaded);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn sparse_final_id_rejected_without_allocation() {
        let mut model = toy_model();
        model.internal_tokens[0].final_id = Some(u32::MAX - 1);
        assert!(matches!(
            model.validate_final_id_sparsity(),
            Err(KototokError::InvalidFormat(_))
        ));
        let payload = serde_json::to_vec(&model).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&KTOK_MAGIC);
        bytes.extend_from_slice(&KTOK_FORMAT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&payload);
        assert!(matches!(
            Model::from_binary_bytes(&bytes),
            Err(KototokError::InvalidFormat(_))
        ));
    }

    #[test]
    fn corrupt_binary_errors_no_panic() {
        // Truncated header
        assert!(Model::from_binary_bytes(b"KT").is_err());
        // Bad magic
        assert!(Model::from_binary_bytes(b"NOPE............").is_err());
        // Bad version
        let mut bad_version = Vec::new();
        bad_version.extend_from_slice(&KTOK_MAGIC);
        bad_version.extend_from_slice(&999u32.to_le_bytes());
        bad_version.extend_from_slice(&0u64.to_le_bytes());
        assert!(Model::from_binary_bytes(&bad_version).is_err());
        // Declared payload longer than actual
        let mut truncated = Vec::new();
        truncated.extend_from_slice(&KTOK_MAGIC);
        truncated.extend_from_slice(&KTOK_FORMAT_VERSION.to_le_bytes());
        truncated.extend_from_slice(&100u64.to_le_bytes());
        truncated.extend_from_slice(b"{}");
        assert!(Model::from_binary_bytes(&truncated).is_err());
        // Trailing garbage
        let model = toy_model();
        let payload = serde_json::to_vec(&model).unwrap();
        let mut trailing = Vec::new();
        trailing.extend_from_slice(&KTOK_MAGIC);
        trailing.extend_from_slice(&KTOK_FORMAT_VERSION.to_le_bytes());
        trailing.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        trailing.extend_from_slice(&payload);
        trailing.extend_from_slice(b"junk");
        assert!(Model::from_binary_bytes(&trailing).is_err());
        // Valid header, corrupt payload
        let mut bad_payload = Vec::new();
        bad_payload.extend_from_slice(&KTOK_MAGIC);
        bad_payload.extend_from_slice(&KTOK_FORMAT_VERSION.to_le_bytes());
        bad_payload.extend_from_slice(&3u64.to_le_bytes());
        bad_payload.extend_from_slice(b"!!!");
        assert!(Model::from_binary_bytes(&bad_payload).is_err());
        // Valid v2 envelope, corrupt payload
        let mut bad_v2 = Vec::new();
        bad_v2.extend_from_slice(&KTOK_MAGIC);
        bad_v2.extend_from_slice(&KTOK_FORMAT_VERSION_V2.to_le_bytes());
        bad_v2.extend_from_slice(&3u64.to_le_bytes());
        bad_v2.extend_from_slice(b"!!!");
        assert!(Model::from_binary_bytes(&bad_v2).is_err());
        // Truncated valid v2 payload
        let mut truncated_v2 = model.to_binary_v2_bytes().unwrap();
        truncated_v2.truncate(truncated_v2.len() - 1);
        assert!(Model::from_binary_bytes(&truncated_v2).is_err());
    }
}
