//! Final-vocabulary decoding helpers.

use crate::model::{InternalToken, KototokError};

/// Borrow the token bytes already owned by the model. The inverse index
/// preserves empty slots for sparse final IDs and last-wins duplicates.
pub(crate) struct FinalByteTable<'a> {
    pub(crate) tokens: &'a [InternalToken],
    pub(crate) final_to_internal: &'a [usize],
}

impl<'a> FinalByteTable<'a> {
    #[inline]
    pub(crate) fn slots(&self) -> usize {
        self.final_to_internal.len()
    }

    #[inline]
    pub(crate) fn get(&self, id: u32) -> Option<&'a [u8]> {
        let &index = self.final_to_internal.get(id as usize)?;
        Some(
            self.tokens
                .get(index)
                .map_or(&[], |tok| tok.bytes.as_slice()),
        )
    }
}

/// Concatenates the byte representations of final token ids.
///
/// Returns `KototokError::InvalidTokenId` for ids outside `final_to_bytes`.
pub fn decode_bytes(final_to_bytes: &[Vec<u8>], ids: &[u32]) -> Result<Vec<u8>, KototokError> {
    let mut total = 0usize;
    for &id in ids {
        match final_to_bytes.get(id as usize) {
            Some(b) => total += b.len(),
            None => return Err(KototokError::InvalidTokenId(id)),
        }
    }
    let mut out = Vec::with_capacity(total);
    for &id in ids {
        out.extend_from_slice(&final_to_bytes[id as usize]);
    }
    Ok(out)
}

/// Decodes final token ids to a `String`; fails on invalid UTF-8 output.
pub fn decode(final_to_bytes: &[Vec<u8>], ids: &[u32]) -> Result<String, KototokError> {
    let bytes = decode_bytes(final_to_bytes, ids)?;
    Ok(String::from_utf8(bytes)?)
}

/// Decodes final token ids lossily, never failing.
/// Unknown ids are skipped.
pub fn decode_lossy(final_to_bytes: &[Vec<u8>], ids: &[u32]) -> String {
    let mut out = Vec::new();
    for &id in ids {
        if let Some(b) = final_to_bytes.get(id as usize) {
            out.extend_from_slice(b);
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub(crate) fn decode_bytes_table(
    final_to_bytes: &FinalByteTable<'_>,
    ids: &[u32],
) -> Result<Vec<u8>, KototokError> {
    let mut total = 0usize;
    for &id in ids {
        match final_to_bytes.get(id) {
            Some(b) => total += b.len(),
            None => return Err(KototokError::InvalidTokenId(id)),
        }
    }
    let mut out = Vec::with_capacity(total);
    for &id in ids {
        out.extend_from_slice(final_to_bytes.get(id).unwrap());
    }
    Ok(out)
}

pub(crate) fn decode_table(
    final_to_bytes: &FinalByteTable<'_>,
    ids: &[u32],
) -> Result<String, KototokError> {
    let bytes = decode_bytes_table(final_to_bytes, ids)?;
    Ok(String::from_utf8(bytes)?)
}

pub(crate) fn decode_lossy_table(final_to_bytes: &FinalByteTable<'_>, ids: &[u32]) -> String {
    let mut out = Vec::new();
    for &id in ids {
        if let Some(b) = final_to_bytes.get(id) {
            out.extend_from_slice(b);
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}
