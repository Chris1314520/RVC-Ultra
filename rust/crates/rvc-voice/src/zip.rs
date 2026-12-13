//! The zip container of `torch.save` (PyTorch 1.6+): every entry is stored uncompressed, so
//! reading one is finding its bytes. Only what such files use is supported: stored entries, the
//! classic end-of-central-directory record and its ZIP64 form.

use anyhow::{Context, Result, bail, ensure};
use std::{collections::HashMap, ops::Range};

const EOCD: u32 = 0x0605_4b50;
const EOCD64: u32 = 0x0606_4b50;
const EOCD64_LOCATOR: u32 = 0x0706_4b50;
const CENTRAL: u32 = 0x0201_4b50;
const LOCAL: u32 = 0x0403_4b50;

/// The entries of a zip archive held in memory.
pub struct Archive {
    bytes: Vec<u8>,
    entries: HashMap<String, Range<usize>>,
}

impl Archive {
    pub fn new(bytes: Vec<u8>) -> Result<Self> {
        let entries = read_directory(&bytes)?;
        Ok(Self { bytes, entries })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.entries.get(name).map(|range| &self.bytes[range.clone()])
    }
}

fn u16_at(b: &[u8], at: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(b.get(at..at + 2).context("zip truncated")?.try_into()?))
}

fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(b.get(at..at + 4).context("zip truncated")?.try_into()?))
}

fn u64_at(b: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(b.get(at..at + 8).context("zip truncated")?.try_into()?))
}

fn read_directory(b: &[u8]) -> Result<HashMap<String, Range<usize>>> {
    // the end record sits in the last 22 + 65535 (comment) bytes
    let search_from = b.len().saturating_sub(22 + 65535);
    let eocd = (search_from..b.len().saturating_sub(21))
        .rev()
        .find(|&at| u32_at(b, at).ok() == Some(EOCD))
        .context("not a zip file (no end of central directory)")?;
    let mut count = u64::from(u16_at(b, eocd + 10)?);
    let mut dir_offset = u64::from(u32_at(b, eocd + 16)?);
    if (count == 0xffff || dir_offset == 0xffff_ffff) && eocd >= 20 && u32_at(b, eocd - 20)? == EOCD64_LOCATOR {
        let at = usize::try_from(u64_at(b, eocd - 20 + 8)?)?;
        ensure!(u32_at(b, at)? == EOCD64, "bad ZIP64 end record");
        count = u64_at(b, at + 32)?;
        dir_offset = u64_at(b, at + 48)?;
    }

    let mut entries = HashMap::new();
    let mut at = usize::try_from(dir_offset)?;
    for _ in 0..count {
        ensure!(u32_at(b, at)? == CENTRAL, "bad central directory entry");
        let method = u16_at(b, at + 10)?;
        let mut size = u64::from(u32_at(b, at + 20)?);
        let (name_len, extra_len, comment_len) = (u16_at(b, at + 28)? as usize, u16_at(b, at + 30)? as usize, u16_at(b, at + 32)? as usize);
        let mut local = u64::from(u32_at(b, at + 42)?);
        let name = std::str::from_utf8(b.get(at + 46..at + 46 + name_len).context("zip truncated")?)?.to_string();
        // ZIP64 extra field: the 64-bit values replace the 0xffffffff ones, in order
        let extra = b.get(at + 46 + name_len..at + 46 + name_len + extra_len).context("zip truncated")?;
        let mut e = 0;
        while e + 4 <= extra.len() {
            let (id, len) = (u16_at(extra, e)?, u16_at(extra, e + 2)? as usize);
            if id == 1 {
                let mut f = e + 4;
                let uncompressed_is_64 = u32_at(b, at + 24)? == 0xffff_ffff;
                if uncompressed_is_64 {
                    f += 8; // uncompressed size (stored: same as compressed)
                }
                if size == 0xffff_ffff {
                    size = u64_at(extra, f)?;
                    f += 8;
                }
                if local == 0xffff_ffff {
                    local = u64_at(extra, f)?;
                }
            }
            e += 4 + len;
        }
        if method != 0 {
            bail!("zip entry {name} is compressed (method {method}); torch.save writes stored entries");
        }
        let local = usize::try_from(local)?;
        ensure!(u32_at(b, local)? == LOCAL, "bad local header for {name}");
        let start = local + 30 + u16_at(b, local + 26)? as usize + u16_at(b, local + 28)? as usize;
        let end = start + usize::try_from(size)?;
        ensure!(end <= b.len(), "zip entry {name} runs past the end of the file");
        entries.insert(name, start..end);
        at += 46 + name_len + extra_len + comment_len;
    }
    Ok(entries)
}
