//! Opening audio files: symphonia first, an `ffmpeg` subprocess for what it cannot open.
//!
//! RVC-Ultra's `load_audio` tries `torchaudio.load` (libsndfile) and, when that raises, decodes
//! with ffmpeg at the native rate (`_decode_audio_ffmpeg`). [`decode`] has the same shape with
//! symphonia in libsndfile's place.

pub mod ffmpeg;
pub mod symphonia_backend;

use crate::AudioBuffer;
use anyhow::{Context, Result};
pub use ffmpeg::Ffmpeg;
use std::path::Path;

/// Which decoder produced a [`Decoded`] buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Symphonia,
    Ffmpeg,
}

#[derive(Clone, Debug)]
pub struct Decoded {
    pub audio: AudioBuffer,
    pub backend: Backend,
}

/// Containers decoded through ffmpeg when it is available. Ultra sends these to ffmpeg too
/// (libsndfile cannot open them), and ffmpeg applies the MP4 edit list that drops the AAC encoder
/// delay; symphonia 0.6 does not, so its output starts with 1024 extra samples on files from
/// ffmpeg's own AAC encoder (measured against the kit's ffmpeg).
const FFMPEG_FIRST_EXTENSIONS: [&str; 7] = ["m4a", "m4b", "mp4", "m4v", "mov", "3gp", "3g2"];

fn prefers_ffmpeg(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| FFMPEG_FIRST_EXTENSIONS.iter().any(|known| e.eq_ignore_ascii_case(known)))
}

/// Decode `path` to channel-first float32 at its native sample rate and channel count.
///
/// Symphonia is tried first; if it fails and `ffmpeg` is given, ffmpeg decodes the file instead
/// (video containers, Opus, anything symphonia has no codec for). MP4-family files go to ffmpeg
/// first when it is given (see [`FFMPEG_FIRST_EXTENSIONS`]), with symphonia as the fallback.
/// Without ffmpeg the symphonia error is returned.
pub fn decode(path: &Path, ffmpeg: Option<&Ffmpeg>) -> Result<Decoded> {
    if let Some(audio) = ffmpeg.filter(|_| prefers_ffmpeg(path)).and_then(|tool| tool.decode_native(path).ok()) {
        return Ok(Decoded { audio, backend: Backend::Ffmpeg });
    }
    match symphonia_backend::decode_file(path) {
        Ok(audio) => Ok(Decoded { audio, backend: Backend::Symphonia }),
        Err(first) => match ffmpeg {
            None => Err(first),
            Some(tool) => {
                let audio = tool.decode_native(path).with_context(|| format!("symphonia failed first: {first:#}"))?;
                Ok(Decoded { audio, backend: Backend::Ffmpeg })
            }
        },
    }
}
