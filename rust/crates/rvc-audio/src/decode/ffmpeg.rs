//! The `ffmpeg` subprocess fallback, mirroring `_decode_audio_ffmpeg` and `_load_audio_ffmpeg`
//! in `infer/audio.py`.
//!
//! The Python probes the stream with `ffprobe` and asks ffmpeg for raw `f32le` with the probed
//! rate and channel count. Here ffmpeg is asked for the same samples wrapped in a streamed WAV
//! (`-f wav -acodec pcm_f32le`, native rate and channels, nothing resampled or mixed), whose
//! header carries rate and channel count, so no `ffprobe` executable is needed. The first audio
//! stream is selected explicitly (`-map 0:a:0`), which is also what `ffprobe` reported.

use crate::AudioBuffer;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// A usable `ffmpeg` executable (the RVC kit ships one next to `runtime/`).
#[derive(Clone, Debug)]
pub struct Ffmpeg {
    exe: PathBuf,
}

impl Ffmpeg {
    pub fn new(exe: impl Into<PathBuf>) -> Self {
        Self { exe: exe.into() }
    }

    pub fn exe(&self) -> &Path {
        &self.exe
    }

    /// Decode the first audio stream at its native rate and channel count (all channels kept).
    pub fn decode_native(&self, path: &Path) -> Result<AudioBuffer> {
        let bytes = self.run(path, &["-map", "0:a:0", "-f", "wav", "-acodec", "pcm_f32le"])?;
        parse_streamed_wav_f32(&bytes).with_context(|| format!("ffmpeg output for {}", path.display()))
    }

    /// ffmpeg's own mono resample to `rate` (`_load_audio_ffmpeg(file, sr, force_mono=True)`),
    /// the CPU path of Ultra's loader: libswresample, not torchaudio's sinc kernel.
    pub fn decode_mono_resampled(&self, path: &Path, rate: u32) -> Result<Vec<f32>> {
        let rate = rate.to_string();
        let bytes =
            self.run(path, &["-map", "0:a:0", "-f", "wav", "-acodec", "pcm_f32le", "-ac", "1", "-ar", &rate])?;
        let mut audio = parse_streamed_wav_f32(&bytes)?;
        Ok(audio.channels.swap_remove(0))
    }

    fn run(&self, path: &Path, output_args: &[&str]) -> Result<Vec<u8>> {
        let mut command = Command::new(&self.exe);
        command
            .args(["-nostdin", "-hide_banner", "-v", "error", "-threads", "0", "-i"])
            .arg(path)
            .args(output_args)
            .arg("-")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let output = command.output().with_context(|| format!("run {}", self.exe.display()))?;
        if !output.status.success() || output.stdout.is_empty() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("ffmpeg failed on {} ({}): {}", path.display(), output.status, stderr.trim());
        }
        Ok(output.stdout)
    }
}

/// Parse the WAV ffmpeg streams to a pipe: 32-bit float PCM, data chunk of unknown length that
/// runs to the end of the stream.
fn parse_streamed_wav_f32(bytes: &[u8]) -> Result<AudioBuffer> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("not a WAV stream");
    }
    let (mut channels, mut rate, mut format_tag, mut bits) = (0usize, 0u32, 0u16, 0u16);
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let size = u32::from_le_bytes(bytes[at + 4..at + 8].try_into()?) as usize;
        let body = at + 8;
        match id {
            b"fmt " => {
                let fmt = bytes.get(body..body + 16).context("truncated fmt chunk")?;
                format_tag = u16::from_le_bytes([fmt[0], fmt[1]]);
                channels = usize::from(u16::from_le_bytes([fmt[2], fmt[3]]));
                rate = u32::from_le_bytes(fmt[4..8].try_into()?);
                bits = u16::from_le_bytes([fmt[14], fmt[15]]);
                if format_tag == 0xFFFE {
                    // WAVE_FORMAT_EXTENSIBLE: the real tag is the first two bytes of the sub-format GUID.
                    let tag = bytes.get(body + 24..body + 26).context("truncated extensible fmt chunk")?;
                    format_tag = u16::from_le_bytes([tag[0], tag[1]]);
                }
            }
            b"data" => {
                if format_tag != 3 || bits != 32 || channels == 0 || rate == 0 {
                    bail!("unexpected WAV format (tag {format_tag}, {bits} bit, {channels} ch, {rate} Hz)");
                }
                // A streamed data chunk has size 0 or 0xFFFFFFFF; take everything that follows.
                let end =
                    if size == 0 || size == u32::MAX as usize { bytes.len() } else { (body + size).min(bytes.len()) };
                let data = &bytes[body..end];
                let frames = data.len() / 4 / channels;
                let mut out = vec![Vec::with_capacity(frames); channels];
                for (n, sample) in data[..frames * channels * 4].chunks_exact(4).enumerate() {
                    out[n % channels].push(f32::from_le_bytes(sample.try_into()?));
                }
                if frames == 0 {
                    bail!("ffmpeg produced no samples");
                }
                return Ok(AudioBuffer::new(rate, out));
            }
            _ => {}
        }
        at = body + size + (size & 1);
    }
    bail!("WAV stream has no data chunk")
}
