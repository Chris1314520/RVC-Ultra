//! Writing a converted take the way the dubbing workbench's Python worker does: optional
//! resampling to the chosen rate, the WebUI's peak rule, then WAV (natively) or FLAC / MP3 / M4A /
//! OGG (through ffmpeg).
//!
//! As in the WebUI, 24-bit WAV and FLAC come from the float result (scaled down only when it
//! peaks above 0.99) and everything else from the int16 one. The resampler is torchaudio's sinc
//! (the WebUI uses soxr), so a resampled take is close to, not identical with, the Python one.

use anyhow::{Context, Result, bail, ensure};
use rvc_audio::{Precision, Resampler, WavFormat, encode_wav, encode_wav_i16, level, write_wav, write_wav_i16};
use std::{
    io::Write,
    os::windows::process::CommandExt,
    path::Path,
    process::{Command, Stdio},
};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// An output file format of the workbench.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Wav,
    Flac,
    Mp3,
    M4a,
    Ogg,
}

impl Format {
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "wav" => Self::Wav,
            "flac" => Self::Flac,
            "mp3" => Self::Mp3,
            "m4a" => Self::M4a,
            "ogg" => Self::Ogg,
            other => bail!("不支持导出为 {other}。"),
        })
    }

    /// Lossy formats always take the int16 path.
    fn lossy(self) -> bool {
        matches!(self, Self::Mp3 | Self::M4a | Self::Ogg)
    }

    /// ffmpeg's encoder and muxer for the formats it writes.
    fn ffmpeg(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Wav => None,
            Self::Flac => Some(("flac", "flac")),
            Self::Mp3 => Some(("libmp3lame", "mp3")),
            Self::M4a => Some(("aac", "mp4")),
            Self::Ogg => Some(("libvorbis", "ogg")),
        }
    }
}

/// The rate a take is written at: the chosen one (0 = the voice's), raised to 48 kHz for a 40 kHz
/// MP3 / M4A, which have no 40 kHz.
pub fn output_rate(chosen: u32, voice_rate: u32, format: Format) -> u32 {
    let rate = if chosen == 0 { voice_rate } else { chosen };
    if rate == 40_000 && matches!(format, Format::Mp3 | Format::M4a) { 48_000 } else { rate }
}

/// The WebUI's `if tgt_sr != resample_sr >= 16000: librosa.resample(...)`, with torchaudio's sinc.
pub fn resample(audio: Vec<f32>, from: u32, to: u32) -> Result<Vec<f32>> {
    if from == to || to < 16_000 {
        return Ok(audio);
    }
    Ok(Resampler::new(from, to, Precision::F64)?.process(&audio))
}

/// Write `audio` (mono, at `rate`, before the peak rule) to `path`.
pub fn write(path: &Path, audio: &[f32], rate: u32, format: Format, bits: u8, ffmpeg: Option<&Path>) -> Result<()> {
    ensure!(bits == 16 || bits == 24, "位深只能是 16 或 24。");
    let pcm24 = bits == 24 && !format.lossy();
    let Some((codec, muxer)) = format.ffmpeg() else {
        return if pcm24 {
            write_wav(path, rate, 1, WavFormat::Pcm24, &level::output_float_for_pcm24(audio)?)
        } else {
            write_wav_i16(path, rate, 1, WavFormat::Pcm16, &level::output_int16(audio))
        };
    };
    let exe = ffmpeg.context("导出 FLAC / MP3 / M4A / OGG 需要 ffmpeg.exe，没有找到。")?;
    // A complete WAV in memory is ffmpeg's input: it carries the rate and the bit depth.
    let wav = if pcm24 {
        encode_wav(rate, 1, WavFormat::Pcm24, &level::output_float_for_pcm24(audio)?)?
    } else {
        encode_wav_i16(rate, 1, WavFormat::Pcm16, &level::output_int16(audio))?
    };
    let mut command = Command::new(exe);
    command
        .creation_flags(CREATE_NO_WINDOW)
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "wav", "-i", "pipe:0", "-c:a", codec]);
    if format.lossy() {
        command.args(["-b:a", "192k"]);
    }
    command.args(["-f", muxer]).arg(path).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped());
    let mut child = command.spawn().with_context(|| format!("无法启动 {}", exe.display()))?;
    let mut stdin = child.stdin.take().context("ffmpeg 输入管道不可用。")?;
    // ffmpeg reads while it writes; feed it from a thread so a full stderr pipe cannot stall us.
    let feeder = std::thread::spawn(move || stdin.write_all(&wav));
    let done = child.wait_with_output().context("ffmpeg 没有正常结束。")?;
    let fed = feeder.join().map_err(|_| anyhow::anyhow!("ffmpeg 输入线程出错。"))?;
    if !done.status.success() {
        bail!("ffmpeg 编码失败：{}", String::from_utf8_lossy(&done.stderr).trim());
    }
    fed.context("写给 ffmpeg 的音频没写完。")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_follow_the_python_worker() {
        assert_eq!(output_rate(0, 40_000, Format::Wav), 40_000);
        assert_eq!(output_rate(0, 40_000, Format::Mp3), 48_000);
        assert_eq!(output_rate(0, 40_000, Format::M4a), 48_000);
        assert_eq!(output_rate(0, 40_000, Format::Ogg), 40_000);
        assert_eq!(output_rate(44_100, 40_000, Format::Wav), 44_100);
        assert_eq!(output_rate(48_000, 32_000, Format::Flac), 48_000);
    }

    #[test]
    fn resampling_changes_the_length_by_the_ratio_and_skips_low_rates() {
        let audio = vec![0.25f32; 40_000];
        assert_eq!(resample(audio.clone(), 40_000, 48_000).unwrap().len(), 48_000);
        assert_eq!(resample(audio.clone(), 40_000, 40_000).unwrap().len(), 40_000);
        assert_eq!(resample(audio, 40_000, 8_000).unwrap().len(), 40_000);
    }

    #[test]
    fn wav_bit_depths_take_the_webui_paths() {
        let dir = std::env::temp_dir().join(format!("rvc-export-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let audio: Vec<f32> = (0..4000).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
        for bits in [16u8, 24] {
            let path = dir.join(format!("t{bits}.wav"));
            write(&path, &audio, 40_000, Format::Wav, bits, None).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(u16::from_le_bytes([bytes[34], bytes[35]]), u16::from(bits));
            assert_eq!(u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]), 40_000);
        }
        assert!(write(&dir.join("t.mp3"), &audio, 48_000, Format::Mp3, 16, None).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
