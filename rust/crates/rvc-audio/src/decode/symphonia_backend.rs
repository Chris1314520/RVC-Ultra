//! Pure-Rust decoding with symphonia 0.6 (wav, flac, mp3, ogg/vorbis, m4a/mp4 with aac or alac,
//! aiff, caf, mkv/webm with vorbis). Gapless decoding is enabled, so encoder delay and padding
//! recorded in the file (LAME/Xing tags, iTunSMPB-style edit lists) are trimmed.

use crate::AudioBuffer;
use anyhow::{Context, Result, anyhow, bail};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// Decode the first audio track of `path` to float32, channel-first, at the native rate.
pub fn decode_file(path: &std::path::Path) -> Result<AudioBuffer> {
    let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, stream, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| anyhow!("symphonia cannot open {}: {e}", path.display()))?;
    let track = format.default_track(TrackType::Audio).context("no audio track")?;
    let track_id = track.id;
    let params = track.codec_params.as_ref().and_then(|p| p.audio()).context("audio track has no codec parameters")?;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default().gapless(true))
        .map_err(|e| anyhow!("no symphonia decoder for this track: {e}"))?;

    let mut channels: Vec<Vec<f32>> = Vec::new();
    let mut rate = 0u32;
    let mut scratch: Vec<Vec<f32>> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => bail!("reading {}: {e}", path.display()),
        };
        if packet.track_id != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(buf) => buf,
            // A corrupt packet is skipped, as symphonia's own examples do.
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => bail!("decoding {}: {e}", path.display()),
        };
        let (packet_rate, packet_channels) = (decoded.spec().rate(), decoded.num_planes());
        if channels.is_empty() {
            (rate, channels) = (packet_rate, vec![Vec::new(); packet_channels]);
        } else if packet_rate != rate || packet_channels != channels.len() {
            bail!("stream parameters change mid-file in {}", path.display());
        }
        decoded.copy_to_vecs_planar::<f32>(&mut scratch);
        for (dst, src) in channels.iter_mut().zip(&scratch) {
            dst.extend_from_slice(src);
        }
    }
    if channels.is_empty() || channels[0].is_empty() {
        bail!("{} decoded to no audio", path.display());
    }
    Ok(AudioBuffer::new(rate, channels))
}
