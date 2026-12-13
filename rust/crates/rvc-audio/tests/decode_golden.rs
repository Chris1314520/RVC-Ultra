//! Decoding against what RVC-Ultra gets: `torchaudio.load` (libsndfile) and, for formats it cannot
//! open, ffmpeg at the native rate (`_decode_audio_ffmpeg`).

mod common;

use common::*;
use rvc_audio::decode::symphonia_backend;
use rvc_audio::{Backend, decode_file};
use std::path::Path;

struct Agreement {
    len_ours: usize,
    len_ref: usize,
    /// `ours[i] ~ reference[i + lag]`: positive when the reference carries extra leading samples.
    lag: i64,
    max_abs: f32,
}

/// Compare channel-first audio, searching a small lag so decoder delay differences show up as an
/// offset instead of as noise.
fn compare(ours: &[Vec<f32>], reference: &[Vec<f32>]) -> Agreement {
    let (a, b) = (&ours[0], &reference[0]);
    let reach = (a.len().min(b.len()) / 4).min(3000) as i64;
    let window = a.len().min(b.len()) as i64 - 2 * reach;
    let cost = |lag: i64| -> f64 {
        (reach..reach + window.max(1)).map(|i| f64::from((a[i as usize] - b[(i + lag) as usize]).abs())).sum()
    };
    let lag = (-reach..=reach).min_by(|&x, &y| cost(x).total_cmp(&cost(y))).unwrap();
    let mut max_abs = 0.0_f32;
    for (ca, cb) in ours.iter().zip(reference) {
        for (i, &v) in ca.iter().enumerate() {
            if let Some(&w) = usize::try_from(i as i64 + lag).ok().and_then(|j| cb.get(j)) {
                max_abs = max_abs.max((v - w).abs());
            }
        }
    }
    Agreement { len_ours: a.len(), len_ref: b.len(), lag, max_abs }
}

fn ext(path: &str) -> String {
    Path::new(path).extension().unwrap().to_string_lossy().to_lowercase()
}

#[test]
fn symphonia_matches_torchaudio() {
    for set in golden_sets() {
        for entry in set.array("files") {
            let name = entry["name"].as_str().unwrap();
            let format = entry["format"].as_str().unwrap();
            let path = set.dir.join(entry["file"].as_str().unwrap());
            // Ultra's own answer: torchaudio when it could open the file, otherwise ffmpeg.
            let (reference, source) = match entry["native"]["file"].as_str() {
                Some(file) => (set.ref_npy(file), "torchaudio"),
                None => (set.ref_npy(entry["ffnative"]["file"].as_str().unwrap()), "ffmpeg"),
            };
            let ref_channels = reference.channels_f32();
            let ref_rate = entry["native"]["rate"].as_u64().or(entry["ffnative"]["rate"].as_u64()).unwrap() as u32;
            let decoded = match symphonia_backend::decode_file(&path) {
                Ok(audio) => audio,
                Err(error) => {
                    eprintln!(
                        "[{}] {name}: symphonia cannot open it ({}): needs the ffmpeg fallback",
                        set.label,
                        error.to_string().lines().next().unwrap()
                    );
                    assert!(
                        matches!(ext(entry["file"].as_str().unwrap()).as_str(), "opus"),
                        "{name}: only Opus is expected to need the fallback"
                    );
                    continue;
                }
            };
            assert_eq!(decoded.sample_rate, ref_rate, "{name}: sample rate");
            assert_eq!(decoded.channel_count(), ref_channels.len(), "{name}: channels");
            let agreement = compare(&decoded.channels, &ref_channels);
            eprintln!(
                "[{}] {name} vs {source}: {} vs {} samples, lag {:+}, max abs diff {:.2e}",
                set.label, agreement.len_ours, agreement.len_ref, agreement.lag, agreement.max_abs
            );
            match format {
                // Lossless: the same samples, the same length, no delay.
                "wav16" | "wavf32" | "wav24" | "flac" | "aiff" => {
                    assert_eq!((agreement.len_ours, agreement.lag), (agreement.len_ref, 0), "{name}");
                    assert_eq!(agreement.max_abs, 0.0, "{name}: lossless formats decode bit-exactly");
                }
                // Lossy: different decoders agree to within codec noise once the delay is accounted for.
                // MP4-family files keep the AAC encoder delay (1024 samples here) that ffmpeg's edit-list
                // handling removes; see `decode_matches_ultra_whichever_backend` for the routed result.
                "m4a" | "mp4" => assert_eq!(agreement.lag, -1024, "{name}"),
                _ => {
                    assert_eq!(agreement.lag, 0, "{name}");
                    assert!(agreement.max_abs < 1e-5, "{name}: max abs diff {}", agreement.max_abs);
                }
            }
            if matches!(format, "m4a" | "mp4") {
                assert!(agreement.max_abs < 1e-5, "{name}: max abs diff {}", agreement.max_abs);
            }
        }
    }
}

#[test]
fn ffmpeg_fallback_matches_ultra_ffmpeg_decode() {
    let Some(ffmpeg) = kit_ffmpeg() else {
        eprintln!("kit ffmpeg not found; skipping");
        return;
    };
    for set in golden_sets() {
        for entry in set.array("files") {
            let name = entry["name"].as_str().unwrap();
            let path = set.dir.join(entry["file"].as_str().unwrap());
            let reference = set.ref_npy(entry["ffnative"]["file"].as_str().unwrap()).channels_f32();
            let decoded = ffmpeg.decode_native(&path).unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert_eq!(decoded.sample_rate as u64, entry["ffnative"]["rate"].as_u64().unwrap(), "{name}");
            assert_eq!(decoded.channels.len(), reference.len(), "{name}");
            let identical = decoded.channels == reference;
            eprintln!("[{}] {name}: ffmpeg subprocess == Ultra's _decode_audio_ffmpeg: {identical}", set.label);
            assert!(identical, "{name}: same ffmpeg, same command, same samples");
            // Opus is the one format torchaudio opens that symphonia cannot: how far apart are
            // libsndfile's and ffmpeg's Opus decodes?
            if let (true, Some(file)) = (entry["format"] == "opus", entry["native"]["file"].as_str()) {
                let torch = set.ref_npy(file).channels_f32();
                let agreement = compare(&decoded.channels, &torch);
                eprintln!(
                    "[{}] {name}: ffmpeg vs torchaudio (libsndfile) Opus: {} vs {} samples, lag {:+}, max abs diff {:.2e}",
                    set.label, agreement.len_ours, agreement.len_ref, agreement.lag, agreement.max_abs
                );
                assert!(agreement.max_abs < 1e-3, "{name}");
            }
        }
    }
}

/// `decode_file` with the kit ffmpeg reproduces Ultra's own `load_audio` front end: torchaudio's
/// samples where libsndfile opens the file, ffmpeg's where it does not.
#[test]
fn decode_matches_ultra_whichever_backend() {
    let Some(ffmpeg) = kit_ffmpeg() else {
        eprintln!("kit ffmpeg not found; skipping");
        return;
    };
    for set in golden_sets() {
        let mut routed_to_ffmpeg = Vec::new();
        for entry in set.array("files") {
            let name = entry["name"].as_str().unwrap();
            let format = entry["format"].as_str().unwrap();
            let path = set.dir.join(entry["file"].as_str().unwrap());
            let decoded = decode_file(&path, Some(&ffmpeg)).unwrap_or_else(|e| panic!("{name}: {e:#}"));
            let expected_backend =
                if matches!(format, "opus" | "m4a" | "mp4") { Backend::Ffmpeg } else { Backend::Symphonia };
            assert_eq!(decoded.backend, expected_backend, "{name}");
            if decoded.backend == Backend::Ffmpeg {
                routed_to_ffmpeg.push(name.to_string());
                // torchaudio could not open m4a/mp4; for Opus it can, and ffmpeg differs from libsndfile there.
                let reference = set.ref_npy(entry["ffnative"]["file"].as_str().unwrap()).channels_f32();
                assert_eq!(decoded.audio.channels, reference, "{name}: identical to _decode_audio_ffmpeg");
            }
        }
        eprintln!(
            "[{}] decoded by ffmpeg: {} files ({} ...)",
            set.label,
            routed_to_ffmpeg.len(),
            routed_to_ffmpeg.first().map_or("", String::as_str)
        );
    }
}

/// Without ffmpeg only Opus cannot be opened; everything else decodes with symphonia alone.
#[test]
fn decode_without_ffmpeg() {
    for set in golden_sets() {
        for entry in set.array("files") {
            let name = entry["name"].as_str().unwrap();
            let path = set.dir.join(entry["file"].as_str().unwrap());
            let result = decode_file(&path, None);
            assert_eq!(result.is_err(), entry["format"] == "opus", "{name}");
        }
    }
}
