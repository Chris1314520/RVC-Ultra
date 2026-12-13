//! `load_audio(path, 16000)` end to end against Ultra's CUDA float16 loader, and against its
//! CPU/ffmpeg loader (`RVC_AUDIO_FORCE_CPU=1`).

mod common;

use common::*;
use half::f16;
use rvc_audio::{LoadOptions, Precision, load_mono, resample_audio};

struct Stats {
    len: (usize, usize),
    identical: usize,
    max_abs: f32,
    max_ulp: u32,
}

/// Agreement of float16-valued signals (ulps are float16 steps).
fn stats(ours: &[f32], theirs: &[f32]) -> Stats {
    let n = ours.len().min(theirs.len());
    let mut s = Stats { len: (ours.len(), theirs.len()), identical: 0, max_abs: 0.0, max_ulp: 0 };
    for (&a, &b) in ours[..n].iter().zip(&theirs[..n]) {
        s.identical += usize::from(a.to_bits() == b.to_bits());
        s.max_abs = s.max_abs.max((a - b).abs());
        s.max_ulp = s.max_ulp.max(f16_ulps(f16::from_f32(a), f16::from_f32(b)));
    }
    s
}

#[test]
fn load_mono_matches_ultra_gpu_loader() {
    let ffmpeg = kit_ffmpeg();
    let options = ffmpeg.clone().map_or_else(LoadOptions::ultra_gpu, |f| LoadOptions::ultra_gpu().with_ffmpeg(f));
    for set in golden_sets() {
        for entry in set.array("files") {
            let name = entry["name"].as_str().unwrap();
            let format = entry["format"].as_str().unwrap();
            let path = set.dir.join(entry["file"].as_str().unwrap());
            let ultra = set.ref_npy(entry["ua16k"]["file"].as_str().unwrap()).f32s();
            if ffmpeg.is_none() && matches!(format, "opus" | "m4a" | "mp4") {
                continue;
            }

            // (1) the whole chain
            let loaded = load_mono(&path, 16_000, &options).unwrap_or_else(|e| panic!("{name}: {e:#}"));
            let whole = stats(&loaded.audio, &ultra);

            // (2) only the resampler: feed Ultra's own decoded samples through ours
            let decoded_ref = match entry["native"]["file"].as_str() {
                Some(file) => (set.ref_npy(file).channels_f32(), entry["native"]["rate"].as_u64().unwrap()),
                None => (
                    set.ref_npy(entry["ffnative"]["file"].as_str().unwrap()).channels_f32(),
                    entry["ffnative"]["rate"].as_u64().unwrap(),
                ),
            };
            let buffer = rvc_audio::AudioBuffer::new(decoded_ref.1 as u32, decoded_ref.0);
            let resampled = resample_audio(&buffer, 16_000, Precision::Fp16Compat, true).unwrap();
            let only_resample = stats(&resampled.channels[0], &ultra);

            eprintln!(
                "[{}] {name}: backend {:?}; whole chain: {} vs {} samples, {:.2}% identical, max {} fp16 ulp ({:.1e}); resampler only: {:.2}% identical, max {} ulp",
                set.label,
                loaded.backend,
                whole.len.0,
                whole.len.1,
                100.0 * whole.identical as f64 / whole.len.1 as f64,
                whole.max_ulp,
                whole.max_abs,
                100.0 * only_resample.identical as f64 / only_resample.len.1 as f64,
                only_resample.max_ulp
            );
            assert_eq!(only_resample.len.0, only_resample.len.1, "{name}: length from the resampler");
            assert!(
                only_resample.max_ulp <= 1 && only_resample.identical * 200 >= only_resample.len.1 * 199,
                "{name}: resampler only"
            );
            assert_eq!(whole.len.0, whole.len.1, "{name}: sample count of load_audio(path, 16000)");
            assert!(
                whole.max_ulp <= 2 || whole.max_abs < 2e-3,
                "{name}: whole chain {} ulp, {:.2e}",
                whole.max_ulp,
                whole.max_abs
            );
        }
    }
}

/// Ultra's CPU loader resamples with ffmpeg's libswresample, a different filter; the torchaudio-style
/// resampler is not expected to match it, only to be close in level and length.
#[test]
fn load_mono_is_close_to_ultra_cpu_loader() {
    let ffmpeg = kit_ffmpeg();
    let options = ffmpeg
        .clone()
        .map_or_else(|| LoadOptions::new(Precision::F32), |f| LoadOptions::new(Precision::F32).with_ffmpeg(f));
    for set in golden_sets().into_iter().take(1) {
        for entry in set.array("files") {
            let name = entry["name"].as_str().unwrap();
            let format = entry["format"].as_str().unwrap();
            if ffmpeg.is_none() && matches!(format, "opus" | "m4a" | "mp4") {
                continue;
            }
            let path = set.dir.join(entry["file"].as_str().unwrap());
            let cpu = set.ref_npy(entry["cpu16k"]["file"].as_str().unwrap()).f32s();
            let ours = load_mono(&path, 16_000, &options).unwrap().audio;
            let n = ours.len().min(cpu.len());
            let rms = |v: &[f32]| (v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
            eprintln!(
                "[{}] {name}: vs CPU/ffmpeg loader {} vs {} samples, max abs diff {:.3}, rms {:.4} vs {:.4}",
                set.label,
                ours.len(),
                cpu.len(),
                max_abs_diff(&ours[..n], &cpu[..n]),
                rms(&ours),
                rms(&cpu)
            );
            assert!((ours.len() as i64 - cpu.len() as i64).abs() <= 2, "{name}");
            // For stereo sources ffmpeg's `-ac 1` is not a channel mean: it sums the channels with
            // gain 0.7071 (about +3 dB on uncorrelated channels, +3 dB over the mean on dual-mono),
            // so only mono sources are comparable in level.
            if entry["channels"] == 1 {
                assert!((rms(&ours) / rms(&cpu) - 1.0).abs() < 0.01, "{name}");
            } else {
                eprintln!("    stereo: ffmpeg -ac 1 is {:.3}x the channel mean's rms", rms(&cpu) / rms(&ours));
            }
        }
    }
}
