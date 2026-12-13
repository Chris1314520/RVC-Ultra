//! Output side against soundfile/libsndfile 1.2.2 and the numpy code in `Pipeline.pipeline` /
//! `vc_single`: 24-bit and 16-bit WAV byte for byte, float WAV payload, the peak rules.

mod common;

use common::*;
use rvc_audio::level;
use rvc_audio::wav::{WavFormat, encode_wav, encode_wav_i16, f32_to_pcm16, f32_to_pcm24};
use std::path::Path;

/// Locate the `data` chunk payload of a RIFF/WAVE file and list the chunk ids before it.
fn data_chunk(bytes: &[u8]) -> (&[u8], Vec<String>) {
    let mut at = 12;
    let mut ids = Vec::new();
    while at + 8 <= bytes.len() {
        let id = String::from_utf8_lossy(&bytes[at..at + 4]).to_string();
        let size = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        ids.push(id.clone());
        if id == "data" {
            return (&bytes[at + 8..at + 8 + size], ids);
        }
        at += 8 + size + (size & 1);
    }
    panic!("no data chunk");
}

fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn wav_files_match_libsndfile() {
    for set in golden_sets() {
        let write = &set.manifest["write"];
        let probe = set.npy(&format!("write/{}", write["input"].as_str().unwrap())).f32s();
        let probe_i16 = set.npy(&format!("write/{}", write["i16_input"].as_str().unwrap())).i16s();
        let rate = write["rate"].as_u64().unwrap() as u32;
        let mut checked = 0;
        for file in write["files"].as_array().unwrap() {
            let name = file["file"].as_str().unwrap();
            if name.ends_with(".flac") {
                continue; // FLAC encoding is not part of this crate
            }
            let theirs = read(&set.write_path(name));
            let channels: u16 = if name.contains("x2") { 2 } else { 1 };
            let format = match file["subtype"].as_str().unwrap() {
                "PCM_16" => WavFormat::Pcm16,
                "PCM_24" => WavFormat::Pcm24,
                _ => WavFormat::Float32,
            };
            let samples = &probe[..probe.len() / usize::from(channels) * usize::from(channels)];
            let ours = if file["dtype"] == "i16" {
                encode_wav_i16(rate, channels, format, &probe_i16).unwrap()
            } else {
                encode_wav(rate, channels, format, samples).unwrap()
            };
            if format == WavFormat::Float32 {
                // libsndfile adds a PEAK chunk carrying a timestamp; compare everything else.
                let (their_data, their_ids) = data_chunk(&theirs);
                let (our_data, our_ids) = data_chunk(&ours);
                assert_eq!(our_data, their_data, "{name}: float payload");
                assert_eq!(their_ids, ["fmt ", "fact", "PEAK", "data"], "{name}");
                assert_eq!(our_ids, ["fmt ", "fact", "data"], "{name}");
                assert_eq!(ours[8..48], theirs[8..48], "{name}: fmt and fact chunks");
            } else {
                assert_eq!(ours, theirs, "{name}: whole file, header included");
            }
            checked += 1;
        }
        eprintln!(
            "[{}] {checked} WAV files (PCM_24 / PCM_16 / FLOAT, mono + stereo, f32 / f64 / i16 sources) match soundfile; PCM ones byte for byte over {} samples",
            set.label,
            probe.len()
        );
        assert!(checked >= 10);
    }
}

#[test]
fn sample_conversion_corner_cases() {
    // libsndfile: lrint(x * 2^31) clipped to int32, then an arithmetic shift.
    assert_eq!(f32_to_pcm24(1.0), 8_388_607);
    assert_eq!(f32_to_pcm24(-1.0), -8_388_608);
    assert_eq!(f32_to_pcm24(1.5), 8_388_607);
    assert_eq!(f32_to_pcm24(-3.0), -8_388_608);
    assert_eq!(f32_to_pcm24(0.5), 4_194_304);
    assert_eq!(f32_to_pcm16(1.0), 32_767);
    assert_eq!(f32_to_pcm16(-1.0), -32_768);
    assert_eq!(f32_to_pcm16(0.5), 16_384);
    // the shift floors: a value just below a code point goes to the code point below
    assert_eq!(f32_to_pcm16(-1.0 / 65536.0), -1);
    assert_eq!(f32_to_pcm16(1.0 / 65536.0 - 1e-9), 0);
    // soundfile's answers for non-finite input
    assert_eq!(
        (f32_to_pcm24(f32::NAN), f32_to_pcm24(f32::INFINITY), f32_to_pcm24(f32::NEG_INFINITY)),
        (-8_388_608, 8_388_607, -8_388_608)
    );
    assert_eq!(
        (f32_to_pcm16(f32::NAN), f32_to_pcm16(f32::INFINITY), f32_to_pcm16(f32::NEG_INFINITY)),
        (-32_768, 32_767, -32_768)
    );
}

#[test]
fn peak_rules_match_numpy() {
    for set in golden_sets() {
        for rule in set.array("rules") {
            let name = rule["name"].as_str().unwrap();
            let audio = set.npy(&format!("write/{}", rule["input"].as_str().unwrap())).f32s();
            let int16 = set.npy(&format!("write/{}", rule["int16"].as_str().unwrap())).i16s();
            let pcm24f = set.npy(&format!("write/{}", rule["pcm24f"].as_str().unwrap())).f32s();
            let norm95 = set.npy(&format!("write/{}", rule["norm95"].as_str().unwrap())).f32s();

            assert_eq!(level::output_int16(&audio), int16, "{name}: int16 path (peak {})", rule["peak"]);
            let ours = level::output_float_for_pcm24(&audio).unwrap();
            assert!(ours.iter().zip(&pcm24f).all(|(a, b)| a.to_bits() == b.to_bits()), "{name}: float/pcm24 path");
            let mut normalised = audio.clone();
            level::normalize_input_peak(&mut normalised);
            assert!(
                normalised.iter().zip(&norm95).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{name}: vc_single 0.95 normalisation"
            );
        }
        eprintln!(
            "[{}] peak rules (0.95 input, 0.99 int16 and float paths) bit-identical on {} signals",
            set.label,
            set.array("rules").len()
        );
    }
}

#[test]
fn non_finite_audio_is_rejected_on_the_float_path() {
    assert!(level::output_float_for_pcm24(&[0.1, f32::NAN]).is_err());
    assert!(level::output_float_for_pcm24(&[0.1, f32::INFINITY]).is_err());
}

#[test]
fn hound_reads_what_we_write() {
    let samples: Vec<f32> = (0..2000).map(|i| (i as f32 * 0.01).sin() * 0.7).collect();
    for (format, bits) in [(WavFormat::Pcm16, 16), (WavFormat::Pcm24, 24), (WavFormat::Float32, 32)] {
        let bytes = encode_wav(32_000, 2, format, &samples).unwrap();
        let mut reader = hound::WavReader::new(std::io::Cursor::new(bytes)).unwrap();
        let spec = reader.spec();
        assert_eq!((spec.channels, spec.sample_rate, spec.bits_per_sample), (2, 32_000, bits));
        assert_eq!(reader.len() as usize, samples.len());
        if format == WavFormat::Float32 {
            let back: Vec<f32> = reader.samples::<f32>().map(Result::unwrap).collect();
            assert_eq!(back, samples);
        } else {
            let scale = (1_u64 << (bits - 1)) as f32;
            let back: Vec<i32> = reader.samples::<i32>().map(Result::unwrap).collect();
            assert!(back.iter().zip(&samples).all(|(&i, &f)| (i as f32 / scale - f).abs() <= 1.0 / scale));
        }
    }
}
