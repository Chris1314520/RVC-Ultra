//! The resampler against torchaudio 2.7.1 in the RVC kit runtime: kernels bit for bit, the float32
//! CPU `Resample`, and Ultra's float16 CUDA path (`_resample_tensor_gpu`).

mod common;

use common::*;
use half::f16;
use rvc_audio::resample::Kernel;
use rvc_audio::{Precision, Resampler, mix};

fn rates(case: &serde_json::Value) -> (u32, u32) {
    (case["orig"].as_u64().unwrap() as u32, case["new"].as_u64().unwrap() as u32)
}

#[test]
fn kernels_are_bit_exact() {
    for set in golden_sets() {
        for case in set.array("resample") {
            let (orig, new) = rates(&case);
            let width = |key: &str| case[key].as_u64().map(|w| w as usize);
            if let Some(file) = case["k32"].as_str() {
                let golden = set.resample_npy(file).f32s();
                let kernel = Kernel::build(orig, new, Precision::F32).unwrap();
                assert_eq!(Some(kernel.width), width("width"));
                let ours = kernel.dense();
                assert_eq!(ours.len(), golden.len());
                // Taps that torchaudio's clamp saturates are ~1e-17 there and dropped here.
                let mismatches = ours
                    .iter()
                    .zip(&golden)
                    .filter(
                        |&(&o, &g)| {
                            if g.abs() < 1e-12 { o.abs() >= 1e-12 } else { (o as f32).to_bits() != g.to_bits() }
                        },
                    )
                    .count();
                eprintln!("[{}] f32 kernel {orig}->{new}: {} taps, {mismatches} differ", set.label, golden.len());
                assert_eq!(mismatches, 0, "f32 kernel {orig}->{new}");
            }
            if let Some(file) = case["k16"].as_str() {
                let golden = set.resample_npy(file).f16s();
                let kernel = Kernel::build(orig, new, Precision::Fp16Compat).unwrap();
                assert_eq!(Some(kernel.width), width("width16"));
                let ours = kernel.dense();
                assert_eq!(ours.len(), golden.len());
                let mismatches = ours
                    .iter()
                    .zip(&golden)
                    .filter(|&(&o, &g)| {
                        f16::from_f32(o as f32).to_bits() != g.to_bits()
                            && !(g.to_f32().abs() < 1e-12 && o.abs() < 1e-12)
                    })
                    .count();
                eprintln!("[{}] fp16 kernel {orig}->{new}: {} taps, {mismatches} differ", set.label, golden.len());
                assert_eq!(mismatches, 0, "fp16 kernel {orig}->{new}");
            }
        }
    }
}

#[test]
fn channel_means_match() {
    for set in golden_sets() {
        for entry in set.array("means") {
            let x = set.resample_npy(entry["x"].as_str().unwrap()).channels_f32();
            let m16 = set.resample_npy(entry["m16"].as_str().unwrap()).f16s();
            let m32 = set.resample_npy(entry["m32"].as_str().unwrap()).f32s();
            let ours16 = mix::mean_fp16(&x);
            let ours32 = mix::mean_f32(&x);
            let bad16 = ours16.iter().zip(&m16).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let bad32 = ours32.iter().zip(&m32).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            eprintln!(
                "[{}] mean over {} channels: fp16 {bad16}/{} differ, f32 {bad32}/{} differ",
                set.label,
                x.len(),
                m16.len(),
                m32.len()
            );
            assert_eq!(bad16, 0, "fp16 mean, {} channels", x.len());
            if x.len() <= 4 {
                assert_eq!(bad32, 0, "f32 mean, {} channels", x.len());
            } else {
                // torch's CPU reduction regroups the sum for more channels (a few float32 steps where terms cancel).
                let worst = ours32.iter().zip(&m32).map(|(a, b)| f32_ulps(*a, *b)).max().unwrap();
                assert!(
                    worst <= 4 && bad32 * 100 <= m32.len(),
                    "f32 mean, {} channels: {bad32} differ, {worst} ulp",
                    x.len()
                );
            }
        }
    }
}

#[test]
fn f32_matches_torchaudio_cpu() {
    for set in golden_sets() {
        for case in set.array("resample") {
            let (orig, new) = rates(&case);
            let x = set.resample_npy(case["x"].as_str().unwrap()).channels_f32();
            let torch_cpu = set.resample_npy(case["r32"].as_str().unwrap()).f32s();
            let ours = Resampler::new(orig, new, Precision::F32).unwrap().process(&x[0]);
            assert_eq!(ours.len(), torch_cpu.len(), "output length {orig}->{new}");
            let diff = max_abs_diff(&ours, &torch_cpu);
            let peak = torch_cpu.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let mut line = format!(
                "[{}] f32 {orig}->{new}: {} samples, max abs diff vs torch CPU {diff:.2e} (peak {peak:.2})",
                set.label,
                ours.len()
            );
            if let Some(file) = case["r32cuda"].as_str() {
                let cuda = set.resample_npy(file).f32s();
                line += &format!("; torch CUDA fp32 differs from CPU by {:.2e}", max_abs_diff(&cuda, &torch_cpu));
            }
            eprintln!("{line}");
            let identical = ours.iter().zip(&torch_cpu).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            eprintln!("    {identical}/{} samples bit-identical", ours.len());
            assert!(diff < 3e-7, "{orig}->{new}: {diff}");
            // The wider-precision modes stay within the same band.
            let f64_mode = Resampler::new(orig, new, Precision::F64).unwrap().process(&x[0]);
            assert!(max_abs_diff(&f64_mode, &torch_cpu) < 1e-5);
        }
    }
}

#[test]
fn fp16_compat_matches_ultra_cuda() {
    for set in golden_sets() {
        for case in set.array("resample") {
            let (orig, new) = rates(&case);
            let x = set.resample_npy(case["x"].as_str().unwrap()).channels_f32();
            let mean_ref = set.resample_npy(case["mean16"].as_str().unwrap()).f16s();
            let ref16 = set.resample_npy(case["r16"].as_str().unwrap()).f16s();

            let mean = mix::mean_fp16(&x);
            assert!(mean.iter().zip(&mean_ref).all(|(a, b)| a.to_bits() == b.to_bits()), "fp16 channel mean");

            let resampler = Resampler::new(orig, new, Precision::Fp16Compat).unwrap();
            let ours = resampler.process_half(&mean);
            assert_eq!(ours.len(), ref16.len(), "output length {orig}->{new}");
            let ulps: Vec<u32> = ours.iter().zip(&ref16).map(|(a, b)| f16_ulps(*a, *b)).collect();
            let differing = ulps.iter().filter(|&&u| u != 0).count();
            let max_ulp = ulps.iter().copied().max().unwrap_or(0);
            let max_abs = ours.iter().zip(&ref16).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0, f32::max);
            eprintln!(
                "[{}] fp16 {orig}->{new}: {} samples, {differing} differ ({:.3}%), max {max_ulp} fp16 ulp, max abs {max_abs:.2e}",
                set.label,
                ours.len(),
                100.0 * differing as f64 / ours.len() as f64
            );
            assert!(max_ulp <= 1, "{orig}->{new}: {max_ulp} ulp");
            assert!(differing * 200 <= ours.len(), "{orig}->{new}: {differing} differ");
        }
    }
}
