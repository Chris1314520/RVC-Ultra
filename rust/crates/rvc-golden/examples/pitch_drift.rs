//! Experiment: how much does a tiny relative pitch error change a long chunk's audio?
//! pitch_drift <ort.dll> <voice.pth> <templates dir> <recording dir> <chunk> <rel error>...
use anyhow::Result;
use rvc_engine::{Engine, engine, synth::{Conditioning, Noise, Synth}};
use rvc_golden::{logmel::log_mel_l1, recording::Recording};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let engine = Engine::new(std::path::Path::new(&a[0]), rvc_engine::Device::Cuda, engine::conv_search("heuristic")?)?;
    let voice = rvc_voice::Voice::open(std::path::Path::new(&a[1]), std::path::Path::new(&a[2]))?;
    let mut synth = Synth::load(&engine, &voice)?;
    let rec = Recording::open(std::path::Path::new(&a[3]))?;
    let c: usize = a[4].parse()?;
    let arr = |n: &str| rec.array(&format!("c{c}.{n}"));
    let phone = arr("synth.phone")?.to_f32();
    let pitch = arr("synth.pitch")?.to_i64()?;
    let pitchf = arr("synth.pitchf")?.to_f32();
    let (n0, n1) = (arr("noise.0")?.to_f32(), arr("noise.1")?.to_f32());
    let reference = arr("synth.output")?.to_f32();
    let pad = rec.usize("/pipeline/t_pad_tgt")?;
    let sr = synth.info().tgt_sr;
    for e in &a[5..] {
        let e: f32 = e.parse()?;
        let pf: Vec<f32> = pitchf.iter().map(|&x| x * (1.0 + e)).collect();
        let cond = Conditioning { phone: &phone, frames: pitch.len(), pitch: Some(&pitch), pitchf: Some(&pf), sid: 0 };
        let out = synth.synthesize(&cond, pad, Noise::Injected { acoustic: &n0, source: &n1 })?.audio;
        let n = out.len().min(reference.len());
        let (num, den): (f64, f64) = out[..n].iter().zip(&reference[..n]).fold((0.0, 0.0), |(a, b), (x, y)| (a + f64::from(x - y).powi(2), b + f64::from(*y).powi(2)));
        println!("rel error {e:e}: rel rms {:.3e} log-mel {:.4}", (num / den).sqrt(), log_mel_l1(&out, &reference, sr));
    }
    Ok(())
}
