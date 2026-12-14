//! Compare CPU-side preparation independently of ONNX, synthesis and the GPU.
//! Usage: load_probe <templates> <voice.pth | voice.index> ...
use anyhow::{Context, Result};
use rvc_engine::convert::Retrieval;
use rvc_voice::{DType, Voice};
use std::{
    hash::{DefaultHasher, Hasher},
    path::PathBuf,
    time::Instant,
};
fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let templates = args.next().context("templates")?;
    for file in args {
        let mut digest = DefaultHasher::new();
        let t = Instant::now();
        let mut half_bytes = 0usize;
        let mut tensor_bytes = 0usize;
        let elapsed;
        if file
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("pth"))
        {
            let v = Voice::open(&file, &templates)?;
            let a = v.template.acoustic.fill(&v.checkpoint)?;
            let b = v.template.vocoder.fill(&v.checkpoint)?;
            elapsed = t.elapsed();
            digest.write(&a);
            digest.write(&b);
            for tensor in v.checkpoint.weights.values() {
                tensor_bytes += tensor.data.len();
                if tensor.dtype == DType::F16 {
                    half_bytes += tensor.data.len();
                }
            }
        } else {
            let r = Retrieval::read(&file)?;
            elapsed = t.elapsed();
            // One frame at a time so a short list does not mask all other queries.
            for i in 0..20 {
                let features: Vec<_> = (0..r.dim())
                    .map(|k| (((k + 53 * i) as f32) * 0.042).sin() * 0.1)
                    .collect();
                if let Some(mix) = r.mix_if_complete(&features)? {
                    digest.write_u8(1);
                    for f in mix {
                        digest.write_u32(f.to_bits());
                    }
                } else {
                    digest.write_u8(0);
                }
            }
            std::hint::black_box(&r);
        }
        println!(
            "{}",
            serde_json::json!({"file":file.file_name().unwrap().to_string_lossy(),"ms":elapsed.as_secs_f64()*1000.0,"digest":format!("{:016x}",digest.finish()),"fp16":half_bytes,"data":tensor_bytes})
        );
    }
    Ok(())
}
