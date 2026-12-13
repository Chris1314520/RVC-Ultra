//! Prints every tensor of a voice (name, dtype, shape, sum of the values as f64) and the
//! architecture, for comparison with `torch.load`.
//! pth_dump <voice.pth> [<dir>]: with a dir, also writes every weight-normalised layer folded
//! (`<name>.bin`, raw FP16) there.
use anyhow::Result;
use rvc_voice::{Architecture, Checkpoint};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let t = std::time::Instant::now();
    let ckpt = Checkpoint::read(args[0].as_ref())?;
    eprintln!("read in {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    let arch = Architecture::of(&ckpt)?;
    println!("arch {}", arch.graph_key());
    println!("version {} f0 {} sr {} n_spk {} upp {}", ckpt.version, ckpt.f0, arch.sample_rate, arch.n_spk, arch.upp());
    for (name, tensor) in &ckpt.weights {
        let sum: f64 = tensor.to_f32()?.iter().map(|&x| f64::from(x)).sum();
        println!("{name} {:?} {:?} {sum:.6}", tensor.dtype, tensor.shape);
    }
    if let Some(dir) = args.get(1) {
        std::fs::create_dir_all(dir)?;
        for name in ckpt.weights.keys().filter_map(|k| k.strip_suffix("_g")) {
            let folded = ckpt.weight(name)?;
            std::fs::write(std::path::Path::new(dir).join(format!("{name}.bin")), &folded.data)?;
        }
    }
    Ok(())
}
