//! Time the analysis networks at the sizes one realtime block gives them (development tool).
//!
//! block_bench <onnxruntime.dll> <models dir> [runs]
//!
//! For RMVPE, the whole and the split network, each in an analysis session (memory handed back
//! or kept) and a plain one; for HuBERT the same. Prints the median of `runs` calls after warm-up.

use anyhow::Result;
use rvc_engine::{Device, Engine, engine, hubert::Hubert, rmvpe::Rmvpe};
use std::{path::Path, time::Instant};

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn time(runs: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    for _ in 0..5 {
        f()?;
    }
    let mut ms = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t = Instant::now();
        f()?;
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(median(ms))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let engine = Engine::new(Path::new(&args[0]), Device::Cuda, engine::conv_search("heuristic")?)?;
    let dir = Path::new(&args[1]);
    let runs: usize = args.get(2).map_or(Ok(50), |r| r.parse())?;
    let tone = |n: usize| (0..n).map(|i| 0.1 * (i as f32 * 0.07).sin() + 0.05 * (i as f32 * 0.31).sin()).collect::<Vec<f32>>();

    for (file, label) in [("rmvpe_split_fp16.onnx", "split"), ("rmvpe_fp16.onnx", "whole")] {
        let path = dir.join(file);
        if !path.is_file() {
            continue;
        }
        for samples in [4960usize, 10080] {
            let audio = tone(samples);
            let mut rmvpe = Rmvpe::load(&engine, &path)?;
            let released = time(runs, || rmvpe.extract(&audio).map(drop))?;
            rmvpe.keep_memory();
            let kept = time(runs, || rmvpe.extract(&audio).map(drop))?;
            let t = rmvpe.timing;
            println!(
                "rmvpe {label:5} {samples:5} samples: released {released:6.2} ms, kept {kept:6.2} ms (last: mel {:.2} net {:.2} cpu {:.2})",
                t.mel.as_secs_f64() * 1e3,
                t.network.as_secs_f64() * 1e3,
                t.cpu.as_secs_f64() * 1e3
            );
        }
    }
    for file in ["hubert_v2_fp16.onnx"] {
        let audio = tone(45600);
        let mut hubert = Hubert::load(&engine, &dir.join(file))?;
        let released = time(runs, || hubert.extract(&audio).map(drop))?;
        hubert.keep_memory();
        let kept = time(runs, || hubert.extract(&audio).map(drop))?;
        println!("hubert 45600 samples: released {released:6.2} ms, kept {kept:6.2} ms");
    }
    Ok(())
}
