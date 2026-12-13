//! Try ONNX Runtime's CUDA Graph on the analysis networks at one realtime block's sizes
//! (development tool).
//!
//! graph_bench <onnxruntime.dll> <models dir> [runs]
//!
//! RVC-Ultra's realtime path is fast because PyTorch replays its networks as CUDA graphs: at a
//! block's sizes the kernels are tiny and launching them costs more than running them. This times
//! each network three ways: a plain run with host tensors (what `rvc live` does), and a run of a
//! session with fixed shapes and CUDA Graph on, its input and outputs bound once to device memory,
//! with and without the host copies around it.

use anyhow::{Context, Result, bail};
use half::f16;
use ort::{
    ep,
    memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
    session::Session,
    value::{DynTensor, Tensor, TensorElementType, ValueType},
};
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

fn cuda(graph: bool) -> ep::ExecutionProviderDispatch {
    ep::CUDA::default()
        .with_device_id(0)
        .with_cuda_graph(graph)
        .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic)
        .build()
        .error_on_failure()
}

/// A host tensor of `shape` filled with a small signal, of the input's element type.
fn host_input(ty: TensorElementType, shape: &[usize], phase: f32) -> Result<DynTensor> {
    let n: usize = shape.iter().product();
    let signal = (0..n).map(|i| 0.1 * ((i as f32 + phase) * 0.07).sin() + 0.05 * ((i as f32) * 0.31).sin());
    Ok(match ty {
        TensorElementType::Float32 => Tensor::from_array((shape.to_vec(), signal.collect::<Vec<f32>>()))?.upcast(),
        TensorElementType::Float16 => Tensor::from_array((shape.to_vec(), signal.map(f16::from_f32).collect::<Vec<_>>()))?.upcast(),
        other => bail!("input type {other:?} not handled"),
    })
}

fn trial(env: &ort::environment::Environment, model: &Path, shape: &[usize], read_back: &[&str], runs: usize) -> Result<()> {
    if !model.is_file() {
        return Ok(());
    }
    println!("{}", model.file_name().unwrap().to_string_lossy());
    let mut plain = Session::builder(env)?.with_execution_providers([cuda(false)]).map_err(ort::Error::<()>::from)?.commit_from_file(model)?;
    let input_name = plain.inputs()[0].name().to_string();
    let ValueType::Tensor { ty, shape: declared, dimension_symbols } = plain.inputs()[0].dtype().clone() else { bail!("input is not a tensor") };
    println!("  input {input_name} {ty:?} {:?} {:?}", &*declared, &*dimension_symbols);
    for o in plain.outputs() {
        println!("  output {} {:?}", o.name(), o.dtype());
    }

    // plain: host tensors in and out, as rvc live runs it
    let mut phase = 0.0;
    let plain_ms = time(runs, || {
        phase += 1.0;
        let x = host_input(ty, shape, phase)?;
        let out = plain.run(ort::inputs![input_name.as_str() => x])?;
        for name in read_back {
            std::hint::black_box(out[*name].try_extract_tensor::<f32>().or_else(|_| out[*name].try_extract_tensor::<f16>().map(|(s, _)| (s, &[][..])))?);
        }
        Ok(())
    })?;
    // output shapes at this size, for the bound buffers
    let probe = host_input(ty, shape, 0.0)?;
    let out = plain.run(ort::inputs![input_name.as_str() => probe])?;
    let outputs: Vec<(String, TensorElementType, Vec<usize>)> = out
        .iter()
        .map(|(name, v)| {
            let ValueType::Tensor { ty, shape, .. } = v.dtype().clone() else { unreachable!() };
            (name.to_string(), ty, shape.iter().map(|&d| d as usize).collect())
        })
        .collect();
    drop(out);
    let wanted: Vec<String> = match read_back {
        [] => vec![outputs[0].0.clone()],
        names => names.iter().map(|n| n.to_string()).collect(),
    };

    // fixed shapes, so that shape arithmetic folds away and nothing is left on the CPU
    let mut builder = Session::builder(env)?.with_execution_providers([cuda(true)]).map_err(ort::Error::<()>::from)?;
    for (symbol, &size) in dimension_symbols.iter().zip(shape) {
        if !symbol.is_empty() {
            builder = builder.with_dimension_override(symbol, size as i64).map_err(ort::Error::<()>::from)?;
        }
    }
    let mut graph = builder.commit_from_file(model).context("CUDA Graph session")?;
    let device = Allocator::new(&graph, MemoryInfo::new(AllocationDevice::CUDA, 0, AllocatorType::Device, MemoryType::Default)?)?;
    let mut x_dev = DynTensor::new(&device, ty, shape.to_vec())?;
    host_input(ty, shape, 0.0)?.copy_into(&mut x_dev)?;
    let mut binding = graph.create_binding()?;
    binding.bind_input(input_name.as_str(), &x_dev)?;
    let mut host_out = Vec::new();
    // only the outputs read back: the split RMVPE also hands out its BiGRU weights, which are
    // read once and whose copy cannot be captured
    for (name, ty, shape) in outputs.iter().filter(|(name, ..)| wanted.contains(name)) {
        binding.bind_output(name.clone(), DynTensor::new(&device, *ty, shape.clone())?)?;
        host_out.push((name.clone(), DynTensor::new(&Allocator::default(), *ty, shape.clone())?));
    }
    let graph_only = time(runs, || {
        graph.run_binding(&binding)?;
        binding.synchronize_outputs()?;
        Ok(())
    })?;
    let mut phase = 0.0;
    let graph_ms = time(runs, || {
        phase += 1.0;
        host_input(ty, shape, phase)?.copy_into(&mut x_dev)?;
        let out = graph.run_binding(&binding)?;
        for (name, host) in host_out.iter_mut() {
            out[name.as_str()].view().downcast::<ort::value::DynTensorValueType>()?.copy_into(&mut *host)?;
        }
        Ok(())
    })?;
    println!("  plain {plain_ms:6.2} ms | CUDA Graph with copies {graph_ms:6.2} ms, graph alone {graph_only:6.2} ms");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let env = ort::init_from(&args[0])?.build()?;
    let dir = Path::new(&args[1]);
    let runs: usize = args.get(2).map_or(Ok(50), |r| r.parse())?;
    // one 0.25 s block at 48 kHz: RMVPE sees 4960 samples (32 mel frames), HuBERT the whole buffer
    for (file, shape, read_back) in [
        ("rmvpe_split_fp16.onnx", &[1usize, 128, 32][..], &["gates"][..]),
        ("rmvpe_fp16.onnx", &[1, 128, 32], &[]),
        ("hubert_v2_fp16.onnx", &[1, 44960], &[]),
    ] {
        if let Err(err) = trial(&env, &dir.join(file), shape, read_back, runs) {
            println!("  failed: {err:#}");
        }
    }
    Ok(())
}
