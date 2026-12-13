//! `rvc live`: real-time voice conversion from the microphone to the speaker, or (`--simulate`)
//! a file through the same block path with per-block timing.
//!
//! rvc live --ort <onnxruntime.dll> --models <dir> --voices <dir> --ask
//! rvc live --ort <onnxruntime.dll> --models <dir> --voice <voice.pth> [--index <file>|--no-index]
//!     [--input <number|name>] [--output <number|name>] [--block 0.25] [--crossfade 0.05]
//!     [--extra 2.5] [--key 0] [--index-rate 0.75] [--rms-mix-rate 0.25] [--threshold -60]
//!     [--sid 0] [--device cuda|dml|cpu] [--seed N] [--templates <dir>]
//!     [--simulate <in.wav> [--out <out.wav>] [--rate 48000] [--fast]]
//! rvc live --list-devices
//!
//! `--models` holds `hubert_v2_fp16.onnx`, `hubert_v1_fp16.onnx` and `rmvpe_split_fp16.onnx`
//! (or give --hubert, --hubert-v1, --rmvpe one by one). The pitch model is RMVPE; --rmvpe picks
//! which file. Without --index the one beside the voice is used, as the workbench does.

mod args;
mod ask;
mod report;
pub(crate) mod voices;

use anyhow::{Context, Result};
use args::Args;
use rvc_audio::{LoadOptions, Precision, WavFormat, load_mono, write_wav};
use rvc_engine::{Device, Engine, engine};
use rvc_live::{
    model::{ModelFiles, RvcModel},
    processor::Processor,
    simulate::simulate,
    stream::{self, DeviceList, Devices, Meter},
};
use std::{
    io::Write,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let mut args = args::parse(args)?;
    if args.list_devices {
        return list_devices();
    }
    if args.ask {
        ask::fill(&mut args)?;
    }
    match args.simulate.clone() {
        Some(input) => run_file(&args, input),
        None => run_sound_card(&args),
    }
}

fn list_devices() -> Result<()> {
    let devices = DeviceList::read()?;
    for (title, names, default) in [("麦克风", &devices.inputs, &devices.default_input), ("喇叭", &devices.outputs, &devices.default_output)] {
        println!("{title}：");
        for (i, name) in names.iter().enumerate() {
            let mark = if default.as_ref() == Some(name) { "（默认）" } else { "" };
            println!("  {}. {name}{mark}", i + 1);
        }
    }
    Ok(())
}

/// The models of the voice, loaded into a path at `rate`.
fn open_processor(args: &Args, rate: u32) -> Result<Processor<RvcModel>> {
    let started = Instant::now();
    let voice = args.voice.clone().context("--voice is required (or --voices with --ask)")?;
    let in_models = |explicit: &Option<PathBuf>, name: &str| {
        explicit.clone().or_else(|| args.models.as_ref().map(|dir| dir.join(name)).filter(|p| p.is_file()))
    };
    let index = match &args.index {
        _ if args.no_index => None,
        Some(index) => Some(index.clone()),
        None => voices::index_beside(&voice),
    };
    let files = ModelFiles {
        templates: match &args.templates {
            Some(dir) => dir.clone(),
            None => crate::convert::default_templates()?,
        },
        hubert_v2: in_models(&args.hubert, "hubert_v2_fp16.onnx"),
        hubert_v1: in_models(&args.hubert_v1, "hubert_v1_fp16.onnx"),
        rmvpe: in_models(&args.rmvpe, "rmvpe_split_fp16.onnx"),
        index,
        voice,
    };
    let ort = args.ort.as_deref().context("--ort is required")?;
    let engine = Engine::new(ort, args.device, engine::conv_search("heuristic")?)?;
    println!("正在载入音色 {} …", files.voice.file_name().unwrap_or_default().to_string_lossy());
    println!("索引：{}", files.index.as_ref().and_then(|p| p.file_name()).map_or("不使用".into(), |n| n.to_string_lossy().into_owned()));
    let seed = args.seed.unwrap_or_else(clock_seed);
    let settings = rvc_live::model::Settings { key: args.model.key, index_rate: args.model.index_rate, sid: args.model.sid };
    let model = RvcModel::load(&engine, &files, settings, seed)?;
    let mut processor = Processor::new(model, rate, &args.path)?;
    if args.device == Device::Cuda {
        println!("正在预热显卡 …");
    }
    processor.prewarm()?;
    println!("载入完成，用时 {:.1} 秒。", started.elapsed().as_secs_f64());
    Ok(processor)
}

fn run_sound_card(args: &Args) -> Result<()> {
    let devices = Devices::open(args.input.as_deref(), args.output.as_deref())?;
    let mut processor = open_processor(args, devices.sample_rate())?;
    let options = stream::Options::default();
    let layout = *processor.layout();
    println!("\n麦克风：{}", devices.input_name());
    println!("喇叭：{}", devices.output_name());
    println!(
        "采样率 {} Hz，分块 {:.0} ms，变调 {:+}。",
        layout.sample_rate,
        layout.seconds(layout.block) * 1e3,
        args.model.key
    );
    println!("\n开始变声，直接说话。按回车停止。\n");

    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    std::thread::spawn(move || {
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
        flag.store(true, Ordering::Relaxed);
    });

    let mut shown = Instant::now();
    let mut worst = Meter::default();
    let mut slow = 0u64;
    let mut blocks = 0u64;
    let mut last = Meter::default();
    stream::run(&mut processor, &devices, &options, &stop, |meter| {
        blocks += 1;
        last = *meter;
        slow += u64::from(meter.compute_ms > meter.block_ms);
        worst.input_db = if worst.block_ms == 0.0 { meter.input_db } else { worst.input_db.max(meter.input_db) };
        worst.output_db = if worst.block_ms == 0.0 { meter.output_db } else { worst.output_db.max(meter.output_db) };
        worst.compute_ms = worst.compute_ms.max(meter.compute_ms);
        worst.block_ms = meter.block_ms;
        if shown.elapsed() >= Duration::from_secs(1) {
            print!(
                "\r输入 {:>4.0} dB  输出 {:>4.0} dB  换声 {:>3.0}/{:.0} ms  延迟约 {:>3.0} ms  卡顿 {}  丢块 {}   ",
                worst.input_db, worst.output_db, worst.compute_ms, meter.block_ms, meter.latency_ms, meter.gaps, meter.skipped
            );
            let _ = std::io::stdout().flush();
            worst = Meter::default();
            shown = Instant::now();
        }
    })?;
    println!(
        "\n\n已停止。共 {blocks} 块（约 {:.0} 秒）：换声比一块时长还慢的 {slow} 块，卡顿 {} 次，丢块 {} 块，最后的延迟约 {:.0} ms。",
        blocks as f64 * last.block_ms / 1e3,
        last.gaps,
        last.skipped,
        last.latency_ms
    );
    if slow + last.gaps + last.skipped == 0 {
        println!("全程没有卡顿和丢块。");
    }
    Ok(())
}

fn run_file(args: &Args, input: PathBuf) -> Result<()> {
    let loaded = load_mono(&input, args.rate, &LoadOptions::new(Precision::F32))
        .with_context(|| format!("reading {}", input.display()))?;
    let mut processor = open_processor(args, args.rate)?;
    let layout = *processor.layout();
    let seconds = layout.seconds(loaded.audio.len());
    println!("\n用文件模拟麦克风：{}（{seconds:.1} 秒，按 {} Hz）", input.display(), args.rate);
    println!("{}", if args.fast { "不按实时节奏，连续算。" } else { "按实时节奏算（和说话时一样，一块一块来）…" });
    let run = simulate(&mut processor, &loaded.audio, !args.fast, |model: &RvcModel| model.timing)?;
    report::print(&run, &layout, stream::Options::default().margin.as_secs_f64() * 1e3);
    if processor.model().index_skipped > 0 {
        println!("有 {} 块索引没查满邻居，按 Ultra 的做法这几块没用索引。", processor.model().index_skipped);
    }
    if let Some(out) = &args.out {
        // shifted back onto the input's timeline, so it lines up with the original
        write_wav(out, args.rate, 1, WavFormat::Pcm24, &run.aligned(loaded.audio.len()))?;
        println!("结果已写到 {}", out.display());
    }
    Ok(())
}

fn clock_seed() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}
