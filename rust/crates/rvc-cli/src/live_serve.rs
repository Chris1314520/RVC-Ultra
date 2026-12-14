//! `rvc live-serve`: the dubbing workbench's 实时变声 page, in place of its `live.py`.
//!
//! rvc live-serve --ort <onnxruntime.dll> --hubert <hubert_v2.onnx> [--hubert-v1 <hubert_v1.onnx>]
//!     [--rmvpe <rmvpe.onnx>] [--templates <dir>] [--index-root <dir>]... [--device cuda|dml|cpu]
//!
//! The protocol is `live.py`'s: one JSON request per line on stdin
//!
//!   {"action": "devices"}                       the sound devices, as one host API (WASAPI)
//!   {"action": "start", model, index, autoIndex, options: {pitch, indexRate, method, rms},
//!                       live: {input, output, threshold, blockTime, bypass, ...}}
//!   {"action": "update", pitch | indexRate | rms | threshold | bypass | method | ...Denoise}
//!   {"action": "stop"}
//!
//! and events as JSON lines on stdout: `devices`, `state` (loading with a `stage` / running /
//! stopped, maybe with an `error`), `meter` (once per block), `tuned` and `notice`. Logs go to
//! stderr. The last voice stays loaded between starts. Pitch is RMVPE.
#[path = "routing.rs"]
mod routing;
use crate::live::voices;
use anyhow::{Context, Result, bail};
use rvc_engine::{Device, Engine, engine};
use rvc_live::{
    layout::BlockTiming,
    model::{ModelFiles, RvcModel, Settings},
    processor::{PathSettings, Processor},
    stream::{self, DeviceList, Devices, Meter},
};
use serde_json::{Value, json};
use std::{
    io::{BufRead, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::Instant,
};

const HOST_API: &str = "Windows WASAPI";
/// Blocks after which the measured delay replaces the estimate shown at start.
const SETTLE_BLOCKS: u64 = 8;

struct Paths {
    ort: PathBuf,
    hubert_v2: PathBuf,
    hubert_v1: Option<PathBuf>,
    rmvpe: Option<PathBuf>,
    templates: Option<PathBuf>,
    index_roots: Vec<PathBuf>,
    device: Device,
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Paths> {
    let (mut ort, mut hubert_v2, mut hubert_v1, mut rmvpe, mut templates) = (None, None, None, None, None);
    let (mut index_roots, mut device) = (Vec::new(), Device::Cuda);
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--ort" => ort = Some(PathBuf::from(value()?)),
            "--hubert" => hubert_v2 = Some(PathBuf::from(value()?)),
            "--hubert-v1" => hubert_v1 = Some(PathBuf::from(value()?)),
            "--rmvpe" => rmvpe = Some(PathBuf::from(value()?)),
            "--templates" => templates = Some(PathBuf::from(value()?)),
            "--index-root" => index_roots.push(PathBuf::from(value()?)),
            "--device" => device = Device::parse(&value()?)?,
            other => bail!("unknown option {other}"),
        }
    }
    Ok(Paths {
        ort: ort.context("--ort is required")?,
        hubert_v2: hubert_v2.context("--hubert is required")?,
        hubert_v1,
        rmvpe,
        templates,
        index_roots,
        device,
    })
}

fn send(event: &str, fields: Value) {
    let mut message = json!({ "event": event });
    if let (Some(message), Some(fields)) = (message.as_object_mut(), fields.as_object()) {
        message.extend(fields.clone());
    }
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{message}");
    let _ = out.flush();
}

fn state(state: &str, fields: Value) {
    let mut fields = fields;
    if let Some(map) = fields.as_object_mut() {
        map.insert("state".into(), state.into());
    }
    send("state", fields);
}

fn friendly(error: &anyhow::Error) -> String {
    let text = format!("{error:#}");
    let lower = text.to_lowercase();
    if lower.contains("out of memory") || lower.contains("failed to allocate") {
        return "显存不足。关掉正在占用显卡的程序（例如 Blender、游戏）后再开始。".into();
    }
    if lower.contains("no audio from the microphone") {
        return "麦克风 5 秒没有声音传进来（可能被拔掉或被别的程序独占）。换个设备后重新开始。".into();
    }
    if lower.contains("sound card stopped") || lower.contains("opening the microphone") || lower.contains("opening the speaker") {
        return format!("声卡打不开或断开了（{text}）。换一个设备再试。");
    }
    text
}

/// Changes waiting for the converting thread, applied before its next block.
#[derive(Default)]
struct Pending {
    route: Value,
    key: Option<f64>,
    index_rate: Option<f64>,
    rms: Option<f64>,
    threshold: Option<f64>,
    bypass: Option<bool>,
}

impl Pending {
    fn apply(&mut self, processor: &mut Processor<RvcModel>) {
        if let Some(key) = self.key.take() {
            processor.model_mut().settings.key = key;
        }
        if let Some(rate) = self.index_rate.take() {
            processor.model_mut().settings.index_rate = rate.clamp(0.0, 1.0);
        }
        if let Some(rms) = self.rms.take() {
            processor.set_rms_mix_rate(rms);
        }
        if let Some(threshold) = self.threshold.take() {
            processor.set_threshold(threshold);
        }
        if let Some(bypass) = self.bypass.take() {
            processor.set_bypass(bypass);
        }
    }
}

/// A voice on the graphics card and what it was loaded from.
struct Loaded {
    voice: PathBuf,
    index: Option<PathBuf>,
    model: RvcModel,
}

/// The stream while it runs; its thread hands the voice back when it ends.
struct Running {
    stop: Arc<AtomicBool>,
    pending: Arc<Mutex<Pending>>,
    latency_ms: Arc<Mutex<f64>>,
    thread: JoinHandle<Option<Loaded>>,
}

struct Server {
    paths: Paths,
    engine: Option<Engine>,
    loaded: Option<Loaded>,
    running: Option<Running>,
}

fn number(value: Option<&Value>) -> Option<f64> {
    value.and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
}

fn text(value: Option<&Value>) -> &str {
    value.and_then(Value::as_str).unwrap_or_default()
}

/// A device name the window remembers, matched to what cpal calls it now: exact, then by part
/// of the name either way round. `None`: the system default.
fn match_device(names: &[String], wanted: &str) -> Option<String> {
    let wanted = wanted.trim();
    if wanted.is_empty() {
        return None;
    }
    let lower = wanted.to_lowercase();
    names.iter().find(|n| *n == wanted).or_else(|| {
        names.iter().find(|n| {
            let n = n.to_lowercase();
            n.contains(&lower) || lower.contains(&n)
        })
    }).cloned()
}

impl Server {
    fn devices(&self) -> Result<()> {
        let list = DeviceList::read()?;
        send("devices", json!({
            "hostApis": [{
                "name": HOST_API,
                "inputs": list.inputs,
                "outputs": list.outputs,
                "defaultInput": list.default_input.unwrap_or_default(),
                "defaultOutput": list.default_output.unwrap_or_default(),
            }],
            "preferred": HOST_API,
        }));
        Ok(())
    }

    /// Stop the stream, if any, and take the voice back.
    fn halt(&mut self) -> bool {
        let Some(running) = self.running.take() else { return false };
        running.stop.store(true, Ordering::Relaxed);
        if let Ok(Some(loaded)) = running.thread.join() {
            self.loaded = Some(loaded);
        }
        true
    }

    fn index_for(&self, voice: &Path, request: &Value) -> Option<PathBuf> {
        let given = text(request.get("index"));
        if !given.is_empty() {
            return Some(PathBuf::from(given));
        }
        if !request.get("autoIndex").and_then(Value::as_bool).unwrap_or(true) {
            return None;
        }
        voices::index_beside(voice).or_else(|| crate::serve::find_index(&self.paths.index_roots, &voice.to_string_lossy()))
    }

    fn load(&mut self, voice: &Path, index: Option<PathBuf>, settings: Settings) -> Result<(Loaded, bool, String)> {
        if let Some(loaded) = self.loaded.take() {
            if loaded.voice == voice && loaded.index == index {
                let mut loaded = loaded;
                loaded.model.settings = settings;
                return Ok((loaded, false, String::new()));
            }
            drop(loaded); // one voice on the card at a time
        }
        if self.engine.is_none() {
            state("loading", json!({ "stage": "载入 Rust 引擎" }));
            self.engine = Some(Engine::new(&self.paths.ort, self.paths.device, engine::conv_search("heuristic")?)?);
        }
        state("loading", json!({ "stage": "载入音色" }));
        let engine = self.engine.as_ref().expect("engine loaded");
        let files = |index: Option<PathBuf>| ModelFiles {
            voice: voice.to_path_buf(),
            templates: self.paths.templates.clone().unwrap_or_default(),
            hubert_v2: Some(self.paths.hubert_v2.clone()),
            hubert_v1: self.paths.hubert_v1.clone(),
            rmvpe: self.paths.rmvpe.clone(),
            index,
        };
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        let copy = |s: &Settings| Settings { key: s.key, index_rate: s.index_rate, sid: s.sid };
        match RvcModel::load(engine, &files(index.clone()), copy(&settings), seed) {
            Ok(model) => Ok((Loaded { voice: voice.to_path_buf(), index, model }, true, String::new())),
            // a broken index must not cost the whole voice
            Err(error) if index.is_some() => {
                eprintln!("[实时变声] 索引不可用：{error:#}");
                let model = RvcModel::load(engine, &files(None), settings, seed).context("音色载入失败")?;
                Ok((Loaded { voice: voice.to_path_buf(), index: None, model }, true, "索引读不出来，这次先不用索引。".into()))
            }
            Err(error) => Err(error.context("音色载入失败")),
        }
    }

    fn start(&mut self, request: &Value) -> Result<()> {
        self.halt();
        let options = request.get("options").cloned().unwrap_or_default();
        let live = request.get("live").cloned().unwrap_or_default();
        let voice = PathBuf::from(text(request.get("model")));
        if !voice.is_absolute() || !voice.is_file() || !voice.extension().is_some_and(|e| e.eq_ignore_ascii_case("pth")) {
            bail!("还没有选音色。先在左边选一个 .pth 音色。");
        }
        let index = self.index_for(&voice, request);
        let settings = Settings {
            key: number(options.get("pitch")).unwrap_or(0.0),
            index_rate: number(options.get("indexRate")).unwrap_or(0.75).clamp(0.0, 1.0),
            sid: 0,
        };
        let (loaded, reloaded, mut note) = self.load(&voice, index, settings)?;
        let method_wanted = text(options.get("method")).to_owned();
        let mut notes = vec![];
        if !note.is_empty() {
            notes.push(std::mem::take(&mut note));
        }

        eprintln!(
            "[实时变声] 音色 {} · 索引 {} · {}",
            voice.display(),
            loaded.index.as_ref().map_or("无".into(), |p| p.display().to_string()),
            if reloaded { "重新载入" } else { "沿用上一个" }
        );

        let path = PathSettings {
            timing: BlockTiming { block: number(live.get("blockTime")).unwrap_or(0.25).clamp(0.08, 1.0), ..BlockTiming::default() },
            threshold_db: number(live.get("threshold")).unwrap_or(-60.0),
            rms_mix_rate: number(options.get("rms")).unwrap_or(0.25).clamp(0.0, 1.0),
        };
        let bypass = live.get("bypass").and_then(Value::as_bool).unwrap_or(false);
        let list = DeviceList::read()?;
        let input = match_device(&list.inputs, text(live.get("input")));
        let output = match_device(&list.outputs, text(live.get("output")));
        for (wanted, found, what) in [(text(live.get("input")), &input, "麦克风"), (text(live.get("output")), &output, "输出设备")] {
            if !wanted.trim().is_empty() && found.is_none() {
                notes.push(format!("没找到{what}“{wanted}”，先用系统默认的。"));
            }
        }

        state("loading", json!({ "stage": "打开声卡" }));
        let stop = Arc::new(AtomicBool::new(false));
        let pending = Arc::new(Mutex::new(Pending { route: live.clone(), bypass: Some(bypass), ..Pending::default() }));
        let latency_ms = Arc::new(Mutex::new(0.0));
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();
        let index_name = loaded.index.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
        let running_fields = json!({
            "hostApi": HOST_API, "method": "rmvpe", "methodWanted": method_wanted, "index": index_name,
            "note": notes.join(" "), "model": voice.display().to_string(), "reloaded": reloaded,
        });
        let thread = {
            let (stop, pending, latency_ms) = (stop.clone(), pending.clone(), latency_ms.clone());
            std::thread::spawn(move || stream_thread(loaded, input, output, path, running_fields, stop, pending, latency_ms, ready_tx))
        };
        // wait until the stream runs (or fails to open), as live.py does before answering
        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                if let Ok(Some(loaded)) = thread.join() {
                    self.loaded = Some(loaded);
                }
                return Err(error);
            }
            Err(_) => {
                let _ = thread.join();
                bail!("实时变声线程意外退出。");
            }
        }
        self.running = Some(Running { stop, pending, latency_ms, thread });
        Ok(())
    }

    fn update(&mut self, request: &Value) {
        let Some(running) = &self.running else { return };
        if let Ok(mut pending) = running.pending.lock() {
            for key in ["inputDenoise","outputDenoise","send","monitor","monitorVolume","record"]{
                if let Some(v)=request.get(key){pending.route[key]=v.clone();}
            }
            if let Some(key) = number(request.get("pitch")) {
                pending.key = Some(key);
            }
            if let Some(rate) = number(request.get("indexRate")) {
                pending.index_rate = Some(rate);
            }
            if let Some(rms) = number(request.get("rms")) {
                pending.rms = Some(rms);
            }
            if let Some(threshold) = number(request.get("threshold")) {
                pending.threshold = Some(threshold);
            }
            if let Some(bypass) = request.get("bypass").and_then(Value::as_bool) {
                pending.bypass = Some(bypass);
            }
        }

        let latency = running.latency_ms.lock().map_or(0.0, |l| *l);
        send("tuned", json!({ "latencyMs": latency.round(), "method": "rmvpe" }));
    }

    /// The stream ended by itself (a device failed): report it once, keep the voice.
    fn reap(&mut self) {
        if self.running.as_ref().is_some_and(|r| r.thread.is_finished()) {
            self.halt();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_thread(
    loaded: Loaded,
    input: Option<String>,
    output: Option<String>,
    path: PathSettings,
    mut running_fields: Value,
    stop: Arc<AtomicBool>,
    pending: Arc<Mutex<Pending>>,
    latency_ms: Arc<Mutex<f64>>,
    ready: std::sync::mpsc::Sender<Result<()>>,
) -> Option<Loaded> {
    let Loaded { voice, index, model } = loaded;
    let devices = match Devices::open(input.as_deref(), output.as_deref()) {
        Ok(devices) => devices,
        Err(error) => {
            let _ = ready.send(Err(error.context("声卡打不开")));
            return Some(Loaded { voice, index, model });
        }
    };
    let mut processor = match Processor::new(model, devices.sample_rate(), &path) {
        Ok(processor) => processor,
        Err(error) => {
            let _ = ready.send(Err(error));
            return None;
        }
    };
    state("loading", json!({ "stage": "预热显卡" }));
    if let Err(error) = processor.prewarm() {
        let _ = ready.send(Err(error));
        return Some(Loaded { voice, index, model: processor.into_model() });
    }
    let layout = *processor.layout();
    let block_ms = layout.seconds(layout.block) * 1e3;
    // the first blocks' delay, before it has been measured: block, crossfade and search, margin, compute
    let estimate = block_ms + layout.seconds(layout.crossfade + layout.sola_search) * 1e3 + 30.0 + 40.0;
    if let Ok(mut l) = latency_ms.lock() {
        *l = estimate;
    }
    if let Some(map) = running_fields.as_object_mut() {
        map.insert("input".into(), devices.input_name().into());
        map.insert("output".into(), devices.output_name().into());
        map.insert("samplerate".into(), layout.sample_rate.into());
        map.insert("blockMs".into(), block_ms.round().into());
        map.insert("latencyMs".into(), estimate.round().into());
    }
    let _ = ready.send(Ok(()));
    state("running", running_fields);

    let mut blocks = 0u64;
    let mut settled = false;
    let started = Instant::now();
    let mut route=routing::Router::new(devices.sample_rate());
    let result = stream::run_routed(
        &mut processor,
        &devices,
        &stream::Options::default(),
        &stop,
        |processor,input| {
            let updates=if let Ok(mut pending)=pending.lock(){
                pending.apply(processor);
                pending.route.take()
            }else{Value::Null};
            if !updates.is_null(){route.update(&updates,&devices);}
            route.process(processor,input)
        },
        |meter: &Meter| {
            blocks += 1;
            if let Ok(mut l) = latency_ms.lock() {
                *l = meter.latency_ms;
            }
            send("meter", json!({
                "input": (meter.input_db * 10.0).round() / 10.0,
                "output": (meter.output_db * 10.0).round() / 10.0,
                "inferMs": (meter.compute_ms * 10.0).round() / 10.0,
                "blockMs": meter.block_ms.round(),
                "xruns": meter.gaps + meter.skipped,
            }));
            if !settled && blocks >= SETTLE_BLOCKS {
                settled = true;
                send("tuned", json!({ "latencyMs": meter.latency_ms.round(), "method": "rmvpe" }));
            }
        },
    );
    route.finish();
    eprintln!("[实时变声] 停止，{blocks} 块，{:.0} 秒", started.elapsed().as_secs_f64());
    match result {
        Ok(()) => {} // stopped on request: the caller says so
        Err(error) => {
            eprintln!("[实时变声] {error:#}");
            state("stopped", json!({ "error": friendly(&error) }));
        }
    }
    Some(Loaded { voice, index, model: processor.into_model() })
}

pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let mut server = Server { paths: parse_args(args)?, engine: None, loaded: None, running: None };
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        server.reap();
        let request: Value = match serde_json::from_str(line) {
            Ok(request) => request,
            Err(error) => {
                eprintln!("[实时变声] 读不懂的请求：{error}");
                continue;
            }
        };
        let outcome = match text(request.get("action")) {
            "shutdown" => break,
            "devices" => server.devices(),
            "start" => server.start(&request),
            "update" => {
                server.update(&request);
                Ok(())
            }
            "stop" => {
                server.halt();
                state("stopped", json!({}));
                Ok(())
            }
            other => {
                eprintln!("[实时变声] 不认识的操作 {other:?}");
                Ok(())
            }
        };
        if let Err(error) = outcome {
            eprintln!("[实时变声] {error:#}");
            server.halt();
            state("stopped", json!({ "error": friendly(&error) }));
        }
    }
    server.halt();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remembered_device_names_match_loosely() {
        let names = vec!["麦克风阵列 (Realtek(R) Audio)".to_string(), "耳机 (P3 PRO)".to_string()];
        assert_eq!(match_device(&names, ""), None);
        assert_eq!(match_device(&names, "耳机 (P3 PRO)").as_deref(), Some("耳机 (P3 PRO)"));
        assert_eq!(match_device(&names, "麦克风阵列").as_deref(), Some("麦克风阵列 (Realtek(R) Audio)"));
        assert_eq!(match_device(&names, "CABLE Output"), None);
    }
}
