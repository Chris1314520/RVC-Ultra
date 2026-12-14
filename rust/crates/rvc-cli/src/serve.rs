//! `rvc serve`: the dubbing workbench's resident engine, in place of its Python worker.
//!
//! rvc serve --ort <onnxruntime.dll> --hubert <hubert_v2.onnx> [--hubert-v1 <hubert_v1.onnx>]
//!     [--rmvpe <rmvpe.onnx>] [--templates <dir>] [--ffmpeg <ffmpeg.exe>] [--index-root <dir>]...
//!     [--device cuda|dml|cpu]
//!
//! It speaks the protocol of the workbench's `engine.py` worker: one JSON request per line on
//! stdin, one JSON reply per line on stdout (logs go to stderr). A request has an `action`
//! (`warm`, `prepare`, `convert`, `flush`) and maybe a `token`; the reply repeats both and says
//! `ok`. A warm-up also sends `{"state":"warming","stage":...}` notes while it loads and ends
//! with `{"state":"ready",...}`; a warm-up with a newer request already waiting behind it is
//! dropped without a reply, as the Python worker does. A failure replies
//! `{"ok":false,"state":"failed","error":...}`, worded for the window (Chinese).
//!
//! Between requests the models stay loaded: HuBERT v2 / v1 as voices need them, RMVPE, the two
//! most recent voices and the last index. Pitch is RMVPE only: other methods are refused with a
//! message saying so. Conversions are written synchronously (never `deferred`). `--index-root`
//! folders are searched when the window asks for an automatic index, as RVC's
//! `get_index_path_from_model` searches `assets/indices` and `logs`.

use crate::export::{self, Format};
use anyhow::{Context, Result, bail, ensure};
use rvc_audio::{Ffmpeg, LoadOptions, load_for_conversion};
use rvc_core::{features::Precision, noise::Rng, post::PitchCurve};
use rvc_engine::{
    Device, Engine,
    convert::{AnalysisCache, Converter, Layout, NoiseSource, Retrieval, Settings, Timing},
    engine,
    hubert::Hubert,
    rmvpe::{self, Rmvpe},
    synth::Synth,
};
use rvc_voice::Voice;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    io::{BufRead, Write},
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver},
    time::{Duration, Instant, SystemTime},
};

/// Voices kept loaded, as the Python worker's `RVC_RESIDENT_VOICES` default.
const RESIDENT_VOICES: usize = 2;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Clone)]
struct Paths {
    ort: PathBuf,
    hubert_v2: PathBuf,
    hubert_v1: Option<PathBuf>,
    rmvpe: Option<PathBuf>,
    templates: PathBuf,
    ffmpeg: Option<PathBuf>,
    index_roots: Vec<PathBuf>,
    device: Device,
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Paths> {
    let (mut ort, mut hubert_v2, mut hubert_v1, mut rmvpe, mut templates, mut ffmpeg) = (None, None, None, None, None, None);
    let (mut index_roots, mut device) = (Vec::new(), Device::Cuda);
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--ort" => ort = Some(PathBuf::from(value()?)),
            "--hubert" => hubert_v2 = Some(PathBuf::from(value()?)),
            "--hubert-v1" => hubert_v1 = Some(PathBuf::from(value()?)),
            "--rmvpe" => rmvpe = Some(PathBuf::from(value()?)),
            "--templates" => templates = Some(PathBuf::from(value()?)),
            "--ffmpeg" => ffmpeg = Some(PathBuf::from(value()?)),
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
        templates: match templates {
            Some(dir) => dir,
            None => crate::convert::default_templates()?,
        },
        ffmpeg,
        index_roots,
        device,
    })
}

pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let paths = parse_args(args)?;
    let mut inbox = Inbox::new();
    let mut server: Option<Server> = None;
    while let Some(line) = inbox.next() {
        let Ok(request) = serde_json::from_str::<Value>(&line) else { continue };
        let action = request["action"].as_str().unwrap_or_default().to_owned();
        if action == "warm" && inbox.waiting() {
            continue; // a newer request makes this warm-up moot
        }
        let tag = json!({ "action": action, "token": request.get("token").cloned().unwrap_or(Value::Null) });
        let mut report = |stage: &str| {
            if action == "warm" {
                send(&merge(json!({ "ok": true, "state": "warming", "stage": stage }), &tag));
            }
        };
        let result = (|| -> Result<Value> {
            if server.is_none() {
                report("载入 Rust 引擎");
                server = Some(Server::new(&paths)?);
            }
            let server = server.as_mut().expect("server created");
            Ok(match action.as_str() {
                "warm" => merge(server.warm(&request, &mut report)?, &json!({ "state": "ready" })),
                "prepare" => server.prepare(&request)?,
                "buildIndex" => server.build_index(&request)?,
                "convert" => server.convert(&request)?,
                "flush" => json!({}),
                other => bail!("未知请求 {other}。"),
            })
        })();
        let reply = match result {
            Ok(reply) => merge(reply, &json!({ "ok": true })),
            Err(error) => {
                eprintln!("[rvc serve] {action}: {error:?}");
                json!({ "ok": false, "state": "failed", "error": friendly(&error) })
            }
        };
        send(&merge(reply, &tag));
    }
    Ok(())
}

/// stdin lines, read on a thread so that a waiting request can be seen before it is taken.
struct Inbox {
    lines: Receiver<String>,
    queued: VecDeque<String>,
}

impl Inbox {
    fn new() -> Self {
        let (sender, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines().map_while(Result::ok) {
                if sender.send(line).is_err() {
                    break;
                }
            }
        });
        Self { lines, queued: VecDeque::new() }
    }

    fn next(&mut self) -> Option<String> {
        self.queued.pop_front().or_else(|| self.lines.recv().ok())
    }

    fn waiting(&mut self) -> bool {
        self.queued.extend(self.lines.try_iter());
        !self.queued.is_empty()
    }
}

fn send(message: &Value) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{message}");
    let _ = out.flush();
}

/// `base` with the fields of `extra` added (both objects).
fn merge(mut base: Value, extra: &Value) -> Value {
    if let (Some(base), Some(extra)) = (base.as_object_mut(), extra.as_object()) {
        for (key, value) in extra {
            base.insert(key.clone(), value.clone());
        }
    }
    base
}

fn friendly(error: &anyhow::Error) -> String {
    let text = format!("{error:#}");
    let lower = text.to_lowercase();
    if lower.contains("out of memory") || lower.contains("failed to allocate") {
        return "显存不足。关闭正在占用显卡的程序（例如 Blender、壁纸引擎、游戏）后重试；也可以把很长的录音分段。".into();
    }
    text
}

/// A voice file as it was when loaded: a changed file is loaded again.
#[derive(Clone, PartialEq)]
struct FileKey {
    path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
}

impl FileKey {
    fn of(path: &Path) -> Result<Self> {
        let meta = std::fs::metadata(path).with_context(|| format!("找不到 {}", path.display()))?;
        Ok(Self { path: path.to_path_buf(), len: meta.len(), modified: meta.modified().ok() })
    }
}

struct Held {
    warm: bool,
    key: FileKey,
    synth: Synth,
}

struct Server {
    cache: AnalysisCache,
    engine: Engine,
    paths: Paths,
    load: LoadOptions,
    hubert_v2: Option<Hubert>,
    hubert_v1: Option<Hubert>,
    rmvpe: Option<Rmvpe>,
    /// Most recent first; the first is the voice that converts.
    voices: VecDeque<Held>,
    /// The voice exactly as the window asked for it, for `modelPath`.
    model_request: String,
    retrieval: Option<(FileKey, Retrieval)>,
    index_path: String,
    curve: Option<PitchCurve>,
    gpu: Option<String>,
}

impl Server {
    fn new(paths: &Paths) -> Result<Self> {
        let engine = Engine::new(&paths.ort, paths.device, engine::conv_search("heuristic")?)?;
        let load = match &paths.ffmpeg {
            Some(exe) => LoadOptions::ultra_gpu().with_ffmpeg(Ffmpeg::new(exe)),
            None => LoadOptions::ultra_gpu(),
        };
        Ok(Self {
            cache: AnalysisCache::default(),
            engine,
            paths: paths.clone(),
            load,
            hubert_v2: None,
            hubert_v1: None,
            rmvpe: None,
            voices: VecDeque::new(),
            model_request: String::new(),
            retrieval: None,
            index_path: String::new(),
            curve: None,
            gpu: None,
        })
    }

    fn ensure_hubert(&mut self, version: &str) -> Result<()> {
        if version == "v1" {
            if self.hubert_v1.is_none() {
                let path = self.paths.hubert_v1.as_deref().context("这是 v1 音色，Rust 引擎缺少 v1 的内容特征模型。")?;
                self.hubert_v1 = Some(Hubert::load(&self.engine, path)?);
            }
        } else if self.hubert_v2.is_none() {
            self.hubert_v2 = Some(Hubert::load(&self.engine, &self.paths.hubert_v2)?);
        }
        Ok(())
    }

    fn ensure_rmvpe(&mut self) -> Result<()> {
        if self.rmvpe.is_none() {
            let path = self.paths.rmvpe.as_deref().context("Rust 引擎缺少 RMVPE 音高模型。")?;
            let mut rmvpe = Rmvpe::load(&self.engine, path)?;
            rmvpe.set_steady_frames(Some(rmvpe::STEADY_FRAMES));
            self.rmvpe = Some(rmvpe);
        }
        Ok(())
    }

    fn warm(&mut self, request: &Value, report: &mut dyn FnMut(&str)) -> Result<Value> {
        let model = request["model"].as_str().unwrap_or_default();
        if model.is_empty() {
            report("载入音高模型");
            self.ensure_hubert("v2")?;
            if request["options"]["method"].as_str() == Some("rmvpe") {
                self.ensure_rmvpe()?;
            }
            return Ok(self.describe());
        }
        let stem = Path::new(model).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        report(&format!("载入音色 {stem}"));
        self.prepare(request)?;
        report("预热显卡");
        let options = Options::of(&request["options"])?;
        if !self.voices[0].warm {
            self.infer(&voice_probe(4.0), &Options { speaker: 0, ..options })?;
            self.voices[0].warm = true;
        }
        Ok(self.describe())
    }

    fn prepare(&mut self, request: &Value) -> Result<Value> {
        let model = request["model"].as_str().unwrap_or_default();
        ensure!(!model.is_empty(), "请先选择音色。");
        let key = FileKey::of(Path::new(model))?;
        match self.voices.iter().position(|held| held.key == key) {
            Some(at) => {
                let held = self.voices.remove(at).expect("position is in range");
                self.voices.push_front(held);
            }
            None => {
                let voice = Voice::open(&key.path, &self.paths.templates)
                    .with_context(|| format!("读取音色 {} 失败", key.path.display()))?;
                let mut synth = Synth::load(&self.engine, &voice).context("载入音色失败")?;
                synth.set_steady_shapes(true);
                self.voices.truncate(RESIDENT_VOICES - 1);
                self.voices.push_front(Held { key, synth, warm: false });
            }
        }
        self.model_request = model.to_owned();
        let info = self.voices[0].synth.info().clone();

        let method = request["options"]["method"].as_str().unwrap_or("rmvpe");
        let f0_file = request["f0File"].as_str().unwrap_or_default();
        self.curve = None;
        if info.f0 {
            ensure!(
                method == "rmvpe",
                "当前版本使用 RMVPE 音高算法。"
            );
            self.ensure_rmvpe()?;
            if !f0_file.is_empty() {
                self.curve = Some(
                    PitchCurve::read(Path::new(f0_file)).context("F0 曲线需要 UTF-8 文本，每行是“秒数,频率Hz”。")?,
                );
            }
        } else {
            ensure!(f0_file.is_empty(), "这个角色模型没有 F0 音高引导，无法使用自定义 F0 曲线。");
        }

        let mut index = request["index"].as_str().unwrap_or_default().to_owned();
        if index.is_empty() && request["autoIndex"].as_bool().unwrap_or(false) {
            index = find_index(&self.paths.index_roots, model).map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
        }
        if index.is_empty() {
            self.retrieval = None;
        } else {
            let key = FileKey::of(Path::new(&index))?;
            if self.retrieval.as_ref().is_none_or(|(held, _)| *held != key) {
                self.retrieval = None; // free the old vectors first
                let retrieval = Retrieval::read(&key.path).with_context(|| format!("读取索引 {index} 失败"))?;
                self.retrieval = Some((key, retrieval));
            }
            let dim = self.retrieval.as_ref().expect("just read").1.dim();
            if dim != info.phone_dim {
                // Never leave a mismatched index behind for a later conversion.
                self.retrieval = None;
                self.index_path.clear();
                bail!(
                    "这个索引是 {dim} 维的，和音色（{}，{} 维）对不上。请换一个索引，或移除索引。",
                    info.version,
                    info.phone_dim
                );
            }
        }
        self.index_path = index;
        self.ensure_hubert(&info.version)?;
        Ok(self.describe())
    }

    fn build_index(&mut self, request:&Value)->Result<Value> {
        let model = Path::new(request["model"].as_str().context("请先选择音色。")?);
        let version = rvc_voice::Checkpoint::read(model)?.version;
        ensure!(matches!(version.as_str(),"v1"|"v2"),"不支持这个模型版本");
        self.ensure_hubert(&version)?;
        let enc = if version=="v1"{self.hubert_v1.as_mut()}else{self.hubert_v2.as_mut()};
        let files:Vec<PathBuf>=serde_json::from_value(request["files"].clone())?;
        let output=Path::new(request["output"].as_str().context("索引路径缺失")?);
        let frames=crate::build_index::build(enc.context("HuBERT")?,&self.load,&files,output)?;
        Ok(json!({"index":output,"frames":frames,"version":version}))
    }

    fn convert(&mut self, request: &Value) -> Result<Value> {
        let options = Options::of(&request["options"])?;
        let input = Path::new(request["input"].as_str().context("缺少输入文件。")?);
        let output = Path::new(request["output"].as_str().context("缺少输出位置。")?);
        let start = Instant::now();
        let audio = load_for_conversion(input, &self.load).with_context(|| format!("读取 {} 失败", input.display()))?.audio;
        ensure!(!audio.is_empty(), "音频为空。");
        let decoded = start.elapsed();
        let (converted, voice_rate, t) = self.infer(&audio, &options)?;
        let written = Instant::now();
        // as the WebUI: no resampling to a rate below 16 kHz
        let rate = Some(export::output_rate(options.sample_rate, voice_rate, options.format))
            .filter(|&rate| rate >= 16_000)
            .unwrap_or(voice_rate);
        let converted = export::resample(converted, voice_rate, rate)?;
        export::write(output, &converted, rate, options.format, options.bits, self.paths.ffmpeg.as_deref())?;
        let ms = |d: Duration| (d.as_secs_f64() * 1e4).round() / 10.0;
        Ok(json!({
            "sampleRate": rate, "cached": t.cached,
            "duration": converted.len() as f64 / f64::from(rate),
            // diagnostics for the log; the window ignores them
            "ms": {
                "total": ms(start.elapsed()), "decode": ms(decoded), "pitch": ms(t.pitch), "content": ms(t.content),
                "index": ms(t.retrieval), "synthesis": ms(t.synthesis), "acoustic": ms(t.acoustic), "vocoder": ms(t.vocoder), "loudness": ms(t.loudness), "write": ms(written.elapsed()),
            },
        }))
    }

    /// One conversion with the prepared voice: audio at its rate before the peak rule, and the rate.
    fn infer(&mut self, audio: &[f32], options: &Options) -> Result<(Vec<f32>, u32, Timing)> {
        let Self { hubert_v2, hubert_v1, rmvpe, voices, retrieval, curve, .. } = self;
        let held = voices.front_mut().context("还没有载入音色。")?;
        let info = held.synth.info().clone();
        ensure!(
            (options.speaker as usize) < info.n_spk,
            "角色 ID {} 超出该权重的范围。",
            options.speaker
        );
        let hubert = if info.version == "v1" { hubert_v1.as_mut() } else { hubert_v2.as_mut() };
        let settings = Settings {
            key: f64::from(options.pitch),
            index_rate: options.index_rate,
            protect: options.protect,
            rms_mix_rate: options.rms,
            sid: i64::from(options.speaker),
        };
        let mut converter = Converter {
            rmvpe: if info.f0 { rmvpe.as_mut() } else { None },
            hubert: hubert.context("内容特征模型还没载入。")?,
            synth: &mut held.synth,
            retrieval: retrieval.as_ref().map(|(_, r)| r),
            layout: Layout::ULTRA_GPU,
            precision: Precision::Half,
            given_pitch: None,
            trace: None,
        };
        let seed = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        let converted = converter.convert_cached(audio, &settings, &mut NoiseSource::Seeded(Rng::seeded(seed)), curve.as_ref(), Some(&mut self.cache))?;
        Ok((converted.audio, converted.sample_rate, converted.timing))
    }

    fn describe(&mut self) -> Value {
        let gpu = self.gpu.get_or_insert_with(gpu_name).clone();
        let device = match self.paths.device {
            Device::Cuda => "cuda:0",
            Device::DirectMl => "dml",
            Device::Cpu => "cpu",
        };
        let mut info = json!({ "device": device, "gpu": gpu, "index": self.index_path, "engine": "rust" });
        if let Some(held) = self.voices.front() {
            let voice = held.synth.info();
            info["model"] = json!({
                "version": voice.version,
                "sampleRate": voice.tgt_sr,
                "f0": voice.f0,
                "speakers": voice.n_spk,
            });
            info["modelPath"] = json!(self.model_request);
        }
        info
    }
}

/// The parts of the window's `options` a conversion uses.
#[derive(Clone)]
struct Options {
    pitch: i32,
    speaker: u32,
    index_rate: f64,
    protect: f64,
    rms: f64,
    sample_rate: u32,
    format: Format,
    bits: u8,
}

impl Options {
    fn of(options: &Value) -> Result<Self> {
        let number = |key: &str, default: f64| options[key].as_f64().unwrap_or(default);
        Ok(Self {
            pitch: number("pitch", 0.0) as i32,
            speaker: number("speaker", 0.0) as u32,
            index_rate: number("indexRate", 0.75),
            protect: number("protect", 0.33),
            rms: number("rms", 0.25),
            sample_rate: number("sampleRate", 0.0) as u32,
            format: Format::parse(options["format"].as_str().unwrap_or("wav"))?,
            bits: number("bitDepth", 24.0) as u8,
        })
    }
}

/// The Python worker's warm-up signal: a gliding, buzzing tone, enough to run every kernel once.
fn voice_probe(seconds: f64) -> Vec<f32> {
    let n = (16_000.0 * seconds) as usize;
    let mut phase = 0.0f64;
    (0..n)
        .map(|i| {
            let t = i as f64 / 16_000.0;
            phase += 2.0 * std::f64::consts::PI * (165.0 + 35.0 * (2.0 * std::f64::consts::PI * 2.5 * t).sin()) / 16_000.0;
            let tone: f64 = (1..7).map(|k| (k as f64 * phase).sin() / k as f64).sum();
            (tone * (0.12 + 0.18 * (std::f64::consts::PI * 1.6 * t).sin().powi(2))) as f32
        })
        .collect()
}

/// RVC's `get_index_path_from_model`: the first `.index` (not a `trained` one) under the roots
/// whose path contains the voice's name up to its first dot.
pub(crate) fn find_index(roots: &[PathBuf], model: &str) -> Option<PathBuf> {
    let name = Path::new(model).file_name()?.to_string_lossy().into_owned();
    let stem = name.split('.').next().unwrap_or_default().to_owned();
    if stem.is_empty() {
        return None;
    }
    roots.iter().flat_map(|root| index_files(root)).find(|path| path.to_string_lossy().contains(&stem))
}

/// `.index` files under `dir`, deepest folders first (`os.walk(topdown=False)`), names sorted.
fn index_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let (mut dirs, mut files): (Vec<PathBuf>, Vec<PathBuf>) = entries.flatten().map(|e| e.path()).partition(|p| p.is_dir());
    dirs.sort();
    files.sort();
    let mut found: Vec<PathBuf> = dirs.iter().flat_map(|d| index_files(d)).collect();
    found.extend(files.into_iter().filter(|p| {
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        name.ends_with(".index") && !name.contains("trained")
    }));
    found
}

/// The NVIDIA card's name for the window, or empty.
fn gpu_name() -> String {
    std::process::Command::new("nvidia-smi")
        .creation_flags(CREATE_NO_WINDOW)
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|text| text.lines().next().map(|line| line.trim().to_owned()))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_read_the_window_names() {
        let options = Options::of(&json!({
            "pitch": -3, "speaker": 1, "method": "rmvpe", "indexRate": 0.5, "protect": 0.2,
            "rms": 1.0, "sampleRate": 48000, "bitDepth": 16, "format": "m4a"
        }))
        .unwrap();
        assert_eq!((options.pitch, options.speaker, options.sample_rate, options.bits), (-3, 1, 48_000, 16));
        assert_eq!((options.index_rate, options.protect, options.rms), (0.5, 0.2, 1.0));
        assert_eq!(options.format, Format::M4a);
        assert!(Options::of(&json!({ "format": "aiff" })).is_err());
    }

    #[test]
    fn merge_adds_and_overrides_fields() {
        let merged = merge(json!({ "ok": true, "a": 1 }), &json!({ "a": 2, "token": 7 }));
        assert_eq!(merged, json!({ "ok": true, "a": 2, "token": 7 }));
    }

    #[test]
    fn probe_is_four_seconds_of_bounded_tone() {
        let probe = voice_probe(4.0);
        assert_eq!(probe.len(), 64_000);
        assert!(probe.iter().all(|v| v.abs() < 1.0) && probe.iter().any(|v| v.abs() > 0.1));
    }

    #[test]
    fn automatic_index_matches_the_name_before_the_first_dot_and_skips_trained() {
        let root = std::env::temp_dir().join(format!("rvc-serve-index-{}", std::process::id()));
        let deep = root.join("logs").join("alto");
        std::fs::create_dir_all(&deep).unwrap();
        for name in ["trained_IVF_alto.index", "added_IVF256_Flat_alto_v2.index"] {
            std::fs::write(deep.join(name), b"").unwrap();
        }
        std::fs::write(root.join("logs").join("other.index"), b"").unwrap();
        let found = find_index(&[root.join("indices"), root.join("logs")], r"C:\voices\alto.v2.pth").unwrap();
        assert!(found.ends_with("added_IVF256_Flat_alto_v2.index"), "{}", found.display());
        assert!(find_index(&[root.join("logs")], r"C:\voices\nobody.pth").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }
}
