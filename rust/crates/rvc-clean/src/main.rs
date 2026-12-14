//! Native resident audio cleanup. Same JSON-line contract as Studio's job controller.
mod audio;
mod dfn;
mod separator;
use anyhow::{Context, Result, ensure};
use ort::{environment::Environment, session::Session};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const RATE: usize = 48000;

fn checked(path: &Path, limit: u64, sha: &str) -> Result<Vec<u8>> {
    let file = fs::File::open(path).with_context(|| format!("缺少净音模型 {}", path.display()))?;
    ensure!(file.metadata()?.len() <= limit, "净音模型大小异常");
    let mut data = Vec::new();
    use std::io::Read;
    file.take(limit + 1).read_to_end(&mut data)?;
    ensure!(
        data.len() <= limit as usize
            && Sha256::digest(&data)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
                == sha,
        "净音模型校验失败，请恢复原版文件。"
    );
    Ok(data)
}

struct Worker {
    bin: PathBuf,
    assets: PathBuf,
    env: Option<Environment>,
    dfn: Option<dfn::Filter>,
    sep: Option<Session>,
    cpu_reason: Option<&'static str>,
}
impl Worker {
    fn new() -> Result<Self> {
        let bin = std::env::current_exe()?.parent().context("bin")?.to_owned();
        let assets = bin.parent().context("assets")?.join("净音组件/assets");
        Ok(Self {
            bin,
            assets,
            env: None,
            dfn: None,
            sep: None,
            cpu_reason: std::env::var_os("RVC_CLEAN_CPU").map(|_| "forced_cpu"),
        })
    }
    fn clean(&mut self, req: &Value) -> Result<Value> {
        let begin = Instant::now();
        let path = Path::new(req["input"].as_str().context("input")?);
        let dest = Path::new(req["output"].as_str().context("output")?);
        let mode = req["mode"].as_str().context("mode")?;
        ensure!(matches!(mode, "denoise" | "isolate"), "不支持的净音方式");
        let mut pcm = audio::decode(&self.bin, path)?;
        let frames = pcm[0].len();
        let decoded = begin.elapsed();
        let mut bypass = true;
        let mut method = "silence-pass";
        let mut device = "cpu";
        let mut fallback = None;
        let mut residual = 0.0;
        if audio::energy(&pcm) > 1e-14 {
            if self.env.is_none() {
                self.env = Some(ort::init_from(self.bin.join("onnxruntime.dll"))?.build()?);
            }
            let env = self.env.as_ref().unwrap();
            let post = mode == "isolate";
            if post {
                let result = match separator::run(
                    env,
                    &self.assets,
                    &mut self.sep,
                    &pcm,
                    self.cpu_reason.is_some(),
                ) {
                    Err(err) if self.cpu_reason.is_none() && err.is::<ort::Error>() => {
                        // Do not mask a corrupt checkpoint or an invalid audio file.
                        self.sep = None;
                        self.cpu_reason = Some("cuda_unavailable");
                        separator::run(env, &self.assets, &mut self.sep, &pcm, true)
                            .with_context(|| format!("显卡分离失败 ({err})，CPU 重试失败"))?
                    }
                    other => other?,
                };
                let diff = audio::diff_db(&result, &pcm);
                ensure!(diff.is_finite(), "人声分离出现无效采样");
                if diff > -28.0 {
                    pcm = result;
                    bypass = false;
                }
                method = "BS-RoFormer-317+DeepFilterNet3";
                device = "cuda";
                if self.cpu_reason.is_some() {
                    device = "cpu";
                    fallback = self.cpu_reason;
                }
            } else {
                method = "DeepFilterNet3";
            }
            if self.dfn.is_none() {
                self.dfn = Some(dfn::Filter::load(env, &self.assets)?);
            }
            let filter = self.dfn.as_mut().unwrap();
            let mut enhanced: Vec<Vec<f32>> = Vec::new();
            for (i, x) in pcm.iter().enumerate() {
                let y = if i > 0 && x == &pcm[0] {
                    enhanced[0].clone()
                } else {
                    filter.process(x)?
                };
                enhanced.push(y);
            }
            residual = audio::diff_db(&enhanced, &pcm);
            ensure!(residual.is_finite(), "模型产生异常采样。");
            if residual > -26. {
                let wet = if post { 0.42 } else { 0.80 };
                for (x, y) in pcm.iter_mut().flatten().zip(enhanced.iter().flatten()) {
                    *x += wet * (*y - *x);
                }
                bypass = false;
            }
        }
        let processed = begin.elapsed();
        let peak = pcm.iter().flatten().fold(0f32, |a, b| a.max(b.abs()));
        if peak > 1. {
            for x in pcm.iter_mut().flatten() {
                *x *= 0.9999 / peak;
            }
            bypass = false;
        }
        audio::save(dest, &pcm)?;
        let elapsed = begin.elapsed();
        Ok(
            json!({"status":"ok","mode":mode,"method":method,"device":device,"fallback":fallback,
            "channels":pcm.len(),"frames":frames,"sample_rate":RATE,"subtype":"PCM_24","bypass":bypass,
            "peak_limited":peak>1.,"seconds":elapsed.as_secs_f64(),"noise_residual_db":residual,
            "timings_ms":{"decode":decoded.as_millis(),"process":(processed-decoded).as_millis(),
            "write":(elapsed-processed).as_millis(),"total":elapsed.as_millis()}}),
        )
    }
    fn reply(&mut self, req: &Value) -> Value {
        self.clean(req).unwrap_or_else(|e|json!({"status":"error","error":format!("{e:#}").chars().take(900).collect::<String>()}))
    }
}
fn send(value: Value) -> Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "{value}")?;
    out.flush()?;
    Ok(())
}
fn main() -> Result<()> {
    let mut worker = Worker::new()?;
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some() {
        let mut req = json!({});
        while let Some(k) = args.next() {
            req[k.trim_start_matches("--")] = json!(args.next().context("参数缺失")?);
        }
        let reply = worker.reply(&req);
        let ok = reply["status"] == "ok";
        send(reply)?;
        if !ok {
            std::process::exit(2);
        }
        return Ok(());
    }
    let pid = std::process::id();
    send(json!({"status":"ready","protocol":1,"worker_pid":pid}))?;
    let mut stdin = io::stdin().lock();
    use std::io::Read;
    for job in 1..=64 {
        let mut line = String::new();
        if stdin.by_ref().take(262145).read_line(&mut line)? == 0 || line.len() > 262144 {
            break;
        }
        let req: Value = serde_json::from_str(&line)?;
        if req["action"] != "clean" {
            break;
        }
        let mut reply = worker.reply(&req);
        let retire = job == 64 || reply["status"] != "ok";
        reply["worker_pid"] = json!(pid);
        reply["worker_job"] = json!(job);
        reply["id"] = req["id"].clone();
        reply["retire"] = json!(retire);
        send(reply)?;
        if retire {
            break;
        }
    }
    Ok(())
}
