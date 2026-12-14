//! Workbench live routing, only on the converter thread. The device callbacks
//! never allocate, touch files or wait for the worker.
use super::{number, send, text};
use anyhow::{Result, ensure};
use hound::{SampleFormat, WavSpec, WavWriter};
use rustfft::{Fft, FftPlanner, num_complex::Complex32 as C};
use rvc_live::{
    model::BlockModel,
    processor::Processor,
    stream::{Devices, Monitor},
};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    fs::{self, File},
    io::BufWriter,
    path::{Path, PathBuf},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Default, PartialEq, Clone, Copy)]
enum Signal {
    #[default]
    Voice,
    Original,
    Both,
    Off,
}
impl Signal {
    fn from(v: &str) -> Self {
        match v {
            "original" => Self::Original,
            "both" => Self::Both,
            "off" => Self::Off,
            _ => Self::Voice,
        }
    }
    fn mix(self, voice: &[f32], dry: &[f32], volume: f32) -> Vec<f32> {
        voice
            .iter()
            .zip(dry)
            .map(|(&v, &d)| {
                let s = match self {
                    Self::Voice => v,
                    Self::Original => d,
                    Self::Both => 0.7 * (v + d),
                    Self::Off => 0.,
                };
                (s * volume).clamp(-1., 1.)
            })
            .collect()
    }
}

struct Recording {
    path: PathBuf,
    wav: WavWriter<BufWriter<File>>,
    rate: u32,
}
impl Recording {
    fn start(folder: &Path, rate: u32) -> Result<Self> {
        ensure!(folder.is_absolute(), "录音目录无效");
        fs::create_dir_all(folder)?;
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
        let path = folder.join(format!("实时变声_{stamp}.wav"));
        let writer = BufWriter::new(File::create_new(&path)?);
        let wav = WavWriter::new(
            writer,
            WavSpec {
                channels: 1,
                sample_rate: rate,
                bits_per_sample: 24,
                sample_format: SampleFormat::Int,
            },
        )?;
        Ok(Self { path, wav, rate })
    }
    fn push(&mut self, pcm: &[f32]) -> Result<()> {
        ensure!(self.wav.len() < 1_400_000_000, "录音已达 WAV 长度上限");
        for &v in pcm {
            self.wav
                .write_sample((v.clamp(-1., 1.) * 8388607.).round() as i32)?;
        }
        // A forced process shutdown can lose at most the unfinished block.
        self.wav.flush()?;
        Ok(())
    }
    fn finish(self) -> Result<()> {
        let seconds = self.wav.duration() as f64 / self.rate as f64;
        self.wav.finalize()?;
        send(
            "recorded",
            json!({"path":self.path,"seconds":(seconds*100.).round()/100.}),
        );
        Ok(())
    }
}

// 10 ms hop, 40 ms Hann window. Estimate the background only from frames
// within 6 dB of the last eight seconds' lower decile. Smooth the spectral
// gain across time, then overlap-add, keeping the original block size.
struct Gate {
    hop: usize,
    window: Vec<f32>,
    fft: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
    levels: VecDeque<f32>,
    noise: Vec<f32>,
    gain: Vec<f32>,
    seen: usize,
    history: Vec<f32>,
}
impl Gate {
    fn new(rate: u32) -> Self {
        let hop = rate as usize / 100;
        let n = 4 * hop;
        let mut plan = FftPlanner::new();
        Self {
            hop,
            window: (0..n)
                .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n as f32).cos())
                .collect(),
            fft: plan.plan_fft_forward(n),
            inv: plan.plan_fft_inverse(n),
            levels: VecDeque::new(),
            noise: vec![0.; n],
            gain: vec![1.; n],
            seen: 0,
            history: vec![0.; 3 * hop],
        }
    }
    fn apply(&mut self, block: &mut [f32]) {
        let h = self.hop;
        let n = h * 4;
        let level = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>() / h as f32;
        for frame in block.chunks_exact(h) {
            let power = level(frame);
            if power > 1e-10 {
                self.levels.push_back(power);
                if self.levels.len() > 800 {
                    self.levels.pop_front();
                }
            }
        }
        let count = self.levels.len();
        let mut sorted = self.levels.iter().copied().collect::<Vec<_>>();
        let floor = if count < 20 {
            0.
        } else {
            *sorted.select_nth_unstable_by(count / 10, f32::total_cmp).1
        };
        let mut padded = self.history.clone();
        padded.extend_from_slice(block);
        self.history.copy_from_slice(&block[block.len() - 3 * h..]);
        padded.extend(block.iter().rev().take(3 * h));
        let mut buf = vec![C::default(); n];
        let mut sum = vec![0.; padded.len()];
        let mut scratch = vec![
            C::default();
            self.fft
                .get_inplace_scratch_len()
                .max(self.inv.get_inplace_scratch_len())
        ];
        for start in (0..=padded.len() - n).step_by(h) {
            for i in 0..n {
                buf[i] = C::new(padded[start + i] * self.window[i], 0.);
            }
            self.fft.process_with_scratch(&mut buf, &mut scratch);
            let p = level(&padded[start + h..start + 2 * h]);
            let learn = start < block.len() && p > 1e-10 && p < 4. * floor;
            if learn {
                self.seen += 1;
            }
            for (i, z) in buf.iter_mut().enumerate() {
                let energy = z.norm_sqr();
                if learn {
                    self.noise[i] += (energy - self.noise[i]) / self.seen.min(100) as f32;
                }
                if self.seen >= 20 {
                    let target = (1. - 1.3 * self.noise[i] / (energy + 1e-12)).clamp(0.1, 1.);
                    self.gain[i] +=
                        if target > self.gain[i] { 0.85 } else { 0.25 } * (target - self.gain[i]);
                    *z *= self.gain[i];
                }
            }
            self.inv.process_with_scratch(&mut buf, &mut scratch);
            for i in 0..n {
                sum[start + i] += buf[i].re * self.window[i] / (n as f32 * 1.5);
            }
        }
        block.copy_from_slice(&sum[3 * h..3 * h + block.len()]);
    }
}

pub struct Router {
    rate: u32,
    main: Signal,
    listen: Signal,
    monitor: Option<Monitor>,
    choice: String,
    volume: f32,
    folder: PathBuf,
    recorder: Option<Recording>,
    input_gate: Option<Gate>,
    output_gate: Option<Gate>,
}
fn notice(e: impl std::fmt::Display) {
    send("notice", json!({"text":e.to_string()}));
}
impl Router {
    pub fn new(rate: u32) -> Self {
        Self {
            rate,
            main: Signal::Voice,
            listen: Signal::Off,
            monitor: None,
            choice: String::new(),
            volume: 0.8,
            folder: PathBuf::new(),
            recorder: None,
            input_gate: None,
            output_gate: None,
        }
    }
    pub fn update(&mut self, fields: &Value, devices: &Devices) {
        if let Some(name) = fields["send"].as_str() {
            self.main = Signal::from(name);
        }
        if let Some(name) = fields["monitorDevice"].as_str() {
            self.choice = name.into();
        }
        if let Some(v) = number(fields.get("monitorVolume")) {
            self.volume = v.clamp(0., 1.5) as f32;
        }
        if let Some(name) = fields["monitor"].as_str() {
            self.listen = Signal::from(name);
            if self.listen == Signal::Off {
                self.monitor = None;
            } else if self.monitor.is_none() {
                match Monitor::open(&self.choice, devices) {
                    Ok(m) => self.monitor = Some(m),
                    Err(e) => {
                        self.listen = Signal::Off;
                        notice(e);
                    }
                }
            }
        }
        if fields.get("recordDir").is_some() {
            self.folder = PathBuf::from(text(fields.get("recordDir")));
        }
        if let Some(want) = fields["record"].as_bool() {
            if !want {
                self.finish();
            } else if self.recorder.is_none() && !self.folder.as_os_str().is_empty() {
                match Recording::start(&self.folder, self.rate) {
                    Ok(r) => self.recorder = Some(r),
                    Err(e) => notice(e),
                }
            }
        }
        for (k, g) in [
            ("inputDenoise", &mut self.input_gate),
            ("outputDenoise", &mut self.output_gate),
        ] {
            if let Some(enable) = fields[k].as_bool() {
                *g = enable.then(|| Gate::new(self.rate));
            }
        }
        send(
            "tuned",
            json!({"monitorDevice":self.monitor.as_ref().map(|m|&m.name),"recording":self.recorder.is_some()}),
        );
    }
    pub fn process<M: BlockModel>(
        &mut self,
        model: &mut Processor<M>,
        input: &mut [f32],
    ) -> Result<Vec<f32>> {
        if let Some(g) = &mut self.input_gate {
            g.apply(input);
        }
        let bypass =
            self.main == Signal::Original && matches!(self.listen, Signal::Off | Signal::Original);
        model.set_bypass(bypass);
        let mut voice = model.process(input)?;
        if !bypass {
            if let Some(g) = &mut self.output_gate {
                g.apply(&mut voice);
            }
        }
        let dry = if bypass {
            voice.as_slice()
        } else {
            model.original()
        };
        let main = self.main.mix(&voice, dry, 1.);
        if let Some(m) = &mut self.monitor {
            let signal = self.listen.mix(&voice, dry, self.volume);
            if let Err(e) = m.push(&signal) {
                self.monitor = None;
                self.listen = Signal::Off;
                notice(e);
            }
        }
        if let Some(r) = &mut self.recorder {
            if let Err(e) = r.push(&main) {
                notice(e);
                self.finish();
            }
        }
        Ok(main)
    }
    pub fn finish(&mut self) {
        if let Some(r) = self.recorder.take() {
            if let Err(e) = r.finish() {
                notice(e);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dry_and_wet_are_independent() {
        let (v, d) = ([0.8, 0.2], [0.8, -0.2]);
        assert_eq!(Signal::Both.mix(&v, &d, 1.), [1., 0.]);
        assert_eq!(Signal::Original.mix(&v, &d, 0.5), [0.4, -0.1]);
        assert_eq!(Signal::Voice.mix(&v, &d, 1.), v);
    }
    #[test]
    fn spectral_gate_preserves_len_and_silence() {
        let mut g = Gate::new(44100);
        let mut silence = vec![0.; 441 * 8];
        g.apply(&mut silence);
        assert_eq!(silence, vec![0.; 441 * 8]);
        let mut x: Vec<f32> = (0..441 * 8)
            .map(|i| (i as f32 * 0.12).sin() * 0.01)
            .collect();
        let saved = x.clone();
        g.apply(&mut x);
        assert!(x.iter().zip(&saved).all(|(a, b)| (a - b).abs() < 1e-6));
        for _ in 0..8 {
            x.copy_from_slice(&saved);
            g.apply(&mut x);
        }
        assert!(x.iter().all(|v| v.is_finite()));
        assert!(
            x.iter().map(|v| v * v).sum::<f32>() < saved.iter().map(|v| v * v).sum::<f32>() * 0.6
        );
    }
}

#[test]
fn records_selected_signal_in_complete_wav() {
    let path = std::env::temp_dir();
    let mut writer = Recording::start(&path, 48000).unwrap();
    let output = writer.path.clone();
    let mix = Signal::Both.mix(&[0.5; 4800], &[-0.1; 4800], 1.);
    writer.push(&mix).unwrap();
    writer.finish().unwrap();
    let mut wav = hound::WavReader::open(&output).unwrap();
    assert_eq!(wav.duration(), 4800);
    assert_eq!(wav.spec().bits_per_sample, 24);
    assert!(
        wav.samples::<i32>()
            .all(|v| (v.unwrap() as f32 / 8388607. - 0.28).abs() < 0.00001)
    );
    drop(wav);
    std::fs::remove_file(output).unwrap();
}
