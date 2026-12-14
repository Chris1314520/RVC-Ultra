//! Microphone to speaker through `cpal` (WASAPI on Windows).
//!
//! The sound card's two callbacks only move samples into and out of [`ring`] queues; the calling
//! thread converts block by block. The path runs at the input device's rate; the output device is
//! opened at the same rate (WASAPI converts to the speaker's own rate).
//!
//! Keeping the delay from growing: when conversion falls behind, whole old input blocks are
//! skipped; when the two devices' clocks drift apart and audio piles up before the speaker, the
//! excess is trimmed off.

use crate::{
    model::BlockModel,
    processor::Processor,
    ring::{self, Consumer, Producer},
};
use anyhow::{Context, Result, anyhow, bail};
use cpal::{
    Device, ErrorKind, FromSample, SampleFormat, SizedSample, Stream, StreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

/// Names of the devices, in the order [`Devices::open`] numbers them (from 1).
pub struct DeviceList {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub default_input: Option<String>,
    pub default_output: Option<String>,
}

fn name(device: &Device) -> String {
    device.description().map_or_else(|_| "(unnamed device)".into(), |d| d.name().to_string())
}

impl DeviceList {
    pub fn read() -> Result<Self> {
        let host = cpal::default_host();
        Ok(Self {
            inputs: host.input_devices().context("listing microphones")?.map(|d| name(&d)).collect(),
            outputs: host.output_devices().context("listing speakers")?.map(|d| name(&d)).collect(),
            default_input: host.default_input_device().map(|d| name(&d)),
            default_output: host.default_output_device().map(|d| name(&d)),
        })
    }
}

struct Endpoint {
    name: String,
    device: Device,
    config: StreamConfig,
    format: SampleFormat,
}

/// The chosen microphone and speaker.
pub struct Devices {
    input: Endpoint,
    output: Endpoint,
}

/// `choice` is nothing (the system default), a number from the list, or part of a name.
fn choose(devices: Vec<Device>, default: Option<Device>, choice: Option<&str>, what: &str) -> Result<Device> {
    let Some(choice) = choice.map(str::trim).filter(|c| !c.is_empty()) else {
        return default.with_context(|| format!("no default {what}"));
    };
    if let Ok(number) = choice.parse::<usize>() {
        let count = devices.len();
        return devices.into_iter().nth(number.wrapping_sub(1)).with_context(|| format!("there is no {what} number {number} (1..={count})"));
    }
    let wanted = choice.to_lowercase();
    devices.into_iter().find(|d| name(d).to_lowercase().contains(&wanted)).with_context(|| format!("no {what} named like {choice:?}"))
}

impl Devices {
    pub fn open(input: Option<&str>, output: Option<&str>) -> Result<Self> {
        let host = cpal::default_host();
        let input = choose(host.input_devices()?.collect(), host.default_input_device(), input, "microphone")?;
        let output = choose(host.output_devices()?.collect(), host.default_output_device(), output, "speaker")?;
        let in_config = input.default_input_config().context("reading the microphone's format")?;
        let out_config = output.default_output_config().context("reading the speaker's format")?;
        let rate = in_config.sample_rate();
        let input = Endpoint {
            name: name(&input),
            config: StreamConfig { channels: in_config.channels(), sample_rate: rate, buffer_size: cpal::BufferSize::Default },
            format: in_config.sample_format(),
            device: input,
        };
        let output = Endpoint {
            name: name(&output),
            config: StreamConfig { channels: out_config.channels(), sample_rate: rate, buffer_size: cpal::BufferSize::Default },
            format: out_config.sample_format(),
            device: output,
        };
        Ok(Self { input, output })
    }

    /// The rate the whole path runs at.
    pub fn sample_rate(&self) -> u32 {
        self.input.config.sample_rate
    }

    pub fn input_name(&self) -> &str {
        &self.input.name
    }

    pub fn output_name(&self) -> &str {
        &self.output.name
    }
}

/// What the callbacks and the converting thread share.
#[derive(Default)]
struct Shared {
    /// The first converted block has been queued: silence from now on is a gap.
    started: AtomicBool,
    gaps: AtomicU64,
    /// Delay inside the sound card, in microseconds.
    input_latency: AtomicU64,
    output_latency: AtomicU64,
    failure: Mutex<Option<String>>,
}

/// Measured while running, one per converted block.
#[derive(Clone, Copy, Debug, Default)]
pub struct Meter {
    pub input_db: f64,
    pub output_db: f64,
    pub block_ms: f64,
    pub compute_ms: f64,
    /// Estimated time from the microphone to the speaker for this block.
    pub latency_ms: f64,
    /// Times the speaker ran out of audio.
    pub gaps: u64,
    /// Input blocks skipped because conversion fell behind.
    pub skipped: u64,
}

pub struct Options {
    /// Silence queued before the first block, so that a slightly slower block does not leave a gap.
    pub margin: Duration,
}

impl Default for Options {
    fn default() -> Self {
        Self { margin: Duration::from_millis(30) }
    }
}

fn peak_db(samples: &[f32]) -> f64 {
    let peak = samples.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    20.0 * (f64::from(peak) + 1e-6).log10()
}

fn report(shared: &Arc<Shared>) -> impl FnMut(cpal::Error) + Send + 'static {
    let shared = shared.clone();
    move |error: cpal::Error| {
        // a glitch or a follow-the-default switch keeps the stream running
        if !matches!(error.kind(), ErrorKind::Xrun | ErrorKind::DeviceChanged | ErrorKind::RealtimeDenied)
            && let Ok(mut failure) = shared.failure.lock()
        {
            failure.get_or_insert_with(|| error.to_string());
        }
    }
}

fn capture<T>(endpoint: &Endpoint, mut queue: Producer, shared: &Arc<Shared>, worker: thread::Thread) -> Result<Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = usize::from(endpoint.config.channels).max(1);
    let used = channels.min(2);
    let state = shared.clone();
    let stream = endpoint.device.build_input_stream(
        endpoint.config,
        move |data: &[T], info: &cpal::InputCallbackInfo| {
            let stamp = info.timestamp();
            state.input_latency.store(stamp.callback.duration_since(stamp.capture).as_micros() as u64, Ordering::Relaxed);
            let mono = data.chunks_exact(channels).map(|frame| frame[..used].iter().map(|&s| f32::from_sample_(s)).sum::<f32>() / used as f32);
            queue.push_iter(mono);
            worker.unpark();
        },
        report(shared),
        None,
    )?;
    Ok(stream)
}

fn playback<T>(endpoint: &Endpoint, mut queue: Consumer, shared: &Arc<Shared>) -> Result<Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = usize::from(endpoint.config.channels).max(1);
    let state = shared.clone();
    let mut mono = vec![0.0f32; endpoint.config.sample_rate as usize];
    let stream = endpoint.device.build_output_stream(
        endpoint.config,
        move |data: &mut [T], info: &cpal::OutputCallbackInfo| {
            let stamp = info.timestamp();
            state.output_latency.store(stamp.playback.duration_since(stamp.callback).as_micros() as u64, Ordering::Relaxed);
            let frames = (data.len() / channels).min(mono.len());
            let got = queue.pop(&mut mono[..frames]);
            if got < frames {
                mono[got..frames].fill(0.0);
                if state.started.load(Ordering::Relaxed) {
                    state.gaps.fetch_add(1, Ordering::Relaxed);
                }
            }
            for (frame, &sample) in data.chunks_exact_mut(channels).zip(&mono[..frames]) {
                // the voice goes to the front pair; any other speakers stay silent
                for (channel, out) in frame.iter_mut().enumerate() {
                    *out = T::from_sample_(if channel < 2 { sample } else { 0.0 });
                }
            }
        },
        report(shared),
        None,
    )?;
    Ok(stream)
}

macro_rules! with_format {
    ($format:expr, $build:ident, $($args:expr),*) => {
        match $format {
            SampleFormat::F32 => $build::<f32>($($args),*),
            SampleFormat::I16 => $build::<i16>($($args),*),
            SampleFormat::I32 => $build::<i32>($($args),*),
            SampleFormat::I24 => $build::<cpal::I24>($($args),*),
            SampleFormat::U16 => $build::<u16>($($args),*),
            other => Err(anyhow!("the sound card uses an unsupported sample format ({other})")),
        }
    };
}

/// Convert from the microphone to the speaker until `stop` is set or a device fails.
/// `on_block` is told about every converted block.
pub fn run<M: BlockModel>(
    processor: &mut Processor<M>,
    devices: &Devices,
    options: &Options,
    stop: &AtomicBool,
    on_block: impl FnMut(&Meter),
) -> Result<()> {
    run_tuned(processor, devices, options, stop, |_| {}, on_block)
}

/// [`run`], with `tune` called before every block so settings can change while it runs.
pub fn run_tuned<M: BlockModel>(
    processor: &mut Processor<M>,
    devices: &Devices,
    options: &Options,
    stop: &AtomicBool,
    mut tune: impl FnMut(&mut Processor<M>),
    on_block: impl FnMut(&Meter),
) -> Result<()> {
    run_routed(processor,devices,options,stop,|p,input|{
        tune(p);
        p.process(input)
    },on_block)
}

/// A second playback queue, clocked independently of the main device.
pub struct Monitor {
    _stream:Stream,
    tx:Producer,
    shared:Arc<Shared>,
    pub name:String,
    margin:usize,
}

impl Monitor {
    pub fn open(choice:&str,main:&Devices)->Result<Self>{
        let host=cpal::default_host();
        let dev=choose(host.output_devices()?.collect(),host.default_output_device(),Some(choice),"monitor")?;
        let cfg=dev.default_output_config()?;
        let rate=main.sample_rate();
        let endpoint=Endpoint{name:name(&dev),device:dev,config:StreamConfig{
            channels:cfg.channels(),sample_rate:rate,buffer_size:cpal::BufferSize::Default
        },format:cfg.sample_format()};
        if endpoint.name==main.output.name {bail!("监听设备与主输出相同，请选择另一副耳机。");}
        let (tx,rx)=ring::channel(3*rate as usize);
        let shared=Arc::new(Shared::default());
        let stream=with_format!(endpoint.format,playback,&endpoint,rx,&shared)?;
        stream.play()?;
        Ok(Self{_stream:stream,tx,shared,name:endpoint.name,margin:rate as usize*3/100})
    }
    pub fn push(&mut self,x:&[f32])->Result<()>{
        if let Some(err)=self.shared.failure.lock().ok().and_then(|f|f.clone()){bail!("{err}");}
        let queued=self.tx.len();
        if queued==0 {self.tx.push(&vec![0.;self.margin]);}
        let skip=queued.saturating_sub(self.margin+x.len()/2).min(x.len()/2);
        self.tx.push(&x[skip..]);Ok(())
    }
}

pub fn run_routed<M: BlockModel>(
    processor: &mut Processor<M>, devices: &Devices, options: &Options, stop: &AtomicBool,
    mut process: impl FnMut(&mut Processor<M>, &mut [f32])->Result<Vec<f32>>,
    mut on_block: impl FnMut(&Meter),
) -> Result<()> {
    let layout = *processor.layout();
    let rate = layout.sample_rate;
    let block = layout.block;
    let samples = |d: Duration| (d.as_secs_f64() * f64::from(rate)) as usize;
    let margin = samples(options.margin);
    let slack = (block / 2).max(samples(Duration::from_millis(40)));

    let (input_tx, mut input_rx) = ring::channel(8 * block);
    let (mut output_tx, output_rx) = ring::channel(8 * block + margin);
    let shared = Arc::new(Shared::default());
    let input = with_format!(devices.input.format, capture, &devices.input, input_tx, &shared, thread::current())
        .with_context(|| format!("opening the microphone {}", devices.input.name))?;
    let output = with_format!(devices.output.format, playback, &devices.output, output_rx, &shared)
        .with_context(|| format!("opening the speaker {}", devices.output.name))?;
    output.play().context("starting the speaker")?;
    input.play().context("starting the microphone")?;

    let mut incoming = vec![0.0; block];
    let mut skipped = 0u64;
    let mut heard = Instant::now();
    while !stop.load(Ordering::Relaxed) {
        if let Some(error) = shared.failure.lock().ok().and_then(|f| f.clone()) {
            bail!("the sound card stopped: {error}");
        }
        if input_rx.len() < block {
            // a microphone that goes quiet without an error (unplugged on some drivers)
            if heard.elapsed() > Duration::from_secs(5) {
                bail!("no audio from the microphone for 5 s");
            }
            thread::park_timeout(Duration::from_millis(5));
            continue;
        }
        // behind by two blocks or more: jump to the newest
        while input_rx.len() >= 3 * block {
            input_rx.skip(block);
            skipped += 1;
        }
        input_rx.pop(&mut incoming);
        heard = Instant::now();
        let before=Instant::now();
        let mut converted = process(processor,&mut incoming)?;
        let elapsed=before.elapsed();
        let stats = processor.stats();

        let queued = output_tx.len();
        if !shared.started.load(Ordering::Relaxed) {
            output_tx.push(&vec![0.0; margin]);
        } else if queued > margin + slack {
            let excess = (queued - margin).min(block / 2);
            converted.drain(..excess);
            fade_in(&mut converted, samples(Duration::from_millis(5)));
        }
        let waiting = output_tx.len();
        output_tx.push(&converted);
        shared.started.store(true, Ordering::Relaxed);

        let block_ms = layout.seconds(block) * 1e3;
        let compute_ms = elapsed.as_secs_f64() * 1e3;
        let card_ms = (shared.input_latency.load(Ordering::Relaxed) + shared.output_latency.load(Ordering::Relaxed)) as f64 / 1e3;
        let margin_ms = layout.seconds((layout.crossfade + layout.sola_search).saturating_sub(stats.offset)) * 1e3;
        on_block(&Meter {
            input_db: peak_db(&incoming),
            output_db: peak_db(&converted),
            block_ms,
            compute_ms,
            latency_ms: block_ms + compute_ms + layout.seconds(waiting) * 1e3 + card_ms + margin_ms,
            gaps: shared.gaps.load(Ordering::Relaxed),
            skipped,
        });
    }
    Ok(())
}

/// Ramp the first `length` samples up from zero, so a trimmed splice does not click.
fn fade_in(samples: &mut [f32], length: usize) {
    let length = length.min(samples.len());
    for (i, sample) in samples[..length].iter_mut().enumerate() {
        *sample *= i as f32 / length as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fade_in_ramps_from_zero() {
        let mut samples = vec![1.0; 4];
        fade_in(&mut samples, 2);
        assert_eq!(samples, [0.0, 0.5, 1.0, 1.0]);
    }
}
