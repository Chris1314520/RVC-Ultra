//! The command line of `rvc live`.

use anyhow::{Context, Result, bail};
use rvc_engine::Device;
use rvc_live::{layout::BlockTiming, model::Settings, processor::PathSettings};
use std::path::PathBuf;

pub struct Args {
    pub ort: Option<PathBuf>,
    pub voice: Option<PathBuf>,
    pub voices: Option<PathBuf>,
    pub templates: Option<PathBuf>,
    pub models: Option<PathBuf>,
    pub hubert: Option<PathBuf>,
    pub hubert_v1: Option<PathBuf>,
    pub rmvpe: Option<PathBuf>,
    pub index: Option<PathBuf>,
    pub no_index: bool,
    pub input: Option<String>,
    pub output: Option<String>,
    pub list_devices: bool,
    pub ask: bool,
    pub model: Settings,
    pub path: PathSettings,
    pub device: Device,
    pub seed: Option<u64>,
    /// Run a file through the path instead of the sound card.
    pub simulate: Option<PathBuf>,
    pub out: Option<PathBuf>,
    /// Device rate a simulation pretends to have.
    pub rate: u32,
    /// Simulate back to back instead of at real-time pace.
    pub fast: bool,
}

pub fn parse(mut args: impl Iterator<Item = String>) -> Result<Args> {
    let mut out = Args {
        ort: None,
        voice: None,
        voices: None,
        templates: None,
        models: None,
        hubert: None,
        hubert_v1: None,
        rmvpe: None,
        index: None,
        no_index: false,
        input: None,
        output: None,
        list_devices: false,
        ask: false,
        model: Settings::default(),
        path: PathSettings { timing: BlockTiming::default(), ..PathSettings::default() },
        device: Device::Cuda,
        seed: None,
        simulate: None,
        out: None,
        rate: 48000,
        fast: false,
    };
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        let number = |text: String| text.parse::<f64>().with_context(|| format!("{arg} wants a number, not {text:?}"));
        match arg.as_str() {
            "--ort" => out.ort = Some(value()?.into()),
            "--voice" => out.voice = Some(value()?.into()),
            "--voices" => out.voices = Some(value()?.into()),
            "--templates" => out.templates = Some(value()?.into()),
            "--models" => out.models = Some(value()?.into()),
            "--hubert" => out.hubert = Some(value()?.into()),
            "--hubert-v1" => out.hubert_v1 = Some(value()?.into()),
            "--rmvpe" => out.rmvpe = Some(value()?.into()),
            "--index" => out.index = Some(value()?.into()),
            "--no-index" => out.no_index = true,
            "--input" => out.input = Some(value()?),
            "--output" => out.output = Some(value()?),
            "--list-devices" => out.list_devices = true,
            "--ask" => out.ask = true,
            "--key" => out.model.key = number(value()?)?,
            "--index-rate" => out.model.index_rate = number(value()?)?,
            "--sid" => out.model.sid = value()?.parse().context("--sid")?,
            "--block" => out.path.timing.block = number(value()?)?,
            "--crossfade" => out.path.timing.crossfade = number(value()?)?,
            "--extra" => out.path.timing.extra = number(value()?)?,
            "--threshold" => out.path.threshold_db = number(value()?)?,
            "--rms-mix-rate" => out.path.rms_mix_rate = number(value()?)?,
            "--device" => out.device = Device::parse(&value()?)?,
            "--seed" => out.seed = Some(value()?.parse().context("--seed")?),
            "--simulate" => out.simulate = Some(value()?.into()),
            "--out" => out.out = Some(value()?.into()),
            "--rate" => out.rate = value()?.parse().context("--rate")?,
            "--fast" => out.fast = true,
            other => bail!("unknown option {other}"),
        }
    }
    out.path.timing.check()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_of(line: &str) -> Result<Args> {
        parse(line.split_whitespace().map(str::to_string))
    }

    #[test]
    fn defaults_are_the_workbenchs() {
        let args = parse_of("--voice v.pth").unwrap();
        assert_eq!(args.path.timing, BlockTiming::default());
        assert_eq!((args.model.key, args.model.index_rate, args.path.rms_mix_rate), (0.0, 0.75, 0.25));
    }

    #[test]
    fn reads_the_knobs_and_refuses_bad_ones() {
        let args = parse_of("--block 0.15 --crossfade 0.08 --key -5 --input 2 --output CABLE").unwrap();
        assert_eq!((args.path.timing.block, args.path.timing.crossfade, args.model.key), (0.15, 0.08, -5.0));
        assert_eq!((args.input.as_deref(), args.output.as_deref()), (Some("2"), Some("CABLE")));
        assert!(parse_of("--block 3").is_err());
        assert!(parse_of("--block x").is_err());
        assert!(parse_of("--nope").is_err());
    }
}
