//! The facts about a voice the synthesis code needs, read from its `.pth` and its template.

use anyhow::{Context, Result, ensure};
use rvc_voice::Voice;

/// The 1x1 `l_linear` of `SourceModuleHnNSF`: `merged = tanh(weight * sine + bias)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceLinear {
    pub weight: f32,
    pub bias: f32,
}

#[derive(Clone, Debug)]
pub struct VoiceInfo {
    /// `v1` (256-dim content features) or `v2` (768).
    pub version: String,
    /// Whether the voice takes pitch (NSF vocoder) or not (plain HiFi-GAN).
    pub f0: bool,
    pub tgt_sr: u32,
    /// Samples per frame: the product of the vocoder's upsample rates.
    pub upp: usize,
    pub phone_dim: usize,
    pub inter_channels: usize,
    pub gin_channels: usize,
    pub n_spk: usize,
    /// `GeneratorNSF.offline_center_halo`: how many frames a cut spreads (`None`: no centre-only vocoding).
    pub center_halo: Option<usize>,
    /// Only for voices with pitch.
    pub source: Option<SourceLinear>,
}

impl VoiceInfo {
    pub fn of(voice: &Voice) -> Result<Self> {
        let (arch, template) = (&voice.architecture, &voice.template);
        let source = if arch.f0 {
            let close = |a: Option<f32>, b: f32| a.is_some_and(|a| (a - b).abs() < 1e-7);
            ensure!(
                close(template.sine_amp, rvc_core::sine::SINE_AMP) && close(template.noise_std, rvc_core::sine::NOISE_STD),
                "the template's sine source constants differ from rvc-core's"
            );
            // as the halved model holds them, widened to FP32 by the vocoder
            let scalar = |key: &str| -> Result<f32> {
                let t = voice.checkpoint.tensor(key)?;
                ensure!(t.numel() == 1, "{key} has {} values, expected 1", t.numel());
                Ok(t.to_f16()?[0].to_f32())
            };
            Some(SourceLinear {
                weight: scalar("dec.m_source.l_linear.weight").context("source module")?,
                bias: scalar("dec.m_source.l_linear.bias").context("source module")?,
            })
        } else {
            None
        };
        Ok(Self {
            version: arch.version.clone(),
            f0: arch.f0,
            tgt_sr: arch.sample_rate,
            upp: arch.upp(),
            phone_dim: arch.phone_dim,
            inter_channels: arch.inter_channels,
            gin_channels: arch.gin_channels,
            n_spk: arch.n_spk,
            center_halo: template.center_halo.filter(|_| arch.f0),
            source,
        })
    }
}
