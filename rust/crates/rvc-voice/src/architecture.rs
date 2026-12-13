//! The synthesizer's shape, from a voice's `config` list (the arguments of `SynthesizerTrn*`):
//!
//! ```text
//! [spec_channels, segment_size, inter_channels, hidden_channels, filter_channels, n_heads,
//!  n_layers, kernel_size, p_dropout, resblock, resblock_kernel_sizes, resblock_dilation_sizes,
//!  upsample_rates, upsample_initial_channel, upsample_kernel_sizes, spk_embed_dim, gin_channels, sr]
//! ```

use crate::{checkpoint::Checkpoint, pickle::Value};
use anyhow::{Context, Result, ensure};

#[derive(Clone, Debug, PartialEq)]
pub struct Architecture {
    pub version: String,
    pub f0: bool,
    /// Content feature width: 256 for v1, 768 for v2.
    pub phone_dim: usize,
    pub inter_channels: usize,
    pub hidden_channels: usize,
    pub filter_channels: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub kernel_size: usize,
    pub resblock: String,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub upsample_rates: Vec<usize>,
    pub upsample_initial_channel: usize,
    pub upsample_kernel_sizes: Vec<usize>,
    /// Rows of the speaker table (the file's own, not the config's: RVC overrides it the same way).
    pub n_spk: usize,
    pub gin_channels: usize,
    pub sample_rate: u32,
}

fn int(v: &Value, what: &str) -> Result<usize> {
    let i = v.as_int().with_context(|| format!("config {what} is not an integer"))?;
    usize::try_from(i).with_context(|| format!("config {what} is negative"))
}

fn ints(v: &Value, what: &str) -> Result<Vec<usize>> {
    v.items().with_context(|| format!("config {what} is not a list"))?.iter().map(|x| int(x, what)).collect()
}

impl Architecture {
    pub fn of(checkpoint: &Checkpoint) -> Result<Self> {
        let c = &checkpoint.config;
        ensure!(c.len() == 18, "config has {} entries, RVC's has 18", c.len());
        let version = checkpoint.version.clone();
        let phone_dim = match version.as_str() {
            "v1" => 256,
            "v2" => 768,
            other => anyhow::bail!("unknown voice version {other:?}"),
        };
        let resblock = match &c[9] {
            Value::Str(s) => s.clone(),
            other => other.as_int().map(|i| i.to_string()).context("config resblock")?,
        };
        let n_spk = *checkpoint.tensor("emb_g.weight")?.shape.first().context("emb_g.weight has no rows")?;
        let sample_rate = match &c[17] {
            Value::Str(s) => s.trim_end_matches('k').parse::<u32>().map(|k| k * 1000).context("config sample rate")?,
            other => int(other, "sample rate")? as u32,
        };
        Ok(Self {
            version,
            f0: checkpoint.f0,
            phone_dim,
            inter_channels: int(&c[2], "inter_channels")?,
            hidden_channels: int(&c[3], "hidden_channels")?,
            filter_channels: int(&c[4], "filter_channels")?,
            n_heads: int(&c[5], "n_heads")?,
            n_layers: int(&c[6], "n_layers")?,
            kernel_size: int(&c[7], "kernel_size")?,
            resblock,
            resblock_kernel_sizes: ints(&c[10], "resblock_kernel_sizes")?,
            resblock_dilation_sizes: c[11]
                .items()
                .context("config resblock_dilation_sizes")?
                .iter()
                .map(|d| ints(d, "resblock_dilation_sizes"))
                .collect::<Result<_>>()?,
            upsample_rates: ints(&c[12], "upsample_rates")?,
            upsample_initial_channel: int(&c[13], "upsample_initial_channel")?,
            upsample_kernel_sizes: ints(&c[14], "upsample_kernel_sizes")?,
            n_spk,
            gin_channels: int(&c[16], "gin_channels")?,
            sample_rate,
        })
    }

    /// Output samples per frame (the product of the upsample rates).
    pub fn upp(&self) -> usize {
        self.upsample_rates.iter().product()
    }

    /// What decides the networks' graph: everything but the speaker count and the sample rate
    /// (the speaker embedding is looked up outside the graph, the sine source is made outside it).
    /// Voices with equal keys share a template.
    pub fn graph_key(&self) -> String {
        let list = |v: &[usize]| v.iter().map(usize::to_string).collect::<Vec<_>>().join("-");
        format!(
            "{}-{}-p{}-i{}-h{}-f{}-a{}x{}-k{}-r{}-rk{}-rd{}-u{}-uc{}-uk{}-g{}",
            self.version,
            if self.f0 { "f0" } else { "nof0" },
            self.phone_dim,
            self.inter_channels,
            self.hidden_channels,
            self.filter_channels,
            self.n_heads,
            self.n_layers,
            self.kernel_size,
            self.resblock,
            list(&self.resblock_kernel_sizes),
            self.resblock_dilation_sizes.iter().map(|d| list(d)).collect::<Vec<_>>().join("_"),
            list(&self.upsample_rates),
            self.upsample_initial_channel,
            list(&self.upsample_kernel_sizes),
            self.gin_channels,
        )
    }
}
