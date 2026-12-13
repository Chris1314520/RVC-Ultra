"""The two networks rvc-rs synthesizes with, as exportable PyTorch modules over RVC-Ultra's
`SynthesizerTrn*`. Import after putting the RVC-Ultra checkout on `sys.path`.

    acoustic   phone [1,T,dim] f16, lengths [1] i64, pitch [1,T] i64 (f0 voices only),
               noise [1,inter,T] f16, g [1,gin,1] f16  ->  z [1,inter,T] f16
               The body of `SynthesizerTrn*.infer()` up to the vocoder, with the
               `torch.randn_like(m_p)` draw given as `noise` so a run is reproducible:
                   z_p = (m_p + exp(logs_p) * noise * 0.66666) * x_mask
                   z   = flow(z_p, x_mask, g, reverse=True) * x_mask
               The speaker embedding `g = emb_g(sid)` is a row of a table: the caller looks it up,
               so the graph does not depend on the voice's speaker count.
    vocoder    f0 voices: x [1,inter,T'] f16, sine [1,T'*upp,1] f16, g -> audio [1,1,T'*upp] f16
               sine is SineGen's output rounded to FP16, as `SourceModuleHnNSF` does before its
               `l_linear` + tanh, which the graph applies. Voices without pitch (`Generator`): x, g -> audio.
               No centre-only slicing: the caller slices x and the source and trims the audio.

Dynamic length. The relative-position attention of `enc_p` (window 10) is written with Python
integers derived from the sequence length (`_get_relative_embeddings` slices and pads with
`max(length - 11, 0)`, the relative<->absolute conversion reshapes to `length * 2 * length`),
which a trace freezes at the length it saw (official RVC issue #1830). The exported graph uses the
same relative attention with the band written out directly: with window w the embedding for query
i and key j is `emb[j - i + w]` when |j - i| <= w and a zero vector otherwise, so

    scores[i, j]  += q_i . emb_k[j - i + w]          (a [t, 2w+1] band scattered into [t, t])
    output[i]     += sum_r p[i, i + r - w] emb_v[r]   (the band of p gathered out of [t, t])

Both are the products the padded/reshaped formulation computes, minus the multiplications by zero
padding; only the order of floating-point accumulation in the final matmul can differ.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from infer.module import attentions
from infer.module.models import (
    SynthesizerTrnMs256NSFsid, SynthesizerTrnMs256NSFsid_nono,
    SynthesizerTrnMs768NSFsid, SynthesizerTrnMs768NSFsid_nono,
)

CLASSES = {("v1", 1): SynthesizerTrnMs256NSFsid, ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
           ("v2", 1): SynthesizerTrnMs768NSFsid, ("v2", 0): SynthesizerTrnMs768NSFsid_nono}


def build(config, version, f0, device):
    """`SynthesizerTrn*` as RVC-Ultra builds it for inference (infer/vc/modules.py get_vc), without
    weights: FP16 on `device`, no `enc_q`, weight norm still attached."""
    net_g = CLASSES[(version, int(f0))](*config, is_half=True)
    del net_g.enc_q
    return net_g.eval().to(device).half()


# ---------------------------------------------------------------- attention

def attention_banded(self, query, key, value, mask=None):
    """`MultiHeadAttention.attention` with the relative-position terms written as a band (see the
    module docstring); written with tensor shapes only, so it traces with a dynamic length."""
    b, d, t_s = key.size()
    t_t = query.size(2)
    heads, k_channels, w = self.n_heads, self.k_channels, self.window_size
    query = query.view(b, heads, k_channels, t_t).transpose(2, 3)
    key = key.view(b, heads, k_channels, t_s).transpose(2, 3)
    value = value.view(b, heads, k_channels, t_s).transpose(2, 3)
    assert self.heads_share and self.window_size is not None and self.block_length is None
    assert not self.proximal_bias

    width = 2 * w + 1
    scaled = query / math.sqrt(k_channels)
    scores = torch.matmul(scaled, key.transpose(-2, -1))
    # band position r of row i sits at key j = i + r - w
    rows = torch.arange(t_t, device=query.device).unsqueeze(1)
    cols = rows + torch.arange(width, device=query.device).unsqueeze(0) - w          # [t, 2w+1]
    inside = ((cols >= 0) & (cols < t_s)).to(query.dtype)
    cols = cols.clamp(0, t_s - 1).expand(b, heads, t_t, width)                       # outside: weight 0

    band = torch.matmul(scaled, self.emb_rel_k.unsqueeze(0).transpose(-2, -1)) * inside
    scores = scores.scatter_add(3, cols, band)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e4)
    p_attn = F.softmax(scores, dim=-1)
    p_attn = self.drop(p_attn)
    output = torch.matmul(p_attn, value)
    p_band = torch.gather(p_attn, 3, cols) * inside
    output = output + torch.matmul(p_band, self.emb_rel_v.unsqueeze(0))
    output = output.transpose(2, 3).contiguous().view(b, d, t_t)
    return output, p_attn


class banded_attention:
    """Context manager that swaps the exported attention in."""

    def __enter__(self):
        self.saved = attentions.MultiHeadAttention.attention
        attentions.MultiHeadAttention.attention = attention_banded

    def __exit__(self, *exc):
        attentions.MultiHeadAttention.attention = self.saved


# ---------------------------------------------------------------- graphs

class Acoustic(nn.Module):
    """infer() up to the vocoder, with the sampling noise and the speaker embedding as inputs."""

    def __init__(self, net_g, f0):
        super().__init__()
        self.net_g, self.f0 = net_g, f0

    def forward(self, phone, lengths, *rest):
        net_g = self.net_g
        pitch, noise, g = rest if self.f0 else (None, *rest)
        m_p, logs_p, x_mask = net_g.enc_p(phone, pitch, lengths)
        # torch.exp(logs_p) * torch.randn_like(m_p) * 0.66666: two FP16 roundings, the scalar kept in FP32
        scaled = (torch.exp(logs_p) * noise).float().mul(0.66666).to(m_p.dtype)
        z_p = (m_p + scaled) * x_mask
        z = net_g.flow(z_p, x_mask, g=g, reverse=True)
        return z * x_mask


# the vocoder's names for the source module's 1x1 l_linear, and the voice parameters they hold
SOURCE_LINEAR = {"source_weight": "dec.m_source.l_linear.weight", "source_bias": "dec.m_source.l_linear.bias"}


class Vocoder(nn.Module):
    """GeneratorNSF.forward without the centre-only slicing, fed the SineGen output."""

    def __init__(self, dec):
        super().__init__()
        self.dec = dec
        lin = dec.m_source.l_linear
        # l_linear is a 1x1 Linear: as a graph MatMul it runs as a GEMM with k = 1 over every sample
        # (6 ms for 5 s of audio, an eighth of the whole vocoder), so it is written as the product it
        # is, in FP32 with one FP16 rounding at the end like the GEMM's FP32 accumulation. Its two
        # values are FP32 scalars (a [1, 1] weight broadcast over the samples is 30x slower).
        self.register_buffer("source_weight", lin.weight.detach().float().reshape(()).clone())
        self.register_buffer("source_bias", lin.bias.detach().float().reshape(()).clone())

    def forward(self, x, sine, g):
        d = self.dec
        dtype = d.m_source.l_linear.weight.dtype
        merged = (sine.to(dtype).float() * self.source_weight + self.source_bias).to(dtype)   # sine is FP16 already
        har_source = d.m_source.l_tanh(merged).transpose(1, 2)
        x = d.conv_pre(x)
        x = x + d.cond(g)
        for i, (ups, noise_convs) in enumerate(zip(d.ups, d.noise_convs)):
            x = F.leaky_relu(x, d.lrelu_slope)
            x = ups(x)
            x = x + noise_convs(har_source)
            xs = None
            for j in range(d.num_kernels):
                y = d.resblocks[i * d.num_kernels + j](x)
                xs = y if xs is None else xs + y
            x = xs / d.num_kernels
        x = F.leaky_relu(x)
        x = d.conv_post(x)
        return torch.tanh(x)


class PlainVocoder(nn.Module):
    """Generator.forward (voices without pitch)."""

    def __init__(self, dec):
        super().__init__()
        self.dec = dec

    def forward(self, x, g):
        return self.dec(x, g=g)


# ---------------------------------------------------------------- reference (original modules)

def reference_acoustic(net_g, f0, phone, lengths, pitch, noise, g):
    """infer()'s own modules (original attention), with the noise and speaker embedding given."""
    m_p, logs_p, x_mask = net_g.enc_p(phone, pitch if f0 else None, lengths)
    z_p = (m_p + torch.exp(logs_p) * noise * 0.66666) * x_mask
    z = net_g.flow(z_p, x_mask, g=g, reverse=True)
    return z * x_mask
