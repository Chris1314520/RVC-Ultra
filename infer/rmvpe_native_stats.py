"""Hoist only invariant CUDA evaluation BatchNorm statistics, not voice features."""
import torch
from torch import nn


class _FixedStatsBN(nn.Module):
    def __init__(self, original, mean, invstd):
        super().__init__()
        self.original = original
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("invstd", invstd, persistent=False)
        self.eval()

    def forward(self, x):
        if self.training or x.dtype != torch.float16 or not x.is_cuda:
            return self.original(x)
        # Same elementwise CUDA implementation used by aten native_batch_norm.
        return torch.batch_norm_elemt(
            x, self.original.weight, self.original.bias, self.mean, self.invstd, self.original.eps
        )


@torch.no_grad()
def install_fixed_stats(model):
    """Build and self-check all eval constants before replacing any modules."""
    groups = {}
    for parent in model.unet.modules():
        for name, bn in parent.named_children():
            if not isinstance(bn, nn.BatchNorm2d):
                continue
            if (bn.training or not bn.track_running_stats or bn.weight is None or bn.bias is None
                    or not bn.weight.is_cuda or bn.weight.dtype != torch.float16
                    or any(t is None or t.dtype != bn.weight.dtype or t.device != bn.weight.device
                           for t in (bn.bias, bn.running_mean, bn.running_var))):
                return 0
            groups.setdefault((bn.weight.device, bn.eps), []).append((parent, name, bn))

    replacements = []
    for (device, eps), entries in groups.items():
        bns = [item[2] for item in entries]
        def join(key):
            return torch.cat([getattr(bn, key).detach() for bn in bns])
        weight, bias = join("weight"), join("bias")
        mean, var = join("running_mean"), join("running_var")
        channels = weight.numel()
        # Deterministic probe consumes no RNG and uses the real eval parameters.
        probe = torch.linspace(-1., 1., channels * 4, device=device,
                               dtype=torch.float32).half().reshape(1, channels, 1, 4)
        reference, fixed_mean, fixed_invstd, _, backend = torch.ops.aten._batch_norm_impl_index(
            probe, weight, bias, mean, var, False, 0., eps, torch.backends.cudnn.enabled
        )
        if (backend != 0 or fixed_mean.shape != mean.shape or fixed_invstd.shape != mean.shape
                or fixed_mean.dtype != torch.float32 or fixed_invstd.dtype != torch.float32):
            return 0
        check = torch.batch_norm_elemt(probe, weight, bias, fixed_mean, fixed_invstd, eps)
        if not torch.equal(reference, check):
            return 0
        off = 0
        for parent, name, bn in entries:
            n = bn.num_features
            replacements.append((parent, name, _FixedStatsBN(
                bn, fixed_mean.narrow(0, off, n), fixed_invstd.narrow(0, off, n)
            )))
            off += n
    for parent, name, layer in replacements:
        setattr(parent, name, layer)
    return len(replacements)



# Give high-resolution, low-channel layers more CUDA blocks without changing
# either the arithmetic or layout. Each original channel occupies 16 adjacent
# ranges in its contiguous input plane; each of those ranges uses the very
# same affine parameters and eval statistics.
_TILES = 16
_MIN_PLANE = 4096


def _as_tiled_planes(x, channels):
    if (x.ndim != 4 or x.shape[0] != 1 or x.shape[1] != channels
            or not x.is_contiguous()):
        return None
    plane = x.shape[2] * x.shape[3]
    # Keep both tensors on the same 32-bit, contiguous CUDA kernel path.
    if plane < _MIN_PLANE or plane % _TILES or x.numel() >= 2**31:
        return None
    return x.view(1, channels * _TILES, 1, plane // _TILES)


class _TiledFixedStatsBN(_FixedStatsBN):
    def __init__(self, layer):
        super().__init__(layer.original, layer.mean, layer.invstd)
        self.channels = self.original.num_features
        for name, value in (
            ("tile_weight", self.original.weight),
            ("tile_bias", self.original.bias),
            ("tile_mean", self.mean),
            ("tile_invstd", self.invstd),
        ):
            self.register_buffer(
                name, value.detach().repeat_interleave(_TILES), persistent=False
            )

    def forward(self, x):
        if (not self.training and not torch.is_grad_enabled()
                and x.is_cuda and x.dtype == torch.float16
                and x.device == self.tile_weight.device
                and self.tile_mean.dtype == torch.float32):
            tiled = _as_tiled_planes(x, self.channels)
            if tiled is not None:
                return torch.batch_norm_elemt(
                    tiled, self.tile_weight, self.tile_bias,
                    self.tile_mean, self.tile_invstd, self.original.eps
                ).view_as(x)
        return super().forward(x)


@torch.no_grad()
def install_tiled_stats(model):
    """Tile only the two shallow stages on each side of the U-Net."""
    replacements = []
    checked = set()
    for parent in model.unet.modules():
        for name, layer in parent.named_children():
            if type(layer) is not _FixedStatsBN:
                continue
            channels = layer.original.num_features
            if channels not in (16, 32):
                continue
            candidate = _TiledFixedStatsBN(layer)
            if channels not in checked:
                # Same NCHW shapes and real stored stats as the network (no
                # user samples). Require bitwise parity including sign.
                width = 128 if channels == 16 else 64
                shape = (1, channels, 64, width)
                probe = torch.linspace(-8., 8., shape[-2] * shape[-1],
                                       device=layer.mean.device, dtype=torch.float32)
                probe = (probe.view(1, 1, *shape[2:])
                         + layer.mean.view(1, channels, 1, 1)).half()
                expected = layer(probe)
                actual = candidate(probe)
                if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
                    return 0
                checked.add(channels)
            replacements.append((parent, name, candidate))
    for parent, name, layer in replacements:
        setattr(parent, name, layer)
    return len(replacements)
