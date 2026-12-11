"""Optional FP16 CUDA vocoder convolutions with the original weights."""
import os

import torch
from torch import nn
from torch.nn import functional as F


class _ChannelsLastConv(nn.Module):
    def __init__(self, source):
        super().__init__()
        if hasattr(source, "weight_g") and hasattr(source, "weight_v"):
            nn.utils.remove_weight_norm(source)
        self.register_buffer("weight", source.weight.detach().unsqueeze(2).to(memory_format=torch.channels_last))
        self.register_buffer("bias", None if source.bias is None else source.bias.detach())
        self.stride = (1, source.stride[0])
        self.padding = (0, source.padding[0])
        self.dilation = (1, source.dilation[0])
        self.groups = source.groups
        self.transposed = isinstance(source, nn.ConvTranspose1d)
        if self.transposed:
            self.output_padding = (0, source.output_padding[0])

    def forward(self, x):
        x = x.unsqueeze(2).contiguous(memory_format=torch.channels_last)
        if self.transposed:
            y = F.conv_transpose2d(x, self.weight, self.bias, self.stride,
                                   self.padding, self.output_padding, self.groups, self.dilation)
        else:
            y = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return y.squeeze(2)


def prepare_vocoder_cuda(vocoder, mode=None):
    if mode is None:
        mode = os.environ.get("RVC_VOCODER_CUDA_LAYOUT", "0")
    if mode not in ("residual", "full") or vocoder.training:
        return 0
    p = next(vocoder.parameters(), None)
    if (p is None or not p.is_cuda or p.dtype != torch.float16
            or not torch.backends.cudnn.is_available()
            or torch.cuda.get_device_capability(p.device)[0] < 7):
        return 0

    def replace(parent, name, module):
        if (isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)) and module.padding_mode == "zeros"
                and isinstance(module.padding, tuple)):
            setattr(parent, name, _ChannelsLastConv(module))
            return 1
        return 0

    count = 0
    with torch.no_grad():
        for block in vocoder.resblocks:
            for child in block.children():
                if isinstance(child, nn.ModuleList):
                    for name, module in child.named_children():
                        count += replace(child, name, module)
        if mode == "full":
            for group in ("ups", "noise_convs"):
                child = getattr(vocoder, group, None)
                if child is not None:
                    for name, module in child.named_children():
                        count += replace(child, name, module)
            for name in ("conv_pre", "conv_post", "cond"):
                count += replace(vocoder, name, getattr(vocoder, name, None))
    return count
