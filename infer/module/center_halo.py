"""Prove how much context a retained, frame-aligned waveform window needs.
Only the built-in NSF decoder graph is admitted. -1 means use full decoding.
"""


def center_halo_frames(dec, nn, blocks):
    def radius(c):
        if (type(c) is not nn.Conv1d or c.stride != (1,) or c.padding_mode != "zeros"
                or not isinstance(c.padding, tuple)):
            return -1
        p = c.padding[0]
        return p if c.dilation[0] * (c.kernel_size[0] - 1) == 2 * p else -1

    halo = radius(dec.conv_pre)
    post = radius(dec.conv_post)
    if halo < 0 or post < 0 or not dec.ups or dec.num_kernels < 1:
        return -1
    if (len(dec.ups) != len(dec.noise_convs)
            or len(dec.resblocks) != len(dec.ups) * dec.num_kernels):
        return -1
    scale = 1
    for i, (up, noise) in enumerate(zip(dec.ups, dec.noise_convs)):
        if (type(up) is not nn.ConvTranspose1d or up.padding_mode != "zeros"
                or up.output_padding != (0,) or up.dilation != (1,)):
            return -1
        s, p, k = up.stride[0], up.padding[0], up.kernel_size[0]
        if s < 1 or k - 2 * p != s:
            return -1
        scale *= s
        # A transposed convolution with k=s+2p spreads the boundary error
        # of h input frames into no more than s*h+p samples on either side.
        halo = s * halo + p
        if (type(noise) is not nn.Conv1d or noise.padding_mode != "zeros"
                or not isinstance(noise.padding, tuple)):
            return -1
        step = noise.stride[0]
        if dec.upp % scale or step != dec.upp // scale:
            return -1
        npad = noise.padding[0]
        width = 1 + noise.dilation[0] * (noise.kernel_size[0] - 1)
        if not -step <= 2 * npad - width < 0:
            return -1  # an integral packet of source samples must map to a whole stage
        halo = max(halo, (max(npad, width - 1 - npad) + step - 1) // step + 1)
        longest = 0
        for j in range(i * dec.num_kernels, (i + 1) * dec.num_kernels):
            branch = dec.resblocks[j]
            if type(branch) is blocks.ResBlock1:
                if len(branch.convs1) != len(branch.convs2):
                    return -1
                convs = list(branch.convs1) + list(branch.convs2)
            elif type(branch) is blocks.ResBlock2:
                convs = list(branch.convs)
            else:
                return -1
            radii = [radius(c) for c in convs]
            if not radii or min(radii) < 0:
                return -1
            longest = max(longest, sum(radii))
        halo += longest
    if scale != dec.upp:
        return -1
    return (halo + post + scale - 1) // scale
