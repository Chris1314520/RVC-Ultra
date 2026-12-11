"""RVC-Ultra training: the same training with less work that is thrown away.

1. Log-only measurements. On every step official RVC measures the gradient size of
   each parameter, one at a time, and copies every number back from the GPU before
   it moves on: 725 round trips a step for a v2 model, plus 18 for the
   per-discriminator losses. The clip value is None, so nothing is clipped; the
   numbers only feed the training log, which is written once every `log_interval`
   steps. Ultra takes these measurements with the official code, but only on the
   steps that write them.

2. Discriminator gradients in the generator step. The generator loss runs through
   the discriminator, and official RVC lets that backward pass fill in gradients
   for the discriminator's own weights as well. Nothing reads them: the
   discriminator has already taken its step, and its gradients are cleared before
   its next backward pass. Ultra holds the discriminator's weights out of that
   backward pass; the generator's gradients flow through it exactly as before.
   Under multi-GPU training (DistributedDataParallel), which expects a gradient for
   every weight, the official step is kept.

3. Launch gaps in the discriminator. Its forward and backward passes are recorded
   as CUDA graphs after the first step and replayed from then on, when the GPU has
   the memory to spare (train/ultra_graphs.py). RVC_ULTRA_TRAIN_GRAPH=0 turns only
   this off.

The learned weights do not change (`tools/ultra_train_bench.py --verify` compares
them bit for bit). `RVC_ULTRA=0` restores the official step.
"""
import os

import torch
from torch.nn.parallel import DistributedDataParallel

from infer import ultra
from infer.module import commons
from train.ultra_graphs import GraphedDiscriminator

_graphed = {}   # id(net_d) -> (net_d, GraphedDiscriminator), kept across epochs


def logging_step(rank, global_step, log_interval):
    """The condition under which train.py writes the training log."""
    return rank == 0 and global_step % log_interval == 0


def loss_details(logging):
    """Whether this step must read the per-discriminator losses back from the GPU."""
    return logging or not ultra.enabled()


def grad_norm(parameters, logging):
    """The total gradient norm for the log, or None on a step that does not log.

    commons.clip_grad_value_(parameters, None) only measures; it never changes a
    gradient, so skipping it leaves training untouched.
    """
    if logging or not ultra.enabled():
        return commons.clip_grad_value_(parameters, None)
    return None


def freeze_discriminator(net_d):
    """Before the generator step: keep its backward pass out of net_d's weights.

    Returns whether net_d was frozen; pass that to release_discriminator once the
    generator's backward pass is done.
    """
    if not ultra.enabled() or isinstance(net_d, DistributedDataParallel):
        return False
    net_d.requires_grad_(False)
    return True


def release_discriminator(net_d, frozen):
    """After the generator's backward pass: net_d trains again on the next step."""
    if frozen:
        net_d.requires_grad_(True)


def discriminator(net_d, logger=None):
    """net_d as train.py's step should call it: replayed from CUDA graphs when it can be."""
    if (not ultra.enabled() or os.environ.get("RVC_ULTRA_TRAIN_GRAPH", "1") != "1"
            or isinstance(net_d, DistributedDataParallel)
            or not torch.cuda.is_available() or not next(net_d.parameters()).is_cuda):
        return net_d
    entry = _graphed.get(id(net_d))
    if entry is None or entry[0] is not net_d:
        entry = _graphed[id(net_d)] = (net_d, GraphedDiscriminator(net_d, logger.info if logger else None))
    return entry[1]
