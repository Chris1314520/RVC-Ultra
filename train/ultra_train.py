"""RVC-Ultra training: the same training with fewer waits on the GPU.

On every step official RVC measures the gradient size of each parameter, one at a
time, and copies every number back from the GPU before it moves on: 725 round trips
a step for a v2 model, plus 18 for the per-discriminator losses. The clip value is
None, so nothing is clipped; the numbers only feed the training log, which is
written once every `log_interval` steps. Ultra takes these measurements with the
official code, but only on the steps that write them.

The learned weights do not change (`tools/ultra_train_bench.py --verify` compares
them bit for bit). `RVC_ULTRA=0` restores the official step.
"""
from infer import ultra
from infer.module import commons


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
