"""RVC-Ultra training: the discriminator replayed from CUDA graphs.

The discriminator always receives the same input size (a fixed-length slice of
audio) and runs as hundreds of small GPU kernels, which Python launches one at a
time; the GPU waits between them. After one ordinary step, its forward and backward
passes are recorded once as CUDA graphs and replayed on every later step: the same
kernels on the same numbers, launched together.

Two graph pairs are recorded, one per way train.py calls the discriminator:
  discriminator step  y_hat detached, the discriminator's weights learn; only the
                      two score lists are recorded (train.py discards the feature
                      maps here) and the call returns None in their place
  generator step      y_hat carries gradient back to the generator, the
                      discriminator's weights are held (train/ultra_train.py)

Same numbers as the ordinary step. torch.cuda.make_graphed_callables would turn off
autocast's weight-cast cache, under which a weight cast to fp16 once per step is
shared by the real and the generated pass and their gradients are summed in fp16;
without it the two passes cast separately and the sum is taken in fp32, which
changes the learned weights. The capture below keeps the cache on inside the graph,
exactly as the ordinary step has it, and clears it around the capture so that no
cast made outside the graph is reused inside it.

Memory: the graphs keep their buffers between steps, about 0.7 GB at batch size 4.
The discriminator gradients the generator step no longer computes (ultra_train.py)
make up for it: peak memory stays about that of official RVC. The graphs are
recorded only when their room is free both now and at the peak of an ordinary step;
otherwise training stays on the ordinary step. If recording fails, training goes on
with the ordinary step when the GPU has recovered, and stops with instructions when
it has not. RVC_ULTRA_TRAIN_GRAPH=0 turns the graphs off.
"""
import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

try:
    from torch.func import functional_call
except ImportError:   # torch < 2.0
    from torch.nn.utils.stateless import functional_call

MARGIN = 512 << 20   # free memory to leave at the projected peak


def _autocast_state():
    try:
        enabled, dtype = torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda")
    except TypeError:   # torch < 2.4
        enabled, dtype = torch.is_autocast_enabled(), torch.get_autocast_gpu_dtype()
    return enabled, dtype, torch.is_autocast_cache_enabled()


def _signature(net_d, wave, y_hat):
    params_learn = next(net_d.parameters()).requires_grad
    return (tuple(wave.shape), wave.dtype, tuple(y_hat.shape), y_hat.dtype, y_hat.requires_grad,
            params_learn, net_d.training, _autocast_state())


def _capture(module, inputs, select, pool):
    """select(module(*inputs)) recorded as a forward and a backward graph, replayed
    through autograd.

    Runs under the caller's autocast state; the module's weights that require grad
    now receive gradients on replay. Inside the graphs the module runs on stand-ins:
    fresh tensors that share the memory of its inputs and weights but carry no
    gradient history. Ordinary steps leave such history behind on the default stream
    (train.py keeps the last loss until the next step, weight_norm keeps the last
    weight it computed on the module), and a capture that reached it would fail.
    """
    names, params = zip(*module.named_parameters())
    static_in = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in inputs)
    n = len(static_in)

    def forward():
        ins = tuple(t.detach().requires_grad_(t.requires_grad) for t in static_in)
        weights = tuple(p.detach().requires_grad_(p.requires_grad) for p in params)
        torch.clear_autocast_cache()
        out = select(functional_call(module, dict(zip(names, weights)), ins))
        torch.clear_autocast_cache()
        return out, ins + weights

    def backward(out, surface, grad_outputs):
        outs = [o for o in tree_flatten(out)[0] if o.requires_grad]
        got = iter(torch.autograd.grad(outs, [t for t in surface if t.requires_grad], grad_outputs))
        return tuple(next(got) if t.requires_grad else None for t in surface)

    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):          # cuDNN/cuBLAS set-up stays out of the graphs
        for _ in range(3):
            out, surface = forward()
            backward(out, surface, [torch.zeros_like(o) for o in tree_flatten(out)[0] if o.requires_grad])
        del out, surface
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    fwd, bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(fwd, pool=pool):
        out, surface = forward()
    flat, spec = tree_flatten(out)
    grad_out = tuple(torch.empty_like(o) if o.requires_grad else None for o in flat)
    with torch.cuda.graph(bwd, pool=pool):
        grad_in = backward(out, surface, [g for g in grad_out if g is not None])
    held = [i for i, o in enumerate(flat) if not o.requires_grad]

    class Graphed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *args):
            for s, a in zip(static_in, args[:n]):
                if s.data_ptr() != a.data_ptr():
                    s.copy_(a)
            fwd.replay()
            res = tuple(o.detach() for o in flat)
            ctx.mark_non_differentiable(*(res[i] for i in held))
            return res

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, *grads):
            for s, g in zip(grad_out, grads):
                if s is not None:
                    s.copy_(g)
            bwd.replay()
            return tuple(g.detach() if g is not None else None for g in grad_in)

    def call(*args):
        return tree_unflatten(list(Graphed.apply(*args, *params)), spec)

    return call


class GraphedDiscriminator:
    """Called like net_d by train.py's step; see the module docstring."""

    def __init__(self, net_d, log=None):
        self.net_d = net_d
        self.log = log or (lambda msg: None)
        self.state = "measure"   # first step ordinary, then "graph" or "eager"
        self.graphs = {}         # signature -> replay function
        self.steps = 0           # discriminator steps seen
        self.kept = {}           # memory each ordinary call kept for its backward pass

    def __call__(self, wave, y_hat):
        discriminator_step = not y_hat.requires_grad
        if discriminator_step:
            if self.state == "measure" and self.steps:
                self._record(wave, y_hat)
            self.steps += 1
        call = self.graphs.get(_signature(self.net_d, wave, y_hat)) if self.state == "graph" else None
        if call is not None:
            out = call(wave, y_hat)
            return (*out, None, None) if discriminator_step else out
        if self.state != "measure":
            return self.net_d(wave, y_hat)
        before = torch.cuda.memory_allocated()
        out = self.net_d(wave, y_hat)
        self.kept[discriminator_step] = torch.cuda.memory_allocated() - before
        return out

    def _record(self, wave, y_hat):
        net_d = self.net_d
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_reserved()          # the ordinary step just taken
        torch.cuda.empty_cache()
        # The graphs hold at most about what the ordinary calls kept (measured at
        # 40k: 0.7 GB against 0.9 GB at batch size 4). They must fit now, and beside
        # the peak of an ordinary step.
        need = sum(self.kept.values())
        free, _ = torch.cuda.mem_get_info()
        if min(free, free + torch.cuda.memory_reserved() - peak) < need + MARGIN:
            self._give_up(f"not enough free GPU memory (about {need >> 20} MB needed)")
            return
        before = torch.cuda.memory_reserved()
        try:
            pool = torch.cuda.graph_pool_handle()
            # Discriminator step: as called now (y_hat detached, weights learn).
            d_call = _capture(net_d, (wave, y_hat), lambda out: out[:2], pool)
            d_sig = _signature(net_d, wave, y_hat)
            # Generator step: y_hat carries gradient, the weights are held.
            y_grad = y_hat.detach().requires_grad_(True)
            net_d.requires_grad_(False)
            try:
                g_call = _capture(net_d, (wave, y_grad), lambda out: out, pool)
                g_sig = _signature(net_d, wave, y_grad)
            finally:
                net_d.requires_grad_(True)
            torch.cuda.synchronize()
        except Exception as e:
            self._recover(e)
            return
        torch.cuda.empty_cache()                         # warm-up blocks of the side stream
        graphs = torch.cuda.memory_reserved() - before
        free, _ = torch.cuda.mem_get_info()
        if free + torch.cuda.memory_reserved() - graphs - peak < MARGIN:
            del d_call, g_call
            self._give_up(f"not enough free GPU memory ({graphs >> 20} MB needed)")
            return
        self.graphs = {d_sig: d_call, g_sig: g_call}
        self.state = "graph"
        self.log(f"RVC-Ultra: discriminator replayed from CUDA graphs ({graphs >> 20} MB)")

    def _recover(self, error):
        """A capture failed. Carry on with the ordinary step if the GPU still works."""
        try:
            torch.ones(1, device="cuda").add_(1)
            torch.cuda.synchronize()
        except Exception:
            raise RuntimeError(
                "RVC-Ultra could not record the discriminator's CUDA graphs, and the GPU "
                "did not recover. Start the training again with RVC_ULTRA_TRAIN_GRAPH=0 "
                "set; nothing else changes.") from error
        # The allocator may still count the failed capture as running, and emptying
        # its cache would then raise; the ordinary step does not need it.
        self._give_up(f"could not record ({type(error).__name__}: {error})", release=False)

    def _give_up(self, why, release=True):
        self.graphs = {}
        self.state = "eager"
        if release:
            torch.cuda.empty_cache()
        self.log(f"RVC-Ultra: discriminator CUDA graphs off, {why}")
