"""Training step: RVC-Ultra against official RVC, on synthetic batches.

    runtime\\python.exe tools\\ultra_train_bench.py --verify [--sr 40k] [--steps 16]
    runtime\\python.exe tools\\ultra_train_bench.py [--sr 40k] [--bs 4] [--rounds 30] [--json out.json]

The step below is train/train.py's step for a v2 voice with pitch, line for line,
with the same helpers (train/ultra_train.py, train/losses.py). RVC_ULTRA=0 selects
the official step and RVC_ULTRA=1 the Ultra one, switched between steps inside a
single process. Models start from random weights; no pretrained model, dataset or
voice is needed.

--verify  trains official, official again, then Ultra for a few steps from the same
          weights, batches and random seeds with deterministic GPU kernels, and
          compares every generator and discriminator weight bit for bit. The first
          and last steps write the log, so both kinds of step are covered. fp16 loss
          scaling skips the first updates while it overflows (about nine steps for
          the generator), so the check also counts the steps on which each network
          really changed and passes only if both did.
timing    one step of each, in alternating order, `--rounds` times; reports the
          median step time of each and the median of the paired ratios. Running
          both in one process keeps them on the same GPU clock: a laptop GPU that
          throttles mid-run would otherwise favour whichever ran first. These steps
          are not logging steps; a logging step (one in `log_interval`, 200 by
          default) measures exactly as official RVC does.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {"32k": "v2/32k.json", "40k": "v1/40k.json", "48k": "v2/48k.json"}  # as webui.py picks for v2


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verify", action="store_true", help="compare learned weights bit for bit")
    ap.add_argument("--sr", default="40k", choices=sorted(CONFIGS))
    ap.add_argument("--bs", type=int, default=4, help="batch size (WebUI default on an 8 GB GPU)")
    ap.add_argument("--steps", type=int, default=16, help="--verify: training steps per run")
    ap.add_argument("--rounds", type=int, default=30, help="timing: steps of each kind")
    ap.add_argument("--json", help="timing: also write the result here")
    return ap.parse_args()


args = parse()
if args.json:
    args.json = os.path.abspath(args.json)   # before chdir below
if args.verify:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)   # torch.cuda.amp, weight_norm: as train.py
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.nn import functional as F

from configs.config import get_training_dtype
from infer.module import commons
from infer.module.models import MultiPeriodDiscriminatorV2, SynthesizerTrnMs768NSFsid
from train import ultra_train
from train.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from train.mel_processing import mel_spectrogram_torch, spec_to_mel_torch, spectrogram_torch

if not torch.cuda.is_available():
    sys.exit("needs a CUDA GPU")
with open(ROOT / "configs" / CONFIGS[args.sr], encoding="utf8") as f:
    cfg = json.load(f)
TRAIN, DATA, MODEL = cfg["train"], cfg["data"], cfg["model"]
SR, HOP = DATA["sampling_rate"], DATA["hop_length"]
IS_HALF = get_training_dtype() == torch.float16
DEV = torch.device("cuda:0")
LOG_INTERVAL = TRAIN["log_interval"]
PRINT = SimpleNamespace(info=print)   # stands in for train.py's logger


def synthetic_batches(count, seed=7):
    """Batches shaped like 3-4 s training slices (one 300-400 frame bucket)."""
    g = torch.Generator().manual_seed(seed)
    lo = 1127 * torch.log(torch.tensor(1 + 50 / 700))
    hi = 1127 * torch.log(torch.tensor(1 + 1100 / 700))
    batches = []
    for _ in range(count):
        lens, _ = torch.sort(torch.randint(300, 400, (args.bs,), generator=g), descending=True)
        frames = int(lens.max())
        phone = torch.randn(args.bs, frames, 768, generator=g) * 0.5
        f0 = 150 + 80 * torch.sin(2 * torch.pi * 0.7 * torch.arange(frames) / 100)
        pitchf = f0.repeat(args.bs, 1)
        pitch = ((1127 * torch.log(1 + pitchf / 700) - lo) * 254 / (hi - lo) + 1).round().clamp(1, 255).long()
        phase = torch.cumsum(torch.repeat_interleave(f0, HOP) / SR, 0)
        wave = (0.3 * torch.sin(2 * torch.pi * phase) + 0.05 * torch.randn(frames * HOP, generator=g))
        wave = wave.repeat(args.bs, 1).unsqueeze(1)
        for i, n in enumerate(lens.tolist()):
            phone[i, n:] = 0
            pitch[i, n:] = 0
            pitchf[i, n:] = 0
            wave[i, :, n * HOP:] = 0
        spec = spectrogram_torch(wave.squeeze(1), DATA["filter_length"], SR, HOP, DATA["win_length"])[:, :, :frames]
        sid = torch.zeros(args.bs, dtype=torch.long)
        batches.append([x.to(DEV) for x in (phone, lens, pitch, pitchf, spec, lens.clone(), wave, lens * HOP, sid)])
    return batches


class Trainer:
    """One generator/discriminator pair with its optimizers, as train.py sets them up."""

    def __init__(self, seed=1234):
        torch.manual_seed(seed)
        self.net_g = SynthesizerTrnMs768NSFsid(DATA["filter_length"] // 2 + 1, TRAIN["segment_size"] // HOP,
                                               **MODEL, is_half=IS_HALF, sr=SR).to(DEV)
        self.net_d = MultiPeriodDiscriminatorV2(MODEL["use_spectral_norm"]).to(DEV)
        kw = dict(lr=TRAIN["learning_rate"], betas=TRAIN["betas"], eps=TRAIN["eps"])
        self.optim_g = torch.optim.AdamW(self.net_g.parameters(), **kw)
        self.optim_d = torch.optim.AdamW(self.net_d.parameters(), **kw)
        self.scaler = GradScaler(enabled=IS_HALF)
        self.net_g.train()
        self.net_d.train()

    def step(self, batch, global_step, rank=0):
        """train/train.py's step (pitch model), returning the logged gradient norms."""
        net_g, net_d, optim_g, optim_d, scaler = self.net_g, self.net_d, self.optim_g, self.optim_d, self.scaler
        phone, phone_lengths, pitch, pitchf, spec, spec_lengths, wave, wave_lengths, sid = batch
        logging_step = ultra_train.logging_step(rank, global_step, LOG_INTERVAL)
        disc = ultra_train.discriminator(net_d, PRINT)
        with autocast(enabled=IS_HALF):
            y_hat, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g(
                phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid)
            mel = spec_to_mel_torch(spec, DATA["filter_length"], DATA["n_mel_channels"], SR,
                                    DATA["mel_fmin"], DATA["mel_fmax"])
            y_mel = commons.slice_segments(mel, ids_slice, TRAIN["segment_size"] // HOP)
            with autocast(enabled=False):
                y_hat_mel = mel_spectrogram_torch(y_hat.float().squeeze(1), DATA["filter_length"],
                                                  DATA["n_mel_channels"], SR, HOP, DATA["win_length"],
                                                  DATA["mel_fmin"], DATA["mel_fmax"])
            if IS_HALF:
                y_hat_mel = y_hat_mel.half()
            wave = commons.slice_segments(wave, ids_slice * HOP, TRAIN["segment_size"])
            y_d_hat_r, y_d_hat_g, _, _ = disc(wave, y_hat.detach())
            with autocast(enabled=False):
                loss_disc, losses_disc_r, losses_disc_g = discriminator_loss(
                    y_d_hat_r, y_d_hat_g, details=ultra_train.loss_details(logging_step))
        optim_d.zero_grad()
        scaler.scale(loss_disc).backward()
        scaler.unscale_(optim_d)
        grad_norm_d = ultra_train.grad_norm(net_d.parameters(), logging_step)
        scaler.step(optim_d)

        frozen_d = ultra_train.freeze_discriminator(net_d)
        with autocast(enabled=IS_HALF):
            y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = disc(wave, y_hat)
            with autocast(enabled=False):
                loss_mel = F.l1_loss(y_mel, y_hat_mel) * TRAIN["c_mel"]
                loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * TRAIN["c_kl"]
                loss_fm = feature_loss(fmap_r, fmap_g)
                loss_gen, losses_gen = generator_loss(y_d_hat_g)
                loss_gen_all = loss_gen + loss_fm + loss_mel + loss_kl
        optim_g.zero_grad()
        scaler.scale(loss_gen_all).backward()
        ultra_train.release_discriminator(net_d, frozen_d)
        scaler.unscale_(optim_g)
        grad_norm_g = ultra_train.grad_norm(net_g.parameters(), logging_step)
        scaler.step(optim_g)
        scaler.update()
        # train.py's loop keeps these until the next step overwrites them, and with
        # them this step's autograd graph; the CUDA graph capture must cope with that.
        self.carried = (loss_disc, loss_gen_all, y_d_hat_r, y_d_hat_g, fmap_r, fmap_g)
        return grad_norm_d, grad_norm_g

    def weights(self):
        return {f"{tag}.{k}": v.detach().cpu().clone()
                for tag, net in (("G", self.net_g), ("D", self.net_d))
                for k, v in net.state_dict().items()}


def arm(name):
    os.environ["RVC_ULTRA"] = "1" if name == "ultra" else "0"


def run(name, batches):
    """Weights after training, the logged norms, and how many steps changed G and D."""
    arm(name)
    trainer = Trainer()
    torch.manual_seed(99)   # slice offsets and NSF phase noise, as in a fresh training run
    probes = {"G": next(trainer.net_g.parameters()), "D": next(trainer.net_d.parameters())}
    updated = {tag: 0 for tag in probes}
    logged = []
    for step, b in zip(global_steps(), batches):
        before = {tag: p.detach().clone() for tag, p in probes.items()}
        logged.append(trainer.step(b, step))
        for tag, p in probes.items():
            updated[tag] += not torch.equal(before[tag], p)
    torch.cuda.synchronize()
    return trainer.weights(), logged, updated


def global_steps():
    """First and last steps write the log: the first while fp16 loss scaling still
    overflows (official RVC logs inf/nan there), the last once it has settled."""
    return list(range(args.steps - 1)) + [LOG_INTERVAL]


def compare(a, b):
    differing = [k for k in a if not torch.equal(a[k], b[k])]
    worst = max(((a[k].float() - b[k].float()).abs().max().item() for k in differing), default=0.0)
    return len(differing), worst


def same_number(x, y):
    return x == y or (x != x and y != y)   # nan equals nan here


def verify():
    if args.steps < 2:
        sys.exit("--steps must be at least 2")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    batches = synthetic_batches(args.steps)
    official, log_a, updated = run("official", batches)
    again, _, _ = run("official", batches)
    ultra, log_u, _ = run("ultra", batches)
    same_twice, worst_twice = compare(official, again)
    diff, worst = compare(official, ultra)
    logs = [i for i, step in enumerate(global_steps()) if step % LOG_INTERVAL == 0]
    logs_match = all(same_number(a, u) for i in logs for a, u in zip(log_a[i], log_u[i]))
    skipped = all(x is None for i, pair in enumerate(log_u) if i not in logs for x in pair)
    print(f"{args.sr}, batch {args.bs}, {args.steps} steps, {len(official)} weight tensors")
    print(f"steps that changed the weights: generator {updated['G']}, discriminator {updated['D']}")
    print(f"official vs official: {same_twice} tensors differ (max {worst_twice:.3g})")
    print(f"official vs Ultra:    {diff} tensors differ (max {worst:.3g})")
    for i in logs:
        print(f"logged gradient norms, global step {global_steps()[i]} (D, G): "
              f"official {log_a[i]}, Ultra {log_u[i]}")
    print(f"Ultra skipped the measurement on every non-logging step: {skipped}")
    if same_twice:
        print("official RVC itself is not repeatable here, so bit-for-bit comparison is not meaningful")
        sys.exit(2)
    if not all(updated.values()):
        print("a network never changed in these steps (fp16 overflow); run more --steps")
        sys.exit(2)
    ok = diff == 0 and logs_match and skipped
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def timing():
    batches = synthetic_batches(6)
    trainer = Trainer()
    names = ["official", "ultra"]
    for k in range(4):                      # warm-up: cuDNN, allocator, both code paths
        for name in names:
            arm(name)
            trainer.step(batches[k % len(batches)], k + 1)
    times = {name: [] for name in names}
    for r in range(args.rounds):
        for name in (names if r % 2 == 0 else names[::-1]):
            arm(name)
            torch.cuda.synchronize()
            start = time.perf_counter()
            trainer.step(batches[r % len(batches)], r + 1)   # never a logging step
            torch.cuda.synchronize()
            times[name].append((time.perf_counter() - start) * 1000)
    med = {name: statistics.median(v) for name, v in times.items()}
    paired = statistics.median(o / u for o, u in zip(times["official"], times["ultra"]))
    result = {
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "sr": args.sr,
        "batch_size": args.bs, "rounds": args.rounds, "dtype": "fp16" if IS_HALF else "fp32",
        "median_ms": {k: round(v, 1) for k, v in med.items()},
        "speedup_of_medians": round(med["official"] / med["ultra"], 3),
        "speedup_paired_median": round(paired, 3),
    }
    print(json.dumps(result))
    if args.json:
        with open(args.json, "w", encoding="utf8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    verify() if args.verify else timing()
