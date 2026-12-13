"""Golden vectors for rvc-core's `filter` and `post` modules.

Run with the RVC kit runtime (numpy, scipy, librosa, torch; nothing is installed into it):

    <kit>\\runtime\\python.exe -B tools\\py\\golden_post.py

The reference outputs come from the *real* RVC-Ultra code wherever that can be
imported without a model: `bh, ah`, `change_rms` and `Pipeline.get_f0` (with a
stub in place of the RMVPE network, so the code after the raw f0 runs verbatim).
`Pipeline.vc`'s upsampling and protect mix need a network, so those two lines of
torch are repeated here word for word.

Output: little-endian raw `.bin` files plus `manifest.json` in
`crates/rvc-core/tests/fixtures/post/` (about 1.5 MB). Deterministic: every
random signal uses a fixed seed. Temp files are never written.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import scipy
import scipy.signal._signaltools as _st
from scipy import signal

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent.parent / "crates" / "rvc-core" / "tests" / "fixtures" / "post"
DEFAULT_ULTRA = Path(os.environ.get("RVC_ULTRA_REPO", "RVC-Ultra"))

DTYPES = {"f32": "<f4", "f64": "<f8", "i32": "<i4", "i64": "<i8"}


class Writer:
    """Collects `.bin` fixtures and the manifest entries that describe them."""

    def __init__(self, out: Path):
        self.out = out
        self.total = 0
        self.seen = {}

    def put(self, name: str, arr, dtype: str) -> dict:
        data = np.ascontiguousarray(np.asarray(arr), dtype=DTYPES[dtype])
        raw = data.tobytes()
        key = (dtype, raw)
        if key in self.seen:  # identical bytes already written under another name: reuse the file
            return dict(self.seen[key])
        (self.out / f"{name}.bin").write_bytes(raw)
        self.total += len(raw)
        ref = {"file": f"{name}.bin", "dtype": dtype, "len": int(data.size)}
        self.seen[key] = ref
        return dict(ref)


def hexf(values) -> list:
    return [float(v).hex() for v in np.ravel(values)]


def sine(n, hz, sr=16000, amp=0.5, phase=0.0):
    t = np.arange(n) / sr
    return amp * np.sin(2 * np.pi * hz * t + phase)


# --------------------------------------------------------------------------- filter


def gen_highpass(w: Writer, bh, ah):
    rng = np.random.default_rng(20261211)
    cases = []

    def add(name, x, note=""):
        x = np.asarray(x, dtype=np.float32)
        entry = {"name": name, "note": note, "input": w.put(f"hp_{name}_in", x, "f32")}
        try:
            y = signal.filtfilt(bh, ah, x)
        except ValueError as e:  # too short: scipy raises, the Rust port returns None
            entry["expect_error"] = True
            entry["error"] = str(e)
        else:
            assert y.dtype == np.float64, y.dtype
            entry["expect_error"] = False
            entry["output"] = w.put(f"hp_{name}_out", y, "f64")
        cases.append(entry)

    n = 3000
    add("sine100", sine(n, 100), "passband")
    add("sine30", sine(n, 30), "stopband, low")
    add("sine48", sine(n, 48), "at the cut-off")
    add("mix", sine(n, 25) + sine(n, 440, amp=0.3) + 0.1 * rng.standard_normal(n), "hum + tone + noise")
    add("dc_offset", 0.4 + sine(n, 200, amp=0.2), "constant offset: initial conditions from the edge sample")
    add("step", np.concatenate([np.full(1500, 0.5), np.full(1500, -0.3)]), "edge sample is non-zero, then a jump")
    add("noise", 0.3 * rng.standard_normal(4000), "white noise")
    add("const", np.full(500, 0.37), "constant input: only the zi residue is left")
    add("silence", np.zeros(2000), "all zeros")
    add("ramp", np.linspace(-0.9, 0.9, 2000), "slow ramp, large edge values")
    big = 0.2 * rng.standard_normal(6000) + sine(6000, 150, amp=0.4)
    add("long", big, "long recursion run")
    add("tiny_amp", 1e-6 * rng.standard_normal(2000), "very small values")
    add("loud", np.clip(2.0 * rng.standard_normal(2000), -4, 4), "above full scale")
    # padlen = 3 * max(len(a), len(b)) = 18: x must be strictly longer.
    for k in (19, 20, 25, 40, 100):
        add(f"len{k}", rng.standard_normal(k) * 0.3, "just above padlen" if k == 19 else "short")
    for k in (0, 1, 2, 5, 17, 18):
        add(f"len{k}", rng.standard_normal(k) * 0.3, "scipy raises ValueError")
    return cases


# --------------------------------------------------------------------------- reflect_pad


def gen_reflect(w: Writer):
    rng = np.random.default_rng(7)
    cases = []

    def add(name, n, left, right):
        x = rng.standard_normal(n)
        entry = {"name": name, "x": w.put(f"rp_{name}_x", x, "f64"), "left": left, "right": right}
        try:
            y = np.pad(x, (left, right), mode="reflect")
        except ValueError as e:
            entry["expect_error"] = True
            entry["error"] = str(e)
        else:
            entry["expect_error"] = False
            entry["output"] = w.put(f"rp_{name}_y", y, "f64")
        cases.append(entry)

    add("basic", 10, 3, 4)
    add("window", 1000, 80, 80)            # pipeline: window // 2 on both sides
    add("tpad", 300, 2000, 2000)  # like the pipeline's t_pad: pad much longer than the signal -> repeated reflection
    add("long_pad", 5, 20, 17)
    add("longer_pad", 3, 100, 0)
    add("pad2", 2, 7, 9)
    add("pad2_big", 2, 33, 41)
    add("len3", 3, 10, 10)
    add("exact", 6, 5, 5)                  # pad == len - 1: single reflection
    add("exact_plus1", 6, 6, 6)            # one more than a single reflection
    add("right_only", 7, 0, 5)
    add("left_only", 7, 5, 0)
    add("none", 4, 0, 0)
    add("singleton", 1, 4, 5)              # NumPy's legacy behaviour: edge value repeated
    add("singleton_left", 1, 3, 0)
    add("empty_nopad", 0, 0, 0)
    add("empty_pad", 0, 2, 2)              # NumPy raises
    add("asym", 17, 40, 3)
    add("asym2", 17, 3, 71)
    return cases


# --------------------------------------------------------------------------- f0 post-processing


class _StubRmvpe:
    """Stands in for RMVPE: hands back the raw f0 we want `get_f0` to post-process."""

    def __init__(self):
        self.raw = None

    def infer_from_audio(self, x, thred=0.03):
        return self.raw.copy()


def make_get_f0(pipeline_mod):
    pipe = pipeline_mod.Pipeline.__new__(pipeline_mod.Pipeline)
    pipe.sr = 16000
    pipe.window = 160
    pipe.device = "cpu"
    pipe.model_rmvpe = _StubRmvpe()

    def run(raw, up_key):
        pipe.model_rmvpe.raw = np.asarray(raw, dtype=np.float64)
        return pipe.get_f0(np.zeros(160 * len(raw) + 400, dtype=np.float32), len(raw), up_key, "rmvpe")

    return run


def f0_with_pattern(rng, n, voiced, lo=90.0, hi=700.0):
    base = np.exp(rng.uniform(math.log(lo), math.log(hi), n))
    return np.where(voiced, base, 0.0)


def find_half_way_f0(mel_min, mel_max):
    """f0 values for which the *Python* f0_mel lands exactly on k + 0.5 (or one ulp either side)."""
    out = []
    for k in range(1, 255):
        target = k + 0.5
        # invert (mel - min) * 254 / (max - min) + 1 = target, then bisect on the actual float expression
        mel = (target - 1) * (mel_max - mel_min) / 254 + mel_min
        f0 = 700.0 * (math.exp(mel / 1127.0) - 1.0)

        def val(f):
            m = 1127 * np.log(1 + np.float64(f) / 700)
            return (m - mel_min) * 254 / (mel_max - mel_min) + 1

        lo, hi = f0 * (1 - 1e-6), f0 * (1 + 1e-6)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if val(mid) < target:
                lo = mid
            else:
                hi = mid
        f = hi
        out.append(f)
        for step in (-2, -1, 1, 2):
            g = f
            for _ in range(abs(step)):
                g = np.nextafter(g, np.inf if step > 0 else -np.inf)
            out.append(float(g))
    return np.array(out)


def gen_f0(w: Writer, pipeline_mod, f0_mel_min, f0_mel_max):
    rng = np.random.default_rng(1234)
    get_f0 = make_get_f0(pipeline_mod)
    cases = []

    def add(name, raw, up_key, note=""):
        raw = np.asarray(raw, dtype=np.float64)
        coarse, f0bak = get_f0(raw, up_key)
        # The interpolation step alone (exactly the lines of get_f0).
        f = raw.copy()
        try:
            uv = f == 0
            f[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f[~uv])
        except Exception:
            pass
        assert coarse.dtype == np.int32 and f0bak.dtype == np.float64
        cases.append({
            "name": name, "note": note, "up_key": float(up_key),
            "f0": w.put(f"f0_{name}_in", raw, "f64"),
            "interp": w.put(f"f0_{name}_interp", f, "f64"),
            "coarse": w.put(f"f0_{name}_coarse", coarse, "i32"),
            "f0bak": w.put(f"f0_{name}_bak", f0bak.astype(np.float32), "f32"),
        })

    n = 400
    voiced = rng.random(n) > 0.35
    raw = f0_with_pattern(rng, n, voiced)
    for key in (0, 5, -7, 12, -12, 3.5, 24):
        add(f"mixed_k{str(key).replace('-', 'm').replace('.', 'p')}", raw, key, "random voiced/unvoiced gaps")
    # leading / trailing unvoiced frames: np.interp holds the nearest voiced value
    edges = f0_with_pattern(rng, 200, np.ones(200, bool))
    edges[:17] = 0
    edges[-9:] = 0
    edges[100:104] = 0
    add("edges", edges, 0, "unvoiced at both ends and in the middle")
    add("edges_k4", edges, 4)
    add("all_unvoiced", np.zeros(120), 0, "np.interp raises on empty xp; get_f0 swallows it and leaves f0 unchanged")
    add("all_unvoiced_k7", np.zeros(120), 7)
    add("all_voiced", f0_with_pattern(rng, 150, np.ones(150, bool)), 2)
    single = np.zeros(80)
    single[41] = 233.0
    add("single_voiced", single, -5, "a single voiced frame fills everything")
    first_only = np.zeros(30)
    first_only[0] = 440.0
    add("first_only", first_only, 0)
    last_only = np.zeros(30)
    last_only[-1] = 120.0
    add("last_only", last_only, 0)
    add("empty", np.zeros(0), 0, "no frames")
    add("one_frame_unvoiced", np.zeros(1), 0)
    add("one_frame_voiced", np.array([300.0]), 0)
    # clamping at both ends of the mel scale
    extremes = np.array([0.0, 1.0, 10.0, 30.0, 49.9, 50.0, 50.1, 1099.0, 1100.0, 1101.0, 2000.0, 5000.0, 20000.0, 1e7])
    add("extremes", extremes, 0, "below f0_min (clamp to 1) and above f0_max (clamp to 255)")
    add("extremes_k12", extremes, 12)
    add("extremes_km24", extremes, -24)
    # exact half-way values of the quantisation: np.rint rounds half to even
    half = find_half_way_f0(f0_mel_min, f0_mel_max)
    add("halfway", half, 0, "f0 chosen so that the Python mel value is exactly k + 0.5 (and +-1,2 ulp)")
    # a long realistic contour for statistics
    m = 3000
    t = np.arange(m)
    contour = 200 * 2 ** (0.5 * np.sin(2 * np.pi * t / 700) + 0.3 * np.sin(2 * np.pi * t / 90))
    contour = np.where(rng.random(m) > 0.2, contour * (1 + 0.01 * rng.standard_normal(m)), 0.0)
    add("long_contour", contour, 3, "3 000 frames")
    return cases


# --------------------------------------------------------------------------- vc(): upsample and protect


def gen_vc(w: Writer, torch, F):
    rng = np.random.default_rng(99)
    up_cases, protect_cases = [], []

    for frames, dim in ((1, 4), (7, 768), (30, 128)):  # torch refuses 0 frames
        feats = rng.standard_normal((1, frames, dim)).astype(np.float32)
        t = torch.from_numpy(feats)
        # Pipeline.vc:  feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        out = F.interpolate(t.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        up_cases.append({
            "name": f"f{frames}_d{dim}", "frames": frames, "dim": dim,
            "input": w.put(f"up_f{frames}_d{dim}_in", feats, "f32"),
            "output": w.put(f"up_f{frames}_d{dim}_out", out.contiguous().numpy(), "f32"),
        })

    def add_protect(name, frames, dim, protect, pitchf, note=""):
        feats = rng.standard_normal((1, frames, dim)).astype(np.float32)
        feats0 = rng.standard_normal((1, frames, dim)).astype(np.float32)
        pitchf = np.asarray(pitchf, dtype=np.float32)
        feats_t, feats0_t = torch.from_numpy(feats), torch.from_numpy(feats0)
        pitchf_t = torch.from_numpy(pitchf).unsqueeze(0)
        # Pipeline.vc, verbatim:
        pitchff = pitchf_t.clone()
        pitchff[pitchf_t > 0] = 1
        pitchff[pitchf_t < 1] = protect
        pitchff = pitchff.unsqueeze(-1)
        out = feats_t * pitchff + feats0_t * (1 - pitchff)
        out = out.to(feats0_t.dtype)
        protect_cases.append({
            "name": name, "note": note, "frames": frames, "dim": dim, "protect": protect,
            "feats": w.put(f"pr_{name}_feats", feats, "f32"),
            "feats0": w.put(f"pr_{name}_feats0", feats0, "f32"),
            "pitchf": w.put(f"pr_{name}_pitchf", pitchf, "f32"),
            "output": w.put(f"pr_{name}_out", out.contiguous().numpy(), "f32"),
        })

    n = 40
    pf = np.where(rng.random(n) > 0.4, np.exp(rng.uniform(math.log(90), math.log(600), n)), 0.0)
    add_protect("basic", n, 96, 0.33, pf, "mixed voiced/unvoiced")
    add_protect("protect0", n, 48, 0.0, pf, "protect = 0: unvoiced frames take the raw features")
    add_protect("protect_half", n, 48, 0.5, pf)
    add_protect("protect_third_rounding", n, 96, 1 / 3, pf, "protect is rounded to float32 on assignment")
    # pitchf strictly between 0 and 1: `pitchff[pitchf > 0] = 1` runs first, but the second mask is on the
    # *original* pitchf, so (0, 1) gets protect, not 1.
    add_protect("fractional", 8, 16, 0.25, [0.0, 0.5, 0.999999, 1.0, 1.5, 2.0, -3.0, 440.0], "pitchf in (0,1) -> protect")
    add_protect("single", 1, 8, 0.4, [200.0])
    return up_cases, protect_cases


# --------------------------------------------------------------------------- change_rms


def gen_rms(w: Writer, pipeline_mod, librosa, torch, F):
    rng = np.random.default_rng(555)
    rms_cases, linear_cases, change_cases = [], [], []

    def add_rms(name, y, sr):
        y = np.asarray(y)
        frame, hop = sr // 2 * 2, sr // 2
        r = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)
        assert r.dtype == np.float32 and r.shape[0] == 1
        rms_cases.append({
            "name": name, "sr": sr, "in_dtype": "f64" if y.dtype == np.float64 else "f32",
            "input": w.put(f"rms_{name}_in", y, "f64" if y.dtype == np.float64 else "f32"),
            "output": w.put(f"rms_{name}_out", r[0], "f32"),
        })

    def voice_like(n, sr, seed):
        g = np.random.default_rng(seed)
        t = np.arange(n) / sr
        env = 0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t) ** 2
        return env * (0.4 * np.sin(2 * np.pi * 220 * t) + 0.05 * g.standard_normal(n))

    # data1: 16 kHz float64 (post-filtfilt); data2: float32 at the model rate
    add_rms("a16_short", voice_like(5000, 16000, 1), 16000)          # one frame: numpy sums a contiguous column
    add_rms("a16_one_hop", voice_like(8000, 16000, 2), 16000)        # exactly one hop -> 2 frames
    add_rms("a16_odd", voice_like(9345, 16000, 4), 16000)
    add_rms("a40", voice_like(14001, 40000, 5).astype(np.float32), 40000)
    add_rms("a48", voice_like(17001, 48000, 6).astype(np.float32), 48000)
    add_rms("a32_tiny", voice_like(900, 32000, 7).astype(np.float32), 32000)
    add_rms("a40_silence", np.zeros(3000, np.float32), 40000)

    def add_linear(name, src_len, out_len, dtype):
        src = np.abs(rng.standard_normal(src_len)).astype(dtype)
        r = F.interpolate(torch.from_numpy(src).unsqueeze(0).unsqueeze(0), size=out_len, mode="linear").squeeze()
        linear_cases.append({
            "name": name, "dtype": "f32" if dtype == np.float32 else "f64",
            "input": w.put(f"lin_{name}_in", src, "f32" if dtype == np.float32 else "f64"),
            "out_len": out_len,
            "output": w.put(f"lin_{name}_out", r.numpy(), "f32" if dtype == np.float32 else "f64"),
        })

    add_linear("up_small", 6, 100, np.float32)
    add_linear("up_big", 11, 8000, np.float32)
    add_linear("down", 100, 7, np.float32)
    add_linear("same", 9, 9, np.float32)
    add_linear("single_in", 1, 50, np.float32)
    add_linear("odd", 13, 9997, np.float32)

    def add_change(name, data1, sr1, data2, sr2, rate):
        d1 = np.asarray(data1, dtype=np.float64)
        d2 = np.asarray(data2, dtype=np.float32)
        out = pipeline_mod.change_rms(d1, sr1, d2.copy(), sr2, rate)
        assert out.dtype == np.float32 and out.shape == d2.shape
        change_cases.append({
            "name": name, "sr1": sr1, "sr2": sr2, "rate": rate,
            "data1": w.put(f"ch_{name}_d1", d1, "f64"),
            "data2": w.put(f"ch_{name}_d2", d2, "f32"),
            "output": w.put(f"ch_{name}_out", out, "f32"),
        })

    # The pipeline hands over the 16 kHz filtered input and the synthesised float32 audio at the model rate
    d1 = voice_like(10000, 16000, 11)
    d2 = voice_like(16000, 40000, 12).astype(np.float32) * 0.6 + 0.01 * rng.standard_normal(16000).astype(np.float32)
    add_change("r0p5_40k", d1, 16000, d2, 40000, 0.5)
    d2s = voice_like(16000, 32000, 13).astype(np.float32) * 0.4
    for rate in (0.0, 0.9):
        add_change(f"r{str(rate).replace('.', 'p')}_32k", d1, 16000, d2s, 32000, rate)
    d2b = voice_like(16000, 48000, 14).astype(np.float32) * 0.2
    add_change("r0p33_48k", d1, 16000, d2b, 48000, 0.33)
    # silent stretches: the 1e-6 floor on rms2 and zero rms1
    d1d = np.concatenate([voice_like(2500, 16000, 17), np.zeros(2500), voice_like(2000, 16000, 18)])
    d2d = np.concatenate([voice_like(5000, 40000, 19), np.zeros(5000), voice_like(4000, 40000, 20)]).astype(np.float32)
    add_change("silence_gap", d1d, 16000, d2d, 40000, 0.4)
    # very short audio: one frame
    add_change("short", voice_like(4000, 16000, 21), 16000, voice_like(10000, 40000, 22).astype(np.float32), 40000, 0.5)
    # different durations on purpose (synthesised audio slightly longer than the source)
    add_change("len_mismatch", voice_like(6000, 16000, 23), 16000, voice_like(15123, 40000, 24).astype(np.float32), 40000, 0.5)
    # data2 shorter than its own frame
    add_change("tiny", voice_like(3000, 16000, 25), 16000, voice_like(300, 40000, 26).astype(np.float32), 40000, 0.5)
    return rms_cases, linear_cases, change_cases


# --------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--ultra", type=Path, default=DEFAULT_ULTRA, help="RVC-Ultra checkout (read only)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for stale in args.out.glob("*.bin"):
        stale.unlink()

    sys.path.insert(0, str(args.ultra))
    import librosa
    import torch
    import torch.nn.functional as F
    import infer.vc.pipeline as pipeline_mod  # the real module: bh, ah, change_rms, Pipeline.get_f0

    bh, ah = pipeline_mod.bh, pipeline_mod.ah
    w = Writer(args.out)

    zi = _st.lfilter_zi(bh, ah)
    f0_mel_min = 1127 * np.log(1 + 50 / 700)
    f0_mel_max = 1127 * np.log(1 + 1100 / 700)

    manifest = {
        "generator": "tools/py/golden_post.py",
        "versions": {
            "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "librosa": librosa.__version__, "torch": torch.__version__,
        },
        "constants": {
            "butter_b": hexf(bh), "butter_a": hexf(ah), "lfilter_zi": hexf(zi),
            "padlen": 3 * max(len(ah), len(bh)),
            "f0_mel_min": float(f0_mel_min).hex(), "f0_mel_max": float(f0_mel_max).hex(),
            "librosa_rms_defaults": {"center": True, "pad_mode": "constant", "dtype": "float32"},
        },
    }
    manifest["highpass"] = gen_highpass(w, bh, ah)
    manifest["reflect_pad"] = gen_reflect(w)
    manifest["f0"] = gen_f0(w, pipeline_mod, f0_mel_min, f0_mel_max)
    manifest["upsample2x"], manifest["protect"] = gen_vc(w, torch, F)
    manifest["rms"], manifest["linear"], manifest["change_rms"] = gen_rms(w, pipeline_mod, librosa, torch, F)

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=0), encoding="utf-8")
    print(f"wrote {len(list(args.out.glob('*.bin')))} fixtures, {w.total / 1e6:.2f} MB of binary data -> {args.out}")


if __name__ == "__main__":
    main()
