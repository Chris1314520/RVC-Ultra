"""Record RVC-Ultra's offline conversion stage by stage: the reference ("golden")
data every rvc-rs stage is compared against.

    <kit>\\runtime\\python.exe -B golden_dump.py --repo <RVC-Ultra> --assets <kit>\\assets
        --model voice.pth --input take.wav --out %TEMP%\\rvc-golden\\<name>
        [--index voice.index] [--key 0] [--index-rate 0.75] [--protect 0.33]
        [--rms-mix-rate 0.25] [--resample-sr 0] [--seed 1234] [--repeat 1]

One conversion runs exactly as the WebUI's single conversion does (vc_single inside
ultra.offline(), feature cache off) while hooks copy out every intermediate value.
The two random draws of synthesis (the acoustic model's sampling noise and the sine
source's additive noise) are recorded too, so a Rust run fed the same noise must
reproduce the output up to arithmetic rounding. `--repeat N` converts N more times
with other seeds and records how far RVC-Ultra differs from itself, which is the
tolerance for the end-to-end comparison.

Output: one raw little-endian file per array plus manifest.json (name, file, dtype,
shape). It is derived from the audio and voice you feed in, so it stays outside the
repository.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


class Recorder:
    """Writes arrays as raw little-endian files and lists them in a manifest."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.entries = []
        self.names = set()
        self.chunk = -1          # index of the vc() call in progress; -1 before the first
        self.enabled = True

    def scoped(self, name):
        return f"c{self.chunk}.{name}" if self.chunk >= 0 else name

    def put(self, name, value, *, chunked=True):
        if not self.enabled:
            return
        name = self.scoped(name) if chunked else name
        if name in self.names:
            raise RuntimeError(f"recorded twice: {name}")
        array = to_numpy(value)
        if array.dtype == np.bool_:
            array = array.astype(np.uint8)
        array = np.ascontiguousarray(array)
        array = array.astype(array.dtype.newbyteorder("<"), copy=False)
        file = name.replace("/", "_") + ".bin"
        array.tofile(self.folder / file)
        self.names.add(name)
        self.entries.append({"name": name, "file": file, "dtype": array.dtype.str, "shape": list(array.shape)})

    def note(self, name, value):
        """Scalars and small facts go straight into the manifest."""
        if self.enabled:
            self.entries.append({"name": self.scoped(name), "value": value})


class Proxy:
    """Stands in for a module the pipeline imported, overriding a few of its functions."""

    def __init__(self, inner, **overrides):
        self._inner = inner
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def to_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


class Hooks:
    """Wraps the functions RVC-Ultra's pipeline calls, in the pipeline module's own namespace."""

    def __init__(self, rec, pipeline_module, rmvpe_class, torch):
        self.rec, self.pm, self.torch = rec, pipeline_module, torch
        self.rmvpe_class = rmvpe_class
        self.saved = {}
        self.handles = []

    def install(self, net_g):
        rec, pm, torch = self.rec, self.pm, self.torch

        def swap(owner, name, new):
            self.saved[(owner, name)] = getattr(owner, name)
            setattr(owner, name, new)

        filtfilt = pm.signal.filtfilt

        def rec_filtfilt(b, a, x, *args, **kwargs):
            rec.put("pipeline.input", x, chunked=False)
            y = filtfilt(b, a, x, *args, **kwargs)
            rec.put("pipeline.highpassed", y, chunked=False)
            return y
        swap(pm, "signal", Proxy(pm.signal, filtfilt=rec_filtfilt))

        split_points = pm.split_points

        def rec_split_points(audio, padded, window, center, query):
            points = split_points(audio, padded, window, center, query)
            rec.put("split.padded", padded, chunked=False)
            rec.put("split.points", np.asarray(points, dtype=np.int64), chunked=False)
            return points
        swap(pm, "split_points", rec_split_points)

        infer_from_audio = self.rmvpe_class.infer_from_audio

        def rec_rmvpe(model, audio, thred=0.03):
            f0 = infer_from_audio(model, audio, thred=thred)
            rec.put("pitch.input", audio, chunked=False)
            rec.put("pitch.raw", f0, chunked=False)
            return f0
        swap(self.rmvpe_class, "infer_from_audio", rec_rmvpe)

        get_f0 = pm.Pipeline.get_f0

        def rec_get_f0(pipeline, x, p_len, f0_up_key, f0_method):
            coarse, f0 = get_f0(pipeline, x, p_len, f0_up_key, f0_method)
            rec.put("pitch.coarse", coarse, chunked=False)
            rec.put("pitch.f0", f0, chunked=False)
            return coarse, f0
        swap(pm.Pipeline, "get_f0", rec_get_f0)

        extract = pm.extract_hubert_features

        def rec_extract(model, source, version, *args, **kwargs):
            rec.chunk += 1            # every vc() call starts by extracting content features
            rec.put("content.input", source)
            feats = extract(model, source, version, *args, **kwargs)
            rec.put("content.features", feats)
            return feats
        swap(pm, "extract_hubert_features", rec_extract)

        read_index = pm.faiss.read_index

        class Index:
            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def search(self, x, k):
                score, ix = self._inner.search(x, k)
                rec.put("index.query", x)
                rec.put("index.score", score)
                rec.put("index.ids", ix)
                return score, ix

        def rec_read_index(path):
            index = read_index(path)
            rec.note("index.ntotal", int(index.ntotal))
            rec.note("index.nprobe", int(getattr(index, "nprobe", 0)))
            return Index(index)
        swap(pm, "faiss", Proxy(pm.faiss, read_index=rec_read_index))

        weighted_mix = pm.weighted_mix

        def rec_weighted_mix(vectors, ids, weights):
            mixed = weighted_mix(vectors, ids, weights)
            rec.put("index.weights", weights)
            rec.put("index.mixed", mixed)
            return mixed
        swap(pm, "weighted_mix", rec_weighted_mix)

        run_cuda_graph = pm.run_cuda_graph

        def rec_run(owner, namespace, function, *inputs):
            names = ("phone", "lengths", "pitch", "pitchf", "sid") if len(inputs) == 5 else ("phone", "lengths", "sid")
            for name, value in zip(names, inputs):
                rec.put("synth." + name, value)
            rec.note("synth.namespace", namespace)
            out = run_cuda_graph(owner, namespace, function, *inputs)
            rec.put("synth.output", out)
            return out
        swap(pm, "run_cuda_graph", rec_run)

        change_rms = pm.change_rms

        def rec_change_rms(data1, sr1, data2, sr2, rate):
            rec.put("rms.reference", data1, chunked=False)
            rec.put("rms.input", data2, chunked=False)
            out = change_rms(data1, sr1, data2.copy(), sr2, rate)
            rec.put("rms.output", out, chunked=False)
            return out
        swap(pm, "change_rms", rec_change_rms)

        librosa = pm.librosa

        def rec_resample(y, *, orig_sr, target_sr, **kwargs):
            out = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr, **kwargs)
            rec.put("resample.input", y, chunked=False)
            rec.put("resample.output", out, chunked=False)
            return out
        swap(pm, "librosa", Proxy(librosa, resample=rec_resample))

        randn_like = torch.randn_like
        counter = {"chunk": None, "n": 0}

        def rec_randn_like(tensor, *args, **kwargs):
            noise = randn_like(tensor, *args, **kwargs)
            if counter["chunk"] != rec.chunk:
                counter.update(chunk=rec.chunk, n=0)
            rec.put(f"noise.{counter['n']}", noise)
            counter["n"] += 1
            return noise
        swap(torch, "randn_like", rec_randn_like)

        def output_hook(name, pick):
            def hook(module, args, output):
                for label, value in pick(output).items():
                    rec.put(f"{name}.{label}", value)
            return hook

        self.handles += [
            net_g.enc_p.register_forward_hook(output_hook(
                "acoustic.enc_p", lambda o: {"m": o[0], "logs": o[1], "mask": o[2]})),
            net_g.flow.register_forward_hook(output_hook("acoustic.flow", lambda o: {"z": o})),
        ]
        nsf = hasattr(net_g.dec, "m_source")       # voices without pitch use a plain HiFi-GAN
        if nsf:
            self.handles.append(net_g.dec.m_source.register_forward_hook(
                output_hook("vocoder.source", lambda o: {"sine": o[0]})))

        def dec_hook(module, args, kwargs, output):
            rec.put("vocoder.input", args[0])
            if nsf:
                rec.put("vocoder.f0", args[1])
                rec.note("vocoder.offline_pad_samples", int(kwargs.get("offline_pad_samples", 0)))
                rec.note("vocoder.center_chunks", int(module.offline_center_chunks))
            rec.put("vocoder.output", output)
        self.handles.append(net_g.dec.register_forward_hook(dec_hook, with_kwargs=True))

    def remove(self):
        for handle in self.handles:
            handle.remove()
        for (owner, name), value in self.saved.items():
            setattr(owner, name, value)


def log_mel_distance(a, b, sr, librosa):
    """Mean absolute difference of natural-log mel spectrograms (80 bands), one number."""
    n = min(len(a), len(b))
    mel = lambda y: np.log(np.maximum(librosa.feature.melspectrogram(
        y=y[:n].astype(np.float32), sr=sr, n_fft=2048, hop_length=sr // 100, n_mels=80), 1e-5))
    return float(np.mean(np.abs(mel(a) - mel(b))))


def as_float(audio):
    return audio.astype(np.float32) / 32768.0 if audio.dtype == np.int16 else audio.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="RVC-Ultra checkout")
    parser.add_argument("--assets", required=True, help="folder holding rmvpe/ and hubert_base/")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--index", default="")
    parser.add_argument("--key", type=int, default=0)
    parser.add_argument("--index-rate", type=float, default=0.75)
    parser.add_argument("--protect", type=float, default=0.33)
    parser.add_argument("--rms-mix-rate", type=float, default=0.25)
    parser.add_argument("--resample-sr", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    repo, assets, model = Path(args.repo).resolve(), Path(args.assets).resolve(), Path(args.model).resolve()
    sys.argv = [sys.argv[0]]                      # configs.config parses the command line
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    os.environ["rmvpe_root"] = str(assets / "rmvpe")
    os.environ["weight_root"] = str(model.parent)
    os.environ["RVC_OFFLINE_FEATURE_CACHE"] = "0"  # every run does the full work

    import librosa
    import torch
    import infer.hubert
    import infer.rmvpe
    import infer.vc.pipeline as pipeline_module
    from configs.config import Config
    from infer import ultra
    from infer.audio import AUDIO_LOAD_BACKEND, load_audio
    from infer.vc.modules import VC
    from infer.vc.utils import load_hubert

    infer.hubert.HUBERT_MODEL_PATH = assets / "hubert_base"
    faiss = pipeline_module.faiss

    def read_index(path):
        # faiss.read_index(path) cannot open non-ASCII paths on Windows, and the
        # pipeline then silently runs without the index. Read through Python's file
        # object instead, as the dubbing workbench does (for every run, not just the
        # recorded one).
        with open(path, "rb") as source:
            return faiss.read_index(faiss.PyCallbackIOReader(source.read))
    pipeline_module.faiss = Proxy(faiss, read_index=read_index)
    rec = Recorder(args.out)
    vc = VC(Config())
    vc.get_vc(model.name, args.protect, args.protect)
    vc.hubert_model = load_hubert(vc.config)
    vc.pipeline.use_offline_analysis_cache(False)

    decoded = load_audio(args.input, 16000)
    rec.put("audio.decoded", decoded, chunked=False)
    audio = decoded.copy()
    peak = np.abs(audio).max() / 0.95             # vc_single's input normalisation
    if peak > 1:
        audio /= peak
    rec.put("audio.normalized", audio, chunked=False)

    def convert(seed):
        torch.manual_seed(seed)
        times = [0.0, 0.0, 0.0]
        with ultra.offline():
            return vc.pipeline.pipeline(
                vc.hubert_model, vc.net_g, 0, audio.copy(), times, args.key, "rmvpe", args.index,
                args.index_rate, vc.if_f0, vc.tgt_sr, args.resample_sr, args.rms_mix_rate,
                vc.version, args.protect)

    hooks = Hooks(rec, pipeline_module, infer.rmvpe.RMVPE, torch)
    hooks.install(vc.net_g)
    try:
        output = convert(args.seed)
    finally:
        hooks.remove()
    chunks, rec.chunk = rec.chunk + 1, -1
    rec.put("output", output, chunked=False)

    out_sr = args.resample_sr if vc.tgt_sr != args.resample_sr >= 16000 else vc.tgt_sr
    repeats = []
    for r in range(args.repeat):
        again = convert(args.seed + 1 + r)
        rec.put(f"output.repeat{r + 1}", again, chunked=False)
        a, b = as_float(output), as_float(again)
        repeats.append({
            "seed": args.seed + 1 + r,
            "max_abs_diff": float(np.max(np.abs(a - b))) if len(a) == len(b) else None,
            "log_mel_l1": log_mel_distance(a, b, out_sr, librosa),
        })

    cfg = vc.config
    manifest = {
        "tool": "golden_dump.py",
        "ultra_version": ultra.__version__,
        "torch": torch.__version__,
        "audio_backend": AUDIO_LOAD_BACKEND,
        "settings": {
            "key": args.key, "index_rate": args.index_rate, "protect": args.protect,
            "rms_mix_rate": args.rms_mix_rate, "resample_sr": args.resample_sr,
            "seed": args.seed, "f0_method": "rmvpe", "sid": 0, "has_index": bool(args.index),
        },
        "paths": {"model": str(model), "index": str(Path(args.index).resolve()) if args.index else "",
                  "input": str(Path(args.input).resolve()), "assets": str(assets)},
        "voice": {
            "version": vc.version, "if_f0": int(vc.if_f0), "tgt_sr": int(vc.tgt_sr),
            "config": [c if isinstance(c, (int, float, str)) else list(c) for c in vc.cpt["config"]],
        },
        "pipeline": {
            "is_half": bool(cfg.is_half), "device": str(cfg.device), "window": 160,
            "x_pad": cfg.x_pad, "x_query": cfg.x_query, "x_center": cfg.x_center, "x_max": cfg.x_max,
            "t_pad": vc.pipeline.t_pad, "t_pad_tgt": vc.pipeline.t_pad_tgt,
            "ultra_switches": {name: ultra.value(name) for name in ultra.OFFLINE_DEFAULTS},
        },
        "output_sr": int(out_sr),
        "chunks": chunks,
        "run_to_run": repeats,
        "arrays": [e for e in rec.entries if "file" in e],
        "notes": [e for e in rec.entries if "value" in e],
    }
    (Path(args.out) / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    size = sum((Path(args.out) / e["file"]).stat().st_size for e in manifest["arrays"])
    print(json.dumps({"out": str(Path(args.out)), "arrays": len(manifest["arrays"]), "MB": round(size / 2**20, 1),
                      "chunks": manifest["chunks"], "run_to_run": repeats}))


if __name__ == "__main__":
    main()
