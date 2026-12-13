"""Export the synthesizer *templates* rvc-rs loads voices into: the two networks of
`rvc_graphs.py` for one architecture, with every voice parameter left out of the file.

    <kit>\\runtime\\python.exe -B export_template.py <RVC-Ultra repo> <out_dir> [--voice v.pth ...] [--verify v.pth ...]

Without --voice, one template per standard RVC architecture (configs/v1|v2/32k|40k|48k.json, with
and without pitch: 12). --voice adds the architecture of a voice with a non-standard config (only
its config is read). The networks are built with random weights, so no voice is ever written out.

Each template is a folder `<out_dir>/<version>-<sr>-<f0|nof0>/` with
  acoustic.onnx, vocoder.onnx   the graphs; every voice parameter is an initializer whose data is
                                external, in a file named `acoustic.weights` / `vocoder.weights`
                                that does not exist: the loader builds it in memory from the .pth
  template.json                 graph_key (same text as rvc_voice::Architecture::graph_key), the
                                voice-independent facts (upp, channels, offline_center_halo, sine
                                constants), and per model the parameter list: initializer name,
                                state-dict key, dtype, shape, offset and length in the weights file.
A parameter's value is the checkpoint's tensor of that key with weight norm folded
(`torch._weight_norm` in FP16, as `remove_weight_norm` leaves it), converted to the dtype.

--verify loads each given voice into its template the same way (folded in PyTorch, written to a
weights file in a temporary folder) and checks the ONNX models against PyTorch's own modules at
lengths the export never saw.
"""
import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

LENGTH_EXPORT = 211                     # frames the trace is made at
LENGTHS_VERIFY = (87, 513, 1777, 3001)  # frames the exported models are checked at
ALIGN = 64                              # byte alignment of each parameter in a weights file


def parse():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo", help="RVC-Ultra checkout")
    parser.add_argument("out", help="templates folder")
    parser.add_argument("--voice", nargs="*", default=[], help="also export the architectures of these voices")
    parser.add_argument("--verify", nargs="*", default=[], help="check these voices in their templates")
    parser.add_argument("--only-verify", action="store_true", help="skip exporting")
    return parser.parse_args()


args = parse()
sys.path.insert(0, args.repo)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(os.path.join(os.environ["TEMP"], "rvc-rust-trial-pylib"))   # onnx, only for exporting
os.chdir(args.repo)
sys.argv = [sys.argv[0]]
import numpy as np
import onnx
import torch
from onnx import external_data_helper

import rvc_graphs as graphs

DEVICE = "cuda"
NP_DTYPE = {"f16": np.float16, "f32": np.float32}
ONNX_DTYPE = {onnx.TensorProto.FLOAT16: "f16", onnx.TensorProto.FLOAT: "f32"}


# ---------------------------------------------------------------- architectures

def standard_configs():
    """(name, version, f0, config) of RVC's own architectures. v2 40k uses v1's 40k.json, as RVC does."""
    out = []
    for version in ("v1", "v2"):
        for sr in ("32k", "40k", "48k"):
            path = Path(args.repo) / "configs" / version / f"{sr}.json"
            if not path.exists():
                path = Path(args.repo) / "configs" / "v1" / f"{sr}.json"
            hps = json.loads(path.read_text(encoding="utf-8"))
            d, m = hps["data"], hps["model"]
            config = [d["filter_length"] // 2 + 1, hps["train"]["segment_size"] // d["hop_length"],
                      m["inter_channels"], m["hidden_channels"], m["filter_channels"], m["n_heads"],
                      m["n_layers"], m["kernel_size"], m["p_dropout"], m["resblock"],
                      m["resblock_kernel_sizes"], m["resblock_dilation_sizes"], m["upsample_rates"],
                      m["upsample_initial_channel"], m["upsample_kernel_sizes"], m["spk_embed_dim"],
                      m["gin_channels"], d["sampling_rate"]]
            for f0 in (1, 0):
                out.append((f"{version}-{sr}-{'f0' if f0 else 'nof0'}", version, f0, config))
    return out


def voice_config(path):
    cpt = torch.load(path, map_location="cpu", weights_only=False)
    config = list(cpt["config"])
    config[-3] = cpt["weight"]["emb_g.weight"].shape[0]
    return cpt, cpt.get("version", "v1"), int(cpt.get("f0", 1)), config


def sr_name(sr):
    sr = int(str(sr).rstrip("k")) * (1000 if str(sr).endswith("k") else 1)
    return f"{sr // 1000}k" if sr % 1000 == 0 else str(sr)


def graph_key(version, f0, config):
    """rvc_voice::Architecture::graph_key."""
    dash = lambda v: "-".join(str(int(x)) for x in v)
    phone = {"v1": 256, "v2": 768}[version]
    c = config
    return (f"{version}-{'f0' if f0 else 'nof0'}-p{phone}-i{c[2]}-h{c[3]}-f{c[4]}-a{c[5]}x{c[6]}-k{c[7]}"
            f"-r{c[9]}-rk{dash(c[10])}-rd{'_'.join(dash(d) for d in c[11])}-u{dash(c[12])}-uc{c[13]}"
            f"-uk{dash(c[14])}-g{c[16]}")


# ---------------------------------------------------------------- export

def export_graphs(net_g, f0, folder):
    frames = LENGTH_EXPORT
    dim = net_g.enc_p.emb_phone.in_features
    phone = torch.randn(1, frames, dim, device=DEVICE).half()
    noise = torch.randn(1, net_g.inter_channels, frames, device=DEVICE).half()
    pitch = torch.randint(1, 256, (1, frames), device=DEVICE)
    lengths = torch.tensor([frames], device=DEVICE)
    g = torch.randn(1, net_g.gin_channels, 1, device=DEVICE).half()
    inputs = (phone, lengths, pitch, noise, g) if f0 else (phone, lengths, noise, g)
    names = ["phone", "lengths", "pitch", "noise", "g"] if f0 else ["phone", "lengths", "noise", "g"]
    dynamic = {"phone": {1: "T"}, "noise": {2: "T"}, "z": {2: "T"}}
    if f0:
        dynamic["pitch"] = {1: "T"}
    common = dict(opset_version=17, dynamo=False, do_constant_folding=False)
    with graphs.banded_attention(), torch.no_grad():
        torch.onnx.export(graphs.Acoustic(net_g, f0).eval(), inputs, str(folder / "acoustic.onnx"),
                          input_names=names, output_names=["z"], dynamic_axes=dynamic, **common)
        x = torch.randn(1, net_g.inter_channels, frames, device=DEVICE).half()
        if f0:
            sine = (torch.randn(1, frames * net_g.dec.upp, 1, device=DEVICE) * 0.1).half()
            torch.onnx.export(graphs.Vocoder(net_g.dec).eval(), (x, sine, g), str(folder / "vocoder.onnx"),
                              input_names=["x", "sine", "g"], output_names=["audio"],
                              dynamic_axes={"x": {2: "T"}, "sine": {1: "L"}, "audio": {2: "L"}}, **common)
        else:
            torch.onnx.export(graphs.PlainVocoder(net_g.dec).eval(), (x, g), str(folder / "vocoder.onnx"),
                              input_names=["x", "g"], output_names=["audio"],
                              dynamic_axes={"x": {2: "T"}, "audio": {2: "L"}}, **common)


def externalize(path, prefix, voice_keys):
    """Move every voice parameter of the model at `path` out to `<stem>.weights` (not written) and
    return the parameter list. Initializers that are not voice parameters stay in the file."""
    model = onnx.load(str(path))
    location = path.stem + ".weights"
    tensors, offset, kept = [], 0, []
    for init in model.graph.initializer:
        key = graphs.SOURCE_LINEAR.get(init.name) or (init.name[len(prefix):] if init.name.startswith(prefix) else None)
        if key not in voice_keys:
            kept.append(init.name)
            continue
        dtype = ONNX_DTYPE[init.data_type]
        length = len(init.raw_data)
        assert length == math.prod(init.dims) * np.dtype(NP_DTYPE[dtype]).itemsize, init.name
        external_data_helper.set_external_data(init, location, offset=offset, length=length)
        init.data_location = onnx.TensorProto.EXTERNAL
        init.ClearField("raw_data")
        tensors.append({"name": init.name, "key": key, "dtype": dtype, "shape": list(init.dims),
                        "offset": offset, "length": length})
        offset += (length + ALIGN - 1) // ALIGN * ALIGN
    path.write_bytes(model.SerializeToString())
    return {"file": path.name, "weights": location, "size": offset, "tensors": tensors}, kept


def export_template(name, version, f0, config, out):
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    net_g = graphs.build(config, version, f0, DEVICE)
    halo = int(getattr(net_g.dec, "offline_center_halo", -1)) if f0 else -1
    with torch.no_grad():
        # distinct values everywhere: the exporter merges initializers with equal contents (the ones
        # and zeros of a fresh LayerNorm), which would tie parameters together in the graph
        for param in net_g.parameters():
            param.normal_()
        net_g.remove_weight_norm()
    export_graphs(net_g, f0, folder)
    voice_keys = set(net_g.state_dict()) | (set(graphs.SOURCE_LINEAR.values()) if f0 else set())
    acoustic, kept_a = externalize(folder / "acoustic.onnx", "net_g.", voice_keys)
    vocoder, kept_v = externalize(folder / "vocoder.onnx", "", voice_keys)
    used = {t["key"] for t in acoustic["tensors"] + vocoder["tensors"]}
    unused = sorted(k for k in voice_keys - used if k != "emb_g.weight")
    assert not unused, f"voice parameters the graphs do not use: {unused}"
    info = {
        "graph_key": graph_key(version, f0, config),
        "version": version, "f0": bool(f0),
        "upp": int(math.prod(config[12])),
        "phone_dim": int(net_g.enc_p.emb_phone.in_features),
        "inter_channels": int(net_g.inter_channels), "gin_channels": int(net_g.gin_channels),
        "offline_center_halo": halo,
        "models": {"acoustic": acoustic, "vocoder": vocoder},
    }
    if f0:
        info.update(sine_amp=float(net_g.dec.m_source.l_sin_gen.sine_amp),
                    noise_std=float(net_g.dec.m_source.l_sin_gen.noise_std))
    (folder / "template.json").write_text(json.dumps(info, indent=1), encoding="utf-8", newline="\n")
    kb = {p.name: p.stat().st_size // 1024 for p in folder.iterdir()}
    print(f"{name}: {len(acoustic['tensors'])}+{len(vocoder['tensors'])} parameters "
          f"({(acoustic['size'] + vocoder['size']) >> 20} MB per voice), kept in the graphs: "
          f"{kept_a + kept_v or 'none'}; files KB {kb}")


# ---------------------------------------------------------------- verify

def rel_err(a, b):
    a, b = a.float(), b.float()
    return float(((a - b).pow(2).sum() / b.pow(2).sum().clamp_min(1e-30)).sqrt())


def find_template(out, key):
    for info_path in out.glob("*/template.json"):
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info["graph_key"] == key:
            return info_path.parent, info
    raise SystemExit(f"no template for {key}")


def write_weights(model, values, path):
    buf = bytearray(model["size"])
    for t in model["tensors"]:
        data = np.ascontiguousarray(values[t["key"]].detach().cpu().numpy().astype(NP_DTYPE[t["dtype"]])).reshape(t["shape"])
        raw = data.tobytes()
        assert len(raw) == t["length"], t["name"]
        buf[t["offset"]:t["offset"] + len(raw)] = raw
    path.write_bytes(bytes(buf))


def session(path):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def verify(path, out):
    cpt, version, f0, config = voice_config(path)
    folder, info = find_template(out, graph_key(version, f0, config))
    net_g = graphs.build(config, version, f0, DEVICE)
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g = net_g.eval().to(DEVICE).half()
    with torch.no_grad():
        net_g.remove_weight_norm()
    values = dict(net_g.state_dict())
    if f0:
        lin = net_g.dec.m_source.l_linear
        values.update({graphs.SOURCE_LINEAR["source_weight"]: lin.weight.float().reshape(()),
                       graphs.SOURCE_LINEAR["source_bias"]: lin.bias.float().reshape(())})
    report = {}
    with tempfile.TemporaryDirectory(dir=os.environ["TEMP"]) as tmp:
        tmp = Path(tmp)
        for name, model in info["models"].items():
            (tmp / model["file"]).write_bytes((folder / model["file"]).read_bytes())
            write_weights(model, values, tmp / model["weights"])
        acoustic, vocoder = session(tmp / "acoustic.onnx"), session(tmp / "vocoder.onnx")
        for frames in LENGTHS_VERIFY:
            gen = torch.Generator(device=DEVICE).manual_seed(frames)
            phone = torch.randn(1, frames, info["phone_dim"], device=DEVICE, generator=gen).half()
            noise = torch.randn(1, info["inter_channels"], frames, device=DEVICE, generator=gen).half()
            pitch = torch.randint(1, 256, (1, frames), device=DEVICE, generator=gen) if f0 else None
            lengths = torch.tensor([frames], device=DEVICE)
            g = net_g.emb_g(torch.zeros(1, dtype=torch.long, device=DEVICE)).unsqueeze(-1)
            with torch.no_grad():
                z = graphs.reference_acoustic(net_g, f0, phone, lengths, pitch, noise, g)
            feed = {"phone": phone, "lengths": lengths, "noise": noise, "g": g}
            if f0:
                feed["pitch"] = pitch
            got_z = acoustic.run(None, {k: v.detach().cpu().numpy() for k, v in feed.items()})[0]
            report[f"acoustic {frames}"] = rel_err(torch.from_numpy(got_z), z.cpu())
            with torch.no_grad():
                if f0:
                    f0_hz = (torch.rand(1, frames, device=DEVICE) * 300 + 100) * (torch.rand(1, frames, device=DEVICE) > 0.2)
                    torch.manual_seed(frames)
                    sine = net_g.dec.m_source.l_sin_gen(f0_hz, net_g.dec.upp)[0]
                    torch.manual_seed(frames)
                    expected = net_g.dec(z, f0_hz, g=g)
                    ours = vocoder.run(None, {"x": z.cpu().numpy(), "sine": sine.half().cpu().numpy(), "g": g.detach().cpu().numpy()})[0]
                else:
                    expected = net_g.dec(z, g=g)
                    ours = vocoder.run(None, {"x": z.cpu().numpy(), "g": g.detach().cpu().numpy()})[0]
            report[f"vocoder {frames}"] = rel_err(torch.from_numpy(ours), expected.cpu())
    print(f"{Path(path).name} in {folder.name}:")
    for name, value in report.items():
        print(f"  {name:<20} {value:.3e}")


def main():
    out = Path(args.out)
    if not args.only_verify:
        items = standard_configs()
        keys = {graph_key(v, f, c) for _, v, f, c in items}
        for path in args.voice:
            _, version, f0, config = voice_config(path)
            if graph_key(version, f0, config) not in keys:
                items.append((f"{version}-{sr_name(config[-1])}-{'f0' if f0 else 'nof0'}-{Path(path).stem}", version, f0, config))
        for item in items:
            export_template(*item, out)
    for path in args.verify:
        verify(path, out)


if __name__ == "__main__":
    main()
