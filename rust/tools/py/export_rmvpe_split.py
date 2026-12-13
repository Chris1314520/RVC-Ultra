"""Export rmvpe.pt as the "split" RMVPE: the network up to the BiGRU's input gates for the GPU,
and the weights of the rest (the recurrence and the final linear layer) for rvc-rs to run on the CPU.

python export_rmvpe_split.py <repo> <rmvpe.pt> <out.onnx>

RMVPE spends 97% of its GPU time in the BiGRU: 12 000 steps for 120 s of audio, each a small
matrix-vector product the GPU cannot run in parallel. Everything that can run in parallel stays
on the GPU: the U-Net, and the input half of every GRU gate for all frames at once (one big
matrix product, in float32 from the half-precision weights). The recurrence (256 hidden units,
under 1 MB of weights) runs on the CPU, see `rvc_core::gru`.

Outputs, besides the per-frame gates, are the constant weights the CPU part needs, so one file
carries the whole model (the Rust side reads them once from the first run):

    gates  [1, T, 1536]  float32  W_ih x + b_ih, forward direction then backward (gates r, z, n)
    w_hh   [2, 768, 256] float32  recurrent weights per direction
    b_hh   [2, 768]      float32
    fc_w   [360, 512]    float32  the linear layer after the BiGRU (then a sigmoid)
    fc_b   [360]         float32

The weights are the half-precision model's values widened to float32, so nothing is rounded
that RVC's half-precision run would not round.
"""
import os
import sys

repo, pt, out = sys.argv[1:4]
sys.path.insert(0, repo)
sys.path.append(os.path.join(os.environ["TEMP"], "rvc-rust-trial-pylib"))   # onnx, only for exporting
os.chdir(repo)
sys.argv = [sys.argv[0]]
import torch
from infer.rmvpe import E2E

model = E2E(4, 1, (2, 2))
model.load_state_dict(torch.load(pt, map_location="cpu"))
model = model.eval().half().cuda()
gru = model.fc[0].gru
linear = model.fc[1]
assert gru.bidirectional and gru.num_layers == 1 and gru.hidden_size == 256 and gru.batch_first


class Front(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.unet, self.cnn = model.unet, model.cnn
        f = lambda t: t.detach().float().clone()
        self.register_buffer("w_ih", torch.cat([f(gru.weight_ih_l0), f(gru.weight_ih_l0_reverse)]))   # [1536, 384]
        self.register_buffer("b_ih", torch.cat([f(gru.bias_ih_l0), f(gru.bias_ih_l0_reverse)]))
        self.register_buffer("w_hh", torch.stack([f(gru.weight_hh_l0), f(gru.weight_hh_l0_reverse)]))
        self.register_buffer("b_hh", torch.stack([f(gru.bias_hh_l0), f(gru.bias_hh_l0_reverse)]))
        self.register_buffer("fc_w", f(linear.weight))
        self.register_buffer("fc_b", f(linear.bias))

    def forward(self, mel):
        x = mel.transpose(-1, -2).unsqueeze(1)
        x = self.cnn(self.unet(x)).transpose(1, 2).flatten(-2)          # [1, T, 384] half, as E2E.forward
        gates = torch.matmul(x.float(), self.w_ih.t()) + self.b_ih
        # weights leave through a multiply by one, so each is an ordinary output of the traced graph;
        # constant folding turns them into initializers, which the step after the export names
        one = torch.ones((), dtype=torch.float32, device=mel.device)
        return gates, self.w_hh * one, self.b_hh * one, self.fc_w * one, self.fc_b * one


front = Front().eval()
mel = torch.randn(1, 128, 64, dtype=torch.float16, device="cuda")
with torch.no_grad():
    torch.onnx.export(front, (mel,), out, input_names=["input"], output_names=["gates", "w_hh", "b_hh", "fc_w", "fc_b"],
                      dynamic_axes={"input": {2: "time"}, "gates": {1: "time"}}, opset_version=17, dynamo=False)

# Constant folding turns the four weight outputs into initializers named by number: name them.
import onnx

graph_model = onnx.load(out)
names = {}
for output, name in zip(graph_model.graph.output[1:], ["w_hh", "b_hh", "fc_w", "fc_b"]):
    names[output.name] = name
    output.name = name
for init in graph_model.graph.initializer:
    init.name = names.get(init.name, init.name)
for node in graph_model.graph.node:
    node.input[:] = [names.get(i, i) for i in node.input]
    node.output[:] = [names.get(o, o) for o in node.output]
onnx.save(graph_model, out)
print("saved", out, os.path.getsize(out) // (1 << 20), "MB", [o.name for o in graph_model.graph.output])
