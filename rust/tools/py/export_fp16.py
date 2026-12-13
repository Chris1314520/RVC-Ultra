"""Export rmvpe.pt to an FP16 ONNX file (RVC runs RMVPE in FP16 on this GPU).

python export_fp16.py <repo> <rmvpe.pt> <out.onnx>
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
mel = torch.randn(1, 128, 64, dtype=torch.float16, device="cuda")
with torch.no_grad():
    torch.onnx.export(model, (mel,), out, input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "time"}, "output": {1: "time"}}, opset_version=17, dynamo=False)
print("saved", out, os.path.getsize(out) // (1 << 20), "MB")
