"""Fuse HuBERT's attention and layer-norm steps with ONNX Runtime's transformer optimizer.

python optimize_hubert.py <in.onnx> <out.onnx>
"""
import os
import sys

sys.path.append(os.path.join(os.environ["TEMP"], "rvc-rust-trial-pylib"))   # onnx
from onnxruntime.transformers.optimizer import optimize_model

src, dst = sys.argv[1:3]
model = optimize_model(src, model_type="bert", num_heads=12, hidden_size=768, use_gpu=True, opt_level=0)
print(model.get_fused_operator_statistics())
model.save_model_to_file(dst)
print("saved", dst, os.path.getsize(dst) // (1 << 20), "MB")
