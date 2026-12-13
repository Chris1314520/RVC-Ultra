"""Export RVC's HuBERT (Transformers) to an FP16 ONNX file.

python export_hubert.py <repo> <hubert_base folder> <out.onnx> [v2|v1]

Input "audio": 16 kHz samples, shape [1, samples], FP16. Output "features":
- v2: the last (12th) encoder layer, [1, frames, 768].
- v1: final_proj of the 9th layer, [1, frames, 256]. Only the first 9 layers are
  exported, as RVC-Ultra runs them (infer/hubert.py, _extract_v1_prefix).
HUBERT_ATTN=eager|sdpa picks the attention implementation (eager by default).
"""
import os
import sys

repo, folder, out = sys.argv[1:4]
version = sys.argv[4] if len(sys.argv) > 4 else "v2"
sys.path.insert(0, repo)
sys.path.append(os.path.join(os.environ["TEMP"], "rvc-rust-trial-pylib"))   # onnx, only for exporting
os.chdir(repo)
sys.argv = [sys.argv[0]]
import torch
from infer.hubert import HubertModelWithFinalProj


class V2(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio):
        return self.model(input_values=audio, attention_mask=None, return_dict=True).last_hidden_state


class V1(torch.nn.Module):
    """The 9-layer prefix and final projection, step for step like _extract_v1_prefix
    (its torch.rand calls only keep the RNG in step and do not touch the features)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio):
        m = self.model
        features = m.feature_extractor(audio).transpose(1, 2)
        hidden = m.feature_projection(features)
        encoder = m.encoder
        hidden = hidden + encoder.pos_conv_embed(hidden)
        hidden = encoder.dropout(encoder.layer_norm(hidden))
        for layer in encoder.layers[:9]:
            hidden = layer(hidden, attention_mask=None, output_attentions=False)[0]
        return m.final_proj(hidden)


if version not in ("v1", "v2"):
    sys.exit("version must be v1 or v2")
model = HubertModelWithFinalProj.from_pretrained(folder, local_files_only=True, torch_dtype=torch.float16,
                                                 attn_implementation=os.environ.get("HUBERT_ATTN", "eager"))
model = (V1 if version == "v1" else V2)(model.eval().cuda())
audio = torch.randn(1, 16000, dtype=torch.float16, device="cuda") * 0.1
with torch.no_grad():
    torch.onnx.export(model, (audio,), out, input_names=["audio"], output_names=["features"],
                      dynamic_axes={"audio": {1: "samples"}, "features": {1: "frames"}}, opset_version=17,
                      dynamo=False)
print("saved", out, os.path.getsize(out) // (1 << 20), "MB")
