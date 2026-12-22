"""Put our fine-tuned weights into the onnx-community Qwen3.5-0.8B ONNX graphs (fp32).
Usage: python release/onnx/build_fp32.py <checkpoint.safetensors> <out_dir>"""
import os
import re
import sys

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(__file__))
from mapping import TRANSFORMS, source_name  # noqa: E402

BASE = "onnx_build/base/onnx"
RULES = [  # pattern -> transform, found by exact comparison with the base weights (see mapping.py)
    (r"lm_head\.MatMul\.weight|.*\.MatMul\.weight", "T"),
    (r".*(layernorm|final_norm_layernorm)\.weight", "one_plus"),
    (r".*\.A_neg_exp", "neg_exp"),
    (r".*", "same"),            # embed_tokens, conv1d, conv1d.weight_3d, dt_bias, gdn.norm.weight
]


def rule(name):
    for pat, t in RULES:
        if re.fullmatch(pat, name):
            return t


def build(ckpt, out):
    os.makedirs(out, exist_ok=True)
    w = safe_open(ckpt, "np")
    for f in ["embed_tokens", "decoder_model_merged"]:
        g = onnx.load(f"{BASE}/{f}.onnx", load_external_data=True)
        n = 0
        for t in g.graph.initializer:
            src = source_name(t.name)
            if src is None:
                continue
            old = numpy_helper.to_array(t)
            new = TRANSFORMS[rule(t.name)](w.get_tensor(src).astype(np.float32), old.shape).astype(old.dtype)
            assert new.shape == old.shape, t.name
            t.CopyFrom(numpy_helper.from_array(new, t.name))
            n += 1
        onnx.save(g, f"{out}/{f}.onnx", save_as_external_data=True, all_tensors_to_one_file=True,
                  location=f"{f}.onnx_data", size_threshold=1024)
        print(f, "weights replaced:", n)
        del g


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
