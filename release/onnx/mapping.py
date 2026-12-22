"""Map each ONNX initializer of onnx-community/Qwen3.5-0.8B-ONNX to a checkpoint tensor + transform.
The transform is FOUND by exact comparison against the original base weights, never assumed."""
import re
import numpy as np

P = "model.language_model."


def source_name(onnx_name):
    """ONNX initializer name -> checkpoint tensor name (or None if it is not a weight)."""
    n = onnx_name
    if n == "lm_head.MatMul.weight":
        return P + "embed_tokens.weight"          # tied embeddings
    if n == "model.embed_tokens.weight":
        return P + "embed_tokens.weight"
    m = re.match(r"model\.layers\.(\d+)\.(.*)$", n)
    if not m:
        return None
    i, rest = m.groups()
    if rest == "final_norm_layernorm.weight":
        return P + "norm.weight"
    rest = rest.replace(".MatMul.weight", ".weight").replace("gdn.", "linear_attn.").replace("attn.", "self_attn.") \
               .replace("linear_self_attn.", "linear_attn.").replace(".layernorm.weight", ".weight")
    rest = rest.replace("conv1d.weight_3d", "conv1d.weight").replace("A_neg_exp", "A_log")
    return f"{P}layers.{i}.{rest}"


TRANSFORMS = {
    "same": lambda w, shape: w.reshape(shape),
    "T": lambda w, shape: w.reshape(w.shape[0], -1).T.reshape(shape),
    "neg_exp": lambda w, shape: (-np.exp(w.astype(np.float32))).reshape(shape),
    "one_plus": lambda w, shape: (1.0 + w).reshape(shape),
}


def find_transform(base_w, onnx_w):
    for name, f in TRANSFORMS.items():
        try:
            out = f(base_w.astype(np.float32), onnx_w.shape)
        except ValueError:
            continue
        if out.shape == onnx_w.shape and np.allclose(out, onnx_w, rtol=0, atol=1e-6):
            return name
    return None
