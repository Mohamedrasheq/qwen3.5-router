"""4-bit quantization in EXACTLY the format of onnx-community's *_q4 files (checked byte-for-byte on the base).

Per block of 32 values: lo = min(block, 0), hi = max(block, 0), scale = (hi - lo) / 15,
zero point = clip(round(-lo / scale), 0, 15), q = clip(round(w / scale + zero point), 0, 15);
two 4-bit values per byte, low nibble first.
The public q4 graph is used as the template, so the graph itself is identical; only weights change.

Usage: python release/onnx/quantize_q4.py <fp32_dir> <out_dir>
"""
import os
import shutil
import sys

import numpy as np
import onnx
from onnx import numpy_helper

TEMPLATE = "onnx_build/base/onnx"


def quant_rows(w):
    """w: [rows, cols] float32, blocks of 32 along cols -> (packed [rows, nb, 16], scales [rows, nb], zp [rows, ceil(nb/2)])."""
    rows, cols = w.shape
    nb = cols // 32
    b = w.reshape(rows, nb, 32).astype(np.float32)
    lo = np.minimum(b.min(-1), 0)
    hi = np.maximum(b.max(-1), 0)
    scale = ((hi - lo) / 15).astype(np.float32)
    scale = np.where(scale < 1e-30, np.float32(1), scale)   # (near-)zero blocks: scale 1, like the public files
    safe = scale
    zp = np.clip(np.round(-lo / safe), 0, 15).astype(np.uint8)
    q = np.clip(np.round(b / safe[..., None] + zp[..., None]), 0, 15).astype(np.uint8)
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).astype(np.uint8)
    if nb % 2:
        zp = np.concatenate([zp, np.zeros((rows, 1), np.uint8)], 1)
    zpp = (zp[:, 0::2] | (zp[:, 1::2] << 4)).astype(np.uint8)
    return packed, scale, zpp


def build(fp32_dir, out_dir, name):
    src = onnx.load(f"{fp32_dir}/{name}.onnx", load_external_data=True)
    w = {t.name: numpy_helper.to_array(t) for t in src.graph.initializer}
    del src
    by_flat = {k.replace(".", "_"): k for k in w}
    tpl = onnx.load(f"{TEMPLATE}/{name}_q4.onnx", load_external_data=True)
    done, cache = 0, {}
    for t in tpl.graph.initializer:
        old = numpy_helper.to_array(t)
        if t.name in w:                                   # norms, conv, A_neg_exp, dt_bias ...
            new = w[t.name].astype(old.dtype).reshape(old.shape)
        else:
            stem, kind = None, None
            for suf in ("_quant", "_scales", "_zp"):
                if t.name.endswith(suf):
                    stem, kind = t.name[: -len(suf)], suf
            if stem is None or stem not in by_flat:
                continue                                  # graph constants
            if stem not in cache:
                full = w[by_flat[stem]].astype(np.float32)
                rows = full.T if full.shape[0] != old.shape[0] and full.ndim == 2 and "MatMul" in by_flat[stem] else full
                cache = {stem: quant_rows(np.ascontiguousarray(rows))}
            packed, scale, zpp = cache[stem]
            new = {"_quant": packed, "_scales": scale, "_zp": zpp}[kind].astype(old.dtype).reshape(old.shape)
        t.CopyFrom(numpy_helper.from_array(new, t.name))
        done += 1
    os.makedirs(out_dir, exist_ok=True)
    onnx.save(tpl, f"{out_dir}/{name}_q4.onnx", save_as_external_data=True, all_tensors_to_one_file=True,
              location=f"{name}_q4.onnx_data", size_threshold=1024)
    print(name, "initializers written:", done)


if __name__ == "__main__":
    for n in ["embed_tokens", "decoder_model_merged"]:
        build(sys.argv[1], sys.argv[2], n)
