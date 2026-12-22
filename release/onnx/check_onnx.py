"""CPU check: run the 4-bit ONNX router with forced route names and compare to the GPU (vLLM) answers.
Usage: python release/onnx/check_onnx.py <onnx_dir> <tokenizer_dir> <gpu_preds_dir> <per_set>"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from prompt import messages  # noqa: E402

SETS = ["clinc150", "banking77", "hwu64", "sgd", "ourhard"]


class Router:
    def __init__(self, onnx_dir, tok_dir, sfx="_q4"):
        opt = ort.SessionOptions()
        self.emb = ort.InferenceSession(f"{onnx_dir}/embed_tokens{sfx}.onnx", opt, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(f"{onnx_dir}/decoder_model_merged{sfx}.onnx", opt, providers=["CPUExecutionProvider"])
        self.tok = AutoTokenizer.from_pretrained(tok_dir)
        self.past_names = [i.name for i in self.dec.get_inputs() if i.name.startswith("past_")]

    def empty_past(self):
        out = {}
        for i in self.dec.get_inputs():
            if i.name.startswith("past_"):
                shape = [1 if d == "batch_size" else 0 if isinstance(d, str) else d for d in i.shape]
                out[i.name] = np.zeros(shape, np.float32)
        return out

    def step(self, ids, past, start):
        n = len(ids)
        emb = self.emb.run(None, {"input_ids": np.array([ids], np.int64)})[0]
        pos = np.tile(np.arange(start, start + n, dtype=np.int64)[None, None, :], (3, 1, 1))
        feeds = {"inputs_embeds": emb, "attention_mask": np.ones((1, start + n), np.int64), "position_ids": pos, **past}
        outs = self.dec.run(None, feeds)
        names = [o.name for o in self.dec.get_outputs()]
        new = {nm.replace("present_", "past_").replace("present.", "past_key_values."): v for nm, v in zip(names[1:], outs[1:])}
        return outs[0][0, -1], new

    def route(self, item):
        text = self.tok.apply_chat_template(messages(item), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tok.encode(text, add_special_tokens=False)
        names = [r["name"] for r in item["routes"]]
        choices = {n: self.tok.encode(json.dumps({"route": n}), add_special_tokens=False) for n in names}
        logits, past = self.step(ids, self.empty_past(), 0)
        pos, done = len(ids), []
        alive = dict(choices)
        while True:
            k = len(done)
            ended = [n for n, c in alive.items() if len(c) == k]
            if ended and len(alive) == 1:
                return ended[0]
            nxt = {c[k] for c in alive.values() if len(c) > k}
            t = max(nxt, key=lambda x: logits[x])
            alive = {n: c for n, c in alive.items() if len(c) > k and c[k] == t}
            done.append(t)
            if len(alive) == 1 and len(next(iter(alive.values()))) == len(done):
                return next(iter(alive))
            logits, past = self.step([t], past, pos)
            pos += 1


def main(onnx_dir, tok_dir, gpu_dir, per_set, sfx="_q4"):
    r = Router(onnx_dir, tok_dir, sfx)
    tot = agree = ok_cpu = ok_gpu = 0
    t0 = time.time()
    for s in SETS:
        src = ROOT / "data/train/split/hard.jsonl" if s == "ourhard" else ROOT / "bench/data" / f"{s}.jsonl"
        items = {json.loads(l)["id"]: json.loads(l) for l in open(src)} if src.exists() else None
        gpu = [json.loads(l) for l in open(f"{gpu_dir}/{s}.jsonl")]
        if items is None:
            print(s, "no local bench file, skipped"); continue
        step = max(1, len(gpu) // per_set)
        for g in gpu[::step][:per_set]:
            p = r.route(items[g["id"]])
            tot += 1; agree += p == g["pred"]; ok_cpu += p == g["answer"]; ok_gpu += g["pred"] == g["answer"]
            if p != g["pred"]:
                print(f"  differ {s} {g['id']}: cpu={p} gpu={g['pred']} answer={g['answer']}")
        print(f"{s}: done, running agree {agree}/{tot}", flush=True)
    print(f"\nitems {tot} | same answer as GPU: {agree}/{tot} | correct: cpu {ok_cpu} vs gpu {ok_gpu} | {(time.time()-t0)/tot:.1f}s per item")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else "_q4")
