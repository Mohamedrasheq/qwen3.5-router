"""Run a chat LLM on the benchmark with our prompt and save its picks.

Usage (Colab GPU):
  python bench/run_llm.py --model Qwen/Qwen3.5-0.8B --sets clinc150 banking77 hwu64 sgd
Output: bench/preds/<model-tag>/<set>.jsonl  (id, answer, pred, raw)
        bench/preds/<model-tag>/speed.json   (ms per decision at batch size 1)
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompt import messages, parse

ROOT = Path(__file__).parent


def load(model_id):
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(dtype=torch.bfloat16, device_map="cuda")
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
    return tok, model.eval()


def to_text(tok, item):
    try:
        return tok.apply_chat_template(messages(item), tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages(item), tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(tok, model, texts, max_new=32):
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def run_set(tok, model, name, out_dir, batch, limit):
    items = [json.loads(l) for l in open(ROOT / "data" / f"{name}.jsonl")]
    if limit:
        items = items[:limit]
    texts = [to_text(tok, it) for it in items]
    order = sorted(range(len(items)), key=lambda i: len(texts[i]))   # similar lengths per batch
    raw = [None] * len(items)
    t0 = time.time()
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        for i, r in zip(idx, generate(tok, model, [texts[i] for i in idx])):
            raw[i] = r
        print(f"\r{name}: {min(s + batch, len(order))}/{len(order)}", end="", flush=True)
    print(f"  ({time.time() - t0:.0f}s)")
    with open(out_dir / f"{name}.jsonl", "w") as f:
        for it, r in zip(items, raw):
            names = {x["name"] for x in it["routes"]}
            f.write(json.dumps({"id": it["id"], "answer": it["answer"], "pred": parse(r, names),
                                "raw": r, "meta": it["meta"]}) + "\n")


def speed(tok, model, n=100):
    """Average ms per decision, one request at a time (how a router runs in an app)."""
    items = [json.loads(l) for l in open(ROOT / "data" / "clinc150.jsonl")][:n]
    generate(tok, model, [to_text(tok, items[0])])   # warm-up
    torch.cuda.synchronize()
    t0 = time.time()
    for it in items:
        generate(tok, model, [to_text(tok, it)])
    torch.cuda.synchronize()
    return {"ms_per_decision": round((time.time() - t0) / n * 1000, 1),
            "gpu": torch.cuda.get_device_name(), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", help="folder name for the results (default: last part of model id)")
    ap.add_argument("--sets", nargs="+", default=["clinc150", "banking77", "hwu64", "sgd"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="only the first N items per set (quick test)")
    args = ap.parse_args()

    out_dir = ROOT / "preds" / (args.tag or args.model.split("/")[-1])
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, model = load(args.model)
    for name in args.sets:
        run_set(tok, model, name, out_dir, args.batch, args.limit)
    json.dump(speed(tok, model), open(out_dir / "speed.json", "w"), indent=1)


if __name__ == "__main__":
    main()
