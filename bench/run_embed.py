"""Embedding router baseline: pick the route whose description is closest to the user's message.

"other" is picked when the best match is below a threshold, tuned once on the CLINC
validation split (never on test).

Usage: python bench/run_embed.py --model Qwen/Qwen3-Embedding-0.6B
Output: bench/preds/<model-tag>/<set>.jsonl and speed.json, same shape as run_llm.py
"""
import argparse
import json
import time
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).parent


def query_text(item, turns=3):
    return "\n".join(f"{t['role']}: {t['text']}" for t in item["conversation"][-turns:])


def best_matches(model, items):
    """For each item: (best non-other route, its similarity)."""
    q = model.encode([query_text(it) for it in items], prompt_name="query",
                     convert_to_tensor=True, normalize_embeddings=True, batch_size=64)
    descs = sorted({r["description"] for it in items for r in it["routes"] if r["name"] != "other"})
    d = model.encode(descs, convert_to_tensor=True, normalize_embeddings=True, batch_size=64)
    row = {s: i for i, s in enumerate(descs)}
    out = []
    for qi, it in enumerate(items):
        cands = [r for r in it["routes"] if r["name"] != "other"]
        sims = d[[row[r["description"]] for r in cands]] @ q[qi]
        j = int(torch.argmax(sims))
        out.append((cands[j]["name"], float(sims[j])))
    return out


def tune_threshold(model):
    items = [json.loads(l) for l in open(ROOT / "data" / "clinc150_val.jsonl")]
    matches = best_matches(model, items)
    best_t, best_acc = 0.0, -1.0
    for k in range(0, 101):
        t = k / 100
        acc = sum((n if s >= t else "other") == it["answer"]
                  for (n, s), it in zip(matches, items)) / len(items)
        if acc > best_acc:
            best_t, best_acc = t, acc
    print(f"threshold {best_t:.2f} (CLINC validation accuracy {best_acc:.3f})")
    return best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--tag")
    ap.add_argument("--sets", nargs="+", default=["clinc150", "banking77", "hwu64", "sgd", "ourhard"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_dir = ROOT / "preds" / (args.tag or args.model.split("/")[-1])
    out_dir.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(args.model, device="cuda")
    t = tune_threshold(model)
    for name in args.sets:
        if not (ROOT / "data" / f"{name}.jsonl").exists():
            print(f"{name}: no file, skipped")
            continue
        items = [json.loads(l) for l in open(ROOT / "data" / f"{name}.jsonl")]
        if args.limit:
            items = items[:args.limit]
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for (n, s), it in zip(best_matches(model, items), items):
                f.write(json.dumps({"id": it["id"], "answer": it["answer"],
                                    "pred": n if s >= t else "other", "raw": f"{n} {s:.3f}",
                                    "meta": it["meta"]}) + "\n")
        print(f"{name}: done")

    # Speed: route descriptions are encoded once (an app would store them), then one message at a time.
    items = [json.loads(l) for l in open(ROOT / "data" / "clinc150.jsonl")][:100]
    descs = sorted({r["description"] for it in items for r in it["routes"] if r["name"] != "other"})
    d = model.encode(descs, convert_to_tensor=True, normalize_embeddings=True)
    row = {x: i for i, x in enumerate(descs)}
    def one(it):
        q = model.encode([query_text(it)], prompt_name="query", convert_to_tensor=True,
                         normalize_embeddings=True)[0]
        cands = [r for r in it["routes"] if r["name"] != "other"]
        return int(torch.argmax(d[[row[r["description"]] for r in cands]] @ q))
    one(items[0])
    t0 = time.time()
    for it in items:
        one(it)
    json.dump({"ms_per_decision": round((time.time() - t0) / len(items) * 1000, 1),
               "gpu": torch.cuda.get_device_name(), "n": len(items), "threshold": t},
              open(out_dir / "speed.json", "w"), indent=1)


if __name__ == "__main__":
    main()
