"""Label check: drop "other" labels where a strong model picks a listed route instead.

Only examples whose answer is "other" are checked (route answers come from the blueprints and
stay). Qwen3.5-9B gets the same prompt as the benchmark. If it picks a listed route, the example
is dropped (not relabelled, since the checker can be wrong too).

Usage (Colab GPU):  python train/label_check.py [--limit N]
Input:  data/train/split/{train,val,hard}.jsonl
Output: data/train/clean/{train,val,hard}.jsonl, data/train/clean/dropped.jsonl,
        bench/data/ourhard.jsonl (hard test in benchmark format)
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
from prompt import messages, parse  # noqa: E402

SETS = ["train", "val", "hard"]


def to_bench(e):
    """Example -> benchmark item (same fields bench/run_vllm.py and score.py use)."""
    return {"id": e["id"], "routes": e["routes"], "conversation": e["conversation"],
            "answer": e["answer"], "meta": {"kind": e["kind"]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--limit", type=int, default=0, help="check only the first N 'other' examples (quick test)")
    ap.add_argument("--sets", nargs="+", default=SETS, help="file names (without .jsonl) in --in-dir")
    ap.add_argument("--in-dir", default="data/train/split")
    ap.add_argument("--out-dir", default="data/train/clean")
    args = ap.parse_args()
    sets = args.sets

    data = {s: [json.loads(l) for l in open(ROOT / args.in_dir / f"{s}.jsonl")] for s in sets}
    todo = [(s, i) for s in sets for i, e in enumerate(data[s]) if e["answer"] == "other"]
    if args.limit:
        todo = todo[:args.limit]
    print(f"checking {len(todo)} 'other' examples with {args.model}")

    from run_vllm import GREEDY, load, to_text
    tok, llm = load(args.model)
    t0 = time.time()
    outs = llm.generate([to_text(tok, messages(data[s][i])) for s, i in todo], GREEDY)
    print(f"done in {time.time() - t0:.0f}s")

    drop, stats = set(), {"checked": len(todo), "agree_other": 0, "picked_route": 0, "invalid": 0}
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "dropped.jsonl", "w") as f:
        for (s, i), o in zip(todo, outs):
            e, raw = data[s][i], o.outputs[0].text
            pred = parse(raw, {r["name"] for r in e["routes"]})
            if pred is None:
                stats["invalid"] += 1
            elif pred == "other":
                stats["agree_other"] += 1
            else:
                stats["picked_route"] += 1
                drop.add((s, i))
                f.write(json.dumps({"set": s, "id": e["id"], "kind": e["kind"], "picked": pred,
                                    "routes": e["routes"], "conversation": e["conversation"]}) + "\n")
    print(stats)

    if args.limit:
        print("quick test: clean files not written")
        return
    for s in sets:
        keep = [e for i, e in enumerate(data[s]) if (s, i) not in drop]
        with open(out / f"{s}.jsonl", "w") as f:
            for e in keep:
                f.write(json.dumps(e) + "\n")
        print(f"{s}: kept {len(keep)} of {len(data[s])}")
    if "hard" in data:   # the hard test is only rebuilt when the hard set itself was checked
        with open(ROOT / "bench" / "data" / "ourhard.jsonl", "w") as f:
            for i, e in enumerate(data["hard"]):
                if ("hard", i) not in drop:
                    f.write(json.dumps(to_bench(e)) + "\n")
    json.dump(stats, open(out / "label_check_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
