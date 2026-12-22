"""Save what the 'other' margin rule needs, in ONE GPU run. Tuning and scoring happen later on the Mac.

For every item:
  pass 1: forced names, "other" allowed      -> pred1, its tokens, top-20 log-probs per token
  pass 2: forced names, "other" NOT allowed  -> pred2 (best real route); only for items where pred1 == other
  margin: how much more the model preferred "other" over pred2, at the first token where the two
          answers differ (log-prob difference; renormalising over allowed tokens does not change it).
The rule (bench/margin_tune.py): if pred1 == other and margin < T, answer pred2 instead.

Usage (Colab GPU):
  python bench/run_margin.py --model runs/router-v2/epoch2/model --tag router-v2-e2 \
      --val data/train/clean/val.jsonl data/train/clean_general/val_general.jsonl
Output: bench/preds_margin/<tag>/<set>.jsonl
"""
import argparse
import json
import math
import time
from pathlib import Path

from prompt import messages, parse
from run_vllm import constrained, load, to_text

ROOT = Path(__file__).parent
TEST_SETS = ["clinc150", "banking77", "hwu64", "sgd", "ourhard"]


def item_meta(it):
    return it.get("meta") or {"kind": it.get("kind")}


def margin_at_divergence(out1, out2):
    """log p(pass-1 token) - log p(pass-2 token) at the first position where they differ, read from
    pass 1's top-20 list. If pass 2's token is not in the top 20, return a lower bound and flag it.
    Never raises: an odd item gets (None, False) and simply keeps its plain answer."""
    try:
        a, b = list(out1.token_ids), list(out2.token_ids)
        k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
        if k is None or not out1.logprobs or k >= len(out1.logprobs):
            return None, False
        lp = out1.logprobs[k]
        if a[k] not in lp:
            return None, False
        mine = lp[a[k]].logprob
        if b[k] in lp:
            m, bound = mine - lp[b[k]].logprob, False
        else:
            m, bound = mine - min(x.logprob for x in lp.values()), True
        return (float(m) if math.isfinite(m) else 99.0), bound
    except Exception:
        return None, False


def run_set(tok, llm, name, items, out_dir):
    t0 = time.time()
    texts = [to_text(tok, messages(it)) for it in items]
    names = [[r["name"] for r in it["routes"]] for it in items]
    p1 = [constrained(n, logprobs=20) for n in names]
    outs1 = llm.generate(texts, p1)
    pred1 = [parse(o.outputs[0].text, set(n)) for o, n in zip(outs1, names)]
    redo = [i for i, p in enumerate(pred1) if p == "other" and len([x for x in names[i] if x != "other"]) > 0]
    outs2 = llm.generate([texts[i] for i in redo],
                         [constrained([x for x in names[i] if x != "other"]) for i in redo]) if redo else []
    second = {i: o for i, o in zip(redo, outs2)}
    with open(out_dir / f"{name}.jsonl", "w") as f:
        for i, it in enumerate(items):
            row = {"id": it["id"], "answer": it["answer"], "pred1": pred1[i], "raw1": outs1[i].outputs[0].text,
                   "pred2": None, "margin": None, "margin_is_bound": False, "meta": item_meta(it)}
            if i in second:
                o2 = second[i].outputs[0]
                row["pred2"] = parse(o2.text, set(names[i]))
                row["margin"], row["margin_is_bound"] = margin_at_divergence(outs1[i].outputs[0], o2)
            f.write(json.dumps(row) + "\n")
    print(f"{name}: {len(items)} items, {len(redo)} answered 'other' (pass 2 run), {time.time() - t0:.0f}s",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--val", nargs="+", default=[], help="validation example files (used to pick the margin)")
    ap.add_argument("--sets", nargs="+", default=TEST_SETS)
    ap.add_argument("--limit", type=int, default=0, help="first N items per set (quick test)")
    args = ap.parse_args()

    out_dir = ROOT / "preds_margin" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, llm = load(args.model)
    jobs = [("val_" + Path(p).stem, Path(p)) for p in args.val] + [(s, ROOT / "data" / f"{s}.jsonl") for s in args.sets]
    for name, path in jobs:
        items = [json.loads(l) for l in open(path)]
        if args.limit:
            items = items[:args.limit]
        run_set(tok, llm, name, items, out_dir)


if __name__ == "__main__":
    main()
