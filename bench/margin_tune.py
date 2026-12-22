"""Pick the 'other' margin on OUR validation sets, then apply it once to the test sets. Text only, runs on the Mac.

Rule: if the model answered "other" but its margin over the best real route is below T, answer that route.
T = 0 changes nothing (the plain model). The best T is chosen by the mean accuracy of the val sets
(the same rule that picked the epoch), never by the public tests.

Usage:
  python bench/margin_tune.py --dir <unzipped>/bench/preds_margin/router-v2-e2 --out <folder>
Output: <out>/router-v2-e2-margin/<set>.jsonl in the normal preds format (score.py can read it),
        plus the tuning table printed to the screen.
"""
import argparse
import json
from pathlib import Path

GRID = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8]


def load(p):
    return [json.loads(l) for l in open(p)]


def final(r, t):
    if r["pred1"] == "other" and r["pred2"] is not None and r["margin"] is not None and r["margin"] < t:
        return r["pred2"]
    return r["pred1"]


def acc(rows, t):
    return sum(final(r, t) == r["answer"] for r in rows) / len(rows)


def other_pr(rows, t):
    said = [r for r in rows if final(r, t) == "other"]
    real = [r for r in rows if r["answer"] == "other"]
    p = sum(r["answer"] == "other" for r in said) / len(said) if said else 0.0
    rc = sum(final(r, t) == "other" for r in real) / len(real) if real else 0.0
    return p, rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    vals = {f.stem: load(f) for f in sorted(d.glob("val_*.jsonl"))}
    tests = {f.stem: load(f) for f in sorted(d.glob("*.jsonl")) if not f.stem.startswith("val_")}
    assert vals, "no val files"

    print("T      " + "  ".join(f"{k:>16s}" for k in vals) + "     mean   (val other P/R, all val)")
    best_t, best = 0, -1
    for t in GRID:
        accs = [acc(v, t) for v in vals.values()]
        m = sum(accs) / len(accs)
        p, rc = other_pr([r for v in vals.values() for r in v], t)
        print(f"{t:<6} " + "  ".join(f"{100 * a:16.2f}" for a in accs) + f"   {100 * m:6.2f}   ({100 * p:.1f} / {100 * rc:.1f})")
        if m > best + 1e-9:
            best_t, best = t, m
    print(f"\nchosen T = {best_t} (best mean val accuracy {100 * best:.2f})")

    tag = d.name
    for t, suffix in [(0, "-plain"), (best_t, "-margin")]:
        o = Path(args.out) / (tag + suffix)
        o.mkdir(parents=True, exist_ok=True)
        for name, rows in tests.items():
            with open(o / f"{name}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps({"id": r["id"], "answer": r["answer"], "pred": final(r, t),
                                        "raw": r["raw1"], "meta": r["meta"]}) + "\n")
    print(f"wrote {tag}-plain and {tag}-margin to {args.out}")


if __name__ == "__main__":
    main()
