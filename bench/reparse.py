"""Re-read saved model replies with the current parser. No model, no GPU: fixes scores after a
parser change without rerunning anything.

Usage: python bench/reparse.py --preds bench/preds     (rewrites the "pred" field in place)
"""
import argparse
import json
from pathlib import Path

from prompt import parse

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=str(ROOT / "preds"))
    args = ap.parse_args()

    names = {}   # (set, item id) -> route names, from the frozen test files
    for f in (ROOT / "data").glob("*.jsonl"):
        for l in open(f):
            it = json.loads(l)
            names[(f.stem, it["id"])] = {r["name"] for r in it["routes"]}

    for f in sorted(Path(args.preds).glob("*/*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        speed = f.parent / "speed.json"
        if speed.exists() and "threshold" in json.load(open(speed)):   # embedding router: no LLM reply
            continue
        before = sum(r["pred"] is None for r in rows)
        for r in rows:
            r["pred"] = parse(r["raw"], names[(f.stem, r["id"])])
        after = sum(r["pred"] is None for r in rows)
        with open(f, "w") as out:
            out.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"{f.parent.name}/{f.name}: invalid {before} -> {after}")


if __name__ == "__main__":
    main()
