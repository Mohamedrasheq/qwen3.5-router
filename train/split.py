"""Split data/train/examples.jsonl by chat into train / val / hard test.

All turns of one chat go to the same set. The hard test takes chats with the hardest turn kinds
(look-alike switch, uncovered -> other, going back to an earlier task, topic switch).
Text only, runs anywhere.

Usage: python train/split.py
Output: data/train/split/{train,val,hard}.jsonl  (each line also gets "kind" = blueprint turn kind)
"""
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HARD_KINDS = {"close_switch", "uncovered", "back", "switch"}
VAL_N, HARD_N, SEED = 3000, 2000, 2026


def main():
    bps = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "blueprints" / "blueprints.jsonl")}
    chats = defaultdict(list)
    for line in open(DATA / "train" / "examples.jsonl"):
        e = json.loads(line)
        cid, t = e["id"].rsplit("-t", 1)
        e["kind"] = bps[cid]["plan"][int(t) - 1]
        chats[cid].append(e)

    ids = sorted(chats)
    random.Random(SEED).shuffle(ids)
    sets = {"hard": [], "val": [], "train": []}
    for cid in ids:
        ex = chats[cid]
        kinds = {e["kind"] for e in ex}
        if len(sets["hard"]) < HARD_N and kinds & HARD_KINDS:
            sets["hard"] += ex
        elif len(sets["val"]) < VAL_N:
            sets["val"] += ex
        else:
            sets["train"] += ex

    out = DATA / "train" / "split"
    out.mkdir(exist_ok=True)
    for name, ex in sets.items():
        with open(out / f"{name}.jsonl", "w") as f:
            for e in ex:
                f.write(json.dumps(e) + "\n")
        other = sum(e["answer"] == "other" for e in ex) / len(ex)
        n_chats = len({e["id"].rsplit("-t", 1)[0] for e in ex})
        print(f"{name}: {len(ex)} examples from {n_chats} chats, other {other:.1%}")


if __name__ == "__main__":
    main()
