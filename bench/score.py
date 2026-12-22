"""Score every model folder in bench/preds and write the results table.

Per set: accuracy, macro-F1, invalid replies. CLINC150: "other" precision and recall.
SGD: turn accuracy, switch accuracy (turns where the user starts a new task),
and whole-chat accuracy (every turn right).

Usage: python bench/score.py            -> bench/results.md and bench/results.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
SETS = ["clinc150", "banking77", "hwu64", "sgd", "ourhard"]


def macro_f1(rows):
    labels = {r["answer"] for r in rows}
    f1s = []
    for lab in labels:
        tp = sum(r["pred"] == lab and r["answer"] == lab for r in rows)
        fp = sum(r["pred"] == lab and r["answer"] != lab for r in rows)
        fn = sum(r["pred"] != lab and r["answer"] == lab for r in rows)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s)


def score_set(rows, name):
    n = len(rows)
    s = {"n": n,
         "accuracy": sum(r["pred"] == r["answer"] for r in rows) / n,
         "macro_f1": macro_f1(rows),
         "invalid": sum(r["pred"] is None for r in rows) / n}
    if name == "clinc150":
        said = [r for r in rows if r["pred"] == "other"]
        real = [r for r in rows if r["answer"] == "other"]
        s["other_precision"] = sum(r["answer"] == "other" for r in said) / len(said) if said else 0.0
        s["other_recall"] = sum(r["pred"] == "other" for r in real) / len(real) if real else 0.0
    if name == "sgd":
        chats = defaultdict(list)
        for r in rows:
            chats[r["meta"]["dialogue"]].append(r["pred"] == r["answer"])
        s["chat_accuracy"] = sum(all(v) for v in chats.values()) / len(chats)
        by_chat = defaultdict(list)
        for r in rows:
            by_chat[r["meta"]["dialogue"]].append(r)
        switches = []
        for turns in by_chat.values():
            prev = "other"
            for r in sorted(turns, key=lambda r: r["meta"]["turn"]):
                if r["answer"] != prev:
                    switches.append(r["pred"] == r["answer"])
                prev = r["answer"]
        s["switch_accuracy"] = sum(switches) / len(switches)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=str(ROOT / "preds"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    results = {}
    for d in sorted(Path(args.preds).iterdir()):
        if not d.is_dir():
            continue
        res = {}
        for name in SETS:
            p = d / f"{name}.jsonl"
            if p.exists():
                res[name] = score_set([json.loads(l) for l in open(p)], name)
        if (d / "speed.json").exists():
            res["speed"] = json.load(open(d / "speed.json"))
        results[d.name] = res

    json.dump(results, open(args.out + ".json", "w"), indent=1)
    pct = lambda x: f"{100 * x:.2f}"
    head = ["Model", "CLINC150", "BANKING77", "HWU64", "SGD turn", "SGD switch", "SGD chat",
            "other P", "other R", "Our hard", "invalid", "ms"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for m, r in results.items():
        g = lambda s, k: pct(r[s][k]) if s in r and k in r[s] else "-"
        inv = [r[s]["invalid"] for s in SETS if s in r]
        lines.append("| " + " | ".join([
            m, g("clinc150", "accuracy"), g("banking77", "accuracy"), g("hwu64", "accuracy"),
            g("sgd", "accuracy"), g("sgd", "switch_accuracy"), g("sgd", "chat_accuracy"),
            g("clinc150", "other_precision"), g("clinc150", "other_recall"), g("ourhard", "accuracy"),
            pct(sum(inv) / len(inv)) if inv else "-",
            str(r.get("speed", {}).get("ms_per_decision", "-"))]) + " |")
    table = "\n".join(lines)
    Path(args.out + ".md").write_text("Accuracy in %, ms = one decision at batch size 1.\n\n" + table + "\n")
    print(table)


if __name__ == "__main__":
    main()
