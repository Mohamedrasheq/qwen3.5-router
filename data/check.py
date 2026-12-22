"""Step 4: check Gemini's chats against their blueprints. No model, runs on the Mac.

Reads data/raw/chats/sXXpYY.jsonl (a pasted reply or a whole AI Studio export; only lines that
start with {"id" are used). Checks every chat's shape against its blueprint and lists what to redo.

Usage:
  python data/check.py                 # check all pasted parts
  python data/check.py --show 3        # also print 3 random chats with their labels
  python data/check.py --build         # write data/train/examples.jsonl from the good chats
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent


def read_chats(path):
    chats, broken = {}, 0
    for line in open(path):
        line = line.strip().strip("`")
        if not line.startswith('{"id"'):
            continue
        try:
            c = json.loads(line)
            # Keep the first real chat for an id. Gemini sometimes loops and repeats an id with an
            # empty chat at the end of a reply; that must never replace a good chat.
            if c.get("chat") and c["id"] not in chats:
                chats[c["id"]] = c
        except (json.JSONDecodeError, KeyError):
            broken += 1
    return chats, broken


def problems(chat, bp, bank_names):
    turns = chat.get("chat")
    if not isinstance(turns, list) or not turns:
        return ["no chat list"]
    out = []
    roles = [t.get("role") for t in turns]
    want = ["user" if i % 2 == 0 else "assistant" for i in range(2 * len(bp["labels"]) - 1)]
    if roles != want:
        users = roles.count("user")
        out.append(f"shape: {users} user turns, needs {len(bp['labels'])}" if users != len(bp["labels"])
                   else "shape: roles out of order")
    for t in turns:
        text = (t.get("text") or "").strip()
        if not text:
            out.append("empty message")
        if len(text.split()) > 150:
            out.append("message over 150 words")
        if t.get("role") == "user":
            leaked = [n for n in bank_names | {r["name"] for r in bp["routes"]}
                      if "_" in n and n in text]
            if leaked:
                out.append(f"user says a route name: {leaked[0]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()

    bps = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "blueprints" / "blueprints.jsonl")}
    bank_names = {json.loads(l)["name"] for f in (ROOT / "raw" / "routes").glob("group_*.jsonl") for l in open(f)}
    # Files can hold one part (s01p03.jsonl) or a whole session export (s01.jsonl): chats are
    # matched to blueprints by id, so it does not matter how they were pasted.
    chats, broken = {}, 0
    for f in sorted((ROOT / "raw" / "chats").glob("*.jsonl")):
        c, b = read_chats(f)
        chats.update(c)
        broken += b
    if broken:
        print(f"{broken} broken lines skipped")
    good, seen_text = [], set()
    chats = {i: c for i, c in chats.items() if i in bps}   # drops made-up ids like s02p02c41_fix
    for part in sorted({i[:6] for i in chats}):        # e.g. s01p01
        expected = [i for i in bps if i.startswith(part)]
        missing = [i for i in expected if i not in chats]
        bad = {}
        for i in expected:
            if i in chats:
                p = problems(chats[i], bps[i], bank_names)
                key = " | ".join(t["text"].strip().lower() for t in chats[i]["chat"] if t.get("role") == "user")
                if key in seen_text:
                    p.append("duplicate of another chat")
                seen_text.add(key)
                if p:
                    bad[i] = p
                else:
                    good.append((chats[i], bps[i]))
        ok = len(expected) - len(missing) - len(bad)
        print(f"{part}: {ok}/{len(expected)} good, {len(missing)} missing, {len(bad)} with problems")
        for i, p in bad.items():
            print(f"   {i}: {'; '.join(p)}")
        if missing:
            print(f"   missing: {', '.join(m[-3:] for m in missing)}")

    rng = random.Random(0)
    for chat, bp in rng.sample(good, min(args.show, len(good))):
        print(f"\n--- {bp['id']}  ({bp['view']} names, {len(bp['routes'])} routes)")
        labels = iter(bp["labels"])
        for t, kind in zip([t for t in chat["chat"]], _kinds(bp)):
            if t["role"] == "user":
                print(f"  user: {t['text']}\n        -> {next(labels)}   [{kind}]")
            else:
                print(f"  assistant: {t['text']}")

    if args.build:
        out_dir = ROOT / "train"
        out_dir.mkdir(exist_ok=True)
        n = 0
        with open(out_dir / "examples.jsonl", "w") as out:
            for chat, bp in good:
                for k, label in enumerate(bp["labels"]):
                    conv = [{"role": t["role"], "text": t["text"].strip()} for t in chat["chat"][:2 * k + 1]]
                    out.write(json.dumps({"id": f"{bp['id']}-t{k + 1}", "routes": bp["routes"],
                                          "conversation": conv, "answer": label}) + "\n")
                    n += 1
        print(f"\nwrote {n} training examples from {len(good)} chats to data/train/examples.jsonl")


def _kinds(bp):
    """Plan kind for each message (assistant messages get an empty kind)."""
    out = []
    for k in bp["plan"]:
        out += [k, ""]
    return out


if __name__ == "__main__":
    main()
