"""Extra blueprints with general-assistant routes (translate, weather, timers, music, news...).

Why: the first model learned "general requests = other", because almost every route in the main
bank is an app feature and general requests mostly showed up as off-topic. These chats put general
routes IN the list, so a general request that matches a listed route gets that route as its label.
Same rules and helpers as blueprints.py; the old sessions (1-26) are not touched.

Usage:
  python data/blueprints_general.py --sessions 27 28 29
Output:
  data/blueprints/blueprints_general.jsonl   (append to blueprints.jsonl after checking)
  data/prompts/session_XX_full.txt           one paste-ready prompt per session
"""
import argparse
import json
import random
from collections import defaultdict

import blueprints as bp

ROOT = bp.ROOT
# Off-topic topics, with the words that mean a listed route covers it (then it is not off-topic).
bp.OFF_TOPIC = [
    ("asks for a joke", ["joke", "funny"]),
    ("asks who won a big football match last night", ["sport", "game", "score", "match", "ticket"]),
    ("asks for a quick pasta recipe", ["recipe", "food", "meal", "grocery", "restaurant", "cook"]),
    ("asks what the capital of Australia is", ["knowledge", "fact", "country", "trivia", "geography"]),
    ("asks the assistant how its day is going", ["assistant itself", "chat"]),
    ("asks for help writing a birthday message for a friend", ["email", "draft", "message", "text"]),
    ("asks what the weather will be like tomorrow", ["weather", "forecast", "climate", "rain"]),
    ("asks for a good movie to watch tonight", ["movie", "film", "show", "stream", "watch"]),
    ("asks how to say 'good morning' in Spanish", ["language", "translat", "lesson", "phrase"]),
    ("asks whether the assistant is a real person", ["assistant itself", "bot"]),
    ("asks for advice on what to buy as a gift for a coworker", ["gift"]),
    ("shares that they just got a puppy and is excited", ["pet", "dog", "animal"]),
    ("asks for a song recommendation", ["music", "song", "playlist"]),
    ("asks how many days until Christmas", ["days", "date", "holiday", "calendar"]),
]
_orig_pick_off_topic = bp.pick_off_topic


def pick_off_topic(rng, routes):
    text = " ".join(r["name"] + " " + r["description"] for r in routes).lower()
    ok = [t for t, bad in bp.OFF_TOPIC if not any(b in text for b in bad)]
    return rng.choice(ok or ["asks what the assistant thinks about the meaning of life"])


bp.pick_off_topic = pick_off_topic


def load_general():
    bank = defaultdict(list)
    for line in open(ROOT / "raw" / "routes_general.jsonl"):
        r = json.loads(line)
        bank[r["domain"]].append({"name": r["name"], "description": r["description"]})
    return bank


def pick_routes(rng, general, apps):
    """A general assistant list: 1-5 general areas, sometimes plus one app (like a phone assistant
    that also knows the user's bank app)."""
    domains = rng.sample(sorted(general), rng.choice([1, 2, 2, 3, 3, 4, 5]))
    if rng.random() < 0.3:
        domains.append(rng.choice(sorted(apps)))
    bank = {**general, **apps}
    sub = {d: bank[d] for d in domains}
    size = rng.choice([rng.randint(3, 8), rng.randint(9, 20), rng.randint(9, 20), rng.randint(21, 40)])
    pool = [(d, r) for d in domains for r in sub[d]]
    rng.shuffle(pool)
    chosen = []
    for d, r in pool:
        if len(chosen) >= size:
            break
        if any(d2 != d and bp.close(r["name"], r2["name"]) for d2, r2 in chosen):
            continue
        chosen.append((d, r))
    return domains, chosen, bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, nargs="+", required=True)
    ap.add_argument("--parts", type=int, default=10)
    ap.add_argument("--per-part", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7027)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    general, apps = load_general(), bp.load_bank()
    system = (ROOT / "prompts" / "02_chats_system.txt").read_text().rstrip("\n")
    out = open(ROOT / "blueprints" / "blueprints_general.jsonl", "w")
    stats = defaultdict(int)
    for s in args.sessions:
        blocks = []
        for p in range(1, args.parts + 1):
            for k in range(1, args.per_part + 1):
                bid = f"s{s:02d}p{p:02d}c{k:02d}"
                domains, chosen, bank = pick_routes(rng, general, apps)
                plan = bp.plan_turns(rng, bank, domains, chosen)
                routes, rename, view = bp.router_view(rng, [r for _, r in chosen])
                labels = [rename[r["name"]] if r else "other" for _, r, _ in plan]
                blocks.append(bp.teacher_text(bid, domains, plan, rng))
                out.write(json.dumps({"id": bid, "domains": domains, "routes": routes, "labels": labels,
                                      "plan": [k for k, _, _ in plan], "view": view}) + "\n")
                for kind, r, _ in plan:
                    stats[kind] += 1
                    if r is not None and r["name"] in {x["name"] for d in general for x in general[d]}:
                        stats["label_is_general_route"] += 1
                stats["chats"] += 1
                stats["user_turns"] += len(plan)
                stats["other_labels"] += labels.count("other")
        n = args.parts * args.per_part
        first, last = f"s{s:02d}p01c01", f"s{s:02d}p{args.parts:02d}c{args.per_part:02d}"
        text = (system + "\n\n"
                f"Long output: there are {n} blueprints below ({first} to {last}). Write them all, in order.\n"
                "If you reach your reply limit, stop only at the end of a complete line. When the user says\n"
                "\"continue\", go on with the next id and never repeat or skip an id.\n\n"
                f"Write the {n} chats below. One JSON line per chat, nothing else.\n\n"
                + "\n\n".join(blocks) + "\n")
        (ROOT / "prompts" / f"session_{s:02d}_full.txt").write_text(text)
    print(dict(stats))


if __name__ == "__main__":
    main()
