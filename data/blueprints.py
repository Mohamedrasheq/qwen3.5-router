"""Step 2: turn the route bank into chat blueprints. Plain Python, no model, runs on the Mac.

A blueprint says what each chat must contain: the route list the router will see, and for every
user turn what the user wants. The right answer for every turn is set HERE, by code, so the
teacher model only writes the words and can never change a label.

Usage:
  python data/blueprints.py                      # pilot: 20 sessions x 10 parts x 50 chats = 10K
  python data/blueprints.py --sessions 1 --parts 2   # small test
Output:
  data/blueprints/blueprints.jsonl     one line per chat: routes (router view), labels, plan
  data/sessions/session_XX/part_YY.txt  ready to paste into AI Studio, 50 chats each
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
OTHER = {"name": "other", "description": "Nothing above fits the user's message."}   # same as bench

# Words that say what kind of action a route is, not what it is about. Used to find close routes.
GENERIC = set("""check request report manage update view get set add remove change fix find
book cancel submit download upload create edit delete track verify inquire ask apply claim
dispute escalate schedule start stop pay buy order send setup configure enable disable reset
troubleshoot redeem review open close renew replace transfer search adjust switch log
my new existing the a an and or of to for on in with""".split())

TONES = ["casual", "polite", "formal", "annoyed", "in a hurry", "confused", "friendly and chatty",
         "very short and blunt", "worried", "frustrated but polite"]
PEOPLE = ["a student", "a busy parent", "an older person not used to apps", "a small business owner",
          "a software developer", "a nurse on a night shift", "a frequent traveler", "a retiree",
          "a new customer", "a long-time customer", "an office manager", "a teenager",
          "a non-native English speaker", "someone helping a family member"]
OFF_TOPIC = [  # (what the user says, words that would make it NOT off-topic for some apps)
    ("asks for a joke", []),
    ("asks who won a big football match last night", ["sport", "game", "ticket"]),
    ("asks for a quick pasta recipe", ["recipe", "food", "meal", "grocery", "restaurant"]),
    ("asks what the capital of Australia is", []),
    ("asks the assistant how its day is going", []),
    ("asks for help writing a birthday message for a friend", ["email", "draft", "message"]),
    ("asks what the weather will be like tomorrow", ["weather", "forecast", "climate"]),
    ("asks for a good movie to watch tonight", ["movie", "film", "show", "stream", "watch"]),
    ("asks how to say 'good morning' in Spanish", ["language", "translat", "lesson"]),
    ("asks whether the assistant is a real person", []),
    ("asks for advice on what to buy as a gift for a coworker", ["gift"]),
    ("shares that they just got a puppy and is excited", ["pet", "dog"]),
]


def words(name):
    return [w for w in name.split("_") if w not in GENERIC and len(w) > 2]


def close(a, b):
    """Two routes look alike: same action word and a shared topic word (cancel_order / return_order
    share 'order'; delete_music_account / delete_food_account share 'delete' + 'account')."""
    wa, wb = set(words(a)), set(words(b))
    same_verb = a.split("_")[0] == b.split("_")[0]
    return bool(wa & wb) and (same_verb or len(wa & wb) >= 2)


def load_bank():
    bank = defaultdict(list)
    for f in sorted((ROOT / "raw" / "routes").glob("group_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            bank[r["domain"]].append({"name": r["name"], "description": r["description"]})
    return bank


def pick_routes(rng, bank):
    """Route list for one chat: one app (70%) or an assistant spanning 2-3 apps (30%)."""
    domains = rng.sample(sorted(bank), rng.choice([1] * 7 + [2] * 2 + [3]))
    size = rng.choice([rng.randint(3, 8), rng.randint(9, 20), rng.randint(9, 20), rng.randint(21, 60)])
    chosen = []
    pool = [(d, r) for d in domains for r in bank[d]]
    rng.shuffle(pool)
    for d, r in pool:
        if len(chosen) >= size:
            break
        # In a mixed list, never put two look-alike routes from different apps together.
        if any(d2 != d and close(r["name"], r2["name"]) for d2, r2 in chosen):
            continue
        chosen.append((d, r))
    # Most lists get look-alike pairs (cancel_order next to return_order): the hard case.
    if rng.random() < 0.7:
        for d, r in list(chosen)[:rng.randint(1, 3)]:
            names = {x["name"] for _, x in chosen}
            sib = [x for x in bank[d] if x["name"] not in names and close(r["name"], x["name"])
                   and not any(d2 != d and close(x["name"], y["name"]) for d2, y in chosen)]
            if sib:
                chosen.append((d, rng.choice(sib)))
    return domains, chosen


def hidden_route(rng, bank, domains, chosen):
    """A real route of the same app that is NOT in the list and not close to any listed route:
    the user asks for it, so the right answer is 'other'."""
    names = [r["name"] for _, r in chosen]
    pool = [r for d in domains for r in bank[d]
            if r["name"] not in names and not any(close(r["name"], n) or set(words(r["name"])) & set(words(n)) for n in names)]
    return rng.choice(pool) if pool else None


def plan_turns(rng, bank, domains, chosen):
    """What the user wants in each user turn. Returns [(kind, route or None, note)]."""
    routes = [r for _, r in chosen]
    n = rng.choice([1] * 35 + [2] * 25 + [3] * 20 + [4] * 10 + [5] * 6 + [6] * 4)
    plan, active, history = [], None, []
    for i in range(n):
        x = rng.random()
        if active is None:
            kind = "task" if x < 0.82 else "uncovered" if x < 0.92 else "off_topic" if x < 0.96 else "greeting"
            if i > 0 and kind == "greeting":
                kind = "task"
        else:
            sib = [r for r in routes if r is not active and close(r["name"], active["name"])]
            back = [r for r in history if r is not active]
            kind = ("continue" if x < 0.32 else "thanks_mid" if x < 0.44 else
                    "close_switch" if x < 0.60 and sib else "back" if x < 0.65 and back else
                    "uncovered" if x < 0.71 else "off_topic" if x < 0.73 else "switch")
        if kind == "task" or kind == "switch":
            options = [r for r in routes if r is not active] or routes
            # Half the time pick a route that has a look-alike in the list: harder to tell apart.
            hard = [r for r in options if any(o is not r and close(r["name"], o["name"]) for o in routes)]
            r = rng.choice(hard if hard and rng.random() < 0.5 else options)
            plan.append((kind, r, "indirect" if rng.random() < 0.4 else "direct"))
            active = r
        elif kind == "close_switch":
            r = rng.choice(sib)
            plan.append((kind, r, ""))
            active = r
        elif kind == "back":
            r = rng.choice(back)
            plan.append((kind, r, ""))
            active = r
        elif kind in ("continue", "thanks_mid"):
            plan.append((kind, active, ""))
        elif kind == "uncovered":
            h = hidden_route(rng, bank, domains, chosen)
            if h is None:
                plan.append(("off_topic", None, pick_off_topic(rng, routes)))
            else:
                plan.append((kind, None, h["description"]))
            active = None
        elif kind == "off_topic":
            plan.append((kind, None, pick_off_topic(rng, routes)))
            active = None
        else:
            plan.append(("greeting", None, ""))
        if active is not None and active not in history:
            history.append(active)
    return plan


def pick_off_topic(rng, routes):
    text = " ".join(r["name"] + " " + r["description"] for r in routes).lower()
    ok = [t for t, bad in OFF_TOPIC if not any(b in text for b in bad)]
    return rng.choice(ok)


def router_view(rng, routes):
    """How the route list looks to the router. Real apps are messy, so names and descriptions
    vary. Returns (list for the router, map from bank name to router name)."""
    style = rng.choices(["plain", "short", "name_only", "opaque", "styled"], [55, 15, 10, 10, 10])[0]
    out, rename = [], {}
    for i, r in enumerate(routes):
        name, desc = r["name"], r["description"]
        if style == "short":
            desc = " ".join(re.split(r"[,.;]", desc)[0].split()[:rng.randint(3, 7)])
        elif style == "name_only":
            desc = name.replace("_", " ")
        elif style == "opaque":
            name = rng.choice(["route_{}", "r{}", "intent_{}", "handler_{}", "q{}"]).format(i + 1)
        elif style == "styled":
            parts = r["name"].split("_")
            name = rng.choice([parts[0] + "".join(p.title() for p in parts[1:]), "-".join(parts),
                               "".join(p.title() for p in parts)])
        rename[r["name"]] = name
        out.append({"name": name, "description": desc})
    rng.shuffle(out)
    return out + [OTHER], rename, style


def teacher_text(bid, domains, plan, rng):
    app = domains[0] if len(domains) == 1 else "an assistant covering " + " + ".join(domains)
    style = f"{rng.choice(TONES)}, written by {rng.choice(PEOPLE)}"
    extras = []
    if rng.random() < 0.25:
        extras.append("a few typos")
    if rng.random() < 0.2:
        extras.append("all lowercase")
    if rng.random() < 0.3:
        extras.append("long, detailed messages")
    elif rng.random() < 0.4:
        extras.append("very short messages")
    if extras:
        style += "; " + ", ".join(extras)
    lines = [f"[{bid}]", f"app: {app}", f"user style: {style}", "user turns:"]
    for i, (kind, r, note) in enumerate(plan, 1):
        if kind == "task" or kind == "switch":
            how = "say it indirectly: describe the situation, not the action" if note == "indirect" else "ask directly"
            lead = "starts a request" if kind == "task" else "now switches to a different request"
            lines.append(f"  {i}. user {lead}: {r['description']} ({how})")
        elif kind == "close_switch":
            lines.append(f"  {i}. user switches to a closely related but different request: {r['description']} "
                         f"(make the difference from the previous request clear)")
        elif kind == "back":
            lines.append(f"  {i}. user goes back to the earlier request: {r['description']}")
        elif kind == "continue":
            lines.append(f"  {i}. user continues the same request: answers the assistant's question or adds details")
        elif kind == "thanks_mid":
            lines.append(f"  {i}. user only confirms or thanks (e.g. yes / ok / sounds good) while the request is "
                         f"still in progress; no new request")
        elif kind == "uncovered":
            lines.append(f"  {i}. user asks for something this app does not offer: {note}")
        elif kind == "off_topic":
            lines.append(f"  {i}. user goes off-topic: {note}")
        else:
            lines.append(f"  {i}. user only says hello, with no request yet")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--parts", type=int, default=10, help="parts per session (one reply each)")
    ap.add_argument("--per-part", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    bank = load_bank()
    (ROOT / "blueprints").mkdir(exist_ok=True)
    out = open(ROOT / "blueprints" / "blueprints.jsonl", "w")
    stats = defaultdict(int)
    for s in range(1, args.sessions + 1):
        sdir = ROOT / "sessions" / f"session_{s:02d}"
        sdir.mkdir(parents=True, exist_ok=True)
        for p in range(1, args.parts + 1):
            blocks = []
            for k in range(1, args.per_part + 1):
                bid = f"s{s:02d}p{p:02d}c{k:02d}"
                domains, chosen = pick_routes(rng, bank)
                plan = plan_turns(rng, bank, domains, chosen)
                routes, rename, view = router_view(rng, [r for _, r in chosen])
                labels = [rename[r["name"]] if r else "other" for _, r, _ in plan]
                blocks.append(teacher_text(bid, domains, plan, rng))
                out.write(json.dumps({"id": bid, "domains": domains, "routes": routes, "labels": labels,
                                      "plan": [k for k, _, _ in plan], "view": view}) + "\n")
                for kind, _, _ in plan:
                    stats[kind] += 1
                stats["chats"] += 1
                stats["user_turns"] += len(plan)
                stats["other_labels"] += labels.count("other")
            (sdir / f"part_{p:02d}.txt").write_text(
                f"Write the {args.per_part} chats below. One JSON line per chat, nothing else.\n\n"
                + "\n\n".join(blocks) + "\n")
    print(dict(stats))


if __name__ == "__main__":
    main()
