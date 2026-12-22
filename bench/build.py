"""Turn public intent datasets into router test files: routes + conversation -> route.

Test splits only. Output: bench/data/<set>.jsonl, one item per line:
  {"id", "set", "routes": [{"name", "description"}], "conversation": [{"role", "text"}],
   "answer", "meta": {...}}

Sets:
  clinc150   routes = the 15 intents of the message's domain + other; out-of-scope -> other
  banking77  routes = all 77 banking intents + other (close, overlapping intents)
  hwu64      routes = all 64 home-assistant intents + other
  sgd        multi-turn chats; routes = intents of the chat's services + 2 unrelated services + other;
             mid-task replies (yes / thanks) keep the task's route; each chat's closing turn is skipped
  clinc150_val  CLINC validation split, only used to tune the embedding router's "other" threshold

Usage: python bench/build.py            (needs: pip install datasets)
"""
import json
import random
import re
import urllib.request
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).parent
OUT = ROOT / "data"
DESC = ROOT / "descriptions"
SEED = 1234
OTHER = {"name": "other", "description": "Nothing above fits the user's message."}
CLINC_DOMAINS = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/domains.json"
SGD_BASE = "https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/master/test/"
SGD_DIALOGUES = 600   # sampled test chats (about 6K user turns)
SGD_HISTORY = 8       # keep the last N turns of the chat


def fetch_json(url):
    with urllib.request.urlopen(url) as r:
        return json.load(r)


def route_list(names, desc, rng):
    routes = [{"name": n, "description": desc[n]} for n in names]
    rng.shuffle(routes)
    return routes + [OTHER]


def write(name, items):
    OUT.mkdir(exist_ok=True)
    with open(OUT / f"{name}.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"{name}: {len(items)} items")


def build_clinc(split):
    desc = json.load(open(DESC / "clinc150.json"))
    domains = fetch_json(CLINC_DOMAINS)
    domain_of = {i: d for d, ints in domains.items() for i in ints}
    ds = load_dataset("clinc/clinc_oos", "plus", split=split)
    label_names = ds.features["intent"].names
    rng = random.Random(SEED)
    items = []
    for k, row in enumerate(ds):
        intent = label_names[row["intent"]]
        if intent == "oos":
            domain, answer = rng.choice(sorted(domains)), "other"
        else:
            domain, answer = domain_of[intent], intent
        items.append({
            "id": f"clinc-{split}-{k}", "set": "clinc150",
            "routes": route_list(domains[domain], desc, rng),
            "conversation": [{"role": "user", "text": row["text"]}],
            "answer": answer, "meta": {"domain": domain},
        })
    return items


def build_flat(set_name, hf_name, text_col, label_names):
    """Every item gets the full label set + other."""
    desc = json.load(open(DESC / f"{set_name}.json"))
    ds = load_dataset(hf_name, split="test")
    rng = random.Random(SEED)
    items = []
    for k, row in enumerate(ds):
        items.append({
            "id": f"{set_name}-{k}", "set": set_name,
            "routes": route_list(label_names, desc, rng),
            "conversation": [{"role": "user", "text": row[text_col]}],
            "answer": label_names[row["label"]], "meta": {},
        })
    return items


def snake(s):
    return re.sub(r"(?<!^)(?=[A-Z])", "_", s).lower()


def build_sgd():
    schema = {s["service_name"]: s for s in fetch_json(SGD_BASE + "schema.json")}
    base = lambda svc: svc.split("_")[0]

    def svc_routes(svc):
        s = schema[svc]
        return [{"name": f"{snake(base(svc))}_{snake(i['name'])}",
                 "description": f"{i['description']}. ({s['description']})",
                 "intent": (svc, i["name"])} for i in s["intents"]]

    dialogues = []
    for k in range(1, 35):
        dialogues += fetch_json(SGD_BASE + f"dialogues_{k:03d}.json")
    rng = random.Random(SEED)
    dialogues = rng.sample(dialogues, SGD_DIALOGUES)

    items, skipped = [], 0
    for d in dialogues:
        used = {base(s) for s in d["services"]}
        extra = [s for s in sorted(schema) if base(s) not in used]
        services = d["services"] + rng.sample(extra, 2)
        routes = [r for s in services for r in svc_routes(s)]
        name_of = {r["intent"]: r["name"] for r in routes}
        routes = [{"name": r["name"], "description": r["description"]} for r in routes]
        rng.shuffle(routes)
        routes.append(OTHER)

        # The chat's last user turn is a closing remark ("no, that's all, thanks"). SGD labels those
        # inconsistently (about half "other", half the task), so it is left out of the test.
        last_user = max(i for i, t in enumerate(d["turns"]) if t["speaker"] == "USER")
        history = []
        for t_idx, turn in enumerate(d["turns"]):
            role = "user" if turn["speaker"] == "USER" else "assistant"
            history.append({"role": role, "text": turn["utterance"]})
            if role != "user" or t_idx == last_user:
                continue
            active = {(f["service"], f["state"]["active_intent"]) for f in turn["frames"]
                      if f["state"]["active_intent"] != "NONE"}
            if len(active) > 1:
                skipped += 1
                continue
            answer = name_of[active.pop()] if active else "other"
            items.append({
                "id": f"sgd-{d['dialogue_id']}-{t_idx}", "set": "sgd",
                "routes": routes, "conversation": history[-SGD_HISTORY:],
                "answer": answer,
                "meta": {"dialogue": d["dialogue_id"], "turn": t_idx},
            })
    print(f"sgd: skipped {skipped} turns with two active intents")
    return items


def main():
    write("clinc150", build_clinc("test"))
    write("clinc150_val", build_clinc("validation"))
    b77 = load_dataset("PolyAI/banking77", split="test").features["label"].names
    write("banking77", build_flat("banking77", "PolyAI/banking77", "text", b77))
    hwu = [r["name"] for r in sorted(load_dataset("DeepPavlov/hwu64", "intents", split="intents"),
                                     key=lambda r: r["id"])]
    write("hwu64", build_flat("hwu64", "DeepPavlov/hwu64", "utterance", hwu))
    write("sgd", build_sgd())


if __name__ == "__main__":
    main()
