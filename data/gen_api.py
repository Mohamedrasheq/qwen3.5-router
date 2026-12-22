"""Send session parts to the OpenAI API and save the replies.

The key is read from router/.env (line: OPENAI_API_KEY=...) or the environment.
Run with .venv/bin/python (it has certifi for HTTPS).
Usage:
  python3 data/gen_api.py MODEL 11 1       one part (session 11, part 1)
  python3 data/gen_api.py MODEL 11         all 10 parts of session 11
  python3 data/gen_api.py MODEL 11-20      sessions 11 to 20, all parts
Parts that already have a saved reply are skipped.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
import ssl

try:
    import certifi
    CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    CTX = None
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "raw" / "chats"
LOG = DATA / "raw" / "api_usage.jsonl"


def load_key():
    key = os.environ.get("OPENAI_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("OPENAI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        sys.exit("No key. Put OPENAI_API_KEY=... in router/.env")
    return key


def system_prompt():
    text = (DATA / "prompts" / "02_chats.md").read_text()
    return text.split("-" * 93, 2)[2].strip()


def call(key, model, system, user):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }).encode()
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions", data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=900, context=CTX) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:500]
            if e.code in (429, 500, 502, 503) and attempt < 2:
                print(f"  HTTP {e.code}, retrying in 30s: {msg[:150]}")
                time.sleep(30)
                continue
            sys.exit(f"HTTP {e.code}: {msg}")


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    model, sess = sys.argv[1], sys.argv[2]
    first, last = (int(x) for x in sess.split("-")) if "-" in sess else (int(sess), int(sess))
    parts = [int(sys.argv[3])] if len(sys.argv) > 3 else range(1, 11)
    jobs = [(s, p) for s in range(first, last + 1) for p in parts]

    key, system = load_key(), system_prompt()
    total_in = total_out = 0
    for s, p in jobs:
        out = OUT / f"api_s{s:02d}p{p:02d}.jsonl"
        if out.exists():
            print(f"s{s:02d}p{p:02d}: already saved, skip")
            continue
        part = DATA / "sessions" / f"session_{s:02d}" / f"part_{p:02d}.txt"
        t0 = time.time()
        resp = call(key, model, system, part.read_text())
        text = resp["choices"][0]["message"]["content"] or ""
        u = resp.get("usage", {})
        tin, tout = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        total_in, total_out = total_in + tin, total_out + tout
        out.write_text(text)
        n = sum(1 for line in text.splitlines() if line.startswith('{"id"'))
        with LOG.open("a") as f:
            f.write(json.dumps({"part": f"s{s:02d}p{p:02d}", "model": model, "in": tin,
                                "out": tout, "usage": u, "sec": round(time.time() - t0)}) + "\n")
        print(f"s{s:02d}p{p:02d}: {n} chat lines, tokens in {tin} / out {tout}, "
              f"{time.time() - t0:.0f}s, finish={resp['choices'][0].get('finish_reason')}")
    print(f"total tokens: in {total_in}, out {total_out}")


if __name__ == "__main__":
    main()
