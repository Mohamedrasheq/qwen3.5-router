"""Clipboard helper for AI Studio. One Enter does two things:
  1. saves Gemini's reply if it is on the clipboard (so dictation apps can't overwrite it later)
  2. copies the next part to the clipboard

Usage (Mac Terminal, from the router folder):
  python3 data/clip_helper.py 5        # session 5, from part 1
  python3 data/clip_helper.py 5 4      # session 5, from part 4
Loop: Enter -> Cmd+V in AI Studio, Run -> copy the reply (copy icon) -> Enter -> ...
q + Enter stops (the reply on the clipboard is saved first).
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "raw" / "chats"


def clip_get():
    return subprocess.run(["pbpaste"], capture_output=True, check=True).stdout.decode()


def clip_set(text):
    subprocess.run(["pbcopy"], input=text.encode(), check=True)


def save_reply(session, last_saved):
    """Save the clipboard if it holds chats of this session we have not saved yet."""
    text = clip_get()
    n = sum(1 for l in text.splitlines() if l.strip().strip("`").startswith(f'{{"id": "s{session:02d}p'))
    if n == 0 or text == last_saved:
        return last_saved, 0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"s{session:02d}_{time.strftime('%H%M%S')}.jsonl").write_text(text)
    return text, n


def save_only():
    """python3 data/clip_helper.py save : copy a reply, press Enter, repeat. Only saves."""
    last = clip_get()
    while input("Copy a reply, then Enter = save  (q = quit): ").strip().lower() != "q":
        text = clip_get()
        n = sum(1 for l in text.splitlines() if l.strip().strip("`").startswith('{"id": "s'))
        if n == 0 or text == last:
            print("   no new chats on the clipboard")
            continue
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"saved_{time.strftime('%H%M%S')}.jsonl").write_text(text)
        last = text
        print(f"   saved a reply with {n} chats")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "save":
        return save_only()
    s = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    parts = [p for p in sorted((ROOT / "sessions" / f"session_{s:02d}").glob("part_*.txt"))
             if int(p.stem.split("_")[1]) >= start]
    print(f"Session {s}: {len(parts)} parts. New AI Studio chat + system instruction first.\n")
    last = clip_get()            # whatever is on the clipboard now is not a new reply
    for f in parts + [None]:
        label = f"copy part {f.stem.split('_')[1]}" if f else "save the last reply"
        ans = input(f"Enter = save reply + {label}  (q = quit): ").strip().lower()
        last, n = save_reply(s, last)
        if n:
            print(f"   saved a reply with {n} chats")
        if ans == "q" or f is None:
            break
        text = f.read_text()
        clip_set(text)
        last = text
        print(f"   part {f.stem.split('_')[1]} copied. Cmd+V in AI Studio and Run, then copy the reply.\n")
    print(f"\nSession {s} done. Tell me 'session {s} saved' and I'll check it.")
    print(f"Next session: python3 data/clip_helper.py {s + 1}")


if __name__ == "__main__":
    main()
