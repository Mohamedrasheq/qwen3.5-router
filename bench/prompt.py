"""Our router prompt format. Every model in the benchmark gets exactly this prompt."""
import json
import re

SYSTEM = (
    "You are a router. Read the routes and the whole conversation, then pick the one route "
    "for what the user wants now. If the user is still in the middle of a task (answering a "
    "question, confirming, or saying thanks), keep that task's route. If no route fits, pick other. "
    'Reply with JSON only, like {"route": "name"}.'
)


def render(routes, conversation):
    """routes: [{"name", "description"}]; conversation: [{"role": "user"|"assistant", "text"}]."""
    lines = ["Routes:"]
    lines += [f"- {r['name']}: {r['description']}" for r in routes]
    lines += ["", "Conversation:"]
    lines += [f"{t['role']}: {t['text']}" for t in conversation]
    return "\n".join(lines)


def messages(item):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": render(item["routes"], item["conversation"])},
    ]


def parse(text, names):
    """Return the route name the model picked, or None if the reply is not a valid route."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*?\}", text, flags=re.S)
    if m:
        try:
            route = json.loads(m.group(0)).get("route")
            if route in names:
                return route
        except (json.JSONDecodeError, AttributeError):
            pass
    # Also accept single quotes ({'route': 'x'}), which some models write instead of JSON.
    m = re.search(r"""["']route["']\s*:\s*["']([^"']+)["']""", text)
    if m and m.group(1) in names:
        return m.group(1)
    return None
