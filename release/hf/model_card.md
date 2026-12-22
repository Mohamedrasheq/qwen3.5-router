---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
language:
- en
pipeline_tag: text-generation
tags:
- router
- intent-classification
- routing
- multi-turn
- qwen3.5
---

# qwen3.5-router-0.8b

A router built on **Qwen3.5-0.8B** (full fine-tune). You give it **any list of routes** (a name and a
one-line description each) and a conversation. It answers with the route for what the user wants **now**:

```json
{"route": "track_order"}
```

If nothing in the list fits, it answers `{"route": "other"}`.

- The routes are not built in. Every request brings its own list, so you can change routes without retraining.
- It reads the **whole conversation**. A "yes" or "thanks" in the middle of a task keeps that task's route,
  and a change of topic moves to the new route.
- It runs at about **55 ms per decision** (vLLM, one A100, one request at a time).
- English only.

## Try it in your browser

[Demo Space](https://huggingface.co/spaces/rasheq/qwen3.5-router): write your own routes and a conversation, and
the model picks a route in your browser. The `onnx/` folder holds the 4-bit copy it uses (ONNX Runtime Web,
about 620 MB). On 100 benchmark items it gave the same answer as the full model on 95, so use the full
weights when accuracy matters.

## Results

All models get the same prompt and the same route lists. "Forced" means the answer is limited to the
listed names (constrained decoding), so no model can invent a name. Accuracy in %.

| Model | CLINC150 | BANKING77 | HWU64 | SGD turn | SGD switch | SGD chat | other P | other R | Our multi-turn test | ms |
|---|---|---|---|---|---|---|---|---|---|---|
| **qwen3.5-router-0.8b** (forced) | **88.1** | 57.9 | **68.8** | **76.6** | 74.1 | **28.0** | 70.9 | **98.5** | **97.1** | 55.3 |
| Qwen3.5-0.8B, untrained (forced) | 74.4 | 59.5 | 63.2 | 71.4 | 76.5 | 27.7 | 95.8 | 34.0 | 64.8 | 48.8 |
| Qwen3.5-2B, untrained (forced) | 89.0 | 66.0 | 75.2 | 80.2 | 83.7 | 33.8 | 90.7 | 88.1 | 77.2 | 57.3 |
| Qwen3.5-4B, untrained | 91.5 | 72.2 | 78.6 | 86.7 | 90.7 | 44.3 | 76.8 | 98.5 | 91.8 | 93.0 |
| Qwen3.5-9B, untrained | 94.5 | 75.9 | 83.8 | 80.8 | 90.9 | 26.5 | 87.0 | 98.5 | 97.3 | 132.0 |
| Qwen3-Embedding-0.6B (closest description) | 81.5 | 68.5 | 72.1 | 75.1 | 73.4 | 23.5 | 92.1 | 63.2 | 54.2 | 42.6 |

**What the numbers say**

- Against the model it was trained from (Qwen3.5-0.8B), it gains **+13.7 on CLINC150**, +5.6 on HWU64,
  +5.2 on SGD turns and **+32.3 on our multi-turn test**, and it now catches **98.5%** of messages that fit
  no route (up from 34%).
- On our multi-turn test it scores **97.1**, level with the untrained 9B (97.3) at 2.4x the speed.
- On CLINC150 it is about level with the 2B (88.1 vs 89.0).
- **Where it is weak:**
  - BANKING77, where one banking app has 77 very similar routes (for example `verify_my_identity` vs
    `unable_to_verify_identity`). It does slightly worse than the untrained 0.8B here, and the
    embedding baseline is best at this size.
  - It says `other` more often than it should when a general request does match a listed route
    (other precision 70.9 on CLINC150).
  - Topic switches in SGD (74.1 vs 76.5 for the untrained 0.8B).
- The 4B and 9B rows were run without forcing; they almost never write an unknown name (0.1% of replies),
  so forcing would barely change them. Speed for the untrained 0.8B and 2B was measured without forcing.

**The test sets** (test splits only, never used for training)

| Set | Items | Route list per item |
|---|---|---|
| CLINC150 | 5,500 (1,000 out of scope → `other`) | 15 routes of one domain + other |
| BANKING77 | 3,080 | all 77 + other |
| HWU64 | 1,076 | all 64 + other |
| SGD | 4,974 turns | the chat's services + 2 unrelated + other |
| Our multi-turn test | 1,910 turns from 624 held-out chats | 3 to 60 routes + other |

- Route descriptions for CLINC150, BANKING77 and HWU64 were written once by us and frozen; SGD uses its
  own schema descriptions.
- **SGD switch** = turns where the user starts a new task. **SGD chat** = every turn of a chat right.
- **Our multi-turn test** = our own held-out chats, picked for the hard cases: a switch to a
  look-alike route, a request the list does not cover, going back to an earlier task, and "yes/thanks"
  in the middle of a task. These chats were never trained on, but they share the style of the training
  data, so read this column next to the public ones, not on its own.

## How to use

The model expects exactly this prompt. Always add an `other` route at the end of your list.

```python
import json
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL = "rasheq/qwen3.5-router-0.8b"
SYSTEM = (
    "You are a router. Read the routes and the whole conversation, then pick the one route "
    "for what the user wants now. If the user is still in the middle of a task (answering a "
    "question, confirming, or saying thanks), keep that task's route. If no route fits, pick other. "
    'Reply with JSON only, like {"route": "name"}.'
)

def build_messages(routes, conversation):
    lines = ["Routes:"] + [f"- {r['name']}: {r['description']}" for r in routes]
    lines += ["", "Conversation:"] + [f"{t['role']}: {t['text']}" for t in conversation]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]

routes = [
    {"name": "track_order", "description": "Check where an order is and when it will arrive."},
    {"name": "return_item", "description": "Start a return or refund for something already delivered."},
    {"name": "change_address", "description": "Change the delivery address of an order not shipped yet."},
    {"name": "other", "description": "Nothing above fits the user's message."},
]
conversation = [
    {"role": "user", "text": "my parcel was supposed to come yesterday"},
    {"role": "assistant", "text": "Sorry about that. Can you share the order number?"},
    {"role": "user", "text": "sure, it's 48213"},
]

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype="bfloat16", device_map="auto")
text = tok.apply_chat_template(build_messages(routes, conversation), tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)
inputs = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
# {"route": "track_order"}
```

**Recommended: force the answer to a listed name (vLLM).** This is how the results above were measured.

```python
import json
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

llm = LLM(MODEL, dtype="bfloat16", limit_mm_per_prompt={"image": 0, "video": 0})
choices = [json.dumps({"route": r["name"]}) for r in routes]
params = SamplingParams(temperature=0, max_tokens=64,
                        structured_outputs=StructuredOutputsParams(choice=choices))
text = tok.apply_chat_template(build_messages(routes, conversation), tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)
print(llm.generate([text], params)[0].outputs[0].text)
```

**Tips**

- Write each description as one plain sentence about what the user wants. Route names can be any style
  (`track_order`, `trackOrder`, `r7`), but clear descriptions matter most.
- Lists of 3 to 60 routes were used in training.
- Optional: if the model answers `other`, you can run it again without `other` in the choices and
  switch to that route when the model was only slightly more sure of `other`. With a small margin
  (0.5 in log-probability, picked on our validation data) this added +0.9 on CLINC150, +0.8 on
  SGD turns and +0.5 on HWU64.

## Training

- **Base:** Qwen3.5-0.8B, full fine-tune of all text weights (the vision part is frozen and unused).
- **Data:** about 28K examples (one per user turn) from about 12K multi-turn chats across 68 areas,
  from app support (banking, delivery, travel, IT help desk, …) to general assistant tasks (weather,
  timers, translation, music, …). Each chat was planned in code (route list, what the user wants in
  each turn) and the right route for every turn was set by that code, not by the writer. The chat
  text was then written by language models following the plan. About 19% of turns have `other` as
  the answer; these were double-checked by Qwen3.5-9B and removed when it found a listed route that fits.
- **Route lists:** 3 to 60 routes, sometimes from 2 to 5 areas at once, with look-alike routes on
  purpose, and names in different styles (snake_case, camelCase, short codes).
- **Setup:** 2 epochs, AdamW, learning rate 1e-5 with cosine decay, loss on the answer only, bf16.
  The epoch was picked on our validation sets (2,938 + 354 examples), not on the test sets.
- The training data is not released.

## Limits

- English only.
- Near-identical routes in one domain (like BANKING77) are still hard at this size.
- It leans toward `other` on general-assistant lists more than it should; see the tip above.
- It picks one route per turn. A message with two requests gets one of them.
- Long conversations: training chats had up to 6 user turns.

## License

Apache-2.0, same as the base model.
