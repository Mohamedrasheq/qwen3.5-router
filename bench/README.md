# Router benchmark

Public intent datasets turned into router tests: a list of routes (name + description) and a
conversation in, one route out. Test splits only, never used for training.

| Set | Items | Routes per item | Tests | Source license |
|---|---|---|---|---|
| CLINC150 | 5,500 | 15 of one domain + other | single turn, out-of-scope → `other` | CC BY 3.0 |
| BANKING77 | 3,080 | all 77 + other | close, overlapping intents | CC BY 4.0 |
| HWU64 | 1,076 | all 64 + other | home-assistant requests | CC BY 4.0 |
| SGD | ~6K turns from 600 chats | the chat's services + 2 unrelated + other | multi-turn, topic changes | CC BY-SA 4.0 |

Route descriptions for CLINC150, BANKING77 and HWU64 are ours (`descriptions/`), written once and
frozen. SGD descriptions come from its own schema. Route order is shuffled per item with a fixed seed.

## Files

- `prompt.py`: the prompt every model gets, and the reply parser
- `build.py`: downloads the datasets and writes `data/<set>.jsonl`
- `run_llm.py`: runs a chat model, saves its picks to `preds/<model>/`
- `run_embed.py`: embedding router baseline (closest description; `other` below a threshold tuned on CLINC validation)
- `score.py`: writes `results.md` / `results.json`

## Scores

Accuracy per set, `other` precision/recall (CLINC150), SGD turn accuracy and whole-chat accuracy,
share of invalid replies, and ms per decision at batch size 1.
