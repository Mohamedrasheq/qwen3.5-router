# qwen3.5-router

A router built on Qwen3.5-0.8B (full fine-tune). You give it any list of routes, each a name and a
one-line description, plus a conversation. It answers with the route for what the user wants now:

```json
{"route": "track_order"}
```

If nothing in the list fits, it answers `{"route": "other"}`.

- **Model:** [rasheq/qwen3.5-router-0.8b](https://huggingface.co/rasheq/qwen3.5-router-0.8b) on Hugging Face
- **Browser demo:** [spaces/rasheq/qwen3.5-router](https://huggingface.co/spaces/rasheq/qwen3.5-router)
  (runs a 4-bit copy of the model in your browser, about 620 MB)

The routes are not built in. Every request brings its own list, so you can change routes without
retraining. The model reads the whole conversation: a "yes" or "thanks" in the middle of a task keeps
that task's route, and a change of topic moves to the new one. English only.

## Results

Same prompt and same route lists for every model. "Forced" means the answer is limited to the listed
names (constrained decoding). Accuracy in %, speed in ms per decision (vLLM, one A100, one request at a time).

| Model | CLINC150 | BANKING77 | HWU64 | SGD turn | SGD switch | SGD chat | other P | other R | Our multi-turn test | ms |
|---|---|---|---|---|---|---|---|---|---|---|
| **qwen3.5-router-0.8b** (forced) | **88.1** | 57.9 | **68.8** | **76.6** | 74.1 | **28.0** | 70.9 | **98.5** | **97.1** | 55.3 |
| Qwen3.5-0.8B, untrained (forced) | 74.4 | 59.5 | 63.2 | 71.4 | 76.5 | 27.7 | 95.8 | 34.0 | 64.8 | 48.8 |
| Qwen3.5-2B, untrained (forced) | 89.0 | 66.0 | 75.2 | 80.2 | 83.7 | 33.8 | 90.7 | 88.1 | 77.2 | 57.3 |
| Qwen3.5-4B, untrained | 91.5 | 72.2 | 78.6 | 86.7 | 90.7 | 44.3 | 76.8 | 98.5 | 91.8 | 93.0 |
| Qwen3.5-9B, untrained | 94.5 | 75.9 | 83.8 | 80.8 | 90.9 | 26.5 | 87.0 | 98.5 | 97.3 | 132.0 |
| Qwen3-Embedding-0.6B (closest description) | 81.5 | 68.5 | 72.1 | 75.1 | 73.4 | 23.5 | 92.1 | 63.2 | 54.2 | 42.6 |

Compared with the model it was trained from, it gains 13.7 points on CLINC150 and 32.3 on our
multi-turn test, and it catches 98.5% of messages that fit no route (up from 34%). It is weak on
BANKING77 (77 near-identical banking routes) and says `other` too often when a general request does
fit a listed route. The [model card](https://huggingface.co/rasheq/qwen3.5-router-0.8b) has the full
notes, the test-set details and usage code.

## What is in this repo

| Folder | What it does |
|---|---|
| `bench/` | The benchmark: builds router tests from CLINC150, BANKING77, HWU64 and SGD (`build.py`), runs chat models with vLLM (`run_vllm.py`, `--force-names` for constrained decoding), runs the embedding baseline (`run_embed.py`), and scores everything (`score.py`). `prompt.py` is the one prompt every model gets. |
| `bench/run_margin.py`, `bench/margin_tune.py` | The optional "other margin" rule from the model card, with the threshold tuned on validation data only. |
| `data/` | How the training chats were planned: `blueprints.py` and `blueprints_general.py` pick route lists and decide the right route for every turn in code; `check.py` validates the written chats; `gen_api.py` and `clip_helper.py` send the plans out to be written. |
| `train/` | `split.py` (train / val / hard test, split by chat), `label_check.py` (second check of `other` labels with Qwen3.5-9B), `train_full.py` (full fine-tune). |
| `notebooks/` | The Colab notebooks used for training, benchmarking and publishing. |
| `release/onnx/` | Turns the fine-tuned weights into the 4-bit ONNX files used by the browser demo, and checks them against the GPU answers. |
| `release/space/` | The browser demo (static page, ONNX Runtime Web). |
| `release/hf/model_card.md` | Copy of the Hugging Face model card. |

**The training data is not released.** The scripts in `data/` show how it was made, but the route
lists, chat plans and chats themselves are not part of this repo. "Our multi-turn test" comes from the
same held-out chats, so that column can't be rerun from here. The four public benchmarks can.

## Run the public benchmarks

You need a GPU with vLLM installed.

```bash
python bench/build.py
python bench/run_vllm.py --model rasheq/qwen3.5-router-0.8b --force-names --sets clinc150 banking77 hwu64 sgd
python bench/score.py
```

`build.py` downloads the four datasets and writes `bench/data/<set>.jsonl`. Results go to
`bench/results.md`.

## Train on your own data

`train/train_full.py` reads JSONL lines like this, one per user turn to be routed:

```json
{"id": "c1-t2", "routes": [{"name": "track_order", "description": "..."}, {"name": "other", "description": "Nothing above fits the user's message."}], "conversation": [{"role": "user", "text": "..."}, {"role": "assistant", "text": "..."}, {"role": "user", "text": "..."}], "answer": "track_order"}
```

```bash
python train/train_full.py --train train.jsonl --val val.jsonl --out runs/my-router
```

It measures the biggest batch that fits your GPU, trains 2 epochs by default and keeps the best epoch
by validation accuracy.

## Browser demo files

```bash
python release/onnx/build_fp32.py model.safetensors onnx_fp32/
python release/onnx/quantize_q4.py onnx_fp32/ onnx_q4/
```

`build_fp32.py` puts the fine-tuned weights into the public
[onnx-community/Qwen3.5-0.8B-ONNX](https://huggingface.co/onnx-community/Qwen3.5-0.8B-ONNX) graphs
(downloaded to `onnx_build/base/onnx`), and `quantize_q4.py` writes 4-bit files in the same format as
that repo's `_q4` files. Run on the base weights, both steps reproduce that repo's files exactly. On 100
benchmark items the 4-bit copy gave the same answer as the full model on 95.

## License

Code: Apache-2.0. The model follows the base model's Apache-2.0 license. The benchmark datasets keep
their own licenses (listed in `bench/README.md`).
