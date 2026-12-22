"""Run a chat LLM on the benchmark with vLLM (fast, keeps the GPU full). Same output as run_llm.py.

Usage (Colab GPU):
  python bench/run_vllm.py --model Qwen/Qwen3.5-0.8B
Output: bench/preds/<model-tag>/<set>.jsonl  (id, answer, pred, raw, meta)
        bench/preds/<model-tag>/speed.json   (ms per decision, one request at a time)
"""
import argparse
import json
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from prompt import messages, parse

ROOT = Path(__file__).parent
GREEDY = SamplingParams(temperature=0, max_tokens=32)


def constrained(names, logprobs=None):
    """Greedy decoding that can only write {"route": "<a listed name>"} (no invented names)."""
    choices = [json.dumps({"route": n}) for n in names]
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(temperature=0, max_tokens=64, logprobs=logprobs,
                              structured_outputs=StructuredOutputsParams(choice=choices))
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(temperature=0, max_tokens=64, logprobs=logprobs,
                              guided_decoding=GuidedDecodingParams(choice=choices))


def to_text(tok, msgs):
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load(model_id):
    kw = dict(model=model_id, dtype="bfloat16", max_model_len=8192,
              gpu_memory_utilization=0.85, enable_prefix_caching=False, seed=0)
    try:
        llm = LLM(**kw, limit_mm_per_prompt={"image": 0, "video": 0})   # text only
    except (TypeError, ValueError):
        llm = LLM(**kw)
    return AutoTokenizer.from_pretrained(model_id), llm


def run_sets(tok, llm, sets, out_dir, limit, build_messages=messages, parse_fn=parse, force=False):
    for name in sets:
        path = ROOT / "data" / f"{name}.jsonl"
        if not path.exists():
            print(f"{name}: no file, skipped")
            continue
        items = [json.loads(l) for l in open(path)]
        if limit:
            items = items[:limit]
        t0 = time.time()
        params = [constrained([r["name"] for r in it["routes"]]) for it in items] if force else GREEDY
        outs = llm.generate([to_text(tok, build_messages(it)) for it in items], params)
        print(f"{name}: {len(items)} items in {time.time() - t0:.0f}s", flush=True)
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for it, o in zip(items, outs):
                raw = o.outputs[0].text
                names = {r["name"] for r in it["routes"]}
                f.write(json.dumps({"id": it["id"], "answer": it["answer"],
                                    "pred": parse_fn(raw, names), "raw": raw,
                                    "meta": it["meta"]}) + "\n")


def speed(tok, llm, out_dir, build_messages=messages, n=100, force=False):
    """Average ms per decision, one request at a time (how a router runs in an app)."""
    import torch
    items = [json.loads(l) for l in open(ROOT / "data" / "clinc150.jsonl")][:n]
    texts = [to_text(tok, build_messages(it)) for it in items]
    params = [constrained([r["name"] for r in it["routes"]]) if force else GREEDY for it in items]
    llm.generate(texts[:1], params[0], use_tqdm=False)   # warm-up
    t0 = time.time()
    for t, sp in zip(texts, params):
        llm.generate([t], sp, use_tqdm=False)
    ms = (time.time() - t0) / n * 1000
    json.dump({"ms_per_decision": round(ms, 1), "gpu": torch.cuda.get_device_name(),
               "n": n, "engine": "vllm", "forced_names": force}, open(out_dir / "speed.json", "w"), indent=1)
    print(f"speed: {ms:.1f} ms per decision")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", help="folder name for the results (default: last part of model id)")
    ap.add_argument("--sets", nargs="+", default=["clinc150", "banking77", "hwu64", "sgd", "ourhard"])
    ap.add_argument("--no-speed", action="store_true", help="skip the one-at-a-time speed test")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items per set (quick test)")
    ap.add_argument("--force-names", action="store_true",
                    help="constrained decoding: the answer must be one of the listed route names")
    args = ap.parse_args()

    out_dir = ROOT / "preds" / (args.tag or args.model.split("/")[-1])
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, llm = load(args.model)
    run_sets(tok, llm, args.sets, out_dir, args.limit, force=args.force_names)
    if not args.no_speed:
        speed(tok, llm, out_dir, force=args.force_names)


if __name__ == "__main__":
    main()
