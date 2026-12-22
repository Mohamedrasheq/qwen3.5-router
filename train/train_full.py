"""Full fine-tune of Qwen3.5-0.8B as a router (every text weight trained; vision part frozen, unused).

- Same prompt as the benchmark (bench/prompt.py), thinking off.
- Loss only on the answer tokens: {"route": "..."}<|im_end|>
- lm_head is applied only at answer positions, so the 248K-word vocab never fills GPU memory.
- Batches are filled up to a token budget (length-sorted, little padding) to keep the GPU busy.
- fp32 master weights + bf16 autocast, AdamW, cosine schedule with warmup.
- After every epoch: val loss + val accuracy (all answer tokens right = the greedy answer is right).
  The best epoch (by val accuracy) is saved in bf16 with the base model's config files, so vLLM
  can load it exactly like the base model.

Usage (Colab GPU):
  python train/train_full.py --out runs/full-27k                 # all training data
  python train/train_full.py --n 10000 --out runs/full-10k       # subset (data-size check)
  python train/train_full.py --n 300 --epochs 1 --out runs/smoke # quick test
"""
import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
from prompt import messages  # noqa: E402

BASE = "Qwen/Qwen3.5-0.8B"
MAX_LEN = 2048


def to_text(tok, msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode(tok, examples):
    """-> list of (input_ids, n_prompt). Answer = JSON + <|im_end|>, the same text the model must write."""
    out = []
    for e in examples:
        p = tok(to_text(tok, messages(e)), add_special_tokens=False)["input_ids"]
        a = tok(json.dumps({"route": e["answer"]}) + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (p + a)[-MAX_LEN:]
        out.append((ids, len(ids) - len(a)))
    return out


def batches(data, budget, rng=None):
    """Group by length so each batch holds about `budget` tokens (padded). Shuffled if rng given."""
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]) + (rng.random() * 8 if rng else 0))
    out, cur, longest = [], [], 0
    for i in order:
        L = len(data[i][0])
        if cur and max(longest, L) * (len(cur) + 1) > budget:
            out.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, L)
    if cur:
        out.append(cur)
    if rng:
        rng.shuffle(out)
    return out


def collate(data, idx, pad_id, device):
    L = max(len(data[i][0]) for i in idx)
    ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(idx), L), dtype=torch.long)
    lab = torch.full((len(idx), L), -100, dtype=torch.long)
    for r, i in enumerate(idx):
        seq, n_prompt = data[i]
        ids[r, :len(seq)] = torch.tensor(seq)
        att[r, :len(seq)] = 1
        lab[r, n_prompt:len(seq)] = torch.tensor(seq[n_prompt:])
    return ids.to(device), att.to(device), lab.to(device)


def answer_loss(model, ids, att, lab):
    """Cross-entropy on answer tokens only. Returns (loss, per-row all-correct flags)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    h, tgt = h[:, :-1], lab[:, 1:]
    mask = tgt != -100
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model.lm_head(h[mask])
    logits = logits.float()
    loss = F.cross_entropy(logits, tgt[mask])
    right = torch.zeros_like(tgt, dtype=torch.bool)
    right[mask] = logits.argmax(-1) == tgt[mask]
    row_ok = (right | ~mask).all(dim=1)
    return loss, row_ok


@torch.no_grad()
def evaluate(model, data, budget, pad_id):
    model.eval()
    tot_loss, n_tok, n_ok = 0.0, 0, 0
    for idx in batches(data, budget):
        ids, att, lab = collate(data, idx, pad_id, "cuda")
        loss, ok = answer_loss(model, ids, att, lab)
        k = int((lab[:, 1:] != -100).sum())
        tot_loss, n_tok, n_ok = tot_loss + loss.item() * k, n_tok + k, n_ok + int(ok.sum())
    model.train()
    return tot_loss / n_tok, n_ok / len(data)


def _fwd_bwd(model, data, idx, pad_id, scale):
    ids, att, lab = collate(data, idx, pad_id, "cuda")
    loss, _ = answer_loss(model, ids, att, lab)
    (loss * scale).backward()
    return loss.item(), int(att.sum())


def train_step(model, data, idx, pad_id):
    """Forward + backward on one batch. If it runs out of GPU memory, throw away the partial
    gradients and redo the batch in 2, 4, 8... smaller pieces (gradients add up to the same
    update), instead of crashing the run."""
    pieces = 1
    while True:
        oom = False
        try:
            size = math.ceil(len(idx) / pieces)
            chunks = [idx[i:i + size] for i in range(0, len(idx), size)]
            loss, n_tok = 0.0, 0
            for c in chunks:
                l, t = _fwd_bwd(model, data, c, pad_id, len(c) / len(idx))
                loss, n_tok = loss + l * len(c) / len(idx), n_tok + t
            return loss, n_tok
        except torch.cuda.OutOfMemoryError:
            oom = True          # handled below, after the error (and the memory it holds) is released
        if oom:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if pieces >= len(idx):
                raise RuntimeError("out of GPU memory even for a single example")
            pieces *= 2
            print(f"   out of memory on a batch of {len(idx)}, redoing it in {pieces} pieces", flush=True)


def probe_budget(model, params, data, pad_id, headroom=0.10):
    """Find the biggest token budget that fits on THIS GPU: run forward + backward on the worst case
    (longest examples, fully padded), add the optimizer's memory, keep `headroom` free."""
    total = torch.cuda.get_device_properties(0).total_memory
    adam = 8 * sum(p.numel() for p in params)            # AdamW keeps 2 fp32 numbers per weight
    longest = sorted(range(len(data)), key=lambda i: -len(data[i][0]))
    L = len(data[longest[0]][0])
    best, b = 0, 8192
    while b <= 400_000:
        rows = max(1, b // L)
        if rows > len(data):
            break
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            ids, att, lab = collate(data, longest[:rows], pad_id, "cuda")
            loss, _ = answer_loss(model, ids, att, lab)
            loss.backward()
            peak = torch.cuda.max_memory_allocated()
            del ids, att, lab, loss
        except torch.cuda.OutOfMemoryError:
            peak = total
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        fits = peak + adam <= (1 - headroom) * total
        print(f"   probe {b:>7,} tokens: peak {peak / 2**30:.1f} GB + optimizer {adam / 2**30:.1f} GB "
              f"-> {'fits' if fits else 'too big'}", flush=True)
        if not fits:
            break
        best = b
        b = int(b * 1.25)
    torch.cuda.reset_peak_memory_stats()
    return best


def save(model, tok, out):
    """Save a bf16 copy (half the size of fp32); the fp32 training weights stay untouched."""
    import copy
    out.mkdir(parents=True, exist_ok=True)
    m = copy.deepcopy(model).to(device="cpu", dtype=torch.bfloat16)
    m.config.use_cache = True
    m.save_pretrained(out)
    del m
    tok.save_pretrained(out)
    # processor / chat template / generation files from the base model, so vLLM loads it like the base
    from huggingface_hub import snapshot_download
    src = Path(snapshot_download(BASE, allow_patterns=["*.json", "*.jinja", "*.txt"]))
    for f in src.iterdir():
        # only small config files: the cached snapshot folder can also hold the BASE weights
        # (*.safetensors); copying those would make vLLM load the base model instead of ours
        if (f.is_file() and f.suffix in (".json", ".jinja", ".txt") and not (out / f.name).exists()
                and not f.name.endswith(".index.json")):
            shutil.copy(f, out / f.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data" / "train" / "clean" / "train.jsonl"))
    ap.add_argument("--val", default=str(ROOT / "data" / "train" / "clean" / "val.jsonl"))
    ap.add_argument("--val2", default="", help="second val file (scored separately; best epoch = mean of both)")
    ap.add_argument("--save-every-epoch", action="store_true",
                    help="save every epoch to OUT/epochN/model (default: only the best to OUT/model)")
    ap.add_argument("--n", type=int, default=0, help="use only N training examples (0 = all)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--budget", type=int, default=0, help="tokens per batch (0 = measure the biggest that fits)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    try:
        from transformers import Qwen3_5ForConditionalGeneration as ModelClass
    except ImportError:
        from transformers import AutoModelForImageTextToText as ModelClass

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"GPU {torch.cuda.get_device_name()} {gpu_gb:.0f} GB")

    tok = AutoTokenizer.from_pretrained(BASE)
    train_ex = [json.loads(l) for l in open(args.train)]
    if args.n:
        random.Random(args.seed).shuffle(train_ex)
        train_ex = train_ex[:args.n]
    val_ex = [json.loads(l) for l in open(args.val)]
    if args.n and args.n < 1000:
        val_ex = val_ex[:300]                         # quick test
    val2_ex = [json.loads(l) for l in open(args.val2)] if args.val2 else []
    if args.n and args.n < 1000:
        val2_ex = val2_ex[:300]
    t0 = time.time()
    train, val, val2 = encode(tok, train_ex), encode(tok, val_ex), encode(tok, val2_ex)
    print(f"encoded {len(train)} train / {len(val)} val / {len(val2)} val2 in {time.time() - t0:.0f}s")

    model = ModelClass.from_pretrained(BASE, dtype=torch.float32).cuda()
    for p in model.model.visual.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.0f}M")
    budget = args.budget or probe_budget(model, params, train, tok.pad_token_id)
    if not budget:
        sys.exit("not even the smallest batch fits on this GPU")
    print(f"token budget per batch: {budget:,} (biggest that fits this GPU with 10% free)")

    rng = random.Random(args.seed)
    steps_per_epoch = len(batches(train, budget, random.Random(0)))
    total = steps_per_epoch * args.epochs
    warm = max(1, int(total * args.warmup))
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    print(f"{steps_per_epoch} steps per epoch, {total} total")

    def score(epoch):
        """Val metrics; the best epoch is picked by `pick` (val acc, or the mean with val2)."""
        r = {"epoch": epoch}
        r["val_loss"], r["val_acc"] = evaluate(model, val, budget, tok.pad_token_id)
        if val2:
            r["val2_loss"], r["val2_acc"] = evaluate(model, val2, budget, tok.pad_token_id)
        r["pick"] = (r["val_acc"] + r["val2_acc"]) / 2 if val2 else r["val_acc"]
        return r

    r = score(0)
    print(f"before training: {r}")
    log = open(out / "log.jsonl", "w")
    log.write(json.dumps(r) + "\n")
    best, step, t_start = -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        tokens, t_ep = 0, time.time()
        for idx in batches(train, budget, rng):
            loss, n_tok = train_step(model, train, idx, tok.pad_token_id)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tokens += n_tok
            if step % 20 == 0 or step == 1:
                tps = tokens / (time.time() - t_ep)
                mem = torch.cuda.max_memory_allocated() / 2**30
                print(f"epoch {epoch} step {step}/{total} loss {loss:.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{tps:,.0f} tok/s peak mem {mem:.1f} GB", flush=True)
                log.write(json.dumps({"step": step, "loss": loss, "tok_s": tps, "mem_gb": mem}) + "\n")
        r = score(epoch)
        print(f"== epoch {epoch}: {r}, {(time.time() - t_ep) / 60:.1f} min", flush=True)
        log.write(json.dumps(r) + "\n")
        log.flush()
        if args.save_every_epoch:
            save(model, tok, out / f"epoch{epoch}" / "model")
            print(f"   saved to {out / f'epoch{epoch}' / 'model'}")
        if r["pick"] > best:
            best = r["pick"]
            if not args.save_every_epoch:
                save(model, tok, out / "model")
                print(f"   saved (best so far) to {out / 'model'}")
            json.dump({**r, "best_epoch": epoch, "n_train": len(train), "epochs": args.epochs, "lr": args.lr,
                       "seed": args.seed, "budget": budget}, open(out / "best.json", "w"), indent=1)
    json.dump({"finished": True, "minutes": round((time.time() - t_start) / 60, 1)}, open(out / "done.json", "w"))
    print(f"done in {(time.time() - t_start) / 60:.1f} min, best pick score {best:.4f}")


if __name__ == "__main__":
    main()
