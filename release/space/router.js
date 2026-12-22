// Runs qwen3.5-router-0.8b (4-bit ONNX) in the browser and picks one route.
// The answer is forced to be {"route": "<a listed name>"}, like the benchmark (vLLM choice decoding).

export const SYSTEM =
  "You are a router. Read the routes and the whole conversation, then pick the one route " +
  "for what the user wants now. If the user is still in the middle of a task (answering a " +
  "question, confirming, or saying thanks), keep that task's route. If no route fits, pick other. " +
  'Reply with JSON only, like {"route": "name"}.';

export const OTHER = { name: "other", description: "Nothing above fits the user's message." };

// Same text as the Python chat template with enable_thinking=False.
export function promptText(routes, conversation) {
  const lines = ["Routes:", ...routes.map((r) => `- ${r.name}: ${r.description}`), "", "Conversation:",
    ...conversation.map((t) => `${t.role}: ${t.text}`)];
  return `<|im_start|>system\n${SYSTEM}<|im_end|>\n<|im_start|>user\n${lines.join("\n")}<|im_end|>\n` +
    "<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

const CHUNK = 64; // prompt tokens per forward pass: keeps the logits output small (64 x 248k floats)

export class Router {
  constructor(ort, emb, dec, tokenizer) {
    Object.assign(this, { ort, emb, dec, tokenizer });
    this.pastInputs = dec.inputNames.filter((n) => n.startsWith("past_"));
  }

  encode(text) {
    return Array.from(this.tokenizer.encode(text, { add_special_tokens: false }));
  }

  emptyPast() {
    const { ort } = this, past = {};
    for (const n of this.pastInputs) {
      if (n.startsWith("past_conv")) past[n] = new ort.Tensor("float32", new Float32Array(6144 * 4), [1, 6144, 4]);
      else if (n.startsWith("past_recurrent")) past[n] = new ort.Tensor("float32", new Float32Array(16 * 128 * 128), [1, 16, 128, 128]);
      else past[n] = new ort.Tensor("float32", new Float32Array(0), [1, 2, 0, 256]);
    }
    return past;
  }

  // Run ids (positions start..start+n-1); returns the logits of the last position and the new cache.
  async step(ids, past, start) {
    const { ort } = this, n = ids.length;
    const { inputs_embeds } = await this.emb.run({
      input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, n]) });
    const pos = new BigInt64Array(3 * n);
    for (let k = 0; k < 3; k++) for (let i = 0; i < n; i++) pos[k * n + i] = BigInt(start + i);
    const out = await this.dec.run({
      inputs_embeds,
      attention_mask: new ort.Tensor("int64", new BigInt64Array(start + n).fill(1n), [1, start + n]),
      position_ids: new ort.Tensor("int64", pos, [3, 1, n]),
      ...past,
    });
    const V = out.logits.dims[2];
    const last = out.logits.data.slice((n - 1) * V, n * V);
    const next = {};
    for (const [name, t] of Object.entries(out)) {
      if (name === "logits") continue;
      next[name.replace("present_", "past_").replace("present.", "past_key_values.")] = t;
    }
    for (const t of Object.values(past)) t.dispose?.();
    out.logits.dispose?.();
    inputs_embeds.dispose?.();
    return { logits: last, past: next };
  }

  // routes: [{name, description}] WITHOUT other (added here); conversation: [{role, text}]
  async route(routes, conversation, onStage = () => {}) {
    const all = [...routes, OTHER];
    const ids = this.encode(promptText(all, conversation));
    const choices = new Map(all.map((r) => [r.name, this.encode(`{"route": ${JSON.stringify(r.name)}}`)]));
    let past = this.emptyPast(), logits;
    for (let s = 0; s < ids.length; s += CHUNK) {
      await onStage(`Reading the prompt (${Math.min(s + CHUNK, ids.length)} of ${ids.length} tokens)`);
      ({ logits, past } = await this.step(ids.slice(s, s + CHUNK), past, s));
    }
    await onStage("Choosing a route");
    let pos = ids.length, k = 0, alive = choices;
    for (;;) {
      const nextTokens = new Set([...alive.values()].map((c) => c[k]));
      let best = -1, bestScore = -Infinity;
      for (const t of nextTokens) if (logits[t] > bestScore) { bestScore = logits[t]; best = t; }
      alive = new Map([...alive].filter(([, c]) => c[k] === best));
      k += 1;
      if (alive.size === 1 && [...alive.values()][0].length === k) break;
      ({ logits, past } = await this.step([best], past, pos));
      pos += 1;
    }
    for (const t of Object.values(past)) t.dispose?.();
    return { route: [...alive.keys()][0], promptTokens: ids.length };
  }
}
