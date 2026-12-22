import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { AutoTokenizer, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
import { Router, OTHER } from "./router.js";

const REPO = "rasheq/qwen3.5-router-0.8b";
const params = new URLSearchParams(location.search);
// ?local=1 loads the model files from this page's own folder (for testing before upload).
const BASE = params.get("local") ? "./model/" : `https://huggingface.co/${REPO}/resolve/main/onnx/`;
const CACHE = "qwen3.5-router-v1";
const FILES = [
  ["embed_tokens_q4.onnx", "embed_tokens_q4.onnx_data"],
  ["decoder_model_merged_q4.onnx", "decoder_model_merged_q4.onnx_data"],
];

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
if (self.crossOriginIsolated) ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
env.allowLocalModels = false;

const PRESETS = {
  "Online store": {
    routes: [
      ["track_order", "Find out where an order is and when it will arrive."],
      ["return_item", "Send back an item for a refund or exchange."],
      ["cancel_order", "Cancel an order that has not shipped yet."],
      ["change_delivery_address", "Change where an order will be delivered."],
      ["product_question", "Questions about a product: size, material, stock, how it works."],
      ["apply_discount_code", "Use a promo or discount code on an order."],
    ],
    turns: [
      ["user", "I want to send back the running shoes I got last week, they're too small."],
      ["assistant", "Sorry about that! What's the order number?"],
      ["user", "It's 48213."],
    ],
  },
  "Home assistant": {
    routes: [
      ["set_timer", "Start, change or stop a timer or alarm."],
      ["weather_forecast", "Weather now or for the coming days."],
      ["play_music", "Play songs, artists, playlists or radio."],
      ["shopping_list", "Add, remove or read items on the shopping list."],
      ["translate_text", "Translate a word or sentence into another language."],
      ["unit_conversion", "Convert between units like cups, grams, miles or degrees."],
    ],
    turns: [["user", "How many cups is 500 ml of milk?"]],
  },
  "Bank app": {
    routes: [
      ["check_balance", "See the balance of an account."],
      ["send_money", "Transfer money to another account or person."],
      ["report_lost_card", "Block a card that is lost or stolen and order a new one."],
      ["dispute_charge", "Question a payment on a statement that looks wrong."],
      ["update_contact_details", "Change phone number, email or home address."],
    ],
    turns: [["user", "Can you recommend a good pizza place near me?"]],
  },
};

const $ = (id) => document.getElementById(id);
const routesEl = $("routes"), turnsEl = $("turns");
let router = null;

function clearResult() {
  routesEl.classList.remove("decided");
  routesEl.querySelectorAll(".picked").forEach((r) => r.classList.remove("picked"));
  $("result").hidden = true;
  $("error").hidden = true;
}

function routeRow(name = "", desc = "", fixed = false) {
  const row = document.createElement("div");
  row.className = "route" + (fixed ? " fixed" : "");
  row.dataset.name = name;
  row.innerHTML = `<span class="lamp" aria-hidden="true"></span>
    <input class="name" aria-label="Route name" placeholder="route_name" spellcheck="false">
    <input class="desc" aria-label="Route description" placeholder="What this route is for">
    <button class="x" type="button" aria-label="Remove route">×</button>`;
  const [n, d] = row.querySelectorAll("input");
  n.value = name; d.value = desc;
  if (fixed) { n.readOnly = d.readOnly = true; row.querySelector(".x").style.visibility = "hidden"; }
  row.querySelector(".x").onclick = () => { row.remove(); clearResult(); };
  row.addEventListener("input", clearResult);
  return row;
}

function turnRow(role = "user", text = "") {
  const row = document.createElement("div");
  row.className = "turn";
  row.innerHTML = `<select aria-label="Who is speaking"><option value="user">user</option><option value="assistant">assistant</option></select>
    <textarea rows="1" aria-label="Message"></textarea>
    <button class="x" type="button" aria-label="Remove turn">×</button>`;
  row.querySelector("select").value = role;
  const ta = row.querySelector("textarea");
  ta.value = text;
  const grow = () => { ta.style.height = "auto"; ta.style.height = `${ta.scrollHeight + 2}px`; };
  ta.addEventListener("input", grow);
  requestAnimationFrame(grow);
  row.querySelector(".x").onclick = () => { row.remove(); clearResult(); };
  row.addEventListener("input", clearResult);
  return row;
}

function fill(preset) {
  routesEl.replaceChildren(...preset.routes.map(([n, d]) => routeRow(n, d)), routeRow(OTHER.name, OTHER.description, true));
  turnsEl.replaceChildren(...preset.turns.map(([r, t]) => turnRow(r, t)));
  turnsEl.querySelectorAll("textarea").forEach((ta) => ta.dispatchEvent(new Event("input")));
  clearResult();
}

for (const [label, preset] of Object.entries(PRESETS)) {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = label;
  b.onclick = () => fill(preset);   // fills the boxes only; the model runs when you press "Pick route"
  $("presets").append(b);
}
$("add-route").onclick = () => { routesEl.insertBefore(routeRow(), routesEl.lastElementChild); clearResult(); };
$("add-turn").onclick = () => { turnsEl.append(turnRow(turnsEl.lastElementChild?.querySelector("select").value === "user" ? "assistant" : "user")); clearResult(); };
fill(PRESETS["Online store"]);

function readInputs() {
  const routes = [], seen = new Set();
  for (const row of routesEl.querySelectorAll(".route:not(.fixed)")) {
    const [n, d] = [...row.querySelectorAll("input")].map((i) => i.value.trim());
    if (!n && !d) continue;
    if (!/^[A-Za-z0-9_\-.]+$/.test(n)) throw new Error(`Route name "${n}" can only use letters, numbers and _ - .`);
    if (n === "other") throw new Error('"other" is added automatically, remove it from your list.');
    if (seen.has(n)) throw new Error(`Route "${n}" is listed twice.`);
    if (!d) throw new Error(`Add a description for "${n}".`);
    seen.add(n); routes.push({ name: n, description: d });
  }
  if (!routes.length) throw new Error("Add at least one route.");
  const conversation = [...turnsEl.querySelectorAll(".turn")]
    .map((r) => ({ role: r.querySelector("select").value, text: r.querySelector("textarea").value.trim().replace(/\s+/g, " ") }))
    .filter((t) => t.text);
  if (!conversation.length || conversation.at(-1).role !== "user") throw new Error("The conversation must end with a user turn.");
  return { routes, conversation };
}

const paint = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
function setStatus(text) { $("status").textContent = text; }

async function download(url, onBytes) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* no Cache API (private mode): download every time */ }
  const hit = cache && await cache.match(url);
  if (hit) { const b = new Uint8Array(await hit.arrayBuffer()); onBytes(b.length); return b; }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed (${res.status}): ${url.split("/").pop()}`);
  const reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length; onBytes(value.length);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  if (cache) { try { await cache.put(url, new Response(buf)); } catch { /* cache full: fine */ } }
  return buf;
}

async function loadModel() {
  const sizes = await Promise.all(FILES.flat().map(async (f) => {
    try { return +(await fetch(BASE + f, { method: "HEAD" })).headers.get("content-length") || 0; } catch { return 0; }
  }));
  const total = sizes.reduce((a, b) => a + b, 0) || 650e6;
  let got = 0;
  $("bar").hidden = false;
  const onBytes = (n) => {
    got += n;
    $("bar").firstElementChild.style.width = `${Math.min(100, (100 * got) / total)}%`;
    setStatus(`Loading the model: ${Math.round(got / 1e6)} of ${Math.round(total / 1e6)} MB`);
  };
  const tokenizer = await AutoTokenizer.from_pretrained(REPO);
  const bytes = [];
  for (const f of FILES.flat()) bytes.push(await download(BASE + f, onBytes));
  setStatus("Starting the model");
  await paint();
  const eps = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
  let lastErr;
  for (const ep of eps) {
    try {
      const make = (i) => ort.InferenceSession.create(bytes[2 * i], {
        executionProviders: [ep], externalData: [{ path: FILES[i][1], data: bytes[2 * i + 1] }] });
      const emb = await make(0), dec = await make(1);
      $("bar").hidden = true;
      return { router: new Router(ort, emb, dec, tokenizer), ep };
    } catch (e) { lastErr = e; console.warn(`${ep} failed, trying the next engine`, e); }
  }
  throw lastErr;
}

let engine = "";
$("run").onclick = async () => {
  clearResult();
  let input;
  try { input = readInputs(); } catch (e) { $("error").textContent = e.message; $("error").hidden = false; return; }
  $("run").disabled = true; $("spin").hidden = false;
  try {
    await paint();
    if (!router) ({ router, ep: engine } = await loadModel());
    const t0 = performance.now();
    const { route, promptTokens } = await router.route(input.routes, input.conversation, async (s) => { setStatus(s); await paint(); });
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    $("answer").textContent = JSON.stringify({ route }).replace(":", ": ");
    $("meta").textContent = `Took ${secs} s for a ${promptTokens}-token prompt, running on ${engine === "webgpu" ? "your GPU (WebGPU)" : "your CPU (WebAssembly)"}.`;
    $("result").hidden = false;
    routesEl.classList.add("decided");
    for (const row of routesEl.querySelectorAll(".route")) {
      if (row.querySelector("input.name").value.trim() === route) row.classList.add("picked");
    }
    setStatus("");
  } catch (e) {
    console.error(e);
    $("error").textContent = `Something went wrong: ${e.message || e}. Try reloading the page; if it keeps failing, your device may not have enough memory for the model.`;
    $("error").hidden = false;
    setStatus("");
  } finally {
    $("run").disabled = false; $("spin").hidden = true;
  }
};
