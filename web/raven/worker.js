// PocketTTS-RAVEN browser worker (rtchat): owns the WASM engine + MEMFS models,
// synthesizes whole lines (streamed chunks to the page, which assembles a wav).
// Based on pocket-tts-raven's examples/minimal, plus on-demand voice cloning:
// a reference clip (voiceBytes) is written to MEMFS, the encoder is fetched and
// loaded once (ptt_load_encoder), and the engine encodes/caches the voice itself.
// Messages: {type:'synth', id, text, voice, voiceBytes} / {type:'stop', id}
//           <- {type:'progress'|'chunk'|'done'|'error', id?, ...}
import createPocketTTS from "./vendor/pocket_tts_wasm.mjs";
import { Tokenizer } from "./tokenizer.js";

const BASE = new URL(".", import.meta.url).href; // -> /raven/
const post = (type, payload = {}, transfer = []) =>
  self.postMessage({ type, ...payload }, transfer);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const M = await createPocketTTS();
M.FS.mkdir("/models"); M.FS.mkdir("/voices"); M.FS.mkdir("/voices/.cache");

// models into the module's virtual filesystem (encoder fetched lazily for cloning)
for (const f of ["flow_lm_main_delta_attn_flow_int8.onnx",
                 "mimi_decoder_delta_int8.onnx", "text_conditioner.onnx",
                 "bos_before_voice.npy"]) {
  post("progress", { label: `downloading ${f}` });
  M.FS.writeFile(`/models/${f}`,
    new Uint8Array(await (await fetch(`${BASE}models/${f}`)).arrayBuffer()));
}

// tokenization is delegated to JS (the engine calls self.__pkttsTokenize)
const vocab = await (await fetch(`${BASE}models/spm_vocab.json`)).json();
const tok = new Tokenizer(vocab);
self.__pkttsTokenize = (t) => tok.encode(t);

const qs = new URLSearchParams(self.location.search);
const POOL = Math.max(1, Math.min(16, parseInt(qs.get("pool") || "4", 10) || 4));
const SPIN = qs.get("spin") === "0" ? 0 : 1;
M.cwrap("ptt_configure_pool", null, ["number", "number"])(POOL, SPIN);
const h = M.cwrap("ptt_create_ex", "number",
  ["string", "string", "string", "string", "number", "number", "number", "number"])(
  "/models", "/voices", "/models/tokenizer.model", "int8", 0.7, 1, POOL, 2 /* defer encoder */);
if (!h) throw new Error("engine init failed");

const loadEncoder = M.cwrap("ptt_load_encoder", "number", ["number"]);
const streamStart = M.cwrap("ptt_stream_start", "number", ["number", "string", "string"]);
const streamPoll = M.cwrap("ptt_stream_poll", "number", ["number", "number", "number"]);
const streamStop = M.cwrap("ptt_stream_stop", null, ["number"]);
const streamEnd = M.cwrap("ptt_stream_end", null, ["number"]);

let encoderReady = false;
async function ensureEncoder() {
  if (encoderReady) return;
  post("progress", { label: "fetching voice encoder (one-time, ~38 MB)" });
  M.FS.writeFile("/models/mimi_encoder.onnx",
    new Uint8Array(await (await fetch(`${BASE}models/mimi_encoder.onnx`)).arrayBuffer()));
  if (loadEncoder(h) !== 0) throw new Error("ptt_load_encoder failed");
  encoderReady = true;
}

const fsExists = (p) => { try { M.FS.stat(p); return true; } catch { return false; } };

async function runJob(job) {
  const { id, text, voice, voiceBytes } = job;
  let voiceFile;
  if (voiceBytes) {
    // byte length in the name: re-importing a changed clip under the same stem
    // must not hit the engine's stale .emb cache.
    const stem = String(voice || "voice").replace(/[^A-Za-z0-9_-]/g, "-") || "voice";
    voiceFile = `${stem}-${voiceBytes.byteLength}.wav`;
    if (!fsExists(`/voices/${voiceFile}`)) {
      await ensureEncoder();
      M.FS.writeFile(`/voices/${voiceFile}`, new Uint8Array(voiceBytes));
    }
  } else {
    voiceFile = String(voice || "");
  }
  const s = streamStart(h, text, voiceFile);
  if (!s) throw new Error("ptt_stream_start failed");
  current = { id, ctx: s };
  const pp = M._malloc(8);
  try {
    for (;;) {
      const r = streamPoll(s, pp, pp + 4); // NEVER use blocking read here
      if (r === 0) break;
      if (r === -1) { await sleep(2); continue; }
      const ptr = M.HEAPU32[pp >> 2], n = M.HEAPU32[(pp + 4) >> 2];
      const chunk = M.HEAPF32.slice(ptr >> 2, (ptr >> 2) + n);
      M._free(ptr);
      post("chunk", { id, samples: chunk.buffer }, [chunk.buffer]);
    }
  } finally {
    streamEnd(s); M._free(pp);
    if (current && current.id === id) current = null;
  }
  post("done", { id });
}

const queue = [];
let busy = false, current = null;
async function pump() {
  if (busy || !queue.length) return;
  busy = true;
  const job = queue.shift();
  try { await runJob(job); }
  catch (e) { post("error", { id: job.id, message: String(e?.message || e) }); }
  busy = false; pump();
}

self.onmessage = (e) => {
  const d = e.data || {};
  if (d.type === "synth") { queue.push(d); pump(); }
  else if (d.type === "stop") {
    for (let i = queue.length - 1; i >= 0; i--) if (queue[i].id === d.id) queue.splice(i, 1);
    if (current && current.id === d.id) streamStop(current.ctx);
  }
};
post("ready");
