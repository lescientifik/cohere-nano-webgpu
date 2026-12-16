// Fil de calcul : modèle, détection de parole et dictée. La page n'y envoie que l'audio et les réglages.
import { Transcriber } from "./asr.ts";
import { Dictation, PACES } from "./live.ts";
import type { LiveUpdate } from "./live.ts";

export type Pace = keyof typeof PACES;
export type ToWorker =
  | { type: "load"; base?: string; model?: string; cache?: string }
  | { type: "start"; audio: MessagePort; mode: string; pace: Pace; language?: string | null }
  | { type: "set"; pace?: Pace; mode?: string; language?: string | null }
  | { type: "stop" };
export type FromWorker =
  | { type: "progress"; got: number; total: number }
  | { type: "ready"; ms: number }
  | ({ type: "text" } & LiveUpdate)
  | { type: "level"; rms: number; speech: boolean }
  | { type: "stopped" }
  | { type: "error"; message: string; fatal: boolean };

const post = (m: FromWorker) => postMessage(m);
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
let asr: Transcriber | undefined, session: Dictation | undefined, port: MessagePort | undefined;

/** Poids gardés dans le cache du navigateur : téléchargés une seule fois. */
async function cached(name: string, url: string): Promise<Response> {
  const store = await caches.open(name), hit = await store.match(url);
  if (hit) return hit;
  const res = await fetch(url);
  if (res.ok) void store.put(url, res.clone()).catch(() => {}); // plein ou refusé : on continue sans
  return res;
}

async function load({ base, model, cache }: { base?: string; model?: string; cache?: string } = {}) {
  const t0 = performance.now();
  asr = await Transcriber.load({ base, model, get: cache ? (url) => cached(cache, url) : fetch, onProgress: (got, total) => post({ type: "progress", got, total }) });
  asr.engine.device.lost.then((i) => { if (i.reason !== "destroyed") post({ type: "error", message: `la carte graphique s'est interrompue (${i.message})`, fatal: true }); });
  post({ type: "ready", ms: performance.now() - t0 });
}

async function stop() {
  if (!session || !asr) return;
  port?.close();
  const s = session;
  try { await s.stop(); } finally { asr.engine.keepAwake(false); session = undefined; post({ type: "stopped" }); }
}

self.onmessage = async ({ data }: MessageEvent<ToWorker>) => {
  try {
    if (data.type === "load") await load(data);
    else if (data.type === "start" && asr) {
      let frames = 0, peak = 0;
      const s = session = new Dictation(asr, {
        mode: data.mode, pace: PACES[data.pace], language: data.language,
        onUpdate: (u) => post({ type: "text", ...u }),
        onLevel: (rms, speech) => { peak = Math.max(peak, rms); if (++frames % 2 === 0) { post({ type: "level", rms: peak, speech }); peak = 0; } },
        onError: (e) => post({ type: "error", message: message(e), fatal: false }),
      });
      asr.engine.keepAwake(true);
      port = data.audio;
      port.onmessage = (e: MessageEvent<Float32Array>) => s.push(e.data);
    } else if (data.type === "set" && session) {
      if (data.pace) session.pace = PACES[data.pace];
      if (data.mode) session.mode = data.mode;
      if (data.language !== undefined) session.language = data.language;
    } else if (data.type === "stop") await stop();
  } catch (e) { post({ type: "error", message: message(e), fatal: data.type === "load" }); }
};
