// Transcription d'un extrait de 35 s au plus avec le moteur sur mesure.
import { EOS, Engine } from "./engine.ts";
import type { EngineOptions } from "./engine.ts";
import { TRIM_BAR, trimTail } from "./guard.ts";
import { MelStream } from "./mel.ts";
import { Tokenizer } from "./tokenizer.ts";
import { Vad } from "./vad.ts";
import type { ChunkResult, TranscribeOptions } from "./types.ts";

export type Mode = "verbatim" | "clean";
export type ChunkTiming = { features: number; encoder: number; decoder: number; tokens: number; align?: number };
export interface ChunkOptions extends TranscribeOptions {
  /** jetons déjà obtenus pour un début de cette phrase : accélère, ne change pas le résultat */
  draft?: number[];
  /** garder un jeton du brouillon presque ex æquo (texte provisoire plus stable) ; 0 : résultat exact */
  margin?: number;
  /** état de mel à prolonger, pour une phrase en cours */
  stream?: MelStream;
  slice?: number;
  onToken?: (text: string) => void;
}
export interface TranscriberResult extends ChunkResult { tokens: number[]; timing: ChunkTiming; accepted: number; capped?: boolean; looped?: boolean }

export class Transcriber {
  engine!: Engine;
  tokenizer!: Tokenizer;
  filters!: Float32Array;
  vad!: Vad;
  encoderFile = "nano8"; decoderDevice = "sur mesure"; encoderError?: string; decoderError?: string;
  private tail: Promise<unknown> = Promise.resolve();

  /** base : dossier des petits fichiers (assets/) ; model : dossier des poids ; get : lecture des poids (cache possible) */
  static async load({ base = "/", model = `${base}models/nano8/`, get = fetch, onProgress, engine = {} }: { base?: string; model?: string; get?: (url: string) => Promise<Response>; onProgress?: (got: number, total: number) => void; engine?: EngineOptions } = {}) {
    const t = new Transcriber();
    const [mel, tok, vad, eng] = await Promise.all([fetch(`${base}assets/mel_filters.bin`).then((r) => r.arrayBuffer()), Tokenizer.load(`${base}assets/tokenizer.json`), Vad.load(`${base}assets/silero_vad.safetensors`), Engine.load(model, onProgress, engine, get)]);
    t.filters = new Float32Array(mel); t.tokenizer = tok; t.vad = vad; t.engine = eng;
    await t.transcribeChunk(new Float32Array(16000)); // premier passage : compilation finale des noyaux par le pilote
    return t;
  }

  /** language nul : place laissée libre, le modèle écrit d'abord la langue entendue (jeton spécial, absent du texte). */
  prompt(language: string | null, mode: string) {
    const id = (s: string) => this.tokenizer.id(s);
    return [13764, id("<|startofcontext|>"), id("<|startoftranscript|>"), id("<|pnc|>"), id(`<|${mode}|>`), ...(language ? [id(`<|${language}|>`)] : [])];
  }

  /** Un seul calcul à la fois, dans l'ordre des demandes. */
  transcribeChunk(audio: Float32Array, opts?: ChunkOptions): Promise<TranscriberResult> {
    const run = this.tail.then(() => this.now(audio, opts));
    this.tail = run.catch(() => {});
    return run;
  }

  private async now(audio: Float32Array, { language = "fr", mode = "verbatim", draft, margin, stream, slice, onToken, timestamps }: ChunkOptions = {}): Promise<TranscriberResult> {
    const t0 = performance.now();
    const { data, frames } = (stream ?? new MelStream(this.filters)).compute(audio);
    const t1 = performance.now();
    let looped = false;
    const r = await this.engine.run(data, frames, this.prompt(language, mode), {
      draft, margin, slice, taps: timestamps, stop: (t) => (looped = trimTail(t)), onTokens: onToken && ((t) => onToken(this.tokenizer.decode(t))),
    });
    if (r.capped) trimTail(r.tokens, TRIM_BAR);
    const tokens = r.tokens.filter((t) => t !== EOS);
    return { text: this.tokenizer.decode(tokens).trim(), tokens, accepted: r.accepted, capped: r.capped, looped, timing: { features: t1 - t0, encoder: performance.now() - t1, decoder: 0, tokens: tokens.length } };
  }
}
