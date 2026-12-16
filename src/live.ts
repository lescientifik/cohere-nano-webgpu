// Dictée en temps réel. Idée reprise d'earshot (et de cohere-transcribe-ui) : la phrase en cours est relue en
// entier à chaque mise à jour. Ce qui change ici : chaque relecture vérifie d'un bloc les jetons de la précédente,
// le spectre n'est calculé que sur l'audio nouveau, rien n'est relu pendant les silences, et la part de temps
// laissée au modèle dépend du mode (discret ou rapide).
import type { ChunkOptions, TranscriberResult } from "./asr.ts";
import { MelStream } from "./mel.ts";
import { VAD_FRAME } from "./vad.ts";
import type { Vad } from "./vad.ts";

export const RATE = 16000;
const FRAME = VAD_FRAME; // 32 ms
export interface Pace {
  /** part maximale du temps passée à relire */ duty: number;
  /** audio nouveau minimal entre deux relectures, en secondes */ every: number;
  /** opérations par soumission à la carte graphique (0 : toutes d'un coup) */ slice: number;
}
/** Discret : peu de relectures, en petits morceaux pour que l'affichage passe entre deux. Rapide : tout, tout de suite. */
export const PACES: Record<"discret" | "rapide", Pace> = { discret: { duty: 0.35, every: 0.3, slice: 60 }, rapide: { duty: 0.9, every: 0.1, slice: 0 } };

export interface Tuning {
  /** silence qui valide la phrase */ pause: number;
  /** silence après lequel la fin de phrase est relue sans attendre */ settle: number;
  /** durée à partir de laquelle une phrase est coupée à un endroit calme */ max: number;
  preroll: number; minSpeech: number;
  /** stabilité du texte provisoire : écart de logit toléré avant de changer un mot déjà affiché */ margin: number;
  /** probabilité de parole pour commencer, et pour continuer, une phrase */ on: number; off: number;
}
export const TUNING: Tuning = { pause: 2.5, settle: 0.18, max: 30, preroll: 0.5, minSpeech: 0.2, margin: 3, on: 0.5, off: 0.3 };

export interface Sentence { start: number; end: number; text: string }
export interface LiveUpdate { finals: Sentence[]; tentative: string; /** durée du dernier calcul */ ms: number; /** audio entendu quand ce texte a été calculé */ heard: number }
export interface Asr { filters: Float32Array; vad: Vad; transcribeChunk(audio: Float32Array, o?: ChunkOptions): Promise<TranscriberResult> }
export interface DictationOptions { mode?: string; /** nul : détection automatique */ language?: string | null; pace?: Pace; tuning?: Partial<Tuning>; onUpdate: (u: LiveUpdate) => void; onLevel?: (rms: number, speech: boolean) => void; onError?: (e: unknown) => void }

/** Phrase en cours : son audio, et ce qui a déjà été lu. */
class Utterance {
  audio = new Float32Array(RATE * 12);
  n = 0; speech = 0; silence = 0;
  /** fin de la dernière trame de parole */ spoke = 0;
  /** audio couvert par la dernière relecture */ read = 0;
  tokens: number[] = []; text = "";
  closed = false; forced = false;
  start: number; continuing: boolean; mel: MelStream;
  constructor(start: number, continuing: boolean, filters: Float32Array) { this.start = start; this.continuing = continuing; this.mel = new MelStream(filters); }
  add(f: Float32Array) {
    if (this.n + f.length > this.audio.length) { const a = new Float32Array(this.audio.length * 2); a.set(this.audio); this.audio = a; }
    this.audio.set(f, this.n); this.n += f.length;
  }
}

const rms = (x: Float32Array) => { let s = 0; for (const v of x) s += v * v; return Math.sqrt(s / x.length); };
const endsSentence = (t: string) => /[.!?…]["'”’»)\]\s]*$/.test(t.trim());
/** Minuscule au premier mot quand la phrase continue celle d'avant (sauf sigle). */
export const decapitalize = (t: string) => t.replace(/^(\P{L}*)(\p{Lu})(?=\p{Ll}|['’])/u, (_, p: string, a: string) => p + a.toLowerCase());

export class Dictation {
  finals: Sentence[] = [];
  pace: Pace; mode: string; language: string | null; t: Tuning;
  /** audio reçu, en échantillons */ total = 0;
  stats = { reads: 0, busyMs: 0, accepted: 0, tokens: 0 };
  private asr: Asr; private o: DictationOptions;
  private carry = new Float32Array(0);
  private preroll: Float32Array[] = [];
  private vad: Vad; private talking = false;
  private cur: Utterance | null = null;
  private queue: Utterance[] = [];
  private busy = false; private nextAt = 0; private ms = 0; private continuing = false;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private idle: (() => void)[] = [];

  constructor(asr: Asr, o: DictationOptions) {
    this.asr = asr; this.vad = asr.vad.fresh(); this.o = o; this.pace = o.pace ?? PACES.discret; this.mode = o.mode ?? "verbatim"; this.language = o.language === undefined ? "fr" : o.language;
    this.t = { ...TUNING, ...o.tuning };
  }

  /** Audio du micro, 16 kHz mono, en morceaux de taille quelconque. */
  push(pcm: Float32Array) {
    const x = new Float32Array(this.carry.length + pcm.length);
    x.set(this.carry); x.set(pcm, this.carry.length);
    let o = 0;
    for (; o + FRAME <= x.length; o += FRAME) this.frame(x.slice(o, o + FRAME));
    this.carry = x.slice(o);
    this.pump();
  }

  private frame(f: Float32Array) {
    const p = this.vad.next(f), speech = p >= (this.talking ? this.t.off : this.t.on);
    this.talking = speech;
    this.total += FRAME;
    this.o.onLevel?.(rms(f), speech);
    const u = this.cur;
    if (!u) {
      this.preroll.push(f);
      if (this.preroll.length > this.t.preroll * RATE / FRAME) this.preroll.shift();
      if (!speech) return;
      const c = this.cur = new Utterance(this.total - this.preroll.length * FRAME, this.continuing, this.asr.filters);
      for (const p of this.preroll) c.add(p);
      this.preroll = []; c.speech = 1; c.spoke = c.n;
      return;
    }
    u.add(f);
    if (speech) { u.speech++; u.silence = 0; u.spoke = u.n; } else u.silence++;
    if (u.silence * FRAME >= this.t.pause * RATE) this.close();
    else if (u.n >= this.t.max * RATE) this.split();
  }

  private close() {
    const u = this.cur;
    this.cur = null;
    if (!u) return;
    if (u.speech * FRAME >= this.t.minSpeech * RATE) { u.closed = true; this.queue.push(u); }
  }

  /** Phrase trop longue : on valide jusqu'au creux le plus calme entre 6 s et 1 s avant la fin. */
  private split() {
    const u = this.cur!, win = RATE / 10;
    let best = Infinity, cut = u.n - 2 * RATE;
    for (let i = u.n - 6 * RATE; i + win <= u.n - RATE; i += 160) { const e = rms(u.audio.subarray(i, i + win)); if (e < best) { best = e; cut = i + win / 2; } }
    cut = Math.floor(cut / FRAME) * FRAME;
    const rest = new Utterance(u.start + cut, false, this.asr.filters);
    rest.add(u.audio.subarray(cut, u.n)); rest.speech = Math.floor(rest.n / FRAME); rest.spoke = Math.max(0, u.spoke - cut);
    u.n = cut; u.closed = u.forced = true; u.mel.reset(); u.read = 0;
    this.queue.push(u); this.cur = rest;
  }

  private async pump() {
    if (this.busy) return;
    this.busy = true;
    clearTimeout(this.timer);
    try {
      for (;;) {
        const done = this.queue.shift();
        if (done) { await this.read(done); this.commit(done); continue; }
        const u = this.cur;
        if (!u || u.speech * FRAME < this.t.minSpeech * RATE || u.read >= u.spoke) break; // rien de nouveau n'a été dit
        const settled = u.silence * FRAME >= this.t.settle * RATE; // fin probable : lire tout de suite
        const wait = this.nextAt - performance.now();
        if (!settled && (u.n - u.read < this.pace.every * RATE || wait > 0)) { if (wait > 0) this.timer = setTimeout(() => this.pump(), wait); break; }
        await this.read(u);
        this.emit();
      }
    } catch (e) { this.o.onError?.(e); } finally { this.busy = false; }
    if (!this.queue.length && !this.cur) for (const f of this.idle.splice(0)) f();
  }

  private async read(u: Utterance) {
    const n = u.n, t0 = performance.now();
    const r = await this.asr.transcribeChunk(u.audio.slice(0, n), { mode: this.mode, language: this.language, draft: u.tokens, margin: u.closed ? 0 : this.t.margin, stream: u.mel, slice: this.pace.slice });
    this.ms = performance.now() - t0;
    this.stats.reads++; this.stats.busyMs += this.ms; this.stats.accepted += r.accepted; this.stats.tokens += r.tokens.length;
    this.nextAt = performance.now() + (this.ms * (1 - this.pace.duty)) / this.pace.duty;
    u.read = Math.max(u.read, n); u.tokens = r.tokens; u.text = u.continuing ? decapitalize(r.text) : r.text;
  }

  private commit(u: Utterance) {
    const start = u.start / RATE;
    if (u.text) {
      this.finals.push({ start, end: start + u.n / RATE, text: u.text });
      const next = u.forced && !endsSentence(u.text);
      this.continuing = next;
      if (u.forced && this.cur) this.cur.continuing = next;
    }
    this.emit();
  }

  private emit() {
    this.o.onUpdate({ finals: this.finals, tentative: [...this.queue, ...(this.cur ? [this.cur] : [])].map((u) => u.text).filter(Boolean).join(" "), ms: this.ms, heard: this.total / RATE });
  }

  /** Fin de la dictée : valide ce qui reste et rend le texte. */
  async stop(): Promise<Sentence[]> {
    this.close(); this.preroll = [];
    const end = new Promise<void>((ok) => this.idle.push(ok));
    this.pump();
    if (!this.busy && !this.queue.length) for (const f of this.idle.splice(0)) f();
    await end;
    return this.finals;
  }
}
