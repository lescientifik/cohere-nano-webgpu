// Moteur WebGPU de Cohere Transcribe 2 Nano : encodeur et décodeur écrits à la main, sans ONNX Runtime.
// Tout est planifié au chargement (tampons, noyaux, liaisons). Une transcription est une seule soumission :
// encodeur, vérification du brouillon, premiers jetons ; le processeur ne fait qu'attendre le résultat.
import { DFT, PMAX, SG, SMAX, advance, argmax, attn, attn1, attnMix, attnScore, attnWide, bands, center, collapse, conv2, dft, dwconv, embed, emphasis, gemm, gemm16, gemmWide, heads, heads8, norm, norm16, norm8, norm8Wide, pick, quant, quantWide, quant16, spread } from "./shaders.ts";
import type { GemmSpec } from "./shaders.ts";

const LAYERS = 24, DEC_LAYERS = 4, EPS = 2.44140625e-10, VOCAB = 16384;
const MEL_MAX = 3600;
/** Premières convolutions par tranches de CUT trames d'encodeur (6 s), logits par blocs de ROWS jetons : la mémoire de travail ne dépend plus de l'extrait le plus long. */
const CUT = 75, ROWS = 64;
export const EOS = 3;

type Dims = [number, number, number?];
/** Une opération : noyau, liaisons, et sa taille selon les longueurs de l'entrée. */
interface Op { pipe: GPUComputePipeline; bind: GPUBindGroup; /** variante pour les extraits courts (S <= shortS) */ short?: Op; size: (n: Lengths) => Dims; name: string }
/** T0 trames de mel, T1..T3 après chaque convolution (T3 = trames d'encodeur), n jetons traités d'un coup. */
interface Lengths { T0: number; T1: number; T2: number; S: number; n: number }
interface Index { size: number; tensors: Record<string, { offset: number; size: number }> }

export interface EngineOptions { /** trames d'encodeur par tranche des premières convolutions ; 450 : tout d'un coup */ cut?: number; /** lignes de logits gardées ; PMAX : toutes (bancs d'essai) */ rows?: number; rEnc?: number; rDec?: number; /** encodeur en entiers (DP4A) */ int8?: boolean; /** partage des sommes : encodeur, vérification, jeton seul */ split?: Record<string, number>; shortS?: number; splitVerify?: number; splitStep?: number; attnStep?: number;
  /** noyaux du Mali (gemmWide) : lignes par tuile, sous-groupes par groupe et colonnes par voie, par famille (« enc.gate », « step.emb »…) ; « * » pour les autres. Nul sur PC */
  wide?: Record<string, [number, number, number?]> | null;
  /** décodeur en entiers de 16 bits (gemm16) ; demande wide */ dec16?: boolean;
  /** filtres mel [128][257] : spectre calculé sur la puce à partir de l'audio (liste front) */ filters?: Float32Array | null;
  /** tête de brouillon (tools/draft_head.py) : lignes de la première passe du décodeur, puis des suivantes ; demande dec16 */ draft?: [number, number, number?] | null }
/** Réglages du Mali-G715 (Pixel 8a), mesurés par bench/android.mjs noyau et profile. */
export const MALI = { wide: { enc: [3, 2], "enc.gate": [4, 2, 2], "enc.down": [4, 1, 3], "enc.qkv": [5, 2, 3], "enc.o": [4, 1, 3], "enc.pw2": [4, 1, 3], "enc.pwa": [3, 4], "enc.score": [4, 1], "enc.mix": [7, 8], "enc.emb": [4, 1, 3], verify: [2, 4], "verify.gate": [3, 4], "verify.attn": [2, 1], "verify.qkv": [3, 4, 2], "verify.emb": [3, 4, 2] }, dec16: true, draft: [18, 12, 4] } satisfies EngineOptions;
export interface DecodeResult { tokens: number[]; /** jetons du brouillon acceptés */ accepted: number; capped: boolean }
export interface RunOptions {
  /** jetons devinés (transcription précédente de la même phrase) : vérifiés d'un bloc, jamais crus sur parole */
  draft?: number[];
  /** écart de logit sous lequel un jeton du brouillon est gardé ; 0 (défaut) : exactement le choix du modèle */
  margin?: number;
  /** garder les états lus par l'horodatage (sorties des blocs 8 et 18) */
  taps?: boolean;
  /** pause entre morceaux, pour laisser passer l'affichage : nombre d'opérations par soumission */
  slice?: number;
  onTokens?: (tokens: number[]) => void;
  /** arrêter ce décodage (jetons obtenus) -> vrai pour arrêter */
  stop?: (tokens: number[]) => boolean;
}

export class Engine {
  device: GPUDevice;
  W = new Map<string, GPUBuffer>();
  enc: Op[] = [];
  verify: Op[] = [];
  step: Op[] = [];
  accept!: Op;
  /** tête de brouillon, puis après chaque passe : ce qui est gardé et la passe suivante (option draft) */
  guess: Op[] = [];
  /** audio -> mel (option filters) */
  front: Op[] = [];
  audio: GPUBuffer | null = null;
  advance: Op[] = [];
  /** indices dans enc après lesquels copier x vers les états d'horodatage */
  tapAt: number[] = [];
  /** formes de longueurs découpées, [variable, début, plafond] : tools/plan.mjs les reconnaît */
  spans: [keyof Lengths, number, number][] = [];
  B!: Record<"mel" | "st" | "dst" | "x" | "toks" | "pred" | "ts" | "wb", GPUBuffer> & { /** choix de la tête de brouillon, trame par trame */ best?: GPUBuffer };
  staging: GPUBuffer[] = [];
  /** taille des lots de jetons */
  batch = 8;
  /** jetons décodés d'avance après la vérification d'un brouillon, puis taille des lots suivants */
  after = 2; next = 4;
  opt: Required<EngineOptions>;
  private modules = new Map<string, Promise<GPUComputePipeline>>();
  private pending: Promise<void>[] = [];

  private constructor(device: GPUDevice, opt: EngineOptions) {
    this.device = device;
    this.opt = { cut: opt.cut ?? CUT, rows: opt.rows ?? ROWS, rEnc: opt.rEnc ?? 6, split: opt.split ?? { down: 4, pwa: 2, pw2: 3, o: 3, qkv: 2 }, shortS: opt.shortS ?? 50, splitVerify: opt.splitVerify ?? 1, splitStep: opt.splitStep ?? 8, attnStep: opt.attnStep ?? 4, rDec: opt.rDec ?? 4, int8: opt.int8 ?? true, wide: opt.wide ?? null, dec16: opt.dec16 ?? false, draft: opt.draft ?? null, filters: opt.filters ?? null };
  }

  /** Charge models/nano8 au fil de l'eau : jamais plus de quelques Mo en mémoire ordinaire. */
  static async load(dir: string, onProgress?: (got: number, total: number) => void, opt: EngineOptions = {}, get: (url: string) => Promise<Response> = fetch): Promise<Engine> {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("WebGPU indisponible dans ce navigateur");
    const need = ["shader-f16", "subgroups", "subgroup-size-control"] as GPUFeatureName[];
    const missing = need.filter((f) => !adapter.features.has(f));
    if (missing.length) throw new Error(`cette carte graphique ne gère pas : ${missing.join(", ")}`);
    const L = adapter.limits;
    const device = await adapter.requestDevice({
      requiredFeatures: [...need, ...(adapter.features.has("timestamp-query") ? ["timestamp-query" as const] : [])],
      requiredLimits: { maxBufferSize: Math.min(L.maxBufferSize, 1 << 28), maxStorageBufferBindingSize: Math.min(L.maxStorageBufferBindingSize, 1 << 28) },
    });
    device.onuncapturederror = (e) => console.error("WebGPU :", e.error.message);
    if (opt.wide) throw new Error("noyaux du Mali : poids à ranger par l'appli Android (tools/plan.mjs)");
    const g = new Engine(device, opt);
    const index = (await (await get(`${dir}model.json`)).json()) as Index;
    const res = await get(`${dir}model.bin`);
    if (!res.ok || !res.body) throw new Error(`poids introuvables (${res.status})`);
    const items = Object.entries(index.tensors).sort((a, b) => a[1].offset - b[1].offset);
    for (const [name, t] of items) g.W.set(name, device.createBuffer({ size: Math.ceil(t.size / 16) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
    const built = g.build();
    built.catch(() => {}); // l'erreur est rendue par l'attente finale
    const reader = res.body!.getReader();
    let at = 0, i = 0, rest = new Uint8Array(0);
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      // les écritures sont alignées sur 4 octets : le reliquat attend le morceau suivant
      let chunk: Uint8Array = value;
      if (rest.length) { chunk = new Uint8Array(rest.length + value.length); chunk.set(rest); chunk.set(value, rest.length); }
      const whole = chunk.length & ~3, end = at + whole;
      while (i < items.length) {
        const [name, t] = items[i], a = Math.max(at, t.offset), b = Math.min(end, t.offset + t.size);
        if (b > a) device.queue.writeBuffer(g.W.get(name)!, a - t.offset, chunk.slice(a - at, b - at));
        if (t.offset + t.size > end) break;
        i++;
      }
      at = end; rest = chunk.slice(whole);
      onProgress?.(at, index.size);
    }
    if (i < items.length) throw new Error("modèle incomplet : relancer l'export (tools/export.py)");
    await built;
    return g;
  }

  private buf(size: number, extra = 0) {
    return this.device.createBuffer({ size: Math.ceil(size / 16) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extra });
  }

  /** Prépare une opération ; bufs suit les numéros de liaison (trous permis), at les décale (octets, multiples de 256). Les noyaux se compilent en parallèle. */
  private op(name: string, code: string, bufs: Record<number, GPUBuffer | undefined>, size: Op["size"], at: Record<number, number> = {}): Op {
    let pipe = this.modules.get(code);
    if (!pipe) this.modules.set(code, pipe = this.device.createComputePipelineAsync({ layout: "auto", compute: { module: this.device.createShaderModule({ code, label: name }), entryPoint: "main" } }));
    const op = { name, size } as Op;
    this.pending.push(pipe.then((p) => {
      op.pipe = p;
      op.bind = this.device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: Object.entries(bufs).map(([i, buffer]) => ({ binding: +i, resource: { buffer: buffer!, ...(at[+i] ? { offset: at[+i] } : {}) } })) });
    }));
    return op;
  }

  private async build() {
    const w = (n: string) => { const b = this.W.get(n); if (!b) throw new Error(`poids ${n} absent`); return b; };
    const f16 = 2, f32 = 4, rows = (n: number) => Math.ceil((n + 8) / 8) * 8; // les tuiles débordent de R-1 lignes au plus
    const B: Engine["B"] = this.B = {
      mel: this.buf(MEL_MAX * 128 * f32), st: this.buf(32), dst: this.buf(48), x: this.buf(rows(SMAX) * 768 * f32),
      toks: this.buf(PMAX * 4 + (this.opt.draft ? 256 : 0)), pred: this.buf(PMAX * 4 + (this.opt.draft ? 256 : 64)), ts: this.buf(SMAX * 768 * f32), wb: this.buf(SMAX * 768 * f32),
    };
    const big = this.buf(Math.max(rows(SMAX) * 2304, this.opt.wide ? 8 * rows(SMAX) * SMAX : 0) * f16), h = this.buf(rows(SMAX) * 768 * f16), g1 = this.buf(rows(SMAX) * 768 * f16);
    const q = this.buf(rows(SMAX) * 768 * f16), k = this.buf(SMAX * 768 * f16), v = this.buf(SMAX * 768 * f16), scales = this.buf(this.opt.wide ? 2 * 8 * rows(SMAX) * f32 : 16);
    const rope = (D: number, n: number) => {
      const a = new Float32Array(n * D);
      for (let p = 0; p < n; p++) for (let i = 0; i < D / 2; i++) { const t = p / 10000 ** ((2 * i) / D); a[p * D + 2 * i] = Math.cos(t); a[p * D + 2 * i + 1] = Math.sin(t); }
      const b = this.buf(a.byteLength); this.device.queue.writeBuffer(b, 0, a); return b;
    };
    // versions int8 des entrées de multiplication : valeurs et échelles
    const int8 = this.opt.int8, x8 = new Map<GPUBuffer, [GPUBuffer, GPUBuffer]>();
    if (int8) for (const [b, W] of [[h, 768], [big, 2304], [g1, 768]] as const) x8.set(b, [this.buf(rows(SMAX) * W), this.buf(rows(SMAX) * (W / 64) * 4)]);
    /** entrées de multiplication du décodeur en entiers de 16 bits : valeurs et échelles */
    const x16 = new Map<GPUBuffer, [GPUBuffer, GPUBuffer]>();
    const to16 = async (list: Op[], name: string, b: GPUBuffer, W: number, n: (l: Lengths) => number, st?: GPUBuffer) => { if (x16.has(b)) list.push(await this.op(name, quant16(W, !!st), { 0: b, 1: x16.get(b)![0], 2: x16.get(b)![1], ...(st ? { 3: st } : {}) }, (l) => [n(l), 1])); };
    const to8 = async (name: string, b: GPUBuffer, W: number) => { if (int8) this.enc.push(await this.op(name, this.opt.wide ? quantWide(W) : quant(W), { 0: b, 1: x8.get(b)![0], 2: x8.get(b)![1] }, (l) => [l.S, this.opt.wide ? W / 64 : 1])); };
    const mul = async (list: Op[], name: string, spec: GemmSpec, x: GPUBuffer, y: GPUBuffer, st: GPUBuffer | null, n: (l: Lengths) => number, second?: string, at?: Record<number, number>) => {
      if (this.opt.wide) {
        const part = list === this.enc ? "enc" : list === this.step ? "step" : list === this.verify ? "verify" : "enc", wide = this.opt.wide;
        const [R, subs, cols = 1] = wide[`${part}.${name.replace(/^([ed]\d+|draft)\.(ff\d)?/, "")}`] ?? wide[part] ?? [4, 1];
        list.push(await mul1(name, { ...spec, R: part === "step" ? 1 : R, subs, cols }, x, y, st, n, second, at));
        return;
      }
      const o = await mul1(name, spec, x, y, st, n, second, at), split = list === this.enc ? this.opt.split[name.replace(/^e\d+\.(ff\d)?/, "")] : 0;
      if (split > 1) o.short = await mul1(name, { ...spec, split }, x, y, st, n, second, at);
      list.push(o);
    };
    const mul1 = (name: string, spec: GemmSpec, x: GPUBuffer, y: GPUBuffer, st: GPUBuffer | null, n: (l: Lengths) => number, second?: string, at?: Record<number, number>) =>
      this.op(name, !spec.int8 && x16.has(x) ? gemm16(spec) : this.opt.wide ? gemmWide(spec) : gemm(spec), { 0: x, 1: y, 2: w(`${name}.q`), 3: w(`${name}.sb`), ...(second ? { 4: w(`${second}.q`), 5: w(`${second}.sb`) } : {}), ...(spec.gated ? { 6: st! } : {}), ...(spec.int8 || x16.has(x) ? { 0: (spec.int8 ? x8 : x16).get(x)![0], 7: (spec.int8 ? x8 : x16).get(x)![1] } : {}) },
        (l) => [Math.ceil(n(l) / spec.R), spec.N / SG / (spec.subs ?? 1) / (spec.cols ?? 1)], at);
    /** longueur v comptée à partir de `from`, `max` au plus */
    const span = (v: keyof Lengths, from: number, max: number) => { this.spans.push([v, from, max]); return (l: Lengths) => Math.min(Math.max(l[v] - from, 0), max); };

    if (this.opt.filters) {
      const raw = (a: Float32Array) => { const b = this.buf(a.byteLength); this.device.queue.writeBuffer(b, 0, a); return b; };
      const turns = new Float32Array(DFT * 400 * 2), bank = new Float32Array(128 * DFT);
      for (let k = 0; k < 257; k++) for (let n = 0; n < 400; n++) {
        const at = ((k >> 4) * 3200 + (n >> 2) * 32 + (k & 15)) * 4 + (n & 3), hann = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / 399), a = (2 * Math.PI * ((k * n) % 512)) / 512;
        turns[at] = hann * Math.cos(a); turns[at + 64] = hann * Math.sin(a);
      }
      for (let m = 0; m < 128; m++) for (let k = 0; k < 257; k++) bank[((m >> 4) * DFT * 4 + (k >> 2) * 16 + (m & 15)) * 4 + (k & 3)] = this.opt.filters[m * 257 + k];
      const N = (MEL_MAX + 8) * 160, power = this.buf((MEL_MAX + 8) * DFT * f32), logs = this.buf(MEL_MAX * 128 * f32), stats = this.buf(256 * f32), clean = this.buf(N * f32);
      this.audio = this.buf(N * f32);
      this.front.push(
        await this.op("mel.emphasis", emphasis, { 0: this.audio, 1: clean, 2: B.st }, (l) => [l.T0 + 4, 1]),
        await this.op("mel.dft", dft, { 0: clean, 1: raw(turns), 2: power }, (l) => [Math.ceil(l.T0 / 4), DFT / SG]),
        await this.op("mel.bands", bands, { 0: power, 1: raw(bank), 2: logs }, (l) => [l.T0, 8]),
        await this.op("mel.spread", spread, { 0: logs, 1: stats, 2: B.st }, () => [2, 1]),
        await this.op("mel.center", center, { 0: logs, 1: stats, 2: B.mel }, (l) => [l.T0, 1]));
    }

    // --- encodeur
    const E = this.enc, R = this.opt.rEnc, S = (l: Lengths) => l.S, ropeE = rope(96, SMAX);
    // Premières convolutions, une tranche après l'autre dans les mêmes tampons. Une trame de sortie lit 7 trames de mel avant elle :
    // chaque tranche commence donc une trame d'encodeur plus tôt, et cette première ligne, incomplète, n'est pas recopiée dans x.
    // Les tuiles qui débordent sur la tranche suivante sont réécrites par elle.
    const N = this.opt.cut, cuts = Math.ceil(MEL_MAX / 8 / N), W = N + 1;
    const c0 = this.buf(4 * W * 64 * 256 * f16), c1 = this.buf(rows(2 * W * 32) * 256 * f16), c2 = this.buf(rows(2 * W * 32) * 256 * f16), sts = this.buf(cuts * 256);
    E.push(await this.op("cuts", `struct S { T: u32, S: u32, pos: u32, plen: u32, done: u32, eos: u32, a: u32, b: u32 }
@group(0) @binding(0) var<storage, read> st: S;
@group(0) @binding(1) var<storage, read_write> y: array<u32>; // longueur de mel restante, vue de chaque tranche
@compute @workgroup_size(1) fn main() {
  for (var i = 0u; i < ${cuts}u; i++) { let begin = max(i * ${8 * N}u, 8u) - 8u; y[i * 64u] = max(st.T, begin) - begin; }
}`, { 0: B.st, 1: sts }, () => [1, 1]));
    for (let i = 0; i < cuts; i++) {
      const a = i * N, from = Math.max(a - 1, 0), t1 = span("T1", 4 * from, 4 * W), t2 = span("T2", 2 * from, 2 * W), s = span("S", from, a - from + N), out = span("S", a, N);
      const conv = async (k: number, F: number, x: GPUBuffer, y: GPUBuffer, t: (l: Lengths) => number, at = 0) =>
        E.push(await this.op(`sub${k}`, conv2(F, k === 0, !!this.opt.wide), { 0: x, 1: w(`sub${k}.w`), 2: w(`sub${k}.b`), 3: y, 4: sts }, (l) => [F, t(l)], { 0: at, 4: i * 256 }));
      await conv(0, 64, B.mel, c0, t1, 8 * from * 128 * f32);
      await conv(2, 32, c0, c1, t2);
      await mul(E, "sub3", { K: 256, N: 256, R, post: "silu" }, c1, c2, null, (l) => t2(l) * 32);
      await conv(5, 16, c2, c1, s);
      await mul(E, "sub6", { K: 256, N: 256, R, post: "silu" }, c1, c2, null, (l) => s(l) * 16);
      await mul(E, "subout", { K: 4096, N: 768, R, post: "set" }, c2, B.x, null, out, undefined, { 0: (a - from) * 4096 * f16, 1: a * 768 * f32 });
    }
    const rms = async (list: Op[], name: string, W: number, x: GPUBuffer, y: GPUBuffer, n: (l: Lengths) => number, st?: GPUBuffer) =>
      list.push(await this.op(name, (x16.has(y) ? norm16 : norm)(W, EPS, !!st), { 0: x, 1: w(name), ...(x16.has(y) ? { 4: x16.get(y)![0], 5: x16.get(y)![1] } : { 2: y }), ...(st ? { 3: st } : {}) }, (l) => [n(l), 1]));
    const rms8 = async (name: string) => int8 ? E.push(await this.op(name, (this.opt.wide ? norm8Wide : norm8)(768, EPS), { 0: B.x, 1: w(name), 2: x8.get(h)![0], 3: x8.get(h)![1] }, (l) => [l.S, this.opt.wide ? 4 : 1])) : rms(E, name, 768, B.x, h, S);
    const ff = async (i: number, j: number) => {
      await rms8(`e${i}.n${j}`);
      await mul(E, `e${i}.ff${j}gate`, { K: 768, N: 2304, R, post: "swiglu", int8 }, h, big, null, S, `e${i}.ff${j}up`);
      await to8(`e${i}.q`, big, 2304);
      await mul(E, `e${i}.ff${j}down`, { K: 2304, N: 768, R, post: "addhalf", int8 }, big, B.x, null, S);
    };
    for (let i = 0; i < LAYERS; i++) {
      await ff(i, 1);
      await rms8(`e${i}.na`);
      await mul(E, `e${i}.qkv`, { K: 768, N: 2304, R, post: "f16", int8 }, h, big, null, S);
      const [ra, v4] = this.opt.wide?.["enc.attn"] ?? [4, 1];
      const score = this.opt.wide?.["enc.score"], mix = this.opt.wide?.["enc.mix"];
      if (score && mix) {
        E.push(await this.op(`e${i}.heads`, heads8({ D: 96, H: 8, cap: SMAX, eps: EPS }), { 0: big, 1: w(`e${i}.qkn`), 2: q, 3: k, 4: v, 5: ropeE, 6: scales }, (l) => [16, l.S]));
        E.push(await this.op(`e${i}.score`, attnScore({ D: 96, H: 8, rep: 1, cap: SMAX, R: score[0] }), { 0: q, 1: k, 2: big, 3: B.st, 4: scales }, (l) => [8, Math.ceil(l.S / score[0])]));
        E.push(await this.op(`e${i}.mix`, attnMix({ D: 96, H: 8, rep: 1, cap: SMAX, R: mix[0], step: mix[1] }), { 0: big, 1: v, 2: g1, 3: B.st }, (l) => [24, Math.ceil(l.S / mix[0])]));
      } else {
        E.push(await this.op(`e${i}.heads`, heads({ D: 96, nq: 8, nk: 8, rope: true, cap: SMAX, eps: EPS }), { 0: big, 1: w(`e${i}.qkn`), 2: q, 3: k, 4: v, 5: ropeE }, (l) => [16, l.S]));
        E.push(await this.op(`e${i}.attn`, (this.opt.wide ? attnWide : attn)({ D: 96, H: 8, rep: 1, cap: SMAX, R: ra, v4: v4 > 0 }), { 0: q, 1: k, 2: v, 3: g1, 4: B.st }, (l) => [8, Math.ceil(l.S / ra)]));
      }
      await to8(`e${i}.q`, g1, 768);
      await mul(E, `e${i}.o`, { K: 768, N: 768, R, post: "add", int8 }, g1, B.x, null, S);
      await rms8(`e${i}.nc`);
      await mul(E, `e${i}.pwa`, { K: 768, N: 768, R, post: "glu", int8 }, h, g1, null, S, `e${i}.pwg`);
      E.push(await this.op(`e${i}.dw`, dwconv(int8, !!this.opt.wide), { 0: g1, 1: w(`e${i}.dw.w`), 2: w(`e${i}.dw.b`), ...(int8 ? { 5: x8.get(h)![0], 6: x8.get(h)![1] } : { 3: h }), 4: B.st }, (l) => [l.S, this.opt.wide ? 12 : 1]));
      await mul(E, `e${i}.pw2`, { K: 768, N: 768, R, post: "add", int8 }, h, B.x, null, S);
      await ff(i, 2);
      if (i === 8 || i === 18) this.tapAt.push(E.length - 1);
    }
    await rms8("enorm");
    const ck: GPUBuffer[] = [], cv: GPUBuffer[] = [], ckv = this.buf(rows(SMAX) * 2048 * f16);
    for (let i = 0; i < DEC_LAYERS; i++) {
      ck.push(this.buf(SMAX * 1024 * f16)); cv.push(this.buf(SMAX * 1024 * f16));
      await mul(E, `d${i}.ckv`, { K: 768, N: 2048, R, post: "f16", int8 }, h, ckv, null, S);
      E.push(await this.op(`d${i}.ckvheads`, heads({ D: 128, nq: 0, nk: 8, rope: false, cap: SMAX, eps: EPS }), { 0: ckv, 1: w(`d${i}.cqkn`), 3: ck[i], 4: cv[i] }, (l) => [8, l.S]));
    }

    // --- décodeur, en deux versions : n jetons d'un bloc (vérification), ou un seul (gated : s'arrête à la fin)
    const ropeD = rope(128, PMAX), sk = [...Array(DEC_LAYERS)].map(() => this.buf(PMAX * 512 * f16)), sv = [...Array(DEC_LAYERS)].map(() => this.buf(PMAX * 512 * f16));
    const dx = this.buf(rows(PMAX) * 1024 * f32), dh = this.buf(rows(PMAX) * 1024 * f16), dbig = this.buf(rows(PMAX) * 3072 * f16), dq = this.buf(rows(PMAX) * 1024 * f16), da = this.buf(rows(PMAX) * 1024 * f16), logits = this.buf(rows(this.opt.rows) * VOCAB * f32);
    this.logits = logits;
    if (this.opt.dec16) for (const [b, W] of [[dh, 1024], [da, 1024], [dbig, 3072]] as const) x16.set(b, [this.buf(rows(PMAX) * W * 2), this.buf(rows(PMAX) * 4)]);
    if (this.opt.draft) {
      // sortie de l'encodeur -> couche GLU -> matrice de plongement -> un choix par trame -> jetons devinés
      const G = this.guess, best = this.buf(SMAX * 4), d = this.buf(SMAX * 8 + 32), ids = w("draft.ids"), V = ids.size / 4, few = this.buf(rows(SMAX) * V * f32);
      x8.set(dh, [this.buf(rows(SMAX) * 1024), this.buf(rows(SMAX) * 16 * 4)]);
      await mul(G, "draft.gate", { K: 768, N: 2304, R, post: "swiglu", int8 }, h, big, null, S, "draft.up");
      G.push(await this.op("draft.q", quantWide(2304), { 0: big, 1: x8.get(big)![0], 2: x8.get(big)![1] }, (l) => [l.S, 36]));
      await mul(G, "draft.down", { K: 2304, N: 1024, R, post: "f16", int8 }, big, dh, null, S);
      G.push(await this.op("draft.qh", quantWide(1024), { 0: dh, 1: x8.get(dh)![0], 2: x8.get(dh)![1] }, (l) => [l.S, 16]));
      await mul(G, "draft.emb", { K: 1024, N: V, R, post: "f32", int8 }, dh, few, null, S);
      G.push(await this.op("draft.pick", pick(V, 1024, VOCAB), { 0: few, 1: dh, 2: w("draft.blank"), 3: best, 4: ids }, (l) => [l.S, 1]));
      x8.delete(dh); this.B.best = best;
      G.push(await this.op("draft.collapse", collapse(VOCAB, this.opt.draft[0]), { 0: best, 1: d, 2: B.toks, 3: B.dst }, () => [1, 1]));
      this.advance.push(await this.op("advance", advance(this.opt.draft[1], PMAX, this.opt.draft[2]), { 0: B.pred, 1: d, 2: B.toks, 3: B.dst }, () => [1, 1]));
    }
    for (const one of [false, true]) {
      const D = one ? this.step : this.verify, r = one ? 1 : this.opt.rDec, n = (l: Lengths) => (one ? 1 : l.n), gated = one || !!this.opt.draft, st = B.dst, ra = one ? 1 : this.opt.wide?.["verify.attn"]?.[0] ?? r;
      const g = { gated, split: one ? this.opt.splitStep : this.opt.splitVerify };
      D.push(await this.op("embed", embed(1024, !!this.opt.wide), { 0: B.toks, 1: w("emb.q"), 2: w("emb.sb"), 3: dx, 4: st }, (l) => [n(l), 1]));
      for (let i = 0; i < DEC_LAYERS; i++) {
        const p = `d${i}.`, opt = { D: 128, rope: true, eps: EPS, gated };
        await rms(D, `${p}n1`, 1024, dx, dh, n, gated ? st : undefined);
        await mul(D, `${p}qkv`, { K: 1024, N: 2048, R: r, post: "f16", ...g }, dh, dbig, st, n);
        D.push(await this.op(`${p}heads`, heads({ ...opt, nq: 8, nk: 4, cap: PMAX, pos: true, bounded: !!this.opt.draft }), { 0: dbig, 1: w(`${p}qkn`), 2: dq, 3: sk[i], 4: sv[i], 5: ropeD, 6: st }, (l) => [12, n(l)]));
        D.push(await this.op(`${p}attn`, one ? attn1({ D: 128, H: 8, rep: 2, cap: PMAX, causal: true, split: this.opt.attnStep }) : (this.opt.wide ? attnWide : attn)({ D: 128, H: 8, rep: 2, cap: PMAX, R: ra, causal: true, gated }), { 0: dq, 1: sk[i], 2: sv[i], 3: da, 4: st }, (l) => [8, Math.ceil(n(l) / ra)]));
        await to16(D, `${p}qo`, da, 1024, n, gated ? st : undefined);
        await mul(D, `${p}o`, { K: 1024, N: 1024, R: r, post: "add", ...g }, da, dx, st, n);
        await rms(D, `${p}n2`, 1024, dx, dh, n, gated ? st : undefined);
        await mul(D, `${p}cq`, { K: 1024, N: 1024, R: r, post: "f16", ...g }, dh, dbig, st, n);
        D.push(await this.op(`${p}cheads`, heads({ ...opt, nq: 8, nk: 0, rope: false, cap: PMAX }), { 0: dbig, 1: w(`${p}cqkn`), 2: dq, ...(gated ? { 6: st } : {}) }, (l) => [8, n(l)]));
        D.push(await this.op(`${p}cattn`, one ? attn1({ D: 128, H: 8, rep: 1, cap: SMAX, split: this.opt.attnStep }) : (this.opt.wide ? attnWide : attn)({ D: 128, H: 8, rep: 1, cap: SMAX, R: ra, gated }), { 0: dq, 1: ck[i], 2: cv[i], 3: da, 4: st }, (l) => [8, Math.ceil(n(l) / ra)]));
        await to16(D, `${p}qo`, da, 1024, n, gated ? st : undefined);
        await mul(D, `${p}co`, { K: 1024, N: 1024, R: r, post: "add", ...g }, da, dx, st, n);
        await rms(D, `${p}n3`, 1024, dx, dh, n, gated ? st : undefined);
        await mul(D, `${p}gate`, { K: 1024, N: 3072, R: r, post: "swiglu", ...g }, dh, dbig, st, n, `${p}up`);
        await to16(D, `${p}qdown`, dbig, 3072, n, gated ? st : undefined);
        await mul(D, `${p}down`, { K: 3072, N: 1024, R: r, post: "add", ...g }, dbig, dx, st, n);
      }
      await rms(D, "dnorm", 1024, dx, dh, n, gated ? st : undefined);
      // un bloc de lignes de logits après l'autre : seul le choix de chaque ligne est gardé
      for (let from = 0; from < (one ? 1 : PMAX); from += this.opt.rows) {
        const m = one ? n : span("n", from, this.opt.rows);
        await mul(D, "emb", { K: 1024, N: VOCAB, R: r, post: "f32", ...g }, dh, logits, st, m, undefined, { 0: from * 1024 * f16, 7: from * f32 });
        D.push(await this.op("argmax", argmax(VOCAB, one, !!this.opt.wide, from), { 0: logits, 1: B.pred, 2: st, 3: B.toks }, (l) => [m(l), 1]));
      }
    }
    // compare le brouillon aux choix du modèle : on garde le début commun, plus le premier choix différent
    this.accept = await this.op("accept", `struct S { T: u32, S: u32, pos: u32, plen: u32, done: u32, eos: u32, a: u32, b: u32 }
@group(0) @binding(0) var<storage, read> pred: array<u32>;
@group(0) @binding(1) var<storage, read_write> toks: array<u32>;
@group(0) @binding(2) var<storage, read_write> st: S;
@compute @workgroup_size(1) fn main() {
  let end = st.pos + st.T; var i = max(st.pos, st.plen - 1u);
  while (i + 1u < end && pred[i] == toks[i + 1u]) { i++; }
  st.a = i + 1u; st.T = 1u; st.pos = i;
  if (i + 1u < ${PMAX}u) { toks[i + 1u] = pred[i]; }
  if (pred[i] == st.eos) { st.done = 1u; } else { st.pos = i + 1u; }
}`, { 0: B.pred, 1: B.toks, 2: B.dst }, () => [1, 1]);
    await Promise.all(this.pending); this.pending = [];
    this.staging = [0, 1, 2].map(() => this.device.createBuffer({ size: PMAX * 4 + 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
  }
  /** opt.rows dernières lignes calculées : complet seulement avec rows: PMAX */
  logits!: GPUBuffer;

  static lengths(T0: number, n = 0): Lengths { const T1 = (T0 + 1) >> 1, T2 = (T1 + 1) >> 1; return { T0, T1, T2, S: (T2 + 1) >> 1, n }; }

  /** Encode des opérations, découpées en soumissions de `slice` opérations si demandé. */
  private record(cmd: { enc: GPUCommandEncoder }, ops: Op[], l: Lengths, slice = 0, after?: (i: number, enc: GPUCommandEncoder) => boolean) {
    let pass: GPUComputePassEncoder | null = null, count = 0;
    ops.forEach((long, i) => {
      const o = long.short && l.S <= this.opt.shortS ? long.short : long;
      pass ??= cmd.enc.beginComputePass();
      const [x, y, z] = o.size(l);
      if (x && y) { pass.setPipeline(o.pipe); pass.setBindGroup(0, o.bind); pass.dispatchWorkgroups(x, y, z ?? 1); } // tranche ou bloc vide sinon
      count++;
      const copy = after && (i === this.tapAt[0] || i === this.tapAt[1]);
      if (copy || (slice && count >= slice)) {
        pass.end(); pass = null;
        if (copy) after(i, cmd.enc);
        if (slice && count >= slice) { this.device.queue.submit([cmd.enc.finish()]); cmd.enc = this.device.createCommandEncoder(); count = 0; }
      }
    });
    (pass as GPUComputePassEncoder | null)?.end();
  }

  /**
   * Transcrit un extrait : mel [frames, 128] normalisé, invite, et brouillon facultatif.
   * Le résultat est le décodage glouton du modèle, que le brouillon soit bon ou non.
   */
  async run(mel: Float32Array<ArrayBuffer>, frames: number, prompt: number[], options: RunOptions = {}): Promise<DecodeResult> {
    if (frames > MEL_MAX) throw new Error("extrait de plus de 36 s");
    this.running = true;
    try { return await this.transcribe(mel, frames, prompt, options); } finally { this.running = false; }
  }

  private async transcribe(mel: Float32Array<ArrayBuffer>, frames: number, prompt: number[], { draft = [], margin = 0, taps = false, slice = 0, onTokens, stop }: RunOptions): Promise<DecodeResult> {
    const known = [...prompt, ...draft].slice(0, PMAX - 2), P = prompt.length;
    const l = Engine.lengths(frames, known.length), queue = this.device.queue, B = this.B;
    queue.writeBuffer(B.mel, 0, mel, 0, frames * 128);
    queue.writeBuffer(B.st, 0, Uint32Array.of(frames, l.S, 0, 0, 0, 0, 0, 0));
    queue.writeBuffer(B.dst, 0, Uint32Array.of(known.length, l.S, 0, P, 0, EOS, 0, new Uint32Array(Float32Array.of(margin).buffer)[0]));
    queue.writeBuffer(B.toks, 0, Uint32Array.from(known));
    const cmd = { enc: this.device.createCommandEncoder() };
    this.record(cmd, this.enc, l, slice, taps ? (i, e) => { e.copyBufferToBuffer(B.x, 0, i === this.tapAt[0] ? B.ts : B.wb, 0, l.S * 768 * 4); return true; } : undefined);
    this.record(cmd, [...this.verify, this.accept], l, slice);
    let queued = known.length, idx = 0; // position maximale atteinte si tout est accepté
    const pending: number[] = [];
    const steps = (k: number) => {
      const c = Math.min(k, PMAX - 2 - queued);
      for (let i = 0; i < c; i++) this.record(cmd, this.step, l);
      queued += c;
      const s = this.staging[idx];
      cmd.enc.copyBufferToBuffer(B.toks, 0, s, 0, PMAX * 4);
      cmd.enc.copyBufferToBuffer(B.dst, 0, s, PMAX * 4, 32);
      queue.submit([cmd.enc.finish()]);
      cmd.enc = this.device.createCommandEncoder();
      pending.push(idx); idx = (idx + 1) % this.staging.length;
    };
    // avec un brouillon, la fin est souvent déjà trouvée : peu de pas d'avance ; sans brouillon, deux lots en vol
    const size = draft.length ? this.next : this.batch;
    steps(draft.length ? this.after : this.batch);
    if (!draft.length) steps(this.batch);
    let tokens: number[] = [], accepted = 0, over = false;
    while (pending.length) {
      const s = this.staging[pending.shift()!];
      await s.mapAsync(GPUMapMode.READ);
      const all = new Uint32Array(s.getMappedRange()).slice();
      s.unmap();
      if (over) continue; // lot déjà en vol quand la fin a été trouvée
      const pos = all[PMAX + 2], done = all[PMAX + 4];
      tokens = [...all.subarray(P, pos + 1)]; accepted = Math.max(0, all[PMAX + 6] - P);
      over = done === 1 || pos >= PMAX - 2 || !!stop?.(tokens);
      if (!over) { onTokens?.(tokens); steps(size); if (pending.length < 2) steps(size); }
    }
    return { tokens, accepted, capped: P + tokens.length >= PMAX - 2 };
  }

  private running = false;
  private pulse: ReturnType<typeof setInterval> | undefined;
  /**
   * Garde la carte graphique éveillée pendant une dictée. Sur cette machine (Arc, Chrome 158), quand elle reste peu
   * sollicitée, un calcul sur quatre environ attend 400 ms de plus ; une copie de 16 octets toutes les 20 ms suffit
   * à l'éviter (25 ms aussi, 30 ms non : docs/optimisation.md).
   */
  keepAwake(on: boolean) {
    clearInterval(this.pulse);
    if (on) this.pulse = setInterval(() => { if (this.running) return; const c = this.device.createCommandEncoder(); c.copyBufferToBuffer(this.B.st, 0, this.B.dst, 32, 16); this.device.queue.submit([c.finish()]); }, 20);
  }

  /** Lecture d'un tampon (vérifications et horodatage). */
  async read(b: GPUBuffer, bytes: number): Promise<ArrayBuffer> {
    const s = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), e = this.device.createCommandEncoder();
    e.copyBufferToBuffer(b, 0, s, 0, bytes); this.device.queue.submit([e.finish()]);
    await s.mapAsync(GPUMapMode.READ);
    const a = s.getMappedRange().slice(0); s.destroy(); return a;
  }
}
