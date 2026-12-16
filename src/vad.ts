// Silero VAD v6.3 (MIT, snakers4/silero-vad) en JavaScript pur : probabilité de parole par bloc de 32 ms.
// Remplace le seuil de volume, qui perdait la voix faible ou éloignée. Environ 0,3 ms de calcul par bloc.
const HOP = 512, CONTEXT = 64, WIN = 256, STRIDE = 128, BINS = 129;
export const VAD_FRAME = HOP;

type Weights = Record<string, Float32Array>;

export function readSafetensors(buf: ArrayBuffer): Weights {
  const n = Number(new DataView(buf).getBigUint64(0, true));
  const index = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n))) as Record<string, { data_offsets: [number, number] }>;
  return Object.fromEntries(Object.entries(index).filter(([k]) => k !== "__metadata__").map(([k, { data_offsets: [a, b] }]) => [k, new Float32Array(buf.slice(8 + n + a, 8 + n + b))]));
}

/** Conv1d de noyau 3, bord 1, puis ReLU ; tenseurs [trame][canal]. */
function conv(x: Float32Array, T: number, I: number, w: Float32Array, b: Float32Array, stride: number): Float32Array {
  const O = b.length, t2 = Math.floor((T - 1) / stride) + 1, y = new Float32Array(t2 * O);
  for (let t = 0; t < t2; t++) for (let o = 0; o < O; o++) {
    let s = b[o];
    for (let k = 0; k < 3; k++) {
      const u = t * stride + k - 1;
      if (u < 0 || u >= T) continue;
      for (let i = 0, p = u * I, q = o * I * 3 + k; i < I; i++, p++, q += 3) s += x[p] * w[q];
    }
    y[t * O + o] = s > 0 ? s : 0;
  }
  return y;
}
const sigmoid = (v: number) => 1 / (1 + Math.exp(-v));

export class Vad {
  private w: Weights;
  private h = new Float32Array(128); private c = new Float32Array(128);
  private context = new Float32Array(CONTEXT);
  constructor(w: Weights) { this.w = w; }
  static async load(url: string) { return new Vad(readSafetensors(await (await fetch(url)).arrayBuffer())); }
  /** Même réseau, mémoire neuve : un par enregistrement. */
  fresh() { return new Vad(this.w); }

  /** Probabilité de parole dans les 512 échantillons suivants (16 kHz). */
  next(x: Float32Array): number {
    const { w, h, c } = this, a = new Float32Array(CONTEXT + HOP + 64);
    a.set(this.context); a.set(x, CONTEXT); this.context = x.slice(HOP - CONTEXT);
    for (let i = 0, n = CONTEXT + HOP; i < 64; i++) a[n + i] = a[n - 2 - i]; // bord réfléchi
    const mag = new Float32Array(4 * BINS), basis = w["stft_conv.weight"];
    for (let t = 0; t < 4; t++) for (let f = 0; f < BINS; f++) {
      let re = 0, im = 0;
      for (let i = 0, p = f * WIN, q = (f + BINS) * WIN, o = t * STRIDE; i < WIN; i++, p++, q++, o++) { re += a[o] * basis[p]; im += a[o] * basis[q]; }
      mag[t * BINS + f] = Math.sqrt(re * re + im * im);
    }
    let y = conv(mag, 4, BINS, w["conv1.weight"], w["conv1.bias"], 1);
    y = conv(y, 4, 128, w["conv2.weight"], w["conv2.bias"], 2);
    y = conv(y, 2, 64, w["conv3.weight"], w["conv3.bias"], 2);
    y = conv(y, 1, 64, w["conv4.weight"], w["conv4.bias"], 1);
    const g = new Float32Array(512), wi = w["lstm_cell.weight_ih"], wh = w["lstm_cell.weight_hh"], bi = w["lstm_cell.bias_ih"], bh = w["lstm_cell.bias_hh"];
    for (let o = 0; o < 512; o++) { let s = bi[o] + bh[o]; for (let i = 0, p = o * 128; i < 128; i++, p++) s += y[i] * wi[p] + h[i] * wh[p]; g[o] = s; }
    let out = w["final_conv.bias"][0];
    for (let i = 0; i < 128; i++) {
      c[i] = sigmoid(g[128 + i]) * c[i] + sigmoid(g[i]) * Math.tanh(g[256 + i]);
      h[i] = sigmoid(g[384 + i]) * Math.tanh(c[i]);
      if (h[i] > 0) out += h[i] * w["final_conv.weight"][i];
    }
    return sigmoid(out);
  }
}
