// D'après earshot (Apache 2.0, voir NOTICE).
// Log-mel features matching transformers' CohereAsrFeatureExtractor (without dither).
// Input: 16 kHz mono Float32Array. Output: { data: Float32Array(frames * 128), frames }.

export const SAMPLE_RATE = 16000;
const N_FFT = 512;
const WIN = 400;
const HOP = 160;
const N_MELS = 128;
const N_BINS = N_FFT / 2 + 1;
const PREEMPH = 0.97;
const LOG_GUARD = 2 ** -24;
const EPS = 1e-5;

// Symmetric Hann window (torch periodic=False), centred inside the n_fft frame.
const window = new Float32Array(N_FFT);
{
  const off = (N_FFT - WIN) / 2;
  for (let i = 0; i < WIN; i++) window[off + i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (WIN - 1));
}

// A 512-point real FFT done as a 256-point complex FFT of the even/odd samples plus one untangling pass.
const M = N_FFT / 2;
const LOG2M = Math.log2(M);
const rev = new Uint16Array(M);
for (let i = 0; i < M; i++) {
  let r = 0;
  for (let b = 0; b < LOG2M; b++) r |= ((i >> b) & 1) << (LOG2M - 1 - b);
  rev[i] = r;
}
const cosM = new Float64Array(M / 2), sinM = new Float64Array(M / 2); // twiddles of the 256-point FFT
for (let i = 0; i < M / 2; i++) {
  cosM[i] = Math.cos((2 * Math.PI * i) / M);
  sinM[i] = -Math.sin((2 * Math.PI * i) / M);
}
const cosN = new Float64Array(M + 1), sinN = new Float64Array(M + 1); // e^{-2πik/512} for the untangling
for (let k = 0; k <= M; k++) {
  cosN[k] = Math.cos((2 * Math.PI * k) / N_FFT);
  sinN[k] = -Math.sin((2 * Math.PI * k) / N_FFT);
}

function fftM(re: Float64Array, im: Float64Array) {
  for (let i = 0; i < M; i++) {
    const j = rev[i];
    if (j > i) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let size = 2; size <= M; size <<= 1) {
    const half = size >> 1;
    const step = M / size;
    for (let start = 0; start < M; start += size) {
      for (let k = 0, t = 0; k < half; k++, t += step) {
        const c = cosM[t], s = sinM[t];
        const a = start + k, b = a + half;
        const tr = re[b] * c - im[b] * s;
        const ti = re[b] * s + im[b] * c;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr; im[a] += ti;
      }
    }
  }
}

/** |X[k]|^2 for k = 0..256 of the 512-point real signal frame[] */
function powerSpectrum(frame: Float64Array, re: Float64Array, im: Float64Array, power: Float64Array) {
  for (let n = 0; n < M; n++) {
    re[n] = frame[2 * n];
    im[n] = frame[2 * n + 1];
  }
  fftM(re, im);
  for (let k = 0; k <= M; k++) {
    const a = k % M, b = (M - k) % M; // Z[k] and Z[M-k]
    const ar = re[a], ai = im[a], br = re[b], bi = im[b];
    const er = (ar + br) / 2, ei = (ai - bi) / 2; // even part
    const or = (ai + bi) / 2, oi = (br - ar) / 2; // odd part
    const c = cosN[k], s = sinN[k];
    const xr = er + c * or - s * oi;
    const xi = ei + c * oi + s * or;
    power[k] = xr * xr + xi * xi;
  }
}

// Slaney mel filters are narrow triangles (~500 of 33k weights are nonzero): keep each row's nonzero span.
interface MelRow { lo: number; w: Float64Array }
const sparseCache = new WeakMap<Float32Array, MelRow[]>();
function sparseMel(melFilters: Float32Array): MelRow[] {
  let sp = sparseCache.get(melFilters);
  if (sp) return sp;
  sp = [];
  for (let m = 0; m < N_MELS; m++) {
    const row = melFilters.subarray(m * N_BINS, (m + 1) * N_BINS);
    let lo = 0, hi = N_BINS;
    while (lo < N_BINS && row[lo] === 0) lo++;
    while (hi > lo && row[hi - 1] === 0) hi--;
    sp.push({ lo, w: Float64Array.from(row.subarray(lo, hi)) });
  }
  sparseCache.set(melFilters, sp);
  return sp;
}

const WIN_OFF = (N_FFT - WIN) / 2;

/**
 * Log-mel d'un enregistrement qui grandit : seules les trames nouvelles sont calculées, la normalisation
 * (moyenne et écart-type par bande sur tout l'extrait) est refaite à chaque fois. Même résultat que tout recalculer.
 */
export class MelStream {
  private mel: MelRow[];
  private raw = new Float32Array(256 * N_MELS);
  /** trames définitives : leur fenêtre ne touche pas la fin provisoire de l'audio */
  private ready = 0;
  private frame = new Float64Array(N_FFT);
  private re = new Float64Array(M);
  private im = new Float64Array(M);
  private power = new Float64Array(N_BINS);
  constructor(melFilters: Float32Array) { this.mel = sparseMel(melFilters); }

  reset() { this.ready = 0; }

  /** audio : tout l'extrait depuis son début ; il doit prolonger celui de l'appel précédent (sinon reset()). */
  compute(audio: Float32Array): { data: Float32Array<ArrayBuffer>; frames: number } {
    const T = audio.length, frames = Math.floor(T / HOP);
    if (frames < 2) throw new Error("extrait trop court");
    if (this.raw.length < frames * N_MELS) { const r = new Float32Array(Math.ceil(frames * 1.5) * N_MELS); r.set(this.raw.subarray(0, this.ready * N_MELS)); this.raw = r; }
    const { raw, frame } = this;
    let ready = Math.min(this.ready, frames);
    for (let f = ready; f < frames; f++) {
      const start = f * HOP - N_FFT / 2 + WIN_OFF; // centré, zéros au-delà des bords
      for (let k = 0; k < WIN; k++) {
        const i = start + k;
        // préaccentuation arrondie en f32, comme l'original
        frame[WIN_OFF + k] = i > 0 && i < T ? Math.fround(audio[i] - PREEMPH * audio[i - 1]) * window[WIN_OFF + k] : i === 0 ? audio[0] * window[WIN_OFF + k] : 0;
      }
      powerSpectrum(frame, this.re, this.im, this.power);
      for (let m = 0, o = f * N_MELS; m < N_MELS; m++) {
        const { lo, w } = this.mel[m];
        let s = 0;
        for (let j = 0; j < w.length; j++) s += w[j] * this.power[lo + j];
        raw[o + m] = Math.log(s + LOG_GUARD);
      }
      if (start + WIN <= T) ready = f + 1;
    }
    this.ready = ready;
    const mean = new Float64Array(N_MELS), inv = new Float64Array(N_MELS), n = frames * N_MELS;
    for (let i = 0; i < n; i += N_MELS) for (let m = 0; m < N_MELS; m++) mean[m] += raw[i + m];
    for (let m = 0; m < N_MELS; m++) mean[m] /= frames;
    for (let i = 0; i < n; i += N_MELS) for (let m = 0; m < N_MELS; m++) { const d = raw[i + m] - mean[m]; inv[m] += d * d; }
    for (let m = 0; m < N_MELS; m++) inv[m] = 1 / (Math.sqrt(inv[m] / (frames - 1)) + EPS);
    const data = new Float32Array(n);
    for (let i = 0; i < n; i += N_MELS) for (let m = 0; m < N_MELS; m++) data[i + m] = (raw[i + m] - mean[m]) * inv[m];
    return { data, frames };
  }
}
