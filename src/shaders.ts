// Noyaux WGSL du moteur, écrits pour l'Intel Arc intégrée (Xe-LPG) : un groupe de travail = un sous-groupe de
// 16 voies, les lignes d'entrée sont diffusées entre voies depuis les registres, calcul en demi-précision (f16).
export const SG = 16;
/** Capacités, en trames d'encodeur (80 ms) et en jetons : les pas mémoire en dépendent, pas les résultats. */
export const SMAX = 464, PMAX = 512;

const seq = (n: number) => [...Array(n).keys()];
const head = `enable f16; enable subgroups; enable subgroup_size_control;
struct S { T: u32, S: u32, pos: u32, plen: u32, done: u32, eos: u32, a: u32, b: u32 }
`;
const main = (body: string, split = 1) => `@compute @workgroup_size(${16 * split}) @subgroup_size(16)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(subgroup_invocation_id) l: u32${split > 1 ? ", @builtin(subgroup_id) part: u32" : ""}) {${body}}`;

/** Que faire de la sortie v0 (et v1) d'une multiplication : voir gemm(). */
export type Post = "f16" | "f32" | "silu" | "swiglu" | "glu" | "set" | "add" | "addhalf";

export interface GemmSpec { K: number; N: number; R: number; post: Post; gated?: boolean; /** X en int8, une échelle par bloc de 64 valeurs (liaison 7) */ int8?: boolean;
  /** sous-groupes qui se partagent les K termes d'une somme : utile quand il y a peu de lignes */ split?: number;
  /** sous-groupes par groupe de travail, chacun ses 16 colonnes (gemmWide) */ subs?: number; /** colonnes par voie (gemmWide, gemm16) : 16 c + voie */ cols?: number }

/** Liaisons, sommes à zéro et écriture de la sortie, communes aux deux écritures de la multiplication. */
function frame({ N, R, post, gated = false, int8 = false }: GemmSpec, X: string, Q: string) {
  const mats = post === "swiglu" || post === "glu" ? [0, 1] : [0], rows = seq(R);
  const wide = post === "f32" || post === "set" || post === "add" || post === "addhalf";
  const out = (r: number) => {
    const at = `y[(r0 + ${r}u) * ${N}u + n]`, v = `v0_${r}`, u = `v1_${r}`;
    switch (post) {
      case "f16": return `${at} = f16(${v});`;
      case "f32": case "set": return `${at} = ${v};`;
      case "add": return `${at} += ${v};`;
      case "addhalf": return `${at} += 0.5 * ${v};`;
      case "silu": return `${at} = f16(${v} / (1.0 + exp(-${v})));`;
      case "swiglu": return `${at} = f16(${v} / (1.0 + exp(-${v})) * ${u});`;
      case "glu": return `${at} = f16(${v} / (1.0 + exp(-${u})));`;
    }
  };
  return {
    mats, rows,
    bindings: `@group(0) @binding(0) var<storage, read> x: array<${X}>;
${int8 ? "@group(0) @binding(7) var<storage, read> xs: array<f32>;" : ""}
@group(0) @binding(1) var<storage, read_write> y: array<${wide ? "f32" : "f16"}>;
${mats.map((m) => `@group(0) @binding(${2 + 2 * m}) var<storage, read> q${m}: array<${Q}>;
@group(0) @binding(${3 + 2 * m}) var<storage, read> sb${m}: array<vec2<f32>>;`).join("\n")}
${gated ? `@group(0) @binding(6) var<storage, read> st: S;` : ""}`,
    start: `${gated ? "if (st.done != 0u) { return; }" : ""}`,
    sums: mats.flatMap((m) => rows.map((r) => `var s${m}_${r} = 0.0;`)).join(" "),
    end: `${mats.map((m) => `let c${m} = sb${m}[n]; ${rows.map((r) => `let v${m}_${r} = s${m}_${r} * ${int8 ? "" : "128.0 * "}c${m}.x + c${m}.y;`).join(" ")}`).join("\n  ")}
  ${rows.map(out).join("\n  ")}`,
  };
}

/**
 * Y[t, n] = X[t, :] · W[n, :] + biais. X en f16 [T, K], W en int8 rangé [n/16][k/4][n%16][4].
 * R lignes de X par groupe de travail. swiglu et glu lisent deux matrices et n'écrivent que leur produit.
 * Les sommes partielles f16 (64 termes) sont reversées en f32, X est réduit de 1/128 contre les débordements.
 */
export function gemm(spec: GemmSpec) {
  const { K, R, int8 = false, split = 1 } = spec;
  if ((K / 64) % split) throw new Error(`K = ${K} ne se partage pas en ${split}`);
  const { mats, rows, bindings, start, sums, end } = frame(spec, int8 ? "u32" : "vec4<f16>", "u32");
  return head + `
${bindings}
${split > 1 ? `var<workgroup> sums: array<array<array<f32, ${R * mats.length}>, 16>, ${split}>;` : ""}
${main(`
  ${start}
  let r0 = g.x * ${R}u; let wb = g.y * ${(K / 4) * SG}u + l; let n = g.y * 16u + l;
  ${sums}
  for (var k = ${split > 1 ? `part * ${K / 4 / split}u` : "0u"}; k < ${split > 1 ? `(part + 1u) * ${K / 4 / split}u` : `${K / 4}u`}; k += 16u) {
    ${rows.map((r) => `let x${r} = x[(r0 + ${r}u) * ${K / 4}u + k + l]${int8 ? "" : " * 0.0078125h"};`).join("\n    ")}
    ${int8 ? rows.map((r) => `let e${r} = xs[(r0 + ${r}u) * ${K / 64}u + k / 16u];`).join(" ") : ""}
    ${mats.map((m) => `{ ${rows.map((r) => `var a${r} = ${int8 ? "0i" : "0.0h"};`).join(" ")}
    ${seq(16).map((j) => int8
      ? `{ let v = q${m}[wb + (k + ${j}u) * 16u]; ${rows.map((r) => `a${r} += dot4I8Packed(v, subgroupBroadcast(x${r}, ${j}u));`).join(" ")} }`
      : `{ let v = vec4<f16>(unpack4xI8(q${m}[wb + (k + ${j}u) * 16u])); ${rows.map((r) => `a${r} += dot(v, subgroupBroadcast(x${r}, ${j}u));`).join(" ")} }`).join("\n    ")}
    ${rows.map((r) => `s${m}_${r} += f32(a${r})${int8 ? ` * e${r}` : ""};`).join(" ")} }`).join("\n    ")}
  }
  ${split > 1 ? `${mats.flatMap((m) => rows.map((r) => `sums[part][l][${m * R + r}] = s${m}_${r};`)).join(" ")}
  workgroupBarrier();
  if (part != 0u) { return; }
  for (var i = 1u; i < ${split}u; i++) { ${mats.flatMap((m) => rows.map((r) => `s${m}_${r} += sums[i][l][${m * R + r}];`)).join(" ")} }` : ""}
  ${end}
`, split)}`;
}

/** Corps commun à gemmWide() et gemm16() : une voie calcule `cols` colonnes, chacune par blocs de 64 termes (block), puis les écrit. */
function wide(spec: GemmSpec, sums: string, block: (w: (p: number) => string, name: (r: number) => string) => string, total: (name: string, r: number) => string) {
  const { K, R, subs = 1, cols = 1 } = spec, { mats, rows, bindings, start, end } = frame(spec, "vec4<u32>", "vec4<u32>");
  const all = mats.flatMap((m) => seq(cols).map((c) => ({ m, c })));
  return head + `
${bindings}
${main(`
  ${start}
  let r0 = g.x * ${R}u; let col = ${subs > 1 ? `(g.y * ${subs}u + part)` : "g.y"} * ${cols}u; let n0 = col * 16u + l; let wb = col * ${K}u + l;
  ${all.map(({ m, c }) => rows.map((r) => sums.replaceAll("$", `${m}_${r}_${c}`)).join(" ")).join(" ")}
  for (var k = 0u; k < ${K / 16}u; k += 4u) {
    ${all.map(({ m, c }) => block((p) => `q${m}[wb + (k + ${p}u) * 16u + ${c * K}u]`, (r) => `${m}_${r}_${c}`)).join("\n    ")}
  }
  ${seq(cols).map((c) => `{ let n = n0 + ${16 * c}u; ${mats.flatMap((m) => rows.map((r) => `let s${m}_${r} = ${total(`${m}_${r}_${c}`, r)};`)).join(" ")}
  ${end} }`).join("\n  ")}
`, subs)}`;
}

/**
 * Comme gemm(), écrit pour le Mali-G715 : lectures par 16 octets et aucune diffusion entre voies (les 16 voies lisent la
 * même adresse de X). W rangé [n/16][k/16][n%16][16] : l'appli Android le fait au chargement, bloc de 256 octets par bloc.
 * Mêmes sommes, dans le même ordre.
 */
export function gemmWide(spec: GemmSpec) {
  const { K, int8 = false, R } = spec, rows = seq(R);
  const xAt = (r: number, i: number) => `x[(r0 + ${r}u) * ${int8 ? K / 16 : K / 8}u + ${int8 ? "k" : "k * 2u"} + ${i}u]`;
  return wide(spec, "var t$ = 0.0;", (w, name) => `{ ${rows.map((r) => `var a${r} = ${int8 ? "0i" : "0.0h"};`).join(" ")}
    ${seq(4).map((p) => `{ let w = ${w(p)}; ${rows.map((r) => int8 ? `let x${r} = ${xAt(r, p)};` : `let x${r}_0 = ${xAt(r, 2 * p)}; let x${r}_1 = ${xAt(r, 2 * p + 1)};`).join(" ")}
      ${seq(4).map((i) => int8
        ? rows.map((r) => `a${r} += dot4I8Packed(w[${i}], x${r}[${i}]);`).join(" ")
        : `{ let v = vec4<f16>(unpack4xI8(w[${i}])) * 0.0078125h; ${rows.map((r) => `a${r} += dot(v, bitcast<vec4<f16>>(x${r}_${i >> 1}.${i & 1 ? "zw" : "xy"}));`).join(" ")} }`).join("\n      ")} }`).join("\n    ")}
    ${rows.map((r) => `t${name(r)} += f32(a${r})${int8 ? ` * xs[(r0 + ${r}u) * ${K / 64}u + k / 4u]` : ""};`).join(" ")} }`, (name) => `t${name}`);
}

/**
 * Comme gemmWide(), X en entiers de 16 bits (norm16, quant16) : produit des octets forts et produit des octets faibles, sommes
 * exactes, une seule échelle par ligne (liaison 7). Plus rapide que la demi-précision, et plus proche du calcul exact.
 */
export function gemm16(spec: GemmSpec) {
  const rows = seq(spec.R);
  return wide({ ...spec, int8: true }, "var h$ = 0i; var l$ = 0i;", (w, name) => seq(4).map((p) => `{ let w = ${w(p)};
      ${rows.map((r) => `{ let at = ((r0 + ${r}u) * ${spec.K / 16}u + k + ${p}u) * 2u; let a = x[at]; let b = x[at + 1u];
      ${seq(4).map((i) => `h${name(r)} += dot4I8Packed(w[${i}], a[${i}]); l${name(r)} += dot4I8Packed(w[${i}], b[${i}]);`).join(" ")} }`).join("\n      ")} }`).join("\n    "),
    (name, r) => `(f32(h${name}) * 256.0 + f32(l${name})) * xs[r0 + ${r}u]`);
}
/**
 * Parcourt les W valeurs d'une ligne, quatre vec4 par voie et par tour : les lectures partent ensemble au lieu de s'attendre
 * l'une l'autre. value(i) : expression du vec4 numéro i ; use(v, i) : instructions.
 */
const sweep = (W: number, value: (i: string) => string, use: (v: string, i: string) => string, U = 4) => {
  if ((W / 64) % U) throw new Error(`${W} valeurs ne se lisent pas par ${64 * U}`);
  return `for (var i = l; i < ${W / 4}u; i += ${16 * U}u) {
    ${seq(U).map((u) => `let v${u} = ${value(u ? `(i + ${16 * u}u)` : "i")};`).join(" ")}
    ${seq(U).map((u) => use(`v${u}`, u ? `(i + ${16 * u}u)` : "i")).join(" ")}
  }`;
};
/** Range en entiers de 16 bits la ligne dont value(i) donne le vec4 numéro i : par 16 valeurs, les octets forts puis les faibles. */
const store16 = (W: number, value: (i: string) => string) => `var top = vec4<f32>(1e-20);
  ${sweep(W, value, (v) => `top = max(top, abs(${v}));`)}
  let m = subgroupMax(max(max(top.x, top.y), max(top.z, top.w))); let scale = 32512.0 / m;
  ${sweep(W, value, (v, i) => `{ let n = vec4<i32>(round(${v} * scale)); let hi = (n + 128) >> vec4<u32>(8u); let at = (g.x * ${W / 16}u + ${i} / 4u) * 8u + ${i} % 4u;
    h[at] = pack4xI8(hi); h[at + 4u] = pack4xI8(n - hi * 256); }`)}
  if (l == 0u) { hs[g.x] = m / 32512.0; }`;
/** Convertit [t, W] de f16 en entiers de 16 bits. */
export const quant16 = (W: number, gated = false) => head + `
@group(0) @binding(0) var<storage, read> x: array<vec4<f16>>;
${out8(1)}
${gated ? `@group(0) @binding(3) var<storage, read> st: S;` : ""}
${main(`
  ${gated ? "if (st.done != 0u) { return; }" : ""}
  ${store16(W, (i) => `vec4<f32>(x[g.x * ${W / 4}u + ${i}])`)}
`)}`;
/** Comme norm(), sortie en entiers de 16 bits. */
export const norm16 = (W: number, eps: number, gated = false) => head + `
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
${out8(4)}
${gated ? `@group(0) @binding(3) var<storage, read> st: S;` : ""}
${main(`
  ${gated ? "if (st.done != 0u) { return; }" : ""}
  let b = g.x * ${W / 4}u; var ss = 0.0;
  ${sweep(W, (i) => `x[b + ${i}]`, (v) => `ss += dot(${v}, ${v});`)}
  let r = inverseSqrt(subgroupAdd(ss) / ${W}.0 + ${eps});
  ${store16(W, (i) => `(x[b + ${i}] * r * w[${i}])`)}
`)}`;

/** Range v (64 valeurs : un vec4 par voie) en int8, avec l'échelle du bloc. at : indice du bloc. */
const store8 = (v: string, at: string) => `{ let m = max(subgroupMax(max(max(abs(${v}.x), abs(${v}.y)), max(abs(${v}.z), abs(${v}.w)))), 1e-20);
    h[(${at}) * 16u + l] = pack4xI8(vec4<i32>(round(${v} * (127.0 / m)))); hs[${at}] = m / 127.0; }`;
const out8 = (b: number) => `@group(0) @binding(${b}) var<storage, read_write> h: array<u32>;
@group(0) @binding(${b + 1}) var<storage, read_write> hs: array<f32>;`;

/** Convertit [t, W] de f16 en int8 par blocs de 64. */
export const quant = (W: number) => head + `
@group(0) @binding(0) var<storage, read> x: array<vec4<f16>>;
${out8(1)}
${main(`
  for (var b = 0u; b < ${W / 64}u; b++) { let v = vec4<f32>(x[(g.x * ${W / 64}u + b) * 16u + l]); let at = g.x * ${W / 64}u + b; ${store8("v", "at")} }
`)}`;
/** quant() et norm8() pour le Mali : un groupe par bloc de 64 valeurs, ou par quart de ligne, au lieu d'un par ligne. */
export const quantWide = (W: number) => head + `
@group(0) @binding(0) var<storage, read> x: array<vec4<f16>>;
${out8(1)}
${main(`let at = g.x * ${W / 64}u + g.y; let v = vec4<f32>(x[at * 16u + l]); ${store8("v", "at")}`)}`;
export const norm8Wide = (W: number, eps: number) => head + `
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
${out8(2)}
${main(`
  let b0 = g.x * ${W / 4}u; var ss = 0.0;
  ${sweep(W, (i) => `x[b0 + ${i}]`, (v) => `ss += dot(${v}, ${v});`)}
  let r = inverseSqrt(subgroupAdd(ss) / ${W}.0 + ${eps});
  ${seq(W / 256).map((b) => `let v${b} = x[b0 + (g.y * ${W / 256}u + ${b}u) * 16u + l] * r * w[(g.y * ${W / 256}u + ${b}u) * 16u + l];`).join(" ")}
  ${seq(W / 256).map((b) => `{ let at = g.x * ${W / 64}u + g.y * ${W / 256}u + ${b}u; ${store8(`v${b}`, "at")} }`).join(" ")}
`)}`;
/** Comme norm(), sortie en int8. */
export const norm8 = (W: number, eps: number) => head + `
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
${out8(2)}
${main(`
  let b0 = g.x * ${W / 4}u; var ss = 0.0;
  for (var i = l; i < ${W / 4}u; i += 16u) { let v = x[b0 + i]; ss += dot(v, v); }
  let r = inverseSqrt(subgroupAdd(ss) / ${W}.0 + ${eps});
  for (var b = 0u; b < ${W / 64}u; b++) { let v = x[b0 + b * 16u + l] * r * w[b * 16u + l]; let at = g.x * ${W / 64}u + b; ${store8("v", "at")} }
`)}`;

/** h = RMSNorm(x) * w, une ligne par groupe de travail ; x en f32, h en f16. */
export const norm = (W: number, eps: number, gated = false) => head + `
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> h: array<vec4<f16>>;
${gated ? `@group(0) @binding(3) var<storage, read> st: S;` : ""}
${main(`
  ${gated ? "if (st.done != 0u) { return; }" : ""}
  let b = g.x * ${W / 4}u; var ss = 0.0;
  for (var i = l; i < ${W / 4}u; i += 16u) { let v = x[b + i]; ss += dot(v, v); }
  let r = inverseSqrt(subgroupAdd(ss) / ${W}.0 + ${eps});
  for (var i = l; i < ${W / 4}u; i += 16u) { h[b + i] = vec4<f16>(x[b + i] * r * w[i]); }
`)}`;

/** Convolution 3x3 de pas 2, bords à zéro. Entrée [T, 2F] (first) ou [T, 2F, 256], sortie [T', F, 256]. */
export const conv2 = (F: number, first: boolean, unroll = false) => head + `
@group(0) @binding(0) var<storage, read> x: array<${first ? "f32" : "vec4<f16>"}>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>; // [9][64]
@group(0) @binding(2) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> st: S;
${main(`
  let T = i32((st.T + ${first ? 0 : F === 32 ? 1 : 3}u) / ${first ? 1 : F === 32 ? 2 : 4}u);
  ${unroll ? `${seq(4).map((c) => `var a${c} = b[l + ${16 * c}u];`).join(" ")}
  ${seq(9).map((k) => `{ let t = i32(g.y) * 2 + ${Math.floor(k / 3) - 1}; let f = i32(g.x) * 2 + ${(k % 3) - 1};
    if (t >= 0 && t < T && f >= 0 && f < ${2 * F}) { let at = u32(t * ${2 * F} + f); ${first ? "let v = x[at];" : ""}
      ${seq(4).map((c) => `a${c} += w[l + ${k * 64 + 16 * c}u] * ${first ? "v" : `vec4<f32>(x[at * 64u + l + ${16 * c}u])`};`).join(" ")} } }`).join("\n  ")}
  let o = (g.y * ${F}u + g.x) * 64u + l;
  ${seq(4).map((c) => `y[o + ${16 * c}u] = vec4<f16>(${first ? `a${c} / (1.0 + exp(-a${c}))` : `a${c}`});`).join(" ")}` : `var a = array<vec4<f32>, 4>(b[l], b[l + 16u], b[l + 32u], b[l + 48u]);
  for (var i = 0; i < 3; i++) { for (var j = 0; j < 3; j++) {
    let t = i32(g.y) * 2 + i - 1; let f = i32(g.x) * 2 + j - 1;
    if (t < 0 || t >= T || f < 0 || f >= ${2 * F}) { continue; }
    let k = u32(i * 3 + j) * 64u + l; let at = u32(t * ${2 * F} + f);
    ${first ? "let v = x[at];" : ""}
    for (var c = 0u; c < 4u; c++) { a[c] += w[k + c * 16u] * ${first ? "v" : "vec4<f32>(x[at * 64u + l + c * 16u])"}; }
  } }
  let o = (g.y * ${F}u + g.x) * 64u + l;
  for (var c = 0u; c < 4u; c++) { y[o + c * 16u] = vec4<f16>(${first ? "a[c] / (1.0 + exp(-a[c]))" : "a[c]"}); }`}
`)}`;

/** Convolution 1D par canal (9 trames) + BatchNorm repliée + SiLU, sur [T, 768]. */
export const dwconv = (int8 = false, wide = false) => head + `
@group(0) @binding(0) var<storage, read> x: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>; // [9][192]
@group(0) @binding(2) var<storage, read> b: array<vec4<f32>>;
${int8 ? out8(5) : "@group(0) @binding(3) var<storage, read_write> y: array<vec4<f16>>;"}
@group(0) @binding(4) var<storage, read> st: S;
${main(`
  ${wide ? "{ let b8 = g.y;" : "for (var b8 = 0u; b8 < 12u; b8++) {"}
    let c = b8 * 16u + l;
    var a = b[c];
    ${wide ? `${seq(9).map((i) => `var f${i} = vec4<f32>(0.0); if (g.x + ${i}u >= 4u && g.x + ${i}u < st.S + 4u) { f${i} = vec4<f32>(x[(g.x + ${i}u - 4u) * 192u + c]); }`).join(" ")}
    ${seq(9).map((i) => `a += w[${i * 192}u + c] * f${i};`).join(" ")}` : `for (var i = 0; i < 9; i++) {
      let t = i32(g.x) + i - 4;
      if (t >= 0 && t < i32(st.S)) { a += w[u32(i) * 192u + c] * vec4<f32>(x[u32(t) * 192u + c]); }
    }`}
    a = a / (1.0 + exp(-a));
    ${int8 ? `let at = g.x * 12u + b8; ${store8("a", "at")}` : "y[g.x * 192u + c] = vec4<f16>(a);"}
  }
`)}`;

/**
 * Découpe une ligne de projections en têtes : RMSNorm par tête, rotation de position (rope), puis rangement.
 * q : [t][tête][D] ; k : [tête][s/16][d/4][s%16] (vec4) ; v : [tête][s][D] (vec2).
 * nq têtes q, puis nk têtes k et nk têtes v. La ligne t est la position base + t.
 */
export const heads = ({ D, nq, nk, rope, cap, eps, gated = false, pos = false, bounded = false }: { D: number; nq: number; nk: number; rope: boolean; cap: number; eps: number; gated?: boolean; pos?: boolean; /** ignorer les lignes au-delà de st.T */ bounded?: boolean }) => head + `
@group(0) @binding(0) var<storage, read> x: array<vec2<f16>>;
@group(0) @binding(1) var<storage, read> nw: array<vec2<f32>>; // poids des normes q puis k
${nq ? `@group(0) @binding(2) var<storage, read_write> qo: array<vec2<f16>>;` : ""}
${nk ? `@group(0) @binding(3) var<storage, read_write> ko: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> vo: array<vec2<f16>>;` : ""}
${rope ? `@group(0) @binding(5) var<storage, read> cs: array<vec2<f32>>; // [position][D/2] (cos, sin)` : ""}
${gated || pos ? `@group(0) @binding(6) var<storage, read> st: S;` : ""}
${main(`
  ${gated ? "if (st.done != 0u) { return; }" : ""}
  let t = g.y; let p = t${pos ? " + st.pos" : ""}; let hd = g.x;${bounded ? " if (t >= st.T) { return; }" : ""}
  let isq = hd < ${nq}u; let row = t * ${((nq + 2 * nk) * D) / 2}u; let at = row + hd * ${D / 2}u;
  var ss = 0.0;
  for (var i = l; i < ${D / 2}u; i += 16u) { let v = vec2<f32>(x[at + i]); ss += dot(v, v); }
  let r = inverseSqrt(subgroupAdd(ss) / ${D}.0 + ${eps});
  let nb = select(${D / 2}u, 0u, isq);
  ${nk ? `let kh = hd - ${nq}u; let kb = (kh * ${cap / 16}u + p / 16u) * ${D / 4}u * 16u + p % 16u;` : ""}
  for (var i = l; i < ${D / 4}u; i += 16u) { // quatre valeurs consécutives par voie
    var y = vec4<f32>(vec2<f32>(x[at + 2u * i]) * nw[nb + 2u * i], vec2<f32>(x[at + 2u * i + 1u]) * nw[nb + 2u * i + 1u]) * r;
    ${rope ? `let j = (i + ${D / 8}u) % ${D / 4}u; // moitié opposée (rotate_half)
    let z = vec4<f32>(vec2<f32>(x[at + 2u * j]) * nw[nb + 2u * j], vec2<f32>(x[at + 2u * j + 1u]) * nw[nb + 2u * j + 1u]) * r;
    let a = p * ${D / 2}u + (4u * i) % ${D / 2}u;
    let c0 = cs[a]; let c1 = cs[a + 1u]; let c2 = cs[a + 2u]; let c3 = cs[a + 3u];
    let sgn = select(1.0, -1.0, i < ${D / 8}u);
    y = y * vec4<f32>(c0.x, c1.x, c2.x, c3.x) + sgn * z * vec4<f32>(c0.y, c1.y, c2.y, c3.y);` : ""}
    let o = vec4<f16>(y);
    ${nq ? `if (isq) { let qb = (t * ${nq}u + hd) * ${D / 2}u + 2u * i; qo[qb] = o.xy; qo[qb + 1u] = o.zw; }` : ""}
    ${nk ? `${nq ? "else " : ""}{ ko[kb + i * 16u] = o; }` : ""}
  }
  ${nk ? `if (!isq) {
    let vb = (kh * ${cap}u + p) * ${D / 2}u; let vi = row + ${(nq + nk)}u * ${D / 2}u + kh * ${D / 2}u;
    for (var i = l; i < ${D / 2}u; i += 16u) { vo[vb + i] = x[vi + i]; }
  }` : ""}
`)}`;

interface AttnSpec { D: number; H: number; rep: number; cap: number; R: number; causal?: boolean; gated?: boolean; /** attnWide : valeurs lues par 16 octets */ v4?: boolean }

/**
 * Attention : R lignes de requêtes d'une tête par groupe de travail. rep têtes q partagent une tête k/v.
 * causal : la ligne à la position p voit les clés 0..p ; sinon les clés 0..S-1.
 */
export const attn = ({ D, H, rep, cap, R, causal = false, gated = false }: AttnSpec) => {
  const rows = seq(R), Q = D / 4, parts = seq(Math.ceil(Q / 16)), pairs = seq(D / 32);
  return head + `
@group(0) @binding(0) var<storage, read> q: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> K: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> V: array<vec2<f16>>;
@group(0) @binding(3) var<storage, read_write> o: array<vec2<f16>>;
@group(0) @binding(4) var<storage, read> st: S;
var<workgroup> sc: array<vec4<f32>, ${cap}>;
${main(`
  ${gated ? "if (st.done != 0u) { return; }" : ""}
  let hd = g.x; let kh = hd / ${rep}u; let r0 = g.y * ${R}u;
  ${causal ? `let last = st.pos + r0 + vec4<u32>(0u, 1u, 2u, 3u); let n = min(last[${R - 1}] + 1u, st.pos + st.T);` : "let n = st.S;"}
  ${rows.flatMap((r) => parts.map((p) => `let q${r}_${p} = q[((r0 + ${r}u) * ${H}u + hd) * ${Q}u + ${16 * p}u + ${Q - 16 * p >= 16 ? "l" : `min(l, ${Q - 16 * p - 1}u)`}];`)).join("\n  ")}
  var mx = vec4<f32>(-1e30);
  let kb = kh * ${(cap / 16) * Q * 16}u + l;
  for (var sb = 0u; sb < (n + 15u) / 16u; sb++) {
    let s = sb * 16u + l;
    ${rows.map((r) => `var a${r} = 0.0h;`).join(" ")}
    let b = kb + sb * ${Q * 16}u;
    ${seq(Q).map((d) => `{ let k = K[b + ${d * 16}u]; ${rows.map((r) => `a${r} += dot(k, subgroupBroadcast(q${r}_${d >> 4}, ${d & 15}u));`).join(" ")} }`).join("\n    ")}
    var v = vec4<f32>(${seq(4).map((r) => (r < R ? `f32(a${r})` : "0.0")).join(", ")}) * ${D ** -0.5};
    ${causal ? "v = select(vec4<f32>(-1e30), v, vec4<u32>(s) <= last);" : "if (s >= n) { v = vec4<f32>(-1e30); }"}
    sc[s] = v; mx = max(mx, v);
  }
  mx = subgroupMax(mx);
  var sum = vec4<f32>(0.0);
  for (var s = l; s < (n + 15u) / 16u * 16u; s += 16u) { let e = exp(sc[s] - mx); sc[s] = e; sum += e; }
  sum = 1.0 / subgroupAdd(sum);
  workgroupBarrier();
  ${rows.flatMap((r) => pairs.map((j) => `var o${r}_${j} = vec2<f32>(0.0);`)).join(" ")}
  let vb = kh * ${(cap * D) / 2}u + l;
  for (var s = 0u; s < n; s++) {
    let e = sc[s]; let b = vb + s * ${D / 2}u;
    ${pairs.map((j) => `{ let v = vec2<f32>(V[b + ${16 * j}u]); ${rows.map((r) => `o${r}_${j} += e[${r}] * v;`).join(" ")} }`).join(" ")}
  }
  ${rows.flatMap((r) => pairs.map((j) => `o[((r0 + ${r}u) * ${H}u + hd) * ${D / 2}u + ${16 * j}u + l] = vec2<f16>(o${r}_${j} * sum[${r}]);`)).join("\n  ")}
`)}`;
};

/** attn() pour le Mali : requêtes et valeurs lues par 16 octets, sans diffusion. Mêmes sommes, dans le même ordre. */
export const attnWide = ({ D, H, rep, cap, R, causal = false, gated = false, v4 = true }: AttnSpec) => {
  const rows = seq(R), Q = D / 4, pairs = seq(D / 32), vec = `vec${R}<f32>`, low = `${vec}(-1e30)`;
  return head + `
@group(0) @binding(0) var<storage, read> q: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> K: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> V: array<${v4 ? "vec4<u32>" : "vec2<f16>"}>;
@group(0) @binding(3) var<storage, read_write> o: array<${v4 ? "vec4<u32>" : "vec2<f16>"}>;
@group(0) @binding(4) var<storage, read> st: S;
var<workgroup> sc: array<${vec}, ${cap}>;
${main(`
  ${gated ? "if (st.done != 0u) { return; }" : ""}
  let hd = g.x; let kh = hd / ${rep}u; let r0 = g.y * ${R}u;
  ${causal ? `let last = st.pos + r0 + vec${R}<u32>(${rows.map((r) => `${r}u`).join(", ")}); let n = min(last[${R - 1}] + 1u, st.pos + st.T);` : "let n = st.S;"}
  var mx = ${low};
  let kb = kh * ${(cap / 16) * Q * 16}u + l;
  for (var sb = 0u; sb < (n + 15u) / 16u; sb++) {
    let s = sb * 16u + l;
    ${rows.map((r) => `var a${r} = 0.0h;`).join(" ")}
    let b = kb + sb * ${Q * 16}u;
    ${seq(Q / 2).map((d) => `{ ${rows.map((r) => `let q${r} = q[((r0 + ${r}u) * ${H}u + hd) * ${Q / 2}u + ${d}u];`).join(" ")}
      let k0 = K[b + ${d * 32}u]; ${rows.map((r) => `a${r} += dot(k0, bitcast<vec4<f16>>(q${r}.xy));`).join(" ")}
      let k1 = K[b + ${d * 32 + 16}u]; ${rows.map((r) => `a${r} += dot(k1, bitcast<vec4<f16>>(q${r}.zw));`).join(" ")} }`).join("\n    ")}
    var v = ${vec}(${rows.map((r) => `f32(a${r})`).join(", ")}) * ${D ** -0.5};
    ${causal ? `v = select(${low}, v, vec${R}<u32>(s) <= last);` : `if (s >= n) { v = ${low}; }`}
    sc[s] = v; mx = max(mx, v);
  }
  mx = subgroupMax(mx);
  var sum = ${vec}(0.0);
  for (var s = l; s < (n + 15u) / 16u * 16u; s += 16u) { let e = exp(sc[s] - mx); sc[s] = e; sum += e; }
  sum = 1.0 / subgroupAdd(sum);
  workgroupBarrier();
  ${v4 ? `if (l >= ${D / 8}u) { return; }
  ${rows.map((r) => `var o${r}_0 = vec4<f32>(0.0); var o${r}_1 = vec4<f32>(0.0);`).join(" ")}
  let vb = kh * ${(cap * D) / 8}u + l;
  for (var s = 0u; s < n; s += 4u) { // quatre clés à la fois : leurs lectures partent ensemble ; poids nuls au-delà de n
    ${seq(4).map((i) => `let e${i} = sc[s + ${i}u]; let w${i} = V[vb + (s + ${i}u) * ${D / 8}u];`).join(" ")}
    ${seq(4).map((i) => `{ let v0 = vec4<f32>(bitcast<vec4<f16>>(w${i}.xy)); let v1 = vec4<f32>(bitcast<vec4<f16>>(w${i}.zw)); ${rows.map((r) => `o${r}_0 += e${i}[${r}] * v0; o${r}_1 += e${i}[${r}] * v1;`).join(" ")} }`).join("\n    ")}
  }
  ${rows.map((r) => `o[((r0 + ${r}u) * ${H}u + hd) * ${D / 8}u + l] = vec4<u32>(bitcast<vec2<u32>>(vec4<f16>(o${r}_0 * sum[${r}])), bitcast<vec2<u32>>(vec4<f16>(o${r}_1 * sum[${r}])));`).join("\n  ")}` : `${rows.flatMap((r) => pairs.map((j) => `var o${r}_${j} = vec2<f32>(0.0);`)).join(" ")}
  let vb = kh * ${(cap * D) / 2}u + l;
  for (var s = 0u; s < n; s++) {
    let e = sc[s]; let b = vb + s * ${D / 2}u;
    ${pairs.map((j) => `{ let v = vec2<f32>(V[b + ${16 * j}u]); ${rows.map((r) => `o${r}_${j} += e[${r}] * v;`).join(" ")} }`).join(" ")}
  }
  ${rows.flatMap((r) => pairs.map((j) => `o[((r0 + ${r}u) * ${H}u + hd) * ${D / 2}u + ${16 * j}u + l] = vec2<f16>(o${r}_${j} * sum[${r}]);`)).join("\n  ")}`}
`)}`;
};

/**
 * heads() pour le Mali, encodeur seulement (rope, 8 têtes q, k et v) : requêtes et clés en int8, une échelle par vecteur.
 * q : [t][tête][16 valeurs] (vec4<u32>) ; k : [tête][s/16][16 valeurs][s%16] ; échelles qs [t][tête], ks [tête][s] ; v comme heads().
 */
export const heads8 = ({ D, H, cap, eps }: { D: number; H: number; cap: number; eps: number }) => head + `
@group(0) @binding(0) var<storage, read> x: array<vec2<f16>>;
@group(0) @binding(1) var<storage, read> nw: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> qo: array<u32>;
@group(0) @binding(3) var<storage, read_write> ko: array<u32>;
@group(0) @binding(4) var<storage, read_write> vo: array<vec2<f16>>;
@group(0) @binding(5) var<storage, read> cs: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> scales: array<f32>; // qs puis ks
${main(`
  let t = g.y; let hd = g.x % ${H}u; let isq = g.x < ${H}u; let row = t * ${(3 * H * D) / 2}u; let at = row + g.x * ${D / 2}u;
  var ss = 0.0;
  for (var i = l; i < ${D / 2}u; i += 16u) { let v = vec2<f32>(x[at + i]); ss += dot(v, v); }
  let r = inverseSqrt(subgroupAdd(ss) / ${D}.0 + ${eps}); let nb = select(${D / 2}u, 0u, isq);
  var ys: array<vec4<f32>, ${Math.ceil(D / 64)}>; var m = 1e-20;
  for (var i = l; i < ${D / 4}u; i += 16u) {
    let j = (i + ${D / 8}u) % ${D / 4}u;
    let y = vec4<f32>(vec2<f32>(x[at + 2u * i]) * nw[nb + 2u * i], vec2<f32>(x[at + 2u * i + 1u]) * nw[nb + 2u * i + 1u]);
    let z = vec4<f32>(vec2<f32>(x[at + 2u * j]) * nw[nb + 2u * j], vec2<f32>(x[at + 2u * j + 1u]) * nw[nb + 2u * j + 1u]);
    let a = t * ${D / 2}u + (4u * i) % ${D / 2}u; let c0 = cs[a]; let c1 = cs[a + 1u]; let c2 = cs[a + 2u]; let c3 = cs[a + 3u];
    let v = (y * vec4<f32>(c0.x, c1.x, c2.x, c3.x) + select(1.0, -1.0, i < ${D / 8}u) * z * vec4<f32>(c0.y, c1.y, c2.y, c3.y)) * r;
    ys[i / 16u] = v; let n = abs(v); m = max(m, max(max(n.x, n.y), max(n.z, n.w)));
  }
  m = subgroupMax(m);
  for (var i = l; i < ${D / 4}u; i += 16u) {
    let v = pack4xI8(vec4<i32>(round(ys[i / 16u] * (127.0 / m))));
    if (isq) { qo[(t * ${H}u + hd) * ${D / 4}u + i] = v; } else { ko[(hd * ${cap / 16}u + t / 16u) * ${(D / 4) * 16}u + (i / 4u) * 64u + (t % 16u) * 4u + i % 4u] = v; }
  }
  if (l == 0u) { scales[select(${H * cap}u + hd * ${cap}u + t, t * ${H}u + hd, isq)] = m / 127.0; }
  if (!isq) {
    let vb = (hd * ${cap}u + t) * ${D / 2}u; let vi = row + ${H * D}u + hd * ${D / 2}u;
    for (var i = l; i < ${D / 2}u; i += 16u) { vo[vb + i] = x[vi + i]; }
  }
`)}`;
/**
 * Attention en deux opérations : poids de R requêtes d'une tête [tête][requête][clé] (f16), à partir des requêtes et clés int8
 * de heads8. Sans mémoire de groupe : les scores passent par le tampon de sortie, chaque voie ne relisant que les siens. Pas de
 * retrait du maximum : après la norme des requêtes et des clés, l'exponentielle tient largement en f32.
 */
export const attnScore = ({ D, H, cap, R }: AttnSpec) => {
  const rows = seq(R), Q = D / 16;
  return head + `
@group(0) @binding(0) var<storage, read> q: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> K: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> w: array<f16>;
@group(0) @binding(3) var<storage, read> st: S;
@group(0) @binding(4) var<storage, read> scales: array<f32>;
${main(`
  let hd = g.x; let r0 = g.y * ${R}u; let n = st.S; let blocks = (n + 15u) / 16u;
  let kb = hd * ${cap * Q}u + l; let wb = (hd * ${cap}u + r0) * ${cap}u + l; let ks = ${H * cap}u + hd * ${cap}u + l;
  ${rows.map((r) => `let c${r} = scales[(r0 + ${r}u) * ${H}u + hd] * ${D ** -0.5}; var z${r} = 0.0;`).join(" ")}
  for (var sb = 0u; sb < blocks; sb++) {
    ${rows.map((r) => `var a${r} = 0i;`).join(" ")}
    ${seq(Q).map((d) => `{ let k = K[kb + (sb * ${Q}u + ${d}u) * 16u]; ${rows.map((r) => `let v${r} = q[((r0 + ${r}u) * ${H}u + hd) * ${Q}u + ${d}u];`).join(" ")}
      ${seq(4).map((i) => rows.map((r) => `a${r} += dot4I8Packed(k[${i}], v${r}[${i}]);`).join(" ")).join(" ")} }`).join("\n    ")}
    let c = scales[ks + sb * 16u];
    if (sb * 16u + l < n) { ${rows.map((r) => `let s${r} = f32(a${r}) * c * c${r}; z${r} += exp(s${r}); w[wb + ${r * cap}u + sb * 16u] = f16(s${r});`).join(" ")} }
  }
  ${rows.map((r) => `z${r} = 1.0 / subgroupAdd(z${r});`).join(" ")}
  for (var sb = 0u; sb < blocks; sb++) {
    let used = sb * 16u + l < n; let at = wb + sb * 16u;
    ${rows.map((r) => `w[at + ${r * cap}u] = select(0.0h, f16(exp(f32(w[at + ${r * cap}u])) * z${r}), used);`).join(" ")}
  }
`)}`;
};
/** Suite d'attnScore : R requêtes d'une tête, 32 valeurs de sortie par groupe ; poids lus par 4 ou 8 clés (step). */
export const attnMix = ({ D, H, cap, R, step = 8 }: AttnSpec & { step?: number }) => {
  const rows = seq(R), P = D / 32;
  return head + `
@group(0) @binding(0) var<storage, read> w: array<vec${step / 2}<u32>>;
@group(0) @binding(1) var<storage, read> V: array<vec2<f16>>;
@group(0) @binding(2) var<storage, read_write> o: array<vec2<f16>>;
@group(0) @binding(3) var<storage, read> st: S;
${main(`
  let hd = g.x / ${P}u; let j = (g.x % ${P}u) * 16u + l; let r0 = g.y * ${R}u;
  let vb = hd * ${(cap * D) / 2}u + j; let wb = (hd * ${cap}u + r0) * ${cap / step}u;
  ${rows.map((r) => `var o${r} = vec2<f32>(0.0);`).join(" ")}
  for (var s = 0u; s < (st.S + ${step - 1}u) / ${step}u; s++) {
    let b = vb + s * ${(step * D) / 2}u;
    ${rows.map((r) => `let e${r} = w[wb + ${(r * cap) / step}u + s];`).join(" ")}
    ${seq(step / 4).map((p) => `{ ${rows.map((r) => `let f${r} = vec4<f32>(bitcast<vec4<f16>>(e${r}.${p ? "zw" : "xy"}));`).join(" ")}
      ${seq(4).map((i) => `{ let v = vec2<f32>(V[b + ${((p * 4 + i) * D) / 2}u]); ${rows.map((r) => `o${r} += f${r}[${i}] * v;`).join(" ")} }`).join(" ")} }`).join("\n    ")}
  }
  ${rows.map((r) => `o[((r0 + ${r}u) * ${H}u + hd) * ${D / 2}u + j] = vec2<f16>(o${r});`).join("\n  ")}
`)}`;
};

/** x[t] = plongement du jeton toks[pos + t], lu dans la matrice de sortie (poids liés). */
export const embed = (E: number, wide = false) => head + `
@group(0) @binding(0) var<storage, read> toks: array<u32>;
@group(0) @binding(1) var<storage, read> q: array<u32>;
@group(0) @binding(2) var<storage, read> sb: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> st: S;
${main(`
  let t = toks[st.pos + g.x]; let b = (t / 16u) * ${(E / 4) * SG}u + t % 16u${wide ? " * 4u" : ""};
  for (var k = l; k < ${E / 4}u; k += 16u) { x[g.x * ${E / 4}u + k] = vec4<f32>(unpack4xI8(q[b + ${wide ? "(k / 4u) * 64u + k % 4u" : "k * 16u"}])) * sb[t].x; }
`)}`;

/** Plus grande des valeurs y[b + i] de la voie (m) et son rang (at), par colonnes de vec4 et huit lectures à la fois. */
const largest = (V: number) => `var tops = vec4<f32>(-1e30); var where = vec4<u32>(0u);
  ${sweep(V, (i) => `y[b + ${i}]`, (v, i) => `where = select(where, vec4<u32>(${i}), ${v} > tops); tops = max(tops, ${v});`)}
  for (var c = 0u; c < 4u; c++) { if (tops[c] > m || (tops[c] == m && where[c] * 4u + c < at)) { m = tops[c]; at = where[c] * 4u + c; } }`.replaceAll("where", "spot");
/**
 * Choix glouton de la ligne t. pred[pos + t] reçoit le jeton prédit après la position pos + t.
 * Vérification : st.b porte la marge (f32) sous laquelle le jeton du brouillon est préféré.
 * from : rang de la première ligne de y (logits calculés par blocs).
 * step : décodage jeton par jeton ; le choix devient l'entrée suivante, la position avance, la fin arrête tout.
 */
export const argmax = (V: number, step: boolean, wide = false, from = 0) => head + `
@group(0) @binding(0) var<storage, read> y: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> pred: array<u32>;
@group(0) @binding(2) var<storage, read_write> st: S;
@group(0) @binding(3) var<storage, ${step ? "read_write" : "read"}> toks: array<u32>;
${main(`
    let b = g.x * ${V / 4}u; let row = g.x + ${from}u; var m = -1e30; var at = 0u;
  ${wide ? largest(V) : `for (var i = l; i < ${V / 4}u; i += 16u) {
    let v = y[b + i];
    for (var c = 0u; c < 4u; c++) { if (v[c] > m) { m = v[c]; at = i * 4u + c; } }
  }`}
  let top = subgroupMax(m); ${step ? "let" : "var"} t = subgroupMin(select(0xffffffffu, at, m == top));
  ${step ? "" : `// jeton du brouillon presque aussi probable que le premier choix : on le garde (marge nulle : choix exact)
  if (row + 1u < st.T) { let d = toks[st.pos + row + 1u]; let margin = bitcast<f32>(st.b); if (margin > 0.0 && top - y[b + d / 4u][d % 4u] <= margin) { t = d; } }`}
  if (l == 0u${step ? " && st.done == 0u" : ""}) {
    pred[st.pos + row] = t;
    ${step ? "toks[st.pos + 1u] = t; if (t == st.eos) { st.done = 1u; } else { st.pos += 1u; }" : ""}
  }
`)}`;

/** Choix par trame de la tête de brouillon : jeton le plus probable, ou none pour « rien » (score à part, w·h + w[1024]). ids : jeton de chaque colonne. */
export const pick = (V: number, W: number, none: number) => head + `
@group(0) @binding(0) var<storage, read> y: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> h: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> best: array<u32>;
@group(0) @binding(4) var<storage, read> ids: array<u32>;
${main(`
  let b = g.x * ${V / 4}u; var m = -1e30; var at = 0u; var e = 0.0;
  ${largest(V)}
  for (var i = l; i < ${W / 4}u; i += 16u) { e += dot(vec4<f32>(h[g.x * ${W / 4}u + i]), w[i]); }
  let top = subgroupMax(m); let t = subgroupMin(select(0xffffffffu, at, m == top)); let blank = subgroupAdd(e) + w[${W / 4}].x;
  if (l == 0u) { best[g.x] = select(ids[t], ${none}u, blank >= top); }
`)}`;
const DRAFT = `struct S { T: u32, S: u32, pos: u32, plen: u32, done: u32, eos: u32, a: u32, b: u32 }
// t : jetons devinés ; at : rang du prochain à proposer ; row[j] : écarts entre les jetons sûrs et les j premiers devinés, connus jusqu'à hi ; given : jetons d'une lecture précédente, vérifiés en entier par la première passe
struct Draft { len: u32, at: u32, hi: u32, given: u32, t: array<u32, ${SMAX}>, row: array<u32, ${SMAX + 1}> }
`;
/** Brouillon : choix par trame, répétitions fondues et « rien » retirés ; complète la première passe après l'invite. first : lignes de cette passe.
 * Si st.T jetons d'une lecture précédente sont déjà après l'invite, ils remplacent le début du brouillon, là où ils collent le mieux (distance d'édition). */
export const collapse = (V: number, first: number) => DRAFT + `
@group(0) @binding(0) var<storage, read> best: array<u32>;
@group(0) @binding(1) var<storage, read_write> d: Draft;
@group(0) @binding(2) var<storage, read_write> toks: array<u32>;
@group(0) @binding(3) var<storage, read_write> st: S;
@compute @workgroup_size(1) fn main() {
  var last = ${V}u; var n = 0u;
  for (var i = 0u; i < st.S; i++) { let t = best[i]; if (t != last && t != ${V}u) { d.t[n] = t; n++; } last = t; }
  d.len = n; d.at = 0u; d.hi = 0u; d.row[0] = 0u;
  d.given = st.T;
  if (st.T > 0u) {
    for (var j = 0u; j <= n; j++) { d.row[j] = j; }
    for (var g = 0u; g < st.T; g++) {
      let t = toks[st.plen + g]; var diag = d.row[0]; var left = diag + 1u; d.row[0] = left;
      for (var j = 1u; j <= n; j++) { let up = d.row[j]; left = min(diag + select(1u, 0u, d.t[j - 1u] == t), min(up, left) + 1u); d.row[j] = left; diag = up; }
    }
    var at = 0u;
    for (var j = 1u; j <= n; j++) { if (d.row[j] <= d.row[at]) { at = j; } }
    let rest = min(n - at, ${SMAX}u - st.T);
    for (var j = 0u; j < rest; j++) { if (st.T > at) { d.t[st.T + rest - 1u - j] = d.t[at + rest - 1u - j]; } else { d.t[st.T + j] = d.t[at + j]; } }
    for (var g = 0u; g < st.T; g++) { d.t[g] = toks[st.plen + g]; }
    d.len = st.T + rest; d.row[0] = 0u; st.T += st.plen; return;
  }
  let k = min(n, ${first}u - st.plen);
  for (var j = 0u; j < k; j++) { toks[st.plen + j] = d.t[j]; }
  st.T = st.plen + k;
}`;
/**
 * Après une passe (fix : à partir de combien de lignes après l'écart le choix du modèle remplace le brouillon) : garde les jetons du brouillon que le modèle aurait choisis et son choix suivant, puis prépare la passe
 * d'après. Le brouillon reprend là où il colle le mieux à tous les jetons sûrs (distance d'édition, calculée près de l'endroit courant).
 */
export const advance = (rows: number, cap: number, fix = 0) => DRAFT + `
@group(0) @binding(0) var<storage, read> pred: array<u32>;
@group(0) @binding(1) var<storage, read_write> d: Draft;
@group(0) @binding(2) var<storage, read_write> toks: array<u32>;
@group(0) @binding(3) var<storage, read_write> st: S;
@compute @workgroup_size(1) fn main() {
  if (st.done != 0u) { return; }
  let end = st.pos + st.T; let first = max(st.pos, st.plen - 1u); var i = first;
  while (i + 1u < end && pred[i] == toks[i + 1u]) { i++; }
  st.a += 1u;
  if (i + 1u < ${cap}u) { toks[i + 1u] = pred[i]; }
  if (pred[i] == st.eos) { st.done = 1u; st.pos = i; return; }
  st.pos = i + 1u;
  ${fix ? `// plus loin dans la même passe, le choix du modèle vaut mieux que le brouillon, même après un jeton faux
  for (var k = i + ${fix}u; k + 1u < end; k++) { if (pred[k] != st.eos) { d.t[d.at + k - first] = pred[k]; } }` : ""}
  let lo = max(1u, max(d.at, 16u) - 16u); let hi = max(d.hi, min(d.len, d.at + max(${rows}u, d.given) + 24u));
  d.given = 0u;
  for (var n = first; n <= i; n++) {
    let t = pred[n]; var diag = d.row[lo - 1u]; var left = diag + 1u; d.row[lo - 1u] = left; var up = diag;
    for (var j = lo; j <= hi; j++) {
      up = select(up + 1u, d.row[j], j <= d.hi);
      left = min(diag + select(1u, 0u, d.t[j - 1u] == t), min(up, left) + 1u);
      d.row[j] = left; diag = up;
    }
    d.hi = hi;
  }
  var at = lo - 1u;
  for (var j = lo; j <= hi; j++) { if (d.row[j] <= d.row[at]) { at = j; } }
  let k = min(min(${rows - 1}u, d.len - at), ${cap - 2}u - min(st.pos, ${cap - 2}u));
  for (var j = 0u; j < k; j++) { toks[st.pos + 1u + j] = d.t[at + j]; }
  d.at = at; st.T = k + 1u;
}`;

/** attn() pour une seule requête : `split` sous-groupes se partagent les clés, puis leurs sommes sont réunies. */
export const attn1 = ({ D, H, rep, cap, causal = false, split = 4 }: { D: number; H: number; rep: number; cap: number; causal?: boolean; split?: number }) => {
  const Q = D / 4, pairs = seq(D / 32);
  return head + `
@group(0) @binding(0) var<storage, read> q: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> K: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> V: array<vec2<f16>>;
@group(0) @binding(3) var<storage, read_write> o: array<vec2<f16>>;
@group(0) @binding(4) var<storage, read> st: S;
var<workgroup> sc: array<f32, ${cap}>;
var<workgroup> tops: array<f32, ${split}>;
var<workgroup> sums: array<f32, ${split}>;
var<workgroup> outs: array<array<array<vec2<f32>, 16>, ${pairs.length}>, ${split}>;
${main(`
  if (st.done != 0u) { return; }
  let hd = g.x; let kh = hd / ${rep}u; let n = ${causal ? "st.pos + 1u" : "st.S"}; let blocks = (n + 15u) / 16u;
  let q0 = q[hd * ${Q}u + l]; let q1 = q[hd * ${Q}u + 16u + l];
  var mx = -1e30; let kb = kh * ${(cap / 16) * Q * 16}u + l;
  for (var sb = part; sb < blocks; sb += ${split}u) {
    let b = kb + sb * ${Q * 16}u; var a = 0.0h; let s = sb * 16u + l;
    ${seq(Q).map((d) => `a += dot(K[b + ${d * 16}u], subgroupBroadcast(q${d >> 4}, ${d & 15}u));`).join("\n    ")}
    let v = select(-1e30, f32(a) * ${D ** -0.5}, s < n);
    sc[s] = v; mx = max(mx, v);
  }
  let m1 = subgroupMax(mx); if (subgroupElect()) { tops[part] = m1; }
  workgroupBarrier();
  var top = tops[0]; for (var i = 1u; i < ${split}u; i++) { top = max(top, tops[i]); }
  ${pairs.map((j) => `var o${j} = vec2<f32>(0.0);`).join(" ")} var sum = 0.0;
  let vb = kh * ${(cap * D) / 2}u + l;
  for (var sb = part; sb < blocks; sb += ${split}u) {
    for (var s = sb * 16u; s < min(n, sb * 16u + 16u); s++) {
      let e = exp(sc[s] - top); sum += e; let b = vb + s * ${D / 2}u;
      ${pairs.map((j) => `o${j} += e * vec2<f32>(V[b + ${16 * j}u]);`).join(" ")}
    }
  }
  ${pairs.map((j) => `outs[part][${j}][l] = o${j};`).join(" ")} if (subgroupElect()) { sums[part] = sum; }
  workgroupBarrier();
  if (part != 0u) { return; }
  for (var i = 1u; i < ${split}u; i++) { sum += sums[i]; ${pairs.map((j) => `o${j} += outs[i][${j}][l];`).join(" ")} }
  ${pairs.map((j) => `o[hd * ${D / 2}u + ${16 * j}u + l] = vec2<f16>(o${j} / sum);`).join("\n  ")}
`, split)}`;
};

// --- spectre sur la puce (src/mel.ts donne la définition) : trames de 400 points tous les 160, 257 fréquences, 128 bandes

/** Préaccentuation ; l'audio commence 200 échantillons après le début du tampon, zéros autour. st.a : nombre d'échantillons. */
export const emphasis = head + `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> st: S;
@compute @workgroup_size(160) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x; var v = 0.0;
  if (i >= 200u && i < st.a + 200u) { v = x[i] - 0.97 * x[i - 1u]; }
  y[i] = v;
}`;
/** Colonnes de la transformée : 257 fréquences, arrondies à 17 blocs de 16. */
export const DFT = 272;
/** Puissance par fréquence de 4 trames ; m : fenêtre x (cos, sin), rangée [bloc][4 points][cos ou sin][voie] (vec4). */
export const dft = head + `
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> m: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
${main(`
  let f = g.x * 4u; let b = g.y * 3200u + l;
  ${seq(4).map((r) => `var c${r} = 0.0; var s${r} = 0.0;`).join(" ")}
  for (var i = 0u; i < 100u; i++) {
    let c = m[b + i * 32u]; let s = m[b + i * 32u + 16u];
    ${seq(4).map((r) => `{ let v = x[(f + ${r}u) * 40u + i]; c${r} += dot(v, c); s${r} += dot(v, s); }`).join(" ")}
  }
  ${seq(4).map((r) => `y[(f + ${r}u) * ${DFT}u + g.y * 16u + l] = c${r} * c${r} + s${r} * s${r};`).join(" ")}
`)}`;
/** Bandes en logarithme ; w : filtres rangés [bloc de 16 bandes][4 fréquences][voie] (vec4). */
export const bands = head + `
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
${main(`
  var a = 0.0; let b = g.y * ${DFT * 4}u + l;
  for (var i = 0u; i < ${DFT / 4}u; i++) { a += dot(x[g.x * ${DFT / 4}u + i], w[b + i * 16u]); }
  y[g.x * 128u + g.y * 16u + l] = log(a + ${2 ** -24});
`)}`;
/** Moyenne et inverse de l'écart-type de chaque bande sur tout l'extrait : 64 bandes par groupe. */
export const spread = head + `
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> st: S;
${main(`
  let b = g.x * 16u + l; var mean = vec4<f32>(0.0); var ss = vec4<f32>(0.0);
  for (var f = 0u; f < st.T; f++) { mean += x[f * 32u + b]; }
  mean /= f32(st.T);
  for (var f = 0u; f < st.T; f++) { let d = x[f * 32u + b] - mean; ss += d * d; }
  y[b] = mean; y[b + 32u] = 1.0 / (sqrt(ss / f32(st.T - 1u)) + 1e-5);
`)}`;
/** Bandes centrées et réduites, une trame par groupe. */
export const center = head + `
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f32>>;
${main("for (var b = l; b < 32u; b += 16u) { y[g.x * 32u + b] = (x[g.x * 32u + b] - w[b]) * w[b + 32u]; }")}`;
