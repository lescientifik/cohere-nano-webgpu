// Page de démonstration : dictée en temps réel, puis retouche du texte par un modèle en ligne choisi par l'utilisateur.
import type { Sentence } from "../src/live.ts";
import type { FromWorker, ToWorker } from "../src/worker.ts";
import { ModelPicker } from "./combo.ts";
import { complete, listModels } from "./llm.ts";
import type { Keys, ModelInfo, Turn } from "./llm.ts";

// --- où sont les poids : à côté de la page s'il y en a (models/nano8), sinon sur Hugging Face, gardés ensuite dans le cache
const HF = "https://huggingface.co/lescientifik/cohere-transcribe-2-nano-webgpu-int8/resolve/main/";
const CACHE = "poids-webgpu-int8-v1";
const base = new URL("../", import.meta.url).href;
const local = !new URLSearchParams(location.search).has("hf") && (await fetch(`${base}models/nano8/model.json`, { method: "HEAD" }).then((r) => r.ok, () => false));
const weights = local ? `${base}models/nano8/` : HF;

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const mic = $<HTMLButtonElement>("mic"), label = $("label"), status = $("status"), live = $("live"), transcript = $<HTMLTextAreaElement>("transcript");
const copy = $<HTMLButtonElement>("copy"), clear = $<HTMLButtonElement>("clear"), setup = $("setup"), setupText = $("setupText"), loadBtn = $<HTMLButtonElement>("load"), bar = $<HTMLProgressElement>("bar");
const promptsNav = $("prompts"), result = $("result"), resultTitle = $("resultTitle"), resultModel = $("resultModel"), output = $<HTMLTextAreaElement>("output"), resultError = $("resultError");
const halt = $<HTMLButtonElement>("halt"), copyResult = $<HTMLButtonElement>("copyResult"), edit = $<HTMLButtonElement>("edit"), thread = $("thread");
const follow = $<HTMLFormElement>("follow"), instruction = $<HTMLTextAreaElement>("instruction");
const settings = $<HTMLDialogElement>("settings"), editor = $<HTMLDialogElement>("editor");

// --- réglages, dans le stockage local du navigateur
interface Prompt { id: string; name: string; model: ModelInfo; text: string }
const saved = {
  get<T>(key: string, fallback: T): T { try { const v = localStorage.getItem(`dictee.${key}`); return v === null ? fallback : (JSON.parse(v) as T); } catch { return fallback; } },
  set(key: string, value: unknown) { localStorage.setItem(`dictee.${key}`, JSON.stringify(value)); },
};
const DEFAULT_SHORTCUT = "Ctrl+Space";
/** Langues du modèle (liste d'earshot) ; « auto » laisse le modèle reconnaître la langue de chaque phrase. */
const LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];
const languageName = (code: string) => { const n = new Intl.DisplayNames(["fr"], { type: "language" }).of(code) ?? code; return n[0].toUpperCase() + n.slice(1); };
const spoken = (): string | null => { const l = saved.get("language", "fr"); return LANGUAGES.includes(l) ? l : null; };
let keys = saved.get<Keys>("keys", {}), prompts = saved.get<Prompt[]>("prompts", []), shortcut = saved.get("shortcut", DEFAULT_SHORTCUT);

// --- raccourcis : une combinaison s'écrit "Ctrl+Alt+Shift+Meta+Touche"
const KEY_NAMES: Record<string, string> = { Space: "Espace", Enter: "Entrée", Backquote: "²", Ctrl: "Ctrl", Alt: "Alt", Shift: "Maj", Meta: "Win" };
function combo(e: KeyboardEvent): string {
  const key = e.code.replace(/^Key|^Digit/, "");
  return [e.ctrlKey && "Ctrl", e.altKey && "Alt", e.shiftKey && "Shift", e.metaKey && "Meta", key].filter(Boolean).join("+");
}
const pretty = (c: string) => c.split("+").map((k) => KEY_NAMES[k] ?? k).join(" + ");
const kbd = (c: string) => c.split("+").map((k) => `<kbd>${KEY_NAMES[k] ?? k}</kbd>`).join(" ");

// --- fil de calcul
const worker = new Worker(new URL("../src/worker.ts", import.meta.url), { type: "module" });
const send = (m: ToWorker, transfer: Transferable[] = []) => worker.postMessage(m, transfer);

type State = "idle" | "loading" | "ready" | "starting" | "live" | "stopping" | "dead";
let state: State = "idle", note = "";
function set(s: State, text = "") {
  state = s; note = text;
  mic.disabled = !(s === "ready" || s === "live");
  mic.classList.toggle("on", s === "live" || s === "stopping");
  mic.setAttribute("aria-pressed", String(s === "live"));
  mic.setAttribute("aria-label", s === "live" ? "Arrêter la dictée" : "Dicter");
  label.textContent = { idle: "Modèle à charger", loading: "Chargement…", ready: "Prêt à dicter", starting: "Ouverture du micro…", live: "J'écoute…", stopping: "Fin de la phrase…", dead: "Indisponible" }[s];
  status.innerHTML = "";
  if (text) status.textContent = text;
  else if (s === "ready") status.innerHTML = `Cliquez ou appuyez sur ${kbd(shortcut)} · ${spoken() ? languageName(spoken()!) : "langue détectée automatiquement"}`;
  else if (s === "live") status.innerHTML = `Parlez ; ${kbd(shortcut)} ou <kbd>Échap</kbd> pour arrêter`;
  if (s !== "live") mic.style.setProperty("--lvl", "1");
  for (const b of document.querySelectorAll<HTMLButtonElement>(".micro")) {
    b.disabled = !(s === "ready" || (s === "live" && target?.kind === "field" && target.button === b));
    b.classList.toggle("on", (s === "live" || s === "stopping") && target?.kind === "field" && target.button === b);
  }
  buttons();
}

// --- où va le texte dicté : la feuille principale, ou un champ (consigne, nouvelle instruction)
type Target = { kind: "main"; prefix: string } | { kind: "field"; el: HTMLTextAreaElement; button?: HTMLButtonElement; before: string; after: string };
let target: Target | undefined, finals: Sentence[] = [], tentative = "";
const said = () => [...finals.map((f) => f.text), tentative].filter(Boolean).join(" ");

function show() {
  if (!target) return;
  if (target.kind === "main") {
    const done = document.createTextNode(target.prefix + finals.map((f) => f.text).join(" ") + (finals.length && tentative ? " " : "")), tail = document.createElement("span");
    tail.className = "tentative"; tail.textContent = tentative;
    live.replaceChildren(...(target.prefix || finals.length || tentative ? [done, tail] : []));
  } else target.el.value = target.before + said() + target.after;
}

function aim(el?: HTMLTextAreaElement, button?: HTMLButtonElement): Target {
  if (!el) {
    const prefix = transcript.value.trim() ? `${transcript.value.trimEnd()}\n\n` : "";
    live.hidden = false; transcript.hidden = true;
    return { kind: "main", prefix };
  }
  const a = el.selectionStart ?? el.value.length, b = el.selectionEnd ?? a;
  let before = el.value.slice(0, a), after = el.value.slice(b);
  if (before && !/\s$/.test(before)) before += " ";
  if (after && !/^[\s.,;:!?)]/.test(after)) after = ` ${after}`;
  return { kind: "field", el, button, before, after };
}

function settle() {
  if (!target) return;
  if (target.kind === "main") {
    transcript.value = target.prefix + finals.map((f) => f.text).join(" ");
    live.hidden = true; transcript.hidden = false; live.replaceChildren();
    if (saved.get("autocopy", false) && finals.length) void toClipboard(transcript.value, copy);
  } else {
    const { el, before } = target, text = finals.map((f) => f.text).join(" ");
    el.value = target.before + text + target.after;
    el.focus(); el.setSelectionRange(before.length + text.length, before.length + text.length);
    el.dispatchEvent(new Event("input", { bubbles: true }));
  }
  target = undefined; finals = []; tentative = "";
}

// --- micro : le fil audio envoie ses blocs droit au fil de calcul
const WORKLET = `registerProcessor("capture", class extends AudioWorkletProcessor {
  constructor() { super(); this.b = new Float32Array(512); this.n = 0; this.port.onmessage = (e) => { this.out = e.data; }; }
  process([input]) {
    const x = input[0];
    if (x && this.out) for (let i = 0; i < x.length; i++) { this.b[this.n++] = x[i]; if (this.n === 512) { this.out.postMessage(this.b); this.n = 0; } }
    return true;
  }
});`;
let ctx: AudioContext | undefined, stream: MediaStream | undefined;
async function start(el?: HTMLTextAreaElement, button?: HTMLButtonElement) {
  if (state !== "ready") return;
  target = aim(el, button); finals = []; tentative = ""; show();
  set("starting");
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true } });
    ctx = new AudioContext({ sampleRate: 16000 });
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" }));
    await ctx.audioWorklet.addModule(url); URL.revokeObjectURL(url);
    const node = new AudioWorkletNode(ctx, "capture", { numberOfOutputs: 0, channelCount: 1, channelCountMode: "explicit" }), pipe = new MessageChannel();
    send({ type: "start", audio: pipe.port2, mode: "verbatim", pace: saved.get("fast", true) ? "rapide" : "discret", language: spoken() }, [pipe.port2]);
    node.port.postMessage(pipe.port1, [pipe.port1]);
    ctx.createMediaStreamSource(stream).connect(node);
    stream.getAudioTracks()[0].onended = () => { if (state === "live") stop("Le micro a été débranché."); };
    set("live");
  } catch (e) {
    release(); settle();
    const name = (e as DOMException).name;
    set("ready", name === "NotAllowedError" ? "Micro refusé : autorisez-le avec l'icône à gauche de l'adresse, puis réessayez." : name === "NotFoundError" ? "Aucun micro trouvé." : `Le micro ne s'ouvre pas : ${(e as Error).message}`);
  }
}
function release() { stream?.getTracks().forEach((t) => t.stop()); void ctx?.close(); stream = ctx = undefined; }
let parting = "";
function stop(why = "") { if (state !== "live") return; parting = why; release(); set("stopping"); send({ type: "stop" }); }
function toggle(el?: HTMLTextAreaElement, button?: HTMLButtonElement) { if (state === "live") stop(); else void start(el, button); }

mic.onclick = () => toggle();
for (const b of document.querySelectorAll<HTMLButtonElement>(".micro")) {
  b.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><rect x="9" y="2.5" width="6" height="12" rx="3" fill="currentColor"/><path d="M5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21"/></svg>';
  b.onclick = () => toggle($<HTMLTextAreaElement>(b.dataset.for!), b);
}

worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
  switch (data.type) {
    case "progress": {
      const done = data.got >= data.total;
      if (downloading) { bar.max = data.total; bar.value = data.got; setupText.textContent = done ? "Préparation de la carte graphique…" : `Téléchargement du modèle : ${Math.round(data.got / 1e6)} / ${Math.round(data.total / 1e6)} Mo`; }
      else status.textContent = done ? "Préparation de la carte graphique…" : `Lecture du modèle enregistré : ${Math.round((100 * data.got) / data.total)} %`;
      break;
    }
    case "ready": setup.hidden = true; set("ready"); break;
    case "text": finals = data.finals; tentative = data.tentative; show(); break;
    case "level": if (state === "live") { mic.style.setProperty("--lvl", (1 + 0.45 * Math.min(1, Math.max(0, 1 + Math.log10(data.rms + 1e-6) / 3.2))).toFixed(3)); mic.classList.toggle("speech", data.speech); } break;
    case "stopped": settle(); set("ready", parting); parting = ""; break;
    case "error":
      if (data.fatal) { release(); settle(); setup.hidden = false; loadBtn.hidden = true; bar.hidden = true; setupText.textContent = `Le modèle ne peut pas tourner ici : ${data.message}.`; set("dead"); }
      else status.textContent = `Erreur pendant la transcription : ${data.message}`;
  }
};
worker.onerror = (e) => set("dead", `Le fil de calcul s'est arrêté : ${e.message}. Rechargez la page.`);
addEventListener("beforeunload", (e) => { if (state === "live") e.preventDefault(); });

/** downloading : premier téléchargement, avec la carte et sa barre ; sinon lecture du cache, discrète, sous le micro. */
let downloading = false;
function load(download = true) {
  downloading = download;
  loadBtn.hidden = true; bar.hidden = !download; setup.hidden = !download;
  setupText.textContent = "Téléchargement du modèle…";
  void navigator.storage?.persist?.().catch(() => false); // demande à garder les poids même si le disque se remplit
  set("loading", download ? "" : "Lecture du modèle enregistré…");
  send({ type: "load", base, model: weights, cache: local ? undefined : CACHE });
}
loadBtn.onclick = () => load();

async function boot() {
  if (!("gpu" in navigator)) { setup.hidden = false; loadBtn.hidden = true; setupText.textContent = "Ce navigateur n'a pas WebGPU. Ouvrez la page dans Chrome ou Edge récents, sur ordinateur."; set("dead"); return; }
  const cached = !local && "caches" in self && !!(await (await caches.open(CACHE)).match(`${weights}model.bin`).catch(() => undefined));
  if (local || cached) load(false);
  else { setup.hidden = false; set("idle", "Chargez le modèle pour commencer."); }
}

// --- feuille de dictée
async function toClipboard(text: string, button: HTMLButtonElement) {
  await navigator.clipboard.writeText(text);
  const was = button.textContent; button.textContent = "Copié ✓"; setTimeout(() => { button.textContent = was; }, 1400);
}
function buttons() {
  const busy = state === "live" || state === "starting" || state === "stopping";
  const empty = !transcript.value.trim();
  copy.disabled = empty || (busy && target?.kind === "main");
  clear.disabled = copy.disabled;
  for (const b of promptsNav.querySelectorAll<HTMLButtonElement>(".chip")) b.disabled = empty || (busy && target?.kind === "main");
}
transcript.addEventListener("input", buttons);
copy.onclick = () => void toClipboard(transcript.value, copy);
clear.onclick = () => { transcript.value = ""; buttons(); transcript.focus(); };

// --- consignes : boutons sous la dictée
function renderPrompts() {
  const chips = prompts.map((p, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "chip"; b.title = `${p.model.name} — ${p.text.slice(0, 160)}`;
    b.append(p.name);
    if (i < 9) { const k = document.createElement("kbd"); k.textContent = `Alt ${i + 1}`; b.append(k); }
    b.onclick = () => void run(p);
    return b;
  });
  const add = document.createElement("button");
  add.type = "button"; add.className = "add"; add.textContent = prompts.length ? "+ Consigne" : "+ Créer une consigne de retouche";
  add.onclick = () => openEditor();
  promptsNav.replaceChildren(...chips, add);
  const list = $("promptList");
  list.replaceChildren(...prompts.map((p) => {
    const li = document.createElement("li"), name = document.createElement("span"), meta = document.createElement("small"), b = document.createElement("button");
    name.textContent = p.name; meta.textContent = p.model.name; b.type = "button"; b.textContent = "Modifier"; b.onclick = () => openEditor(p);
    li.append(name, meta, b);
    return li;
  }));
  if (!prompts.length) { const li = document.createElement("li"); li.className = "muted"; li.textContent = "Aucune consigne pour l'instant."; list.append(li); }
  buttons();
}

// --- retouche : une conversation par clic sur une consigne, continuée par « Modifier »
let convo: { prompt: Prompt; turns: Turn[]; shown: string; abort?: AbortController } | undefined;
function chip(text: string) { const li = document.createElement("li"); li.textContent = text; li.title = text; thread.append(li); }

async function run(p: Prompt) {
  const text = transcript.value.trim();
  if (!text) return;
  convo?.abort?.abort();
  convo = { prompt: p, turns: [{ role: "user", text }], shown: "" };
  result.hidden = false; follow.hidden = true; thread.replaceChildren(); chip(p.name);
  resultTitle.textContent = p.name; resultModel.textContent = p.model.name;
  result.scrollIntoView({ behavior: "smooth", block: "nearest" });
  await ask();
}

async function ask() {
  const c = convo!;
  const ac = new AbortController(); c.abort = ac;
  output.value = ""; output.readOnly = true; output.classList.add("typing"); resultError.hidden = true;
  halt.hidden = false; copyResult.disabled = edit.disabled = true;
  try {
    const turn = await complete(c.prompt.model, c.prompt.text, c.turns, keys, (t) => { output.value = t; }, ac.signal);
    if (convo !== c) return;
    c.turns.push(turn); c.shown = turn.text; output.value = turn.text;
  } catch (e) {
    if (convo !== c) return;
    const asked = c.turns.pop()!; // la conversation reste cohérente : la demande échouée est retirée
    if (c.turns.length) { instruction.value = asked.text; thread.lastElementChild?.remove(); output.value = c.shown; follow.hidden = false; }
    else c.turns.push(asked);
    resultError.textContent = ac.signal.aborted ? "Arrêté." : (e as Error).message; resultError.hidden = false;
  } finally {
    if (convo === c) { output.readOnly = false; output.classList.remove("typing"); halt.hidden = true; copyResult.disabled = !output.value; edit.disabled = c.turns.length < 2; c.abort = undefined; }
  }
}

halt.onclick = () => convo?.abort?.abort();
copyResult.onclick = () => void toClipboard(output.value, copyResult);
edit.onclick = () => { follow.hidden = false; instruction.focus(); };
$("closeResult").onclick = () => { convo?.abort?.abort(); convo = undefined; result.hidden = true; };
follow.onsubmit = (e) => {
  e.preventDefault();
  const c = convo, said = instruction.value.trim();
  if (!c || c.abort || !said) return;
  if (state === "live" && target?.kind === "field" && target.el === instruction) return;
  // texte retouché à la main : le modèle reçoit la version actuelle, l'historique reste tel qu'il a été envoyé
  const text = output.value.trim() !== c.shown.trim() ? `Version actuelle du texte, corrigée à la main :\n\n${output.value.trim()}\n\n${said}` : said;
  c.turns.push({ role: "user", text }); chip(said); instruction.value = "";
  void ask();
};
instruction.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); follow.requestSubmit(); } });

// --- réglages
const keyInputs = { openrouter: $<HTMLInputElement>("keyOpenrouter"), anthropic: $<HTMLInputElement>("keyAnthropic") };
for (const [name, input] of Object.entries(keyInputs) as [keyof Keys, HTMLInputElement][]) {
  input.value = keys[name] ?? "";
  input.addEventListener("change", () => { keys = { ...keys, [name]: input.value.trim() || undefined }; saved.set("keys", keys); models = undefined; });
}
for (const id of ["fast", "autocopy"]) {
  const box = $<HTMLInputElement>(id);
  box.checked = saved.get(id, id === "fast");
  box.addEventListener("change", () => { saved.set(id, box.checked); if (id === "fast") send({ type: "set", pace: box.checked ? "rapide" : "discret" }); });
}
const languageSel = $<HTMLSelectElement>("language");
languageSel.append(new Option("Détection automatique", "auto"), ...LANGUAGES.map((l) => [l, languageName(l)] as const).sort((a, b) => a[1].localeCompare(b[1], "fr")).map(([l, n]) => new Option(n, l)));
languageSel.value = spoken() ?? "auto";
languageSel.addEventListener("change", () => { saved.set("language", languageSel.value); send({ type: "set", language: spoken() }); if (state === "ready" && !note) set("ready"); });
const shortcutBtn = $<HTMLButtonElement>("shortcut");
let capturing = false;
function showShortcut() {
  shortcutBtn.innerHTML = capturing ? "Appuyez sur la combinaison…" : kbd(shortcut);
  shortcutBtn.classList.toggle("capturing", capturing);
  $("keysHelp").innerHTML = [[kbd(shortcut), "dicter / arrêter"], ["<kbd>Échap</kbd>", "arrêter"], ["<kbd>Alt</kbd> <kbd>1</kbd>…<kbd>9</kbd>", "lancer une consigne"], ["<kbd>Alt</kbd> <kbd>C</kbd>", "copier le dernier texte"]].map(([k, t]) => `<span>${k} ${t}</span>`).join("");
  if (state === "ready" && !note) set("ready");
}
shortcutBtn.onclick = () => { capturing = !capturing; showShortcut(); };
$("shortcutReset").onclick = () => { shortcut = DEFAULT_SHORTCUT; saved.set("shortcut", shortcut); capturing = false; showShortcut(); };
$("openSettings").onclick = () => settings.showModal();
$("newPrompt").onclick = () => openEditor();
settings.addEventListener("close", () => { capturing = false; showShortcut(); });

// --- édition d'une consigne
let models: Promise<{ models: ModelInfo[]; errors: string[] }> | undefined, editing: Prompt | undefined;
const picker = new ModelPicker($<HTMLInputElement>("promptModel"), $<HTMLUListElement>("modelList"));
const promptName = $<HTMLInputElement>("promptName"), promptText = $<HTMLTextAreaElement>("promptText"), editorError = $("editorError"), modelNote = $("modelNote");

function openEditor(p?: Prompt) {
  editing = p;
  $("editorTitle").textContent = p ? "Modifier la consigne" : "Nouvelle consigne";
  $("deletePrompt").hidden = !p;
  promptName.value = p?.name ?? ""; promptText.value = p?.text ?? ""; picker.set(p?.model); editorError.hidden = true;
  if (!keys.openrouter && !keys.anthropic) { modelNote.textContent = "Renseignez d'abord une clé OpenRouter ou Anthropic dans les réglages."; picker.setModels([]); }
  else {
    modelNote.textContent = "Chargement de la liste des modèles…";
    models ??= listModels(keys);
    void models.then(({ models: list, errors }) => {
      picker.setModels(list);
      modelNote.textContent = [list.length ? `${list.length} modèles disponibles.` : "", ...errors].filter(Boolean).join(" ");
      if (errors.length) models = undefined; // réessayer à la prochaine ouverture
    });
  }
  editor.showModal();
  promptName.focus();
}
$("savePrompt").onclick = () => {
  const name = promptName.value.trim(), text = promptText.value.trim(), model = picker.value;
  const problem = !name ? "Donnez un nom au bouton." : !model ? "Choisissez un modèle dans la liste." : !text ? "Écrivez ou dictez la consigne." : "";
  if (problem) { editorError.textContent = problem; editorError.hidden = false; return; }
  const p: Prompt = { id: editing?.id ?? crypto.randomUUID(), name, model: model!, text };
  prompts = editing ? prompts.map((q) => (q.id === p.id ? p : q)) : [...prompts, p];
  saved.set("prompts", prompts); renderPrompts(); editor.close();
};
$("deletePrompt").onclick = () => {
  if (!editing || !confirm(`Supprimer la consigne « ${editing.name} » ?`)) return;
  prompts = prompts.filter((q) => q.id !== editing!.id); saved.set("prompts", prompts); renderPrompts(); editor.close();
};
editor.addEventListener("close", () => { if (state === "live" && target?.kind === "field" && target.el === promptText) stop(); });

// --- clavier
addEventListener("keydown", (e) => {
  if (capturing) {
    if (["Control", "Alt", "Shift", "Meta"].includes(e.key)) return;
    e.preventDefault(); e.stopPropagation();
    if (e.key !== "Escape") { const c = combo(e); if (c.includes("+") || /^F\d+$/.test(c)) { shortcut = c; saved.set("shortcut", c); } }
    capturing = false; showShortcut();
    return;
  }
  if (e.repeat) return;
  const c = combo(e);
  if (c === shortcut) {
    e.preventDefault();
    if (state === "live") return stop();
    const focused = document.activeElement as HTMLElement | null;
    const field = editor.open ? promptText : focused?.matches("textarea[data-dictee]") ? (focused as HTMLTextAreaElement) : undefined;
    const button = field && document.querySelector<HTMLButtonElement>(`.micro[data-for="${field.id}"]`);
    if (!field && settings.open) return;
    return void start(field, button ?? undefined);
  }
  if (e.key === "Escape" && state === "live") { e.preventDefault(); return stop(); }
  if (settings.open || editor.open) return;
  const n = /^Alt\+([1-9])$/.exec(c);
  if (n && prompts[+n[1] - 1] && transcript.value.trim()) { e.preventDefault(); return void run(prompts[+n[1] - 1]); }
  if (c === "Alt+C") {
    e.preventDefault();
    if (!result.hidden && output.value) void toClipboard(output.value, copyResult);
    else if (transcript.value.trim()) void toClipboard(transcript.value, copy);
  }
}, true);

// --- application installable : même site, donc mêmes consignes, clés et poids que dans l'onglet (même navigateur, même profil)
// sw.js n'existe que dans le site construit (tools/pages.mjs) : ailleurs l'enregistrement échoue sans bruit
void navigator.serviceWorker?.register(new URL("../sw.js", import.meta.url)).catch(() => undefined);
type InstallPrompt = Event & { prompt(): Promise<{ outcome: "accepted" | "dismissed" }> };
const install = $<HTMLButtonElement>("install");
let installPrompt: InstallPrompt | undefined;
addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); installPrompt = e as InstallPrompt; install.hidden = false; });
addEventListener("appinstalled", () => { installPrompt = undefined; install.hidden = true; });
install.onclick = async () => {
  if (!installPrompt) return;
  const { outcome } = await installPrompt.prompt();
  if (outcome === "accepted") { installPrompt = undefined; install.hidden = true; }
};

renderPrompts(); showShortcut(); set("idle"); void boot();
