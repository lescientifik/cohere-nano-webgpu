// Liste déroulante filtrable : on tape une partie du nom, les flèches et Entrée choisissent.
import type { ModelInfo } from "./llm.ts";

const LABEL: Record<ModelInfo["provider"], string> = { anthropic: "Anthropic", openrouter: "OpenRouter" };

export class ModelPicker {
  models: ModelInfo[] = [];
  value: ModelInfo | undefined;
  private shown: ModelInfo[] = [];
  private active = -1;

  private input: HTMLInputElement;
  private list: HTMLUListElement;

  constructor(input: HTMLInputElement, list: HTMLUListElement) {
    this.input = input; this.list = list;
    input.setAttribute("role", "combobox"); input.setAttribute("aria-autocomplete", "list"); input.setAttribute("aria-expanded", "false");
    input.setAttribute("aria-controls", list.id); list.setAttribute("role", "listbox");
    input.addEventListener("input", () => { this.value = undefined; this.open(); });
    input.addEventListener("focus", () => this.open());
    input.addEventListener("blur", () => setTimeout(() => this.close(), 120));
    input.addEventListener("keydown", (e) => this.key(e));
    list.addEventListener("mousedown", (e) => { const li = (e.target as HTMLElement).closest("li"); if (li) { e.preventDefault(); this.pick(this.shown[+li.dataset.i!]); } });
  }

  /** Remplace la liste ; garde le choix courant s'il existe encore. */
  setModels(models: ModelInfo[]) {
    this.models = [...models].sort((a, b) => a.provider.localeCompare(b.provider) || a.name.localeCompare(b.name));
    if (document.activeElement === this.input) this.open();
  }

  set(m: ModelInfo | undefined) { this.value = m; this.input.value = m ? `${m.name}` : ""; this.input.title = m ? `${LABEL[m.provider]} · ${m.id}` : ""; }

  private open() {
    const terms = this.input.value.toLowerCase().split(/\s+/).filter(Boolean);
    const all = this.value ? this.models : this.models.filter((m) => { const hay = `${m.name} ${m.id} ${m.provider}`.toLowerCase(); return terms.every((t) => hay.includes(t)); });
    this.shown = all.slice(0, 80);
    this.active = this.shown.length ? 0 : -1;
    this.list.replaceChildren(...this.shown.map((m, i) => {
      const li = document.createElement("li"), name = document.createElement("span"), meta = document.createElement("small");
      li.dataset.i = String(i); li.id = `${this.list.id}-${i}`; li.setAttribute("role", "option");
      name.textContent = m.name; meta.textContent = `${LABEL[m.provider]} · ${m.id}`;
      li.append(name, meta);
      return li;
    }));
    if (!this.models.length) { const li = document.createElement("li"); li.className = "empty"; li.textContent = "Aucun modèle : renseignez une clé dans les réglages."; this.list.append(li); }
    else if (!this.shown.length) { const li = document.createElement("li"); li.className = "empty"; li.textContent = "Aucun modèle ne correspond."; this.list.append(li); }
    this.list.hidden = false; this.input.setAttribute("aria-expanded", "true");
    this.highlight();
  }

  private close() { this.list.hidden = true; this.input.setAttribute("aria-expanded", "false"); if (!this.value) this.input.value = ""; }

  private highlight() {
    [...this.list.children].forEach((li, i) => li.classList.toggle("active", i === this.active));
    const li = this.list.children[this.active] as HTMLElement | undefined;
    li?.scrollIntoView({ block: "nearest" });
    if (li?.id) this.input.setAttribute("aria-activedescendant", li.id); else this.input.removeAttribute("aria-activedescendant");
  }

  private key(e: KeyboardEvent) {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (this.list.hidden) return this.open();
      const n = this.shown.length; if (!n) return;
      this.active = (this.active + (e.key === "ArrowDown" ? 1 : n - 1)) % n; this.highlight();
    } else if (e.key === "Enter" && !this.list.hidden && this.shown[this.active]) { e.preventDefault(); this.pick(this.shown[this.active]); }
    else if (e.key === "Escape" && !this.list.hidden) { e.preventDefault(); e.stopPropagation(); this.close(); }
  }

  private pick(m: ModelInfo) { this.set(m); this.close(); this.input.dispatchEvent(new Event("change")); }
}
