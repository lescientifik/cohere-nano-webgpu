// Construit la page de démonstration pour GitHub Pages dans site/ : types retirés, imports .ts -> .js, petits fichiers du modèle.
// Les poids ne sont pas copiés : la page les lit sur Hugging Face (demo/demo.ts). Usage : node tools/pages.mjs [dossier]
import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { stripTypeScriptTypes } from "node:module";
import { join, resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");
const OUT = resolve(ROOT, process.argv[2] ?? "site");
// numéro de version dans l'adresse des modules : une page neuve ne tourne jamais avec des scripts gardés en cache (10 min sur Pages)
const V = (process.env.GITHUB_SHA ?? Date.now().toString(36)).slice(0, 10);
const toJs = (code) => code.replace(/(["'])(\.{1,2}\/[^"'\n]+)\.ts\1/g, `$1$2.js?v=${V}$1`);

rmSync(OUT, { recursive: true, force: true });
for (const dir of ["src", "demo"]) {
  mkdirSync(join(OUT, dir), { recursive: true });
  for (const f of readdirSync(join(ROOT, dir)).filter((f) => f.endsWith(".ts"))) {
    writeFileSync(join(OUT, dir, f.replace(/\.ts$/, ".js")), toJs(stripTypeScriptTypes(readFileSync(join(ROOT, dir, f), "utf8"))));
  }
}
writeFileSync(join(OUT, "index.html"), readFileSync(join(ROOT, "demo/index.html"), "utf8").replace('src="./demo.ts"', `src="./demo/demo.js?v=${V}"`));
mkdirSync(join(OUT, "assets"));
for (const f of ["mel_filters.bin", "tokenizer.json", "silero_vad.safetensors", "silero_vad.LICENSE"]) cpSync(join(ROOT, "app/assets", f), join(OUT, "assets", f));
cpSync(join(ROOT, "NOTICE"), join(OUT, "NOTICE.txt"));
writeFileSync(join(OUT, ".nojekyll"), "");
console.log(`page prête dans ${OUT}`);
