// Retouche du texte dicté par un modèle en ligne : OpenRouter (API compatible OpenAI) ou l'API d'Anthropic.
// Appels directs depuis le navigateur, avec les clés de l'utilisateur ; rien ne passe par un serveur à nous.

export type Provider = "openrouter" | "anthropic";
export interface Keys { openrouter?: string; anthropic?: string }
export interface ModelInfo { provider: Provider; id: string; name: string; maxTokens?: number }

/** Un tour de conversation ; pour Anthropic, `blocks` garde la réponse telle quelle (blocs de réflexion compris). */
export interface Turn { role: "user" | "assistant"; text: string; blocks?: unknown[] }

const ANTHROPIC = "https://api.anthropic.com/v1";
const OPENROUTER = "https://openrouter.ai/api/v1";
const anthropicHeaders = (key: string) => ({
  "x-api-key": key, "anthropic-version": "2023-06-01", "anthropic-dangerous-direct-browser-access": "true", "content-type": "application/json",
});
const openrouterHeaders = (key: string) => ({
  authorization: `Bearer ${key}`, "content-type": "application/json", "http-referer": location.origin, "x-title": "Dictée locale",
});

/** Message d'erreur lisible depuis une réponse HTTP en échec. */
async function failure(res: Response, who: string): Promise<Error> {
  let detail = "";
  try { const j = await res.json(); detail = j?.error?.message ?? j?.message ?? JSON.stringify(j); } catch { /* corps vide */ }
  const hint = res.status === 401 || res.status === 403 ? " (clé refusée)" : res.status === 429 ? " (trop de demandes, réessayez)" : "";
  return new Error(`${who} : ${res.status}${hint}${detail ? ` — ${detail}` : ""}`);
}

/** Modèles disponibles pour les clés renseignées. */
export async function listModels(keys: Keys): Promise<{ models: ModelInfo[]; errors: string[] }> {
  const jobs: Promise<ModelInfo[]>[] = [];
  if (keys.anthropic) jobs.push((async () => {
    const res = await fetch(`${ANTHROPIC}/models?limit=1000`, { headers: anthropicHeaders(keys.anthropic!) });
    if (!res.ok) throw await failure(res, "Anthropic");
    const { data } = (await res.json()) as { data: { id: string; display_name?: string; max_tokens?: number }[] };
    return data.map((m) => ({ provider: "anthropic" as const, id: m.id, name: m.display_name ?? m.id, maxTokens: m.max_tokens }));
  })());
  if (keys.openrouter) jobs.push((async () => {
    const res = await fetch(`${OPENROUTER}/models`, { headers: openrouterHeaders(keys.openrouter!) });
    if (!res.ok) throw await failure(res, "OpenRouter");
    const { data } = (await res.json()) as { data: { id: string; name?: string; top_provider?: { max_completion_tokens?: number | null } }[] };
    return data.map((m) => ({ provider: "openrouter" as const, id: m.id, name: m.name ?? m.id, maxTokens: m.top_provider?.max_completion_tokens ?? undefined }));
  })());
  const settled = await Promise.allSettled(jobs);
  return {
    models: settled.flatMap((s) => (s.status === "fulfilled" ? s.value : [])),
    errors: settled.flatMap((s) => (s.status === "rejected" ? [String((s.reason as Error).message ?? s.reason)] : [])),
  };
}

/** Lit un flux SSE et rend chaque charge utile `data:` décodée en JSON. */
async function* events(res: Response, signal: AbortSignal): AsyncGenerator<{ event?: string; data: any }> {
  const reader = res.body!.pipeThrough(new TextDecoderStream()).getReader();
  signal.addEventListener("abort", () => void reader.cancel().catch(() => {}), { once: true });
  let buffer = "", event: string | undefined;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += value;
    let cut: number;
    while ((cut = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, cut).replace(/\r$/, "");
      buffer = buffer.slice(cut + 1);
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) {
        const raw = line.slice(5).trim();
        if (raw === "[DONE]") return;
        try { yield { event, data: JSON.parse(raw) }; } catch { /* ligne incomplète ou commentaire */ }
      } else if (!line) event = undefined;
    }
  }
}

/** Réponse d'un modèle au fil de l'eau : `onText` reçoit le texte cumulé ; rend le tour assistant à garder. */
export async function complete(model: ModelInfo, system: string, turns: Turn[], keys: Keys, onText: (text: string) => void, signal: AbortSignal): Promise<Turn> {
  return model.provider === "anthropic" ? anthropic(model, system, turns, keys, onText, signal) : openrouter(model, system, turns, keys, onText, signal);
}

async function anthropic(model: ModelInfo, system: string, turns: Turn[], keys: Keys, onText: (t: string) => void, signal: AbortSignal): Promise<Turn> {
  if (!keys.anthropic) throw new Error("Clé Anthropic manquante (réglages)");
  const res = await fetch(`${ANTHROPIC}/messages`, {
    method: "POST", signal, headers: anthropicHeaders(keys.anthropic),
    body: JSON.stringify({
      model: model.id, max_tokens: Math.min(model.maxTokens ?? 16000, 64000), stream: true,
      cache_control: { type: "ephemeral" }, // la conversation déjà envoyée est relue depuis le cache
      ...(system.trim() ? { system } : {}),
      messages: turns.map((t) => ({ role: t.role, content: t.blocks ?? t.text })),
    }),
  });
  if (!res.ok) throw await failure(res, "Anthropic");
  const blocks: any[] = [];
  let text = "", stop = "";
  for await (const { data } of events(res, signal)) {
    if (data.type === "content_block_start") blocks[data.index] = structuredClone(data.content_block);
    else if (data.type === "content_block_delta") {
      const b = blocks[data.index], d = data.delta;
      if (d.type === "text_delta") { b.text = (b.text ?? "") + d.text; text += d.text; onText(text); }
      else if (d.type === "thinking_delta") b.thinking = (b.thinking ?? "") + d.thinking;
      else if (d.type === "signature_delta") b.signature = d.signature;
    } else if (data.type === "message_delta") stop = data.delta?.stop_reason ?? stop;
    else if (data.type === "error") throw new Error(`Anthropic : ${data.error?.message ?? "erreur"}`);
  }
  if (stop === "refusal") throw new Error("Le modèle a refusé de répondre.");
  return { role: "assistant", text, blocks: blocks.filter(Boolean) };
}

async function openrouter(model: ModelInfo, system: string, turns: Turn[], keys: Keys, onText: (t: string) => void, signal: AbortSignal): Promise<Turn> {
  if (!keys.openrouter) throw new Error("Clé OpenRouter manquante (réglages)");
  // Claude et Gemini ne gardent en cache que ce qui est marqué ; les autres le font seuls
  const mark = /^(anthropic|google)\//.test(model.id);
  const part = (text: string, last: boolean) => (mark && last ? [{ type: "text", text, cache_control: { type: "ephemeral" } }] : text);
  const messages = [
    ...(system.trim() ? [{ role: "system", content: part(system, true) }] : []),
    ...turns.map((t, i) => ({ role: t.role, content: part(t.text, i === turns.length - 1) })),
  ];
  const res = await fetch(`${OPENROUTER}/chat/completions`, { method: "POST", signal, headers: openrouterHeaders(keys.openrouter), body: JSON.stringify({ model: model.id, stream: true, messages }) });
  if (!res.ok) throw await failure(res, "OpenRouter");
  let text = "";
  for await (const { data } of events(res, signal)) {
    if (data.error) throw new Error(`OpenRouter : ${data.error.message ?? "erreur"}`);
    const piece = data.choices?.[0]?.delta?.content;
    if (piece) { text += piece; onText(text); }
  }
  return { role: "assistant", text };
}
