// Minimal decode-only tokenizer: "▁" -> space, <0xXX> byte fallback, skip special tokens.

/** The tokenizer.json asset. */
export interface TokenizerJson {
  vocab: string[];
  special: number[];
  ids: Record<string, number>;
}

export class Tokenizer {
  vocab: string[];
  special: Set<number>;
  ids: Record<string, number>;
  constructor({ vocab, special, ids }: TokenizerJson) {
    this.vocab = vocab;
    this.special = new Set(special);
    this.ids = ids;
  }

  static async load(url: string) {
    return new Tokenizer((await (await fetch(url)).json()) as TokenizerJson);
  }

  id(token: string) {
    const i = this.ids[token];
    if (i === undefined) throw new Error(`unknown token ${token}`);
    return i;
  }

  decode(tokens: Iterable<number>) {
    const bytes: number[] = [];
    const enc = new TextEncoder();
    for (const t of tokens) {
      if (this.special.has(t)) continue;
      const piece = this.vocab[t];
      const m = /^<0x([0-9A-Fa-f]{2})>$/.exec(piece);
      if (m) bytes.push(parseInt(m[1], 16));
      else for (const b of enc.encode(piece.replaceAll("▁", " "))) bytes.push(b);
    }
    const text = new TextDecoder().decode(new Uint8Array(bytes));
    return text.startsWith(" ") ? text.slice(1) : text;
  }
}
