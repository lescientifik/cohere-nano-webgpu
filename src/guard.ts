// Arrêt sur boucle de répétition. Repris d'earshot (Apache 2.0, voir NOTICE).
// Stopping on a loop, after transcribe.cpp (github.com/handy-computer/transcribe.cpp, MIT,
// src/transcribe-repetition-guard.h): on token ids, a block repeating verbatim at the end. Stopping early drops
// whatever came after the loop, so it needs many copies: a 1-token block 64, up to 27 tokens 8, a 48-128 token
// block 4. Emphatic or sung repetition ("no, no, no") survives. A decode that already ran to the limit has failed
// anyway, so its repeating tail is dropped on less (3 copies of 32 tokens or more).
interface RepeatBar { maxBlock: number; copies: number; minTokens: number; maxTokens: number; minCopies: number }
export const STOP_BAR: RepeatBar = { maxBlock: 128, copies: 8, minTokens: 64, maxTokens: 192, minCopies: 4 };
export const TRIM_BAR: RepeatBar = { maxBlock: 256, copies: 3, minTokens: 32, maxTokens: 768, minCopies: 3 };

/** The length of the block repeating at the end of ids, or 0. */
export function repeatingTail(ids: ArrayLike<number>, bar: RepeatBar = STOP_BAR): number {
  const n = ids.length;
  for (let block = 1; block <= bar.maxBlock; block++) {
    const span0 = Math.min(Math.max(bar.copies * block, bar.minTokens), bar.maxTokens);
    const copies = Math.max(bar.minCopies, Math.ceil(span0 / block)), span = block * copies;
    if (span > n) continue;
    let periodic = true;
    for (let i = n - 1; i >= n - span + block; i--) if (ids[i] !== ids[i - block]) { periodic = false; break; }
    if (periodic) return block;
  }
  return 0;
}
/** ids with every copy of the repeating tail block but the first dropped (in place); whether any were. */
export function trimTail(ids: number[], bar: RepeatBar = STOP_BAR): boolean {
  const block = repeatingTail(ids, bar);
  if (!block) return false;
  let n = ids.length;
  const same = () => { for (let k = 1; k <= block; k++) if (ids[n - k] !== ids[n - block - k]) return false; return true; };
  while (n >= 2 * block && same()) n -= block;
  ids.length = n;
  return true;
}
