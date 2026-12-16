/** Réglages communs à une transcription. */
export interface TranscribeOptions { language?: string | null; mode?: string; timestamps?: boolean }
/** Texte d'un extrait. */
export interface ChunkResult { text: string }
