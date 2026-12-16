# Dictée locale : Cohere Transcribe 2 Nano sur WebGPU

**Démo : https://lescientifik.github.io/cohere-nano-webgpu/** (Chrome ou Edge récents, sur ordinateur)

Dictée en français en temps réel, calculée par la carte graphique de l'ordinateur : la voix ne quitte pas la machine.
Le moteur (encodeur, décodeur, brouillon vérifié) est écrit à la main en WGSL pour
[Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), avec des poids int8
([sur Hugging Face](https://huggingface.co/lescientifik/cohere-transcribe-2-nano-webgpu-int8), 444 Mo, téléchargés une
fois puis gardés par le navigateur). Détection de parole : Silero VAD, réécrit en TypeScript.

- `Ctrl+Espace` lance et arrête la dictée (réglable), `Échap` l'arrête.
- Retouche facultative du texte par un modèle en ligne (OpenRouter ou API d'Anthropic) : vos clés et vos consignes
  restent dans le stockage local du navigateur ; seul le texte à retoucher part chez le fournisseur choisi.

Real-time French dictation in the browser, with a hand-written WebGPU engine for Cohere Transcribe 2 Nano (int8).

## Développement

Pas d'étape de compilation : les sources TypeScript n'ont que des types effaçables.

```
npm run build        # construit site/ (types retirés), publié par .github/workflows/pages.yml
npx http-server site # ou tout serveur statique
npm install && npm run check   # vérification des types
```

Licence Apache 2.0 ; composants tiers dans `NOTICE`.
