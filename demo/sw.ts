// Service worker de l'application installée : garde la page, ses scripts et les petits fichiers du modèle pour lancer la dictée hors connexion.
// Les poids (Hugging Face) restent dans leur propre cache, rempli par src/worker.ts ; les fournisseurs de retouche ne passent pas par ici.
// tools/pages.mjs le copie à la racine du site en remplaçant VERSION et FILES (adresses relatives à la racine, scripts versionnés).
// Script classique, pas un module : les types des événements sont décrits ici, la vérification du projet n'utilisant que ceux de la page.

type Waitable = Event & { waitUntil(p: Promise<unknown>): void };
type Fetching = Waitable & { request: Request; respondWith(r: Promise<Response>): void };
const sw = self as unknown as { skipWaiting(): Promise<void>; clients: { claim(): Promise<void> } };

const VERSION = "dev";
const FILES: string[] = [];
const SHELL = `coquille-${VERSION}`;

addEventListener("install", (e) => {
  (e as Waitable).waitUntil(caches.open(SHELL).then((c) => c.addAll(FILES)).then(() => sw.skipWaiting()));
});

addEventListener("activate", (e) => {
  // seules les anciennes versions de la page partent : le cache des poids n'est pas touché
  const old = caches.keys().then((names) => Promise.all(names.filter((n) => n.startsWith("coquille-") && n !== SHELL).map((n) => caches.delete(n))));
  (e as Waitable).waitUntil(old.then(() => sw.clients.claim()));
});

addEventListener("fetch", (e) => {
  const { request } = e as Fetching;
  if (request.method !== "GET" || new URL(request.url).origin !== location.origin) return;
  if (request.mode === "navigate") {
    // la page d'abord sur le réseau (elle porte la version des scripts), celle gardée si on est hors connexion
    (e as Fetching).respondWith(fetch(request).catch(async () => (await caches.match("./", { cacheName: SHELL })) ?? Response.error()));
    return;
  }
  (e as Fetching).respondWith(caches.match(request, { cacheName: SHELL }).then((hit) => hit ?? fetch(request)));
});
