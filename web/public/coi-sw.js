// Cross-origin isolation for static hosting (GitHub Pages can't set response headers).
// ONNX Runtime only runs on several threads when the page is cross-origin isolated, which needs
// the COOP and COEP headers. This service worker adds them to the site's own responses.
// Only the page itself and its worker scripts need the headers. Everything else (the model
// files, and the Simple English Wikipedia API, which answers CORS requests) passes through
// untouched: same-origin and CORS responses are allowed under COEP.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (new URL(req.url).origin !== self.location.origin) return;
  if (req.mode !== "navigate" && req.destination !== "worker") return;
  e.respondWith((async () => {
    const res = await fetch(req);
    if (res.status === 0) return res; // opaque responses can't be copied
    const headers = new Headers(res.headers);
    headers.set("Cross-Origin-Opener-Policy", "same-origin");
    headers.set("Cross-Origin-Embedder-Policy", "require-corp");
    headers.set("Cross-Origin-Resource-Policy", "same-origin");
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
  })());
});
