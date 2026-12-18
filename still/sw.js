const version = '938e620ffdf2515a'
const assets = ["assets/dm-sans-latin-ext-wght-normal-BOFOeGcA.woff2","assets/dm-sans-latin-wght-normal-Xz1IZZA0.woff2","assets/index-DhpKnC1q.css","assets/index-xbv1bNzS.js","assets/newsreader-latin-ext-wght-normal-C-3rgBeH.woff2","assets/newsreader-latin-wght-normal-CCVVNp6i.woff2","assets/newsreader-vietnamese-wght-normal-Czsa-EzN.woff2","favicon.svg","forest.mp3","index.html","lake.mp3","manifest.webmanifest","rain.mp3","still-180.png","still-192.png","still-512.png"]
const prefix = `still:${self.registration.scope}:`
const name = prefix + version
const urls = new Set(assets.map(path => new URL(path, self.registration.scope).href))

self.addEventListener('install', event => {
  event.waitUntil(caches.open(name).then(cache =>
    cache.addAll([...urls].map(url => new Request(url, {cache:'reload'})))
  ))
})

self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key.startsWith(prefix) && key !== name) await caches.delete(key)
    }
    await self.clients.claim()
  })())
})

// Only serve files from the build. Never cache user input or other Pages apps.
self.addEventListener('fetch', event => {
  if (event.request.method !== 'GET') return
  const url = new URL(event.request.url)
  if (event.request.mode === 'navigate') url.search = ''
  if (url.href === self.registration.scope) url.pathname += 'index.html'
  if (!urls.has(url.href)) return
  event.respondWith(caches.open(name).then(async cache =>
    await cache.match(url.href) || fetch(event.request)
  ))
})
