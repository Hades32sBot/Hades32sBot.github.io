const version = 'c48a1163d10110d5'
const assets = ["assets/dm-sans-latin-ext-wght-normal-BOFOeGcA.woff2","assets/dm-sans-latin-wght-normal-Xz1IZZA0.woff2","assets/index-Cy7quhIv.css","assets/index-wxdozAPE.js","assets/newsreader-latin-ext-wght-normal-C-3rgBeH.woff2","assets/newsreader-latin-wght-normal-CCVVNp6i.woff2","assets/newsreader-vietnamese-wght-normal-Czsa-EzN.woff2","assets/noto-serif-ja-ui-C8Jw_VqB.woff2","assets/noto-serif-zh-ui-KzRr5nL0.woff2","favicon.svg","fonts/OFL.txt","forest.mp3","index.html","lake.mp3","manifest.webmanifest","rain.mp3","still-180.png","still-192.png","still-512.png"]
const workerScope = self;
const prefix = `still:${workerScope.registration.scope}:`;
const cacheKey = prefix + version;
const urls = new Set(assets.map(path => new URL(path, workerScope.registration.scope).href));
workerScope.addEventListener('install', event => {
    event.waitUntil((async () => {
        const cache = await caches.open(cacheKey);
        await cache.addAll([...urls].map(url => new Request(url, { cache: 'reload' })));
        // Don't replace a working offline release until every new file is available.
        await workerScope.skipWaiting();
    })());
});
workerScope.addEventListener('activate', event => {
    event.waitUntil((async () => {
        for (const key of await caches.keys()) {
            if (key.startsWith(prefix) && key !== cacheKey)
                await caches.delete(key);
        }
        await workerScope.clients.claim();
    })());
});
async function navigate(request, fallback) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 3500);
    try {
        const response = await fetch(request, { cache: 'no-store', signal: controller.signal });
        if (response.ok)
            return response;
    }
    catch {
        // Offline or on a slow connection: use the last complete release.
    }
    finally {
        clearTimeout(timeout);
    }
    return await caches.match(fallback, { cacheName: cacheKey }) || Response.error();
}
// Only handle files from the build, not other apps on the same Pages origin.
workerScope.addEventListener('fetch', event => {
    if (event.request.method !== 'GET')
        return;
    const url = new URL(event.request.url);
    if (event.request.mode === 'navigate')
        url.search = '';
    if (url.href === workerScope.registration.scope)
        url.pathname += 'index.html';
    if (!urls.has(url.href))
        return;
    if (event.request.mode === 'navigate' && url.href === workerScope.registration.scope + 'index.html') {
        event.respondWith(navigate(event.request, url.href));
        return;
    }
    event.respondWith(caches.open(cacheKey).then(async (cache) => await cache.match(url.href) || fetch(event.request)));
});
