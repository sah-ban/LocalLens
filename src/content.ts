import type { Detection, ExtensionMessage, PageStats } from "./shared";

type ImageRecord = {
  badge: HTMLDivElement;
  source: string;
  state: "queued" | "loading" | Detection["label"] | "error";
};

const records = new Map<HTMLImageElement, ImageRecord>();
const queue: HTMLImageElement[] = [];
const resultCache = new Map<string, Detection>();
const inFlight = new Map<string, Promise<Detection>>();
const stats: PageStats = { total: 0, ai: 0, real: 0, uncertain: 0 };
let running = 0;
let sequence = 0;
const MAX_CONCURRENT_REQUESTS = 2;
const ANALYSIS_TIMEOUT_MS = 120_000;

function isEligible(image: HTMLImageElement): boolean {
  const rect = image.getBoundingClientRect();
  const source = image.currentSrc || image.src;
  return Boolean(
    source &&
      !source.startsWith("chrome-extension:") &&
      image.naturalWidth >= 96 &&
      image.naturalHeight >= 96 &&
      rect.width >= 64 &&
      rect.height >= 64 &&
      getComputedStyle(image).visibility !== "hidden",
  );
}

function makeBadge(): HTMLDivElement {
  const badge = document.createElement("div");
  badge.className = "locallens-badge";
  badge.dataset.state = "loading";
  badge.textContent = "Analyzing";
  badge.setAttribute("role", "status");
  badge.title = "LocalLens analyzes this image entirely on your device.";
  document.documentElement.appendChild(badge);
  return badge;
}

function positionBadge(image: HTMLImageElement, badge: HTMLDivElement): void {
  if (!image.isConnected) {
    badge.remove();
    records.delete(image);
    return;
  }
  const rect = image.getBoundingClientRect();
  badge.style.top = `${Math.max(4, rect.top + scrollY + 7)}px`;
  badge.style.left = `${Math.max(4, rect.left + scrollX + 7)}px`;
}

function repositionAll(): void {
  for (const [image, record] of records) positionBadge(image, record.badge);
}

let positionFrame = 0;
function schedulePositions(): void {
  if (positionFrame) return;
  positionFrame = requestAnimationFrame(() => {
    positionFrame = 0;
    repositionAll();
  });
}

function resetStats(): void {
  stats.total = 0;
  stats.ai = 0;
  stats.real = 0;
  stats.uncertain = 0;
}

function applyResult(record: ImageRecord, detection: Detection): void {
  record.state = detection.label;
  record.badge.dataset.state = detection.label;
  const score = detection.label === "real" ? detection.realScore : detection.aiScore;
  const name = detection.label === "ai" ? "AI" : detection.label === "real" ? "Real" : "Uncertain";
  record.badge.textContent = `${name} ${Math.round(score * 100)}%`;
  record.badge.title = detection.signal
    ? `${name}: ${Math.round(score * 100)}% confidence. ${detection.signal} found. Inference stayed on device.`
    : `${name}: ${Math.round(score * 100)}% confidence from ${detection.views ?? 1} local view${detection.views === 1 ? "" : "s"}. Analysis took ${detection.elapsedMs} ms.`;
  stats.total++;
  stats[detection.label]++;
}

async function sendWithTimeout(message: ExtensionMessage): Promise<any> {
  let timer = 0;
  const timeout = new Promise<never>((_, reject) => {
    timer = window.setTimeout(
      () => reject(new Error("Local analysis timed out. Reload the extension and try again.")),
      ANALYSIS_TIMEOUT_MS,
    );
  });
  try {
    return await Promise.race([chrome.runtime.sendMessage(message), timeout]);
  } finally {
    clearTimeout(timer);
  }
}

async function analyzableUrl(image: HTMLImageElement): Promise<string> {
  const source = image.currentSrc || image.src;
  if (!source.startsWith("blob:")) return source;
  const response = await fetch(source);
  const blob = await response.blob();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

async function getDetection(cacheKey: string, url: string): Promise<Detection> {
  const cached = resultCache.get(cacheKey);
  if (cached) return cached;
  const pending = inFlight.get(cacheKey);
  if (pending) return pending;

  const request = (async () => {
    const requestId = `${Date.now()}-${++sequence}`;
    const response = await sendWithTimeout({
      target: "background",
      type: "CLASSIFY",
      requestId,
      url,
    } satisfies ExtensionMessage);
    if (!response?.ok) throw new Error(response?.error || "Analysis failed.");
    const detection = response.detection as Detection;
    resultCache.set(cacheKey, detection);
    return detection;
  })();
  inFlight.set(cacheKey, request);
  try {
    return await request;
  } finally {
    inFlight.delete(cacheKey);
  }
}

async function analyze(image: HTMLImageElement): Promise<void> {
  const record = records.get(image);
  if (!record || !image.isConnected) return;
  record.state = "loading";
  record.badge.dataset.state = "loading";
  record.badge.textContent = "Analyzing";
  try {
    const url = await analyzableUrl(image);
    const detection = await getDetection(record.source, url);
    if (record.source !== (image.currentSrc || image.src)) return;
    applyResult(record, detection);
  } catch (error) {
    record.state = "error";
    record.badge.dataset.state = "error";
    record.badge.textContent = "Scan failed";
    const reason = error instanceof Error ? error.message : String(error);
    record.badge.title = `${reason} Click for details.`;
    record.badge.onclick = () => alert(`LocalLens scan failed:\n\n${reason}`);
  }
}

function drainQueue(): void {
  while (running < MAX_CONCURRENT_REQUESTS && queue.length) {
    const image = queue.shift()!;
    running++;
    analyze(image).finally(() => {
      running--;
      drainQueue();
    });
  }
}

function enqueue(image: HTMLImageElement): void {
  if (!isEligible(image)) return;
  const source = image.currentSrc || image.src;
  const existing = records.get(image);
  if (existing?.source === source) return;
  existing?.badge.remove();
  const record: ImageRecord = { badge: makeBadge(), source, state: "queued" };
  records.set(image, record);
  positionBadge(image, record.badge);
  const cached = resultCache.get(source);
  if (cached) {
    applyResult(record, cached);
    return;
  }
  queue.push(image);
  queue.sort((a, b) => {
    const distance = (candidate: HTMLImageElement) => {
      const rect = candidate.getBoundingClientRect();
      if (rect.bottom >= 0 && rect.top <= innerHeight) return 0;
      return rect.top > innerHeight ? rect.top - innerHeight : -rect.bottom;
    };
    return distance(a) - distance(b);
  });
  drainQueue();
}

const visibility = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) if (entry.isIntersecting) enqueue(entry.target as HTMLImageElement);
  },
  { rootMargin: "400px" },
);

function watchImage(image: HTMLImageElement): void {
  if (image.complete) visibility.observe(image);
  else image.addEventListener("load", () => visibility.observe(image), { once: true });
}

function scan(root: ParentNode = document): void {
  root.querySelectorAll<HTMLImageElement>("img").forEach(watchImage);
  if (root instanceof HTMLImageElement) watchImage(root);
}

function rescan(): void {
  queue.length = 0;
  for (const record of records.values()) record.badge.remove();
  records.clear();
  resultCache.clear();
  inFlight.clear();
  resetStats();
  document.querySelectorAll<HTMLImageElement>("img").forEach((image) => {
    visibility.unobserve(image);
    watchImage(image);
  });
}

new MutationObserver((mutations) => {
  for (const mutation of mutations) {
    mutation.addedNodes.forEach((node) => {
      if (node instanceof Element) scan(node);
    });
    if (mutation.type === "attributes" && mutation.target instanceof HTMLImageElement) {
      visibility.unobserve(mutation.target);
      watchImage(mutation.target);
    }
  }
}).observe(document.documentElement, { childList: true, subtree: true, attributes: true, attributeFilter: ["src", "srcset"] });

addEventListener("scroll", schedulePositions, { passive: true });
addEventListener("resize", schedulePositions, { passive: true });

chrome.runtime.onMessage.addListener((message: ExtensionMessage, _sender, sendResponse) => {
  if (message?.target !== "content") return false;
  if (message.type === "RESCAN") {
    rescan();
    sendResponse({ ok: true });
  } else if (message.type === "PAGE_STATS") {
    sendResponse({ ok: true, stats });
  } else if (message.type === "MODEL_PROGRESS") {
    for (const record of records.values()) {
      if (record.state !== "loading" && record.state !== "queued") continue;
      record.badge.textContent = message.phase === "loading" ? "Loading detector" : "Analyzing";
    }
  }
  return false;
});

scan();
