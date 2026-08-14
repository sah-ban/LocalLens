import { DEFAULT_THRESHOLD, MODEL, formatBytes, isModelInstalled, type ExtensionMessage } from "./shared";

const byId = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const downloadButton = byId<HTMLButtonElement>("download-button");
const removeButton = byId<HTMLButtonElement>("remove-button");
const progressBar = byId<HTMLDivElement>("progress-bar");
const progressLabel = byId("progress-label");
const progressValue = byId("progress-value");
const errorBox = byId("error");
const thresholdInput = byId<HTMLInputElement>("threshold");
const thresholdValue = byId<HTMLOutputElement>("threshold-value");

function updateProgress(loaded: number, total: number, label = "Downloading model"): void {
  const percent = Math.min(100, Math.round((loaded / total) * 100));
  progressBar.style.width = `${percent}%`;
  progressLabel.textContent = `${label} · ${formatBytes(loaded)} / ${formatBytes(total)}`;
  progressValue.textContent = `${percent}%`;
}

async function sha256(buffer: ArrayBuffer): Promise<string> {
  const hash = await crypto.subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(hash), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

async function downloadModel(): Promise<void> {
  errorBox.textContent = "";
  downloadButton.disabled = true;
  downloadButton.textContent = "Downloading…";
  try {
    const response = await fetch(MODEL.url, { cache: "no-store" });
    if (!response.ok || !response.body) throw new Error(`Download failed (HTTP ${response.status}).`);
    const total = Number(response.headers.get("content-length")) || MODEL.bytes;
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      updateProgress(loaded, total);
    }
    if (loaded !== MODEL.bytes) throw new Error(`Model size mismatch: expected ${MODEL.bytes}, received ${loaded}.`);

    progressLabel.textContent = "Verifying SHA-256 integrity…";
    const bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
    const digest = await sha256(bytes.buffer);
    if (digest !== MODEL.sha256) throw new Error("Model integrity check failed. Nothing was installed.");

    const cache = await caches.open(MODEL.cacheName);
    await cache.put(MODEL.url, new Response(bytes, { headers: { "content-type": "application/octet-stream" } }));
    await chrome.storage.local.set({ modelInstalled: true, modelVersion: MODEL.version });
    await chrome.runtime.sendMessage({ target: "background", type: "MODEL_CHANGED" } satisfies ExtensionMessage);
    showInstalled();
  } catch (error) {
    const cache = await caches.open(MODEL.cacheName);
    await cache.delete(MODEL.url);
    errorBox.textContent = error instanceof Error ? error.message : String(error);
    downloadButton.disabled = false;
    downloadButton.textContent = "Try download again";
  }
}

function showInstalled(): void {
  updateProgress(MODEL.bytes, MODEL.bytes, "Detector installed and ready offline");
  downloadButton.classList.add("hidden");
  removeButton.classList.remove("hidden");
}

async function removeModel(): Promise<void> {
  removeButton.disabled = true;
  const cache = await caches.open(MODEL.cacheName);
  await cache.delete(MODEL.url);
  await chrome.storage.local.remove(["modelInstalled", "modelVersion"]);
  await chrome.runtime.sendMessage({ target: "background", type: "MODEL_CHANGED" } satisfies ExtensionMessage);
  progressBar.style.width = "0";
  progressLabel.textContent = "Ready to download";
  progressValue.textContent = "0%";
  removeButton.classList.add("hidden");
  removeButton.disabled = false;
  downloadButton.classList.remove("hidden");
  downloadButton.disabled = false;
  downloadButton.textContent = "Download detector";
}

downloadButton.addEventListener("click", downloadModel);
removeButton.addEventListener("click", removeModel);
thresholdInput.addEventListener("input", () => {
  thresholdValue.textContent = `${thresholdInput.value}%`;
});
thresholdInput.addEventListener("change", () => chrome.storage.local.set({ threshold: Number(thresholdInput.value) / 100 }));

async function initialize(): Promise<void> {
  const { threshold = DEFAULT_THRESHOLD } = await chrome.storage.local.get("threshold");
  thresholdInput.value = String(Math.round(Number(threshold) * 100));
  thresholdValue.textContent = `${thresholdInput.value}%`;
  if (await isModelInstalled()) showInstalled();
}

initialize().catch((error) => {
  errorBox.textContent = error instanceof Error ? error.message : String(error);
});
