import type { ExtensionMessage, PageStats } from "./shared";

const byId = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const setupButton = byId<HTMLButtonElement>("setup-button");
const rescanButton = byId<HTMLButtonElement>("rescan-button");

function renderStatus(installed: boolean, lastError: string): void {
  byId("status-dot").classList.toggle("ready", installed && !lastError);
  byId("status-dot").classList.toggle("error", Boolean(lastError));
  byId("status-title").textContent = lastError ? "Last scan failed" : installed ? "Detector ready" : "Setup required";
  byId("status-copy").textContent = lastError || (installed ? "Local model available offline" : "Download the model once to begin");
  byId("status-copy").title = lastError;
  setupButton.textContent = installed ? "Detector settings" : "Open setup";
  rescanButton.disabled = !installed;
}

async function refreshStatus(): Promise<void> {
  // Read the status directly instead of waking the MV3 service worker every
  // time the popup opens. Setup owns this durable installation flag.
  const { modelInstalled = false, lastError } = await chrome.storage.local.get(["modelInstalled", "lastError"]);
  renderStatus(Boolean(modelInstalled), typeof lastError === "string" ? lastError : "");
}

function withTimeout<T>(promise: Promise<T>, milliseconds: number): Promise<T> {
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => reject(new Error("Timed out")), milliseconds);
    promise.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      (error) => {
        clearTimeout(timer);
        reject(error);
      },
    );
  });
}

async function refreshPageStats(): Promise<void> {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab.id) return;
    const page = await withTimeout(
      chrome.tabs.sendMessage(tab.id, { target: "content", type: "PAGE_STATS" } satisfies ExtensionMessage),
      400,
    );
    const stats: PageStats = page?.stats ?? { total: 0, ai: 0, real: 0, uncertain: 0 };
    byId("stat-total").textContent = String(stats.total);
    byId("stat-ai").textContent = String(stats.ai);
    byId("stat-real").textContent = String(stats.real);
  } catch {
    // Restricted pages do not have a content script. Keeping the default zero
    // values is faster and avoids replacing the detector's useful status.
  }
}

setupButton.addEventListener("click", () => chrome.runtime.openOptionsPage());
rescanButton.addEventListener("click", async () => {
  rescanButton.disabled = true;
  rescanButton.textContent = "Rescanning…";
  await chrome.runtime.sendMessage({ target: "background", type: "RESCAN_ACTIVE_TAB" } satisfies ExtensionMessage);
  setTimeout(() => window.close(), 350);
});

refreshStatus().catch((error) => {
  byId("status-dot").classList.add("error");
  byId("status-title").textContent = "Extension error";
  byId("status-copy").textContent = error instanceof Error ? error.message : String(error);
});
void refreshPageStats();
