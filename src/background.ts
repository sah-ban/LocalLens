import { DEFAULT_THRESHOLD, isCandidateInstalled, isModelInstalled, type ExtensionMessage } from "./shared";

let creatingOffscreen: Promise<void> | null = null;

async function waitForOffscreenReady(): Promise<void> {
  for (let attempt = 0; attempt < 50; attempt++) {
    try {
      const response = await chrome.runtime.sendMessage({ target: "offscreen", type: "PING" } satisfies ExtensionMessage);
      if (response?.ok) return;
    } catch {
      // Chrome creates the document before its module necessarily registers a listener.
    }
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  throw new Error("The local inference document did not start.");
}

async function ensureOffscreen(): Promise<void> {
  if (await chrome.offscreen.hasDocument()) {
    await waitForOffscreenReady();
    return;
  }
  if (!creatingOffscreen) {
    creatingOffscreen = chrome.offscreen
      .createDocument({
        url: "offscreen.html",
        reasons: [chrome.offscreen.Reason.WORKERS],
        justification: "Keep local ONNX image inference available across webpage scans",
      })
      .finally(() => {
        creatingOffscreen = null;
      });
  }
  await creatingOffscreen;
  await waitForOffscreenReady();
}

async function getThreshold(): Promise<number> {
  const { threshold = DEFAULT_THRESHOLD } = await chrome.storage.local.get("threshold");
  return Number(threshold);
}

async function handleMessage(message: ExtensionMessage, sender: chrome.runtime.MessageSender) {
  if (message.target !== "background") return undefined;

  switch (message.type) {
    case "CLASSIFY": {
      if (!(await isModelInstalled())) {
        return { ok: false, code: "MODEL_MISSING", error: "Detector setup is required." };
      }
      await ensureOffscreen();
      const threshold = await getThreshold();
      const response = await chrome.runtime.sendMessage({
        target: "offscreen",
        type: "CLASSIFY",
        requestId: message.requestId,
        url: message.url,
        threshold,
      } satisfies ExtensionMessage);
      if (response?.ok) await chrome.storage.local.remove("lastError");
      else await chrome.storage.local.set({ lastError: response?.error || "Unknown local inference failure." });
      return response;
    }
    case "CLASSIFY_EXPERIMENT": {
      if (!(await isModelInstalled())) {
        return { ok: false, code: "MODEL_MISSING", error: "Detector setup is required." };
      }
      if (!(await isCandidateInstalled())) {
        return { ok: false, code: "CANDIDATE_MISSING", error: "Download the evaluation research model first." };
      }
      await ensureOffscreen();
      const response = await chrome.runtime.sendMessage({
        target: "offscreen",
        type: "CLASSIFY_EXPERIMENT",
        requestId: message.requestId,
        url: message.url,
        threshold: await getThreshold(),
      } satisfies ExtensionMessage);
      return response;
    }
    case "MODEL_STATUS": {
      const installed = await isModelInstalled();
      const { lastError } = await chrome.storage.local.get("lastError");
      return { ok: true, installed, threshold: await getThreshold(), lastError };
    }
    case "MODEL_CHANGED": {
      const installed = await isModelInstalled();
      if (!installed && (await chrome.offscreen.hasDocument())) await chrome.offscreen.closeDocument();
      return { ok: true, installed };
    }
    case "RESCAN_ACTIVE_TAB": {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab.id) return { ok: false };
      await chrome.tabs.sendMessage(tab.id, { target: "content", type: "RESCAN" } satisfies ExtensionMessage);
      return { ok: true };
    }
    default:
      return undefined;
  }
}

chrome.runtime.onInstalled.addListener(({ reason }) => {
  if (reason === "install") chrome.runtime.openOptionsPage();
});

chrome.runtime.onMessage.addListener((message: ExtensionMessage, sender, sendResponse) => {
  if (message?.target !== "background") return false;
  handleMessage(message, sender)
    .then(sendResponse)
    .catch(async (error: unknown) => {
      const reason = error instanceof Error ? error.message : String(error);
      if (message.type === "CLASSIFY") await chrome.storage.local.set({ lastError: reason });
      sendResponse({ ok: false, error: reason });
    });
  return true;
});
