import * as ort from "onnxruntime-web/wasm";
import { CANDIDATE_MODEL, MODEL, labelForScore, softmaxPair, type Detection, type ExtensionMessage } from "./shared";

ort.env.wasm.wasmPaths = chrome.runtime.getURL("wasm/");
ort.env.wasm.numThreads = 1;

let sessionPromise: Promise<ort.InferenceSession> | null = null;
let candidateSessionPromise: Promise<ort.InferenceSession> | null = null;
let queue = Promise.resolve();

async function loadCachedSession(model: typeof MODEL | typeof CANDIDATE_MODEL, announce: boolean): Promise<ort.InferenceSession> {
  if (announce) {
    void chrome.runtime.sendMessage({ target: "content", type: "MODEL_PROGRESS", phase: "loading" } satisfies ExtensionMessage).catch(() => undefined);
  }
  const cache = await caches.open(model.cacheName);
  const cached = await cache.match(model.url);
  if (!cached) throw new Error(`${model.name} is missing from local cache.`);
  const weights = await cached.arrayBuffer();

  const session = await ort.InferenceSession.create(weights, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  if (announce) {
    void chrome.runtime.sendMessage({ target: "content", type: "MODEL_PROGRESS", phase: "ready" } satisfies ExtensionMessage).catch(() => undefined);
  }
  return session;
}

function getSession(): Promise<ort.InferenceSession> {
  sessionPromise ??= loadCachedSession(MODEL, true).catch((error) => {
    sessionPromise = null;
    throw error;
  });
  return sessionPromise;
}

function getCandidateSession(): Promise<ort.InferenceSession> {
  candidateSessionPromise ??= loadCachedSession(CANDIDATE_MODEL, false).catch((error) => {
    candidateSessionPromise = null;
    throw error;
  });
  return candidateSessionPromise;
}

async function fetchImage(url: string): Promise<Blob> {
  const response = await fetch(url, { cache: "force-cache", credentials: "include" });
  if (!response.ok) throw new Error(`Could not read image (HTTP ${response.status}).`);
  const blob = await response.blob();
  if (!blob.type.startsWith("image/") && !url.startsWith("data:image/")) throw new Error("The resource is not an image.");
  if (blob.size > 40_000_000) throw new Error("Image exceeds the 40 MB safety limit.");
  return blob;
}

async function metadataSignal(blob: Blob): Promise<string | undefined> {
  const sample = blob.size <= 300_000
    ? await blob.arrayBuffer()
    : await new Blob([blob.slice(0, 220_000), blob.slice(-80_000)]).arrayBuffer();
  const text = new TextDecoder("latin1").decode(sample).toLowerCase();
  const markers: Array<[string, string]> = [
    ["stable diffusion", "Stable Diffusion metadata"],
    ["automatic1111", "AUTOMATIC1111 metadata"],
    ["comfyui", "ComfyUI metadata"],
    ["midjourney", "Midjourney metadata"],
    ["dall-e", "DALL·E metadata"],
    ["invokeai", "InvokeAI metadata"],
    ["fooocus", "Fooocus metadata"],
    ["novelai", "NovelAI metadata"],
  ];
  return markers.find(([needle]) => text.includes(needle))?.[1];
}

type DetectorModel = typeof MODEL | typeof CANDIDATE_MODEL;

function canvasToTensor(ctx: CanvasRenderingContext2D, model: DetectorModel): Float32Array {
  const rgba = ctx.getImageData(0, 0, model.inputSize, model.inputSize).data;
  const plane = model.inputSize * model.inputSize;
  const chw = new Float32Array(plane * 3);
  for (let pixel = 0; pixel < plane; pixel++) {
    const source = pixel * 4;
    chw[pixel] = (rgba[source] / 255 - model.mean[0]) / model.std[0];
    chw[plane + pixel] = (rgba[source + 1] / 255 - model.mean[1]) / model.std[1];
    chw[plane * 2 + pixel] = (rgba[source + 2] / 255 - model.mean[2]) / model.std[2];
  }
  return chw;
}

async function preprocessImage(blob: Blob, model: DetectorModel): Promise<Float32Array> {
  const bitmap = await createImageBitmap(blob);
  try {
    const canvas = document.querySelector<HTMLCanvasElement>("#inference-canvas")!;
    canvas.width = model.inputSize;
    canvas.height = model.inputSize;
    const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, model.inputSize, model.inputSize);
    if (model.resizeMode === "shorter-side-center-crop") {
      // torchvision Resize(440) preserves aspect ratio, then CenterCrop(384).
      const sourceSide = Math.min(bitmap.width, bitmap.height) * model.inputSize / model.resizeSize;
      const sourceX = (bitmap.width - sourceSide) / 2;
      const sourceY = (bitmap.height - sourceSide) / 2;
      ctx.drawImage(bitmap, sourceX, sourceY, sourceSide, sourceSide, 0, 0, model.inputSize, model.inputSize);
    } else {
      ctx.drawImage(bitmap, 0, 0, bitmap.width, bitmap.height, 0, 0, model.inputSize, model.inputSize);
    }
    return canvasToTensor(ctx, model);
  } finally {
    bitmap.close();
  }
}

async function runScore(session: ort.InferenceSession, input: Float32Array, model: DetectorModel): Promise<number> {
  const output = await session.run({
    [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, model.inputSize, model.inputSize]),
  });
  const values = Array.from(output[session.outputNames[0]].data as Float32Array);
  if (values.length < 2) throw new Error("Detector returned an invalid output.");
  return softmaxPair(values[0], values[1])[model.aiClassIndex];
}

async function classify(url: string, threshold: number): Promise<Detection> {
  const started = performance.now();
  const blob = await fetchImage(url);
  const [input, signal, session] = await Promise.all([preprocessImage(blob, MODEL), metadataSignal(blob), getSession()]);
  const rawScore = await runScore(session, input, MODEL);
  let aiScore = rawScore;
  let realScore = 1 - aiScore;
  if (signal) {
    aiScore = Math.max(aiScore, 0.99);
    realScore = 1 - aiScore;
  }
  return {
    aiScore,
    realScore,
    label: labelForScore(aiScore, threshold),
    signal,
    views: 1,
    viewScores: [rawScore],
    elapsedMs: Math.round(performance.now() - started),
  };
}

async function classifyExperiment(url: string): Promise<{ productionScore: number; candidateScore: number; signal?: string; elapsedMs: number }> {
  const started = performance.now();
  const blob = await fetchImage(url);
  const [productionInput, candidateInput, signal] = await Promise.all([
    preprocessImage(blob, MODEL),
    preprocessImage(blob, CANDIDATE_MODEL),
    metadataSignal(blob),
  ]);
  const productionScore = await runScore(await getSession(), productionInput, MODEL);
  const candidateScore = await runScore(await getCandidateSession(), candidateInput, CANDIDATE_MODEL);
  return {
    productionScore: signal ? Math.max(productionScore, 0.99) : productionScore,
    candidateScore: signal ? Math.max(candidateScore, 0.99) : candidateScore,
    signal,
    elapsedMs: Math.round(performance.now() - started),
  };
}

chrome.runtime.onMessage.addListener((message: ExtensionMessage, _sender, sendResponse) => {
  if (message?.target !== "offscreen") return false;
  if (message.type === "PING") {
    sendResponse({ ok: true });
    return false;
  }
  if (message.type !== "CLASSIFY" && message.type !== "CLASSIFY_EXPERIMENT") return false;

  const job = queue.then(async () => message.type === "CLASSIFY"
    ? { kind: "production" as const, value: await classify(message.url, message.threshold) }
    : { kind: "experiment" as const, value: await classifyExperiment(message.url) });
  queue = job.then(() => undefined, () => undefined);
  job.then(
    (result) => sendResponse(result.kind === "production"
      ? { ok: true, requestId: message.requestId, detection: result.value }
      : { ok: true, requestId: message.requestId, experiment: result.value }),
    (error: unknown) => sendResponse({ ok: false, requestId: message.requestId, error: error instanceof Error ? error.message : String(error) }),
  );
  return true;
});
