import * as ort from "onnxruntime-web";
import sharp from "sharp";
import { createHash } from "node:crypto";
import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

const MODEL = {
  url: "https://huggingface.co/onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX/resolve/f9fc6516b37cd7d1bec3b94847b3682ce97249f0/onnx/model_q4.onnx",
  bytes: 24_416_892,
  sha256: "263c46052167a15b981848465b8adb9f28dbd1f9ad8ecf8157cb05d876f7091b",
  inputSize: 384,
  resizeSize: 440,
  mean: [0.485, 0.456, 0.406],
  std: [0.229, 0.224, 0.225],
};

const dataset = resolve(process.argv.find((arg) => arg.startsWith("--dataset="))?.slice(10) ?? "benchmark-curated-data");
const cacheDirectory = resolve(".benchmark-model-cache");
const modelPath = resolve(cacheDirectory, "community-forensics-q4.onnx");
ort.env.wasm.numThreads = 1;

function digest(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

async function loadVerifiedWeights() {
  await mkdir(cacheDirectory, { recursive: true });
  try {
    const cached = await readFile(modelPath);
    if (cached.byteLength === MODEL.bytes && digest(cached) === MODEL.sha256) return cached;
  } catch {
    // Download a fresh verified copy below.
  }
  console.log("Downloading pinned Community Forensics Q4 model...");
  const response = await fetch(MODEL.url, { redirect: "follow" });
  if (!response.ok) throw new Error(`Model download failed (HTTP ${response.status}).`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes.byteLength !== MODEL.bytes || digest(bytes) !== MODEL.sha256) {
    throw new Error("Model size or SHA-256 verification failed.");
  }
  await writeFile(modelPath, bytes);
  return bytes;
}

async function imageTensor(path) {
  const metadata = await sharp(path).metadata();
  if (!metadata.width || !metadata.height) throw new Error(`Missing image dimensions: ${path}`);
  const scale = MODEL.resizeSize / Math.min(metadata.width, metadata.height);
  const resizedWidth = Math.max(MODEL.inputSize, Math.round(metadata.width * scale));
  const resizedHeight = Math.max(MODEL.inputSize, Math.round(metadata.height * scale));
  const left = Math.floor((resizedWidth - MODEL.inputSize) / 2);
  const top = Math.floor((resizedHeight - MODEL.inputSize) / 2);
  const { data, info } = await sharp(path)
    .flatten({ background: "#ffffff" })
    .toColourspace("srgb")
    .resize(resizedWidth, resizedHeight, { fit: "fill", kernel: "cubic" })
    .extract({ left, top, width: MODEL.inputSize, height: MODEL.inputSize })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });
  if (info.channels < 3) throw new Error(`Expected RGB pixels: ${path}`);
  const plane = MODEL.inputSize * MODEL.inputSize;
  const tensor = new Float32Array(plane * 3);
  for (let pixel = 0; pixel < plane; pixel++) {
    for (let channel = 0; channel < 3; channel++) {
      tensor[channel * plane + pixel] = (data[pixel * info.channels + channel] / 255 - MODEL.mean[channel]) / MODEL.std[channel];
    }
  }
  return tensor;
}

function softmaxAi(values) {
  const max = Math.max(values[0], values[1]);
  const real = Math.exp(values[0] - max);
  const fake = Math.exp(values[1] - max);
  return fake / (real + fake);
}

function metrics(samples, threshold, flip = false) {
  let aiCorrect = 0;
  let realCorrect = 0;
  let aiTotal = 0;
  let realTotal = 0;
  for (const sample of samples) {
    const score = flip ? 1 - sample.score : sample.score;
    const predictedAi = score >= threshold;
    if (sample.truth === "ai") {
      aiTotal++;
      if (predictedAi) aiCorrect++;
    } else {
      realTotal++;
      if (!predictedAi) realCorrect++;
    }
  }
  const ai = aiCorrect / aiTotal;
  const real = realCorrect / realTotal;
  return { balanced: (ai + real) / 2, ai, real };
}

function selectThreshold(samples, flip = false) {
  let best = { threshold: 0.65, balanced: -1 };
  for (let step = 1; step < 100; step++) {
    const threshold = step / 100;
    const balanced = metrics(samples, threshold, flip).balanced;
    if (balanced > best.balanced || (balanced === best.balanced && Math.abs(threshold - 0.65) < Math.abs(best.threshold - 0.65))) {
      best = { threshold, balanced };
    }
  }
  return best.threshold;
}

function crossValidated(samples, flip = false) {
  const predictions = [];
  const thresholds = [];
  for (let fold = 0; fold < 5; fold++) {
    const threshold = selectThreshold(samples.filter((sample) => sample.fold !== fold), flip);
    thresholds.push(threshold);
    predictions.push(...samples.filter((sample) => sample.fold === fold).map((sample) => ({ ...sample, score: flip ? 1 - sample.score : sample.score, threshold })));
  }
  let aiCorrect = 0;
  let realCorrect = 0;
  let aiTotal = 0;
  let realTotal = 0;
  for (const sample of predictions) {
    const predictedAi = sample.score >= sample.threshold;
    if (sample.truth === "ai") {
      aiTotal++;
      if (predictedAi) aiCorrect++;
    } else {
      realTotal++;
      if (!predictedAi) realCorrect++;
    }
  }
  thresholds.sort((a, b) => a - b);
  const ai = aiCorrect / aiTotal;
  const real = realCorrect / realTotal;
  return { balanced: (ai + real) / 2, ai, real, threshold: thresholds[2] };
}

function percent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

const entries = [];
for (const truth of ["ai", "real"]) {
  const files = (await readdir(resolve(dataset, truth), { withFileTypes: true }))
    .filter((entry) => entry.isFile() && /\.(avif|jpe?g|png|webp)$/i.test(entry.name))
    .sort((a, b) => a.name.localeCompare(b.name));
  files.forEach((entry, index) => entries.push({ path: resolve(dataset, truth, entry.name), name: entry.name, truth, fold: index % 5 }));
}
if (!entries.some((entry) => entry.truth === "ai") || !entries.some((entry) => entry.truth === "real")) {
  throw new Error("Dataset must contain non-empty ai and real directories.");
}

const weights = await loadVerifiedWeights();
console.log("Loading model in ONNX Runtime Web...");
const session = await ort.InferenceSession.create(weights, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
const scored = [];
for (let index = 0; index < entries.length; index++) {
  const sample = entries[index];
  const input = await imageTensor(sample.path);
  const output = await session.run({
    [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, MODEL.inputSize, MODEL.inputSize]),
  });
  const values = Array.from(output[session.outputNames[0]].data);
  if (values.length !== 2) throw new Error(`Unexpected model output for ${sample.name}.`);
  scored.push({ ...sample, score: softmaxAi(values) });
  if ((index + 1) % 10 === 0 || index + 1 === entries.length) process.stdout.write(`\r${index + 1}/${entries.length}`);
}
console.log("\n");

const fixed = metrics(scored, 0.65);
const calibrated = crossValidated(scored);
const reversed = crossValidated(scored, true);
console.log(`Fixed 65%: ${percent(fixed.balanced)} balanced; AI ${percent(fixed.ai)}; real ${percent(fixed.real)}`);
console.log(`5-fold calibrated: ${percent(calibrated.balanced)} balanced; AI ${percent(calibrated.ai)}; real ${percent(calibrated.real)}; ${Math.round(calibrated.threshold * 100)}% raw -> 65% displayed`);
console.log(`Orientation sanity check (reversed): ${percent(reversed.balanced)} balanced`);
if (reversed.balanced > calibrated.balanced) throw new Error("Model class orientation appears reversed; do not promote this configuration.");
