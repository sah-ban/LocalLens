import {
  CANDIDATE_MODEL,
  DEFAULT_THRESHOLD,
  MODEL,
  formatBytes,
  isCandidateInstalled,
  type ExtensionMessage,
} from "./shared";

type Truth = "ai" | "real";
type Sample = { file: File; truth: Truth };
type Metrics = { aiTotal: number; realTotal: number; aiCorrect: number; realCorrect: number };
type ScoredSample = { truth: Truth; productionScore: number; candidateScore: number; fold: number };
type CachedScore = { productionScore: number; candidateScore: number };
type EnsembleConfig = { productionWeight: number; threshold: number };

const byId = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const picker = byId<HTMLInputElement>("dataset");
const runButton = byId<HTMLButtonElement>("run-benchmark");
const candidateButton = byId<HTMLButtonElement>("candidate-button");
const candidateProgress = byId<HTMLDivElement>("candidate-progress");
const candidateStatus = byId("candidate-status");
const progress = byId<HTMLDivElement>("benchmark-progress");
const status = byId("benchmark-status");
const counter = byId("benchmark-count");
const errorBox = byId("benchmark-error");
let samples: Sample[] = [];
let candidateReady = false;
const scoreCacheKey = `locallens-benchmark-${MODEL.version}-${CANDIDATE_MODEL.version}-ensemble-v1`;
const storedScores = JSON.parse(localStorage.getItem(scoreCacheKey) ?? "{}") as Record<string, CachedScore>;
const scoreCache = new Map<string, CachedScore>(Object.entries(storedScores));

function inferTruth(file: File): Truth | undefined {
  const path = (file.webkitRelativePath || file.name).toLowerCase();
  const parts = path.split(/[\\/_.\-\s]+/).filter(Boolean);
  if (parts.some((part) => ["real", "human", "authentic", "natural"].includes(part))) return "real";
  if (parts.some((part) => ["ai", "fake", "generated", "synthetic", "synth"].includes(part))) return "ai";
  return undefined;
}

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error ?? new Error(`Could not read ${file.name}.`));
    reader.readAsDataURL(file);
  });
}

function emptyMetrics(): Metrics {
  return { aiTotal: 0, realTotal: 0, aiCorrect: 0, realCorrect: 0 };
}

function record(metrics: Metrics, truth: Truth, aiScore: number, threshold = DEFAULT_THRESHOLD): void {
  const prediction: Truth = aiScore >= threshold ? "ai" : "real";
  if (truth === "ai") {
    metrics.aiTotal++;
    if (prediction === truth) metrics.aiCorrect++;
  } else {
    metrics.realTotal++;
    if (prediction === truth) metrics.realCorrect++;
  }
}

function percentages(metrics: Metrics): { balanced: number; ai: number; real: number } {
  const ai = metrics.aiCorrect / metrics.aiTotal;
  const real = metrics.realCorrect / metrics.realTotal;
  return { balanced: (ai + real) / 2, ai, real };
}

function render(prefix: "production" | "candidate" | "calibrated" | "tuned", metrics: Metrics): void {
  const result = percentages(metrics);
  byId(`${prefix}-balanced`).textContent = `${(result.balanced * 100).toFixed(1)}%`;
  byId(`${prefix}-ai`).textContent = `${(result.ai * 100).toFixed(1)}%`;
  byId(`${prefix}-real`).textContent = `${(result.real * 100).toFixed(1)}%`;
}

function ensembleScore(sample: ScoredSample, productionWeight: number): number {
  return sample.productionScore * productionWeight + sample.candidateScore * (1 - productionWeight);
}

function selectEnsemble(training: ScoredSample[]): EnsembleConfig {
  let best: EnsembleConfig = { productionWeight: 0.5, threshold: DEFAULT_THRESHOLD };
  let bestBalanced = -1;
  for (let weightStep = 0; weightStep <= 10; weightStep++) {
    const productionWeight = weightStep / 10;
    for (let thresholdStep = 1; thresholdStep < 100; thresholdStep++) {
      const threshold = thresholdStep / 100;
      const metrics = emptyMetrics();
      for (const sample of training) record(metrics, sample.truth, ensembleScore(sample, productionWeight), threshold);
      const balanced = percentages(metrics).balanced;
      const thresholdDistance = Math.abs(threshold - DEFAULT_THRESHOLD);
      const bestThresholdDistance = Math.abs(best.threshold - DEFAULT_THRESHOLD);
      const isSimplerTie = balanced === bestBalanced && (
        thresholdDistance < bestThresholdDistance
        || (thresholdDistance === bestThresholdDistance
          && Math.abs(productionWeight - 0.5) < Math.abs(best.productionWeight - 0.5))
      );
      if (balanced > bestBalanced || isSimplerTie) {
        bestBalanced = balanced;
        best = { productionWeight, threshold };
      }
    }
  }
  return best;
}

function selectCandidateThreshold(training: ScoredSample[]): number {
  let bestThreshold = DEFAULT_THRESHOLD;
  let bestBalanced = -1;
  for (let thresholdStep = 1; thresholdStep < 100; thresholdStep++) {
    const threshold = thresholdStep / 100;
    const metrics = emptyMetrics();
    for (const sample of training) record(metrics, sample.truth, sample.candidateScore, threshold);
    const balanced = percentages(metrics).balanced;
    if (balanced > bestBalanced || (balanced === bestBalanced && Math.abs(threshold - DEFAULT_THRESHOLD) < Math.abs(bestThreshold - DEFAULT_THRESHOLD))) {
      bestBalanced = balanced;
      bestThreshold = threshold;
    }
  }
  return bestThreshold;
}

function median(values: number[]): number {
  return [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
}

function crossValidatedEnsemble(scored: ScoredSample[]): { metrics: Metrics; suggestion: EnsembleConfig } {
  const metrics = emptyMetrics();
  const configs: EnsembleConfig[] = [];
  for (let fold = 0; fold < 5; fold++) {
    const config = selectEnsemble(scored.filter((sample) => sample.fold !== fold));
    configs.push(config);
    for (const sample of scored.filter((sample) => sample.fold === fold)) {
      record(metrics, sample.truth, ensembleScore(sample, config.productionWeight), config.threshold);
    }
  }
  return {
    metrics,
    suggestion: {
      productionWeight: median(configs.map((config) => config.productionWeight)),
      threshold: median(configs.map((config) => config.threshold)),
    },
  };
}

function crossValidatedCandidate(scored: ScoredSample[]): { metrics: Metrics; suggestion: number } {
  const metrics = emptyMetrics();
  const thresholds: number[] = [];
  for (let fold = 0; fold < 5; fold++) {
    const threshold = selectCandidateThreshold(scored.filter((sample) => sample.fold !== fold));
    thresholds.push(threshold);
    for (const sample of scored.filter((sample) => sample.fold === fold)) {
      record(metrics, sample.truth, sample.candidateScore, threshold);
    }
  }
  return { metrics, suggestion: median(thresholds) };
}

function fileKey(file: File): string {
  return `${file.webkitRelativePath || file.name}|${file.size}|${file.lastModified}`;
}

function updateRunState(): void {
  const hasBothLabels = samples.some((sample) => sample.truth === "ai") && samples.some((sample) => sample.truth === "real");
  runButton.disabled = !candidateReady || !hasBothLabels;
  if (!hasBothLabels) {
    runButton.textContent = "Choose a labeled dataset first";
    runButton.title = "Select a folder containing both ai and real subfolders.";
  } else if (!candidateReady) {
    runButton.textContent = "Download research model first";
    runButton.title = "Use the Download research model button above and wait until it is ready offline.";
  } else {
    runButton.textContent = "Run research benchmark";
    runButton.title = "";
  }
}

async function sha256(buffer: ArrayBuffer): Promise<string> {
  const hash = await crypto.subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(hash), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function showCandidateReady(): void {
  candidateReady = true;
  candidateProgress.style.width = "100%";
  candidateStatus.textContent = `${CANDIDATE_MODEL.name} ready offline`;
  candidateButton.textContent = "Research model downloaded";
  candidateButton.disabled = true;
  updateRunState();
}

async function downloadCandidate(): Promise<void> {
  candidateButton.disabled = true;
  errorBox.textContent = "";
  try {
    const response = await fetch(CANDIDATE_MODEL.url, { cache: "no-store" });
    if (!response.ok || !response.body) throw new Error(`Research model download failed (HTTP ${response.status}).`);
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      candidateProgress.style.width = `${Math.min(100, Math.round((loaded / CANDIDATE_MODEL.bytes) * 100))}%`;
      candidateStatus.textContent = `Downloading research model - ${formatBytes(loaded)} / ${formatBytes(CANDIDATE_MODEL.bytes)}`;
    }
    if (loaded !== CANDIDATE_MODEL.bytes) {
      throw new Error(`Research model size mismatch: expected ${CANDIDATE_MODEL.bytes}, received ${loaded}.`);
    }
    const bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
    candidateStatus.textContent = "Verifying research model SHA-256...";
    if (await sha256(bytes.buffer) !== CANDIDATE_MODEL.sha256) {
      throw new Error("Research model integrity check failed. Nothing was installed.");
    }
    const cache = await caches.open(CANDIDATE_MODEL.cacheName);
    await cache.put(CANDIDATE_MODEL.url, new Response(bytes, { headers: { "content-type": "application/octet-stream" } }));
    await caches.delete("locallens-candidate-v1");
    await caches.delete("locallens-research-smogy-v1");
    showCandidateReady();
  } catch (error) {
    const cache = await caches.open(CANDIDATE_MODEL.cacheName);
    await cache.delete(CANDIDATE_MODEL.url);
    candidateProgress.style.width = "0";
    candidateStatus.textContent = "Research model not downloaded";
    candidateButton.disabled = false;
    candidateButton.textContent = "Try research model download again";
    errorBox.textContent = error instanceof Error ? error.message : String(error);
  }
}

candidateButton.addEventListener("click", downloadCandidate);

picker.addEventListener("change", () => {
  const files = Array.from(picker.files ?? []).filter((file) => file.type.startsWith("image/"));
  samples = files.flatMap((file) => {
    const truth = inferTruth(file);
    return truth ? [{ file, truth }] : [];
  });
  const ai = samples.filter((sample) => sample.truth === "ai").length;
  const real = samples.length - ai;
  const ignored = files.length - samples.length;
  status.textContent = `${ai} AI - ${real} real${ignored ? ` - ${ignored} unlabeled ignored` : ""}`;
  counter.textContent = `0 / ${samples.length}`;
  errorBox.textContent = ai === 0 || real === 0 ? "Dataset must contain at least one clearly labeled AI and real image." : "";
  byId("results").classList.add("hidden");
  progress.style.width = "0";
  updateRunState();
});

runButton.addEventListener("click", async () => {
  runButton.disabled = true;
  picker.disabled = true;
  errorBox.textContent = "";
  const production = emptyMetrics();
  const candidate = emptyMetrics();
  const scored: ScoredSample[] = [];
  const truthCounts: Record<Truth, number> = { ai: 0, real: 0 };
  try {
    const modelStatus = await chrome.runtime.sendMessage({ target: "background", type: "MODEL_STATUS" } satisfies ExtensionMessage);
    if (!modelStatus?.installed) throw new Error("Install the production detector in settings before benchmarking.");
    if (!(await isCandidateInstalled())) throw new Error("Download the research model first.");

    for (let index = 0; index < samples.length; index++) {
      const sample = samples[index];
      status.textContent = `Analyzing ${sample.file.name}`;
      const key = fileKey(sample.file);
      let cached = scoreCache.get(key);
      if (!cached) {
        const response = await chrome.runtime.sendMessage({
          target: "background",
          type: "CLASSIFY_EXPERIMENT",
          requestId: `ensemble-${Date.now()}-${index}`,
          url: await fileToDataUrl(sample.file),
        } satisfies ExtensionMessage);
        if (!response?.ok) throw new Error(`${sample.file.name}: ${response?.error || "analysis failed"}`);
        cached = response.experiment as CachedScore;
        scoreCache.set(key, cached);
        localStorage.setItem(scoreCacheKey, JSON.stringify(Object.fromEntries(scoreCache)));
      }
      const scoredSample: ScoredSample = {
        truth: sample.truth,
        productionScore: cached.productionScore,
        candidateScore: cached.candidateScore,
        fold: truthCounts[sample.truth]++ % 5,
      };
      scored.push(scoredSample);
      record(production, sample.truth, scoredSample.productionScore);
      record(candidate, sample.truth, scoredSample.candidateScore);
      const completed = index + 1;
      progress.style.width = `${Math.round((completed / samples.length) * 100)}%`;
      counter.textContent = `${completed} / ${samples.length}`;
    }
    const calibrated = crossValidatedCandidate(scored);
    const tuned = crossValidatedEnsemble(scored);
    render("production", production);
    render("candidate", candidate);
    render("calibrated", calibrated.metrics);
    render("tuned", tuned.metrics);
    byId("calibrated-config").textContent = `${Math.round(calibrated.suggestion * 100)}% raw -> 65% displayed`;
    byId("tuned-config").textContent = `${Math.round(tuned.suggestion.productionWeight * 100)}% production + ${Math.round((1 - tuned.suggestion.productionWeight) * 100)}% candidate; ${Math.round(tuned.suggestion.threshold * 100)}% raw -> 65% displayed`;
    byId("results").classList.remove("hidden");
    status.textContent = "Research benchmark complete";
  } catch (error) {
    errorBox.textContent = error instanceof Error ? error.message : String(error);
    status.textContent = "Benchmark stopped";
  } finally {
    picker.disabled = false;
    updateRunState();
  }
});

isCandidateInstalled().then((installed) => {
  if (installed) showCandidateReady();
}).catch((error) => {
  errorBox.textContent = error instanceof Error ? error.message : String(error);
});
