export const MODEL = {
  name: "SigLIP AI vs Human",
  version: "6be09e76c75bc31b82fca83c0ad6ad7153e78c97",
  url: "https://huggingface.co/Skarn55/ai_detection/resolve/6be09e76c75bc31b82fca83c0ad6ad7153e78c97/siglip_model.onnx",
  sha256: "833aca871660f97422cab0fbd365c36fd2b1226e97c30ca31c95a08391e64124",
  bytes: 343_469_739,
  cacheName: "locallens-model-v1",
  inputSize: 224,
  resizeMode: "stretch",
  mean: [0.5, 0.5, 0.5],
  std: [0.5, 0.5, 0.5],
  aiClassIndex: 0,
} as const;

export const CANDIDATE_MODEL = {
  name: "Community Forensics ViT",
  version: "f9fc6516b37cd7d1bec3b94847b3682ce97249f0",
  url: "https://huggingface.co/onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX/resolve/f9fc6516b37cd7d1bec3b94847b3682ce97249f0/onnx/model_q4.onnx",
  sha256: "263c46052167a15b981848465b8adb9f28dbd1f9ad8ecf8157cb05d876f7091b",
  bytes: 24_416_892,
  cacheName: "locallens-research-commfor-v1",
  inputSize: 384,
  resizeMode: "shorter-side-center-crop",
  resizeSize: 440,
  mean: [0.485, 0.456, 0.406],
  std: [0.229, 0.224, 0.225],
  // Community Forensics trains with real=0 and fake=1.
  aiClassIndex: 1,
} as const;

export const DEFAULT_THRESHOLD = 0.65;

export type Detection = {
  aiScore: number;
  realScore: number;
  label: "ai" | "real" | "uncertain";
  signal?: string;
  views?: number;
  viewScores?: number[];
  elapsedMs: number;
};

export type ExtensionMessage =
  | { target: "background"; type: "CLASSIFY"; requestId: string; url: string }
  | { target: "background"; type: "CLASSIFY_EXPERIMENT"; requestId: string; url: string }
  | { target: "background"; type: "MODEL_STATUS" }
  | { target: "background"; type: "MODEL_CHANGED" }
  | { target: "background"; type: "RESCAN_ACTIVE_TAB" }
  | { target: "offscreen"; type: "CLASSIFY"; requestId: string; url: string; threshold: number }
  | { target: "offscreen"; type: "CLASSIFY_EXPERIMENT"; requestId: string; url: string; threshold: number }
  | { target: "offscreen"; type: "PING" }
  | { target: "content"; type: "RESCAN" }
  | { target: "content"; type: "PAGE_STATS" }
  | { target: "content"; type: "MODEL_PROGRESS"; phase: "loading" | "ready" };

export type PageStats = { total: number; ai: number; real: number; uncertain: number };

export async function isModelInstalled(): Promise<boolean> {
  const cache = await caches.open(MODEL.cacheName);
  return Boolean(await cache.match(MODEL.url));
}

export async function isCandidateInstalled(): Promise<boolean> {
  const cache = await caches.open(CANDIDATE_MODEL.cacheName);
  return Boolean(await cache.match(CANDIDATE_MODEL.url));
}

export function labelForScore(aiScore: number, threshold: number): Detection["label"] {
  if (aiScore >= threshold) return "ai";
  if (1 - aiScore >= threshold) return "real";
  return "uncertain";
}

export function softmaxPair(a: number, b: number): [number, number] {
  const max = Math.max(a, b);
  const ea = Math.exp(a - max);
  const eb = Math.exp(b - max);
  const sum = ea + eb;
  return [ea / sum, eb / sum];
}

export function weightedMean(values: number[], weights: number[]): number {
  if (values.length === 0 || values.length !== weights.length) throw new Error("Scores and weights must have equal non-zero lengths.");
  const totalWeight = weights.reduce((sum, weight) => sum + weight, 0);
  if (totalWeight <= 0) throw new Error("Score weights must sum to a positive value.");
  return values.reduce((sum, value, index) => sum + value * weights[index], 0) / totalWeight;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1_000_000) return `${(bytes / 1_000).toFixed(0)} KB`;
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}
