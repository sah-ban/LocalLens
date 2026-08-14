import { describe, expect, it } from "vitest";
import { CANDIDATE_MODEL, formatBytes, labelForScore, softmaxPair, weightedMean } from "../src/shared";

describe("score classification", () => {
  it("uses the bounty's 65% AI threshold exactly", () => {
    expect(labelForScore(0.6499, 0.65)).toBe("uncertain");
    expect(labelForScore(0.65, 0.65)).toBe("ai");
    expect(labelForScore(0.2, 0.65)).toBe("real");
  });

  it("keeps the ambiguous interval explicit", () => {
    expect(labelForScore(0.5, 0.65)).toBe("uncertain");
    expect(labelForScore(0.36, 0.65)).toBe("uncertain");
    expect(labelForScore(0.35, 0.65)).toBe("real");
  });
});

describe("stable softmax", () => {
  it("converts logits to probabilities without overflow", () => {
    const [ai, real] = softmaxPair(10_000, 9_999);
    expect(ai).toBeCloseTo(0.731058, 5);
    expect(real).toBeCloseTo(0.268941, 5);
    expect(ai + real).toBeCloseTo(1, 12);
  });
});

describe("download display", () => {
  it("formats decimal model sizes", () => {
    expect(formatBytes(343_469_739)).toBe("343.5 MB");
  });

  it("pins the evaluation research model's size and integrity digest", () => {
    expect(formatBytes(CANDIDATE_MODEL.bytes)).toBe("24.4 MB");
    expect(CANDIDATE_MODEL.sha256).toMatch(/^[a-f0-9]{64}$/);
    expect(CANDIDATE_MODEL.inputSize).toBe(384);
    expect(CANDIDATE_MODEL.aiClassIndex).toBe(1);
    expect(CANDIDATE_MODEL.mean).toEqual([0.485, 0.456, 0.406]);
  });
});

describe("multi-view aggregation", () => {
  it("weights the full image more strongly than its detail crop", () => {
    expect(weightedMean([0.8, 0.4], [0.6, 0.4])).toBeCloseTo(0.64, 12);
  });

  it("rejects malformed score groups", () => {
    expect(() => weightedMean([0.5], [])).toThrow();
  });
});
