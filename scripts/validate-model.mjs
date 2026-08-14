import * as ort from "onnxruntime-web";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";

const modelPath = resolve(process.argv[2] ?? ".tmp-validation/siglip_model.onnx");
const inputSize = Number(process.argv.find((arg) => arg.startsWith("--size="))?.split("=")[1] ?? 224);
const outputCount = Number(process.argv.find((arg) => arg.startsWith("--outputs="))?.split("=")[1] ?? 2);
ort.env.wasm.numThreads = 1;

console.log(`Loading ${modelPath}`);
const weights = await readFile(modelPath);
const session = await ort.InferenceSession.create(weights, {
  executionProviders: ["wasm"],
  graphOptimizationLevel: "all",
});
console.log(`Inputs: ${session.inputNames.join(", ")}`);
console.log(`Outputs: ${session.outputNames.join(", ")}`);

const pixels = new Float32Array(1 * 3 * inputSize * inputSize);
const output = await session.run({
  [session.inputNames[0]]: new ort.Tensor("float32", pixels, [1, 3, inputSize, inputSize]),
});
const result = output[session.outputNames[0]];
console.log(`Output dimensions: [${result.dims.join(", ")}]`);
console.log(`Output values: ${Array.from(result.data).join(", ")}`);

if (result.dims.at(-1) !== outputCount || result.data.length !== outputCount) {
  throw new Error(`Expected ${outputCount} output value(s).`);
}
console.log("Model contract validation passed.");
