import { asyncBufferFromUrl, parquetRead, parquetReadObjects } from "hyparquet";
import { compressors } from "hyparquet-compressors";
import { mkdir, writeFile } from "node:fs/promises";
import { extname, resolve } from "node:path";

const REPOSITORY = "TheKernel01/AIGC-Detection-Benchmark";
const REVISION = "c91d9024a5a77ef06e2ec681b53f9caf08675663";
const SHARD = "data/test-00000-of-00060.parquet";
const SOURCE = `https://huggingface.co/datasets/${REPOSITORY}/resolve/${REVISION}/${SHARD}`;
const SOURCE_BYTES = 502_918_903;
const ROW_END = 417;
const requested = Number(process.argv.find((arg) => arg.startsWith("--per-class="))?.split("=")[1] ?? 100);

if (!Number.isInteger(requested) || requested < 16 || requested > 180) {
  throw new Error("--per-class must be an integer from 16 to 180.");
}

const destination = resolve("benchmark-curated-data");
await mkdir(resolve(destination, "ai"), { recursive: true });
await mkdir(resolve(destination, "real"), { recursive: true });

console.log("Reading labels from the pinned, test-only benchmark...");
const file = await asyncBufferFromUrl({ url: SOURCE, byteLength: SOURCE_BYTES });
const labels = await parquetReadObjects({
  file,
  columns: ["label", "generator"],
  rowStart: 0,
  rowEnd: ROW_END,
  compressors,
});

const generatorNames = {
  1: "adm",
  2: "biggan",
  3: "cyclegan",
  4: "dalle2",
  5: "gaugan",
  6: "glide",
  7: "midjourney",
  8: "progan",
  9: "sd14",
  10: "sd15",
  11: "sdxl",
  12: "stargan",
  13: "stylegan",
  14: "stylegan2",
  15: "vqdm",
  17: "wukong",
};
const fakeGenerators = Object.keys(generatorNames).map(Number);

function evenlySpaced(values, count) {
  if (values.length < count) throw new Error(`Only ${values.length} eligible rows found; ${count} requested.`);
  return Array.from({ length: count }, (_, position) => values[Math.floor(position * values.length / count)]);
}

const realRows = labels.flatMap((row, index) => Number(row.label) === 0 && Number(row.generator) === 0 ? [index] : []);
const selected = evenlySpaced(realRows, requested).map((index) => ({ index, folder: "real", generator: 0 }));

// The card describes generator 16 (WhichFaceIsReal) ambiguously while assigning
// it the fake label. Exclude it so every AI sample has unambiguous provenance.
const basePerGenerator = Math.floor(requested / fakeGenerators.length);
const extraGenerators = requested % fakeGenerators.length;
for (let position = 0; position < fakeGenerators.length; position++) {
  const generator = fakeGenerators[position];
  const count = basePerGenerator + (position < extraGenerators ? 1 : 0);
  const available = labels.flatMap((row, index) => Number(row.label) === 1 && Number(row.generator) === generator ? [index] : []);
  selected.push(...evenlySpaced(available, count).map((index) => ({ index, folder: "ai", generator })));
}
selected.sort((a, b) => a.index - b.index);

function extensionFor(path, bytes) {
  const extension = extname(path ?? "").toLowerCase();
  if ([".jpg", ".jpeg", ".png", ".webp", ".avif"].includes(extension)) return extension;
  if (bytes[0] === 0x89 && bytes[1] === 0x50) return ".png";
  if (bytes[0] === 0xff && bytes[1] === 0xd8) return ".jpg";
  if (bytes[0] === 0x52 && bytes[1] === 0x49) return ".webp";
  return ".img";
}

console.log(`Extracting ${requested} AI and ${requested} real images (about 100 MB)...`);
const selectedByIndex = new Map(selected.map((sample) => [sample.index, sample]));
const extracted = new Map();
await parquetRead({
  file,
  columns: ["image"],
  rowStart: 0,
  rowEnd: ROW_END,
  compressors,
  utf8: false,
  onPage({ pathInSchema, columnData, rowStart, rowEnd }) {
    const field = pathInSchema.at(-1);
    if (field !== "bytes" && field !== "path") return;
    for (let index = rowStart; index < rowEnd; index++) {
      if (!selectedByIndex.has(index)) continue;
      const record = extracted.get(index) ?? {};
      record[field] = columnData[index - rowStart];
      extracted.set(index, record);
    }
  },
});

function unwrap(value) {
  while (Array.isArray(value) && value.length <= 1) value = value[0];
  return value;
}

for (let position = 0; position < selected.length; position++) {
  const sample = selected[position];
  const image = extracted.get(sample.index) ?? {};
  const raw = unwrap(image.bytes);
  if (!raw) throw new Error(`Image bytes missing at test row ${sample.index}.`);
  const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
  const rawPath = unwrap(image.path);
  const path = rawPath instanceof Uint8Array ? new TextDecoder().decode(rawPath) : rawPath;
  const extension = extensionFor(path, bytes);
  const sourceName = sample.generator === 0 ? "real" : generatorNames[sample.generator];
  const filename = `${sourceName}-${String(sample.index).padStart(4, "0")}${extension}`;
  await writeFile(resolve(destination, sample.folder, filename), bytes);
  process.stdout.write(`\r${position + 1}/${selected.length}`);
}

const manifest = {
  source: `https://huggingface.co/datasets/${REPOSITORY}`,
  revision: REVISION,
  shard: SHARD,
  rows: [0, ROW_END],
  license: "Apache-2.0",
  labelMapping: { 0: "real", 1: "AI-generated" },
  excludedGenerator: { 16: "WhichFaceIsReal (ambiguous dataset-card description)" },
  perClass: requested,
  aiGenerators: Object.values(generatorNames),
};
await writeFile(resolve(destination, "MANIFEST.json"), `${JSON.stringify(manifest, null, 2)}\n`);

console.log(`\nReady: ${destination}`);
console.log("In LocalLens Settings -> Evaluation lab, choose benchmark-curated-data and judge LOCKED CHALLENGER unchanged.");
