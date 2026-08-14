import { asyncBufferFromUrl, parquetMetadataAsync, parquetRead, parquetReadObjects, parquetSchema } from "hyparquet";
import { compressors } from "hyparquet-compressors";
import { mkdir, writeFile } from "node:fs/promises";
import { extname, resolve } from "node:path";

const SOURCE = "https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-dataset/resolve/main/data/test-00000-of-00001.parquet";
const SOURCE_BYTES = 346_196_918;
const requested = Number(process.argv.find((arg) => arg.startsWith("--per-class="))?.split("=")[1] ?? 100);
if (!Number.isInteger(requested) || requested < 1 || requested > 500) {
  throw new Error("--per-class must be an integer from 1 to 500.");
}

const destination = resolve("benchmark-data");
await mkdir(resolve(destination, "ai"), { recursive: true });
await mkdir(resolve(destination, "real"), { recursive: true });

console.log("Reading labels from the public test split…");
const file = await asyncBufferFromUrl({ url: SOURCE, byteLength: SOURCE_BYTES });
if (process.argv.includes("--inspect")) {
  const metadata = await parquetMetadataAsync(file);
  console.log(JSON.stringify(parquetSchema(metadata), (_, value) => typeof value === "bigint" ? Number(value) : value, 2));
  process.exit(0);
}
const labels = await parquetReadObjects({
  file,
  columns: ["label"],
  rowStart: 0,
  rowEnd: 1000,
  compressors,
});

// Dataset schema: 0 = fake/AI, 1 = real. Take evenly distributed indices so
// the sample does not depend on the original file ordering.
function selectIndices(label, count) {
  const available = labels.flatMap((row, index) => Number(row.label) === label ? [index] : []);
  if (available.length < count) throw new Error(`Only ${available.length} rows found for label ${label}.`);
  return Array.from({ length: count }, (_, position) => available[Math.floor(position * available.length / count)]);
}

const selected = [
  ...selectIndices(0, requested).map((index) => ({ index, folder: "ai" })),
  ...selectIndices(1, requested).map((index) => ({ index, folder: "real" })),
].sort((a, b) => a.index - b.index);

function extensionFor(path, bytes) {
  const extension = extname(path ?? "").toLowerCase();
  if ([".jpg", ".jpeg", ".png", ".webp", ".avif"].includes(extension)) return extension;
  if (bytes[0] === 0x89 && bytes[1] === 0x50) return ".png";
  if (bytes[0] === 0xff && bytes[1] === 0xd8) return ".jpg";
  if (bytes[0] === 0x52 && bytes[1] === 0x49) return ".webp";
  return ".img";
}

console.log(`Downloading ${requested} AI and ${requested} real test images (up to 346 MB)...`);
const selectedByIndex = new Map(selected.map((sample) => [sample.index, sample]));
const extracted = new Map();

// hyparquet's object helper cannot currently assemble this dataset's optional
// image struct. Reading physical pages avoids that assembly bug while keeping
// HTTP range requests and decompression handled by the library.
await parquetRead({
  file,
  columns: ["image"],
  rowStart: selected[0].index,
  rowEnd: selected.at(-1).index + 1,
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
  const filename = `${String(sample.index).padStart(4, "0")}${extension}`;
  await writeFile(resolve(destination, sample.folder, filename), bytes);
  process.stdout.write(`\r${position + 1}/${selected.length}`);
}

console.log(`\nReady: ${destination}`);
console.log("Reload LocalLens, open Settings -> Evaluation lab, and choose the benchmark-data folder.");
