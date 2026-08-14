import { build, context } from "esbuild";
import { cp, mkdir, rm } from "node:fs/promises";
import { resolve } from "node:path";

const root = resolve(import.meta.dirname, "..");
const outdir = resolve(root, "dist");
const watch = process.argv.includes("--watch");

await rm(outdir, { recursive: true, force: true });
await mkdir(outdir, { recursive: true });
await cp(resolve(root, "public"), outdir, { recursive: true });
await mkdir(resolve(outdir, "wasm"), { recursive: true });
for (const file of ["ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) {
  await cp(resolve(root, "node_modules/onnxruntime-web/dist", file), resolve(outdir, "wasm", file));
}

const common = {
  bundle: true,
  sourcemap: true,
  target: "chrome120",
  logLevel: "info",
  legalComments: "eof",
};

const jobs = [
  {
    ...common,
    entryPoints: [resolve(root, "src/background.ts")],
    outfile: resolve(outdir, "background.js"),
    format: "esm",
  },
  {
    ...common,
    entryPoints: [resolve(root, "src/offscreen.ts")],
    outfile: resolve(outdir, "offscreen.js"),
    format: "esm",
  },
  {
    ...common,
    entryPoints: [resolve(root, "src/content.ts")],
    outfile: resolve(outdir, "content.js"),
    format: "iife",
  },
  {
    ...common,
    entryPoints: [resolve(root, "src/popup.ts")],
    outfile: resolve(outdir, "popup.js"),
    format: "iife",
  },
  {
    ...common,
    entryPoints: [resolve(root, "src/setup.ts")],
    outfile: resolve(outdir, "setup.js"),
    format: "iife",
  },
  {
    ...common,
    entryPoints: [resolve(root, "src/benchmark.ts")],
    outfile: resolve(outdir, "benchmark.js"),
    format: "iife",
  },
];

if (watch) {
  const contexts = await Promise.all(jobs.map((job) => context(job)));
  await Promise.all(contexts.map((ctx) => ctx.watch()));
  console.log("Watching extension sources…");
} else {
  await Promise.all(jobs.map((job) => build(job)));
}
