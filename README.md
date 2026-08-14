# LocalLens — local AI image detection for Chrome

LocalLens is a native Manifest V3 extension that automatically checks webpage images for signs of AI generation. Inference runs inside Chrome with WebAssembly. Images, predictions, and browsing history are never uploaded.

This project targets [POIDH Arbitrum bounty #323](https://poidh.xyz/arbitrum/bounty/323): at least 75.0% balanced accuracy at a 65% AI-confidence threshold, with no inference server or external API.

## What it does

- Observes visible and lazy-loaded images on ordinary webpages.
- Shows an `AI`, `Real`, or `Uncertain` badge and confidence score on every successfully analyzed image.
- Runs a SigLIP binary classifier locally in an offscreen extension document.
- Combines a whole-image classifier score with explicit generator metadata when present.
- Prioritizes images in the viewport and reuses results for duplicate image URLs on the same page.
- Uses the deterministic, single-threaded ONNX Runtime WebAssembly backend.
- Detects explicit generator metadata from Stable Diffusion, AUTOMATIC1111, ComfyUI, Midjourney, DALL·E, InvokeAI, Fooocus, and NovelAI.
- Downloads a single immutable model revision during setup, verifies its SHA-256 digest, and stores it in Chrome Cache Storage.
- Reads weights only from that cache during inference. The detector works after internet access is disabled.

## Build from source

Prerequisites: Node.js 20+ and npm 10+.

```bash
git clone <your-repository-url>
cd ai-detector-extension
npm ci
npm run check
```

The reproducible unpacked extension is written to `dist/`. Model weights are deliberately not part of the build output; the extension performs the one permitted setup download.

## Install in Chrome

1. Run `npm ci && npm run build`.
2. Open `chrome://extensions`.
3. Enable **Developer mode**.
4. Choose **Load unpacked** and select the generated `dist` directory.
5. The setup screen opens automatically. Select **Download detector** and keep it open while the ~328 MiB download is verified.
6. Visit or reload a normal webpage. Qualifying images receive confidence badges automatically.

The first inference initializes the model and can take several seconds. Badges display **Loading detector** during this one-time initialization; later images reuse the same in-memory session. Each new image requires one local model pass.

## Offline verification

After setup:

1. Close the setup page and wait for one image to finish analyzing.
2. Disable the network connection (or use Chrome DevTools' **Offline** mode).
3. Open a page whose images are locally available/cached, or a local test page.
4. Reload it and confirm confidence badges still appear.

At runtime, the offscreen detector opens the pinned model URL only as a key in Cache Storage; it does not issue a model request. Removing the detector in settings deletes that cache entry.

## Evaluation behavior

The default threshold is exactly `0.65`, matching the bounty. Scores from `0.36` through `0.649999…` are shown as uncertain rather than silently forced into a class. For the bounty's binary scoring, an image counts as AI-generated when `aiScore >= 0.65`; all other images count as non-AI. The popup reports page-level counts.

Settings includes a fully local **evaluation lab**. Select a dataset root with `real/` and `ai/` subdirectories and it reports AI recall, real recall, and balanced accuracy at the required threshold. The lab can optionally download a pinned 24.4 MB Community Forensics research model and compare production, raw research-model performance, five-fold calibrated performance, and a five-fold tuned ensemble. Research inference and downloaded weights remain evaluation-only; normal webpage scans continue to use the production detector. Scores are cached locally so an interrupted or repeated benchmark does not rerun finished images. Use data outside either model's training set; testing on training data is not meaningful evidence.

To prepare a balanced 200-image public test sample automatically:

```bash
npm run benchmark:download
```

This creates the ignored `benchmark-data/real` and `benchmark-data/ai` directories from the MIT-licensed test split of [`julienlucas/midjourney-dalle-sd-dataset`](https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-dataset). Select the `benchmark-data` directory in the evaluation lab. Change the sample size with `npm run benchmark:download -- --per-class=250`.

After choosing a challenger on that dataset, download a separate provenance-backed validation sample:

```bash
npm run benchmark:download:curated
```

This creates `benchmark-curated-data/real` and `benchmark-curated-data/ai` from a pinned shard of the Apache-2.0, test-only [`TheKernel01/AIGC-Detection-Benchmark`](https://huggingface.co/datasets/TheKernel01/AIGC-Detection-Benchmark). The 100 AI images are stratified across 16 explicitly named generators, including ADM, DALL-E 2, GLIDE, Midjourney, Stable Diffusion 1.4/1.5, SDXL, and Wukong. Generator 16 is excluded because its dataset-card description conflicts with its binary label. Change the sample size with `npm run benchmark:download:curated -- --per-class=160` (16-180 supported). Once this dataset is used to select or calibrate a contender, it becomes development data; freeze the contender and validate it on a new independent source before promotion.

The public model card reports 99.23% accuracy on its own held-out split, but that is not evidence of performance on the bounty's private, web-realistic benchmark. AI-image detection is distribution-sensitive; the 75% bounty result must be established by the maintainers' evaluation.

## Model and integrity

- Upstream model: [`Ateeqq/ai-vs-human-image-detector`](https://huggingface.co/Ateeqq/ai-vs-human-image-detector)
- Browser ONNX export: [`Skarn55/ai_detection`](https://huggingface.co/Skarn55/ai_detection)
- Pinned revision: `6be09e76c75bc31b82fca83c0ad6ad7153e78c97`
- File: `siglip_model.onnx`
- Exact size: `343469739` bytes
- SHA-256: `833aca871660f97422cab0fbd365c36fd2b1226e97c30ca31c95a08391e64124`
- Input: RGB float32 `[1, 3, 224, 224]`, normalized from `[0, 255]` to `[-1, 1]`
- Output: logits `[ai, human]`
- Weight license: Apache-2.0

Evaluation-only research model:

- Research project: [`JeongsooP/Community-Forensics`](https://github.com/JeongsooP/Community-Forensics)
- Browser export: [`onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX`](https://huggingface.co/onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX)
- Pinned revision: `f9fc6516b37cd7d1bec3b94847b3682ce97249f0`
- File: `onnx/model_q4.onnx`
- Exact size: `24416892` bytes
- SHA-256: `263c46052167a15b981848465b8adb9f28dbd1f9ad8ecf8157cb05d876f7091b`
- Input: RGB float32 `[1, 3, 384, 384]`, official ImageNet normalization after resizing the shorter side to 440 and center-cropping to 384
- Output: logits `[real, fake]`
- License: MIT

The research model is not part of the extension bundle and is never used by ordinary webpage scans. It is downloaded only after the explicit **Download research model** action in the evaluation lab.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dependency and model attribution.

## Architecture

```text
webpage <img> elements
  │  URL + request id (extension messaging)
  ▼
MV3 service worker ── checks setup + threshold
  │
  ▼
offscreen document ── fetch displayed image ── metadata scan
  │
  ├─ Cache Storage (pinned ONNX weights; local reads only)
  └─ ONNX Runtime WebAssembly
  │
  ▼
content script ── confidence badge beside the original image
```

The broad `<all_urls>` host permission is necessary to read pixels from images already displayed across arbitrary sites. It is not used to send images to a service. The only non-page asset request is the user-initiated model download from Hugging Face during setup.

## Development

```bash
npm run typecheck  # strict TypeScript check
npm test           # threshold and probability unit tests
npm run build      # deterministic production bundle
npm run dev        # rebuild on source changes
```

Maintainers can additionally validate a downloaded ONNX artifact with `npm run validate:model -- path/to/siglip_model.onnx`.

Reload the unpacked extension in `chrome://extensions` after a development rebuild. Source maps are included to make an evaluator's audit straightforward.

## Known limitations

- Blob URLs are converted to data URLs in the webpage before local analysis. Images inaccessible due to authentication or browser policy are skipped.
- Images smaller than 96×96 CSS/natural pixels are ignored to avoid icons, tracking pixels, and unreliable model inputs.
- The model can be confidently wrong, especially after severe resizing/compression or on generators outside its training distribution. Badges are forensic signals, not proof.
- The first model initialization requires substantial memory because the float32 ONNX file is ~328 MiB.

## License

Extension source is released under the [MIT License](LICENSE). Model weights remain under their upstream Apache-2.0 license and are downloaded separately by the user.
