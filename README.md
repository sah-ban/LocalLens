# LocalLens

**Private, on-device AI image detection for Chrome and Brave.**

[![Manifest V3](https://img.shields.io/badge/Chrome-Manifest%20V3-4285F4)](public/manifest.json)
[![Local inference](https://img.shields.io/badge/inference-100%25%20local-7CB342)](#privacy-and-offline-operation)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Latest release](https://img.shields.io/github/v/release/sah-ban/LocalLens?label=download)](https://github.com/sah-ban/LocalLens/releases/latest)

LocalLens is an open-source browser extension that automatically analyzes images on webpages and places an **AI**, **Real**, or **Uncertain** confidence badge beside each result. The image classifier runs inside the browser with ONNX Runtime WebAssembly: webpage images, predictions, and browsing history are never sent to an inference API.

Built for [POIDH Arbitrum bounty #323](https://poidh.xyz/arbitrum/bounty/323).

## Highlights

- Scans visible and lazy-loaded images on ordinary webpages, including Google Images and X/Twitter.
- Runs inference entirely inside a Manifest V3 offscreen document.
- Downloads the detector once, verifies its SHA-256 digest, and stores it in browser Cache Storage.
- Continues working offline after setup; model weights are never fetched during normal inference.
- Prioritizes viewport images and reuses results for duplicate URLs on the same page.
- Detects explicit generator metadata from Stable Diffusion, AUTOMATIC1111, ComfyUI, Midjourney, DALL-E, InvokeAI, Fooocus, and NovelAI.
- Uses a configurable threshold, with `65%` as the default required by the bounty.
- Includes a local evaluation lab and reproducible public-dataset download scripts.
- Contains no telemetry, analytics, account system, inference server, or external API key.

## Download

Download the ready-to-install extension from the [latest GitHub release](https://github.com/sah-ban/LocalLens/releases/latest).

1. Under **Assets**, download `LocalLens-v0.1.0.zip` (not GitHub's automatically generated source archives).
2. Extract the ZIP to a permanent folder.
3. Open `chrome://extensions` in Chrome or `brave://extensions` in Brave.
4. Enable **Developer mode**.
5. Select **Load unpacked** and choose the extracted folder.
6. On the LocalLens setup page, select **Download detector** and leave the page open while the model is downloaded and verified.

Chrome and Brave cannot load the release ZIP directly; it must be extracted first.

## Install from source

Requirements: Node.js 20+ and npm 10+.

```bash
git clone https://github.com/sah-ban/LocalLens.git
cd LocalLens
npm ci
npm run check
```

`npm run check` performs the strict TypeScript check, unit tests, and production build. The unpacked extension is written to `dist/`.

### Chrome

1. Open `chrome://extensions`.
2. Enable **Developer mode**.
3. Select **Load unpacked** and choose the generated `dist` directory.
4. On the setup page, select **Download detector** and leave the page open while the model is downloaded and verified.
5. Visit or reload a webpage containing images.

### Brave

Follow the same steps at `brave://extensions`. Brave uses the same Chromium Manifest V3 extension format.

The model is approximately 328 MiB. Its first download and the first inference can take time on slower hardware; subsequent scans reuse the cached model and in-memory session.

## Using LocalLens

After setup, LocalLens analyzes qualifying webpage images automatically. Each badge reports one of three states:

- **AI**: the AI score meets the configured threshold.
- **Real**: the model favors the non-AI class.
- **Uncertain**: the result is below the configured AI threshold and is not presented as a confident AI determination.

Select the extension icon to see page totals or open **Settings** to change the threshold, manage the cached detector, and access the evaluation lab.

## Privacy and offline operation

LocalLens has a deliberately small data flow:

```text
webpage image
    -> extension service worker
    -> offscreen document
    -> locally cached ONNX model (WebAssembly)
    -> confidence badge on the original page
```

During setup, the user explicitly downloads one pinned model file from Hugging Face. LocalLens verifies the exact byte count and SHA-256 digest before accepting it. At runtime, the model URL is used only as the key for a local Cache Storage lookup; normal inference does not download weights or upload images.

To verify offline operation:

1. Complete setup and allow one image to finish analyzing.
2. Disable the network connection or select **Offline** in browser DevTools.
3. Open a locally available or browser-cached page containing images.
4. Confirm that LocalLens still produces confidence badges.

Removing the detector from Settings deletes its Cache Storage entry.

## Threshold and evaluation

The default AI decision threshold is exactly `0.65`. For binary evaluation, an image is counted as AI-generated when `aiScore >= 0.65`; every other image is counted as non-AI. Balanced accuracy is the mean of AI recall and real recall.

The Settings page includes a fully local **Evaluation lab**. Choose a directory with this structure:

```text
dataset/
  ai/
  real/
```

The lab reports balanced accuracy, AI recall, and real recall. Scores are cached locally so interrupted evaluations can resume without rerunning completed images.

Two reproducible test-data helpers are included:

```bash
# Balanced Midjourney/real public test sample
npm run benchmark:download

# Generator-stratified independent test sample
npm run benchmark:download:curated
```

The first command uses the MIT-licensed test split of [`julienlucas/midjourney-dalle-sd-dataset`](https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-dataset). The second uses a pinned test shard of the Apache-2.0 [`TheKernel01/AIGC-Detection-Benchmark`](https://huggingface.co/datasets/TheKernel01/AIGC-Detection-Benchmark), stratified across 16 named generators.

The lab also supports an explicitly downloaded, evaluation-only Community Forensics research model. It never replaces the production detector or participates in normal webpage scans. AI-image detection is distribution-sensitive, so the repository provides reproducible measurements rather than presenting upstream model-card accuracy as a guaranteed result on unseen images.

## Model integrity

Production detector:

| Property | Value |
| --- | --- |
| Upstream model | [`Ateeqq/ai-vs-human-image-detector`](https://huggingface.co/Ateeqq/ai-vs-human-image-detector) |
| Browser ONNX export | [`Skarn55/ai_detection`](https://huggingface.co/Skarn55/ai_detection) |
| Pinned revision | `6be09e76c75bc31b82fca83c0ad6ad7153e78c97` |
| File | `siglip_model.onnx` |
| Exact size | `343469739` bytes |
| SHA-256 | `833aca871660f97422cab0fbd365c36fd2b1226e97c30ca31c95a08391e64124` |
| Input | RGB float32 `[1, 3, 224, 224]`, normalized to `[-1, 1]` |
| Output | Logits `[AI, human]` |
| Weight license | Apache-2.0 |

Evaluation-only research detector:

| Property | Value |
| --- | --- |
| Research project | [`JeongsooP/Community-Forensics`](https://github.com/JeongsooP/Community-Forensics) |
| Browser ONNX export | [`onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX`](https://huggingface.co/onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX) |
| Pinned revision | `f9fc6516b37cd7d1bec3b94847b3682ce97249f0` |
| File | `onnx/model_q4.onnx` |
| Exact size | `24416892` bytes |
| SHA-256 | `263c46052167a15b981848465b8adb9f28dbd1f9ad8ecf8157cb05d876f7091b` |
| Input | RGB float32 `[1, 3, 384, 384]`, official ImageNet normalization |
| Output | Logits `[real, fake]` |
| License | MIT |

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dependency and model attribution.

## Permissions

The extension requests `<all_urls>` because a content script must discover images on arbitrary sites and the extension must read the pixels of images already displayed by those sites. This permission is not used to transmit webpage data. Model setup is the only extension-initiated network operation unrelated to a page image.

## Development

```bash
npm run typecheck  # Strict TypeScript validation
npm test           # Threshold, probability, and model-contract tests
npm run build      # Reproducible production bundle
npm run dev        # Rebuild when source files change
```

Validate a downloaded ONNX artifact with:

```bash
npm run validate:model -- path/to/model.onnx
```

Reload the unpacked extension after rebuilding. Source maps are included so reviewers can audit the generated bundle.

## Known limitations

- AI-image detection is probabilistic. A badge is a forensic signal, not proof of an image's origin.
- Severe resizing, compression, editing, screenshots, or generators outside the training distribution can reduce accuracy.
- Blob URLs are converted to data URLs before local analysis. Images inaccessible because of authentication or browser policy are skipped.
- Images smaller than 96 x 96 CSS or natural pixels are ignored to avoid icons, tracking pixels, and unreliable inputs.
- The first model initialization requires substantial memory because the production ONNX model is approximately 328 MiB.

## License

LocalLens extension source is released under the [MIT License](LICENSE). Downloaded model weights remain under their respective upstream licenses.
