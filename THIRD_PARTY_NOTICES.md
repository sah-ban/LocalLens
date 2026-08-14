# Third-party notices

LocalLens source code is MIT-licensed. It uses the following separately licensed components:

| Component | Version/source | License |
| --- | --- | --- |
| ONNX Runtime Web | 1.22.0 | MIT |
| Ateeqq AI-vs-human SigLIP weights | pinned ONNX export described in `README.md` | Apache-2.0 |
| Community Forensics ViT research weights | pinned quantized ONNX export described in `README.md` | MIT |
| AIGC Detection Benchmark evaluation data | pinned test shard described in `README.md` | Apache-2.0 |

The ONNX models and benchmark images are not redistributed in this repository or extension package. The setup screen downloads the production model after an explicit user action. The optional research model is downloaded only from the evaluation lab and is not used during ordinary browsing or production scans. The benchmark downloader stores evaluation images only in a gitignored local directory.

ONNX Runtime license and bundled package notices are preserved by the build output's legal comments and npm package metadata.
