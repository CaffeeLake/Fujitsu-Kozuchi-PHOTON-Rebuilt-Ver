# Changelog / 更新履歴 / 更新日志

## α1.0 — CUDA setup update / CUDA手順の追加 / CUDA 安装说明更新

- 公開ソースだけで Inkling サンプルを使う [Linux CUDA セットアップ](CUDA.md)を追加。RTX 5090でCLIの起動と短い応答を確認。
- Added a [public-source Linux CUDA build](CUDA.md) for the Inkling sample. Verified CLI startup and short generation on RTX 5090.
- 添加示例模型的 [Linux CUDA 源码安装说明](CUDA.md)，并在 RTX 5090 上验证命令行启动和短文本生成。

## α1.0 — 2026-12-07

### 日本語

- PHOTON Rebuiltの試験版を公開。対応するGGUFから `.photon` への変換器と、HierGen推論用ランタイムのソースを収録。
- 日本語・英語・中国語の導入手順と、Hugging FaceのInklingサンプルモデルページを掲載。
- 富士通の公式実装ではないことと、モデル変換後の応答品質および長文読解に関する既知の制約を明記。

### English

- Published the experimental PHOTON Rebuilt source, including conversion from compatible GGUF models to `.photon` and a HierGen inference runtime.
- Added Japanese, English, and Simplified Chinese setup guides and a link to the Inkling sample model page on Hugging Face.
- Clarified that the implementation is unofficial and documented known limitations in conversion quality and long-context comprehension.

### 简体中文

- 发布 PHOTON Rebuilt 试验版源码，包括将兼容 GGUF 转换为 `.photon` 的转换器及 HierGen 推理运行时。
- 添加日语、英语和简体中文安装说明，以及 Hugging Face 上的 Inkling 示例模型页面链接。
- 明确本实现并非富士通官方项目，并说明模型转换后的回答质量和长文本理解方面的已知限制。
