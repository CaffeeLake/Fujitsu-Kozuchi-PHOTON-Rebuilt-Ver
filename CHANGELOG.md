# Changelog / 更新履歴 / 更新日志

## Validation branch only, not merged / 検証ブランチのみ・未マージ / 仅验证分支，尚未合并

- [PR #11](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/11) by [@ichikura10](https://github.com/ichikura10): multi-GPU CUDA model placement. On Linux, public Inkling generated a short response in CPU-only, RTX 5090-only, and RTX 5090 + RTX 3060 configurations; both GPUs held model buffers in dual mode. The CLI context setting was 512 (runtime contexts allocated 256 and 1,792). This is a smoke test, not long-context or performance validation.
  - 複数GPUへのCUDAモデル配置。Linuxで公開Inklingを使い、CPUのみ、RTX 5090単独、RTX 5090＋RTX 3060の3構成で短い応答を確認。2枚構成では両GPUにモデルバッファが配置された。CLIのコンテキスト指定は512（内部割り当ては256と1,792）。長文や性能は未検証。
  - 多 GPU CUDA 模型分配。Linux 上的公开 Inkling 模型在纯 CPU、单 RTX 5090、RTX 5090＋RTX 3060 三种配置中均生成了简短回复，双 GPU 模式下两张显卡均分配了模型缓冲区。命令行上下文为 512（运行时分配 256 和 1,792）。未验证长上下文或性能。

## α1.1.1 — 2026-12-07

[貢献者一覧 / Credits / 致谢](CREDITS.md)

- [PR #1](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/1) 一時ディレクトリがシンボリックリンクの場合のスモークテストを修正。 / Fixed smoke tests for symlinked temporary directories. / 修复临时目录为符号链接时的冒烟测试。
- [PR #2](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/2) Apple SiliconでCPUビルドに対応。 / Added CPU builds on Apple Silicon. / 支持 Apple Silicon CPU 构建。
- [PR #3](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/3) 短いコンテキストで自動校正できるよう修正。 / Fixed automatic calibration for short contexts. / 修复短上下文的自动校准。
- [PR #4](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/4) 読解差を再現する診断を追加（精度修正ではありません）。 / Added a reading diagnostic, not an accuracy fix. / 新增阅读诊断，不涉及精度修复。
- [PR #5](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/5) Windows ARM64とVulkanでの推論に対応。 / Added Windows ARM64 and Vulkan inference support. / 支持 Windows ARM64 和 Vulkan 推理。
- [PR #6](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/6) 64トークン境界での早期終了を再現する診断を追加。 / Added a diagnostic for early termination at the 64-token boundary. / 新增 64 token 边界提前结束的诊断。
- [PR #8](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/8) GGUFのネイティブ互換性を事前確認する手順を追加。 / Documented the native GGUF compatibility preflight. / 补充原生 GGUF 兼容性预检查说明。
- [PR #9](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/9) Apple Siliconで任意のMetalビルドに対応。 / Added opt-in Metal builds for Apple Silicon. / 为 Apple Silicon 新增可选的 Metal 构建。
- [PR #12](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/12) HierGenの計算用出力バッファを削減。プロセス全体のピークメモリ削減を示すものではありません。 / Reduced HierGen compute output buffers; this does not establish a reduction in peak process memory. / 减少 HierGen 计算输出缓冲区，不代表进程峰值内存下降。
- [PR #13](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/13) 階層重みの校正を改善。実モデルの長文読解への効果は未検証。 / Improved hierarchy-sidecar calibration; long-context reading gains on real models have not been verified. / 改进层级权重校准，尚未验证实际模型的长文本阅读效果。

## α1.1 — 2026-12-07 | Linux CUDA

- 公開ソースだけで Inkling サンプルを使う [Linux CUDA セットアップ](CUDA.md)を追加。RTX 5090で全49層をGPUに載せ、短い日本語応答を確認。WindowsのCUDA動作は未検証。
- Added a [public-source Linux CUDA build](CUDA.md) for the Inkling sample. Verified all 49 layers ran on an RTX 5090 and produced a short Japanese response. Windows CUDA has not been tested.
- 添加示例模型的 [Linux CUDA 源码安装说明](CUDA.md)，并在 RTX 5090 上验证全部 49 层加载到 GPU 并生成简短的日语回复。尚未验证 Windows CUDA。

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
