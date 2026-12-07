# PHOTON v1 file format

[English](#english) · [日本語](#日本語) · [简体中文](#简体中文)

## English

A `.photon` file stores the original GGUF, the hierarchy weights, and the runtime configuration for PHOTON Rebuilt in a single container.

| Byte position | Type | Content |
|---|---|---|
| 0 | 8 bytes | ASCII `PHOTON1` followed by a line feed (`0A`) |
| 8 | Little-endian `uint64` | Metadata length `N` in bytes, from 1 to 131,072 |
| 16 | UTF-8 JSON | Metadata |
| 16 + `N` | 0–4,095 bytes | Padding to align the start of the data region to 4 KiB |
| Data region | Two payloads | Original GGUF and hierarchy-weight GGUF |

- The top-level metadata has `format` set to `photon-container` and `version` set to `1`. The `entries` array contains `base.gguf` followed by `hierarchy.gguf`.
- Each entry has a `name`, a byte `offset` relative to the data region, a byte `size`, and a lowercase hexadecimal `sha256` digest. The first offset is `0`. The second is the size of the first payload rounded up to a 4 KiB boundary.
- The `runtime` field contains a `photon-hiergen-portable-v1` manifest. The values of `source.path` and `hierarchy.weights` are the names of the files inside the container. The entry digests match `hierarchy.source_sha256` and `hierarchy.weights_sha256`, respectively. The size of `base.gguf` matches `source.bytes`.

The container preserves both GGUF payloads byte for byte and ends at the end of the second payload. On first use, the inference CLI validates the `.photon` header, verifies the payloads, extracts them to a local cache, and passes the resolved configuration to the worker on standard input. The worker's inputs are verified again when the cache is reused. The converter writes a single `.photon` file and protects existing output files.

## 日本語

`.photon` は、元のGGUF、階層追加重み、PHOTON Rebuiltの実行設定を一つのファイルに収録する形式です。

| バイト位置 | 型 | 内容 |
|---|---|---|
| 0 | 8バイト | ASCIIの `PHOTON1` に改行（`0A`）を続けたもの |
| 8 | リトルエンディアンの `uint64` | メタデータの長さ `N`。1～131,072バイト |
| 16 | UTF-8 JSON | メタデータ |
| 16 + `N` | 0～4,095バイト | データ領域の開始位置を4 KiB境界に揃えるパディング |
| データ領域 | 2つのデータ | 元のGGUFと階層追加重みのGGUF |

- メタデータの `format` は `photon-container`、`version` は `1` です。`entries` には `base.gguf`、`hierarchy.gguf` の順に格納します。
- 各要素には `name`、データ領域の先頭からのバイト位置 `offset`、バイト数 `size`、小文字の16進数で表した `sha256` が入ります。最初の `offset` は `0` で、次は最初のデータの長さを4 KiB境界に切り上げた値です。
- `runtime` は `photon-hiergen-portable-v1` の実行マニフェストです。`source.path` と `hierarchy.weights` は、コンテナ内のファイル名を指します。2つのハッシュはそれぞれ `hierarchy.source_sha256`、`hierarchy.weights_sha256` と一致し、`base.gguf` の長さは `source.bytes` と一致します。

2つのGGUFは元のバイト列のまま格納され、2つ目のデータの末尾がファイルの終端です。推論CLIは初回起動時に `.photon` のヘッダーと収録データを検証し、ローカルキャッシュに展開します。展開先のパスを設定した実行構成を、ワーカーの標準入力に渡します。キャッシュを再利用する場合も収録データに対応するファイルを検証します。変換器は単一の `.photon` ファイルを出力し、同名の既存ファイルは保護します。

## 简体中文

`.photon` 是一种单文件容器，用于保存原始 GGUF、层级附加权重及 PHOTON Rebuilt 的运行配置。

| 字节位置 | 类型 | 内容 |
|---|---|---|
| 0 | 8 字节 | ASCII 字符串 `PHOTON1`，后接换行符（`0A`） |
| 8 | 小端序 `uint64` | 元数据长度 `N`，范围为 1 至 131,072 字节 |
| 16 | UTF-8 JSON | 元数据 |
| 16 + `N` | 0–4,095 字节 | 将数据区起始位置对齐至 4 KiB 边界的填充 |
| 数据区 | 两份数据 | 原始 GGUF 和层级附加权重 GGUF |

- 顶层元数据的 `format` 为 `photon-container`，`version` 为 `1`。`entries` 数组依次包含 `base.gguf` 和 `hierarchy.gguf`。
- 每项包含 `name`、相对于数据区起点的字节偏移 `offset`、字节数 `size`，以及小写十六进制摘要 `sha256`。第一项的偏移为 `0`，第二项的偏移为第一份数据的长度向上对齐至 4 KiB 边界后的值。
- `runtime` 字段包含 `photon-hiergen-portable-v1` 运行清单。`source.path` 与 `hierarchy.weights` 指向容器内的文件名。两项摘要分别与 `hierarchy.source_sha256` 和 `hierarchy.weights_sha256` 一致，`base.gguf` 的长度与 `source.bytes` 一致。

容器逐字节保存两份 GGUF，文件在第二份数据的末尾结束。推理命令行在首次启动时验证 `.photon` 文件头和内含数据，并将其解包到本地缓存，再通过标准输入向工作进程传入更新了文件路径的运行配置。复用缓存时也会验证对应文件。转换器输出单个 `.photon` 文件，并保护已有的同名输出文件。
