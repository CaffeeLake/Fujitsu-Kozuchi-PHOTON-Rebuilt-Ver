# Shino Engine CUDA Runtime

Dr. Yuma Ichikawa of Fujitsu's Artificial Intelligence Research Institute granted permission to publish this independent implementation for **noncommercial, no-fee use only**.

This runtime is part of PHOTON Rebuilt, an independent implementation based on the published PHOTON paper.

Use this Linux x86-64 worker to run the Inkling step-112 `.photon` bundle from an application over JSON Lines. It supports PHOTON HierGen and full-context inference using the same Inkling weights. For interactive chat and other compatible models, use the [Shino Engine CLI](../README.md).

For Windows x64 CPU inference, use the CLI and source build described in the [Windows setup guide](../README.md#windows-x64-setup-cpu).

## Install and run

This repository is a source-only release. To build and run the Linux x86-64 worker, install the Python dependencies listed in the [main README](../README.md#linux-setup-cpu) and obtain:

- An NVIDIA driver compatible with CUDA 13.
- Access to the matching [Shino Engine build](https://github.com/kiyo2010/Shino-Engine). The directory passed to `--engine` must have the Shino Engine llama.cpp shared libraries (including `inkling2_loop` support) under `bin-unlock-parallel/` and the CUDA 13 runtime libraries under `cuda/lib/`.
- The matching step-112 [Inkling `.photon` bundle](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON/resolve/2ec9eafd5b874f24dae53cf8dd03f610219ac406/Inkling2-mini-unlock-PHOTON.photon?download=true) is downloadable without signing in. The matching Shino Engine backend requires separate access and is not bundled here.

Run the following from the PHOTON Rebuilt repository root.

~~~sh
cd runtime
python3 build.py --engine /path/to/ShinoEngine
python3 run.py /path/to/Inkling2-mini-unlock-PHOTON.photon --engine /path/to/ShinoEngine
~~~

The [benchmark provenance](provenance.json) records the original executable, model profile, and linked library hashes.

## Application interface

The worker writes a readiness message and reads one JSON object per line from stdin. Render the Inkling chat template before sending a request. Pass the rendered text as `prompt`, set `budget` to the maximum output token count, and set `reference` to `false` for PHOTON HierGen or `true` for full-context inference. Replies include generated text, token counts, and inference timings. Pass `count_only: true` with a rendered prompt to count its tokens.

The [PHOTON Rebuilt license](../LICENSE) applies to the original implementation.

[Fujitsu's introduction to PHOTON](https://global.fujitsu/ja-jp/technology/research/article/topics/202606-photon-architecture) · [Original paper at ACL 2026](https://aclanthology.org/2026.acl-long.1778/)
