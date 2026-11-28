# MiniMax H3 & ComfyUI 30s + 2K/4K Video Studio (Colab Playground Plugin)

A one-click [Colab Playground](https://github.com/scarletkc/colab-playground) plugin (`api = 1`) that launches a cloud GPU video generation and 2K/4K upscaling studio on Google Colab (`L4`, `A100`, `G4 96GB`, `H100`, or `T4` for upscaling).

## Install in Colab Playground

1. Open **Colab Playground** -> **Plugins** -> **Install a plugin**.
2. Paste this repository URL:
   ```text
   https://github.com/vecyang1/colab-plugin-minimax-h3-studio
   ```
3. Click **Check** -> **Install**, then click **Run** on **MiniMax H3 & ComfyUI 30s + 2K/4K Video Studio**.

## What It Installs and Downloads on the Colab Runtime

Nothing runs on your local machine; the plugin executes exclusively on your Colab VM:

- **Pinned Software Releases**
  - [ComfyUI](https://github.com/Comfy-Org/ComfyUI) pinned at `v0.46.0`
  - [ComfyUI workflow_templates](https://github.com/Comfy-Org/workflow_templates) pinned at `v0.11.118`
  - [ComfyUI-FlashVSR_Ultra_Fast](https://github.com/lihaoyun6/ComfyUI-FlashVSR_Ultra_Fast) pinned at commit `4820b3f02347` (when `upscaler` includes FlashVSR)
  - [ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) pinned at `v2.5.23` (when `upscaler` includes SeedVR2)
  - Optional extra nodes (`install_extra_nodes`, off by default): [ComfyUI-Manager](https://github.com/ltdrdata/ComfyUI-Manager) pinned at `4.4.3`, [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) pinned at commit `6ea2651e7df6`, [ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo) pinned at `v1.1.1`
  - System packages via `apt-get`: `aria2` and `ffmpeg`
- **Model Checkpoints (auto-selected by GPU VRAM & CUDA version)**
  - `Comfy-Org/MiniMax-H3`: FL2VA diffusion checkpoint (`int8_convrot` unpruned on `>=75 GB` VRAM, pruned `int8_convrot` on `38–74 GB` VRAM with CUDA 13+, pruned `w6a8` on `<=26 GB` VRAM L4), `qwen3vl_32b_minimax_h3` text encoder, video/audio VAEs, and 4-step / 8-step Turbo LoRAs.
  - Optional Ref2VA weights (`minimax-h3-storyboard` preset) for multi-shot character/product reference consistency.
  - Optional `JunhaoZhuang/FlashVSR-v1.1` weights (~4 GB) and/or `SeedVR2` 3B weights for cloud GPU 2K/4K video super-resolution.
  - Official MiniMax H3 workflow JSON templates from `Comfy-Org/workflow_templates`.
- **Optional Google Drive Persistence**: When `/content/drive/MyDrive` is mounted with `>= 60 GB` free, checkpoints and outputs symlink to your configured `gdrive_dir`.

## Ports Served

| Endpoint | Default Port | Health Path | Purpose |
|---|---:|---|---|
| `studio` | `8189` | `/api/health` | Batch Video Studio Web UI & REST API (single 5–15s, 30s seamless `2×15s` / `3×10s` continuation, multi-shot storyboard queue, and 1-click cloud 2K/4K upscaling) |
| `comfyui` | `8188` | `/system_stats` | Native ComfyUI node graph with preloaded MiniMax H3 workflow templates |

## Token and Heartbeat Behavior

- **Hugging Face Token (`PLUGIN_HF_TOKEN`)**: Optional. Passed exclusively via child-process environment (`HF_TOKEN`) to `huggingface_hub` / SeedVR2 CLI for downloads from `huggingface.co` (never passed on command-line arguments, redacted from logs/errors, and stripped from the ComfyUI server environment).
- **Idle-Stop Heartbeat (`PLUGIN_HEARTBEAT`)**: Touched during setup and **only** while ComfyUI or the Studio render/upscale queue is actively running, so Colab Playground's VM-side idle-stop cost guard still fires cleanly after jobs finish.

## Tested Accelerators

- `L4` (24 GB, default cheapest tier for `minimax-h3-studio` via `w6a8` + tiled 2K/4K FlashVSR)
- `A100` (40 GB, CUDA 13.0 native `int8_convrot`, verified 30.12s 768p `2×15s` seamless render)
- `T4` (`--high-mem`, verified `upscale-only` FlashVSR v1.1 2K `2560×1408` with automatic `sm_75` SDPA fallback)

## Agentic Usage and Distributed Contribution

> Agent接入后可自行推理, 也可以完善和提交回改进。

AI coding agents can autonomously reason over this repository and are welcomed to submit improvements back upstream.

- **Autonomous Reasoning**: Agents can inspect CLI flags, JSON schemas, and test contracts to reason and execute workflows without manual intervention.
- **Distributed Contribution**: When your agent fixes an edge case, adds an adapter, or improves a workflow in real-world usage, ask your agent to run the test suite and submit a Pull Request via `gh pr create`.

## License

[MIT](LICENSE)
