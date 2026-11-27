#!/usr/bin/env python3
"""ComfyUI + MiniMax H3 30s + Cloud 2K/4K VSR Batch Video Studio worker (Colab Playground api = 1).

Runs 100% on the Colab GPU VM (A100 / G4 96GB / H100 / L4 / T4) and exposes:
  1. ComfyUI native server on `PORT` (default :8188) with MiniMax H3 workflows.
  2. MiniMax H3 30s + 2K/4K Batch Video Studio Web UI & REST API on `STUDIO_PORT` (default :8189):
     - Single pass (5s / 10s / 15s native, 24fps 17k+5 frame grid)
     - 30s Seamless Continuation (2x15s or 3x10s FL2VA with lossless last-frame anchor + FFmpeg stitch)
     - 30s Multi-Shot Storyboard (FL2VA or Ref2VA character-locked multi-shot cutting)
     - Cloud GPU 2K / 4K Video Super-Resolution (FlashVSR v1.1 streaming + SeedVR2 3B CLI)
       running in an isolated subprocess after freeing ComfyUI VRAM (zero local Mac compute,
       lossless 48kHz audio preservation, 1-click post-upscale on any Gallery clip or auto-after-gen).
"""

from __future__ import annotations

import base64
import json
import math
import mimetypes
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

E = os.environ.get
RUN_DIR = Path(E("PLUGIN_RUN_DIR", "/root/.colab-playground/runs/comfyui-video-studio"))
STATUS_FILE = Path(E("PLUGIN_STATUS_FILE", str(RUN_DIR / "status.json")))
HEARTBEAT_FILE = E("PLUGIN_HEARTBEAT", "")
SERVER_LOG = RUN_DIR / "comfyui_server.log"

PRESET = (E("PLUGIN_INPUT_PRESET", "minimax-h3-studio") or "minimax-h3-studio").strip()
UPSCALER = (E("PLUGIN_INPUT_UPSCALER", "flashvsr-v1.1") or "flashvsr-v1.1").strip()
QUANT = (E("PLUGIN_INPUT_QUANT", "auto") or "auto").strip()
GDRIVE_DIR = (E("PLUGIN_INPUT_GDRIVE_DIR", "/content/drive/MyDrive/Colab-Video-Studio") or "").strip()
PORT = int(float(E("PLUGIN_INPUT_PORT", "8188") or 8188))
STUDIO_PORT = int(float(E("PLUGIN_INPUT_STUDIO_PORT", "8189") or 8189))
INSTALL_EXTRA_NODES = E("PLUGIN_INPUT_INSTALL_EXTRA_NODES", "0") not in ("0", "false", "False", "")
HF_TOKEN = E("PLUGIN_HF_TOKEN", "").strip()

COMFY_DIR = Path("/content/ComfyUI")
COMFYUI_RELEASE_TAG = "v0.46.0"
WORKFLOW_TEMPLATES_TAG = "v0.11.118"
FLASHVSR_COMMIT = "4820b3f02347"
SEEDVR2_RELEASE_TAG = "v2.5.23"
EXTRA_NODE_REPOS = [
    ("https://github.com/ltdrdata/ComfyUI-Manager.git", "ComfyUI-Manager", "4.4.3", True),
    ("https://github.com/city96/ComfyUI-GGUF.git", "ComfyUI-GGUF", "6ea2651e7df66d7585f6ffee804b20e92fb38b8a", False),
    ("https://github.com/Lightricks/ComfyUI-LTXVideo.git", "ComfyUI-LTXVideo", "v1.1.1", True),
]
STUDIO_OUT_DIR = Path("/content/studio_outputs")
STUDIO_UPLOAD_DIR = STUDIO_OUT_DIR / "uploads"
FLASHVSR_DIR = COMFY_DIR / "custom_nodes" / "ComfyUI-FlashVSR_Ultra_Fast"
SEEDVR2_DIR = COMFY_DIR / "custom_nodes" / "ComfyUI-SeedVR2_VideoUpscaler"
NVIDIA_LIB = "/usr/lib64-nvidia"

I2VA_ANCHOR_PREFIX = (
    "For the target video, at 0.00 seconds into the target video, "
    "<Picture 1> (from [Shot 1]) is fully referenced.\n\n"
)

UPSCALE_MODES = {
    "none": {"engine": "none", "label": "关闭（保留原生 768p）"},
    "flashvsr_2k": {"engine": "flashvsr", "scale": 2, "target_short": 1440, "label": "FlashVSR 2K（推荐，+1–2分钟，零闪烁）"},
    "flashvsr_4k": {"engine": "flashvsr", "scale": 3, "target_short": 2160, "label": "FlashVSR 4K（超清，+3–5分钟，零闪烁）"},
    "seedvr2_2k": {"engine": "seedvr2", "resolution": 1440, "label": "SeedVR2 2K（DiT 写实细节，+3–6分钟）"},
    "seedvr2_4k": {"engine": "seedvr2", "resolution": 2160, "label": "SeedVR2 4K（DiT 旗舰 4K，+10–20分钟）"},
}

QUALITY_PROFILES = {
    "balanced-8step-768p": {"turbo": "8step", "megapixels": 0.9, "label": "8步 768p（生产均衡）"},
    "fast-4step-768p": {"turbo": "4step", "megapixels": 0.9, "label": "4步 768p（极速批量）"},
    "hero-20step-768p": {"turbo": "none", "megapixels": 1.0, "label": "20步 768p（最高画质）"},
    "preview-8step-480p": {"turbo": "8step", "megapixels": 0.4, "label": "8步 480p（快速样片）"},
    "preview-4step-480p": {"turbo": "4step", "megapixels": 0.4, "label": "4步 480p（极速草稿）"},
}

_stop_event = threading.Event()
_child_proc: subprocess.Popen | None = None
_http_server: ThreadingHTTPServer | None = None


def touch_heartbeat() -> None:
    if not HEARTBEAT_FILE:
        return
    try:
        p = Path(HEARTBEAT_FILE)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    except Exception:
        pass


def redact_secrets(text: str) -> str:
    if HF_TOKEN and len(HF_TOKEN) >= 4:
        text = text.replace(HF_TOKEN, "***")
    return text


def write_status(
    state: str,
    stage: str,
    detail: str,
    progress: float | None = None,
    outputs: dict | None = None,
    message: str | None = None,
) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    safe_detail = redact_secrets(detail)
    payload: dict = {"state": state, "stage": stage, "detail": safe_detail}
    if progress is not None:
        payload["progress"] = round(max(0.0, min(1.0, float(progress))), 3)
    if outputs:
        payload["outputs"] = outputs
    if message:
        payload["message"] = redact_secrets(message)
    tmp = STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATUS_FILE)
    print(f"[{state}:{stage}] {safe_detail}", flush=True)


def run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict | None = None,
    check: bool = True,
    stdout=None,
    stderr=None,
) -> subprocess.CompletedProcess:
    safe_cmd = redact_secrets(shlex.join(cmd))
    print(f"$ {safe_cmd}", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        text=True,
        stdout=stdout,
        stderr=stderr,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {safe_cmd}")
    return proc


def detect_gpu() -> dict:
    info = {"name": "unknown", "vram_mib": 0, "vram_used_mib": 0, "cuda_version": "unknown"}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            info["name"] = parts[0]
            if len(parts) > 1:
                info["vram_mib"] = int(float(parts[1]))
            if len(parts) > 2:
                info["vram_used_mib"] = int(float(parts[2]))
    except Exception as exc:
        info["error"] = str(exc)
    try:
        cuda_out = subprocess.check_output(
            [sys.executable, "-c", "import torch; print(torch.version.cuda or '')"],
            text=True,
            timeout=15,
        ).strip()
        if cuda_out:
            info["cuda_version"] = cuda_out
    except Exception:
        pass
    return info


def cuda_supports_int8_convrot(cuda_ver: str) -> bool:
    try:
        major = int(cuda_ver.split(".")[0])
        return major >= 13
    except Exception:
        return False


def resolve_storage_root() -> tuple[Path | None, str]:
    if not GDRIVE_DIR:
        return None, "vm_ssd (gdrive_dir unset)"
    drive_mount = Path("/content/drive/MyDrive")
    if not drive_mount.is_dir():
        return None, "vm_ssd (/content/drive/MyDrive not mounted)"
    try:
        usage = shutil.disk_usage(str(drive_mount))
        free_gb = usage.free / (1024**3)
        if free_gb < 60.0:
            return None, f"vm_ssd (Drive free {free_gb:.1f}GB < 60GB threshold)"
        root = Path(GDRIVE_DIR)
        root.mkdir(parents=True, exist_ok=True)
        return root, f"gdrive ({root}, {free_gb:.1f}GB free)"
    except Exception as exc:
        return None, f"vm_ssd (Drive probe failed: {exc})"


def link_persistent_dir(local_path: Path, target_path: Path) -> None:
    target_path.mkdir(parents=True, exist_ok=True)
    if local_path.is_symlink():
        if local_path.resolve() == target_path.resolve():
            return
        local_path.unlink()
    elif local_path.is_dir():
        for item in local_path.iterdir():
            dest = target_path / item.name
            if not dest.exists():
                shutil.move(str(item), str(dest))
        shutil.rmtree(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.symlink_to(target_path)


def hf_download_file(repo_id: str, filename: str, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and dest_path.stat().st_size > 1_000_000:
        print(f"[skip] cached: {dest_path.name} ({dest_path.stat().st_size / 1e9:.2f} GB)", flush=True)
        return
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    if not HF_TOKEN and shutil.which("aria2c"):
        cmd = [
            "aria2c",
            "--console-log-level=warn",
            "--summary-interval=15",
            "-x", "16",
            "-s", "16",
            "-k", "4M",
            "-c",
            "-d", str(dest_path.parent),
            "-o", dest_path.name,
            url,
        ]
        run_cmd(cmd)
        return

    dl_env = {k: v for k, v in os.environ.items() if not k.startswith("PLUGIN_")}
    dl_env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    if HF_TOKEN:
        dl_env["HF_TOKEN"] = HF_TOKEN
    dl_script = "\n".join([
        "import os, shutil, sys, tempfile",
        "from pathlib import Path",
        "from huggingface_hub import hf_hub_download",
        "repo_id, fn, dest = sys.argv[1], sys.argv[2], Path(sys.argv[3])",
        "tmp = Path(tempfile.mkdtemp(prefix='.hf_dl_', dir=str(dest.parent)))",
        "try:",
        "    p = Path(hf_hub_download(repo_id=repo_id, filename=fn, token=os.environ.get('HF_TOKEN') or None, local_dir=str(tmp)))",
        "    shutil.move(str(p), str(dest))",
        "finally:",
        "    shutil.rmtree(tmp, ignore_errors=True)",
    ])
    dl_log = RUN_DIR / "download.log"
    dl_log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-c", dl_script, repo_id, filename, str(dest_path)]
    with dl_log.open("a", encoding="utf-8") as log_fh:
        proc = run_cmd(cmd, env=dl_env, check=False, stdout=log_fh, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            dl_env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
            run_cmd(cmd, env=dl_env, check=True, stdout=log_fh, stderr=subprocess.STDOUT)


def plan_downloads(preset: str, quant_pref: str, gpu: dict, upscaler: str = "none") -> tuple[list[tuple[str, str, str]], dict]:
    files: list[tuple[str, str, str]] = []
    meta: dict = {"preset": preset, "upscaler": upscaler}
    h3_presets = {"minimax-h3-studio", "minimax-h3-storyboard", "minimax-h3-hero-full", "minimax-h3-turbo", "minimax-h3-full"}
    if preset in h3_presets:
        cu13 = cuda_supports_int8_convrot(gpu.get("cuda_version", ""))
        vram_mib = int(gpu.get("vram_mib") or 0)
        high_vram = vram_mib >= 75000
        low_vram = 0 < vram_mib <= 26000
        want_unpruned = preset in ("minimax-h3-hero-full", "minimax-h3-full") and (high_vram or vram_mib == 0)
        want_ref2va = preset == "minimax-h3-storyboard"

        if quant_pref == "w6a8" or (quant_pref == "auto" and low_vram):
            fl2va_file = "diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors"
            ref2va_file = "diffusion_models/minimax_h3_ref2va_pruned_w6a8.safetensors"
            vae_file = "vae/minimax_h3_video_vae_int8_convrot.safetensors" if cu13 else "vae/minimax_h3_video_vae_fp16.safetensors"
            clip_file = "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
            resolved_quant = "w6a8"
        elif quant_pref == "int8_convrot" or (quant_pref == "auto" and cu13):
            if want_unpruned or (quant_pref == "auto" and high_vram):
                fl2va_file = "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors"
                ref2va_file = "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors"
                vae_file = "vae/minimax_h3_video_vae_fp16.safetensors"
                clip_file = (
                    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
                    if preset == "minimax-h3-hero-full"
                    else "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
                )
                resolved_quant = "int8_convrot_unpruned"
            else:
                fl2va_file = "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
                ref2va_file = "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
                vae_file = "vae/minimax_h3_video_vae_int8_convrot.safetensors"
                clip_file = "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
                resolved_quant = "int8_convrot_pruned"
        else:
            fl2va_file = "diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors"
            ref2va_file = "diffusion_models/minimax_h3_ref2va_pruned_fp8_scaled.safetensors"
            vae_file = "vae/minimax_h3_video_vae_fp16.safetensors"
            clip_file = "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
            resolved_quant = "fp8_scaled"

        repo = "Comfy-Org/MiniMax-H3"
        files = [
            (repo, fl2va_file, f"models/{fl2va_file}"),
            (repo, clip_file, f"models/{clip_file}"),
            (repo, vae_file, f"models/{vae_file}"),
            (repo, "vae/minimax_h3_audio_vae_fp32.safetensors", "models/vae/minimax_h3_audio_vae_fp32.safetensors"),
            (repo, "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", "models/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"),
            (repo, "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors", "models/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"),
        ]
        if want_ref2va:
            files.extend([
                (repo, ref2va_file, f"models/{ref2va_file}"),
                (repo, "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", "models/loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"),
            ])
        meta.update({
            "resolved_quant": resolved_quant,
            "unet": Path(fl2va_file).name,
            "ref2va_unet": Path(ref2va_file).name if want_ref2va else "",
            "clip": Path(clip_file).name,
            "video_vae": Path(vae_file).name,
            "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
            "turbo_lora_8step": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
            "turbo_lora_4step": "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
            "ref2va_turbo_lora_4step": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors" if want_ref2va else "",
        })
    elif preset == "wan2.2-14b-fp8":
        repo = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
        files = [
            (repo, "split_files/diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors", "models/diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors"),
            (repo, "split_files/diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors", "models/diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors"),
            (repo, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
            (repo, "split_files/vae/wan_2.1_vae.safetensors", "models/vae/wan_2.1_vae.safetensors"),
        ]
    elif preset == "ltx-2.3-fp8":
        files = [("Lightricks/LTX-2", "ltx-2-19b-dev-fp8.safetensors", "models/checkpoints/ltx-2-19b-dev-fp8.safetensors")]

    # Cloud GPU Video Super-Resolution weights (FlashVSR v1.1 ~4GB; SeedVR2 auto-downloads via inference_cli.py)
    if upscaler in ("flashvsr-v1.1", "flashvsr+seedvr2"):
        f_repo = "JunhaoZhuang/FlashVSR-v1.1"
        files.extend([
            (f_repo, "diffusion_pytorch_model_streaming_dmd.safetensors", "models/FlashVSR-v1.1/diffusion_pytorch_model_streaming_dmd.safetensors"),
            (f_repo, "LQ_proj_in.ckpt", "models/FlashVSR-v1.1/LQ_proj_in.ckpt"),
            (f_repo, "TCDecoder.ckpt", "models/FlashVSR-v1.1/TCDecoder.ckpt"),
        ])
        meta["flashvsr_ready"] = True
    if upscaler in ("seedvr2-3b", "flashvsr+seedvr2"):
        meta["seedvr2_ready"] = True
    return files, meta


def ensure_flashvsr_installed() -> None:
    if not FLASHVSR_DIR.is_dir():
        FLASHVSR_DIR.parent.mkdir(parents=True, exist_ok=True)
        run_cmd(["git", "clone", "https://github.com/lihaoyun6/ComfyUI-FlashVSR_Ultra_Fast.git", str(FLASHVSR_DIR)])
        run_cmd(["git", "checkout", FLASHVSR_COMMIT], cwd=FLASHVSR_DIR)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "einops", "safetensors", "huggingface_hub", "tqdm", "pillow"], check=False)
    model_dir = COMFY_DIR / "models" / "FlashVSR-v1.1"
    for fname in ("diffusion_pytorch_model_streaming_dmd.safetensors", "LQ_proj_in.ckpt", "TCDecoder.ckpt"):
        hf_download_file("JunhaoZhuang/FlashVSR-v1.1", fname, model_dir / fname)


def ensure_seedvr2_installed() -> None:
    if not SEEDVR2_DIR.is_dir():
        SEEDVR2_DIR.parent.mkdir(parents=True, exist_ok=True)
        run_cmd(["git", "clone", "--depth", "1", "--branch", SEEDVR2_RELEASE_TAG, "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git", str(SEEDVR2_DIR)])
        req = SEEDVR2_DIR / "requirements.txt"
        if req.is_file():
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)], check=False)


FLASHVSR_RUNNER_SCRIPT = r'''#!/usr/bin/env python3
"""Standalone streaming FlashVSR v1.1 runner for long 2K/4K videos on Colab GPUs.
Reads input MP4 in overlapping temporal chunks via ffmpeg rawvideo pipe, upscales
with FlashVSRTinyLongPipeline (Sparse SageAttention, zero C++ compile), writes H.264
directly via ffmpeg, and muxes original audio losslessly.
"""
import argparse, gc, math, os, subprocess, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

def next_8n5(n: int) -> int:
    return 21 if n < 21 else ((n - 5 + 7) // 8) * 8 + 5

def largest_8n1_leq(n: int) -> int:
    return 0 if n < 1 else ((n - 1) // 8) * 8 + 1

def probe_video(path: str):
    import json
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,nb_frames", "-of", "json", path],
        text=True,
    )
    st = json.loads(out)["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    num, den = (int(x) for x in st["r_frame_rate"].split("/"))
    fps = num / max(1, den)
    return w, h, fps

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--repo-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--chunk-frames", type=int, default=65)
    ap.add_argument("--tile-size", type=int, default=384)
    ap.add_argument("--tile-overlap", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sys.path.insert(0, args.repo_dir)
    from src import ModelManager, FlashVSRTinyLongPipeline
    from src.models.TCDecoder import build_tcdecoder
    from src.models.utils import clean_vram, Causal_LQ4x_Proj
    from src.models import wan_video_dit

    wan_video_dit.USE_BLOCK_ATTN = False  # Sparse SageAttention (sm_80 -> sm_120)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (8, 0)
    dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16

    orig_sage = wan_video_dit.sparse_sageattn
    def _safe_sparse_sageattn(q, k, v, mask_id=None, is_causal=False, tensor_layout="HND", **kwargs):
        if cap[0] < 8:
            return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        try:
            return orig_sage(q, k, v, mask_id=mask_id, is_causal=is_causal, tensor_layout=tensor_layout, **kwargs)
        except RuntimeError:
            return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    wan_video_dit.sparse_sageattn = _safe_sparse_sageattn

    w0, h0, fps = probe_video(args.input)
    sW, sH = w0 * args.scale, h0 * args.scale
    tW = max(128, (sW // 128) * 128)
    tH = max(128, (sH // 128) * 128)
    print(f"[FlashVSR] {w0}x{h0} @{fps:.2f}fps -> scale={args.scale}x -> {tW}x{tH} (dtype={dtype}, sm={cap[0]}{cap[1]})", flush=True)

    mm = ModelManager(torch_dtype=dtype, device="cpu")
    mm.load_models([os.path.join(args.model_dir, "diffusion_pytorch_model_streaming_dmd.safetensors")])
    pipe = FlashVSRTinyLongPipeline.from_model_manager(mm, device=device)
    pipe.TCDecoder = build_tcdecoder(new_channels=[512, 256, 128, 128], device=device, dtype=dtype, new_latent_channels=16 + 768)
    pipe.TCDecoder.load_state_dict(torch.load(os.path.join(args.model_dir, "TCDecoder.ckpt"), map_location=device), strict=False)
    pipe.TCDecoder.clean_mem()
    pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(in_dim=3, out_dim=1536, layer_num=1).to(device, dtype=dtype)
    pipe.denoising_model().LQ_proj_in.load_state_dict(torch.load(os.path.join(args.model_dir, "LQ_proj_in.ckpt"), map_location="cpu"), strict=True)
    pipe.denoising_model().LQ_proj_in.to(device)
    pipe.to(device, dtype=dtype)
    pipe.enable_vram_management(num_persistent_param_in_dit=None)
    pipe.init_cross_kv(prompt_path=os.path.join(args.repo_dir, "posi_prompt.pth"))
    pipe.load_models_to_device(["dit", "vae"])

    dec_cmd = ["ffmpeg", "-v", "error", "-i", args.input, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)

    has_audio = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", args.input],
        capture_output=True, text=True,
    ).stdout.strip() != ""
    enc_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{tW}x{tH}", "-r", f"{fps:.6f}", "-i", "-",
    ]
    if has_audio:
        enc_cmd.extend(["-i", args.input, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"])
    else:
        enc_cmd.extend(["-map", "0:v:0"])
    enc_cmd.extend([
        "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        args.output,
    ])
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    frame_bytes = w0 * h0 * 3
    total_vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 40.0
    use_spatial_tiles = (tW * tH) > (2600 * 1500) or ((tW * tH) > (2000 * 1100) and total_vram_gb < 36.0) or cap[0] < 8
    tile_sz = min(args.tile_size, 256) if cap[0] < 8 else args.tile_size
    tile_ov = args.tile_overlap
    eff_chunk = min(args.chunk_frames, 21) if cap[0] < 8 else (min(args.chunk_frames, 33) if total_vram_gb < 36.0 else args.chunk_frames)
    chunk_idx = 0
    total_written = 0

    def _run_tile(tile_in: torch.Tensor) -> torch.Tensor:
        N_pad, th0, tw0, _ = tile_in.shape
        sw_t, sh_t = tw0 * args.scale, th0 * args.scale
        tw_t = max(128, (sw_t // 128) * 128)
        th_t = max(128, (sh_t // 128) * 128)
        F_len = largest_8n1_leq(N_pad + 4)
        l_off = max(0, (sw_t - tw_t) // 2)
        t_off = max(0, (sh_t - th_t) // 2)
        frames_list = []
        for i in range(F_len):
            fr = tile_in[min(i, N_pad - 1)].to(device).permute(2, 0, 1).unsqueeze(0)
            up = F.interpolate(fr, size=(sh_t, sw_t), mode="bicubic", align_corners=False)
            crop = up[:, :, t_off:t_off + th_t, l_off:l_off + tw_t].squeeze(0)
            frames_list.append((crop.to("cpu", dtype=dtype) * 2.0 - 1.0))
        lq = torch.stack(frames_list, dim=1).unsqueeze(0)
        with torch.no_grad():
            vid = pipe(
                prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=1, seed=args.seed,
                tiled=use_spatial_tiles, LQ_video=lq, num_frames=F_len, height=th_t, width=tw_t,
                is_full_block=False, if_buffer=True,
                topk_ratio=2.0 * 768 * 1280 / (th_t * tw_t), kv_ratio=3.0, local_range=11,
                color_fix=True, unload_dit=False, force_offload=False,
            )
        out_t = rearrange(vid.squeeze(0), "C F H W -> F H W C").float()
        out_t = ((out_t + 1.0) * 0.5).clamp(0.0, 1.0).cpu()
        del frames_list, lq, vid
        clean_vram()
        return out_t

    def upscale_chunk(np_frames: np.ndarray) -> np.ndarray:
        N0 = np_frames.shape[0]
        t_in = torch.from_numpy(np_frames).float() / 255.0
        add = next_8n5(N0) - N0
        if add > 0:
            t_in = torch.cat([t_in, t_in[-1:].repeat(add, 1, 1, 1)], dim=0)
        if not use_spatial_tiles:
            out_t = _run_tile(t_in)[:N0]
        else:
            N_pad, H0, W0, C0 = t_in.shape
            canvas = torch.zeros((N_pad, H0 * args.scale, W0 * args.scale, C0), dtype=torch.float16)
            wsum = torch.zeros((N_pad, H0 * args.scale, W0 * args.scale, 1), dtype=torch.float16)
            stride = max(64, tile_sz - tile_ov)
            rows = max(1, math.ceil((H0 - tile_ov) / stride))
            cols = max(1, math.ceil((W0 - tile_ov) / stride))
            for r in range(rows):
                for c in range(cols):
                    y1, x1 = r * stride, c * stride
                    y2, x2 = min(y1 + tile_sz, H0), min(x1 + tile_sz, W0)
                    y1, x1 = max(0, y2 - tile_sz), max(0, x2 - tile_sz)
                    sub = t_in[:, y1:y2, x1:x2, :]
                    up_sub = _run_tile(sub)
                    th_s, tw_s = up_sub.shape[1], up_sub.shape[2]
                    ov_s = min(tile_ov * args.scale, th_s // 4, tw_s // 4)
                    mask = torch.ones((1, th_s, tw_s, 1), dtype=torch.float16)
                    if ov_s > 0:
                        ramp = torch.linspace(0, 1, ov_s, dtype=torch.float16)
                        mask[:, :, :ov_s, :] = torch.minimum(mask[:, :, :ov_s, :], ramp.view(1, 1, -1, 1))
                        mask[:, :, -ov_s:, :] = torch.minimum(mask[:, :, -ov_s:, :], ramp.flip(0).view(1, 1, -1, 1))
                        mask[:, :ov_s, :, :] = torch.minimum(mask[:, :ov_s, :, :], ramp.view(1, -1, 1, 1))
                        mask[:, -ov_s:, :, :] = torch.minimum(mask[:, -ov_s:, :, :], ramp.flip(0).view(1, -1, 1, 1))
                    oy1, ox1 = y1 * args.scale, x1 * args.scale
                    canvas[:, oy1:oy1 + th_s, ox1:ox1 + tw_s, :] += (up_sub[:N_pad].half() * mask)
                    wsum[:, oy1:oy1 + th_s, ox1:ox1 + tw_s, :] += mask
            wsum[wsum == 0] = 1.0
            full = (canvas / wsum).float()
            l_off = max(0, (W0 * args.scale - tW) // 2)
            t_off = max(0, (H0 * args.scale - tH) // 2)
            out_t = full[:N0, t_off:t_off + tH, l_off:l_off + tW, :]
        arr = (out_t.numpy() * 255.0).round().astype(np.uint8)
        del t_in, out_t
        return arr

    try:
        while True:
            buf = []
            for _ in range(eff_chunk):
                raw = dec.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                buf.append(np.frombuffer(raw, dtype=np.uint8).reshape(h0, w0, 3))
            if not buf:
                break
            chunk_idx += 1
            arr_in = np.stack(buf, axis=0)
            print(f"[FlashVSR] chunk {chunk_idx}: {arr_in.shape[0]} frames...", flush=True)
            arr_out = upscale_chunk(arr_in)
            enc.stdin.write(arr_out.tobytes())
            total_written += arr_out.shape[0]
            del buf, arr_in, arr_out
            gc.collect()
    finally:
        dec.stdout.close()
        dec.wait()
        enc.stdin.close()
        rc = enc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed rc={rc}")
    print(f"[FlashVSR] done: {total_written} frames -> {args.output}", flush=True)

if __name__ == "__main__":
    main()
'''


def install_workflows() -> None:
    wf_dir = COMFY_DIR / "user" / "default" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "video_minimax_h3_t2v.json",
        "video_minimax_h3_i2v.json",
        "video_minimax_h3_i2v_continuation.json",
        "video_minimax_h3_r2v.json",
    ):
        dest = wf_dir / name
        if dest.is_file():
            continue
        url = f"https://raw.githubusercontent.com/Comfy-Org/workflow_templates/{WORKFLOW_TEMPLATES_TAG}/templates/{name}"
        try:
            urllib.request.urlretrieve(url, str(dest))
        except Exception as exc:
            print(f"[warn] workflow template {name} skipped: {exc}", flush=True)


def http_json(url: str, payload: dict | None = None, timeout: float = 10.0) -> dict | None:
    try:
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        else:
            req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                raw = resp.read().decode("utf-8").strip()
                return json.loads(raw) if raw else {"ok": True}
    except Exception:
        return None
    return None


def snap_minimax_h3_frames(seconds: float) -> int:
    base = max(5, round(float(seconds) * 24.0))
    frames = base + (5 - (base % 17)) % 17
    return min(362, frames)


def resolve_dimensions(aspect: str, megapixels: float) -> tuple[int, int]:
    ratios = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1), "4:3": (4, 3), "3:4": (3, 4)}
    rw, rh = ratios.get(aspect, (16, 9))
    target_px = max(0.2, min(1.2, float(megapixels))) * 1_000_000.0
    h = math.sqrt(target_px * rh / rw)
    w = h * rw / rh
    return max(256, int(round(w / 32.0)) * 32), max(256, int(round(h / 32.0)) * 32)


def upload_image_to_comfy(comfy_base: str, img_path: Path) -> str:
    boundary = f"----StudioBoundary{uuid.uuid4().hex}"
    filename = img_path.name
    ctype = mimetypes.guess_type(filename)[0] or "image/png"
    raw = img_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode("utf-8") + raw + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{comfy_base}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["name"]


def extract_last_frame(video_path: Path, out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-sseof", "-0.12", "-i", str(video_path),
        "-update", "1", "-frames:v", "1", "-q:v", "1", str(out_png),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not out_png.is_file() or out_png.stat().st_size < 1000:
        raise RuntimeError(f"Failed to extract final frame from {video_path}")
    return out_png


def probe_media(path: Path) -> dict:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration,size:stream=codec_type,width,height,r_frame_rate", "-of", "json", str(path)],
            text=True,
            timeout=15,
        )
        data = json.loads(out)
        fmt = data.get("format", {})
        vstream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
        return {
            "duration_s": round(float(fmt.get("duration") or 0), 2),
            "size_mb": round(int(fmt.get("size") or path.stat().st_size) / 1e6, 2),
            "width": vstream.get("width", 0),
            "height": vstream.get("height", 0),
        }
    except Exception:
        return {"duration_s": 0.0, "size_mb": round(path.stat().st_size / 1e6, 2) if path.is_file() else 0.0, "width": 0, "height": 0}


def stitch_clips_ffmpeg(clips: list[Path], output_mp4: Path, *, trim_boundary_frame: bool = True, audio_crossfade_s: float = 0.12) -> Path:
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    if len(clips) == 1:
        shutil.copy2(clips[0], output_mp4)
        return output_mp4

    cmd = ["ffmpeg", "-y"]
    for c in clips:
        cmd.extend(["-i", str(c)])

    v_filters: list[str] = []
    v_labels: list[str] = []
    a_filters: list[str] = []
    for idx in range(len(clips)):
        if idx > 0 and trim_boundary_frame:
            v_filters.append(f"[{idx}:v]trim=start_frame=1,setpts=PTS-STARTPTS,format=yuv420p[v{idx}]")
            a_filters.append(f"[{idx}:a]atrim=start={1.0/24.0:.5f},asetpts=PTS-STARTPTS[a{idx}]")
        else:
            v_filters.append(f"[{idx}:v]setpts=PTS-STARTPTS,format=yuv420p[v{idx}]")
            a_filters.append(f"[{idx}:a]asetpts=PTS-STARTPTS[a{idx}]")
        v_labels.append(f"[v{idx}]")

    v_concat = "".join(v_labels) + f"concat=n={len(clips)}:v=1:a=0[vout]"

    if audio_crossfade_s > 0 and len(clips) >= 2:
        prev = "a0"
        for idx in range(1, len(clips)):
            nxt = f"amix{idx}" if idx < len(clips) - 1 else "acomb"
            a_filters.append(f"[{prev}][a{idx}]acrossfade=d={audio_crossfade_s:.2f}:c1=tri:c2=tri[{nxt}]")
            prev = nxt
        a_final = f"[{prev}]loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
    else:
        a_labels = "".join(f"[a{i}]" for i in range(len(clips)))
        a_final = f"{a_labels}concat=n={len(clips)}:v=0:a=1,loudnorm=I=-16:TP=-1.5:LRA=11[aout]"

    fc = ";".join(v_filters + [v_concat] + a_filters + [a_final])
    cmd.extend([
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "48000", "-b:a", "192k", "-movflags", "+faststart",
        str(output_mp4),
    ])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg stitch failed: {proc.stderr[-600:]}")
    return output_mp4


def build_h3_graph(
    *,
    prompt: str,
    seconds: float,
    aspect: str,
    megapixels: float,
    seed: int,
    turbo: str,
    models: dict,
    filename_prefix: str,
    first_frame_name: str = "",
    last_frame_name: str = "",
    ref_image_names: list[str] | None = None,
) -> tuple[dict, dict]:
    frames = snap_minimax_h3_frames(seconds)
    width, height = resolve_dimensions(aspect, megapixels)
    use_r2v = bool(ref_image_names) and bool(models.get("ref2va_unet"))

    if use_r2v:
        unet_name = models["ref2va_unet"]
        if turbo in ("4step", "8step") and models.get("ref2va_turbo_lora_4step"):
            lora_name, steps = models["ref2va_turbo_lora_4step"], 4
        else:
            lora_name, steps = None, 20
    else:
        unet_name = models["unet"]
        if turbo == "4step" and models.get("turbo_lora_4step"):
            lora_name, steps = models["turbo_lora_4step"], 4
        elif turbo == "8step" and models.get("turbo_lora_8step"):
            lora_name, steps = models["turbo_lora_8step"], 8
        else:
            lora_name, steps = None, 20

    graph: dict = {
        "119": {"class_type": "VAELoader", "inputs": {"vae_name": models["video_vae"]}},
        "120": {"class_type": "VAELoader", "inputs": {"vae_name": models["audio_vae"]}},
        "127": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "128": {"class_type": "CLIPLoader", "inputs": {"clip_name": models["clip"], "type": "minimax", "device": "default"}},
        "129": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "123": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
    }

    if use_r2v:
        r2v_inputs: dict = {
            "clip": ["128", 0],
            "vae": ["119", 0],
            "audio_vae": ["120", 0],
            "prompt": prompt,
            "width": width,
            "height": height,
            "length": frames,
            "ref_image_size": "match",
        }
        for idx, rname in enumerate((ref_image_names or [])[:3]):
            nid = str(210 + idx)
            graph[nid] = {"class_type": "LoadImage", "inputs": {"image": rname}}
            r2v_inputs[f"ref_images.ref_image_{idx}"] = [nid, 0]
        graph["131"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": r2v_inputs}
    else:
        i2v_inputs: dict = {
            "clip": ["128", 0],
            "vae": ["119", 0],
            "prompt": prompt,
            "width": width,
            "height": height,
            "length": frames,
        }
        if first_frame_name:
            graph["201"] = {"class_type": "LoadImage", "inputs": {"image": first_frame_name}}
            i2v_inputs["first_frame"] = ["201", 0]
        if last_frame_name:
            graph["202"] = {"class_type": "LoadImage", "inputs": {"image": last_frame_name}}
            i2v_inputs["last_frame"] = ["202", 0]
        graph["131"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": i2v_inputs}

    model_ref = ["127", 0]
    if lora_name:
        graph["134"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["127", 0], "lora_name": lora_name, "strength_model": 1.0},
        }
        model_ref = ["134", 0]

    graph["124"] = {"class_type": "BasicScheduler", "inputs": {"model": model_ref, "scheduler": "simple", "steps": steps, "denoise": 1.0}}
    graph["126"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["131", 0]}}
    graph["125"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {"noise": ["129", 0], "guider": ["126", 0], "sampler": ["123", 0], "sigmas": ["124", 0], "latent_image": ["131", 1]},
    }
    graph["122"] = {"class_type": "VAEDecode", "inputs": {"samples": ["125", 0], "vae": ["119", 0]}}
    graph["121"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["125", 0], "vae": ["120", 0]}}
    graph["130"] = {"class_type": "CreateVideo", "inputs": {"images": ["122", 0], "audio": ["121", 0], "fps": 24}}
    graph["92"] = {
        "class_type": "SaveVideo",
        "inputs": {"video": ["130", 0], "filename_prefix": filename_prefix, "format": "auto", "codec": "auto"},
    }
    return graph, {
        "width": width,
        "height": height,
        "frames": frames,
        "duration_s": round(frames / 24.0, 2),
        "steps": steps,
        "unet": unet_name,
        "lora": lora_name or "none",
        "node": "MiniMaxH3ReferenceToVideo" if use_r2v else "MiniMaxH3ImageToVideo",
    }


def run_cloud_upscale(
    *,
    input_mp4: Path,
    output_mp4: Path,
    upscale_mode: str,
    comfy_base: str,
    vram_mib: int,
    seed: int = 42,
) -> Path:
    cfg = UPSCALE_MODES.get(upscale_mode)
    if not cfg or cfg["engine"] == "none":
        shutil.copy2(input_mp4, output_mp4)
        return output_mp4

    # Free ComfyUI GPU memory before launching isolated VSR subprocess
    http_json(f"{comfy_base}/free", payload={"unload_models": True, "free_memory": True}, timeout=10.0)
    time.sleep(2.0)

    env = {k: v for k, v in os.environ.items() if not k.startswith("PLUGIN_")}
    ld = env.get("LD_LIBRARY_PATH", "")
    if NVIDIA_LIB not in ld:
        env["LD_LIBRARY_PATH"] = f"{NVIDIA_LIB}:{ld}" if ld else NVIDIA_LIB
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if HF_TOKEN:
        env["HF_TOKEN"] = HF_TOKEN

    if cfg["engine"] == "flashvsr":
        ensure_flashvsr_installed()
        runner = STUDIO_OUT_DIR / "_run_flashvsr.py"
        runner.write_text(FLASHVSR_RUNNER_SCRIPT, encoding="utf-8")
        chunk_frames = 81 if vram_mib >= 38000 else (49 if vram_mib >= 22000 else 33)
        cmd = [
            sys.executable, "-u", str(runner),
            "--input", str(input_mp4),
            "--output", str(output_mp4),
            "--scale", str(cfg["scale"]),
            "--repo-dir", str(FLASHVSR_DIR),
            "--model-dir", str(COMFY_DIR / "models" / "FlashVSR-v1.1"),
            "--chunk-frames", str(chunk_frames),
            "--seed", str(seed),
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0 or not output_mp4.is_file():
            raise RuntimeError(redact_secrets(f"FlashVSR failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"))
        return output_mp4

    if cfg["engine"] == "seedvr2":
        ensure_seedvr2_installed()
        tmp_vid = output_mp4.with_suffix(".seedvr2_noaudio.mp4")
        dit_model = "seedvr2_ema_3b_fp16.safetensors" if vram_mib >= 38000 else "seedvr2_ema_3b_fp8_e4m3fn.safetensors"
        batch_size = 33 if vram_mib >= 38000 else 17
        cmd = [
            sys.executable, "-u", str(SEEDVR2_DIR / "inference_cli.py"),
            str(input_mp4),
            "--output", str(tmp_vid),
            "--model_dir", str(COMFY_DIR / "models" / "SEEDVR2"),
            "--dit_model", dit_model,
            "--resolution", str(cfg["resolution"]),
            "--batch_size", str(batch_size),
            "--chunk_size", str(batch_size * 5),
            "--temporal_overlap", "3",
            "--vae_encode_tiled",
            "--vae_decode_tiled",
            "--video_backend", "ffmpeg",
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0 or not tmp_vid.is_file():
            raise RuntimeError(redact_secrets(f"SeedVR2 failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"))
        # Remux original mastered audio losslessly
        has_audio = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(input_mp4)],
            capture_output=True, text=True,
        ).stdout.strip() != ""
        if has_audio:
            mux = subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(tmp_vid), "-i", str(input_mp4),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "copy", "-movflags", "+faststart",
                    str(output_mp4),
                ],
                capture_output=True, text=True,
            )
            tmp_vid.unlink(missing_ok=True)
            if mux.returncode != 0:
                raise RuntimeError(f"SeedVR2 audio mux failed: {mux.stderr[-400:]}")
        else:
            shutil.move(str(tmp_vid), str(output_mp4))
        return output_mp4

    raise ValueError(f"Unsupported upscale mode: {upscale_mode}")


class StudioManager:
    """Thread-safe multi-video queue, 30s MiniMax H3 continuation, and cloud 2K/4K VSR orchestrator."""

    def __init__(self, comfy_port: int, model_meta: dict, gpu_info: dict, storage_note: str) -> None:
        self.comfy_base = f"http://127.0.0.1:{comfy_port}"
        self.comfy_port = comfy_port
        self.model_meta = dict(model_meta)
        self.gpu_info = dict(gpu_info)
        self.storage_note = storage_note
        self.lock = threading.Lock()
        self.jobs: list[dict] = []
        self.q: queue.Queue[str] = queue.Queue()
        self.active_job_id: str | None = None
        STUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)
        STUDIO_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self.ledger_path = STUDIO_OUT_DIR / "jobs.json"
        self._load_ledger()
        threading.Thread(target=self._worker_loop, daemon=True).start()

    def _load_ledger(self) -> None:
        if self.ledger_path.is_file():
            try:
                data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    for j in data:
                        if j.get("status") in ("queued", "running"):
                            j["status"] = "interrupted"
                    self.jobs = data
            except Exception:
                self.jobs = []

    def _save_ledger(self) -> None:
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.jobs, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.ledger_path)

    def _resolve_live_models(self) -> dict:
        obj = http_json(f"{self.comfy_base}/object_info", timeout=15.0) or {}
        unets = obj.get("UNETLoader", {}).get("input", {}).get("required", {}).get("unet_name", [[]])[0]
        clips = obj.get("CLIPLoader", {}).get("input", {}).get("required", {}).get("clip_name", [[]])[0]
        vaes = obj.get("VAELoader", {}).get("input", {}).get("required", {}).get("vae_name", [[]])[0]
        loras = obj.get("LoraLoaderModelOnly", {}).get("input", {}).get("required", {}).get("lora_name", [[]])[0]

        def pick(items: list[str], substr: str, fallback: str) -> str:
            for it in items:
                if substr in it:
                    return it
            return fallback

        return {
            "unet": pick(unets, "minimax_h3_fl2va", self.model_meta.get("unet", "")),
            "ref2va_unet": pick([u for u in unets if "minimax_h3_ref2va" in u], "ref2va", ""),
            "clip": pick(clips, "qwen3vl_32b_minimax_h3", self.model_meta.get("clip", "")),
            "video_vae": pick(vaes, "minimax_h3_video_vae", self.model_meta.get("video_vae", "")),
            "audio_vae": pick(vaes, "minimax_h3_audio_vae", self.model_meta.get("audio_vae", "")),
            "turbo_lora_8step": pick([l for l in loras if "fl2v_turbo_8step" in l], "8step", ""),
            "turbo_lora_4step": pick([l for l in loras if "fl2v_turbo_4step" in l], "4step", ""),
            "ref2va_turbo_lora_4step": pick([l for l in loras if "ref2v_turbo_4step" in l], "4step", ""),
            "flashvsr_installed": (COMFY_DIR / "models" / "FlashVSR-v1.1" / "diffusion_pytorch_model_streaming_dmd.safetensors").is_file(),
            "seedvr2_installed": (SEEDVR2_DIR / "inference_cli.py").is_file(),
        }

    def enqueue_job(self, spec: dict) -> dict:
        jid = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        title = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff -]", "", str(spec.get("title") or "MiniMax_H3")).strip()[:60] or "MiniMax_H3"
        mode = str(spec.get("mode") or "seamless_30s_2x15")
        upscale = str(spec.get("upscale") or "none")
        if upscale not in UPSCALE_MODES:
            upscale = "none"

        if mode == "upscale_only":
            src = str(spec.get("source_file") or "").strip()
            if not src:
                raise ValueError("source_file is required for upscale_only")
            if upscale == "none":
                upscale = "flashvsr_2k"
            job = {
                "id": jid,
                "title": title,
                "mode": "upscale_only",
                "source_file": src,
                "aspect": "source",
                "quality": upscale,
                "upscale": upscale,
                "turbo": "",
                "megapixels": 0,
                "seed": int(spec.get("seed") or 42),
                "start_image": "",
                "ref_images": [],
                "segments": [],
                "status": "queued",
                "progress": 0.0,
                "step_detail": f"排队超分（{UPSCALE_MODES[upscale]['label']}）",
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "started_at": None,
                "finished_at": None,
                "elapsed_s": 0.0,
                "clips": [],
                "output_file": "",
                "output_meta": {},
                "error": "",
            }
            with self.lock:
                self.jobs.insert(0, job)
                self._save_ledger()
            self.q.put(jid)
            return job

        aspect = str(spec.get("aspect") or "16:9")
        quality = str(spec.get("quality") or "balanced-8step-768p")
        qcfg = QUALITY_PROFILES.get(quality, QUALITY_PROFILES["balanced-8step-768p"])
        turbo = str(spec.get("turbo") or qcfg["turbo"])
        megapixels = float(spec.get("megapixels") or qcfg["megapixels"])
        seed = int(spec.get("seed") or (int(time.time()) % 100000))

        segments = spec.get("segments")
        if not isinstance(segments, list) or not segments:
            p1 = str(spec.get("prompt") or "").strip()
            if not p1:
                raise ValueError("prompt is required")
            p2 = str(spec.get("prompt_2") or "").strip()
            p3 = str(spec.get("prompt_3") or "").strip()
            if mode in ("seamless_30s_2x15", "seamless_30s"):
                segments = [
                    {"prompt": p1, "seconds": 15.0, "continue_from_prev": False},
                    {"prompt": p2 or p1, "seconds": 15.0, "continue_from_prev": True},
                ]
            elif mode == "seamless_30s_3x10":
                segments = [
                    {"prompt": p1, "seconds": 10.0, "continue_from_prev": False},
                    {"prompt": p2 or p1, "seconds": 10.0, "continue_from_prev": True},
                    {"prompt": p3 or p2 or p1, "seconds": 10.0, "continue_from_prev": True},
                ]
            else:
                sec = float(spec.get("seconds") or 10.0)
                segments = [{"prompt": p1, "seconds": min(15.0, max(4.0, sec)), "continue_from_prev": False}]

        job = {
            "id": jid,
            "title": title,
            "mode": mode,
            "aspect": aspect,
            "quality": quality,
            "upscale": upscale,
            "turbo": turbo,
            "megapixels": megapixels,
            "seed": seed,
            "start_image": str(spec.get("start_image") or ""),
            "ref_images": list(spec.get("ref_images") or []),
            "segments": segments,
            "status": "queued",
            "progress": 0.0,
            "step_detail": f"排队中（共 {len(segments)} 段{' + ' + upscale if upscale != 'none' else ''}）",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "started_at": None,
            "finished_at": None,
            "elapsed_s": 0.0,
            "clips": [],
            "output_file": "",
            "output_meta": {},
            "error": "",
        }
        with self.lock:
            self.jobs.insert(0, job)
            self._save_ledger()
        self.q.put(jid)
        return job

    def get_job(self, jid: str) -> dict | None:
        with self.lock:
            for j in self.jobs:
                if j["id"] == jid:
                    return dict(j)
        return None

    def _update_job(self, jid: str, **fields) -> None:
        with self.lock:
            for j in self.jobs:
                if j["id"] == jid:
                    j.update(fields)
                    break
            self._save_ledger()

    def _submit_and_wait_comfy(self, graph: dict, jid: str, seg_idx: int, total_segs: int, scale_max: float) -> Path:
        resp = http_json(f"{self.comfy_base}/prompt", payload={"prompt": graph}, timeout=30.0)
        if not resp or "prompt_id" not in resp:
            raise RuntimeError(f"ComfyUI /prompt rejected graph: {resp}")
        pid = resp["prompt_id"]
        deadline = time.time() + 2400
        while time.time() < deadline and not _stop_event.is_set():
            touch_heartbeat()
            h = http_json(f"{self.comfy_base}/history/{pid}", timeout=15.0)
            if h and pid in h:
                entry = h[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI segment {seg_idx + 1} error: {json.dumps(st, ensure_ascii=False)[:400]}")
                for nout in entry.get("outputs", {}).values():
                    for k in ("videos", "images", "gifs"):
                        for item in nout.get(k, []):
                            p = COMFY_DIR / "output" / item.get("subfolder", "") / item.get("filename", "")
                            if p.is_file():
                                return p
            self._update_job(
                jid,
                progress=round((seg_idx + 0.5) / max(1, total_segs) * scale_max, 3),
                step_detail=f"正在渲染第 {seg_idx + 1}/{total_segs} 段（ComfyUI {pid[:8]}）",
            )
            time.sleep(6)
        raise RuntimeError(f"Timed out waiting for segment {seg_idx + 1} ({pid})")

    def _run_job(self, jid: str) -> None:
        job = self.get_job(jid)
        if not job:
            return
        t0 = time.time()
        self.active_job_id = jid
        try:
            upscale = job.get("upscale") or "none"
            safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", job["title"]).strip("_") or "video"

            # Pure cloud upscale job on an existing file (Gallery 1-click or CLI upscale)
            if job["mode"] == "upscale_only":
                src_raw = str(job.get("source_file") or "")
                src_path = Path(src_raw) if src_raw.startswith("/") else (STUDIO_OUT_DIR / src_raw)
                if not src_path.is_file():
                    raise RuntimeError(f"Source video not found: {src_path}")
                self._update_job(jid, status="running", progress=0.2, started_at=time.strftime("%Y-%m-%d %H:%M:%S"), step_detail=f"释放显存并运行云端超分（{upscale}）...")
                final_name = f"{jid}_{safe_slug}_{upscale}.mp4"
                final_path = STUDIO_OUT_DIR / final_name
                run_cloud_upscale(
                    input_mp4=src_path,
                    output_mp4=final_path,
                    upscale_mode=upscale,
                    comfy_base=self.comfy_base,
                    vram_mib=int(self.gpu_info.get("vram_mib") or 0),
                    seed=int(job.get("seed") or 42),
                )
                meta = probe_media(final_path)
                elapsed = round(time.time() - t0, 1)
                self._update_job(
                    jid,
                    status="done",
                    progress=1.0,
                    step_detail=f"超分完成（{meta.get('width', 0)}x{meta.get('height', 0)}，{meta.get('duration_s', 0)}s，耗时 {elapsed}s）",
                    finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                    elapsed_s=elapsed,
                    output_file=final_name,
                    output_meta=meta,
                )
                return

            self._update_job(jid, status="running", started_at=time.strftime("%Y-%m-%d %H:%M:%S"), step_detail="解析模型权重...")
            models = self._resolve_live_models()
            if not models.get("unet"):
                raise RuntimeError("MiniMax H3 UNET model not found in ComfyUI")

            job_dir = STUDIO_OUT_DIR / jid
            job_dir.mkdir(parents=True, exist_ok=True)
            segs = job["segments"]
            rendered_clips: list[Path] = []
            prev_last_frame_comfy = ""

            uploaded_start = ""
            if job.get("start_image"):
                sp = STUDIO_UPLOAD_DIR / Path(job["start_image"]).name
                if sp.is_file():
                    uploaded_start = upload_image_to_comfy(self.comfy_base, sp)

            uploaded_refs: list[str] = []
            for r in job.get("ref_images") or []:
                rp = STUDIO_UPLOAD_DIR / Path(r).name
                if rp.is_file():
                    uploaded_refs.append(upload_image_to_comfy(self.comfy_base, rp))

            gen_scale = 0.78 if upscale != "none" else 0.90
            any_continued = False
            for idx, seg in enumerate(segs):
                seg_prompt = str(seg.get("prompt") or "").strip()
                seg_sec = float(seg.get("seconds") or 10.0)
                cont = bool(seg.get("continue_from_prev")) and idx > 0 and bool(prev_last_frame_comfy)
                use_refs = uploaded_refs if (not cont and seg.get("use_ref", bool(uploaded_refs))) else []
                first_img = ""

                if cont:
                    any_continued = True
                    first_img = prev_last_frame_comfy
                    if "<Picture 1>" not in seg_prompt:
                        seg_prompt = I2VA_ANCHOR_PREFIX + seg_prompt
                elif idx == 0 and uploaded_start:
                    first_img = uploaded_start
                    if "<Picture 1>" not in seg_prompt:
                        seg_prompt = I2VA_ANCHOR_PREFIX + seg_prompt

                self._update_job(
                    jid,
                    progress=round(idx / max(1, len(segs)) * gen_scale, 3),
                    step_detail=f"提交第 {idx + 1}/{len(segs)} 段（{seg_sec:.0f}s，{'无缝续写' if cont else ('参考图一致' if use_refs else '首段生成')}）",
                )
                graph, _ = build_h3_graph(
                    prompt=seg_prompt,
                    seconds=seg_sec,
                    aspect=job["aspect"],
                    megapixels=job["megapixels"],
                    seed=int(job["seed"]) + idx * 101,
                    turbo=job["turbo"],
                    models=models,
                    filename_prefix=f"studio/{jid}_seg{idx + 1}",
                    first_frame_name=first_img,
                    ref_image_names=use_refs,
                )
                raw_clip = self._submit_and_wait_comfy(graph, jid, idx, len(segs), gen_scale)
                local_clip = job_dir / f"seg_{idx + 1:02d}.mp4"
                shutil.copy2(raw_clip, local_clip)
                rendered_clips.append(local_clip)

                if idx + 1 < len(segs) and bool(segs[idx + 1].get("continue_from_prev")):
                    self._update_job(jid, step_detail=f"抽取第 {idx + 1} 段无损尾帧用于续写...")
                    last_png = extract_last_frame(local_clip, job_dir / f"seg_{idx + 1:02d}_last.png")
                    prev_last_frame_comfy = upload_image_to_comfy(self.comfy_base, last_png)
                else:
                    prev_last_frame_comfy = ""

                self._update_job(
                    jid,
                    clips=[{"index": i + 1, "file": f"{jid}/{c.name}", **probe_media(c)} for i, c in enumerate(rendered_clips)],
                )

            self._update_job(jid, progress=gen_scale + 0.04, step_detail="FFmpeg 帧级拼接与音频响度均衡...")
            base_name = f"{jid}_{safe_slug}.mp4"
            base_path = STUDIO_OUT_DIR / base_name
            stitch_clips_ffmpeg(
                rendered_clips,
                base_path,
                trim_boundary_frame=any_continued,
                audio_crossfade_s=0.14 if any_continued else 0.04,
            )

            final_name = base_name
            final_path = base_path
            if upscale != "none":
                self._update_job(jid, progress=0.86, step_detail=f"释放 ComfyUI 显存并运行云端超分（{upscale}）...")
                up_name = f"{jid}_{safe_slug}_{upscale}.mp4"
                up_path = STUDIO_OUT_DIR / up_name
                run_cloud_upscale(
                    input_mp4=base_path,
                    output_mp4=up_path,
                    upscale_mode=upscale,
                    comfy_base=self.comfy_base,
                    vram_mib=int(self.gpu_info.get("vram_mib") or 0),
                    seed=int(job.get("seed") or 42),
                )
                final_name = up_name
                final_path = up_path

            meta = probe_media(final_path)
            elapsed = round(time.time() - t0, 1)
            self._update_job(
                jid,
                status="done",
                progress=1.0,
                step_detail=f"完成（{meta.get('duration_s', 0)}s，{meta.get('width', 0)}x{meta.get('height', 0)}，耗时 {elapsed}s）",
                finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                elapsed_s=elapsed,
                output_file=final_name,
                base_768p_file=base_name if upscale != "none" else "",
                output_meta=meta,
            )
        except Exception as exc:
            self._update_job(
                jid,
                status="error",
                step_detail=f"失败：{str(exc)[:220]}",
                error=str(exc),
                finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                elapsed_s=round(time.time() - t0, 1),
            )
        finally:
            self.active_job_id = None

    def _worker_loop(self) -> None:
        while not _stop_event.is_set():
            try:
                jid = self.q.get(timeout=2.0)
            except queue.Empty:
                continue
            self._run_job(jid)
            self.q.task_done()

    def health_payload(self) -> dict:
        gpu = detect_gpu()
        comfy_q = http_json(f"{self.comfy_base}/queue", timeout=3.0) or {}
        models = self._resolve_live_models()
        with self.lock:
            queued = sum(1 for j in self.jobs if j["status"] == "queued")
            running = sum(1 for j in self.jobs if j["status"] == "running")
            done = sum(1 for j in self.jobs if j["status"] == "done")
        return {
            "ok": True,
            "version": "0.3.1",
            "gpu": gpu,
            "preset": PRESET,
            "upscaler_preset": UPSCALER,
            "storage": self.storage_note,
            "comfy_port": self.comfy_port,
            "studio_port": STUDIO_PORT,
            "models": models,
            "comfy_running": len(comfy_q.get("queue_running", [])),
            "comfy_pending": len(comfy_q.get("queue_pending", [])),
            "jobs": {"queued": queued, "running": running, "done": done, "total": len(self.jobs)},
            "quality_profiles": QUALITY_PROFILES,
            "upscale_modes": UPSCALE_MODES,
        }


STUDIO_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MiniMax H3 30秒+2K/4K批量视频工坊</title>
<style>
  :root {
    --bg: #0b0e14; --surface: #131823; --surface-2: #192030; --border: #252f44;
    --text: #eef2f8; --muted: #93a1b8; --accent: #3b82f6; --accent-hover: #2563eb;
    --ok: #22c55e; --warn: #f59e0b; --err: #ef4444; --radius: 10px;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  header { position: sticky; top: 0; z-index: 20; background: rgba(11,14,20,0.92); backdrop-filter: blur(10px); border-bottom: 1px solid var(--border); padding: 14px 24px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
  .brand { font-size: 16px; font-weight: 650; letter-spacing: -0.01em; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .pill { font-size: 12px; padding: 3px 9px; border-radius: 999px; background: var(--surface-2); border: 1px solid var(--border); color: var(--muted); font-variant-numeric: tabular-nums; }
  .pill.ok { color: #86efac; border-color: rgba(34,197,94,0.35); background: rgba(34,197,94,0.1); }
  .pill.warn { color: #fcd34d; border-color: rgba(245,158,11,0.35); background: rgba(245,158,11,0.1); }
  .status-strip { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  main { max-width: 1180px; margin: 0 auto; padding: 20px 24px 64px; }
  nav.tabs { display: flex; gap: 6px; border-bottom: 1px solid var(--border); margin-bottom: 20px; }
  nav.tabs button { min-height: 44px; padding: 0 16px; background: transparent; border: none; border-bottom: 2px solid transparent; color: var(--muted); font-size: 14px; font-weight: 500; cursor: pointer; }
  nav.tabs button.active { color: var(--text); border-bottom-color: var(--accent); }
  section.panel { display: none; }
  section.panel.active { display: block; }
  .grid-2 { display: grid; grid-template-columns: 1.35fr 0.95fr; gap: 18px; }
  @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 18px; }
  .card h2 { margin: 0 0 12px; font-size: 15px; font-weight: 600; }
  .field { margin-bottom: 14px; }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 6px; font-weight: 500; }
  input[type=text], input[type=number], select, textarea { width: 100%; background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; color: var(--text); padding: 10px 12px; font-size: 14px; font-family: inherit; }
  input[type=file] { width: 100%; color: var(--muted); font-size: 13px; }
  input[type=file]::file-selector-button { background: var(--surface-2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 12px; margin-right: 10px; cursor: pointer; font-size: 13px; }
  input[type=file]::file-selector-button:hover { border-color: var(--accent); }
  textarea { min-height: 88px; resize: vertical; }
  .row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .row-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
  .btn { min-height: 44px; padding: 0 16px; border-radius: 8px; border: 1px solid var(--border); background: var(--surface-2); color: var(--text); font-size: 13px; font-weight: 550; cursor: pointer; display: inline-flex; align-items: center; justify-content: center; gap: 8px; text-decoration: none; }
  .btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .btn.primary:hover { background: var(--accent-hover); }
  .btn.sm { min-height: 36px; padding: 0 12px; font-size: 12px; }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .hint { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .job-item { background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; margin-bottom: 10px; }
  .job-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }
  .bar { height: 6px; background: #0f131c; border-radius: 99px; overflow: hidden; margin: 8px 0; }
  .bar > div { height: 100%; background: var(--accent); transition: width 0.3s ease; }
  .gallery-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 16px; }
  video { width: 100%; border-radius: 8px; background: #000; max-height: 360px; }
  pre.code { background: #090c11; border: 1px solid var(--border); border-radius: 8px; padding: 12px; overflow-x: auto; font-size: 12px; color: #cbd5e1; }
  .msg { padding: 10px 12px; border-radius: 8px; font-size: 13px; margin-bottom: 12px; display: none; }
  .msg.show { display: block; }
  .msg.ok { background: rgba(34,197,94,0.12); border: 1px solid rgba(34,197,94,0.35); color: #86efac; }
  .msg.err { background: rgba(239,68,68,0.12); border: 1px solid rgba(239,68,68,0.35); color: #fca5a5; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>MiniMax H3 30秒+2K/4K批量视频工坊</span>
    <span class="pill ok" id="gpu-pill">连接中...</span>
    <span class="pill" id="vram-pill">VRAM --</span>
    <span class="pill" id="vsr-pill">VSR --</span>
    <span class="pill" id="queue-pill">队列 0</span>
  </div>
  <div class="status-strip">
    <a class="btn" id="comfy-link" href="#" target="_blank" rel="noopener">打开 ComfyUI 原生节点</a>
  </div>
</header>

<main>
  <nav class="tabs" role="tablist">
    <button data-tab="create" class="active">30秒生成与超分</button>
    <button data-tab="batch">多视频批量队列</button>
    <button data-tab="gallery">成片库与2K/4K超分</button>
    <button data-tab="system">硬件与模型状态</button>
  </nav>

  <div id="toast" class="msg"></div>

  <section id="tab-create" class="panel active">
    <div class="grid-2">
      <div class="card">
        <h2>单条视频配置（云端 GPU 生成 + 可选 2K/4K 超分）</h2>
        <div class="row-2">
          <div class="field">
            <label for="title">成片名称</label>
            <input id="title" type="text" value="minimax_h3_30s" />
          </div>
          <div class="field">
            <label for="mode">时长与拼接模式</label>
            <select id="mode">
              <option value="seamless_30s_2x15">30秒 无缝续写（2×15s）</option>
              <option value="seamless_30s_3x10">30秒 无缝续写（3×10s）</option>
              <option value="single">单段原生直出（5-15s）</option>
            </select>
          </div>
        </div>
        <div class="row">
          <div class="field">
            <label for="aspect">画面比例</label>
            <select id="aspect">
              <option value="9:16">9:16 竖屏</option>
              <option value="16:9" selected>16:9 横屏</option>
              <option value="1:1">1:1 方形</option>
            </select>
          </div>
          <div class="field">
            <label for="quality">速度与画质档</label>
            <select id="quality">
              <option value="balanced-8step-768p" selected>8步 768p（生产均衡）</option>
              <option value="fast-4step-768p">4步 768p（极速批量）</option>
              <option value="hero-20step-768p">20步 768p（最高画质）</option>
              <option value="preview-8step-480p">8步 480p（快速样片）</option>
            </select>
          </div>
          <div class="field">
            <label for="seed">随机种子</label>
            <input id="seed" type="number" value="42" />
          </div>
        </div>
        <div class="field">
          <label for="upscale">云端 2K/4K 自动超分（同机 GPU 完成，也可先出 768p 挑中后再在成片库一键超分）</label>
          <select id="upscale">
            <option value="none" selected>关闭（先出原生 768p 验片，省算力）</option>
            <option value="flashvsr_2k">FlashVSR 2K（单步抗闪烁，+1–2分钟）</option>
            <option value="flashvsr_4k">FlashVSR 4K（超清，+3–5分钟）</option>
            <option value="seedvr2_2k">SeedVR2 2K（DiT 写实细节重构，+3–6分钟）</option>
            <option value="seedvr2_4k">SeedVR2 4K（DiT 旗舰 4K，+10–20分钟）</option>
          </select>
        </div>
        <div class="field" id="single-sec-wrap" style="display:none">
          <label for="seconds">单段时长（秒，原生上限 15s）</label>
          <select id="seconds">
            <option value="5">5 秒（124 帧）</option>
            <option value="10" selected>10 秒（243 帧）</option>
            <option value="15">15 秒（362 帧，原生最长）</option>
          </select>
        </div>
        <div class="field">
          <label for="prompt">第 1 段提示词（建议写清镜头、动作与环境音/配乐）</label>
          <textarea id="prompt" placeholder="integrated_multimodal_description: [Shot 1] ...&#10;overall_soundscape: ...&#10;non_diegetic_music: ..."></textarea>
        </div>
        <div class="field" id="p2-wrap">
          <label for="prompt2">第 2 段续写提示词（留空则自动延续第 1 段；系统自动注入尾帧锁定指令）</label>
          <textarea id="prompt2" placeholder="可选：描述 15s-30s 的镜头推进、动作变化与音乐高潮"></textarea>
        </div>
        <div class="field" id="p3-wrap" style="display:none">
          <label for="prompt3">第 3 段续写提示词（3×10s 模式用，留空自动延续）</label>
          <textarea id="prompt3" placeholder="可选：描述 20s-30s 收尾动作与镜头定格"></textarea>
        </div>
        <div class="row-2">
          <div class="field">
            <label for="start-img">可选首帧参考图（图生视频）</label>
            <input id="start-img" type="file" accept="image/*" />
            <div class="hint" id="start-img-note">未上传（默认文生视频）</div>
          </div>
          <div class="field">
            <label for="ref-imgs">可选主体参考图（需 storyboard 预设）</label>
            <input id="ref-imgs" type="file" accept="image/*" multiple />
            <div class="hint" id="ref-imgs-note">未上传</div>
          </div>
        </div>
        <button class="btn primary" id="submit-single">加入云端生成队列</button>
      </div>

      <div class="card">
        <h2>实时渲染队列</h2>
        <div id="live-queue">加载中...</div>
      </div>
    </div>
  </section>

  <section id="tab-batch" class="panel">
    <div class="card">
      <h2>多视频批量投递（同一热机 GPU 连续出片，支持每条独立指定 upscale）</h2>
      <div class="hint" style="margin-bottom:10px">在任意 job 中加上 <code>"upscale": "flashvsr_2k"</code>（或 <code>flashvsr_4k</code> / <code>seedvr2_2k</code>）即可生成后自动云端超分。</div>
      <div class="field">
        <textarea id="batch-json" style="min-height:280px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;"></textarea>
      </div>
      <div style="display:flex;gap:10px;flex-wrap:wrap;">
        <button class="btn primary" id="submit-batch">提交整批队列</button>
        <button class="btn" id="load-sample-seamless">载入 2×30秒+2K批量示例</button>
        <button class="btn" id="load-sample-storyboard">载入 30秒四镜头故事板示例</button>
      </div>
    </div>
  </section>

  <section id="tab-gallery" class="panel">
    <div class="gallery-grid" id="gallery-grid">暂无已完成成片</div>
  </section>

  <section id="tab-system" class="panel">
    <div class="card">
      <h2>云端运行时、模型与超分引擎状态</h2>
      <pre class="code" id="sys-json">加载中...</pre>
    </div>
  </section>
</main>

<script>
let uploadedStart = "";
let uploadedRefs = [];

function showToast(text, ok=true) {
  const el = document.getElementById("toast");
  el.textContent = text;
  el.className = "msg show " + (ok ? "ok" : "err");
  setTimeout(() => el.classList.remove("show"), 5000);
}

function setTab(tab) {
  document.querySelectorAll("nav.tabs button").forEach(b => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll("section.panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + tab));
  if (location.hash !== "#" + tab) history.replaceState(null, "", "#" + tab);
}

document.querySelectorAll("nav.tabs button").forEach(btn => btn.addEventListener("click", () => setTab(btn.dataset.tab)));
window.addEventListener("hashchange", () => setTab((location.hash || "#create").slice(1)));
setTab((location.hash || "#create").slice(1));

document.getElementById("mode").addEventListener("change", (e) => {
  const m = e.target.value;
  document.getElementById("single-sec-wrap").style.display = m === "single" ? "block" : "none";
  document.getElementById("p2-wrap").style.display = m === "single" ? "none" : "block";
  document.getElementById("p3-wrap").style.display = m === "seamless_30s_3x10" ? "block" : "none";
});

async function uploadFile(file) {
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  const res = await fetch("/api/upload", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({filename: file.name, data_b64: btoa(bin)})
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "upload failed");
  return data.filename;
}

document.getElementById("start-img").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) { uploadedStart = ""; return; }
  try {
    uploadedStart = await uploadFile(f);
    document.getElementById("start-img-note").textContent = "已上传：" + uploadedStart;
  } catch (err) { showToast("上传首帧失败：" + err.message, false); }
});

document.getElementById("ref-imgs").addEventListener("change", async (e) => {
  uploadedRefs = [];
  for (const f of Array.from(e.target.files).slice(0, 3)) {
    try { uploadedRefs.push(await uploadFile(f)); } catch (err) { showToast("上传参考图失败：" + err.message, false); }
  }
  document.getElementById("ref-imgs-note").textContent = uploadedRefs.length ? "已上传：" + uploadedRefs.join(", ") : "未上传";
});

document.getElementById("submit-single").addEventListener("click", async () => {
  const payload = {
    title: document.getElementById("title").value,
    mode: document.getElementById("mode").value,
    aspect: document.getElementById("aspect").value,
    quality: document.getElementById("quality").value,
    upscale: document.getElementById("upscale").value,
    seed: Number(document.getElementById("seed").value || 42),
    seconds: Number(document.getElementById("seconds").value || 10),
    prompt: document.getElementById("prompt").value,
    prompt_2: document.getElementById("prompt2").value,
    prompt_3: document.getElementById("prompt3").value,
    start_image: uploadedStart,
    ref_images: uploadedRefs,
  };
  const res = await fetch("/api/jobs", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
  const data = await res.json();
  if (!res.ok) { showToast("提交失败：" + (data.error || res.status), false); return; }
  showToast("已加入云端队列：" + data.id);
  refreshAll();
});

async function triggerUpscale(sourceFile, title, upscaleMode) {
  const res = await fetch("/api/upscale", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({source_file: sourceFile, title: title, upscale: upscaleMode})
  });
  const data = await res.json();
  if (!res.ok) { showToast("超分排队失败：" + (data.error || res.status), false); return; }
  showToast("已加入云端超分队列（" + upscaleMode + "）：" + data.id);
  setTab("create");
  refreshAll();
}

const SAMPLE_SEAMLESS = {
  jobs: [
    {
      title: "white_cat_dance_30s_2k",
      mode: "seamless_30s_2x15",
      aspect: "9:16",
      quality: "fast-4step-768p",
      upscale: "flashvsr_2k",
      seed: 108,
      prompt: "integrated_multimodal_description: [Shot 1] In a sunlit minimalist wooden living room, a fluffy white Scottish Fold cat stands on hind paws dancing rhythmically to upbeat funk music.\\noverall_soundscape: Soft paw taps on hardwood floor.\\nnon_diegetic_music: Upbeat groovy funk guitar at 112 BPM.",
      prompt_2: "integrated_multimodal_description: [Shot 1] Continuing seamlessly from the exact room and white cat, the fluffy white cat spins gracefully and finishes with a cheerful hop toward the camera.\\noverall_soundscape: Playful soft paw taps.\\nnon_diegetic_music: Bright upbeat brass finish at 112 BPM."
    }
  ]
};

const SAMPLE_STORYBOARD = {
  jobs: [
    {
      title: "product_launch_storyboard_30s",
      mode: "storyboard_30s",
      aspect: "9:16",
      quality: "fast-4step-768p",
      upscale: "flashvsr_2k",
      seed: 512,
      segments: [
        {seconds: 5, continue_from_prev: false, prompt: "Hook shot: Dynamic close-up macro reveal of a frosted glass serum bottle rising through crystal water ripples under crisp morning studio light."},
        {seconds: 10, continue_from_prev: false, prompt: "Body shot 1: Smooth slow-motion dropper dispensing a luminous clear droplet onto a glowing stone pedestal."},
        {seconds: 10, continue_from_prev: false, prompt: "Body shot 2: Sunlit minimalist vanity table, hand gently picking up the frosted bottle."},
        {seconds: 5, continue_from_prev: false, prompt: "CTA hero shot: Clean centered composition of the frosted glass bottle resting beside fresh eucalyptus leaf."}
      ]
    }
  ]
};

document.getElementById("batch-json").value = JSON.stringify(SAMPLE_SEAMLESS, null, 2);
document.getElementById("load-sample-seamless").addEventListener("click", () => { document.getElementById("batch-json").value = JSON.stringify(SAMPLE_SEAMLESS, null, 2); });
document.getElementById("load-sample-storyboard").addEventListener("click", () => { document.getElementById("batch-json").value = JSON.stringify(SAMPLE_STORYBOARD, null, 2); });

document.getElementById("submit-batch").addEventListener("click", async () => {
  try {
    const parsed = JSON.parse(document.getElementById("batch-json").value);
    const res = await fetch("/api/batch", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(parsed)});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.status);
    showToast("批量提交成功，共加入 " + data.queued + " 条视频任务");
    setTab("create");
    refreshAll();
  } catch (err) { showToast("批量提交失败：" + err.message, false); }
});

function statusPill(st) {
  if (st === "done") return '<span class="pill ok">已完成</span>';
  if (st === "running") return '<span class="pill warn">处理中</span>';
  if (st === "error") return '<span class="pill" style="color:#fca5a5;border-color:#ef4444">失败</span>';
  return '<span class="pill">排队中</span>';
}

async function refreshAll() {
  try {
    const [hRes, jRes] = await Promise.all([fetch("/api/health"), fetch("/api/jobs")]);
    const h = await hRes.json();
    const jobs = await jRes.json();
    document.getElementById("gpu-pill").textContent = h.gpu.name || "GPU";
    document.getElementById("vram-pill").textContent = `VRAM ${h.gpu.vram_used_mib || 0}/${h.gpu.vram_mib || 0} MiB`;
    const vsrFlags = [h.models.flashvsr_installed ? "FlashVSR" : "", h.models.seedvr2_installed ? "SeedVR2" : ""].filter(Boolean);
    document.getElementById("vsr-pill").textContent = "超分 " + (vsrFlags.length ? vsrFlags.join("+") : "按需加载");
    document.getElementById("queue-pill").textContent = `进行 ${h.jobs.running} · 排队 ${h.jobs.queued} · 完成 ${h.jobs.done}`;
    document.getElementById("comfy-link").href = `${location.protocol}//${location.hostname}:${h.comfy_port}/`;
    document.getElementById("sys-json").textContent = JSON.stringify(h, null, 2);

    const qEl = document.getElementById("live-queue");
    if (!jobs.length) {
      qEl.innerHTML = '<div class="hint">当前无任务，左侧填写提示词即可开始生成。</div>';
    } else {
      qEl.innerHTML = jobs.slice(0, 14).map(j => `
        <div class="job-item">
          <div class="job-top">
            <strong>${j.title}</strong>
            ${statusPill(j.status)}
          </div>
          <div class="hint">${j.mode} · ${j.aspect} · ${j.quality}${j.upscale && j.upscale !== "none" ? " · " + j.upscale : ""} · ${j.step_detail}</div>
          <div class="bar"><div style="width:${Math.round((j.progress || 0)*100)}%"></div></div>
          ${j.output_file ? `<div style="margin-top:8px;display:flex;gap:8px;flex-wrap:wrap;"><a class="btn sm" href="/media/${encodeURIComponent(j.output_file)}" download>下载 MP4 (${j.output_meta?.width || 0}x${j.output_meta?.height || 0})</a></div>` : ""}
        </div>
      `).join("");
    }

    const doneJobs = jobs.filter(j => j.status === "done" && j.output_file);
    const gEl = document.getElementById("gallery-grid");
    if (!doneJobs.length) {
      gEl.innerHTML = '<div class="hint">尚无已完成成片。</div>';
    } else {
      gEl.innerHTML = doneJobs.map(j => {
        const w = j.output_meta?.width || 0;
        const hpx = j.output_meta?.height || 0;
        const canUp = Math.min(w, hpx) < 1300;
        const safeFile = j.output_file.replace(/'/g, "\\'");
        const safeTitle = j.title.replace(/'/g, "\\'");
        return `
        <div class="card">
          <video controls preload="metadata" src="/media/${encodeURIComponent(j.output_file)}"></video>
          <div style="margin-top:10px;display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <strong>${j.title}</strong>
            <span class="pill ok">${j.output_meta?.duration_s || 0}s · ${w}x${hpx}</span>
          </div>
          <div class="hint">${j.output_meta?.size_mb || 0} MB · 耗时 ${j.elapsed_s || 0}s · ${j.finished_at || ""}</div>
          <div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap;">
            <a class="btn primary sm" href="/media/${encodeURIComponent(j.output_file)}" download>下载 MP4</a>
            ${canUp ? `
              <button class="btn sm" onclick="triggerUpscale('${safeFile}','${safeTitle}','flashvsr_2k')">云端升 2K (FlashVSR)</button>
              <button class="btn sm" onclick="triggerUpscale('${safeFile}','${safeTitle}','flashvsr_4k')">云端升 4K (FlashVSR)</button>
              <button class="btn sm" onclick="triggerUpscale('${safeFile}','${safeTitle}','seedvr2_2k')">云端升 2K (SeedVR2)</button>
            ` : ""}
          </div>
        </div>`;
      }).join("");
    }
  } catch (e) { /* keep polling */ }
}

refreshAll();
setInterval(refreshAll, 5000);
</script>
</body>
</html>
"""


def start_studio_server(manager: StudioManager, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args) -> None:
            pass

        def _send_json(self, data: object, status: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length > 25 * 1024 * 1024:
                raise ValueError("Payload too large (>25MB)")
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                raw = STUDIO_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/health":
                self._send_json(manager.health_payload())
                return
            if path == "/api/jobs":
                with manager.lock:
                    self._send_json(list(manager.jobs))
                return
            if path.startswith("/api/jobs/"):
                jid = path[len("/api/jobs/"):].strip("/")
                job = manager.get_job(jid)
                if not job:
                    self._send_json({"error": "not found"}, 404)
                else:
                    self._send_json(job)
                return
            if path.startswith("/media/"):
                rel = urllib.parse.unquote(path[len("/media/"):]).lstrip("/")
                target = (STUDIO_OUT_DIR / rel).resolve()
                if not str(target).startswith(str(STUDIO_OUT_DIR.resolve())) or not target.is_file():
                    self._send_json({"error": "file not found"}, 404)
                    return
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                size = target.stat().st_size
                range_hdr = self.headers.get("Range")
                if range_hdr and range_hdr.startswith("bytes="):
                    rspec = range_hdr[6:].split(",")[0].split("-")
                    start = int(rspec[0]) if rspec[0] else 0
                    end = int(rspec[1]) if len(rspec) > 1 and rspec[1] else size - 1
                    end = min(end, size - 1)
                    length = max(0, end - start + 1)
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    with target.open("rb") as fh:
                        fh.seek(start)
                        rem = length
                        while rem > 0:
                            chunk = fh.read(min(262144, rem))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            rem -= len(chunk)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(size))
                self.end_headers()
                with target.open("rb") as fh:
                    shutil.copyfileobj(fh, self.wfile, 262144)
                return
            self._send_json({"error": "unknown endpoint"}, 404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/api/jobs":
                    job = manager.enqueue_job(body)
                    self._send_json(job, 201)
                    return
                if parsed.path == "/api/upscale":
                    body = dict(body or {})
                    body["mode"] = "upscale_only"
                    job = manager.enqueue_job(body)
                    self._send_json(job, 201)
                    return
                if parsed.path == "/api/batch":
                    items = body.get("jobs") if isinstance(body, dict) else body
                    if not isinstance(items, list) or not items:
                        self._send_json({"error": "jobs list required"}, 400)
                        return
                    created = [manager.enqueue_job(it) for it in items]
                    self._send_json({"ok": True, "queued": len(created), "jobs": created}, 201)
                    return
                if parsed.path == "/api/upload":
                    fname = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(str(body.get("filename") or "image.png")).name)
                    raw = base64.b64decode(str(body.get("data_b64") or ""))
                    saved_name = f"{int(time.time())}_{uuid.uuid4().hex[:6]}_{fname}"
                    (STUDIO_UPLOAD_DIR / saved_name).write_bytes(raw)
                    self._send_json({"ok": True, "filename": saved_name}, 201)
                    return
                self._send_json({"error": "unknown endpoint"}, 404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)

    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _handle_sigterm(signum, frame) -> None:
    _stop_event.set()
    if _http_server:
        try:
            _http_server.shutdown()
        except Exception:
            pass
    if _child_proc and _child_proc.poll() is None:
        try:
            os.killpg(_child_proc.pid, signal.SIGTERM)
        except Exception:
            _child_proc.terminate()
    sys.exit(0)


def main() -> None:
    global _child_proc, _http_server
    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    if 8080 in (PORT, STUDIO_PORT) or PORT == STUDIO_PORT:
        write_status("failed", "detect", "Invalid port configuration (8080 reserved or duplicate ports)", message="Port 8080 is reserved and studio_port must differ from port")
        sys.exit(1)

    setup_done = threading.Event()

    def _setup_hb() -> None:
        while not setup_done.is_set() and not _stop_event.is_set():
            touch_heartbeat()
            time.sleep(25)

    threading.Thread(target=_setup_hb, daemon=True).start()

    try:
        write_status("running", "detect", "Inspecting Colab GPU, CUDA runtime and Drive mount", progress=0.05)
        gpu = detect_gpu()
        storage_root, storage_note = resolve_storage_root()
        write_status(
            "running",
            "detect",
            f"GPU: {gpu['name']} ({gpu['vram_mib']} MiB, CUDA {gpu['cuda_version']}) | Storage: {storage_note}",
            progress=0.12,
        )

        write_status("running", "install", f"Installing aria2, ffmpeg, ComfyUI & VSR ({UPSCALER})", progress=0.18)
        if not shutil.which("aria2c") or not shutil.which("ffmpeg"):
            run_cmd(["apt-get", "update", "-qq"], check=False)
            run_cmd(["apt-get", "install", "-y", "-qq", "aria2", "ffmpeg"], check=False)

        if not (COMFY_DIR / "main.py").is_file():
            run_cmd(["git", "clone", "--depth", "1", "--branch", COMFYUI_RELEASE_TAG, "https://github.com/Comfy-Org/ComfyUI.git", str(COMFY_DIR)])

        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(COMFY_DIR / "requirements.txt"), "huggingface_hub", "hf_transfer"])

        if UPSCALER in ("flashvsr-v1.1", "flashvsr+seedvr2"):
            if not FLASHVSR_DIR.is_dir():
                FLASHVSR_DIR.parent.mkdir(parents=True, exist_ok=True)
                run_cmd(["git", "clone", "https://github.com/lihaoyun6/ComfyUI-FlashVSR_Ultra_Fast.git", str(FLASHVSR_DIR)], check=False)
                run_cmd(["git", "checkout", FLASHVSR_COMMIT], cwd=FLASHVSR_DIR, check=False)
        if UPSCALER in ("seedvr2-3b", "flashvsr+seedvr2"):
            ensure_seedvr2_installed()

        if INSTALL_EXTRA_NODES:
            cn_dir = COMFY_DIR / "custom_nodes"
            cn_dir.mkdir(parents=True, exist_ok=True)
            for repo_url, folder, ref, is_tag in EXTRA_NODE_REPOS:
                target = cn_dir / folder
                if not target.is_dir():
                    if is_tag:
                        run_cmd(["git", "clone", "--depth", "1", "--branch", ref, repo_url, str(target)], check=False)
                    else:
                        res = run_cmd(["git", "clone", repo_url, str(target)], check=False)
                        if res.returncode == 0:
                            run_cmd(["git", "checkout", ref], cwd=target, check=False)
                    req = target / "requirements.txt"
                    if req.is_file():
                        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)], check=False)

        if storage_root is not None:
            link_persistent_dir(COMFY_DIR / "models", storage_root / "models")
            link_persistent_dir(COMFY_DIR / "output", storage_root / "output")
            link_persistent_dir(STUDIO_OUT_DIR, storage_root / "studio_outputs")
        else:
            STUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)

        downloads, model_meta = plan_downloads(PRESET, QUANT, gpu, upscaler=UPSCALER)
        write_status("running", "download", f"Preparing {len(downloads)} checkpoint files ({PRESET} + {UPSCALER})", progress=0.32)
        for idx, (repo_id, hf_path, rel_dest) in enumerate(downloads, 1):
            frac = 0.32 + 0.48 * (idx - 1) / max(1, len(downloads))
            write_status("running", "download", f"[{idx}/{len(downloads)}] {Path(hf_path).name}", progress=frac)
            hf_download_file(repo_id, hf_path, COMFY_DIR / rel_dest)
            touch_heartbeat()

        install_workflows()

        write_status("running", "server", f"Starting ComfyUI (:{PORT}) and Batch Studio UI (:{STUDIO_PORT})", progress=0.84)
        env = {k: v for k, v in os.environ.items() if not k.startswith("PLUGIN_")}
        ld = env.get("LD_LIBRARY_PATH", "")
        if NVIDIA_LIB not in ld:
            env["LD_LIBRARY_PATH"] = f"{NVIDIA_LIB}:{ld}" if ld else NVIDIA_LIB
        env["PYTHONUNBUFFERED"] = "1"

        SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
        log_fh = SERVER_LOG.open("a", encoding="utf-8")
        comfy_cmd = [sys.executable, "-u", "main.py", "--listen", "0.0.0.0", "--port", str(PORT), "--preview-method", "auto"]
        if 0 < int(gpu.get("vram_mib") or 0) <= 26000:
            comfy_cmd.append("--cache-none")
        _child_proc = subprocess.Popen(
            comfy_cmd,
            cwd=str(COMFY_DIR),
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        write_status("running", "warmup", "Waiting for ComfyUI /system_stats and Batch Studio UI", progress=0.91)
        base_url = f"http://127.0.0.1:{PORT}"
        deadline = time.time() + 180
        stats = None
        while time.time() < deadline:
            if _child_proc.poll() is not None:
                tail = SERVER_LOG.read_text(encoding="utf-8", errors="ignore")[-1200:]
                raise RuntimeError(f"ComfyUI exited early (rc={_child_proc.returncode}): {tail}")
            stats = http_json(f"{base_url}/system_stats", timeout=3.0)
            if stats:
                break
            time.sleep(2)
        if not stats:
            raise RuntimeError("ComfyUI did not respond to /system_stats within 180s")

        h3_node_ok = False
        r2v_node_ok = False
        if PRESET.startswith("minimax-h3"):
            obj = http_json(f"{base_url}/object_info/MiniMaxH3ImageToVideo", timeout=5.0)
            h3_node_ok = bool(obj and "MiniMaxH3ImageToVideo" in obj)
            robj = http_json(f"{base_url}/object_info/MiniMaxH3ReferenceToVideo", timeout=5.0)
            r2v_node_ok = bool(robj and "MiniMaxH3ReferenceToVideo" in robj)

        manager = StudioManager(PORT, model_meta, gpu, storage_note)
        _http_server = start_studio_server(manager, STUDIO_PORT)
        studio_ok = bool(http_json(f"http://127.0.0.1:{STUDIO_PORT}/api/health", timeout=5.0))
        if not studio_ok:
            raise RuntimeError(f"Batch Studio UI failed health check on :{STUDIO_PORT}")

        outputs = {
            "version": "0.3.1",
            "gpu": gpu["name"],
            "vram_mib": gpu["vram_mib"],
            "cuda": gpu["cuda_version"],
            "storage": storage_note,
            "preset": PRESET,
            "upscaler": UPSCALER,
            "port": PORT,
            "studio_port": STUDIO_PORT,
            "minimax_h3_node_ready": h3_node_ok,
            "minimax_h3_r2v_ready": r2v_node_ok,
            "studio_ui_ready": studio_ok,
            **model_meta,
        }
        setup_done.set()
        write_status("ready", "warmup", f"Studio UI :{STUDIO_PORT} (VSR={UPSCALER}) & ComfyUI :{PORT} ready ({gpu['name']})", progress=1.0, outputs=outputs)

        while not _stop_event.is_set():
            if _child_proc.poll() is not None:
                write_status("failed", "server", "ComfyUI process exited unexpectedly", message=f"exit code {_child_proc.returncode}")
                sys.exit(1)
            q = http_json(f"{base_url}/queue", timeout=3.0)
            if (q and (q.get("queue_running") or q.get("queue_pending"))) or manager.active_job_id is not None:
                touch_heartbeat()
            time.sleep(15)

    except Exception as exc:
        setup_done.set()
        write_status("failed", "error", str(exc), message=str(exc))
        if _child_proc and _child_proc.poll() is None:
            try:
                os.killpg(_child_proc.pid, signal.SIGTERM)
            except Exception:
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
