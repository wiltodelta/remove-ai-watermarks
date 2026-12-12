"""CUDA and MPS 3D Wan 2.1 video diffusion profiles for SynthID and Seedance.

Uses pinned Apache-2.0 ``Wan-AI/Wan2.1-T2V-1.3B-Diffusers`` video-to-video
regeneration with symmetric 16-pixel reflection padding, tail-frame causal 3D
alignment, source PTS preservation, and stream-copied audio. Visible overlays
must be handled separately before this pixel stage. No runtime detector verdict
is produced.
"""

from __future__ import annotations

# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false, reportAttributeAccessIssue=false
import logging
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from PIL import Image

from remove_ai_watermarks._internal.constants import VIDEO_PROFILE_ALIASES, WAN_SUPPORTED_EXTENSIONS
from remove_ai_watermarks._internal.two_stage_pipeline import (
    _load_prompt_payload,
    _prompt_cache_path,
    _store_prompt_payload,
)
from remove_ai_watermarks._internal.utils import empty_accelerator_cache
from remove_ai_watermarks.optional_deps import module_available
from remove_ai_watermarks.video_encoding import (
    HIGH_BIT_DEPTH_PIXEL_FORMATS,
    atomic_video_output,
    probe_video_encode_profile,
)
from remove_ai_watermarks.video_seedance import (
    SeedanceQuality,
    _frames,
    _restore_texture,
    validate_experimental_mp4_source,
)
from remove_ai_watermarks.video_temporal import anchor_low_freq_color

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

    from remove_ai_watermarks._internal.constants import WanExperimentalProfile
    from remove_ai_watermarks.video_invisible import RegenerationMetrics

log = logging.getLogger(__name__)

WAN21_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
WAN21_MODEL_REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
WAN21_FLOW_SHIFT = 3.0
WAN21_INFERENCE_STEPS = 20
WAN21_GUIDANCE_SCALE = 1.0
WAN21_SYNTHID_STRENGTH = 0.20
WAN21_SEEDANCE_STRENGTH = 0.12
WAN21_SPATIAL_MULTIPLE = 16
WAN21_DEFAULT_CHUNK_FRAMES = 193
WAN21_COMPACT_CHUNK_FRAMES = 81
WAN21_MPS_CHUNK_FRAMES = 17
WAN21_DEFAULT_OVERLAP_FRAMES = 17
WAN21_MPS_OVERLAP_FRAMES = 5
WAN21_MPS_ATTN_CHUNK_SIZE = 1024
WAN21_MPS_VAE_TILE_SIZE = 256
WAN21_MPS_VAE_TILE_STRIDE = 192
WAN21_NATIVE_MAX_PIXELS = 1920 * 1080
WAN21_MIN_CUDA_VRAM_BYTES = 8 * 1024**3
WAN21_HIGH_VRAM_BYTES = 16 * 1024**3
WAN21_MIN_MPS_RAM_BYTES = 16 * 1024**3
WAN21_DEFAULT_PROMPT = "High fidelity natural video, sharp details, accurate motion, clean cinematic lighting."
WAN21_DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, compression artifacts, flicker, warped edges, text, logo, watermark"
)
_WAN21_PROMPT_OUTPUT_PARAMS = ("wan21_v2v_prompt_embeds_v1",)

_PROFILE_STRENGTHS: dict[str, float] = {
    "wan21-synthid": WAN21_SYNTHID_STRENGTH,
    "wan21-seedance": WAN21_SEEDANCE_STRENGTH,
}


def profile_strength(profile: WanExperimentalProfile) -> float:
    """Return the calibrated flow-matching denoising strength for a Wan 2.1 profile."""
    return _PROFILE_STRENGTHS[VIDEO_PROFILE_ALIASES.get(profile, profile)]


@dataclass(frozen=True)
class VideoWanRuntime:
    """Loaded Wan 2.1 video-to-video pipeline reusable across video runs."""

    model: str
    revision: str
    resolved_device: str
    pipe: Any
    prompt_embeds: Any = None


def is_available() -> bool:
    """Return whether the optional Wan 2.1 diffusion dependencies are installed."""
    return module_available(
        "torch",
        "diffusers",
        "transformers",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "ftfy",
    )


def resolve_wan_device(requested: str) -> str:
    """Resolve native Ampere-or-newer NVIDIA BF16 CUDA or Apple Silicon MPS for 3D Wan 2.1."""
    if requested not in {"auto", "cuda", "mps"}:
        raise ValueError("Wan 2.1 3D video diffusion requires device='auto', 'cuda', or 'mps'")
    import torch

    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Wan 2.1 3D video diffusion requested MPS, but Apple Silicon MPS is unavailable")
        return "mps"
    if getattr(torch.version, "hip", None):
        raise RuntimeError("Wan 2.1 3D video diffusion requires an NVIDIA CUDA GPU or Apple Silicon MPS")
    if torch.cuda.is_available():
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Wan 2.1 3D video diffusion requires a BF16-capable NVIDIA CUDA GPU (Ampere or newer)")
        return "cuda"
    if requested == "auto" and torch.backends.mps.is_available():
        return "mps"
    raise RuntimeError("Wan 2.1 3D video diffusion requires an NVIDIA CUDA GPU or Apple Silicon MPS")


def _wan_prompt_cache_path() -> Path:
    """Return the atomic disk cache path for the static Wan 2.1 default prompt embedding."""
    return _prompt_cache_path(
        f"{WAN21_MODEL_ID}@{WAN21_MODEL_REVISION}",
        _WAN21_PROMPT_OUTPUT_PARAMS,
        WAN21_DEFAULT_PROMPT,
    )


def _cuda_vram_below(limit_bytes: int) -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    try:
        dev_idx = torch.cuda.current_device()
    except Exception:
        dev_idx = 0
    try:
        props = torch.cuda.get_device_properties(dev_idx)
        return int(getattr(props, "total_memory", limit_bytes)) < limit_bytes
    except Exception:
        return False


def _system_ram_below(limit_bytes: int) -> bool:
    """Return whether physical host RAM is below ``limit_bytes`` (used for MPS auto gating)."""
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and phys_pages > 0:
            return int(page_size) * int(phys_pages) < limit_bytes
    except (AttributeError, OSError, ValueError):
        return False
    return False


def _chunked_sdpa(
    query: Any,
    key: Any,
    value: Any,
    *,
    attn_mask: Any = None,
    chunk_size: int = WAN21_MPS_ATTN_CHUNK_SIZE,
    _torch: Any = None,
    _f: Any = None,
) -> Any:
    """Compute scaled dot-product attention in query chunks to bound MPS memory on long 3D sequences."""
    if _torch is None or _f is None:
        import torch as _torch
        import torch.nn.functional as _f

    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)
    seq_len = int(q.shape[2])
    if seq_len <= chunk_size:
        return _f.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False).transpose(
            1, 2
        )
    out = _torch.empty_like(q)
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        chunk_mask = attn_mask
        if chunk_mask is not None and chunk_mask.ndim >= 2 and chunk_mask.shape[-2] == seq_len:
            chunk_mask = chunk_mask[..., start:end, :]
        out[:, :, start:end, :] = _f.scaled_dot_product_attention(
            q[:, :, start:end, :],
            k,
            v,
            attn_mask=chunk_mask,
            dropout_p=0.0,
            is_causal=False,
        )
    return out.transpose(1, 2)


def _apply_wan_rope(x: Any, cos: Any, sin: Any) -> Any:
    """Apply Wan 2.1 rotary position embeddings in place on a freshly projected Q/K tensor."""
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    even = x1 * cos - x2 * sin
    odd = x1 * sin + x2 * cos
    x[..., 0::2] = even
    x[..., 1::2] = odd
    return x


class _ChunkedMpsWanAttnProcessor:
    """Memory-bounded Wan 2.1 T2V attention processor for Apple Silicon MPS."""

    def __init__(self, chunk_size: int = WAN21_MPS_ATTN_CHUNK_SIZE) -> None:
        import torch
        import torch.nn.functional as F
        from diffusers.models.transformers.transformer_wan import _get_qkv_projections

        self.chunk_size = chunk_size
        self._torch = torch
        self._f = F
        self._get_qkv_projections = _get_qkv_projections

    def __call__(
        self,
        attn: Any,
        hidden_states: Any,
        encoder_hidden_states: Any = None,
        attention_mask: Any = None,
        rotary_emb: tuple[Any, Any] | None = None,
    ) -> Any:
        if attn.add_k_proj is not None:
            raise NotImplementedError("Chunked MPS attention supports Wan 2.1 T2V blocks without I2V add_k_proj")

        query, key, value = self._get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        query = attn.norm_q(query).unflatten(2, (attn.heads, -1))
        key = attn.norm_k(key).unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:
            freqs_cos, freqs_sin = rotary_emb
            cos = freqs_cos[..., 0::2]
            sin = freqs_sin[..., 1::2]
            query = _apply_wan_rope(query, cos, sin)
            key = _apply_wan_rope(key, cos, sin)

        hidden_states = _chunked_sdpa(
            query,
            key,
            value,
            attn_mask=attention_mask,
            chunk_size=self.chunk_size,
            _torch=self._torch,
            _f=self._f,
        ).flatten(2, 3)
        del query, key, value

        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)


def _effective_window_schedule(
    chunk_frames: int,
    overlap_frames: int,
    *,
    width: int,
    height: int,
    resolved_device: str,
) -> tuple[int, int]:
    """Resolve the coupled ``(chunk_frames, overlap_frames)`` schedule for CUDA or MPS."""
    if chunk_frames != WAN21_DEFAULT_CHUNK_FRAMES:
        return chunk_frames, overlap_frames
    if resolved_device == "mps":
        if overlap_frames == WAN21_DEFAULT_OVERLAP_FRAMES:
            return WAN21_MPS_CHUNK_FRAMES, WAN21_MPS_OVERLAP_FRAMES
        if overlap_frames < WAN21_MPS_CHUNK_FRAMES:
            return WAN21_MPS_CHUNK_FRAMES, overlap_frames
        return chunk_frames, overlap_frames
    if overlap_frames < WAN21_COMPACT_CHUNK_FRAMES and (
        width * height > 1280 * 720 or _cuda_vram_below(WAN21_HIGH_VRAM_BYTES)
    ):
        return WAN21_COMPACT_CHUNK_FRAMES, overlap_frames
    return chunk_frames, overlap_frames


def load_video_wan_runtime(*, device: str = "auto", local_files_only: bool = False) -> VideoWanRuntime:
    """Load pinned Wan 2.1 1.3B V2V, serving cached static prompt embeddings without UMT5-XXL when present."""
    if not is_available():
        raise RuntimeError("Wan 2.1 video processing requires 'remove-ai-watermarks[video,diffusion]'")
    resolved = resolve_wan_device(device)
    import gc

    import torch
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
    from diffusers.pipelines.wan.pipeline_wan_video2video import WanVideoToVideoPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    dit_dtype = torch.float16 if resolved == "mps" else torch.bfloat16
    vae_dtype = torch.float16 if resolved == "mps" else torch.float32
    vae = AutoencoderKLWan.from_pretrained(
        WAN21_MODEL_ID,
        subfolder="vae",
        revision=WAN21_MODEL_REVISION,
        torch_dtype=vae_dtype,
        local_files_only=local_files_only,
    )
    if resolved == "mps":
        # Always keep spatial tiling enabled on MPS to prevent multi-tens-of-GB 3D Conv allocations.
        vae.enable_tiling(
            tile_sample_min_height=WAN21_MPS_VAE_TILE_SIZE,
            tile_sample_min_width=WAN21_MPS_VAE_TILE_SIZE,
            tile_sample_stride_height=WAN21_MPS_VAE_TILE_STRIDE,
            tile_sample_stride_width=WAN21_MPS_VAE_TILE_STRIDE,
        )
    else:
        vae.enable_tiling()
    vae.enable_slicing()

    prompt_embeds = None
    cache_path = _wan_prompt_cache_path() if WAN21_GUIDANCE_SCALE <= 1.0 else None
    if cache_path is not None and cache_path.is_file():
        try:
            prompt_embeds = _load_prompt_payload(cache_path, resolved, dit_dtype)
        except Exception as exc:
            log.warning("Ignoring unreadable Wan 2.1 prompt embedding cache %s (%s)", cache_path, exc)
            prompt_embeds = None

    pipe_kwargs: dict[str, Any] = {
        "revision": WAN21_MODEL_REVISION,
        "vae": vae,
        "torch_dtype": dit_dtype,
        "local_files_only": local_files_only,
    }
    if prompt_embeds is not None:
        pipe_kwargs["text_encoder"] = None
        pipe_kwargs["tokenizer"] = None

    pipe = WanVideoToVideoPipeline.from_pretrained(WAN21_MODEL_ID, **pipe_kwargs)
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config,
        flow_shift=WAN21_FLOW_SHIFT,
    )
    # Cold cache miss: encode static prompt on CPU once, persist atomically, and drop UMT5-XXL before GPU/MPS move.
    if prompt_embeds is None and hasattr(pipe, "encode_prompt") and WAN21_GUIDANCE_SCALE <= 1.0:
        with torch.inference_mode():
            cpu_embeds, _ = pipe.encode_prompt(
                prompt=WAN21_DEFAULT_PROMPT,
                device=torch.device("cpu"),
                num_videos_per_prompt=1,
                do_classifier_free_guidance=False,
            )
            if cache_path is not None:
                try:
                    _store_prompt_payload(cache_path, cpu_embeds)
                except OSError as exc:
                    log.warning("Could not persist Wan 2.1 prompt embedding cache %s (%s)", cache_path, exc)
            prompt_embeds = cpu_embeds.to(device=resolved, dtype=dit_dtype)
        if hasattr(pipe, "text_encoder"):
            pipe.text_encoder = None
        if hasattr(pipe, "tokenizer"):
            pipe.tokenizer = None
        gc.collect()
    pipe.to(resolved)
    if resolved == "mps" and getattr(pipe, "transformer", None) is not None:
        pipe.transformer.set_attn_processor(_ChunkedMpsWanAttnProcessor(WAN21_MPS_ATTN_CHUNK_SIZE))
    pipe.set_progress_bar_config(disable=True)
    empty_accelerator_cache(resolved, collect_gc=False)
    log.info("Loaded pinned Wan 2.1 %s@%s on %s", WAN21_MODEL_ID, WAN21_MODEL_REVISION, resolved)
    return VideoWanRuntime(
        model=WAN21_MODEL_ID,
        revision=WAN21_MODEL_REVISION,
        resolved_device=resolved,
        pipe=pipe,
        prompt_embeds=prompt_embeds,
    )


def _validate_wan_window_args(chunk_frames: int, overlap_frames: int) -> None:
    if chunk_frames < 17 or (chunk_frames - 1) % 4 != 0:
        raise ValueError("chunk_frames must be a 4k+1 integer >= 17")
    if overlap_frames < 0 or overlap_frames >= chunk_frames:
        raise ValueError("overlap_frames must satisfy 0 <= overlap_frames < chunk_frames")


def can_run_wan_on_source(
    source: Path,
    *,
    device: str,
    runtime: Any = None,
    for_auto: bool = False,
) -> bool:
    """Return whether source, device, VRAM, and runtime satisfy Wan 2.1 eligibility."""
    if source.suffix.lower() not in WAN_SUPPORTED_EXTENSIONS or device not in {"auto", "cuda", "mps"}:
        return False
    if runtime is not None:
        if not isinstance(runtime, VideoWanRuntime):
            return False
        if runtime.model != WAN21_MODEL_ID or runtime.revision != WAN21_MODEL_REVISION:
            return False
    else:
        if not is_available():
            return False
        try:
            resolved = resolve_wan_device(device)
            if for_auto and resolved == "cuda" and _cuda_vram_below(WAN21_MIN_CUDA_VRAM_BYTES):
                return False
            if for_auto and resolved == "mps" and _system_ram_below(WAN21_MIN_MPS_RAM_BYTES):
                return False
        except Exception:
            return False
    try:
        validate_experimental_mp4_source(
            source,
            label="Experimental Wan 2.1 processing",
            encode_profile=probe_video_encode_profile(source),
            allow_high_depth=True,
        )
    except Exception:
        return False
    return True


def _wan_guide_size(width: int, height: int) -> tuple[int, int] | None:
    """Return a 1080p-bounded 16-aligned guide size for >1080p (e.g. 4K) inputs, or None if native."""
    if width * height <= WAN21_NATIVE_MAX_PIXELS:
        return None
    scale = math.sqrt(WAN21_NATIVE_MAX_PIXELS / float(width * height))
    guide_w = max(WAN21_SPATIAL_MULTIPLE, (int(width * scale) // WAN21_SPATIAL_MULTIPLE) * WAN21_SPATIAL_MULTIPLE)
    guide_h = max(WAN21_SPATIAL_MULTIPLE, (int(height * scale) // WAN21_SPATIAL_MULTIPLE) * WAN21_SPATIAL_MULTIPLE)
    return guide_w, guide_h


@lru_cache(maxsize=16)
def _gaussian_1d_kernels_torch(sigma_key: int, device_str: str) -> tuple[Any, Any, int]:
    """Return cached separable 1D horizontal/vertical Gaussian kernels matching OpenCV ``ksize=(0,0)``."""
    import torch

    sigma = sigma_key / 100.0
    radius = max(1, round(sigma * 3.0))
    coords = torch.arange(-radius, radius + 1, device=device_str, dtype=torch.float32)
    kernel_1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kh = kernel_1d.view(1, 1, 1, -1).expand(3, 1, 1, -1).contiguous()
    kv = kernel_1d.view(1, 1, -1, 1).expand(3, 1, -1, 1).contiguous()
    return kh, kv, radius


def _gaussian_blur_torch(tensor: Any, sigma: float) -> Any:
    """Apply separable Gaussian blur on ``(N, 3, H, W)`` float32 tensors with reflect-101 borders."""
    import torch.nn.functional as F

    sigma_key = max(1, round(sigma * 100.0))
    kh, kv, radius = _gaussian_1d_kernels_torch(sigma_key, str(tensor.device))
    height, width = int(tensor.shape[2]), int(tensor.shape[3])
    mode_w = "reflect" if width > radius else "replicate"
    mode_h = "reflect" if height > radius else "replicate"
    blurred = F.conv2d(F.pad(tensor, (radius, radius, 0, 0), mode=mode_w), kh, groups=3)
    return F.conv2d(F.pad(blurred, (0, 0, radius, radius), mode=mode_h), kv, groups=3)


def _bgr_to_lab_torch(bgr: Any) -> Any:
    """Convert ``(N, 3, H, W)`` float32 BGR in ``[0, 1]`` to CIE Lab matching OpenCV D65."""
    import torch

    clamped = bgr.clamp(0.0, 1.0)
    lin = torch.where(clamped <= 0.04045, clamped / 12.92, torch.pow((clamped + 0.055) / 1.055, 2.4))
    lb, lg, lr = lin[:, 0], lin[:, 1], lin[:, 2]
    x = (0.412453 * lr + 0.357580 * lg + 0.180423 * lb) / 0.950456
    y = 0.212671 * lr + 0.715160 * lg + 0.072169 * lb
    z = (0.019334 * lr + 0.119193 * lg + 0.950227 * lb) / 1.088754
    xyz = torch.stack((x, y, z), dim=1)
    eps = 0.008856
    f = torch.where(xyz > eps, torch.pow(xyz.clamp(min=eps), 1.0 / 3.0), 7.787 * xyz + 16.0 / 116.0)
    lum = 116.0 * f[:, 1] - 16.0
    a_ch = 500.0 * (f[:, 0] - f[:, 1])
    b_ch = 200.0 * (f[:, 1] - f[:, 2])
    return torch.stack((lum, a_ch, b_ch), dim=1)


def _lab_to_bgr_torch(lab: Any) -> Any:
    """Convert ``(N, 3, H, W)`` float32 CIE Lab back to BGR in ``[0, 1]`` matching OpenCV D65."""
    import torch

    lum, a_ch, b_ch = lab[:, 0], lab[:, 1], lab[:, 2]
    fy = (lum + 16.0) / 116.0
    fx = fy + a_ch / 500.0
    fz = fy - b_ch / 200.0
    f = torch.stack((fx, fy, fz), dim=1)
    delta = 6.0 / 29.0
    xyz = torch.where(f > delta, f * f * f, (f - 16.0 / 116.0) / 7.787)
    x = xyz[:, 0] * 0.950456
    y = xyz[:, 1]
    z = xyz[:, 2] * 1.088754
    lr = 3.240479 * x - 1.537150 * y - 0.498535 * z
    lg = -0.969256 * x + 1.875991 * y + 0.041556 * z
    lb = 0.055648 * x - 0.204043 * y + 1.057311 * z
    lin = torch.stack((lb, lg, lr), dim=1).clamp(0.0, 1.0)
    srgb = torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * torch.pow(lin.clamp(min=1e-12), 1.0 / 2.4) - 0.055)
    return srgb.clamp(0.0, 1.0)


def _ultra_low_freq_blur_small_torch(tensor: Any, sigma: float) -> Any:
    """Compute the 1/4-scale ultra-low-frequency Gaussian blur matching ``video_temporal._ultra_low_freq_blur``."""
    import torch.nn.functional as F

    height, width = int(tensor.shape[2]), int(tensor.shape[3])
    small_h, small_w = max(8, height // 4), max(8, width // 4)
    small = F.interpolate(tensor, size=(small_h, small_w), mode="area")
    return _gaussian_blur_torch(small, max(1.0, sigma / 4.0))


def _numpy_bgr_batch_to_torch(frames: list[np.ndarray] | np.ndarray, *, device: str) -> Any:
    """Upload a batch of uint8/uint16 BGR frames to ``(N, 3, H, W)`` float32 in ``[0, 1]``."""
    import torch

    stacked = np.stack(frames, axis=0) if isinstance(frames, list) else np.ascontiguousarray(frames)
    high_depth = stacked.dtype == np.uint16
    peak = 65535.0 if high_depth else 255.0
    if high_depth:
        stacked = stacked.astype(np.int32)
    return torch.from_numpy(stacked).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / peak


def _torch_bgr_batch_to_numpy(tensor: Any, *, dtype: np.dtype[Any]) -> np.ndarray:
    """Quantize ``(N, 3, H, W)`` float32 BGR in ``[0, 1]`` on device and download as uint8/uint16."""
    import torch

    if dtype == np.uint16:
        quantized = tensor.mul(65535.0).round().clamp(0.0, 65535.0).to(torch.int32)
        return quantized.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint16)
    quantized = tensor.mul(255.0).round().clamp(0.0, 255.0).to(torch.uint8)
    return quantized.permute(0, 2, 3, 1).cpu().numpy()


def _downscale_wan_window_torch(
    bgr_window: list[np.ndarray],
    *,
    work_w: int,
    work_h: int,
    device: str,
) -> list[np.ndarray]:
    """Area-downscale >1080p input frames on the accelerator to avoid stalling the GPU on CPU resize."""
    import torch
    import torch.nn.functional as F

    out_dtype = bgr_window[0].dtype
    batch_size = 4
    resized: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(bgr_window), batch_size):
            batch_t = _numpy_bgr_batch_to_torch(bgr_window[start : start + batch_size], device=device)
            small_t = F.interpolate(batch_t, size=(work_h, work_w), mode="area")
            resized.extend(_torch_bgr_batch_to_numpy(small_t, dtype=out_dtype))
            del batch_t, small_t
    return resized


def _postprocess_wan_window_torch(
    bgr_window: list[np.ndarray],
    cropped_bgr: np.ndarray,
    *,
    upscale_and_restore_texture: bool,
    device: str,
) -> np.ndarray:
    """Run guide upscale, CIE Lab low-frequency color anchoring, and texture restore on CUDA/MPS."""
    import torch
    import torch.nn.functional as F

    win_t = len(bgr_window)
    orig_h, orig_w = bgr_window[0].shape[:2]
    eff_sigma = max(32.0, max(orig_h, orig_w) / 32.0)
    batch_size = 4 if (orig_h * orig_w) > WAN21_NATIVE_MAX_PIXELS else 8
    out_bgr = np.empty((win_t, orig_h, orig_w, 3), dtype=cropped_bgr.dtype)

    with torch.inference_mode():
        for start in range(0, win_t, batch_size):
            end = min(win_t, start + batch_size)
            src_t = _numpy_bgr_batch_to_torch(bgr_window[start:end], device=device)
            cand_t = _numpy_bgr_batch_to_torch(cropped_bgr[start:end], device=device)
            if upscale_and_restore_texture:
                cand_t = F.interpolate(
                    cand_t,
                    size=(orig_h, orig_w),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                ).clamp(0.0, 1.0)

            delta_lab_small = _bgr_to_lab_torch(_ultra_low_freq_blur_small_torch(src_t, eff_sigma)) - _bgr_to_lab_torch(
                _ultra_low_freq_blur_small_torch(cand_t, eff_sigma)
            )
            if float(delta_lab_small.abs().max().item()) >= 1e-4:
                delta_lab = F.interpolate(delta_lab_small, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                cand_lab = _bgr_to_lab_torch(cand_t)
                cand_lab.add_(delta_lab)
                cand_lab[:, 0].clamp_(0.0, 100.0)
                cand_lab[:, 1:].clamp_(-127.0, 127.0)
                anchored_t = _lab_to_bgr_torch(cand_lab)
                del delta_lab, cand_lab
            else:
                anchored_t = cand_t

            if upscale_and_restore_texture:
                final_t = (src_t + _gaussian_blur_torch(anchored_t - src_t, 1.0)).clamp(0.0, 1.0)
            else:
                final_t = anchored_t

            out_bgr[start:end] = _torch_bgr_batch_to_numpy(final_t, dtype=cropped_bgr.dtype)
            del src_t, cand_t, delta_lab_small, anchored_t, final_t

    empty_accelerator_cache(device, collect_gc=False)
    return out_bgr


def _run_wan_window(
    bgr_window: list[np.ndarray],
    runtime: VideoWanRuntime,
    *,
    strength: float,
    seed: int,
    orig_h: int,
    orig_w: int,
    inference_steps: int = WAN21_INFERENCE_STEPS,
) -> np.ndarray:
    """Pad spatial/temporal axes on one window, run 3D diffusion, and crop back to BGR."""
    import torch

    guide_size = _wan_guide_size(orig_w, orig_h)
    work_w, work_h = guide_size if guide_size is not None else (orig_w, orig_h)
    use_accel_post = runtime.resolved_device in {"cuda", "mps"}
    if guide_size is None:
        work_window = bgr_window
    elif use_accel_post:
        work_window = _downscale_wan_window_torch(
            bgr_window, work_w=work_w, work_h=work_h, device=runtime.resolved_device
        )
    else:
        work_window = [cv2.resize(f, (work_w, work_h), interpolation=cv2.INTER_AREA) for f in bgr_window]

    win_t = len(work_window)
    pad_h = (WAN21_SPATIAL_MULTIPLE - (work_h % WAN21_SPATIAL_MULTIPLE)) % WAN21_SPATIAL_MULTIPLE
    pad_w = (WAN21_SPATIAL_MULTIPLE - (work_w % WAN21_SPATIAL_MULTIPLE)) % WAN21_SPATIAL_MULTIPLE
    top, bottom = pad_h // 2, pad_h - (pad_h // 2)
    left, right = pad_w // 2, pad_w - (pad_w // 2)
    target_h, target_w = work_h + pad_h, work_w + pad_w

    high_depth = work_window[0].dtype == np.uint16
    video_frames: list[Any] = []
    for frame_bgr in work_window:
        if high_depth:
            rgb_f32 = np.ascontiguousarray(frame_bgr[..., ::-1], dtype=np.float32) / 65535.0
            if pad_h or pad_w:
                rgb_f32 = np.pad(rgb_f32, ((top, bottom), (left, right), (0, 0)), mode="reflect")
            video_frames.append(np.ascontiguousarray(rgb_f32))
        else:
            rgb = frame_bgr[..., ::-1]
            if pad_h or pad_w:
                rgb = np.pad(rgb, ((top, bottom), (left, right), (0, 0)), mode="reflect")
            video_frames.append(Image.fromarray(np.ascontiguousarray(rgb), mode="RGB"))

    rem = (len(video_frames) - 1) % 4
    pad_t = (4 - rem) % 4
    if pad_t:
        video_frames.extend([video_frames[-1]] * pad_t)

    gen_device = "cpu" if runtime.resolved_device == "mps" else runtime.resolved_device
    generator = torch.Generator(device=gen_device).manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "video": video_frames,
        "height": target_h,
        "width": target_w,
        "num_inference_steps": inference_steps,
        "guidance_scale": WAN21_GUIDANCE_SCALE,
        "strength": strength,
        "generator": generator,
        "output_type": "np",
    }
    if runtime.prompt_embeds is not None:
        call_kwargs["prompt_embeds"] = runtime.prompt_embeds
    else:
        call_kwargs["prompt"] = WAN21_DEFAULT_PROMPT
        call_kwargs["negative_prompt"] = WAN21_DEFAULT_NEGATIVE_PROMPT
    with torch.inference_mode():
        generated = runtime.pipe(**call_kwargs).frames[0]

    raw_rgb = np.asarray(generated)[:win_t]
    if high_depth:
        if raw_rgb.dtype == np.uint8:
            raw_rgb = raw_rgb.astype(np.uint16) * 257
        elif raw_rgb.dtype != np.uint16:
            raw_rgb = np.clip(np.rint(raw_rgb * 65535.0), 0, 65535).astype(np.uint16)
    elif raw_rgb.dtype != np.uint8:
        raw_rgb = np.clip(np.rint(raw_rgb * 255.0), 0, 255).astype(np.uint8)
    del generated
    empty_accelerator_cache(runtime.resolved_device, collect_gc=False)

    cropped_bgr = raw_rgb[:, top : top + work_h, left : left + work_w, ::-1]
    if use_accel_post:
        out_bgr = _postprocess_wan_window_torch(
            bgr_window,
            cropped_bgr,
            upscale_and_restore_texture=guide_size is not None,
            device=runtime.resolved_device,
        )
    elif guide_size is not None:
        out_bgr = np.empty((win_t, orig_h, orig_w, 3), dtype=cropped_bgr.dtype)
        for i, (src_frame, guide_frame) in enumerate(zip(bgr_window, cropped_bgr, strict=True)):
            up_guide = cv2.resize(np.ascontiguousarray(guide_frame), (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
            out_bgr[i] = _restore_texture(src_frame, anchor_low_freq_color(src_frame, up_guide))
    else:
        out_bgr = np.empty((win_t, orig_h, orig_w, 3), dtype=cropped_bgr.dtype)
        for i, (src_frame, gen_frame) in enumerate(zip(bgr_window, cropped_bgr, strict=True)):
            out_bgr[i] = anchor_low_freq_color(src_frame, gen_frame)
    if out_bgr.shape != (win_t, orig_h, orig_w, 3):
        raise RuntimeError(f"Wan 2.1 output geometry {out_bgr.shape} did not match {(win_t, orig_h, orig_w, 3)}")
    return out_bgr


def _stream_wan_windows(
    frames_bgr: Iterable[np.ndarray],
    runtime: VideoWanRuntime,
    *,
    strength: float,
    seed: int,
    chunk_frames: int = WAN21_DEFAULT_CHUNK_FRAMES,
    overlap_frames: int = WAN21_DEFAULT_OVERLAP_FRAMES,
    inference_steps: int = WAN21_INFERENCE_STEPS,
) -> Iterator[np.ndarray]:
    """Stream 3D causal windows while retaining only one active window and the overlap tail."""
    _validate_wan_window_args(chunk_frames, overlap_frames)
    from itertools import islice

    it = iter(frames_bgr)
    step = chunk_frames - overlap_frames
    fade_in = (
        (0.5 - 0.5 * np.cos(np.pi * np.arange(1, overlap_frames + 1, dtype=np.float32) / (overlap_frames + 1)))[
            :, None, None, None
        ]
        if overlap_frames > 0
        else np.empty((0, 1, 1, 1), dtype=np.float32)
    )
    fade_out = 1.0 - fade_in

    try:
        peek: np.ndarray | None = next(it, None)
        if peek is None:
            return
        orig_h, orig_w = int(peek.shape[0]), int(peek.shape[1])
        in_tail: list[np.ndarray] = []
        out_tail: np.ndarray | None = None
        window_index = 0
        while True:
            need = chunk_frames if window_index == 0 else step
            in_buf = [*in_tail, peek, *islice(it, need - 1)]
            next_peek = next(it, None)
            curr_bgr = _run_wan_window(
                in_buf,
                runtime,
                strength=strength,
                seed=seed + window_index,
                orig_h=orig_h,
                orig_w=orig_w,
                inference_steps=inference_steps,
            )
            if out_tail is not None and overlap_frames > 0:
                blended = (
                    out_tail.astype(np.float32) * fade_out + curr_bgr[:overlap_frames].astype(np.float32) * fade_in
                )
                peak = 65535.0 if curr_bgr.dtype == np.uint16 else 255.0
                curr_bgr[:overlap_frames] = np.clip(np.rint(blended), 0, peak).astype(curr_bgr.dtype)
            if next_peek is None:
                yield from curr_bgr
                return
            yield from curr_bgr[:step]
            in_tail = in_buf[step:] if overlap_frames > 0 else []
            out_tail = curr_bgr[step:].copy() if overlap_frames > 0 else None
            del in_buf, curr_bgr
            peek = next_peek
            window_index += 1
    finally:
        close = getattr(it, "close", None)
        if callable(close):
            close()


def pad_and_run_wan(
    frames_bgr: list[np.ndarray],
    runtime: VideoWanRuntime,
    *,
    strength: float,
    seed: int,
    chunk_frames: int = WAN21_DEFAULT_CHUNK_FRAMES,
    overlap_frames: int = WAN21_DEFAULT_OVERLAP_FRAMES,
    inference_steps: int = WAN21_INFERENCE_STEPS,
) -> np.ndarray:
    """Pad spatial/temporal axes for 3D causal diffusion and restore exact geometry."""
    return np.stack(
        list(
            _stream_wan_windows(
                frames_bgr,
                runtime,
                strength=strength,
                seed=seed,
                chunk_frames=chunk_frames,
                overlap_frames=overlap_frames,
                inference_steps=inference_steps,
            )
        ),
        axis=0,
    )


_pad_and_run_wan = pad_and_run_wan


def _finalize_wan_output(
    frames: Iterable[np.ndarray],
    source: Path,
    staged: Path,
    *,
    quality: SeedanceQuality,
    fps: float,
    timestamps: tuple[float, ...],
    high_depth: bool = False,
    encoder: str = "software",
    compute_metrics: bool = True,
    geometry: tuple[int, int] | None = None,
) -> RegenerationMetrics:
    """Encode Wan 2.1 frames directly to delivery (CRF 18) or master (CRF 0) in a single pass."""
    from remove_ai_watermarks.video_seedance import _finalize_experimental_output

    return _finalize_experimental_output(
        frames,
        source,
        None,
        staged,
        quality=quality,
        fps=fps,
        timestamps=timestamps,
        label="Wan 2.1",
        high_depth=high_depth,
        encoder=encoder,
        compute_metrics=compute_metrics,
        geometry=geometry,
    )


def regenerate_wan(
    source: Path,
    output: Path,
    *,
    profile: WanExperimentalProfile = "wan21-synthid",
    device: str = "auto",
    quality: SeedanceQuality = "delivery",
    seed: int = 0,
    chunk_frames: int = WAN21_DEFAULT_CHUNK_FRAMES,
    overlap_frames: int = WAN21_DEFAULT_OVERLAP_FRAMES,
    inference_steps: int | None = None,
    runtime: VideoWanRuntime | None = None,
    encoder: str = "software",
    compute_metrics: bool = True,
    _frame_stream: Iterable[np.ndarray] | None = None,
) -> RegenerationMetrics:
    """Run pinned 3D Wan 2.1 video-to-video regeneration and validate timestamps."""
    norm_profile = VIDEO_PROFILE_ALIASES.get(profile, profile)
    if norm_profile not in _PROFILE_STRENGTHS:
        raise ValueError("profile must be wan21-synthid or wan21-seedance")
    profile = norm_profile  # type: ignore[assignment]
    if quality not in {"delivery", "master"}:
        raise ValueError("quality must be delivery or master")
    if device not in {"auto", "cuda", "mps"}:
        raise ValueError("Wan 2.1 3D video diffusion requires device='auto', 'cuda', or 'mps'")
    steps = WAN21_INFERENCE_STEPS if inference_steps is None else inference_steps
    if steps < 1:
        raise ValueError("inference_steps must be >= 1")
    _validate_wan_window_args(chunk_frames, overlap_frames)
    if runtime is not None and (runtime.model != WAN21_MODEL_ID or runtime.revision != WAN21_MODEL_REVISION):
        raise ValueError("The supplied Wan 2.1 runtime does not match the pinned model and revision")

    encode_profile = probe_video_encode_profile(source)
    high_depth = encode_profile.pixel_format in HIGH_BIT_DEPTH_PIXEL_FORMATS
    width, height, fps, timestamps = validate_experimental_mp4_source(
        source,
        label="Wan 2.1 processing",
        encode_profile=encode_profile,
        allow_high_depth=True,
    )
    if runtime is None and not is_available():
        raise RuntimeError("Wan 2.1 video processing requires 'remove-ai-watermarks[video,diffusion]'")
    if runtime is None:
        resolve_wan_device(device)

    strength = profile_strength(profile)
    log.info(
        "Applying %s (strength=%.2f, %s); no per-file oracle verification is performed",
        profile,
        strength,
        quality,
    )
    with atomic_video_output(output) as staged:
        active_runtime = runtime or load_video_wan_runtime(device=device)
        eff_chunk, eff_overlap = _effective_window_schedule(
            chunk_frames,
            overlap_frames,
            width=width,
            height=height,
            resolved_device=active_runtime.resolved_device,
        )
        decoded_count = 0

        def counted_source() -> Iterator[np.ndarray]:
            nonlocal decoded_count
            raw_iter = (
                _frame_stream
                if _frame_stream is not None
                else _frames(source, high_depth=high_depth, width=width, height=height)
            )
            for frame in raw_iter:
                decoded_count += 1
                yield frame
            if decoded_count != len(timestamps):
                raise RuntimeError("Decoded frame count did not match probed source frame timestamps")

        streamed_bgr = _stream_wan_windows(
            counted_source(),
            active_runtime,
            strength=strength,
            seed=seed,
            chunk_frames=eff_chunk,
            overlap_frames=eff_overlap,
            inference_steps=steps,
        )
        resolved_dev = getattr(active_runtime, "resolved_device", None)
        try:
            return _finalize_wan_output(
                streamed_bgr,
                source,
                staged,
                quality=quality,
                fps=fps,
                timestamps=timestamps,
                high_depth=high_depth,
                encoder=encoder,
                compute_metrics=compute_metrics,
                geometry=(width, height),
            )
        finally:
            if runtime is None:
                del active_runtime
                empty_accelerator_cache(resolved_dev)


regenerate_wan_experimental = regenerate_wan
DEFAULT_REGENERATE_WAN = regenerate_wan
