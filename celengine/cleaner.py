"""CelEngine V8 GPU-Native HR Cleaning Engine (CelPurify-T V2 -> Whole-Frame CelColor V2.6 -> V6.0 Surgical Optical De-Fringe).

100% Self-Contained Portable Pure-PyTorch Default Pipeline (ZERO VSR-Dataset-Creator dependency!):
  - Stage 1 (`CelPurify-T V2-Prod`): Portable 3.83M tile-temporal cleaner (`T <= 9`, Eager CUDAGraph, 0s compile).
  - Stage 2 (`CelColor V2.6-Prod`): Portable 2.11M (`4.04 MB` FP16) pure-color neural matcher (`10.8 ms/frame`,
    `+6.59 dB` over `BGCCv4` on exact-GT synthetic, spotless velvet dark cavities, `0` full-res pixel convs).
  - Stage 3.5 (`DeFringe V6.0 Surgical`): Green-locked (`max |dG| = 0.0000 gl`) anti-ringing lateral CA +
    proportional red de-halation (`0.66 ms/tile`, `23/23` clean Blu-rays untouched at `0.000 gl`).
  - Optional Legacy Compatibility: `--color-matcher bgcc` (`BGCCv4`) and `--cleaner legacy` (`GateRV3 -> FastPrism576`).
"""
from __future__ import annotations

import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
_INDUCTOR_CACHE = _WEIGHTS_DIR / "_inductor_cache"
_TRITON_CACHE = _WEIGHTS_DIR / "_triton_cache"

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .celcolor import (
    CELCOLOR_V2_WEIGHTS,
    CelColor,
    CelColorContext,
    load_celcolor,
)
from .celpurify import (
    CELPURIFY_V2_WEIGHTS,
    CelPurifyV2,
    extract_aligned_tile_bursts_gpu,
    load_celpurify_v2,
)
from .defringe import (
    OpticalDeFringeParams,
    apply_optical_defringe_batch_gpu,
    calibrate_optical_defringe_gpu,
)


def _import_vsr_dataset_creator():
    """Lazily locate and import Bendel's optional `dataset_creator` package ONLY when HR cleaning is requested.

    Resolution order (zero hardcoded user paths):
      1. Already importable in the active Python environment (`pip install -e VSR-Dataset-Creator` / PYTHONPATH)
      2. `CELENGINE_VSR_DIR` environment variable
      3. Portable relative directories alongside CelEngine (`../external/VSR-Dataset-Creator`, `./VSR-Dataset-Creator`, etc.)
    """
    def _do_import():
        from dataset_creator.archs.bgcc_v4 import BGCCv4
        from dataset_creator.archs.gaterv3 import Attention as GateAttention
        from dataset_creator.archs.scunet import ConvTransBlock
        from dataset_creator.archs.scunet import WMSA
        from dataset_creator.core.models import load_bgcc, load_denoiser, load_prism
        from dataset_creator.paths import BGCC_WEIGHTS, DENOISE_WEIGHTS, PRISM_WEIGHTS
        return {
            "BGCCv4": BGCCv4,
            "GateAttention": GateAttention,
            "ConvTransBlock": ConvTransBlock,
            "WMSA": WMSA,
            "load_bgcc": load_bgcc,
            "load_denoiser": load_denoiser,
            "load_prism": load_prism,
            "BGCC_WEIGHTS": BGCC_WEIGHTS,
            "DENOISE_WEIGHTS": DENOISE_WEIGHTS,
            "PRISM_WEIGHTS": PRISM_WEIGHTS,
        }

    try:
        return _do_import()
    except ModuleNotFoundError:
        pass

    repo_root = Path(__file__).resolve().parent.parent
    cands: list[Path] = []
    env_dir = os.environ.get("CELENGINE_VSR_DIR")
    if env_dir:
        cands.append(Path(env_dir).expanduser())
    cands.extend([
        repo_root / "VSR-Dataset-Creator",
        repo_root / "external" / "VSR-Dataset-Creator",
        repo_root.parent / "external" / "VSR-Dataset-Creator",
        repo_root.parent / "VSR-Dataset-Creator",
        Path.cwd() / "VSR-Dataset-Creator",
        Path.cwd().parent / "VSR-Dataset-Creator",
    ])
    for cand in cands:
        if (cand / "dataset_creator").is_dir():
            s = str(cand.resolve())
            if s not in sys.path:
                sys.path.insert(0, s)
            return _do_import()

    raise ModuleNotFoundError(
        "Optional HR cleaning (`--clean` / `clean`) requires Bendel's VSR-Dataset-Creator "
        "(https://github.com/bendelmusic/VSR-Dataset-Creator) with its model weights.\n"
        "Install it in your environment or set CELENGINE_VSR_DIR=/path/to/VSR-Dataset-Creator.\n"
        "To run CelEngine without HR cleaning, omit `--clean` (or run standalone `defringe`)."
    )


# ---------------------------------------------------------------------------
# Zero-Graph-Break Fast Modules (100% Exact Same Weights, 0.000000 gl Parity!)
# ---------------------------------------------------------------------------

class _FastWMSA(nn.Module):
    """Precomputed static relative-bias + SW mask WMSA with zero Python/einops overhead (bit-exact!)."""

    def __init__(self, orig: nn.Module, hw: int, ww: int, dtype: torch.dtype):
        super().__init__()
        self.ws = orig.window_size
        self.n_heads = orig.n_heads
        self.head_dim = orig.head_dim
        self.scale = orig.scale
        self.is_sw = (orig.type != "W")
        self.hw, self.ww = hw, ww
        self.nw = hw * ww
        self.np_w = self.ws * self.ws
        self.embedding_layer = orig.embedding_layer
        self.linear = orig.linear

        with torch.no_grad():
            rb = orig.relative_embedding().detach().to(device=orig.linear.weight.device, dtype=dtype)
            if not self.is_sw:
                bias = rb.unsqueeze(0).contiguous()  # [1, n_heads, 64, 64]
            else:
                mask = orig.generate_mask(hw, ww, self.ws, shift=self.ws // 2)  # [1, 1, nw, 64, 64]
                bias = rb.unsqueeze(0).expand(self.nw, -1, -1, -1).clone()
                bias.masked_fill_(mask[0, 0].unsqueeze(1), float("-inf"))
                bias = bias.contiguous()  # [nw, n_heads, 64, 64] for fused SDPA!
        self.register_buffer("bias", bias, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ws, hw, ww, nw, np_w = self.ws, self.hw, self.ww, self.nw, self.np_w
        if self.is_sw:
            x = torch.roll(x, shifts=(-(ws // 2), -(ws // 2)), dims=(1, 2))
        B, H, W, C = x.shape
        xw = x.view(B, hw, ws, ww, ws, C).permute(0, 1, 3, 2, 4, 5).reshape(B * nw, np_w, C)
        qkv = self.embedding_layer(xw).view(B * nw, np_w, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = self.bias if (not self.is_sw or B == 1) else self.bias.repeat(B, 1, 1, 1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
        out = out.transpose(1, 2).reshape(B * nw, np_w, C)
        out = self.linear(out)
        out = out.view(B, hw, ww, ws, ws, C).permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, C)
        if self.is_sw:
            out = torch.roll(out, shifts=(ws // 2, ws // 2), dims=(1, 2))
        return out


class _FastConvTransBlock(nn.Module):
    def __init__(self, orig: nn.Module, hw: int, ww: int, dtype: torch.dtype):
        super().__init__()
        self.conv_dim = orig.conv_dim
        self.trans_dim = orig.trans_dim
        self.conv1_1 = orig.conv1_1
        self.conv1_2 = orig.conv1_2
        self.conv_block = orig.conv_block
        self.ln1 = orig.trans_block.ln1
        self.msa = _FastWMSA(orig.trans_block.msa, hw, ww, dtype)
        self.ln2 = orig.trans_block.ln2
        self.mlp = orig.trans_block.mlp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv_x, trans_x = torch.split(self.conv1_1(x), (self.conv_dim, self.trans_dim), dim=1)
        conv_x = self.conv_block(conv_x) + conv_x
        tx = trans_x.permute(0, 2, 3, 1)
        tx = tx + self.msa(self.ln1(tx))
        tx = tx + self.mlp(self.ln2(tx))
        trans_x = tx.permute(0, 3, 1, 2)
        return x + self.conv1_2(torch.cat((conv_x, trans_x), dim=1))


class FastPrism576(nn.Module):
    """Exact PrismSCUNet Full (dim=128) compiled for fixed 576x576 context input -> exact center 512x512 output!"""

    def __init__(
        self,
        orig: nn.Module,
        tile_size: int = 512,
        halo: int = 32,
        dtype: torch.dtype = torch.float16,
        conv_trans_cls: type[nn.Module] | None = None,
    ):
        super().__init__()
        self.tile_size = tile_size
        self.halo = halo
        full_sz = tile_size + 2 * halo
        assert full_sz % 64 == 0, f"tile_size + 2*halo ({full_sz}) must be divisible by 64"

        def _is_ctb(m: nn.Module) -> bool:
            if conv_trans_cls is not None:
                return isinstance(m, conv_trans_cls)
            return type(m).__name__ == "ConvTransBlock" and hasattr(m, "trans_block")

        def _conv_stage(seq, res: int):
            hw = res // 8
            return nn.Sequential(*[_FastConvTransBlock(m, hw, hw, dtype) if _is_ctb(m) else m for m in seq])

        self.m_head = orig.m_head
        self.m_down1 = _conv_stage(orig.m_down1, full_sz)
        self.m_down2 = _conv_stage(orig.m_down2, full_sz // 2)
        self.m_down3 = _conv_stage(orig.m_down3, full_sz // 4)
        self.m_body = _conv_stage(orig.m_body, full_sz // 8)
        self.m_up3 = _conv_stage(orig.m_up3, full_sz // 4)
        self.m_up2 = _conv_stage(orig.m_up2, full_sz // 2)
        self.m_up1 = _conv_stage(orig.m_up1, full_sz)
        self.m_res = orig.m_res
        self.m_tail = orig.m_tail

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x1 = self.m_head(x0)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body(x4)
        x = self.m_up3(x + x4)
        x = self.m_up2(x + x3)
        x = self.m_up1(x + x2)
        x = self.m_tail(x + self.m_res(x1))
        h0 = self.halo
        return x[:, :, h0 : h0 + self.tile_size, h0 : h0 + self.tile_size]


class _FastGateAttention(nn.Module):
    """Eliminates `self.flash.item()` GPU->CPU sync inside GateRV3 Attention for zero-graph-break compilation."""

    def __init__(self, orig: nn.Module):
        super().__init__()
        self.num_heads = orig.num_heads
        self.head_dim = orig.head_dim
        self.use_flash = bool(orig.flash.item())
        self.temperature = orig.temperature
        self.qkv = orig.qkv
        self.qkv_dwconv = orig.qkv_dwconv
        self.project_out = orig.project_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = torch.chunk(qkv, 3, dim=1)
        q = q.view(b, self.num_heads, self.head_dim, h * w)
        k = k.view(b, self.num_heads, self.head_dim, h * w)
        v = v.view(b, self.num_heads, self.head_dim, h * w)
        if self.use_flash:
            out = F.scaled_dot_product_attention(q.transpose(2, 3), k.transpose(2, 3), v.transpose(2, 3), is_causal=False)
            out = out.transpose(2, 3).contiguous().view(b, c, h, w)
        else:
            q = F.normalize(q, dim=3)
            k = F.normalize(k, dim=3)
            out = torch.matmul((torch.matmul(q, k.transpose(2, 3)) * self.temperature).softmax(dim=3), v).view(b, c, h, w)
        return self.project_out(out)


def _patch_gaterv3_zero_break(mod: nn.Module, gate_attn_cls: type[nn.Module] | None = None) -> nn.Module:
    for parent in mod.modules():
        for name, child in list(parent.named_children()):
            is_ga = isinstance(child, gate_attn_cls) if gate_attn_cls is not None else (
                type(child).__name__ == "Attention" and hasattr(child, "qkv_dwconv") and hasattr(child, "flash")
            )
            if is_ga:
                setattr(parent, name, _FastGateAttention(child))
    return mod


# ---------------------------------------------------------------------------
# Grid-Free Whole-Frame & Batched BGCCv4 Helper
# ---------------------------------------------------------------------------

@dataclass
class WholeFrameColorContext:
    """Whole-frame BGCCv4 tone curve, 32-slot palette, and 1/2-res evidence context (computed ONCE per aligned frame!)."""
    pooled: torch.Tensor       # [1, 4f] global alignment feature
    slot_vals: torch.Tensor    # [1, 32, slot_dim] whole-frame appearance palette
    pos_full_q: torch.Tensor   # [1, slot_dim, H_pad//2, W_pad//2] global position grid
    d2_up_full: torch.Tensor   # [1, 2f, H_pad//2, W_pad//2] whole-frame 1/2-res decoder context
    frame_h: int
    frame_w: int


@torch.inference_mode()
def _batched_jbu_gpu(
    coeffs: torch.Tensor,      # [B, 12, h/2, w/2]
    guide_hr: torch.Tensor,    # [B, 3, h, w]
    guide_lr: torch.Tensor,    # [B, 3, h/2, w/2]
    sharpness: float,
) -> torch.Tensor:
    """9-way Batched GPU Joint-Bilateral Upsampling (exact parity to BGCCv4 trained bilinear JBU, grid=1.005 on cel flats, 4.5x faster!)."""
    b, _, ch_c, cw_c = coeffs.shape
    h_hr, w_hr = guide_hr.shape[-2:]
    c_pad = F.pad(coeffs, (1, 1, 1, 1), mode="replicate")
    g_pad = F.pad(guide_lr, (1, 1, 1, 1), mode="replicate")
    cg_all = torch.cat(
        [
            torch.cat(
                [c_pad[:, :, 1 + dy : 1 + dy + ch_c, 1 + dx : 1 + dx + cw_c],
                 g_pad[:, :, 1 + dy : 1 + dy + ch_c, 1 + dx : 1 + dx + cw_c]],
                dim=1,
            )
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        ],
        dim=0,
    )  # [9*B, 15, h/2, w/2]
    cg_up = F.interpolate(cg_all, size=(h_hr, w_hr), mode="bilinear", align_corners=False).view(9, b, 15, h_hr, w_hr)
    c_up = cg_up[:, :, :12]
    g_up = cg_up[:, :, 12:]
    w = torch.exp(-sharpness * (guide_hr.unsqueeze(0) - g_up).abs().mean(dim=2, keepdim=True))
    return (c_up * w).sum(dim=0) / (w.sum(dim=0) + 1e-6)


def extract_context_patch_rgb(
    full_hr_u8: np.ndarray,
    x: int,
    y: int,
    tile_size: int = 512,
    halo: int = 32,
) -> np.ndarray:
    """Slice exact (tile_size + 2*halo) context crop from full frame using real neighboring pixels (+ reflect only at frame edge)."""
    H, W = full_hr_u8.shape[:2]
    x0, y0 = x - halo, y - halo
    x1, y1 = x + tile_size + halo, y + tile_size + halo
    pl = max(0, -x0); pt = max(0, -y0)
    pr = max(0, x1 - W); pb = max(0, y1 - H)
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x1), min(H, y1)
    patch = full_hr_u8[cy0:cy1, cx0:cx1]
    if pl or pt or pr or pb:
        patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, cv2.BORDER_REFLECT_101)
    return patch


# ---------------------------------------------------------------------------
# Main Production GPU Cleaner Engine
# ---------------------------------------------------------------------------

@contextmanager
def _cudnn_benchmark_scope(enabled: bool):
    """Enable cuDNN autotuning strictly inside fixed-shape cleaner calls without leaking to variable-shape aligner!"""
    if not enabled or not torch.cuda.is_available():
        yield
        return
    prev = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = True
    try:
        yield
    finally:
        torch.backends.cudnn.benchmark = prev


class CelEngineCleaner:
    """Unified GPU-Native HR Cleaner:
      - Default (`backend="celpurify"`, `color_matcher="celcolor"`): 100% Self-Contained Portable
        CelPurify-T V2-Prod (3.83M, T<=9) -> Whole-Frame CelColor V2.6 (2.11M, 4.04 MB) -> V6.0 Surgical Optical De-Fringe!
      - Optional Legacy (`backend="legacy"` / `color_matcher="bgcc"`): GateRV3 -> FastPrism576 -> Whole-Frame BGCCv4.
    """

    def __init__(
        self,
        device: str | torch.device = "cuda",
        tile_size: int = 512,
        halo: int = 32,
        prism_crf: float = 20.0,
        compile_models: bool = True,
        denoise_batch: int = 2,
        defringe: bool = True,
        defringe_strength: float = 0.80,
        n_tiles_hint: int = 0,
        backend: str = "celpurify",
        celpurify_weights: Path | str | None = None,
        temporal_frames: int = 9,
        use_bgcc: bool = True,
        color_matcher: str = "celcolor",
        celcolor_weights: Path | str | None = None,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tile_size = int(tile_size)
        self.halo = int(halo)
        self.ctx_size = self.tile_size + 2 * self.halo
        self.prism_crf = float(prism_crf)
        self.denoise_batch = max(1, int(denoise_batch))
        self.defringe = bool(defringe)
        self.defringe_strength = float(defringe_strength)
        self.backend = str(backend).lower()
        assert self.backend in ("celpurify", "legacy"), f"Unknown cleaner backend: {backend}"
        self.temporal_frames = max(1, min(9, int(temporal_frames)))
        cm = str(color_matcher).lower()
        if not bool(use_bgcc):
            cm = "none"
        assert cm in ("celcolor", "bgcc", "none"), f"Unknown color_matcher: {color_matcher}"
        self.color_matcher = cm
        self.use_bgcc = cm != "none"
        self.compiled = False
        self._use_graphs = False
        self.celpurify: CelPurifyV2 | None = None
        self.celcolor: CelColor | None = None
        self._cp_fn = None
        self._cp_graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}
        self.denoiser = None
        self.prism = None
        self.bgcc = None

        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            _INDUCTOR_CACHE.mkdir(parents=True, exist_ok=True)
            _TRITON_CACHE.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_INDUCTOR_CACHE))
            os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
            os.environ.setdefault("TRITON_CACHE_DIR", str(_TRITON_CACHE))

        if self.backend == "celpurify":
            t0 = time.perf_counter()
            self.celpurify = load_celpurify_v2(
                weights_path=celpurify_weights, device=self.device, fp16=(self.device.type == "cuda")
            )
            if self.color_matcher == "celcolor":
                self.celcolor = load_celcolor(
                    weights_path=celcolor_weights, device=self.device, fp16=False
                )
            elif self.color_matcher == "bgcc":
                try:
                    vsr = _import_vsr_dataset_creator()
                    self.bgcc = vsr["load_bgcc"](vsr["BGCC_WEIGHTS"], self.device)
                    for p in self.bgcc.parameters():
                        p.requires_grad_(False)
                except ModuleNotFoundError:
                    print("[CelEngineCleaner] VSR-Dataset-Creator not found; continuing with CelPurify-T V2 without BGCCv4.", flush=True)
                    self.bgcc = None

            # Always use Portable Eager CUDAGraph (0s compile, 2.90 ms/tile T=1, 4.30 ms/tile T=9,
            # 100% hardware-agnostic pure PyTorch with zero card-specific hypertuning or Triton overhead!).
            self._cp_fn = self.celpurify
            self.compiled = False
            self._cp_batch = 3  # Fixed single graph batch size matching tiles_per_frame=3 (eliminates multi-B cuDNN JIT!)
            self._use_graphs = self.device.type == "cuda"
            mode_tag = "Compiled+CUDAGraph" if self.compiled else ("Eager CUDAGraph" if self._use_graphs else "CPU Eager")
            cm_tag = (
                " + Whole-Frame CelColor V2.6" if self.celcolor is not None
                else (" + Whole-Frame BGCCv4" if self.bgcc is not None else " (no color match)")
            )
            print(
                f"[CelEngineCleaner] CelPurify-T V2-Prod ({mode_tag}, T<={self.temporal_frames}{cm_tag}) "
                f"ready in {time.perf_counter()-t0:.2f}s",
                flush=True,
            )
            return

        # Legacy backend: lazily import optional VSR-Dataset-Creator (GateRV3 + FastPrism576 + optional BGCCv4/CelColor)
        vsr = _import_vsr_dataset_creator()
        den_wrap = vsr["load_denoiser"](vsr["DENOISE_WEIGHTS"], self.device, fp16=True)
        pri_wrap = vsr["load_prism"](vsr["PRISM_WEIGHTS"], self.device, fp16=True)
        if self.color_matcher == "celcolor":
            self.celcolor = load_celcolor(
                weights_path=celcolor_weights, device=self.device, fp16=False
            )
        elif self.color_matcher == "bgcc":
            self.bgcc = vsr["load_bgcc"](vsr["BGCC_WEIGHTS"], self.device)
            for p in self.bgcc.parameters():
                p.requires_grad_(False)

        self.denoiser = _patch_gaterv3_zero_break(den_wrap.module, vsr["GateAttention"]).eval()
        self.prism = FastPrism576(
            pri_wrap.module,
            tile_size=self.tile_size,
            halo=self.halo,
            dtype=torch.float16,
            conv_trans_cls=vsr["ConvTransBlock"],
        ).to(self.device).eval()
        # Convert FastPrism576 4D conv weights to NHWC (channels_last) -> native Tensor Cores + zero permute copies!
        for m in self.prism.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
        for m in (self.denoiser, self.prism):
            for p in m.parameters():
                p.requires_grad_(False)

        self._crf_plane_1 = torch.full(
            (1, 1, self.ctx_size, self.ctx_size),
            self.prism_crf / 51.0,
            device=self.device,
            dtype=torch.float16,
        )

        if self.device.type == "cuda":
            want_compile = bool(compile_models) and (n_tiles_hint <= 0 or n_tiles_hint >= 600)
            self._init_cuda_graphs(compile_prism=want_compile)

    def _init_cuda_graphs(self, compile_prism: bool = True) -> None:
        with _cudnn_benchmark_scope(True):
            try:
                t0 = time.perf_counter()
                self._den_in = torch.zeros(
                    (self.denoise_batch, 3, self.ctx_size, self.ctx_size),
                    device=self.device, dtype=torch.float16,
                )
                self._pri_in = torch.zeros(
                    (1, 4, self.ctx_size, self.ctx_size),
                    device=self.device, dtype=torch.float16,
                ).to(memory_format=torch.channels_last)
                self._pri_in[:, 3:4].fill_(self.prism_crf / 51.0)

                pri_fn = torch.compile(self.prism, mode="default", fullgraph=True) if compile_prism else self.prism
                with torch.inference_mode():
                    # Warmup runs pick optimal cuDNN-9 Tensor-Core algorithms & populate/load Triton cache!
                    for _ in range(3):
                        self.denoiser(self._den_in)
                    for _ in range(3):
                        pri_fn(self._pri_in)
                    torch.cuda.synchronize()

                    # Capture explicit static CUDA Graphs (zero Python/dispatcher overhead on replay!)
                    self._g_den = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self._g_den):
                        self._den_out = self.denoiser(self._den_in)

                    self._g_pri = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self._g_pri):
                        self._pri_out = pri_fn(self._pri_in)
                    torch.cuda.synchronize()

                self.compiled = bool(compile_prism)
                self._use_graphs = True
                mode_tag = "Compiled Triton+CUDAGraph" if compile_prism else "Eager CUDAGraph"
                print(
                    f"[CelEngineCleaner] {mode_tag} ready in {time.perf_counter()-t0:.1f}s "
                    f"(GateRV3 EagerGraph B={self.denoise_batch}, FastPrism576 NHWC B=1, Whole-Frame Batched BGCCv4 FP16)",
                    flush=True,
                )
            except Exception as exc:
                print(f"[CelEngineCleaner] CUDAGraph/Triton init fallback to fast eager ({exc})", flush=True)
                self.compiled = False
                self._use_graphs = False

    @torch.inference_mode()
    def extract_whole_frame_color_context(
        self,
        full_hr_u8: np.ndarray | None,
        full_lr_u8: np.ndarray | None,
        fh_t: torch.Tensor | None = None,
        fl_t: torch.Tensor | None = None,
    ) -> WholeFrameColorContext | CelColorContext:
        """Compute whole-frame CelColor V2.6 (or legacy BGCCv4) color grade context ONCE per aligned frame (~8-10 ms!)."""
        if fh_t is None:
            assert full_hr_u8 is not None
            fh_t = torch.from_numpy(np.ascontiguousarray(full_hr_u8)).to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
        if fl_t is None:
            assert full_lr_u8 is not None
            fl_t = torch.from_numpy(np.ascontiguousarray(full_lr_u8)).to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
        if self.celcolor is not None:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
                return self.celcolor.extract_whole_frame_context(fh_t, fl_t)
        H_f, W_f = int(fh_t.shape[2]), int(fh_t.shape[3])
        ph, pw = (4 - H_f % 4) % 4, (4 - W_f % 4) % 4
        bg = self.bgcc

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
            # Upscale LR to exact (H_f, W_f) FIRST, then reflect-pad BOTH identically so pixels align 1:1!
            lr_up = F.interpolate(fl_t, size=(H_f, W_f), mode="bicubic", align_corners=False)
            if ph or pw:
                fh_p = F.pad(fh_t, (0, pw, 0, ph), mode="reflect")
                lr_up = F.pad(lr_up, (0, pw, 0, ph), mode="reflect")
            else:
                fh_p = fh_t
            hl, he, le = bg.stats.luma(fh_p), bg.stats.edge_map(fh_p), bg.stats.edge_map(lr_up)
            x = torch.cat([fh_p, lr_up, lr_up - fh_p, hl, he, le, (le - he).abs()], dim=1)
            ev = bg.enc2(bg.down2(bg.enc1(bg.down1(bg.enc0(x)))))
            rel = torch.sigmoid(bg.reliability_head(ev))
            pooled = (ev * rel).sum(dim=(2, 3)) / (rel.sum(dim=(2, 3)) + 1e-4)
            hr_base = bg.global_align(pooled, fh_p)
            obs = F.interpolate(lr_up - hr_base, size=ev.shape[-2:], mode="bilinear", align_corners=False)
            kv = torch.cat([ev, obs], dim=1)
            h2, w2 = fh_p.shape[2] // 2, fh_p.shape[3] // 2
            d2_up_full = bg.dec4_up(F.interpolate(bg.dec4(kv), size=(h2, w2), mode="bilinear", align_corners=False))

            pos_kv = F.interpolate(bg.router.pos, size=kv.shape[-2:], mode="bilinear", align_corners=False)
            k = (bg.router.to_k(kv) + pos_kv).flatten(2)
            v = bg.router.to_v(kv).flatten(2).transpose(1, 2)
            log_rel = torch.log(rel.flatten(2) + 1e-4)
            slots = bg.router.slots.expand(1, -1, -1)
            scale_r = 1.0 / math.sqrt(bg.router.slot_dim)
            slot_vals = torch.bmm(torch.softmax(torch.bmm(slots, k) * scale_r + log_rel, dim=-1), v)
            pos_full_q = F.interpolate(bg.router.pos, size=(h2, w2), mode="bilinear", align_corners=False)

        return WholeFrameColorContext(
            pooled=pooled, slot_vals=slot_vals, pos_full_q=pos_full_q, d2_up_full=d2_up_full, frame_h=H_f, frame_w=W_f
        )

    @torch.inference_mode()
    def _run_celpurify_burst(self, burst_ctx_01: torch.Tensor) -> torch.Tensor:
        """Run portable algebraically-fused CelPurify-T V2-Prod on [N, T, 3, 576, 576] (or 4D [N, 3, 576, 576]) -> [N, 3, 512, 512] fp32."""
        assert self.celpurify is not None and self._cp_fn is not None
        if burst_ctx_01.ndim == 4:
            burst_ctx_01 = burst_ctx_01.unsqueeze(1)
        N, T, C, H, W = burst_ctx_01.shape
        h0 = self.halo
        ts = self.tile_size
        max_b = self._cp_batch if self.device.type == "cuda" else 1
        outs: list[torch.Tensor] = []

        if self._use_graphs and H == self.ctx_size and W == self.ctx_size:
            with _cudnn_benchmark_scope(True):
                g_key = (max_b, T)
                entry = self._cp_graphs.get(g_key)
                if entry is None:
                    sx = torch.zeros((max_b, T, C, H, W), device=self.device, dtype=torch.float16)
                    for _ in range(3):
                        _ = self._cp_fn(sx)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        sy = self._cp_fn(sx)[:, :, h0 : h0 + ts, h0 : h0 + ts].clamp(0.0, 1.0)
                    torch.cuda.synchronize()
                    entry = (g, sx, sy)
                    self._cp_graphs[g_key] = entry
                g, sx, sy = entry
                for s in range(0, N, max_b):
                    sub = burst_ctx_01[s : s + max_b].to(dtype=torch.float16)
                    n_real = sub.shape[0]
                    sx[:n_real].copy_(sub)
                    if n_real < max_b:
                        sx[n_real:].copy_(sub[-1:].expand(max_b - n_real, -1, -1, -1, -1))
                    g.replay()
                    outs.append(sy[:n_real].float().clone())
            return torch.cat(outs, dim=0)

        with _cudnn_benchmark_scope(self.device.type == "cuda"):
            for s in range(0, N, max_b):
                sub = burst_ctx_01[s : s + max_b]
                if self.device.type == "cuda":
                    sub = sub.half()
                y = self._cp_fn(sub)[:, :, h0 : h0 + ts, h0 : h0 + ts].clamp(0.0, 1.0).float()
                outs.append(y)
        return torch.cat(outs, dim=0)

    @torch.inference_mode()
    def _denoise_and_prism_ctx(self, ctx_batch_01: torch.Tensor) -> torch.Tensor:
        """Run CelPurify-T V2-Prod (default) OR legacy GateRV3 -> FastPrism576 -> [N, 3, 512, 512] fp32."""
        if self.backend == "celpurify":
            return self._run_celpurify_burst(ctx_batch_01)

        N = ctx_batch_01.shape[0]
        db = self.denoise_batch
        den_outs = []
        if self._use_graphs:
            for s in range(0, N, db):
                sub = ctx_batch_01[s : s + db]
                n_real = sub.shape[0]
                self._den_in[:n_real].copy_(sub)
                if n_real < db:
                    self._den_in[n_real:].copy_(sub[-1:].expand(db - n_real, -1, -1, -1))
                self._g_den.replay()
                den_outs.append(self._den_out[:n_real].clamp(0.0, 1.0).clone())
            y_den_all = torch.cat(den_outs, dim=0)  # [N, 3, 576, 576] fp16

            pri_outs = []
            for i in range(N):
                self._pri_in[:, :3].copy_(y_den_all[i : i + 1])
                self._g_pri.replay()
                pri_outs.append(self._pri_out.clamp(0.0, 1.0).float().clone())
            return torch.cat(pri_outs, dim=0)

        with _cudnn_benchmark_scope(self.device.type == "cuda"):
            for s in range(0, N, db):
                y_d = self.denoiser(ctx_batch_01[s : s + db].half())
                den_outs.append(y_d.clamp(0.0, 1.0))
            y_den_all = torch.cat(den_outs, dim=0)
            pri_outs = []
            for i in range(N):
                x_p = torch.cat([y_den_all[i : i + 1], self._crf_plane_1], dim=1).to(memory_format=torch.channels_last)
                y_p = self.prism(x_p)
                pri_outs.append(y_p.clamp(0.0, 1.0).float())
            return torch.cat(pri_outs, dim=0)

    @torch.inference_mode()
    def _bgcc_gridfree_batch(
        self,
        hr_512_01: torch.Tensor,       # [N, 3, 512, 512] float32
        lr_256_01: torch.Tensor,       # [N, 3, 256, 256] float32
        wf_ctx: WholeFrameColorContext | CelColorContext | None = None,
        tile_xy: list[tuple[int, int]] | None = None,
    ) -> torch.Tensor:
        """Color match batch via Whole-Frame/Standalone CelColor V2.6 (default, 3.6 ms/tile) or legacy Grid-Free BGCCv4."""
        if self.celcolor is not None:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
                if isinstance(wf_ctx, CelColorContext) and tile_xy is not None:
                    out = self.celcolor.apply_tiles_with_context(hr_512_01, wf_ctx, tile_xy)
                else:
                    out = self.celcolor(hr_512_01, lr_256_01)
            return out.clamp(0.0, 1.0).float()
        if self.bgcc is None:
            return hr_512_01.clamp(0.0, 1.0).float()
        N, _, H, W = hr_512_01.shape
        bg = self.bgcc
        scale_r = 1.0 / math.sqrt(bg.router.slot_dim)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
            hl = bg.stats.luma(hr_512_01)
            he = bg.stats.edge_map(hr_512_01)

            if wf_ctx is not None and tile_xy is not None:
                # Inject WHOLE-FRAME GlobalColorAlign + 32-slot PaletteRouter + 1/2-res evidence (zero monochromatic drift!)
                pooled = wf_ctx.pooled.expand(N, -1)
                hr_base = bg.global_align(pooled, hr_512_01)
                app = bg.app_enc1(bg.app_down(bg.app_enc0(torch.cat([hr_base, hl, he], dim=1))))  # [N, 2f, H/2, W/2]
                h2, w2 = H // 2, W // 2
                max_y2, max_x2 = wf_ctx.pos_full_q.shape[2] - h2, wf_ctx.pos_full_q.shape[3] - w2
                pos_q = torch.cat([
                    wf_ctx.pos_full_q[:, :, max(0, min(max_y2, ty // 2)) : max(0, min(max_y2, ty // 2)) + h2,
                                      max(0, min(max_x2, tx // 2)) : max(0, min(max_x2, tx // 2)) + w2]
                    for tx, ty in tile_xy
                ], dim=0)
                d2_sl = torch.cat([
                    wf_ctx.d2_up_full[:, :, max(0, min(max_y2, ty // 2)) : max(0, min(max_y2, ty // 2)) + h2,
                                      max(0, min(max_x2, tx // 2)) : max(0, min(max_x2, tx // 2)) + w2]
                    for tx, ty in tile_xy
                ], dim=0)
                slots = bg.router.slots.expand(N, -1, -1)
                slot_vals = wf_ctx.slot_vals.expand(N, -1, -1)
                q = (bg.router.to_q(app) + pos_q).flatten(2).transpose(1, 2)
                routed = bg.router.to_out(
                    torch.bmm(torch.softmax(torch.bmm(q, slots.transpose(1, 2)) * scale_r, dim=-1), slot_vals)
                    .transpose(1, 2).reshape(N, bg.router.slot_dim, h2, w2)
                )
                d2 = bg.fuse2(torch.cat([d2_sl, routed, app], dim=1))
            else:
                # Standalone tile mode (no full frame available) — batched FP16 + Grid-Free Bicubic JBU!
                lr_up = F.interpolate(lr_256_01, size=(H, W), mode="bicubic", align_corners=False)
                le = bg.stats.edge_map(lr_up)
                x = torch.cat([hr_512_01, lr_up, lr_up - hr_512_01, hl, he, le, (le - he).abs()], dim=1)
                ev = bg.enc2(bg.down2(bg.enc1(bg.down1(bg.enc0(x)))))
                rel = torch.sigmoid(bg.reliability_head(ev))
                pooled = (ev * rel).sum(dim=(2, 3)) / (rel.sum(dim=(2, 3)) + 1e-4)
                hr_base = bg.global_align(pooled, hr_512_01)
                obs = F.interpolate(lr_up - hr_base, size=ev.shape[-2:], mode="bilinear", align_corners=False)
                kv = torch.cat([ev, obs], dim=1)
                app = bg.app_enc1(bg.app_down(bg.app_enc0(torch.cat([hr_base, hl, he], dim=1))))
                routed = bg.router(kv, app, rel)
                d4 = bg.dec4(kv)
                d2 = F.interpolate(d4, size=app.shape[-2:], mode="bilinear", align_corners=False)
                d2 = bg.fuse2(torch.cat([bg.dec4_up(d2), routed, app], dim=1))

            coeffs = torch.tanh(bg.coeff_head(d2)) * bg.coeff_scale
            guide_lr = F.interpolate(hr_base, size=coeffs.shape[-2:], mode="bilinear", align_corners=False)
            m = _batched_jbu_gpu(coeffs, hr_base, guide_lr, bg.upsampler.sharpness).view(N, 3, 4, H, W)
            hr_aug = torch.cat([hr_base, torch.ones_like(hr_base[:, :1])], dim=1)
            out_coarse = hr_base + (m * hr_aug.unsqueeze(1)).sum(dim=2)
            refine = torch.tanh(bg.refine(torch.cat([out_coarse, hr_512_01, he], dim=1))) * bg.refine_bound
            return (out_coarse + refine).clamp(0.0, 1.0).float()

    @torch.inference_mode()
    def clean_frame_tiles(
        self,
        full_hr_u8: np.ndarray,
        full_lr_u8: np.ndarray,
        tile_xy: list[tuple[int, int]],
        scale: int = 2,
        defringe_params: OpticalDeFringeParams | None = None,
    ) -> list[np.ndarray]:
        """Highest-Quality Mode (GPU-direct single upload for +32 px halo slicing + Whole-Frame BGCCv4 + Optical De-Fringe!)."""
        if not tile_xy:
            return []
        ts = self.tile_size
        h0 = self.halo
        ctx_sz = self.ctx_size
        lr_ts = ts // scale
        fh_t = torch.from_numpy(np.ascontiguousarray(full_hr_u8)).to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
        fl_t = torch.from_numpy(np.ascontiguousarray(full_lr_u8)).to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
        fh_pad = F.pad(fh_t, (h0, h0, h0, h0), mode="reflect")
        ctx_t = torch.cat([fh_pad[:, :, ty : ty + ctx_sz, tx : tx + ctx_sz] for tx, ty in tile_xy], dim=0)
        lr_t = torch.cat([fl_t[:, :, ty // scale : ty // scale + lr_ts, tx // scale : tx // scale + lr_ts] for tx, ty in tile_xy], dim=0)

        wf_ctx = self.extract_whole_frame_color_context(None, None, fh_t=fh_t, fl_t=fl_t) if (self.celcolor is not None or self.bgcc is not None) else None
        pri_512 = self._denoise_and_prism_ctx(ctx_t)
        out_512 = self._bgcc_gridfree_batch(pri_512, lr_t, wf_ctx=wf_ctx, tile_xy=tile_xy)
        if defringe_params is not None and defringe_params.active:
            out_512 = apply_optical_defringe_batch_gpu(out_512, defringe_params)
        out_u8 = (out_512.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        return [out_u8[i] for i in range(len(tile_xy))]

    @torch.inference_mode()
    def clean_frame_tiles_temporal(
        self,
        full_hr_u8: np.ndarray,
        full_lr_u8: np.ndarray,
        tile_xy: list[tuple[int, int]],
        burst_hr: dict[int, np.ndarray] | None,
        chosen_hr: int,
        grid_norm_full: torch.Tensor,
        trim_box: tuple[int, int, int, int],
        scale: int = 2,
        max_frames: int | None = None,
        nv12_hw: tuple[int, int] | None = None,
        hr_bt709: bool = True,
        hr_full_range: bool = False,
        defringe_params: OpticalDeFringeParams | None = None,
    ) -> tuple[list[np.ndarray], int]:
        """Tile-Only Multi-Frame Temporal Cleaning (up to T=9 surrounding Blu-ray frames warped ONLY at the tile locations!).

        Runs CelPurify-T V2 directly on aligned [K, T, 3, 576, 576] tile bursts (zero full-frame compute!)
        -> Whole-Frame BGCCv4 -> optional Optical De-Fringe. Returns (list of 512x512 RGB uint8 tiles, T_used).
        """
        if not tile_xy:
            return [], 0
        ts = self.tile_size
        lr_ts = ts // scale
        t_cap = self.temporal_frames if max_frames is None else max(1, min(9, int(max_frames)))

        fh_t = torch.from_numpy(np.ascontiguousarray(full_hr_u8)).to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
        fl_t = torch.from_numpy(np.ascontiguousarray(full_lr_u8)).to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
        lr_t = torch.cat(
            [fl_t[:, :, ty // scale : ty // scale + lr_ts, tx // scale : tx // scale + lr_ts] for tx, ty in tile_xy],
            dim=0,
        )

        burst_ctx, t_used = extract_aligned_tile_bursts_gpu(
            burst_hr=burst_hr,
            chosen_hr=chosen_hr,
            aligned_hr_t=fh_t,
            grid_norm_full=grid_norm_full,
            trim_box=trim_box,
            tile_xy=tile_xy,
            tile_size=ts,
            halo=self.halo,
            max_frames=t_cap,
            nv12_hw=nv12_hw,
            hr_bt709=hr_bt709,
            hr_full_range=hr_full_range,
        )
        wf_ctx = self.extract_whole_frame_color_context(None, None, fh_t=fh_t, fl_t=fl_t) if (self.celcolor is not None or self.bgcc is not None) else None
        clean_512 = self._run_celpurify_burst(burst_ctx)
        out_512 = self._bgcc_gridfree_batch(clean_512, lr_t, wf_ctx=wf_ctx, tile_xy=tile_xy)
        if defringe_params is not None and defringe_params.active:
            out_512 = apply_optical_defringe_batch_gpu(out_512, defringe_params)
        out_u8 = (out_512.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        return [out_u8[i] for i in range(len(tile_xy))], t_used

    @torch.inference_mode()
    def clean_frames_batch(
        self,
        frame_items: list[tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]],
        scale: int = 2,
        defringe_params: OpticalDeFringeParams | None = None,
    ) -> list[list[np.ndarray]]:
        """Batch GateRV3 across multiple frames at 100% B=2 utilization + single-upload GPU context slicing + SDPA FastPrism576!"""
        if not frame_items:
            return []
        ts = self.tile_size
        h0 = self.halo
        ctx_sz = self.ctx_size
        lr_ts = ts // scale
        all_ctx_t: list[torch.Tensor] = []
        gpu_frames: list[tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, list[tuple[int, int]]]] = []
        slices: list[tuple[int, int]] = []
        cursor = 0
        for f_hr, f_lr, coords in frame_items:
            if not coords:
                slices.append((cursor, cursor))
                gpu_frames.append((None, None, None, []))
                continue
            fh_t = torch.from_numpy(np.ascontiguousarray(f_hr)).to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
            fl_t = torch.from_numpy(np.ascontiguousarray(f_lr)).to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
            fh_pad = F.pad(fh_t, (h0, h0, h0, h0), mode="reflect")
            for tx, ty in coords:
                all_ctx_t.append(fh_pad[:, :, ty : ty + ctx_sz, tx : tx + ctx_sz])
            lr_t = torch.cat([fl_t[:, :, ty // scale : ty // scale + lr_ts, tx // scale : tx // scale + lr_ts] for tx, ty in coords], dim=0)
            gpu_frames.append((fh_t, fl_t, lr_t, coords))
            slices.append((cursor, cursor + len(coords)))
            cursor += len(coords)

        if cursor == 0:
            return [[] for _ in frame_items]

        ctx_t = torch.cat(all_ctx_t, dim=0)
        del all_ctx_t
        results: list[list[np.ndarray]] = []
        pri_all = self._denoise_and_prism_ctx(ctx_t)  # [M, 3, 512, 512] fp32
        del ctx_t
        for (fh_t, fl_t, lr_t, coords), (s0, s1) in zip(gpu_frames, slices):
            if s0 == s1 or fh_t is None or fl_t is None or lr_t is None:
                results.append([])
                continue
            wf_ctx = self.extract_whole_frame_color_context(None, None, fh_t=fh_t, fl_t=fl_t) if (self.celcolor is not None or self.bgcc is not None) else None
            out_512 = self._bgcc_gridfree_batch(pri_all[s0:s1], lr_t, wf_ctx=wf_ctx, tile_xy=coords)
            del wf_ctx
            if defringe_params is not None and defringe_params.active:
                out_512 = apply_optical_defringe_batch_gpu(out_512, defringe_params)
            out_u8 = (out_512.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
            results.append([out_u8[i] for i in range(len(coords))])
        return results

    @torch.inference_mode()
    def clean_tile_batch(
        self,
        hr_tiles_u8: list[np.ndarray],
        lr_tiles_u8: list[np.ndarray],
        defringe_params: OpticalDeFringeParams | None = None,
    ) -> list[np.ndarray]:
        """Standalone Tile-Folder Mode (no full frame): reflect-pads 512->576 -> GateRV3 -> FastPrism576 -> BGCCv4 -> Optical De-Fringe."""
        if not hr_tiles_u8:
            return []
        hr_t = torch.from_numpy(np.stack(hr_tiles_u8)).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        lr_t = torch.from_numpy(np.stack(lr_tiles_u8)).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        h0 = self.halo
        ctx_t = F.pad(hr_t, (h0, h0, h0, h0), mode="reflect")
        pri_512 = self._denoise_and_prism_ctx(ctx_t)
        out_512 = self._bgcc_gridfree_batch(pri_512, lr_t, wf_ctx=None, tile_xy=None)
        if defringe_params is not None and defringe_params.active:
            out_512 = apply_optical_defringe_batch_gpu(out_512, defringe_params)
        out_u8 = (out_512.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
        return [out_u8[i] for i in range(len(hr_tiles_u8))]

    def clean_records(
        self,
        records: list[dict],
        resume: bool = True,
        batch_size: int = 8,
        hardlink_lr: bool = False,
        scale: int = 2,
        on_progress=None,
        defringe: bool | None = None,
        defringe_strength: float | None = None,
    ) -> dict:
        """Unified overlapped CPU-prefetch + GPU mini-chunk cleaner + Stage 3.5 Auto-Calibrated Optical De-Fringe + 8-thread atomic PNG writer!

        Each record dict:
          hr: Path, lr: Path, out_hr: Path, out_lr: Path | None,
          full_hr: Path | None, full_lr: Path | None, x: int | None, y: int | None,
          already_cleaned: bool (optional, default False),
          group: str (optional show/episode key for per-title optical de-fringe calibration!)
        """
        import shutil

        t0 = time.perf_counter()
        use_df = self.defringe if defringe is None else bool(defringe)
        df_str = self.defringe_strength if defringe_strength is None else float(defringe_strength)
        n_skip = 0
        n_reused = 0
        by_group: dict[str, list[dict]] = {}

        def _link_or_copy(src: Path, dst: Path, hardlink: bool):
            if src.resolve() == dst.resolve():
                return
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                return
            if hardlink:
                try:
                    dst.hardlink_to(src)
                    return
                except OSError:
                    pass
            shutil.copy2(src, dst)

        def _write_atomic(dst: Path, rgb: np.ndarray, lr_src: Path | None, lr_dst: Path | None):
            assert rgb.shape == (self.tile_size, self.tile_size, 3), f"Expected {(self.tile_size, self.tile_size, 3)}, got {rgb.shape}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".png.part")
            ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if ok:
                tmp.write_bytes(buf.tobytes())
                tmp.replace(dst)
            if lr_src is not None and lr_dst is not None:
                _link_or_copy(lr_src, lr_dst, hardlink_lr)

        def _infer_group(r: dict) -> str:
            if r.get("group"):
                return str(r["group"])
            nm = r["hr"].name
            return nm.split("__")[0] if "__" in nm else "default"

        for r in records:
            out_hr: Path = r["out_hr"]
            out_lr: Path | None = r.get("out_lr")
            if resume and out_hr.exists() and out_hr.stat().st_size >= 1024:
                if out_lr is not None:
                    _link_or_copy(r["lr"], out_lr, hardlink_lr)
                n_skip += 1
                continue
            if r.get("already_cleaned", False):
                _link_or_copy(r["hr"], out_hr, hardlink_lr)
                if out_lr is not None:
                    _link_or_copy(r["lr"], out_lr, hardlink_lr)
                n_reused += 1
                continue
            by_group.setdefault(_infer_group(r), []).append(r)

        n_cleaned = 0
        n_wf_total = 0
        n_st_total = 0
        n_todo = sum(len(v) for v in by_group.values())
        last_prog_t = t0
        writer = ThreadPoolExecutor(max_workers=8)
        wfuts = []
        defringe_report: dict[str, dict] = {}

        def _submit_post_defringe_cached(recs_and_u8: list[tuple[dict, np.ndarray]], df_p: OpticalDeFringeParams | None):
            nonlocal n_cleaned, last_prog_t
            if not recs_and_u8:
                return
            if df_p is not None and df_p.active:
                for s in range(0, len(recs_and_u8), batch_size):
                    sub = recs_and_u8[s : s + batch_size]
                    t = torch.from_numpy(np.stack([im for _, im in sub])).to(self.device).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
                    out_t = apply_optical_defringe_batch_gpu(t, df_p)
                    out_u8 = (out_t.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
                    for (rec, _), img in zip(sub, out_u8):
                        wfuts.append(writer.submit(_write_atomic, rec["out_hr"], img, rec["lr"], rec.get("out_lr")))
                    n_cleaned += len(sub)
            else:
                for rec, img in recs_and_u8:
                    wfuts.append(writer.submit(_write_atomic, rec["out_hr"], img, rec["lr"], rec.get("out_lr")))
                    n_cleaned += 1
            if on_progress is not None and (time.perf_counter() - last_prog_t >= 2.0 or n_cleaned >= n_todo):
                last_prog_t = time.perf_counter()
                on_progress(n_cleaned, n_todo, last_prog_t - t0)

        for grp_name in sorted(by_group.keys()):
            grp_recs = by_group[grp_name]
            full_groups: dict[tuple[Path, Path], list[dict]] = {}
            standalone: list[dict] = []
            for r in grp_recs:
                f_hr, f_lr = r.get("full_hr"), r.get("full_lr")
                if f_hr is not None and f_lr is not None and r.get("x") is not None and r.get("y") is not None and f_hr.exists() and f_lr.exists():
                    full_groups.setdefault((f_hr, f_lr), []).append(r)
                else:
                    standalone.append(r)
            n_wf_total += sum(len(v) for v in full_groups.values())
            n_st_total += len(standalone)

            # ---- Stage 3.5 Auto-Calibration (zero double-cleaning: cal tiles are cached in RAM & written once!) ----
            df_params: OpticalDeFringeParams | None = None
            cal_fkeys_done: set[tuple[Path, Path]] = set()
            cal_st_idx_done: set[int] = set()
            if use_df and grp_recs:
                cal_cached: list[tuple[dict, np.ndarray]] = []
                f_keys_all = sorted(full_groups.keys(), key=lambda k: str(k[0]))
                if f_keys_all:
                    n_pick_f = min(len(f_keys_all), 10)
                    pick_idx = sorted(set(np.linspace(0, len(f_keys_all) - 1, n_pick_f).astype(int).tolist()))
                    cal_fkeys = [f_keys_all[i] for i in pick_idx]
                    cal_fkeys_done = set(cal_fkeys)
                    # Clean calibration frames in mini-batches of batch_size
                    cur_items, cur_keys = [], []
                    cur_nt = 0
                    for fk in cal_fkeys:
                        h_im = cv2.cvtColor(cv2.imread(str(fk[0]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                        l_im = cv2.cvtColor(cv2.imread(str(fk[1]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                        coords = [(int(r["x"]), int(r["y"])) for r in full_groups[fk]]
                        cur_items.append((h_im, l_im, coords))
                        cur_keys.append(fk)
                        cur_nt += len(coords)
                        if cur_nt >= batch_size:
                            outs = self.clean_frames_batch(cur_items, scale=scale, defringe_params=None)
                            for cfk, clist in zip(cur_keys, outs):
                                for r_item, im in zip(full_groups[cfk], clist):
                                    cal_cached.append((r_item, im))
                            cur_items, cur_keys, cur_nt = [], [], 0
                    if cur_items:
                        outs = self.clean_frames_batch(cur_items, scale=scale, defringe_params=None)
                        for cfk, clist in zip(cur_keys, outs):
                            for r_item, im in zip(full_groups[cfk], clist):
                                cal_cached.append((r_item, im))
                elif standalone:
                    n_pick_s = min(len(standalone), 12)
                    pick_idx = sorted(set(np.linspace(0, len(standalone) - 1, n_pick_s).astype(int).tolist()))
                    cal_st_idx_done = set(pick_idx)
                    for s0 in range(0, len(pick_idx), batch_size):
                        sub_i = pick_idx[s0 : s0 + batch_size]
                        b_recs = [standalone[i] for i in sub_i]
                        hs = [cv2.cvtColor(cv2.imread(str(r["hr"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for r in b_recs]
                        ls = [cv2.cvtColor(cv2.imread(str(r["lr"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for r in b_recs]
                        outs = self.clean_tile_batch(hs, ls, defringe_params=None)
                        for r_item, im in zip(b_recs, outs):
                            cal_cached.append((r_item, im))

                if cal_cached:
                    # Subsample evenly up to 12 tiles for fast (~0.35 s) GPU optical calibration
                    if len(cal_cached) > 12:
                        sidx = np.linspace(0, len(cal_cached) - 1, 12).astype(int)
                        cal_samples = [cal_cached[i][1] for i in sidx]
                    else:
                        cal_samples = [im for _, im in cal_cached]
                    df_params = calibrate_optical_defringe_gpu(cal_samples, device=self.device, strength=df_str)
                    defringe_report[grp_name] = df_params.to_dict()
                    print(f"  [DEFRINGE] {grp_name}: {df_params.summary_str()}", flush=True)
                    _submit_post_defringe_cached(cal_cached, df_params)

            # Path A: Remaining Whole-Frame Context + Real +32 px Halo Cleaning
            rem_fkeys = [fk for fk in sorted(full_groups.keys(), key=lambda k: str(k[0])) if fk not in cal_fkeys_done]
            if rem_fkeys:
                f_chunks: list[list[tuple[Path, Path]]] = []
                cur_c: list[tuple[Path, Path]] = []
                cur_n = 0
                for fk in rem_fkeys:
                    cur_c.append(fk)
                    cur_n += len(full_groups[fk])
                    if cur_n >= batch_size:
                        f_chunks.append(cur_c)
                        cur_c, cur_n = [], 0
                if cur_c:
                    f_chunks.append(cur_c)

                def _load_fchunk(keys: list[tuple[Path, Path]]):
                    loaded = []
                    for f_hr, f_lr in keys:
                        h_im = cv2.cvtColor(cv2.imread(str(f_hr), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                        l_im = cv2.cvtColor(cv2.imread(str(f_lr), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                        loaded.append(((f_hr, f_lr), h_im, l_im))
                    return loaded

                with ThreadPoolExecutor(max_workers=2) as pre:
                    next_f = pre.submit(_load_fchunk, f_chunks[0])
                    for ci in range(len(f_chunks)):
                        loaded = next_f.result()
                        if ci + 1 < len(f_chunks):
                            next_f = pre.submit(_load_fchunk, f_chunks[ci + 1])
                        frame_items = [
                            (h_im, l_im, [(int(r["x"]), int(r["y"])) for r in full_groups[fk]])
                            for fk, h_im, l_im in loaded
                        ]
                        cleaned_per_frame = self.clean_frames_batch(frame_items, scale=scale, defringe_params=df_params)
                        for (fk, _, _), cleaned in zip(loaded, cleaned_per_frame):
                            for r, img in zip(full_groups[fk], cleaned):
                                wfuts.append(writer.submit(_write_atomic, r["out_hr"], img, r["lr"], r.get("out_lr")))
                            n_cleaned += len(cleaned)
                        if on_progress is not None and (time.perf_counter() - last_prog_t >= 2.0 or n_cleaned >= n_todo):
                            last_prog_t = time.perf_counter()
                            on_progress(n_cleaned, n_todo, last_prog_t - t0)

            # Path B: Remaining Standalone Batched Tile Cleaning
            rem_st = [r for idx, r in enumerate(standalone) if idx not in cal_st_idx_done]
            if rem_st:
                def _load_batch(b_recs: list[dict]):
                    hs = [cv2.cvtColor(cv2.imread(str(r["hr"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for r in b_recs]
                    ls = [cv2.cvtColor(cv2.imread(str(r["lr"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for r in b_recs]
                    return b_recs, hs, ls

                batches = [rem_st[i : i + batch_size] for i in range(0, len(rem_st), batch_size)]
                with ThreadPoolExecutor(max_workers=2) as pre:
                    next_f = pre.submit(_load_batch, batches[0])
                    for bi in range(len(batches)):
                        b_recs, hs, ls = next_f.result()
                        if bi + 1 < len(batches):
                            next_f = pre.submit(_load_batch, batches[bi + 1])
                        cleaned = self.clean_tile_batch(hs, ls, defringe_params=df_params)
                        for r, img in zip(b_recs, cleaned):
                            wfuts.append(writer.submit(_write_atomic, r["out_hr"], img, r["lr"], r.get("out_lr")))
                        n_cleaned += len(b_recs)
                        if on_progress is not None and (time.perf_counter() - last_prog_t >= 2.0 or n_cleaned >= n_todo):
                            last_prog_t = time.perf_counter()
                            on_progress(n_cleaned, n_todo, last_prog_t - t0)

        for fut in wfuts:
            fut.result()
        writer.shutdown(wait=True)
        dt = time.perf_counter() - t0
        return {
            "total": len(records),
            "cleaned": n_cleaned,
            "reused_already_cleaned": n_reused,
            "skipped_resume": n_skip,
            "whole_frame_context_tiles": n_wf_total,
            "standalone_tiles": n_st_total,
            "color_matcher": self.color_matcher,
            "defringe_enabled": use_df,
            "defringe_strength": df_str,
            "defringe_params": defringe_report,
            "elapsed_sec": round(dt, 2),
            "tiles_per_sec": round(n_cleaned / max(1e-3, dt), 2),
        }

    def clean_folder(
        self,
        hr_dir: Path,
        lr_dir: Path,
        out_hr_dir: Path,
        out_lr_dir: Path | None = None,
        aligned_full_dir: Path | None = None,
        resume: bool = True,
        batch_size: int = 8,
        hardlink_lr: bool = False,
        scale: int = 2,
        on_progress=None,
        defringe: bool | None = None,
        defringe_strength: float | None = None,
    ) -> dict:
        """Ultra-fast overlapped CPU-prefetch + GPU-clean + Stage 3.5 Optical De-Fringe + async atomic PNG writer!

        If `aligned_full_dir` (with `hr/` & `lr/`) exists and tile filenames match `seq_NNNN_f000__xX_yY.png`,
        automatically upgrades to Real +32 px Context Halo + Whole-Frame-Guided BGCCv4 per source frame!
        """
        import re
        out_hr_dir.mkdir(parents=True, exist_ok=True)
        if out_lr_dir is not None:
            out_lr_dir.mkdir(parents=True, exist_ok=True)

        tile_re = re.compile(r"(?:^|__)(seq_\d+_f\d+)__x(\d+)_y(\d+)\.png$", re.IGNORECASE)
        has_full = aligned_full_dir is not None and (aligned_full_dir / "hr").is_dir() and (aligned_full_dir / "lr").is_dir()
        records = []
        for hp in sorted(hr_dir.glob("*.png")):
            lp = lr_dir / hp.name
            if not lp.exists():
                continue
            f_hr = f_lr = None
            tx = ty = None
            if has_full:
                m = tile_re.search(hp.name)
                if m:
                    fstem = m.group(1) + ".png"
                    cand_h, cand_l = aligned_full_dir / "hr" / fstem, aligned_full_dir / "lr" / fstem
                    if cand_h.exists() and cand_l.exists():
                        f_hr, f_lr = cand_h, cand_l
                        tx, ty = int(m.group(2)), int(m.group(3))
            grp = hp.name.split("__")[0] if "__" in hp.name else hr_dir.parent.name
            records.append({
                "hr": hp,
                "lr": lp,
                "out_hr": out_hr_dir / hp.name,
                "out_lr": (out_lr_dir / hp.name) if out_lr_dir is not None else None,
                "full_hr": f_hr,
                "full_lr": f_lr,
                "x": tx,
                "y": ty,
                "group": grp,
            })
        return self.clean_records(
            records,
            resume=resume,
            batch_size=batch_size,
            hardlink_lr=hardlink_lr,
            scale=scale,
            on_progress=on_progress,
            defringe=defringe,
            defringe_strength=defringe_strength,
        )


def defringe_folder_gpu(
    hr_dir: Path,
    out_hr_dir: Path,
    lr_dir: Path | None = None,
    out_lr_dir: Path | None = None,
    device: str = "cuda",
    strength: float = 0.80,
    batch_size: int = 16,
    resume: bool = True,
    hardlink_lr: bool = True,
) -> dict:
    """Standalone GPU Surgical Optical De-Fringe + De-Rim on ANY already-cleaned HR tile folder!

    Does NOT load GateRV3/Prism/BGCCv4 (0s startup!), auto-groups multi-show folders by `prefix__`,
    calibrates per-show optical parameters on GPU (~0.35s/show), and processes at ~200-400 tiles/s (I/O limited).
    Clean shows automatically receive exact copy/hardlink (`0.000%` pixels modified)!
    """
    import shutil

    t0 = time.perf_counter()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    out_hr_dir.mkdir(parents=True, exist_ok=True)
    if out_lr_dir is not None:
        out_lr_dir.mkdir(parents=True, exist_ok=True)

    def _link_or_copy(src: Path, dst: Path):
        if src.resolve() == dst.resolve():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            return
        if hardlink_lr:
            try:
                dst.hardlink_to(src)
                return
            except OSError:
                pass
        shutil.copy2(src, dst)

    def _write_atomic(dst: Path, rgb: np.ndarray, lr_src: Path | None, lr_dst: Path | None):
        tmp = dst.with_suffix(".png.part")
        ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if ok:
            tmp.write_bytes(buf.tobytes())
            tmp.replace(dst)
        if lr_src is not None and lr_dst is not None and lr_src.exists():
            _link_or_copy(lr_src, lr_dst)

    by_group: dict[str, list[Path]] = {}
    all_files = sorted(hr_dir.glob("*.png"))
    for hp in all_files:
        grp = hp.name.split("__")[0] if "__" in hp.name else hr_dir.parent.name
        by_group.setdefault(grp, []).append(hp)

    n_processed = n_clean_copied = n_skipped = 0
    report: dict[str, dict] = {}
    writer = ThreadPoolExecutor(max_workers=8)
    wfuts = []

    for grp in sorted(by_group.keys()):
        files = by_group[grp]
        todo = []
        for hp in files:
            out_p = out_hr_dir / hp.name
            lr_p = (lr_dir / hp.name) if lr_dir is not None else None
            out_lp = (out_lr_dir / hp.name) if out_lr_dir is not None else None
            if resume and out_p.exists() and out_p.stat().st_size >= 1024:
                if lr_p is not None and out_lp is not None and lr_p.exists():
                    _link_or_copy(lr_p, out_lp)
                n_skipped += 1
                continue
            todo.append((hp, out_p, lr_p, out_lp))
        if not todo:
            continue

        # Calibrate per-show optical parameters on up to 12 evenly spaced tiles
        sidx = sorted(set(np.linspace(0, len(files) - 1, min(len(files), 12)).astype(int).tolist()))
        cal_imgs = [cv2.cvtColor(cv2.imread(str(files[i]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for i in sidx]
        params = calibrate_optical_defringe_gpu(cal_imgs, device=dev, strength=strength)
        report[grp] = params.to_dict()
        print(f"  [DEFRINGE] {grp} ({len(todo)} tiles): {params.summary_str()}", flush=True)

        if not params.active:
            for hp, out_p, lr_p, out_lp in todo:
                _link_or_copy(hp, out_p)
                if lr_p is not None and out_lp is not None and lr_p.exists():
                    _link_or_copy(lr_p, out_lp)
                n_clean_copied += 1
            continue

        for s in range(0, len(todo), batch_size):
            batch = todo[s : s + batch_size]
            imgs = [cv2.cvtColor(cv2.imread(str(hp), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for hp, _, _, _ in batch]
            # Group by shape in case mixed sizes exist
            by_hw: dict[tuple[int, int], list[int]] = {}
            for idx, im in enumerate(imgs):
                by_hw.setdefault((im.shape[0], im.shape[1]), []).append(idx)
            for hw, idxs in by_hw.items():
                t = torch.from_numpy(np.stack([imgs[i] for i in idxs])).to(dev).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
                out_t = apply_optical_defringe_batch_gpu(t, params)
                out_u8 = (out_t.permute(0, 2, 3, 1) * 255.0).round().byte().cpu().numpy()
                for local_i, bi in enumerate(idxs):
                    _, out_p, lr_p, out_lp = batch[bi]
                    wfuts.append(writer.submit(_write_atomic, out_p, out_u8[local_i], lr_p, out_lp))
                n_processed += len(idxs)

    for fut in wfuts:
        fut.result()
    writer.shutdown(wait=True)
    dt = time.perf_counter() - t0
    return {
        "total": len(all_files),
        "defringed": n_processed,
        "clean_passthrough": n_clean_copied,
        "skipped_resume": n_skipped,
        "strength": strength,
        "defringe_params": report,
        "elapsed_sec": round(dt, 2),
        "tiles_per_sec": round((n_processed + n_clean_copied) / max(1e-3, dt), 2),
    }
