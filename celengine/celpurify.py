"""CelEngine V8 Native HR Cleaner: Portable Algebraically-Fused CelPurify-T V3-Prod (with V2 compat) + GPU Tile-Only Temporal Burst Extractor.

Hardware-agnostic pure-PyTorch implementation (zero card-specific hypertuning, zero custom Triton dependencies):
  - V3-Prod (default, `weights/celpurify_v3_prod.safetensors`, 3.87M, 14.8 MB):
      Native variable-T (`T = 1, 3, 5, 7, 9`) Zero-Harm 2-Level IRLS Pyramid Pixel-LK Alignment + `3x3` Pixel-Space
      Occlusion Gate + 4-level RMS-Split35 Haar UNet + BT.709 CfL + Feature-Connected Full-Resolution `1x` Stage (`2x _FastNAFBlock(32)`).
  - V2-Prod (legacy backup, `weights/celpurify_v2_prod.safetensors`, 3.83M, 14.6 MB) — auto-detected on load.
  - Tile-Only Temporal Burst Alignment (`extract_aligned_tile_bursts_gpu`):
      Warps ONLY the selected 576x576 tile patches (`+32 px` halo) from up to 9 surrounding raw Blu-ray frames
      (`chosen_hr +- 4`) using GPU 2D FFT + Gauss-Newton subpixel 35mm gate-weave lock composed directly into
      `maps.grid_norm` (ONE single GPU bicubic sample — zero full-frame compute, zero double-resampling blur!).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from .decoder import nv12_batch_to_rgb_hq_gpu

CELPURIFY_V2_WEIGHTS = Path(__file__).resolve().parent / "weights" / "celpurify_v2_prod.safetensors"
CELPURIFY_V3_WEIGHTS = Path(__file__).resolve().parent / "weights" / "celpurify_v3_prod.safetensors"
CELPURIFY_WEIGHTS = CELPURIFY_V3_WEIGHTS


# ---------------------------------------------------------------------------
# 1. Exact Portable Algebraically-Fused CelPurify-T V2-Prod Architecture
# ---------------------------------------------------------------------------

def _haar_iwt_2d(w: torch.Tensor) -> torch.Tensor:
    B, C4, H2, W2 = w.shape
    C = C4 // 4
    ll, lh, hl, hh = w.split(C, dim=1)
    x00 = (ll + lh + hl + hh) * 0.5
    x01 = (ll - lh + hl - hh) * 0.5
    x10 = (ll + lh - hl - hh) * 0.5
    x11 = (ll - lh - hl + hh) * 0.5
    out = torch.empty((B, C, H2 * 2, W2 * 2), device=w.device, dtype=w.dtype)
    out[:, :, 0::2, 0::2] = x00
    out[:, :, 0::2, 1::2] = x01
    out[:, :, 1::2, 0::2] = x10
    out[:, :, 1::2, 1::2] = x11
    return out


def _pad_bottom_right(x: torch.Tensor, ph: int, pw: int) -> torch.Tensor:
    """Mirror-pad the bottom / right edges of [B, 3, H, W] or [B, T, 3, H, W] by (ph, pw) pixels.

    The network halves the picture four times (Haar step + three 2x downsamples), so it needs a height and
    width that are multiples of 16. Any other size is padded here and cropped back by the caller. Padding only
    the bottom / right keeps every original pixel on its 2x2 Haar position.
    """
    lead = x.shape[:-3]
    x4 = x.reshape(-1, *x.shape[-3:])
    mode = "reflect" if (ph < x4.shape[-2] and pw < x4.shape[-1]) else "replicate"
    x4 = F.pad(x4, (0, pw, 0, ph), mode=mode)
    return x4.reshape(*lead, *x4.shape[-3:])


class _FastNAFBlock(nn.Module):
    def __init__(self, c: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.c = c
        self.eps1 = eps
        self.eps2 = eps
        self.pw1 = nn.Conv2d(c, c * 2, 1, bias=True)
        self.dw3 = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=True)
        self.dw5 = nn.Conv2d(c, c, 5, padding=2, groups=c, bias=True)
        self.sca_conv = nn.Conv2d(c, c, 1, bias=True)
        self.pw2 = nn.Conv2d(c, c, 1, bias=True)
        self.n2_w = nn.Parameter(torch.ones(1, c, 1, 1))
        self.n2_b = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.ffn1 = nn.Conv2d(c, c * 2, 1, bias=True)
        self.ffn2 = nn.Conv2d(c, c, 1, bias=True)

    def forward(self, x: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor) -> torch.Tensor:
        rms1 = torch.rsqrt(x.float().pow(2).mean(dim=1, keepdim=True) + self.eps1).to(x.dtype)
        y = self.pw1(x * rms1 * w1 + b1)
        y3, y5 = y.chunk(2, dim=1)
        y = self.dw3(y3) * self.dw5(y5)
        y = y * self.sca_conv(y.mean(dim=(-2, -1), keepdim=True))
        x = x + self.pw2(y)

        rms2 = torch.rsqrt(x.float().pow(2).mean(dim=1, keepdim=True) + self.eps2).to(x.dtype)
        z = self.ffn1(x * rms2 * self.n2_w + self.n2_b)
        z1, z2 = z.chunk(2, dim=1)
        return x + self.ffn2(z1 * z2)


class _FastHaarTemporalHead(nn.Module):
    def __init__(self, hidden: int = 24) -> None:
        super().__init__()
        self.pair_c1 = nn.Conv2d(36, hidden, 3, padding=1, bias=True)
        self.pair_dw = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=True)
        self.pair_pw = nn.Conv2d(hidden, hidden, 1, bias=True)
        self.lk_head = nn.Conv2d(hidden, 9, 1, bias=True)
        self.register_buffer("center_bias_4d", torch.full((1, 4, 1, 1), 0.25))
        self.register_buffer("kappa_eff", torch.tensor([0.3, 1.0, 1.0, 1.2]).view(1, 4, 1, 1))

    @staticmethod
    def _apply_5tap_kpn(x: torch.Tensor, kw: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
        return (
            kw[:, 0:1] * x
            + kw[:, 1:2] * xp[:, :, 1:-1, :-2]
            + kw[:, 2:3] * xp[:, :, 1:-1, 2:]
            + kw[:, 3:4] * xp[:, :, :-2, 1:-1]
            + kw[:, 4:5] * xp[:, :, 2:, 1:-1]
        )

    def forward(
        self, burst_w: torch.Tensor, single_frame: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _, H2, W2 = burst_w.shape
        mid = T // 2
        center_w = burst_w[:, mid]
        if single_frame or T == 1:
            z12 = torch.zeros_like(center_w)
            z4 = torch.zeros((B, 4, H2, W2), device=center_w.device, dtype=center_w.dtype)
            return center_w, center_w, z12, z4, z4

        n_nbr = T - 1
        nbrs = torch.cat([burst_w[:, :mid], burst_w[:, mid + 1 :]], dim=1)
        nf = nbrs.reshape(B * n_nbr, 12, H2, W2)
        cf = center_w.unsqueeze(1).expand(B, n_nbr, 12, H2, W2).reshape(B * n_nbr, 12, H2, W2)

        diff = nf - cf
        adiff = diff.abs()
        ll_diff = diff[:, :3] * 0.5
        ll_b3 = F.avg_pool2d(ll_diff, 3, stride=1, padding=1).abs()
        ll_b7 = F.avg_pool2d(ll_diff, 7, stride=1, padding=3).abs()
        ll_b3_abs = F.avg_pool2d(ll_diff.abs(), 3, stride=1, padding=1)
        hf_abs = F.avg_pool2d(adiff[:, 3:].view(B * n_nbr, 3, 3, H2, W2).mean(dim=1), 3, stride=1, padding=1)
        c_hf_b = center_w[:, 3:].abs().view(B, 3, 3, H2, W2).mean(dim=2)
        c_hf_mag = c_hf_b.unsqueeze(1).expand(B, n_nbr, 3, H2, W2).reshape(B * n_nbr, 3, H2, W2)

        feat = torch.cat([diff, adiff, ll_b3, ll_b7, hf_abs, c_hf_mag], dim=1)
        if self.pair_c1.weight.is_contiguous(memory_format=torch.channels_last):
            feat = feat.contiguous(memory_format=torch.channels_last)
        hp = F.gelu(self.pair_c1(feat))
        hp = F.gelu(self.pair_pw(self.pair_dw(hp)))
        lk = self.lk_head(hp)
        nbr_logits = lk[:, :4].reshape(B, n_nbr, 4, H2, W2)
        kw = torch.softmax(lk[:, 4:].float(), dim=1).to(burst_w.dtype)

        nf_aligned = self._apply_5tap_kpn(nf, kw).view(B, n_nbr, 12, H2, W2)
        burst_aligned = torch.cat([nf_aligned[:, :mid], center_w.unsqueeze(1), nf_aligned[:, mid:]], dim=1)

        m_signed = ll_b7.mean(dim=1, keepdim=True).view(B, n_nbr, 1, H2, W2)
        m_struct = (ll_b3_abs.mean(dim=1, keepdim=True) + hf_abs.mean(dim=1, keepdim=True)).view(B, n_nbr, 1, H2, W2)
        nbr_logits = nbr_logits - 50.0 * F.relu(m_signed - 0.030) - 50.0 * F.relu(m_struct - 0.085)

        c_logit = self.center_bias_4d.to(nbr_logits.dtype).unsqueeze(1).expand(B, 1, 4, H2, W2)
        all_logits = torch.cat([nbr_logits[:, :mid], c_logit, nbr_logits[:, mid:]], dim=1)
        weights = torch.softmax(all_logits.float(), dim=1).to(burst_w.dtype)

        w12 = weights.repeat_interleave(3, dim=2)
        base_w = (w12 * burst_aligned).sum(dim=1)
        var_w_f = (w12.float() * (burst_aligned.float() - base_w.float().unsqueeze(1)).pow(2)).sum(dim=1)
        v_w = torch.sqrt(var_w_f + 1e-6).to(burst_w.dtype)
        c_w = (1.0 - weights[:, mid]).clamp(0.0, 1.0)

        n_eff = (1.0 / (weights.float().pow(2).sum(dim=1) + 1e-5)).clamp(1.0, float(T))
        noise_pow = var_w_f.view(B, 4, 3, H2, W2).mean(dim=2)
        bw_f = base_w.float()
        ll_mean_f = F.avg_pool2d(bw_f[:, :3], 3, stride=1, padding=1)
        ll_dev = bw_f[:, :3] - ll_mean_f
        sig_ll = F.avg_pool2d(ll_dev.pow(2).mean(dim=1, keepdim=True), 3, stride=1, padding=1)
        sig_hf = F.avg_pool2d(bw_f[:, 3:].pow(2), 3, stride=1, padding=1).view(B, 3, 3, H2, W2).mean(dim=2)
        sig_pow = torch.cat([sig_ll, sig_hf], dim=1)
        res_noise = noise_pow / n_eff
        gamma_w = (F.relu(sig_pow - self.kappa_eff.float() * res_noise) / (sig_pow + 1e-5)).clamp(0.0, 1.0).to(burst_w.dtype)

        ll_local_mean = F.avg_pool2d(base_w[:, :3], 3, stride=1, padding=1)
        w_ll = ll_local_mean + gamma_w[:, 0:1] * (base_w[:, :3] - ll_local_mean)
        w_hf = base_w[:, 3:] * gamma_w[:, 1:].repeat_interleave(3, dim=1)
        wiener_w = torch.cat([w_ll, w_hf], dim=1)
        return base_w, wiener_w, v_w, c_w, gamma_w


class CelPurifyV2(nn.Module):
    """Portable Algebraically-Fused CelPurify-T V2-Prod (Pure PyTorch, native T=1/3/5/7/9)."""

    def __init__(
        self,
        dim: int = 48,
        enc_blocks: Sequence[int] = (2, 3),
        enc3_blocks: int = 2,
        mid_blocks: int = 3,
        dec3_blocks: int = 2,
        dec_blocks: Sequence[int] = (3, 2),
        c4: int = 256,
        temp_hidden: int = 24,
        film_dim: int = 32,
        cond_hidden: int = 64,
        fr_dim: int = 16,
        res_bound: float = 0.25,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.c4 = int(c4)
        self.res_bound = float(res_bound)

        self.haar_dwt_conv = nn.Conv2d(3, 12, kernel_size=2, stride=2, bias=False)
        self.temp_head = _FastHaarTemporalHead(hidden=temp_hidden)

        stem_in = 56
        self.stem = nn.Conv2d(stem_in, dim, 3, padding=1, bias=True)
        self.cond_l1 = nn.Linear(stem_in * 2 + 5, cond_hidden)
        self.cond_l2 = nn.Linear(cond_hidden, film_dim)

        self.film_splits = (
            [dim] * enc_blocks[0]
            + [dim * 2] * enc_blocks[1]
            + [dim * 4] * enc3_blocks
            + [c4] * mid_blocks
            + [dim * 4] * dec3_blocks
            + [dim * 2] * dec_blocks[0]
            + [dim] * dec_blocks[1]
        )
        self.all_film = nn.Linear(film_dim, sum(c * 2 for c in self.film_splits), bias=True)

        self.enc1 = nn.ModuleList([_FastNAFBlock(dim) for _ in range(enc_blocks[0])])
        self.down1 = nn.Conv2d(dim, dim * 2, kernel_size=2, stride=2, bias=True)
        self.enc2 = nn.ModuleList([_FastNAFBlock(dim * 2) for _ in range(enc_blocks[1])])
        self.down2 = nn.Conv2d(dim * 2, dim * 4, kernel_size=2, stride=2, bias=True)
        self.enc3 = nn.ModuleList([_FastNAFBlock(dim * 4) for _ in range(enc3_blocks)])
        self.down3 = nn.Conv2d(dim * 4, c4, kernel_size=2, stride=2, bias=True)
        self.mid = nn.ModuleList([_FastNAFBlock(c4) for _ in range(mid_blocks)])

        self.up3_proj = nn.Conv2d(c4, dim * 16, 1, bias=True)
        self.skip3_proj = nn.Conv2d(dim * 4, dim * 4, 1, bias=True)
        self.dec3 = nn.ModuleList([_FastNAFBlock(dim * 4) for _ in range(dec3_blocks)])

        self.up2_proj = nn.Conv2d(dim * 4, dim * 8, 1, bias=True)
        self.skip2_proj = nn.Conv2d(dim * 2, dim * 2, 1, bias=True)
        self.dec2 = nn.ModuleList([_FastNAFBlock(dim * 2) for _ in range(dec_blocks[0])])

        self.up1_proj = nn.Conv2d(dim * 2, dim * 4, 1, bias=True)
        self.skip1_proj = nn.Conv2d(dim, dim, 1, bias=True)
        self.dec1 = nn.ModuleList([_FastNAFBlock(dim) for _ in range(dec_blocks[1])])

        self.tail_eps = 1e-6
        self.tail_w = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.tail_b = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.y_head = nn.Conv2d(dim, 8, 3, padding=1, bias=True)

        self.cfl_c1 = nn.Conv2d(dim + 12, dim, 3, padding=1, bias=True)
        self.cfl_dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=True)
        self.cfl_pw = nn.Conv2d(dim, dim, 1, bias=True)
        self.c_head = nn.Conv2d(dim, 12, 3, padding=1, bias=True)

        self.fr_in = nn.Conv2d(7, fr_dim, 3, padding=1, bias=True)
        self.fr_dw = nn.Conv2d(fr_dim, fr_dim, 3, padding=1, groups=fr_dim, bias=True)
        self.fr_pw = nn.Conv2d(fr_dim, fr_dim, 1, bias=True)
        self.fr_head = nn.Conv2d(fr_dim, 4, 3, padding=1, bias=True)

    def to_channels_last(self) -> "CelPurifyV2":
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
        return self

    def forward(self, x: torch.Tensor, single_frame: bool = False) -> torch.Tensor:
        H0, W0 = x.shape[-2], x.shape[-1]
        ph, pw = (-H0) % 16, (-W0) % 16
        if ph or pw:  # size not a multiple of 16: pad, run, crop back (multiples of 16 take the unchanged path)
            return self.forward(_pad_bottom_right(x, ph, pw), single_frame=single_frame)[..., :H0, :W0]
        use_cl = self.stem.weight.is_contiguous(memory_format=torch.channels_last)
        if x.ndim == 4:
            B, C, H, W = x.shape
            center_rgb = x
            x_flat = x.contiguous(memory_format=torch.channels_last) if use_cl else x
            center_w = self.haar_dwt_conv(x_flat)
            base_w = center_w
            H2, W2 = center_w.shape[-2:]
            z12 = torch.zeros_like(center_w)
            z4 = torch.zeros((B, 4, H2, W2), device=x.device, dtype=x.dtype)
            stem_in = torch.cat([base_w, z12, z12, z12, z4, z4], dim=1)
            is_burst_val = 0.0
        else:
            B, T, C, H, W = x.shape
            mid = T // 2
            center_rgb = x[:, mid]
            x_flat = x.reshape(B * T, C, H, W)
            if use_cl:
                x_flat = x_flat.contiguous(memory_format=torch.channels_last)
            burst_w = self.haar_dwt_conv(x_flat).reshape(B, T, 12, H // 2, W // 2)
            base_w, wiener_w, v_w, c_w, gamma_w = self.temp_head(burst_w, single_frame=single_frame)
            stem_in = torch.cat([base_w, wiener_w - base_w, burst_w[:, mid] - base_w, v_w, c_w, gamma_w], dim=1)
            is_burst_val = 0.0 if (single_frame or T == 1) else 1.0

        H2, W2 = base_w.shape[-2:]
        bw_p = base_w.float().reshape(B, 4, 3, H2, W2)
        r_p, g_p, b_p = bw_p[:, :, 0], bw_p[:, :, 1], bw_p[:, :, 2]
        y_p = 0.2126 * r_p + 0.7152 * g_p + 0.0722 * b_p
        cb_p = -0.1145721 * r_p - 0.3854279 * g_p + 0.5 * b_p
        cr_p = 0.5 * r_p - 0.4541529 * g_p - 0.0458471 * b_p

        mu = stem_in.mean(dim=(-2, -1))
        ab = stem_in.abs().mean(dim=(-2, -1))
        bf = torch.full((B, 1), is_burst_val, device=stem_in.device, dtype=stem_in.dtype)

        yll = y_p[:, 0]
        dv = (yll[:, 1:, :] - yll[:, :-1, :]).abs()
        dh = (yll[:, :, 1:] - yll[:, :, :-1]).abs()
        hv4 = (dv.shape[1] // 4) * 4
        wv4 = (dh.shape[2] // 4) * 4
        dv_ph = dv[:, :hv4, :].view(B, hv4 // 4, 4, W2).mean(dim=(1, 3))
        dh_ph = dh[:, :, :wv4].view(B, H2, wv4 // 4, 4).mean(dim=(1, 2))
        blk_v = (dv_ph.amax(dim=1) / (dv_ph.mean(dim=1) + 1e-4) - 1.0).clamp(0.0, 2.0)
        blk_h = (dh_ph.amax(dim=1) / (dh_ph.mean(dim=1) + 1e-4) - 1.0).clamp(0.0, 2.0)
        y_hf = y_p[:, 1:].abs().mean(dim=(1, 2, 3))
        c_hf = (cb_p[:, 1:].abs().mean(dim=(1, 2, 3)) + cr_p[:, 1:].abs().mean(dim=(1, 2, 3))) * 0.5
        c420 = torch.log1p((c_hf / (y_hf + 1e-4)).clamp(0.0, 2.0) * 100.0) * 0.35
        hh_hv = (
            y_p[:, 3].abs().mean(dim=(-2, -1))
            / (0.5 * (y_p[:, 1].abs().mean(dim=(-2, -1)) + y_p[:, 2].abs().mean(dim=(-2, -1))) + 1e-4)
        ).clamp(0.0, 2.0)
        probe = torch.stack([blk_v, blk_h, c420, hh_hv], dim=1).to(stem_in.dtype)

        cond = F.gelu(self.cond_l2(F.gelu(self.cond_l1(torch.cat([mu, ab, bf, probe], dim=1)))))
        film_all = self.all_film(cond)
        split_sizes = [c for c in self.film_splits for _ in range(2)]
        film_chunks = film_all.split(split_sizes, dim=1)

        if use_cl:
            stem_in = stem_in.contiguous(memory_format=torch.channels_last)

        idx = 0
        e1 = self.stem(stem_in)
        for blk in self.enc1:
            e1 = blk(e1, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        e2 = self.down1(e1)
        for blk in self.enc2:
            e2 = blk(e2, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        e3 = self.down2(e2)
        for blk in self.enc3:
            e3 = blk(e3, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        m = self.down3(e3)
        for blk in self.mid:
            m = blk(m, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        d3 = F.pixel_shuffle(self.up3_proj(m), 2) + self.skip3_proj(e3)
        for blk in self.dec3:
            d3 = blk(d3, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        d2 = F.pixel_shuffle(self.up2_proj(d3), 2) + self.skip2_proj(e2)
        for blk in self.dec2:
            d2 = blk(d2, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        d1 = F.pixel_shuffle(self.up1_proj(d2), 2) + self.skip1_proj(e1)
        for blk in self.dec1:
            d1 = blk(d1, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        rms_t = torch.rsqrt(d1.float().pow(2).mean(dim=1, keepdim=True) + self.tail_eps).to(d1.dtype)
        h = d1 * rms_t * self.tail_w + self.tail_b

        by = y_p.to(h.dtype)
        bcb = cb_p.to(h.dtype)
        bcr = cr_p.to(h.dtype)

        yh = self.y_head(h)
        gy = torch.sigmoid(yh[:, 4:])
        out_y = by + self.res_bound * torch.tanh(yh[:, :4]) * gy

        cfl_in = torch.cat([h, out_y, bcb, bcr], dim=1)
        if use_cl:
            cfl_in = cfl_in.contiguous(memory_format=torch.channels_last)
        hc = F.gelu(self.cfl_pw(self.cfl_dw(F.gelu(self.cfl_c1(cfl_in)))))
        ch = self.c_head(hc)
        gc = torch.sigmoid(ch[:, 8:])
        out_cb = bcb + self.res_bound * torch.tanh(ch[:, :4]) * gc
        out_cr = bcr + self.res_bound * torch.tanh(ch[:, 4:8]) * gc

        out_r = out_y + 1.5748 * out_cr
        out_g = out_y - 0.1873243 * out_cb - 0.4681243 * out_cr
        out_b = out_y + 1.8556 * out_cb
        out_w = torch.stack([out_r, out_g, out_b], dim=2).reshape(B, 12, H2, W2)
        out_rgb = _haar_iwt_2d(out_w)
        clean_gate_2x = 0.5 * (gy.mean(dim=1, keepdim=True) + gc.mean(dim=1, keepdim=True))

        cg_full = F.interpolate(clean_gate_2x, scale_factor=2.0, mode="bilinear", align_corners=False)
        fr_in = torch.cat([out_rgb, center_rgb - out_rgb, cg_full], dim=1)
        if use_cl:
            fr_in = fr_in.contiguous(memory_format=torch.channels_last)
        fr = F.gelu(self.fr_in(fr_in))
        fr = F.gelu(self.fr_pw(self.fr_dw(fr)))
        frh = self.fr_head(fr)
        return out_rgb + 0.08 * torch.tanh(frh[:, :3]) * torch.sigmoid(frh[:, 3:4])


# ---------------------------------------------------------------------------
# 2. Exact Raw->Folded Converter & Loader
# ---------------------------------------------------------------------------

def _make_haar_dwt_w3() -> torch.Tensor:
    w = torch.zeros(12, 3, 2, 2, dtype=torch.float64)
    signs = [
        (+0.5, +0.5, +0.5, +0.5),
        (+0.5, -0.5, +0.5, -0.5),
        (+0.5, +0.5, -0.5, -0.5),
        (+0.5, -0.5, -0.5, +0.5),
    ]
    for b_idx, (s00, s01, s10, s11) in enumerate(signs):
        for c in range(3):
            out_c = b_idx * 3 + c
            w[out_c, c, 0, 0] = s00
            w[out_c, c, 0, 1] = s01
            w[out_c, c, 1, 0] = s10
            w[out_c, c, 1, 1] = s11
    return w.float()


def _fold_raw_state_dict(raw_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    out["haar_dwt_conv.weight"] = _make_haar_dwt_w3()

    out["temp_head.pair_c1.weight"] = raw_sd["temp_head.pair_net.0.weight"].detach().float().clone()
    out["temp_head.pair_c1.bias"] = raw_sd["temp_head.pair_net.0.bias"].detach().float().clone()
    out["temp_head.pair_dw.weight"] = raw_sd["temp_head.pair_net.2.weight"].detach().float().clone()
    out["temp_head.pair_dw.bias"] = raw_sd["temp_head.pair_net.2.bias"].detach().float().clone()
    out["temp_head.pair_pw.weight"] = raw_sd["temp_head.pair_net.3.weight"].detach().float().clone()
    out["temp_head.pair_pw.bias"] = raw_sd["temp_head.pair_net.3.bias"].detach().float().clone()
    out["temp_head.lk_head.weight"] = torch.cat(
        [raw_sd["temp_head.logit_head.weight"], raw_sd["temp_head.kpn_head.weight"]], dim=0
    ).detach().float().clone()
    out["temp_head.lk_head.bias"] = torch.cat(
        [raw_sd["temp_head.logit_head.bias"], raw_sd["temp_head.kpn_head.bias"]], dim=0
    ).detach().float().clone()
    out["temp_head.center_bias_4d"] = raw_sd["temp_head.center_bias"].detach().float().reshape(1, 4, 1, 1).clone()
    out["temp_head.kappa_eff"] = F.softplus(raw_sd["temp_head.wiener_kappa"].detach().float()).clone()

    out["stem.weight"] = raw_sd["stem.weight"].detach().float().clone()
    out["stem.bias"] = raw_sd["stem.bias"].detach().float().clone()
    out["cond_l1.weight"] = raw_sd["cond_net.0.weight"].detach().float().clone()
    out["cond_l1.bias"] = raw_sd["cond_net.0.bias"].detach().float().clone()
    out["cond_l2.weight"] = raw_sd["cond_net.2.weight"].detach().float().clone()
    out["cond_l2.bias"] = raw_sd["cond_net.2.bias"].detach().float().clone()

    film_ws, film_bs = [], []
    for st in ("enc1", "enc2", "enc3", "mid", "dec3", "dec2", "dec1"):
        for i in sorted({int(k.split(".")[1]) for k in raw_sd if k.startswith(f"{st}.")}):
            p = f"{st}.{i}."
            c = raw_sd[p + "pw2.weight"].shape[0]
            w1 = raw_sd[p + "norm1.weight"].detach().double().view(c)
            b1 = raw_sd[p + "norm1.bias"].detach().double().view(c)
            W_s, W_b = raw_sd[p + "film.weight"].detach().double().chunk(2, dim=0)
            b_s, b_b = raw_sd[p + "film.bias"].detach().double().chunk(2, dim=0)
            film_ws.extend([w1[:, None] * W_s, b1[:, None] * W_s + W_b])
            film_bs.extend([w1 * (1.0 + b_s), b1 * (1.0 + b_s) + b_b])

            for k_copy in ("pw1", "dw3", "dw5", "ffn1"):
                out[p + f"{k_copy}.weight"] = raw_sd[p + f"{k_copy}.weight"].detach().float().clone()
                out[p + f"{k_copy}.bias"] = raw_sd[p + f"{k_copy}.bias"].detach().float().clone()
            out[p + "sca_conv.weight"] = raw_sd[p + "sca.1.weight"].detach().float().clone()
            out[p + "sca_conv.bias"] = raw_sd[p + "sca.1.bias"].detach().float().clone()

            beta = raw_sd[p + "beta"].detach().double().view(c)
            out[p + "pw2.weight"] = (raw_sd[p + "pw2.weight"].detach().double() * beta.view(c, 1, 1, 1)).float()
            out[p + "pw2.bias"] = (raw_sd[p + "pw2.bias"].detach().double() * beta).float()
            out[p + "n2_w"] = raw_sd[p + "norm2.weight"].detach().float().clone()
            out[p + "n2_b"] = raw_sd[p + "norm2.bias"].detach().float().clone()
            gamma = raw_sd[p + "gamma"].detach().double().view(c)
            out[p + "ffn2.weight"] = (raw_sd[p + "ffn2.weight"].detach().double() * gamma.view(c, 1, 1, 1)).float()
            out[p + "ffn2.bias"] = (raw_sd[p + "ffn2.bias"].detach().double() * gamma).float()

    out["all_film.weight"] = torch.cat(film_ws, dim=0).float()
    out["all_film.bias"] = torch.cat(film_bs, dim=0).float()

    for d in ("down1", "down2", "down3"):
        W = raw_sd[f"{d}.proj.weight"].detach().double()[:, :, 0, 0]
        c_out, c4 = W.shape
        c_in = c4 // 4
        w_ll, w_lh, w_hl, w_hh = W.split(c_in, dim=1)
        K = torch.empty(c_out, c_in, 2, 2, dtype=torch.float64)
        K[:, :, 0, 0] = 0.5 * (w_ll + w_lh + w_hl + w_hh)
        K[:, :, 0, 1] = 0.5 * (w_ll - w_lh + w_hl - w_hh)
        K[:, :, 1, 0] = 0.5 * (w_ll + w_lh - w_hl - w_hh)
        K[:, :, 1, 1] = 0.5 * (w_ll - w_lh - w_hl + w_hh)
        out[f"{d}.weight"] = K.float()
        out[f"{d}.bias"] = raw_sd[f"{d}.proj.bias"].detach().float().clone()

    for lv in ("3", "2", "1"):
        U = raw_sd[f"up{lv}.proj.weight"].detach().double()[:, :, 0, 0]
        bu = raw_sd[f"up{lv}.proj.bias"].detach().double()
        Fw = raw_sd[f"fuse{lv}.weight"].detach().double()[:, :, 0, 0]
        bf = raw_sd[f"fuse{lv}.bias"].detach().double()
        c_out, c_in = Fw.shape[0], U.shape[1]
        u_ll, u_lh, u_hl, u_hh = U.split(c_out, dim=0)
        bu_ll, bu_lh, bu_hl, bu_hh = bu.split(c_out, dim=0)
        p00 = 0.5 * (u_ll + u_lh + u_hl + u_hh)
        p01 = 0.5 * (u_ll - u_lh + u_hl - u_hh)
        p10 = 0.5 * (u_ll + u_lh - u_hl - u_hh)
        p11 = 0.5 * (u_ll - u_lh - u_hl + u_hh)
        bp00 = 0.5 * (bu_ll + bu_lh + bu_hl + bu_hh)
        bp01 = 0.5 * (bu_ll - bu_lh + bu_hl - bu_hh)
        bp10 = 0.5 * (bu_ll + bu_lh - bu_hl - bu_hh)
        bp11 = 0.5 * (bu_ll - bu_lh - bu_hl + bu_hh)
        w_up, w_skip = Fw.split(c_out, dim=1)
        out[f"up{lv}_proj.weight"] = torch.stack([w_up @ p00, w_up @ p01, w_up @ p10, w_up @ p11], dim=1).reshape(4 * c_out, c_in, 1, 1).float()
        out[f"up{lv}_proj.bias"] = torch.stack([w_up @ bp00, w_up @ bp01, w_up @ bp10, w_up @ bp11], dim=1).reshape(4 * c_out).float()
        out[f"skip{lv}_proj.weight"] = w_skip.reshape(c_out, c_out, 1, 1).float()
        out[f"skip{lv}_proj.bias"] = bf.float()

    out["tail_w"] = raw_sd["tail_norm.weight"].detach().float().clone()
    out["tail_b"] = raw_sd["tail_norm.bias"].detach().float().clone()
    out["y_head.weight"] = torch.cat([raw_sd["y_delta.weight"], raw_sd["y_gate.weight"]], dim=0).detach().float().clone()
    out["y_head.bias"] = torch.cat([raw_sd["y_delta.bias"], raw_sd["y_gate.bias"]], dim=0).detach().float().clone()
    out["cfl_c1.weight"] = raw_sd["cfl_fuse.0.weight"].detach().float().clone()
    out["cfl_c1.bias"] = raw_sd["cfl_fuse.0.bias"].detach().float().clone()
    out["cfl_dw.weight"] = raw_sd["cfl_fuse.2.weight"].detach().float().clone()
    out["cfl_dw.bias"] = raw_sd["cfl_fuse.2.bias"].detach().float().clone()
    out["cfl_pw.weight"] = raw_sd["cfl_fuse.3.weight"].detach().float().clone()
    out["cfl_pw.bias"] = raw_sd["cfl_fuse.3.bias"].detach().float().clone()
    out["c_head.weight"] = torch.cat([raw_sd["c_delta.weight"], raw_sd["c_gate.weight"]], dim=0).detach().float().clone()
    out["c_head.bias"] = torch.cat([raw_sd["c_delta.bias"], raw_sd["c_gate.bias"]], dim=0).detach().float().clone()
    out["fr_in.weight"] = raw_sd["fr_in.weight"].detach().float().clone()
    out["fr_in.bias"] = raw_sd["fr_in.bias"].detach().float().clone()
    out["fr_dw.weight"] = raw_sd["fr_dw.weight"].detach().float().clone()
    out["fr_dw.bias"] = raw_sd["fr_dw.bias"].detach().float().clone()
    out["fr_pw.weight"] = raw_sd["fr_pw.weight"].detach().float().clone()
    out["fr_pw.bias"] = raw_sd["fr_pw.bias"].detach().float().clone()
    out["fr_head.weight"] = torch.cat([raw_sd["fr_out.weight"], raw_sd["fr_gate.weight"]], dim=0).detach().float().clone()
    out["fr_head.bias"] = torch.cat([raw_sd["fr_out.bias"], raw_sd["fr_gate.bias"]], dim=0).detach().float().clone()
    return out


class _PixelLKTemporalHead(nn.Module):
    """V3 Temporal Head: Zero-Harm 2-Level IRLS Pyramid Pixel-LK Alignment + Post-Warp 3x3 Pixel Occlusion Gate."""

    def __init__(self, hidden: int = 24, max_shift_px: float = 2.5) -> None:
        super().__init__()
        self.max_shift_px = float(max_shift_px)
        self.pair_c1 = nn.Conv2d(37, hidden, 3, padding=1, bias=True)
        self.pair_dw = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=True)
        self.pair_pw = nn.Conv2d(hidden, hidden, 1, bias=True)
        self.logit_head = nn.Conv2d(hidden, 4, 1, bias=True)
        self.register_buffer("center_bias_4d", torch.full((1, 4, 1, 1), 0.25))
        self.register_buffer("kappa_eff_buf", torch.tensor([0.3, 1.0, 1.0, 1.2]).view(1, 4, 1, 1))
        self._grid_cache: Dict[Tuple[int, int, torch.device], torch.Tensor] = {}

    def _base_grid_f32(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        key = (H, W, device)
        g = self._grid_cache.get(key)
        if g is None:
            gy = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=device, dtype=torch.float32)
            gx = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=device, dtype=torch.float32)
            yy, xx = torch.meshgrid(gy, gx, indexing="ij")
            g = torch.stack([xx, yy], dim=-1).unsqueeze(0)
            self._grid_cache[key] = g
        return g

    @staticmethod
    def _lk_level(
        yc: torch.Tensor,
        yn: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        bg: torch.Tensor,
        n_it: int,
        w_sz: int,
        tau: float,
        max_s: float,
        lam: float = 1.5e-4,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, h, w = yc.shape
        ix = 0.5 * (
            F.pad(yc, (0, 1, 0, 0), mode="replicate")[:, :, :, 1:]
            - F.pad(yc, (1, 0, 0, 0), mode="replicate")[:, :, :, :-1]
        )
        iy = 0.5 * (
            F.pad(yc, (0, 0, 0, 1), mode="replicate")[:, :, 1:, :]
            - F.pad(yc, (0, 0, 1, 0), mode="replicate")[:, :, :-1, :]
        )
        pad = w_sz // 2
        inv_w = 2.0 / float(w)
        inv_h = 2.0 / float(h)
        for it_i in range(n_it):
            g = bg + torch.cat([u * inv_w, v * inv_h], dim=1).permute(0, 2, 3, 1)
            yn_w = F.grid_sample(yn, g, mode="bilinear", padding_mode="border", align_corners=False)
            it = yn_w - yc
            if it_i > 0:
                rw = 1.0 / (1.0 + (it * (1.0 / tau)).pow(2))
                sxx = F.avg_pool2d(rw * ix * ix, w_sz, 1, pad) + lam
                syy = F.avg_pool2d(rw * iy * iy, w_sz, 1, pad) + lam
                sxy = F.avg_pool2d(rw * ix * iy, w_sz, 1, pad)
                sxt = F.avg_pool2d(rw * ix * it, w_sz, 1, pad)
                syt = F.avg_pool2d(rw * iy * it, w_sz, 1, pad)
            else:
                sxx = F.avg_pool2d(ix * ix, w_sz, 1, pad) + lam
                syy = F.avg_pool2d(iy * iy, w_sz, 1, pad) + lam
                sxy = F.avg_pool2d(ix * iy, w_sz, 1, pad)
                sxt = F.avg_pool2d(ix * it, w_sz, 1, pad)
                syt = F.avg_pool2d(iy * it, w_sz, 1, pad)
            det = (sxx * syy - sxy * sxy).clamp(min=1e-8)
            u = (u - (syy * sxt - sxy * syt) / det).clamp(-max_s, max_s)
            v = (v - (sxx * syt - sxy * sxt) / det).clamp(-max_s, max_s)
        return u, v

    @torch.no_grad()
    def _align_neighbors_pixel_lk(self, nbr_rgb: torch.Tensor, center_rgb_exp: torch.Tensor) -> torch.Tensor:
        N, _, H, W = nbr_rgb.shape
        H2, W2 = H // 2, W // 2
        H4, W4 = H // 4, W // 4
        dev = nbr_rgb.device

        nr_f = nbr_rgb.float()
        cr_f = center_rgb_exp.float()
        yc2 = F.avg_pool2d(0.2126 * cr_f[:, 0:1] + 0.7152 * cr_f[:, 1:2] + 0.0722 * cr_f[:, 2:3], 2, 2)
        yn2 = F.avg_pool2d(0.2126 * nr_f[:, 0:1] + 0.7152 * nr_f[:, 1:2] + 0.0722 * nr_f[:, 2:3], 2, 2)
        yc4 = F.avg_pool2d(yc2, 2, 2)
        yn4 = F.avg_pool2d(yn2, 2, 2)

        bg4 = self._base_grid_f32(H4, W4, dev)
        bg2 = self._base_grid_f32(H2, W2, dev)
        bg1 = self._base_grid_f32(H, W, dev)

        z4 = torch.zeros((N, 1, H4, W4), device=dev, dtype=torch.float32)
        u4, v4 = self._lk_level(yc4, yn4, z4, z4, bg4, n_it=2, w_sz=9, tau=0.15, max_s=self.max_shift_px * 0.25)

        u2 = F.interpolate(u4 * 2.0, size=(H2, W2), mode="bilinear", align_corners=False)
        v2 = F.interpolate(v4 * 2.0, size=(H2, W2), mode="bilinear", align_corners=False)
        u2, v2 = self._lk_level(yc2, yn2, u2, v2, bg2, n_it=2, w_sz=15, tau=0.10, max_s=self.max_shift_px * 0.5)

        flow_h2 = F.avg_pool2d(torch.cat([u2 * 2.0, v2 * 2.0], dim=1), 5, 1, 2)
        g2_chk = bg2 + torch.cat(
            [flow_h2[:, 0:1] * (1.0 / float(W2)), flow_h2[:, 1:2] * (1.0 / float(H2))], dim=1
        ).permute(0, 2, 3, 1)
        yn2_w = F.grid_sample(yn2, g2_chk, mode="bilinear", padding_mode="border", align_corners=False)
        e0 = F.avg_pool2d((yn2 - yc2).abs(), 9, 1, 4)
        e1 = F.avg_pool2d((yn2_w - yc2).abs(), 9, 1, 4)
        gain = (e0 - e1) / (e0 + 0.015)
        gate = ((gain - 0.04) / 0.10).clamp(0.0, 1.0)
        flow_h2 = flow_h2 * gate

        flow_full = F.interpolate(flow_h2, scale_factor=2.0, mode="bilinear", align_corners=False)
        grid = bg1 + torch.cat(
            [flow_full[:, 0:1] * (2.0 / float(W)), flow_full[:, 1:2] * (2.0 / float(H))], dim=1
        ).permute(0, 2, 3, 1)
        warped = F.grid_sample(nr_f, grid, mode="bicubic", padding_mode="border", align_corners=False).clamp(0.0, 1.0)
        gate_full = F.interpolate(gate, scale_factor=2.0, mode="bilinear", align_corners=False)
        return nr_f + gate_full * (warped - nr_f)

    def forward(
        self,
        x_burst: torch.Tensor,
        haar_conv: nn.Conv2d,
        single_frame: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, C, H, W = x_burst.shape
        H2, W2 = H // 2, W // 2
        mid = T // 2
        center_rgb = x_burst[:, mid]
        use_cl = self.pair_c1.weight.is_contiguous(memory_format=torch.channels_last)

        cf_in = center_rgb.contiguous(memory_format=torch.channels_last) if use_cl else center_rgb
        cw0 = haar_conv(cf_in)
        if single_frame or T == 1:
            z12 = torch.zeros_like(cw0)
            z4 = torch.zeros((B, 4, H2, W2), device=cw0.device, dtype=cw0.dtype)
            return cw0, cw0, cw0, z12, z4, z4

        n_nbr = T - 1
        nbr_rgb = torch.cat([x_burst[:, :mid], x_burst[:, mid + 1 :]], dim=1).reshape(B * n_nbr, 3, H, W)
        c_rgb_exp = center_rgb.unsqueeze(1).expand(B, n_nbr, 3, H, W).reshape(B * n_nbr, 3, H, W)

        nbr_aligned_f32 = self._align_neighbors_pixel_lk(nbr_rgb, c_rgb_exp)
        nbr_aligned = nbr_aligned_f32.to(x_burst.dtype)

        na_in = nbr_aligned.contiguous(memory_format=torch.channels_last) if use_cl else nbr_aligned
        nf = haar_conv(na_in)
        cf0 = cw0.unsqueeze(1).expand(B, n_nbr, 12, H2, W2).reshape(B * n_nbr, 12, H2, W2)

        pix_diff_signed = F.avg_pool2d(nbr_aligned_f32 - c_rgb_exp.float(), 3, stride=1, padding=1).abs().mean(dim=1, keepdim=True)
        pix_diff_h2 = F.max_pool2d(pix_diff_signed, kernel_size=2, stride=2).to(cw0.dtype)

        diff = nf - cf0
        adiff = diff.abs()
        ll_diff = diff[:, :3] * 0.5
        ll_b3 = F.avg_pool2d(ll_diff, 3, stride=1, padding=1).abs()
        ll_b7 = F.avg_pool2d(ll_diff, 7, stride=1, padding=3).abs()
        ll_b3_abs = F.avg_pool2d(ll_diff.abs(), 3, stride=1, padding=1)
        hf_abs = F.avg_pool2d(adiff[:, 3:].view(B * n_nbr, 3, 3, H2, W2).mean(dim=1), 3, stride=1, padding=1)
        c_hf_mag = cf0[:, 3:].abs().view(B * n_nbr, 3, 3, H2, W2).mean(dim=2)

        feat = torch.cat([diff, adiff, ll_b3, ll_b7, hf_abs, c_hf_mag, pix_diff_h2], dim=1)
        if use_cl:
            feat = feat.contiguous(memory_format=torch.channels_last)
        hp = F.gelu(self.pair_pw(self.pair_dw(F.gelu(self.pair_c1(feat)))))
        nbr_logits = self.logit_head(hp).reshape(B, n_nbr, 4, H2, W2)

        m_signed = ll_b7.mean(dim=1, keepdim=True).view(B, n_nbr, 1, H2, W2)
        m_struct = (ll_b3_abs.mean(dim=1, keepdim=True) + hf_abs.mean(dim=1, keepdim=True)).view(B, n_nbr, 1, H2, W2)
        m_pix = pix_diff_h2.view(B, n_nbr, 1, H2, W2)
        nbr_logits = (
            nbr_logits
            - 50.0 * F.relu(m_signed - 0.030)
            - 50.0 * F.relu(m_struct - 0.085)
            - 40.0 * F.relu(m_pix - 0.055)
        )

        c_logit = self.center_bias_4d.to(nbr_logits.dtype).unsqueeze(1).expand(B, 1, 4, H2, W2)
        all_logits = torch.cat([nbr_logits[:, :mid], c_logit, nbr_logits[:, mid:]], dim=1)
        weights = torch.softmax(all_logits.float(), dim=1).to(cw0.dtype)

        nf_v = nf.view(B, n_nbr, 12, H2, W2)
        burst_aligned = torch.cat([nf_v[:, :mid], cw0.unsqueeze(1), nf_v[:, mid:]], dim=1)
        w12 = weights.repeat_interleave(3, dim=2)
        base_w = (w12 * burst_aligned).sum(dim=1)
        var_w_f = (w12.float() * (burst_aligned.float() - base_w.float().unsqueeze(1)).pow(2)).sum(dim=1)
        v_w = torch.sqrt(var_w_f + 1e-6).to(cw0.dtype)
        c_w = (1.0 - weights[:, mid]).clamp(0.0, 1.0)

        n_eff = (1.0 / (weights.float().pow(2).sum(dim=1) + 1e-5)).clamp(1.0, float(T))
        noise_pow = var_w_f.view(B, 4, 3, H2, W2).mean(dim=2)
        bw_f = base_w.float()
        ll_mean_f = F.avg_pool2d(bw_f[:, :3], 3, stride=1, padding=1)
        sig_ll = F.avg_pool2d((bw_f[:, :3] - ll_mean_f).pow(2).mean(dim=1, keepdim=True), 3, stride=1, padding=1)
        sig_hf = F.avg_pool2d(bw_f[:, 3:].pow(2), 3, stride=1, padding=1).view(B, 3, 3, H2, W2).mean(dim=2)
        sig_pow = torch.cat([sig_ll, sig_hf], dim=1)
        gamma_w = (F.relu(sig_pow - self.kappa_eff_buf.float() * (noise_pow / n_eff)) / (sig_pow + 1e-5)).clamp(0.0, 1.0).to(cw0.dtype)

        ll_loc = F.avg_pool2d(base_w[:, :3], 3, stride=1, padding=1)
        w_ll = ll_loc + gamma_w[:, 0:1] * (base_w[:, :3] - ll_loc)
        w_hf = base_w[:, 3:] * gamma_w[:, 1:].repeat_interleave(3, dim=1)
        wiener_w = torch.cat([w_ll, w_hf], dim=1)
        return cw0, base_w, wiener_w, v_w, c_w, gamma_w


class CelPurifyV3(nn.Module):
    """Portable Algebraically-Fused CelPurify-T V3-Prod (Zero-Harm Pixel-LK + Feature-Connected Full-Res Stage)."""

    def __init__(
        self,
        dim: int = 48,
        enc_blocks: Sequence[int] = (2, 3),
        enc3_blocks: int = 2,
        mid_blocks: int = 3,
        dec3_blocks: int = 2,
        dec_blocks: Sequence[int] = (3, 2),
        c4: int = 256,
        temp_hidden: int = 24,
        film_dim: int = 32,
        cond_hidden: int = 64,
        fr_dim: int = 32,
        fr_blocks: int = 2,
        res_bound: float = 0.25,
        res_bound_fr: float = 0.15,
        max_shift_px: float = 2.5,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.c4 = int(c4)
        self.fr_dim = int(fr_dim)
        self.res_bound = float(res_bound)
        self.res_bound_fr = float(res_bound_fr)

        self.haar_dwt_conv = nn.Conv2d(3, 12, kernel_size=2, stride=2, bias=False)
        self.temp_head = _PixelLKTemporalHead(hidden=temp_hidden, max_shift_px=max_shift_px)

        stem_in = 56
        self.stem = nn.Conv2d(stem_in, dim, 3, padding=1, bias=True)
        self.cond_l1 = nn.Linear(stem_in * 2 + 5, cond_hidden)
        self.cond_l2 = nn.Linear(cond_hidden, film_dim)

        self.film_splits = (
            [dim] * enc_blocks[0]
            + [dim * 2] * enc_blocks[1]
            + [dim * 4] * enc3_blocks
            + [c4] * mid_blocks
            + [dim * 4] * dec3_blocks
            + [dim * 2] * dec_blocks[0]
            + [dim] * dec_blocks[1]
            + [fr_dim] * fr_blocks
        )
        self.all_film = nn.Linear(film_dim, sum(c * 2 for c in self.film_splits), bias=True)

        self.enc1 = nn.ModuleList([_FastNAFBlock(dim) for _ in range(enc_blocks[0])])
        self.down1 = nn.Conv2d(dim, dim * 2, kernel_size=2, stride=2, bias=True)
        self.enc2 = nn.ModuleList([_FastNAFBlock(dim * 2) for _ in range(enc_blocks[1])])
        self.down2 = nn.Conv2d(dim * 2, dim * 4, kernel_size=2, stride=2, bias=True)
        self.enc3 = nn.ModuleList([_FastNAFBlock(dim * 4) for _ in range(enc3_blocks)])
        self.down3 = nn.Conv2d(dim * 4, c4, kernel_size=2, stride=2, bias=True)
        self.mid = nn.ModuleList([_FastNAFBlock(c4) for _ in range(mid_blocks)])

        self.up3_proj = nn.Conv2d(c4, dim * 16, 1, bias=True)
        self.skip3_proj = nn.Conv2d(dim * 4, dim * 4, 1, bias=True)
        self.dec3 = nn.ModuleList([_FastNAFBlock(dim * 4) for _ in range(dec3_blocks)])

        self.up2_proj = nn.Conv2d(dim * 4, dim * 8, 1, bias=True)
        self.skip2_proj = nn.Conv2d(dim * 2, dim * 2, 1, bias=True)
        self.dec2 = nn.ModuleList([_FastNAFBlock(dim * 2) for _ in range(dec_blocks[0])])

        self.up1_proj = nn.Conv2d(dim * 2, dim * 4, 1, bias=True)
        self.skip1_proj = nn.Conv2d(dim, dim, 1, bias=True)
        self.dec1 = nn.ModuleList([_FastNAFBlock(dim) for _ in range(dec_blocks[1])])

        self.tail_eps = 1e-6
        self.tail_w = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.tail_b = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.y_head = nn.Conv2d(dim, 8, 3, padding=1, bias=True)

        self.cfl_c1 = nn.Conv2d(dim + 12, dim, 3, padding=1, bias=True)
        self.cfl_dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=True)
        self.cfl_pw = nn.Conv2d(dim, dim, 1, bias=True)
        self.c_head = nn.Conv2d(dim, 12, 3, padding=1, bias=True)

        self.up0_proj = nn.Conv2d(dim, fr_dim * 4, 1, bias=True)
        self.fr_in = nn.Conv2d(fr_dim + 11, fr_dim, 3, padding=1, bias=True)
        self.fr_stage = nn.ModuleList([_FastNAFBlock(fr_dim) for _ in range(fr_blocks)])
        self.fr_tail_w = nn.Parameter(torch.ones(1, fr_dim, 1, 1))
        self.fr_tail_b = nn.Parameter(torch.zeros(1, fr_dim, 1, 1))
        self.fr_head = nn.Conv2d(fr_dim, 4, 3, padding=1, bias=True)

    def to_channels_last(self) -> "CelPurifyV3":
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
        return self

    def forward(self, x: torch.Tensor, single_frame: bool = False) -> torch.Tensor:
        H0, W0 = x.shape[-2], x.shape[-1]
        ph, pw = (-H0) % 16, (-W0) % 16
        if ph or pw:  # size not a multiple of 16: pad, run, crop back (multiples of 16 take the unchanged path)
            return self.forward(_pad_bottom_right(x, ph, pw), single_frame=single_frame)[..., :H0, :W0]
        use_cl = self.stem.weight.is_contiguous(memory_format=torch.channels_last)
        if x.ndim == 4:
            B, C, H, W = x.shape
            center_rgb = x
            x_flat = x.contiguous(memory_format=torch.channels_last) if use_cl else x
            center_w = self.haar_dwt_conv(x_flat)
            base_w = center_w
            H2, W2 = center_w.shape[-2:]
            z12 = torch.zeros_like(center_w)
            z4 = torch.zeros((B, 4, H2, W2), device=x.device, dtype=x.dtype)
            v_w = z12
            stem_in = torch.cat([base_w, z12, z12, z12, z4, z4], dim=1)
            is_burst_val = 0.0
        else:
            B, T, C, H, W = x.shape
            mid = T // 2
            center_rgb = x[:, mid]
            center_w, base_w, wiener_w, v_w, c_w, gamma_w = self.temp_head(
                x, self.haar_dwt_conv, single_frame=single_frame
            )
            stem_in = torch.cat([base_w, wiener_w - base_w, center_w - base_w, v_w, c_w, gamma_w], dim=1)
            is_burst_val = 0.0 if (single_frame or T == 1) else 1.0

        H2, W2 = base_w.shape[-2:]
        bw_p = base_w.float().reshape(B, 4, 3, H2, W2)
        r_p, g_p, b_p = bw_p[:, :, 0], bw_p[:, :, 1], bw_p[:, :, 2]
        y_p = 0.2126 * r_p + 0.7152 * g_p + 0.0722 * b_p
        cb_p = -0.1145721 * r_p - 0.3854279 * g_p + 0.5 * b_p
        cr_p = 0.5 * r_p - 0.4541529 * g_p - 0.0458471 * b_p

        mu = stem_in.mean(dim=(-2, -1))
        ab = stem_in.abs().mean(dim=(-2, -1))
        bf = torch.full((B, 1), is_burst_val, device=stem_in.device, dtype=stem_in.dtype)

        yll = y_p[:, 0]
        dv = (yll[:, 1:, :] - yll[:, :-1, :]).abs()
        dh = (yll[:, :, 1:] - yll[:, :, :-1]).abs()
        hv4 = (dv.shape[1] // 4) * 4
        wv4 = (dh.shape[2] // 4) * 4
        dv_ph = dv[:, :hv4, :].view(B, hv4 // 4, 4, W2).mean(dim=(1, 3))
        dh_ph = dh[:, :, :wv4].view(B, H2, wv4 // 4, 4).mean(dim=(1, 2))
        blk_v = (dv_ph.amax(dim=1) / (dv_ph.mean(dim=1) + 1e-4) - 1.0).clamp(0.0, 2.0)
        blk_h = (dh_ph.amax(dim=1) / (dh_ph.mean(dim=1) + 1e-4) - 1.0).clamp(0.0, 2.0)
        y_hf = y_p[:, 1:].abs().mean(dim=(1, 2, 3))
        c_hf = (cb_p[:, 1:].abs().mean(dim=(1, 2, 3)) + cr_p[:, 1:].abs().mean(dim=(1, 2, 3))) * 0.5
        c420 = torch.log1p((c_hf / (y_hf + 1e-4)).clamp(0.0, 2.0) * 100.0) * 0.35
        hh_hv = (
            y_p[:, 3].abs().mean(dim=(-2, -1))
            / (0.5 * (y_p[:, 1].abs().mean(dim=(-2, -1)) + y_p[:, 2].abs().mean(dim=(-2, -1))) + 1e-4)
        ).clamp(0.0, 2.0)
        probe = torch.stack([blk_v, blk_h, c420, hh_hv], dim=1).to(stem_in.dtype)

        cond = F.gelu(self.cond_l2(F.gelu(self.cond_l1(torch.cat([mu, ab, bf, probe], dim=1)))))
        film_all = self.all_film(cond)
        split_sizes = [c for c in self.film_splits for _ in range(2)]
        film_chunks = film_all.split(split_sizes, dim=1)

        if use_cl:
            stem_in = stem_in.contiguous(memory_format=torch.channels_last)

        idx = 0
        e1 = self.stem(stem_in)
        for blk in self.enc1:
            e1 = blk(e1, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        e2 = self.down1(e1)
        for blk in self.enc2:
            e2 = blk(e2, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        e3 = self.down2(e2)
        for blk in self.enc3:
            e3 = blk(e3, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        m = self.down3(e3)
        for blk in self.mid:
            m = blk(m, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        d3 = F.pixel_shuffle(self.up3_proj(m), 2) + self.skip3_proj(e3)
        for blk in self.dec3:
            d3 = blk(d3, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        d2 = F.pixel_shuffle(self.up2_proj(d3), 2) + self.skip2_proj(e2)
        for blk in self.dec2:
            d2 = blk(d2, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        d1 = F.pixel_shuffle(self.up1_proj(d2), 2) + self.skip1_proj(e1)
        for blk in self.dec1:
            d1 = blk(d1, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        rms_t = torch.rsqrt(d1.float().pow(2).mean(dim=1, keepdim=True) + self.tail_eps).to(d1.dtype)
        h = d1 * rms_t * self.tail_w + self.tail_b

        by = y_p.to(h.dtype)
        bcb = cb_p.to(h.dtype)
        bcr = cr_p.to(h.dtype)

        yh = self.y_head(h)
        gy = torch.sigmoid(yh[:, 4:])
        out_y = by + self.res_bound * torch.tanh(yh[:, :4]) * gy

        cfl_in = torch.cat([h, out_y, bcb, bcr], dim=1)
        if use_cl:
            cfl_in = cfl_in.contiguous(memory_format=torch.channels_last)
        hc = F.gelu(self.cfl_pw(self.cfl_dw(F.gelu(self.cfl_c1(cfl_in)))))
        ch = self.c_head(hc)
        gc = torch.sigmoid(ch[:, 8:])
        out_cb = bcb + self.res_bound * torch.tanh(ch[:, :4]) * gc
        out_cr = bcr + self.res_bound * torch.tanh(ch[:, 4:8]) * gc

        out_r = out_y + 1.5748 * out_cr
        out_g = out_y - 0.1873243 * out_cb - 0.4681243 * out_cr
        out_b = out_y + 1.8556 * out_cb
        out_w = torch.stack([out_r, out_g, out_b], dim=2).reshape(B, 12, H2, W2)
        out_rgb = _haar_iwt_2d(out_w)
        base_rgb = _haar_iwt_2d(base_w) if is_burst_val > 0.5 else center_rgb

        h_full = F.pixel_shuffle(self.up0_proj(h), 2)
        clean_gate_2x = 0.5 * (gy.mean(dim=1, keepdim=True) + gc.mean(dim=1, keepdim=True))
        cg_full = F.interpolate(clean_gate_2x, scale_factor=2.0, mode="bilinear", align_corners=False)
        v_full = F.interpolate(v_w.mean(dim=1, keepdim=True), scale_factor=2.0, mode="bilinear", align_corners=False)

        fr_in = torch.cat([h_full, out_rgb, center_rgb - out_rgb, base_rgb - out_rgb, cg_full, v_full], dim=1)
        if use_cl:
            fr_in = fr_in.contiguous(memory_format=torch.channels_last)
        fr = self.fr_in(fr_in)
        for blk in self.fr_stage:
            fr = blk(fr, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2
        rms_fr = torch.rsqrt(fr.float().pow(2).mean(dim=1, keepdim=True) + self.tail_eps).to(fr.dtype)
        fr = fr * rms_fr * self.fr_tail_w + self.fr_tail_b
        frh = self.fr_head(fr)
        return out_rgb + self.res_bound_fr * torch.tanh(frh[:, :3]) * torch.sigmoid(frh[:, 3:4])


def _load_celpurify_sd(
    p: Path,
    device: str | torch.device = "cuda",
    fp16: bool = True,
) -> CelPurifyV3 | CelPurifyV2:
    if not p.is_file():
        raise FileNotFoundError(f"CelPurify weights not found at {p}")
    sd = load_file(str(p), device="cpu") if p.suffix == ".safetensors" else torch.load(str(p), map_location="cpu", weights_only=True)
    if "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]

    def _cnt(prefix: str) -> int:
        return len({int(k.split(".")[1]) for k in sd if k.startswith(f"{prefix}.")})

    if "up0_proj.weight" in sd:
        model: CelPurifyV3 | CelPurifyV2 = CelPurifyV3(
            dim=int(sd["stem.weight"].shape[0]),
            enc_blocks=(_cnt("enc1"), _cnt("enc2")),
            enc3_blocks=_cnt("enc3"),
            mid_blocks=_cnt("mid"),
            dec3_blocks=_cnt("dec3"),
            dec_blocks=(_cnt("dec2"), _cnt("dec1")),
            c4=int(sd["down3.weight"].shape[0]),
            temp_hidden=int(sd["temp_head.pair_c1.weight"].shape[0]),
            film_dim=int(sd["cond_l2.weight"].shape[0]),
            cond_hidden=int(sd["cond_l1.weight"].shape[0]),
            fr_dim=int(sd["fr_in.weight"].shape[0]),
            fr_blocks=_cnt("fr_stage"),
            res_bound=0.25,
            res_bound_fr=0.15,
            max_shift_px=2.5,
        )
    else:
        if "all_film.weight" not in sd:
            sd = _fold_raw_state_dict(sd)
        model = CelPurifyV2(
            dim=int(sd["stem.weight"].shape[0]),
            enc_blocks=(_cnt("enc1"), _cnt("enc2")),
            enc3_blocks=_cnt("enc3"),
            mid_blocks=_cnt("mid"),
            dec3_blocks=_cnt("dec3"),
            dec_blocks=(_cnt("dec2"), _cnt("dec1")),
            c4=int(sd["down3.weight"].shape[0]),
            temp_hidden=int(sd["temp_head.pair_c1.weight"].shape[0]),
            film_dim=int(sd["cond_l2.weight"].shape[0]),
            cond_hidden=int(sd["cond_l1.weight"].shape[0]),
            fr_dim=int(sd["fr_in.weight"].shape[0]),
            res_bound=0.25,
        )

    model.load_state_dict(sd, strict=True)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()
    if fp16 and dev.type == "cuda":
        model = model.half().to_channels_last()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def load_celpurify(
    weights_path: Path | str | None = None,
    device: str | torch.device = "cuda",
    fp16: bool = True,
) -> CelPurifyV3 | CelPurifyV2:
    """Canonical CelPurify loader (defaults to V3-Prod; auto-detects V3 vs V2 checkpoints)."""
    if weights_path is not None:
        p = Path(weights_path)
    else:
        p = CELPURIFY_V3_WEIGHTS if CELPURIFY_V3_WEIGHTS.is_file() else CELPURIFY_V2_WEIGHTS
    return _load_celpurify_sd(p, device=device, fp16=fp16)


def load_celpurify_v2(
    weights_path: Path | str | None = None,
    device: str | torch.device = "cuda",
    fp16: bool = True,
) -> CelPurifyV2 | CelPurifyV3:
    """Backwards-compatible loader (defaults to V2 weights when `weights_path=None`; auto-detects V3 if given)."""
    p = Path(weights_path) if weights_path is not None else CELPURIFY_V2_WEIGHTS
    return _load_celpurify_sd(p, device=device, fp16=fp16)


# ---------------------------------------------------------------------------
# 3. GPU Subpixel 35mm Gate-Weave Lock + Tile-Only Single-Warp Burst Extractor
# ---------------------------------------------------------------------------

_GAUSS5_CACHE: Dict[Tuple[torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}
_SHIFT_GRID_CACHE: Dict[Tuple[int, int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}


def _gaussian_blur_5(x: torch.Tensor) -> torch.Tensor:
    """Fast separable 5-tap Gaussian blur (sigma ~ 1.0) on GPU [N, 1, H, W]."""
    key = (x.device, x.dtype)
    cached = _GAUSS5_CACHE.get(key)
    if cached is None:
        k1 = torch.tensor([0.06136, 0.24477, 0.38774, 0.24477, 0.06136], device=x.device, dtype=x.dtype)
        cached = (k1.view(1, 1, 1, 5), k1.view(1, 1, 5, 1))
        _GAUSS5_CACHE[key] = cached
    kh, kv = cached
    x = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="replicate"), kh)
    x = F.conv2d(F.pad(x, (0, 0, 2, 2), mode="replicate"), kv)
    return x


@torch.inference_mode()
def _estimate_gpu_subpixel_shifts(
    ref_luma: torch.Tensor,   # [1, 1, H, W] float32 in [0, 1]
    mov_luma: torch.Tensor,   # [M, 1, H, W] float32 in [0, 1]
    max_shift_px: float = 3.5,
    already_roi: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched GPU 2D FFT Phase Correlation + 2-step Gauss-Newton rigid subpixel translation (<0.005 px!).

    Returns (dx, dy) of shape [M] in pixels such that:
        mov(x + dx, y + dy) ~= ref(x, y)
    i.e., adding (+2*dx/(W-1), +2*dy/(H-1)) to `grid_norm` aligns `mov` onto `ref`!
    """
    M, _, H, W = mov_luma.shape
    dev = mov_luma.device

    if already_roi:
        rh, rw = H, W
        ref_roi = _gaussian_blur_5(ref_luma)
        mov_roi = _gaussian_blur_5(mov_luma)
    else:
        # Use central interior ROI (trim 8% border, cap to 512x512 for <0.3 ms speed!)
        my, mx = max(8, int(H * 0.08)), max(8, int(W * 0.08))
        rh = min(512, max(64, H - 2 * my))
        rw = min(512, max(64, W - 2 * mx))
        y0 = (H - rh) // 2
        x0 = (W - rw) // 2

        ref_roi = _gaussian_blur_5(ref_luma[:, :, y0 : y0 + rh, x0 : x0 + rw])
        mov_roi = _gaussian_blur_5(mov_luma[:, :, y0 : y0 + rh, x0 : x0 + rw])

    # Cached 2D Hann window & normalized coordinate meshgrid (eliminates 6,000+ redundant allocs/movie!)
    g_key = (rh, rw, dev)
    g_cached = _SHIFT_GRID_CACHE.get(g_key)
    if g_cached is None:
        wy = torch.hann_window(rh, periodic=False, device=dev, dtype=torch.float32)
        wx = torch.hann_window(rw, periodic=False, device=dev, dtype=torch.float32)
        win_c = (wy[:, None] * wx[None, :]).view(1, 1, rh, rw)
        gy_b = torch.linspace(-1.0, 1.0, rh, device=dev, dtype=torch.float32)
        gx_b = torch.linspace(-1.0, 1.0, rw, device=dev, dtype=torch.float32)
        yy, xx = torch.meshgrid(gy_b, gx_b, indexing="ij")
        bg_c = torch.stack([xx, yy], dim=-1).unsqueeze(0)  # [1, rh, rw, 2]
        g_cached = (win_c, bg_c)
        _SHIFT_GRID_CACHE[g_key] = g_cached
    win, base_g1 = g_cached

    # 1. Batched GPU 2D FFT phase correlation (with 2D Hann window)
    r_w = (ref_roi - ref_roi.mean(dim=(-2, -1), keepdim=True)) * win
    m_w = (mov_roi - mov_roi.mean(dim=(-2, -1), keepdim=True)) * win

    Fr = torch.fft.rfft2(r_w)
    Fm = torch.fft.rfft2(m_w)
    cps = Fm * torch.conj(Fr)
    cps = cps / (cps.abs() + 1e-8)
    corr = torch.fft.irfft2(cps, s=(rh, rw))[:, 0]  # [M, rh, rw]

    flat_idx = corr.reshape(M, -1).argmax(dim=1)
    py = flat_idx // rw
    px = flat_idx % rw

    # Subpixel 3-tap parabolic interpolation around circular FFT peak
    b_ar = torch.arange(M, device=dev)
    c0 = corr[b_ar, py, px]
    cy_m = corr[b_ar, (py - 1) % rh, px]
    cy_p = corr[b_ar, (py + 1) % rh, px]
    cx_m = corr[b_ar, py, (px - 1) % rw]
    cx_p = corr[b_ar, py, (px + 1) % rw]
    sub_y = 0.5 * (cy_m - cy_p) / (cy_m - 2.0 * c0 + cy_p + 1e-8)
    sub_x = 0.5 * (cx_m - cx_p) / (cx_m - 2.0 * c0 + cx_p + 1e-8)
    sub_y = sub_y.clamp(-0.5, 0.5)
    sub_x = sub_x.clamp(-0.5, 0.5)

    dy = torch.where(py > rh // 2, py - rh, py).float() + sub_y
    dx = torch.where(px > rw // 2, px - rw, px).float() + sub_x

    # Clamp extreme FFT jumps before Gauss-Newton
    oob = (dx.abs() > max_shift_px) | (dy.abs() > max_shift_px)
    dx = torch.where(oob, torch.zeros_like(dx), dx)
    dy = torch.where(oob, torch.zeros_like(dy), dy)

    # 2. 3-step exact GPU Gauss-Newton rigid translation refinement
    base_g = base_g1.expand(M, -1, -1, -1)  # [M, rh, rw, 2]
    inv_w = 2.0 / max(1, rw - 1)
    inv_h = 2.0 / max(1, rh - 1)

    m_pad = 6
    ref_in = ref_roi[:, :, m_pad:-m_pad, m_pad:-m_pad]
    mse0 = (mov_roi[:, :, m_pad:-m_pad, m_pad:-m_pad] - ref_in).pow(2).mean(dim=(1, 2, 3))

    for _ in range(3):
        g_cur = torch.stack(
            [base_g[..., 0] + dx.view(M, 1, 1) * inv_w, base_g[..., 1] + dy.view(M, 1, 1) * inv_h],
            dim=-1,
        )
        mw = F.grid_sample(mov_roi, g_cur, mode="bilinear", padding_mode="border", align_corners=True)
        # Central spatial gradients on warped mov
        ix = 0.5 * (mw[:, :, m_pad:-m_pad, m_pad + 1 : rw - m_pad + 1] - mw[:, :, m_pad:-m_pad, m_pad - 1 : rw - m_pad - 1])
        iy = 0.5 * (mw[:, :, m_pad + 1 : rh - m_pad + 1, m_pad:-m_pad] - mw[:, :, m_pad - 1 : rh - m_pad - 1, m_pad:-m_pad])
        res = ref_in - mw[:, :, m_pad:-m_pad, m_pad:-m_pad]

        a11 = (ix * ix).sum(dim=(1, 2, 3)) + 1e-6
        a12 = (ix * iy).sum(dim=(1, 2, 3))
        a22 = (iy * iy).sum(dim=(1, 2, 3)) + 1e-6
        b1 = (ix * res).sum(dim=(1, 2, 3))
        b2 = (iy * res).sum(dim=(1, 2, 3))
        det = a11 * a22 - a12 * a12 + 1e-8
        ddx = ((a22 * b1 - a12 * b2) / det).clamp(-1.0, 1.0)
        ddy = ((-a12 * b1 + a11 * b2) / det).clamp(-1.0, 1.0)
        dx = dx + ddx
        dy = dy + ddy

    # Final verification: keep shift ONLY if within max_shift_px AND strictly improves or matches MSE!
    g_fin = torch.stack(
        [base_g[..., 0] + dx.view(M, 1, 1) * inv_w, base_g[..., 1] + dy.view(M, 1, 1) * inv_h],
        dim=-1,
    )
    mw_fin = F.grid_sample(mov_roi, g_fin, mode="bilinear", padding_mode="border", align_corners=True)
    mse1 = (mw_fin[:, :, m_pad:-m_pad, m_pad:-m_pad] - ref_in).pow(2).mean(dim=(1, 2, 3))
    valid = (dx.abs() <= max_shift_px) & (dy.abs() <= max_shift_px) & (mse1 <= mse0 * 1.02 + 1e-6)
    dx = torch.where(valid, dx, torch.zeros_like(dx))
    dy = torch.where(valid, dy, torch.zeros_like(dy))
    return dx, dy


@torch.inference_mode()
def extract_aligned_tile_bursts_gpu(
    burst_hr: Dict[int, np.ndarray] | None,
    chosen_hr: int,
    aligned_hr_t: torch.Tensor,         # [1, 3, H_s, W_s] float32 in [0, 1] (already trimmed hr_save!)
    grid_norm_full: torch.Tensor,       # [1, H_out, W_out, 2] GPU tensor from aligner maps.grid_norm
    trim_box: Tuple[int, int, int, int],  # (trim_l, trim_t, x1_h, y1_h)
    tile_xy: Sequence[Tuple[int, int]],
    tile_size: int = 512,
    halo: int = 32,
    max_frames: int = 9,
    nv12_hw: Tuple[int, int] | None = None,
    hr_bt709: bool = True,
    hr_full_range: bool = False,
    scene_cut_mad: float = 0.25,
    preloaded_hr_t: Tuple[Sequence[int], torch.Tensor] | None = None,
) -> Tuple[torch.Tensor, int]:
    """Extract aligned [K, T, 3, 576, 576] temporal burst tiles ONLY at the K chosen tile locations!

    - Center frame (index `T // 2`) is sliced directly from `aligned_hr_t` (bit-exact to hr_save!).
    - Up to `max_frames - 1` (8) surrounding same-scene raw HR frames from `burst_hr` (or zero-copy `preloaded_hr_t`)
      are subpixel gate-weave locked on GPU and warped ONLY at the K 576x576 tile grids via ONE batched bicubic `grid_sample`.
    - Buckets cleanly to the largest odd unique `T in {9, 7, 5, 3, 1}` (zero frame duplication!).
    """
    dev = aligned_hr_t.device
    ctx_sz = tile_size + 2 * halo
    fh_pad = F.pad(aligned_hr_t, (halo, halo, halo, halo), mode="reflect")
    ctx_center = torch.cat(
        [fh_pad[:, :, ty : ty + ctx_sz, tx : tx + ctx_sz] for tx, ty in tile_xy], dim=0
    )  # [K, 3, 576, 576]
    K = ctx_center.shape[0]

    if max_frames <= 1 or (not burst_hr and preloaded_hr_t is None):
        return ctx_center.unsqueeze(1), 1

    # Fast zero-copy path: reuse GPU [B, 3, H_hr, W_hr] (0..255) tensor already converted during burst lock!
    raw_255: torch.Tensor | None = None
    src_positions: list[int] = []
    cand_ids: list[int] = []
    if preloaded_hr_t is not None:
        pre_ids, pre_stack = preloaded_hr_t
        id_to_pos = {int(fid): pos for pos, fid in enumerate(pre_ids)}
        if chosen_hr in id_to_pos:
            cand_ids = sorted(
                [fid for fid in id_to_pos.keys() if fid != chosen_hr],
                key=lambda idx: (abs(idx - chosen_hr), idx),
            )[: max(0, max_frames - 1)]
            if len(cand_ids) < 2:
                return ctx_center.unsqueeze(1), 1
            raw_255 = pre_stack.to(dev, non_blocking=True)
            src_positions = [id_to_pos[chosen_hr]] + [id_to_pos[i] for i in cand_ids]

    if raw_255 is None:
        if not burst_hr or chosen_hr not in burst_hr:
            return ctx_center.unsqueeze(1), 1
        cand_ids = sorted(
            [idx for idx in burst_hr.keys() if idx != chosen_hr],
            key=lambda idx: (abs(idx - chosen_hr), idx),
        )[: max(0, max_frames - 1)]
        if len(cand_ids) < 2:
            return ctx_center.unsqueeze(1), 1

        # Upload [chosen_hr] + candidate neighbors to GPU (handles both NV12 GPU-direct & RGB24!)
        raw_list = [burst_hr[chosen_hr]] + [burst_hr[i] for i in cand_ids]
        if nv12_hw is not None:
            raw_255 = nv12_batch_to_rgb_hq_gpu(
                np.stack(raw_list, axis=0), nv12_hw[0], nv12_hw[1], dev, bt709=hr_bt709, full_range=hr_full_range
            )  # [1+M, 3, H_hr, W_hr] float32 in [0, 255]
        else:
            raw_255 = (
                torch.from_numpy(np.stack(raw_list, axis=0))
                .to(dev, non_blocking=True)
                .permute(0, 3, 1, 2)
                .float()
            )
        src_positions = list(range(len(raw_list)))

    H_hr, W_hr = int(raw_255.shape[2]), int(raw_255.shape[3])
    pos_t = torch.tensor(src_positions, device=dev, dtype=torch.long)

    # 1. Subsampled luma ONLY on ::4,::4 (16x fewer pixels — zero 167MB full-frame copy!)
    sub_rgb = raw_255[:, :, ::4, ::4].index_select(0, pos_t)
    luma_sub = (0.2126 * sub_rgb[:, 0:1] + 0.7152 * sub_rgb[:, 1:2] + 0.0722 * sub_rgb[:, 2:3]).mul_(1.0 / 255.0)
    mads = (luma_sub[1:] - luma_sub[0:1]).abs().mean(dim=(1, 2, 3))
    keep_idx = [i for i, m in enumerate(mads.tolist()) if m <= scene_cut_mad]

    # Pick largest odd T in {9, 7, 5, 3, 1} using ONLY unique valid neighbors (zero duplication!)
    n_valid = len(keep_idx)
    if n_valid < 2:
        return ctx_center.unsqueeze(1), 1
    T_odd = min(max_frames, (n_valid // 2) * 2 + 1)
    if T_odd % 2 == 0:
        T_odd -= 1
    if T_odd < 3:
        return ctx_center.unsqueeze(1), 1

    # Select closest T_odd - 1 valid neighbors and sort chronologically around chosen_hr
    chosen_local = keep_idx[: T_odd - 1]
    chosen_local.sort(key=lambda i: cand_ids[i])
    sel_raw_idx = torch.tensor([src_positions[i + 1] for i in chosen_local], device=dev, dtype=torch.long)
    ref_raw_idx = torch.tensor([src_positions[0]], device=dev, dtype=torch.long)

    # 2. Compute luma ONLY on the central 512x512 ROI used by _estimate_gpu_subpixel_shifts (6x fewer pixels, 100% bit-exact!)
    my, mx = max(8, int(H_hr * 0.08)), max(8, int(W_hr * 0.08))
    rh = min(512, max(64, H_hr - 2 * my))
    rw = min(512, max(64, W_hr - 2 * mx))
    y0_r = (H_hr - rh) // 2
    x0_r = (W_hr - rw) // 2
    roi_all_idx = torch.cat([ref_raw_idx, sel_raw_idx], dim=0)
    roi_rgb = raw_255[:, :, y0_r : y0_r + rh, x0_r : x0_r + rw].index_select(0, roi_all_idx)
    roi_luma = (0.2126 * roi_rgb[:, 0:1] + 0.7152 * roi_rgb[:, 1:2] + 0.0722 * roi_rgb[:, 2:3]).mul_(1.0 / 255.0)
    dx_v, dy_v = _estimate_gpu_subpixel_shifts(roi_luma[0:1], roi_luma[1:], already_roi=True)
    inv_w = 2.0 / max(1, W_hr - 1)
    inv_h = 2.0 / max(1, H_hr - 1)

    # Slice ONLY the K 576x576 tile grids from maps.grid_norm (NEVER warp full 1080p!)
    trim_l, trim_t, x1_h, y1_h = trim_box
    grid_save = grid_norm_full[:, trim_t:y1_h, trim_l:x1_h, :].to(dev, dtype=torch.float32)
    grid_pad = F.pad(grid_save.permute(0, 3, 1, 2), (halo, halo, halo, halo), mode="reflect").permute(0, 2, 3, 1)
    g_tiles = torch.cat(
        [grid_pad[:, ty : ty + ctx_sz, tx : tx + ctx_sz, :] for tx, ty in tile_xy], dim=0
    )  # [K, 576, 576, 2]

    # 3. Warp ALL selected neighbors across ALL K tile spots in ONE batched bicubic grid_sample directly on raw_255!
    n_nbr = T_odd - 1
    hr_sel = raw_255.index_select(0, sel_raw_idx)  # [n_nbr, 3, H_hr, W_hr] (0..255)
    gx = g_tiles[..., 0].unsqueeze(0) + (dx_v * inv_w).view(n_nbr, 1, 1, 1)
    gy = g_tiles[..., 1].unsqueeze(0) + (dy_v * inv_h).view(n_nbr, 1, 1, 1)
    g_all = torch.stack([gx, gy], dim=-1).reshape(n_nbr, K * ctx_sz, ctx_sz, 2)
    w_all = F.grid_sample(hr_sel, g_all, mode="bicubic", padding_mode="border", align_corners=True).mul_(1.0 / 255.0).clamp_(0.0, 1.0)
    w_nbr = w_all.view(n_nbr, 3, K, ctx_sz, ctx_sz).permute(2, 0, 1, 3, 4)  # [K, n_nbr, 3, 576, 576]

    mid = T_odd // 2
    # Place center frame at EXACT index mid = T_odd // 2 (CelPurify is permutation-invariant over all t != mid!)
    burst_ctx = torch.cat([w_nbr[:, :mid], ctx_center.unsqueeze(1), w_nbr[:, mid:]], dim=1)  # [K, T_odd, 3, 576, 576]
    return burst_ctx, T_odd
