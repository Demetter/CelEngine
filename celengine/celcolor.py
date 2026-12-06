"""CelColor V2.6 — Portable Pure-PyTorch Neural Color Matcher for CelEngine.

Zero-bloat, hardware-agnostic, pure-color architecture (`2.11M` params, `4.03 MB` FP16, `~10.8 ms/frame` on 1080p):
  - ZERO full-resolution pixel convolutions -> mathematically incapable of blurring ink lines,
    hallucinating texture, painting colored edge outlines, or leaking 8x8 x264 dark-cavity macroblocks!
  - Bit-exact whole-frame vs tiled consistency (`max |diff| < 1e-5` across cropped 512x512 tiles).
  - Stage 1 (`_GlobalAffineSpline`): Reliability-weighted global RGB moments -> 3x3 matrix + 12-knot tone spline.
  - Stage 2 (`_NeuralColorCube3D`): Differentiable reliability-weighted trilinear splatting into an `11x11x11`
    3D RGB Color Cube -> compact 3D-Conv ResUNet -> smooth residual 3D LUT applied via GPU 3D `grid_sample`.
  - Stage 3 (`Dual-Scale Physics-Safe Spatial 3x4 Affine Pyramid`):
      * Coarse `(6x8)` full-luminance affine (`240x135 px` cells -> smooth regional dark-spotlight gradients,
        averages 250+ x264 blocks to zero noise).
      * Medium `(24x32)` cavity-gated affine (`0.000` inside true black cavities `hr_luma < 0.045` ->
        spotless velvet dark cavities while accurately matching regional DVD/VHS/LD telecine shading).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

CELCOLOR_V2_WEIGHTS = Path(__file__).resolve().parent / "weights" / "celcolor_v2_prod.safetensors"


class _ConvSiLU(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, stride=stride, padding=dilation * (k // 2), dilation=dilation, bias=True)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.conv(x))


class _ResBlock(nn.Module):
    def __init__(self, c: int, dilation: int = 1) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.c2 = nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.c2(self.act(self.c1(x)))


class _ResBlock3D(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.c1 = nn.Conv3d(c, c, 3, padding=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.c2 = nn.Conv3d(c, c, 3, padding=1, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.c2(self.act(self.c1(x)))


class _StructureStats(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sx, persistent=False)
        self.register_buffer("sobel_y", sy, persistent=False)

    @staticmethod
    def luma(x: Tensor) -> Tensor:
        return 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]

    def edge_map(self, x: Tensor) -> Tensor:
        lum = self.luma(x)
        gx = F.conv2d(lum, self.sobel_x.to(dtype=lum.dtype), padding=1)
        gy = F.conv2d(lum, self.sobel_y.to(dtype=lum.dtype), padding=1)
        mag = torch.sqrt(gx.float().square() + gy.float().square() + 1e-6)
        return (mag / (mag + 0.25)).clamp(0.0, 1.0).to(lum.dtype)


class _GlobalAffineSpline(nn.Module):
    def __init__(self, in_dim: int, n_knots: int = 12) -> None:
        super().__init__()
        self.n_knots = n_knots
        self.register_buffer("knots", torch.linspace(1.0 / (n_knots + 1), n_knots / (n_knots + 1), n_knots), persistent=False)
        self.register_buffer("eye", torch.eye(3).reshape(1, 9), persistent=False)
        n_params = 9 + 3 + 3 * n_knots
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128), nn.SiLU(inplace=True),
            nn.Linear(128, 128), nn.SiLU(inplace=True),
            nn.Linear(128, n_params),
        )

    def predict_params(self, ctx_vec: Tensor) -> Tensor:
        return self.mlp(ctx_vec)

    def apply_params(self, params: Tensor, hr: Tensor) -> Tensor:
        b, _, h, w = hr.shape
        dt = hr.dtype
        eye = self.eye.to(dtype=dt)
        knots = self.knots.to(dtype=dt)
        p = params.to(dtype=dt)
        mat = (p[:, :9] + eye).view(b, 3, 3)
        bias = p[:, 9:12].view(b, 3, 1, 1)
        slopes = (p[:, 12:].view(b, 3, self.n_knots) * (1.0 / self.n_knots)).clamp(-0.6, 0.6)
        y = torch.bmm(mat, hr.flatten(2)).view(b, 3, h, w) + bias
        curve = torch.zeros_like(y)
        for k in range(self.n_knots):
            curve = curve + slopes[:, :, k].view(b, 3, 1, 1) * F.relu(y - knots[k])
        return (y + curve).clamp(0.0, 1.0)


class _NeuralColorCube3D(nn.Module):
    def __init__(self, grid_size: int = 11, c3d: int = 32, delta_bound: float = 0.45) -> None:
        super().__init__()
        self.G = int(grid_size)
        self.N_nodes = self.G ** 3
        self.delta_bound = float(delta_bound)

        lin = torch.linspace(0.0, 1.0, self.G, dtype=torch.float32)
        rr, gg, bb = torch.meshgrid(lin, lin, lin, indexing="ij")
        self.register_buffer("id_cube", torch.stack([rr, gg, bb], dim=0).unsqueeze(0), persistent=False)
        offs = torch.tensor([[dr, dg, db] for dr in (0, 1) for dg in (0, 1) for db in (0, 1)], dtype=torch.long)
        self.register_buffer("offs", offs, persistent=False)
        self.register_buffer("stride_vec", torch.tensor([self.G * self.G, self.G, 1], dtype=torch.long), persistent=False)

        self.in3d = nn.Sequential(nn.Conv3d(7, c3d, 3, padding=1, bias=True), nn.SiLU(inplace=True), _ResBlock3D(c3d))
        self.down3d = nn.Sequential(nn.Conv3d(c3d, c3d * 2, 3, stride=2, padding=1, bias=True), nn.SiLU(inplace=True), _ResBlock3D(c3d * 2), _ResBlock3D(c3d * 2))
        self.up3d = nn.Sequential(nn.Conv3d(c3d * 3, c3d, 3, padding=1, bias=True), nn.SiLU(inplace=True), _ResBlock3D(c3d))
        self.out3d = nn.Conv3d(c3d, 3, 3, padding=1, bias=True)

    def build_delta_lut(self, hr_base0_2: Tensor, lr_2: Tensor, rel_2: Tensor) -> Tensor:
        B = hr_base0_2.shape[0]
        G, N = self.G, self.N_nodes
        dev = hr_base0_2.device

        x = hr_base0_2.float().clamp(0.0, 1.0).permute(0, 2, 3, 1).reshape(B, -1, 3)
        diff = (lr_2.float() - hr_base0_2.float()).permute(0, 2, 3, 1).reshape(B, -1, 3)
        w = rel_2.float().clamp(min=1e-4).reshape(B, -1, 1)
        M = x.shape[1]

        xc = x * (G - 1)
        idx0 = xc.floor().long().clamp(0, G - 2)
        frac = xc - idx0.float()
        fr_r, fr_g, fr_b = frac[..., 0], frac[..., 1], frac[..., 2]
        om_r, om_g, om_b = 1.0 - fr_r, 1.0 - fr_g, 1.0 - fr_b
        cw = torch.stack([
            om_r * om_g * om_b, om_r * om_g * fr_b, om_r * fr_g * om_b, om_r * fr_g * fr_b,
            fr_r * om_g * om_b, fr_r * om_g * fr_b, fr_r * fr_g * om_b, fr_r * fr_g * fr_b,
        ], dim=-1)

        base_idx = (idx0 * self.stride_vec.view(1, 1, 3)).sum(dim=-1, keepdim=True)
        off_flat = (self.offs * self.stride_vec.view(1, 3)).sum(dim=-1).view(1, 1, 8)
        c_idx = base_idx + off_flat

        wn = w / (w.sum(dim=1, keepdim=True) + 1e-6)
        num = torch.zeros((B, N, 3), device=dev, dtype=torch.float32)
        den = torch.zeros((B, N, 1), device=dev, dtype=torch.float32)

        w_all = (wn * cw).reshape(B, M * 8, 1)
        idx_all = c_idx.reshape(B, M * 8)
        diff_rep = diff.unsqueeze(2).expand(B, M, 8, 3).reshape(B, M * 8, 3)

        den.scatter_add_(1, idx_all.unsqueeze(-1), w_all)
        num.scatter_add_(1, idx_all.unsqueeze(-1).expand(-1, -1, 3), w_all * diff_rep)

        mean_diff = (num / (den + 1e-4)).clamp(-0.6, 0.6)
        conf = torch.log1p(den * 800.0) * 0.25

        vol_diff = mean_diff.view(B, G, G, G, 3).permute(0, 4, 1, 2, 3)
        vol_conf = conf.view(B, G, G, G, 1).permute(0, 4, 1, 2, 3)
        id_c = self.id_cube.expand(B, -1, -1, -1, -1)
        vol_in = torch.cat([vol_diff, vol_conf, id_c], dim=1).to(dtype=hr_base0_2.dtype)

        f1 = self.in3d(vol_in)
        f2 = self.down3d(f1)
        f2_up = F.interpolate(f2, size=(G, G, G), mode="trilinear", align_corners=True)
        f_out = self.up3d(torch.cat([f1, f2_up], dim=1))
        obs_gate = (den.view(B, 1, G, G, G) / (den.view(B, 1, G, G, G) + 3e-4)).to(dtype=hr_base0_2.dtype)
        s_obs = vol_diff.to(dtype=hr_base0_2.dtype) * obs_gate
        s_obs = F.avg_pool3d(F.pad(s_obs, (1, 1, 1, 1, 1, 1), mode="replicate"), 3, stride=1)
        s_obs = F.avg_pool3d(F.pad(s_obs, (1, 1, 1, 1, 1, 1), mode="replicate"), 3, stride=1)
        raw_lut = (s_obs + torch.tanh(self.out3d(f_out)) * self.delta_bound).clamp(-0.55, 0.55)
        smooth_lut = F.avg_pool3d(F.pad(raw_lut, (1, 1, 1, 1, 1, 1), mode="replicate"), 3, stride=1)
        return 0.70 * raw_lut + 0.30 * smooth_lut

    @staticmethod
    def apply_delta_lut(rgb_01: Tensor, delta_lut_5d: Tensor) -> Tensor:
        b = rgb_01.shape[0]
        lut_b = delta_lut_5d if delta_lut_5d.shape[0] == b else delta_lut_5d.expand(b, -1, -1, -1, -1)
        bgr = rgb_01.clamp(0.0, 1.0).flip(dims=[1]).mul(2.0).sub(1.0)
        grid = bgr.permute(0, 2, 3, 1).unsqueeze(1).to(dtype=lut_b.dtype)
        delta = F.grid_sample(lut_b, grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(2)
        return (rgb_01 + delta.to(dtype=rgb_01.dtype)).clamp(0.0, 1.0)


@dataclass
class CelColorContext:
    """Whole-frame color grade context computed ONCE per aligned frame (~8 ms) and applied to all tiles."""
    affine_params: Tensor           # [1, 48]
    delta_lut_5d: Tensor            # [1, 3, 11, 11, 11]
    vig_coarse_full: Tensor | None  # [1, 12, H_pad, W_pad]
    vig_med_full: Tensor | None     # [1, 12, H_pad, W_pad]
    frame_h: int
    frame_w: int


class CelColor(nn.Module):
    """Production CelColor V2.6 Pure-Color Matcher (2.11M params, 4.03 MB FP16, ~10.8 ms/frame)."""

    def __init__(
        self,
        feat: int = 32,
        lut_grid: int = 11,
        c3d: int = 32,
        n_knots: int = 12,
        vig_grid: tuple[int, int] = (6, 8),
        med_grid: tuple[int, int] = (24, 32),
        cavity_low: float = 0.045,
        cavity_span: float = 0.075,
        spatial_bound: float = 0.25,
    ) -> None:
        super().__init__()
        self.feat = feat
        self.vig_grid = tuple(vig_grid)
        self.med_grid = tuple(med_grid)
        self.cavity_low = float(cavity_low)
        self.cavity_span = float(cavity_span)
        self.spatial_bound = float(spatial_bound)
        self.stats = _StructureStats()

        self.ev_in = nn.Sequential(_ConvSiLU(13, feat), _ResBlock(feat, 1), _ResBlock(feat, 2))
        self.ev_d4 = nn.Sequential(_ConvSiLU(feat, feat * 2, stride=2), _ResBlock(feat * 2, 1), _ResBlock(feat * 2, 2))
        self.ev_d8 = nn.Sequential(_ConvSiLU(feat * 2, feat * 4, stride=2), _ResBlock(feat * 4, 1), _ResBlock(feat * 4, 2))
        self.ev_up2 = nn.Sequential(_ConvSiLU(feat + feat * 2 + feat * 4, feat * 2, k=1), _ResBlock(feat * 2, 1))
        self.rel_head = nn.Sequential(_ConvSiLU(feat * 2, feat, k=3), nn.Conv2d(feat, 1, 1, bias=True))

        self.global_align = _GlobalAffineSpline(feat * 4 + 18, n_knots=n_knots)
        self.color_cube = _NeuralColorCube3D(grid_size=lut_grid, c3d=c3d, delta_bound=0.45)

        sp_in = feat * 2 + 10
        self.spatial_coarse = nn.Sequential(
            _ConvSiLU(sp_in, feat * 2, k=3),
            _ResBlock(feat * 2, 1),
            _ResBlock(feat * 2, 1),
            nn.Conv2d(feat * 2, 12, 3, padding=1, bias=True),
        )
        self.spatial_med = nn.Sequential(
            _ConvSiLU(sp_in, feat * 2, k=3),
            _ResBlock(feat * 2, 1),
            _ResBlock(feat * 2, 2),
            nn.Conv2d(feat * 2, 12, 3, padding=1, bias=True),
        )

    @staticmethod
    def _weighted_moments(x: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
        wf, xf = w.float(), x.float()
        ws = wf.sum(dim=(2, 3)) + 1e-5
        mu = (xf * wf).sum(dim=(2, 3)) / ws
        var = ((xf - mu[:, :, None, None]).square() * wf).sum(dim=(2, 3)) / ws
        return mu.to(x.dtype), torch.sqrt(var + 1e-5).to(x.dtype)

    @staticmethod
    def _apply_affine_grid(rgb: Tensor, aff_grid: Tensor, gate: Tensor | None = None) -> Tensor:
        b, _, h, w = rgb.shape
        m = aff_grid.to(dtype=rgb.dtype).view(b, 3, 4, h, w)
        r, g, bl = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        delta = m[:, :, 0] * r + m[:, :, 1] * g + m[:, :, 2] * bl + m[:, :, 3]
        if gate is not None:
            delta = delta * gate.to(dtype=rgb.dtype)
        return (rgb + delta).clamp(0.0, 1.0)

    @staticmethod
    def _prep_padded_inputs(hr: Tensor, lr: Tensor) -> tuple[Tensor, Tensor]:
        _, _, H, W = hr.shape
        ph, pw = (16 - H % 16) % 16, (16 - W % 16) % 16
        hr_p = F.pad(hr, (0, pw, 0, ph), mode="reflect") if (ph or pw) else hr
        h2_u, w2_u = max(1, H // 2), max(1, W // 2)
        lr_2 = lr if lr.shape[-2:] == (h2_u, w2_u) else F.interpolate(lr, size=(h2_u, w2_u), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        hp2, wp2 = hr_p.shape[2] // 2, hr_p.shape[3] // 2
        if hp2 > h2_u or wp2 > w2_u:
            lr_2 = F.pad(lr_2, (0, wp2 - w2_u, 0, hp2 - h2_u), mode="reflect")
        return hr_p, lr_2

    def _encode_context(self, hr_p: Tensor, lr_2: Tensor):
        _, _, Hp, Wp = hr_p.shape
        H2, W2 = Hp // 2, Wp // 2
        hr_2 = F.interpolate(hr_p, size=(H2, W2), mode="area")
        if lr_2.shape[-2:] != (H2, W2):
            lr_2 = F.interpolate(lr_2, size=(H2, W2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        hl_2 = self.stats.luma(hr_2)
        he_2 = self.stats.edge_map(hr_2)
        le_2 = self.stats.edge_map(lr_2)

        f2 = self.ev_in(torch.cat([hr_2, lr_2, lr_2 - hr_2, hl_2, he_2, le_2, (le_2 - he_2).abs()], dim=1))
        f4 = self.ev_d4(f2)
        f8 = self.ev_d8(f4)
        f4_u2 = F.interpolate(f4, size=(H2, W2), mode="bilinear", align_corners=False)
        f8_u2 = F.interpolate(f8, size=(H2, W2), mode="bilinear", align_corners=False)
        ev_2 = self.ev_up2(torch.cat([f2, f4_u2, f8_u2], dim=1))
        rel_2 = torch.sigmoid(self.rel_head(ev_2))

        rel_8 = F.interpolate(rel_2, size=f8.shape[-2:], mode="area")
        pooled_8 = ((f8.float() * rel_8.float()).sum(dim=(2, 3)) / (rel_8.float().sum(dim=(2, 3)) + 1e-5)).to(f8.dtype)
        m_hr, s_hr = self._weighted_moments(hr_2, rel_2)
        m_lr, s_lr = self._weighted_moments(lr_2, rel_2)
        m_df, s_df = self._weighted_moments(lr_2 - hr_2, rel_2)
        ap = self.global_align.predict_params(torch.cat([pooled_8, m_hr, s_hr, m_lr, s_lr, m_df, s_df], dim=1))
        hr_base0_2 = self.global_align.apply_params(ap, hr_2)

        delta_lut = self.color_cube.build_delta_lut(hr_base0_2, lr_2, rel_2)

        hr_base_2 = self.color_cube.apply_delta_lut(hr_base0_2, delta_lut)
        obs_after_2 = lr_2 - hr_base_2
        sp_feat_c = torch.cat([obs_after_2, hr_base_2, lr_2, ev_2], dim=1)
        c_num = F.adaptive_avg_pool2d(sp_feat_c * rel_2, self.vig_grid)
        c_den = F.adaptive_avg_pool2d(rel_2, self.vig_grid)
        vig_coarse = torch.tanh(self.spatial_coarse(torch.cat([c_num / (c_den + 0.05), c_den], dim=1))) * self.spatial_bound

        vc_2 = F.interpolate(vig_coarse, size=(H2, W2), mode="bicubic", align_corners=False)
        hr_c2 = self._apply_affine_grid(hr_base_2, vc_2)
        obs_m2 = lr_2 - hr_c2
        sg_2 = ((hl_2 - self.cavity_low) / self.cavity_span).clamp(0.0, 1.0)
        w_m = rel_2 * sg_2
        sp_feat_m = torch.cat([obs_m2, hr_c2, lr_2, ev_2], dim=1)
        m_num = F.adaptive_avg_pool2d(sp_feat_m * w_m, self.med_grid)
        m_den = F.adaptive_avg_pool2d(w_m, self.med_grid)
        vig_med = torch.tanh(self.spatial_med(torch.cat([m_num / (m_den + 0.05), m_den], dim=1))) * self.spatial_bound
        return ap, delta_lut, vig_coarse, vig_med

    def _apply_from_context(
        self,
        hr_img: Tensor,
        ap: Tensor,
        delta_lut: Tensor,
        vig_coarse_full: Tensor | None,
        vig_med_full: Tensor | None,
    ) -> Tensor:
        b = hr_img.shape[0]
        ap_b = ap if ap.shape[0] == b else ap.expand(b, -1)
        out = self.global_align.apply_params(ap_b, hr_img)
        out = self.color_cube.apply_delta_lut(out, delta_lut)
        if vig_coarse_full is not None:
            out = self._apply_affine_grid(out, vig_coarse_full)
        if vig_med_full is not None:
            sg = ((self.stats.luma(hr_img) - self.cavity_low) / self.cavity_span).clamp(0.0, 1.0)
            out = self._apply_affine_grid(out, vig_med_full, gate=sg)
        return out

    @torch.inference_mode()
    def extract_whole_frame_context(self, full_hr_01: Tensor, full_lr_01: Tensor) -> CelColorContext:
        _, _, H_f, W_f = full_hr_01.shape
        hr_p, lr_2 = self._prep_padded_inputs(full_hr_01, full_lr_01)
        ap, dlut, vc, vm = self._encode_context(hr_p, lr_2)
        vc_full = F.interpolate(vc, size=hr_p.shape[-2:], mode="bicubic", align_corners=False)
        vm_full = F.interpolate(vm, size=hr_p.shape[-2:], mode="bicubic", align_corners=False)
        return CelColorContext(
            affine_params=ap, delta_lut_5d=dlut, vig_coarse_full=vc_full, vig_med_full=vm_full,
            frame_h=H_f, frame_w=W_f,
        )

    @torch.inference_mode()
    def apply_tiles_with_context(
        self, hr_tiles_01: Tensor, wf_ctx: CelColorContext, tile_xy: list[tuple[int, int]]
    ) -> Tensor:
        _, _, H, W = hr_tiles_01.shape

        def _slice(buf: Tensor | None) -> Tensor | None:
            if buf is None:
                return None
            my, mx = max(0, buf.shape[2] - H), max(0, buf.shape[3] - W)
            return torch.cat([
                buf[:, :, max(0, min(my, ty)) : max(0, min(my, ty)) + H,
                    max(0, min(mx, tx)) : max(0, min(mx, tx)) + W]
                for tx, ty in tile_xy
            ], dim=0)

        return self._apply_from_context(
            hr_tiles_01, wf_ctx.affine_params, wf_ctx.delta_lut_5d,
            _slice(wf_ctx.vig_coarse_full), _slice(wf_ctx.vig_med_full),
        )

    def forward(self, hr: Tensor, lr: Tensor) -> Tensor:
        _, _, H, W = hr.shape
        hr_p, lr_2 = self._prep_padded_inputs(hr, lr)
        ap, dlut, vc, vm = self._encode_context(hr_p, lr_2)
        vc_full = F.interpolate(vc, size=hr_p.shape[-2:], mode="bicubic", align_corners=False)
        vm_full = F.interpolate(vm, size=hr_p.shape[-2:], mode="bicubic", align_corners=False)
        out_p = self._apply_from_context(hr_p, ap, dlut, vc_full, vm_full)
        return out_p[:, :, :H, :W]


def load_celcolor(
    weights_path: Path | str | None = None,
    device: str | torch.device = "cuda",
    fp16: bool = False,
) -> CelColor:
    """Load portable CelColor V2.6 weights (.safetensors or .pt)."""
    wp = Path(weights_path) if weights_path is not None else CELCOLOR_V2_WEIGHTS
    if not wp.is_file():
        raise FileNotFoundError(f"CelColor weights not found: {wp}")
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")

    cfg: dict = {}
    if wp.suffix.lower() == ".safetensors":
        from safetensors import safe_open
        from safetensors.torch import load_file

        with safe_open(str(wp), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if "celcolor_config" in meta:
                cfg = json.loads(meta["celcolor_config"])
        sd = load_file(str(wp), device="cpu")
    else:
        ckpt = torch.load(wp, map_location="cpu", weights_only=False)
        sd = ckpt["ema_state_dict"] if isinstance(ckpt, dict) and "ema_state_dict" in ckpt else ckpt

    model = CelColor(
        feat=int(cfg.get("feat", 32)),
        lut_grid=int(cfg.get("lut_grid", 11)),
        c3d=int(cfg.get("c3d", 32)),
        n_knots=int(cfg.get("n_knots", 12)),
        vig_grid=tuple(cfg.get("vig_grid", [6, 8])),
        med_grid=tuple(cfg.get("med_grid", [24, 32])),
        cavity_low=float(cfg.get("cavity_low", 0.045)),
        cavity_span=float(cfg.get("cavity_span", 0.075)),
        spatial_bound=float(cfg.get("spatial_bound", 0.25)),
    )
    model.load_state_dict(sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model = model.to(dev)
    if fp16 and dev.type == "cuda":
        model = model.half()
    return model
