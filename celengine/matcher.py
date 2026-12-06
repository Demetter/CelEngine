"""CelEngine V8 Temporal Frame Matcher (Multi-NVDEC Parallel Scan + 2-Pass Piecewise-VFR Potts DP + NV12 GPU Burst Lock & Peak-Box Ghost Guard).

Major V8 Upgrades over V7:
  - Raw-NV12 GPU-Direct Burst Lock (`select_exact_joint_burst_gpu` / `select_exact_burst_frame_gpu`): accepts compact
    NV12 bursts directly from V8's keyframe-split NVDEC decoder, halving burst RAM & PCIe bandwidth and eliminating
    redundant CPU luma conversion inside `verify_decoded_against_scan`.
  - Localized 80x80 Peak-Box Analog Sprite-Ghost Guard: checks direct temporal neighbors (`u0 +- 1`) inside the peak
    moving-cel box to catch faint small-sprite VHS/analog field-blend ghosts (`bdrop >= 0.48, min_mse >= 220`) that
    whole-frame noise can dilute, with zero false rejections on clean frames.
  - Preserves all V7 wins: Multi-NVDEC parallel scan, 2-Pass Piecewise-VFR Potts DP, Symmetric-Wiener-PSF + 64x64
    peak-box + shift-invariant ConvNeXt `D_min` burst lock, and zero-extra-seek LR +-1 telecine rescue.
"""
from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .aligner import apply_sym_psf_rgb_gpu, estimate_symmetric_wiener_psf_gpu
from .decoder import (
    VideoMeta,
    nv12_batch_to_rgb_gpu,
    nv12_batch_to_rgb_hq_gpu,
    plan_nvdec_scan_segments,
    probe_video,
    stream_nv12_frames,
    stream_nv12_segment,
)
from .models import ConvNeXtSmallBackbone, DinoV2Reg, shift_gain_decomposition


@dataclass
class ScanData:
    meta: VideoMeta
    embeddings: np.ndarray        # [N, D] float16 L2-normalized DINOv2-reg global+regional
    small_gray: np.ndarray        # [N, 96, 128] uint8 for micro-motion & exact orientation-edge fine lock
    motion: np.ndarray            # [N] float32 inter-frame L1 motion energy
    complexity: np.ndarray        # [N] float32 Laplacian detail score
    comb_score: np.ndarray        # [N] float32 field-comb indicator
    luma_std: np.ndarray          # [N] float32 frame contrast (suppresses black fades in DP!)
    elapsed_sec: float
    _gpu_eh: torch.Tensor | None = None
    _gpu_bh: torch.Tensor | None = None
    _gpu_bh_tmap: tuple[float, float, float, float] | None = None


@dataclass
class MatchedShot:
    shot_index: int
    hr_start: int
    hr_end: int
    hr_pick: int
    lr_pick: int
    offset: int
    dino_sim: float
    edge_sim: float
    margin: float
    motion_score: float
    detail_score: float
    hr_pick_alt: int = -1
    lr_pick_alt: int = -1
    rival_verdict: str = "unchecked"
    rival_alpha: float = 0.0
    rival_dino_gap: float = 0.0


def verify_decoded_against_scan(
    rgb_frame: np.ndarray,
    scan: ScanData,
    expected_idx: int,
    min_ncc: float = 0.78,
    nv12_hw: tuple[int, int] | None = None,
) -> tuple[bool, float]:
    """Verify sought full-res frame (RGB24 or raw NV12) matches sequential scan thumbnail (immune to broken MKV seeks!)."""
    if expected_idx < 0 or expected_idx >= len(scan.small_gray):
        return False, 0.0
    g_ref = scan.small_gray[expected_idx].astype(np.float32)
    if g_ref.std() < 4.0:
        return True, 1.0
    if nv12_hw is not None:
        gray_src = rgb_frame[: nv12_hw[0], : nv12_hw[1]]
    elif rgb_frame.ndim == 2:
        gray_src = rgb_frame
    else:
        gray_src = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
    g_dec = cv2.resize(gray_src, (128, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
    a = g_ref[6:-6, 6:-6].ravel(); b = g_dec[6:-6, 6:-6].ravel()
    a = a - a.mean(); b = b - b.mean()
    ncc = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
    return (ncc >= min_ncc), ncc


@dataclass
class BurstLockResult:
    accepted: bool
    verdict: str               # "ok", "static_hold", "pan_locked", "telecine_blend", "ambiguous_tie", "wrong_pose_outside_burst", "wrong_pose_static_hold"
    best_hr_idx: int
    initial_hr_idx: int
    burst_shift: int
    n_burst_frames: int
    n_unique_drawings: int
    winner_score: float
    runner_up_score: float
    winner_margin: float
    cn_gap: float
    blend_alpha: float
    blend_mse_drop: float


def _finalize_scan(meta: VideoMeta, emb_chunks, gray_chunks, mot_chunks, comp_chunks, comb_chunks, std_chunks, dt: float) -> ScanData:
    if not emb_chunks:
        raise RuntimeError(f"Decoded 0 frames from {meta.path}")
    embeddings = np.concatenate(emb_chunks, axis=0)
    small_gray = np.concatenate(gray_chunks, axis=0)
    motion = np.concatenate(mot_chunks, axis=0)
    complexity = np.concatenate(comp_chunks, axis=0)
    comb_score = np.concatenate(comb_chunks, axis=0)
    luma_std = np.concatenate(std_chunks, axis=0)
    return ScanData(meta, embeddings, small_gray, motion, complexity, comb_score, luma_std, dt)


@torch.inference_mode()
def _process_nv12_gpu_batch(
    nv12_batch: np.ndarray,
    scan_h: int,
    scan_w: int,
    dino: DinoV2Reg,
    norm_crop: tuple[float, float, float, float] | None = None,
    bt709: bool = True,
    motion_thr: float = 0.0085,
    max_hold_run: int = 4,
    prev_gray_u8: torch.Tensor | None = None,
    prev_emb: torch.Tensor | None = None,
):
    """Motion-Adaptive Smart DINOv2 Scan with 1-op vectorized GPU embedding gather."""
    t_rgb = nv12_batch_to_rgb_gpu(nv12_batch, scan_h, scan_w, dino.device, bt709=bt709)
    if norm_crop is not None:
        fx0, fy0, fx1, fy1 = norm_crop
        x0 = max(0, min(scan_w - 16, int(round(fx0 * scan_w))))
        y0 = max(0, min(scan_h - 16, int(round(fy0 * scan_h))))
        x1 = max(x0 + 16, min(scan_w, int(round(fx1 * scan_w))))
        y1 = max(y0 + 16, min(scan_h, int(round(fy1 * scan_h))))
        if x0 > 0 or y0 > 0 or x1 < scan_w or y1 < scan_h:
            t_rgb = F.interpolate(t_rgb[:, :, y0:y1, x0:x1], size=(168, 224), mode="bilinear", align_corners=False)

    B = t_rgb.shape[0]
    gray_full = 0.299 * t_rgb[:, 0:1] + 0.587 * t_rgb[:, 1:2] + 0.114 * t_rgb[:, 2:3]
    v_alt = (gray_full[:, :, 2:, :] + gray_full[:, :, :-2, :] - 2.0 * gray_full[:, :, 1:-1, :]).abs().mean(dim=(1, 2, 3))
    g_small = F.interpolate(gray_full, size=(96, 128), mode="area")
    lap = (
        g_small[:, :, 1:-1, :-2] + g_small[:, :, 1:-1, 2:]
        + g_small[:, :, :-2, 1:-1] + g_small[:, :, 2:, 1:-1]
        - 4.0 * g_small[:, :, 1:-1, 1:-1]
    ).abs().mean(dim=(1, 2, 3))
    lstd = g_small.std(dim=(1, 2, 3))

    g_u8 = (g_small.squeeze(1) * 255.0).clamp(0, 255).byte()
    g_f = g_u8.float()
    mot = torch.zeros(B, device=dino.device, dtype=torch.float32)
    if B > 1:
        mot[1:] = (g_f[1:] - g_f[:-1]).abs().mean(dim=(1, 2)) * (1.0 / 255.0)
    if prev_gray_u8 is not None and B > 0:
        mot[0] = (g_f[0] - prev_gray_u8.float()).abs().mean() * (1.0 / 255.0)

    mot_cpu = mot.cpu().numpy()
    key_idx: list[int] = []
    has_prev = prev_emb is not None
    grp = np.empty(B, dtype=np.int64)
    cur_slot = 0 if has_prev else -1
    run = 0
    for i in range(B):
        if (i == 0 and not has_prev) or mot_cpu[i] > motion_thr or run >= max_hold_run:
            key_idx.append(i)
            cur_slot = (len(key_idx) if has_prev else len(key_idx) - 1)
            run = 0
        else:
            run += 1
        grp[i] = cur_slot

    if key_idx:
        key_t = torch.tensor(key_idx, device=dino.device, dtype=torch.long)
        emb_keys = dino.encode_video_descriptors(t_rgb.index_select(0, key_t), target_hw=(168, 224))
        bank = torch.cat([prev_emb.to(emb_keys.dtype).unsqueeze(0), emb_keys], dim=0) if has_prev else emb_keys
        emb = bank.index_select(0, torch.from_numpy(grp).to(dino.device))
    else:
        assert prev_emb is not None
        emb = prev_emb.unsqueeze(0).expand(B, -1)

    last_g = g_u8[-1].clone() if B > 0 else prev_gray_u8
    last_e = emb[-1].clone() if B > 0 else prev_emb
    return (
        emb.half().cpu().numpy(),
        g_u8.cpu().numpy(),
        mot_cpu,
        lap.cpu().numpy().astype(np.float32),
        v_alt.cpu().numpy().astype(np.float32),
        lstd.cpu().numpy().astype(np.float32),
        last_g,
        last_e,
    )


def _crop_to_norm(meta: VideoMeta, crop: tuple[int, int, int, int] | None) -> tuple[float, float, float, float] | None:
    if crop is None:
        return None
    cx, cy, cw, ch = crop
    if cx <= 2 and cy <= 2 and cw >= meta.width - 4 and ch >= meta.height - 4:
        return None
    return (cx / float(meta.width), cy / float(meta.height), (cx + cw) / float(meta.width), (cy + ch) / float(meta.height))


def _scan_single_video_fallback(
    meta: VideoMeta,
    sw: int,
    sh: int,
    nc: tuple[float, float, float, float] | None,
    dino: DinoV2Reg,
    bt709: bool,
    use_nvdec: bool,
    max_frames: int | None,
    batch_size: int,
) -> ScanData:
    t0 = time.perf_counter()
    acc = ([], [], [], [], [], [])
    pg = pe = None
    for b in stream_nv12_frames(meta.path, out_w=sw, out_h=sh, use_nvdec=use_nvdec, max_frames=max_frames, batch_size=batch_size):
        e, g, m_arr, c, cb, s, pg, pe = _process_nv12_gpu_batch(b, sh, sw, dino, nc, bt709=bt709, prev_gray_u8=pg, prev_emb=pe)
        for lst, val in zip(acc, (e, g, m_arr, c, cb, s)):
            lst.append(val)
    return _finalize_scan(meta, *acc, time.perf_counter() - t0)


def scan_pair_parallel_gpu(
    hr_path: str,
    lr_path: str,
    dino: DinoV2Reg,
    hr_crop: tuple[int, int, int, int] | None = None,
    lr_crop: tuple[int, int, int, int] | None = None,
    max_frames: int | None = None,
    batch_size: int = 192,
    use_nvdec: bool = True,
    on_progress=None,
) -> tuple[ScanData, ScanData]:
    """V7 Exact Keyframe-Split Multi-NVDEC Parallel Motion-Adaptive Scan (saturates dual RTX 5090 NVDEC engines!)."""
    t0 = time.perf_counter()
    hr_meta, lr_meta = probe_video(hr_path), probe_video(lr_path)
    hr_nc = _crop_to_norm(hr_meta, hr_crop)
    lr_nc = _crop_to_norm(lr_meta, lr_crop)

    hr_sw, hr_sh = (256, 176) if hr_nc is not None else (224, 168)
    lr_sw, lr_sh = (240, 176) if lr_nc is not None else (224, 168)

    # Plan exact IDR-keyframe-split parallel NVDEC scan segments for HR (2 segs on episodes, 3 on films!)
    hr_mode, hr_segs = plan_nvdec_scan_segments(hr_meta.path, hr_sw, hr_sh, use_nvdec=use_nvdec, max_frames=max_frames)
    # When HR saturates dual hardware NVDEC engines AND LR is compact SD (<=576p), decode LR cleanly on CPU
    # so HR gets 100% of both NVDEC engines while LR finishes well ahead on CPU!
    lr_use_nvdec = use_nvdec
    if hr_segs and hr_mode == "scale_cuda" and lr_meta.height <= 576 and lr_meta.codec.lower() in ("h264", "mpeg2video") and "10" not in lr_meta.pix_fmt.lower():
        lr_use_nvdec = False
    elif (
        use_nvdec
        and hr_meta.codec.lower() == "h264" and hr_meta.height >= 1000
        and lr_meta.codec.lower() == "h264" and lr_meta.height <= 576
        and "10" not in lr_meta.pix_fmt.lower()
        and lr_meta.frame_count > 50000
    ):
        lr_use_nvdec = False

    lr_mode, lr_segs = plan_nvdec_scan_segments(lr_meta.path, lr_sw, lr_sh, use_nvdec=lr_use_nvdec, max_frames=max_frames, n_segs=2) if lr_use_nvdec else ("cpu", [])

    q: queue.Queue = queue.Queue(maxsize=24)
    errs: list[Exception] = []
    threads: list[threading.Thread] = []

    stream_specs: list[tuple[str, int, int]] = []  # (tag, seg_idx, expected_n)

    def _spawn_stream(tag: str, meta: VideoMeta, sw: int, sh: int, mode: str, segs: list[tuple[int, float, int]], nv_flag: bool):
        if segs:
            for si, (_, s_pts, n_f) in enumerate(segs):
                stream_specs.append((tag, si, n_f))
                def _seg_reader(_tag=tag, _si=si, _p=meta.path, _sw=sw, _sh=sh, _pts=s_pts, _nf=n_f, _md=mode):
                    ts = time.perf_counter()
                    try:
                        for b in stream_nv12_segment(_p, _sw, _sh, _pts, _nf, _md, batch_size=batch_size):
                            q.put((_tag, _si, b))
                    except Exception as exc:
                        errs.append(exc)
                    finally:
                        q.put((_tag + "_DONE", _si, time.perf_counter() - ts))
                th = threading.Thread(target=_seg_reader, daemon=True)
                th.start()
                threads.append(th)
        else:
            stream_specs.append((tag, 0, -1))
            def _single_reader(_tag=tag, _p=meta.path, _sw=sw, _sh=sh, _nv=nv_flag):
                ts = time.perf_counter()
                try:
                    for b in stream_nv12_frames(_p, out_w=_sw, out_h=_sh, use_nvdec=_nv, max_frames=max_frames, batch_size=batch_size):
                        q.put((_tag, 0, b))
                except Exception as exc:
                    errs.append(exc)
                finally:
                    q.put((_tag + "_DONE", 0, time.perf_counter() - ts))
            th = threading.Thread(target=_single_reader, daemon=True)
            th.start()
            threads.append(th)

    _spawn_stream("hr", hr_meta, hr_sw, hr_sh, hr_mode, hr_segs, use_nvdec)
    _spawn_stream("lr", lr_meta, lr_sw, lr_sh, lr_mode, lr_segs, lr_use_nvdec)

    acc: dict[tuple[str, int], tuple[list, list, list, list, list, list]] = {(t, si): ([], [], [], [], [], []) for t, si, _ in stream_specs}
    prev_g: dict[tuple[str, int], torch.Tensor | None] = {(t, si): None for t, si, _ in stream_specs}
    prev_e: dict[tuple[str, int], torch.Tensor | None] = {(t, si): None for t, si, _ in stream_specs}
    frames_seen = {"hr": 0, "lr": 0}
    seg_got: dict[tuple[str, int], int] = {(t, si): 0 for t, si, _ in stream_specs}
    total_est = (max_frames or hr_meta.frame_count) + (max_frames or lr_meta.frame_count)
    last_prog = t0
    done = 0
    total_streams = len(stream_specs)

    while done < total_streams:
        tag, si, payload = q.get()
        if tag.endswith("_DONE"):
            done += 1
            continue
        key = (tag, si)
        if tag == "hr":
            e, g, m_arr, c, cb, s, prev_g[key], prev_e[key] = _process_nv12_gpu_batch(
                payload, hr_sh, hr_sw, dino, hr_nc, bt709=True, prev_gray_u8=prev_g[key], prev_emb=prev_e[key]
            )
        else:
            e, g, m_arr, c, cb, s, prev_g[key], prev_e[key] = _process_nv12_gpu_batch(
                payload, lr_sh, lr_sw, dino, lr_nc, bt709=(lr_meta.height >= 720), prev_gray_u8=prev_g[key], prev_emb=prev_e[key]
            )
        ec, gc, mc, cc, bc, sc = acc[key]
        ec.append(e); gc.append(g); mc.append(m_arr); cc.append(c); bc.append(cb); sc.append(s)
        seg_got[key] += len(g)
        frames_seen[tag] += len(g)
        if on_progress is not None and (time.perf_counter() - last_prog >= 2.5):
            last_prog = time.perf_counter()
            on_progress(frames_seen["hr"] + frames_seen["lr"], total_est, last_prog - t0, frames_seen["hr"], frames_seen["lr"])

    for th in threads:
        th.join()
    if errs:
        raise errs[0]

    dt = time.perf_counter() - t0

    def _assemble(tag: str, meta: VideoMeta, sw: int, sh: int, nc, bt709: bool, nv_flag: bool) -> ScanData:
        tag_specs = sorted([(si, exp) for t, si, exp in stream_specs if t == tag])
        # Verify exact segment frame counts when split; fall back seamlessly to single stream if any segment short-read!
        if len(tag_specs) > 1:
            for si, exp in tag_specs:
                if exp > 0 and seg_got[(tag, si)] < exp - 2:
                    return _scan_single_video_fallback(meta, sw, sh, nc, dino, bt709, nv_flag, max_frames, batch_size)
        merged = ([], [], [], [], [], [])
        seam_offsets: list[int] = []
        cur_n = 0
        for si, _ in tag_specs:
            if cur_n > 0:
                seam_offsets.append(cur_n)
            seg_acc = acc[(tag, si)]
            for k_i in range(6):
                merged[k_i].extend(seg_acc[k_i])
            cur_n += seg_got[(tag, si)]
        scan = _finalize_scan(meta, *merged, dt)
        # Recompute exact inter-frame L1 motion across segment seams!
        for s_pos in seam_offsets:
            if 0 < s_pos < len(scan.small_gray):
                scan.motion[s_pos] = float(np.abs(scan.small_gray[s_pos].astype(np.float32) - scan.small_gray[s_pos - 1].astype(np.float32)).mean() / 255.0)
        return scan

    hr_scan = _assemble("hr", hr_meta, hr_sw, hr_sh, hr_nc, True, use_nvdec)
    lr_scan = _assemble("lr", lr_meta, lr_sw, lr_sh, lr_nc, (lr_meta.height >= 720), lr_use_nvdec)
    return hr_scan, lr_scan


def estimate_coarse_offset_range(
    hr_scan: ScanData,
    lr_scan: ScanData,
    device: torch.device,
    stride: int = 12,
    pad_radius: int = 360,
) -> tuple[int, float, int, int, float]:
    """Full-video GPU FP16 similarity matrix -> detects BOTH global offset AND mixed-FPS slope."""
    hr_emb, lr_emb = hr_scan.embeddings, lr_scan.embeddings
    eh = torch.from_numpy(hr_emb[::stride]).to(device, dtype=torch.float16)
    el = torch.from_numpy(lr_emb[::stride]).to(device, dtype=torch.float16)
    sim = (eh @ el.T).float()
    nh_s, nl_s = sim.shape

    max_per_hr, best_lr_idx = sim.max(dim=1)
    good = max_per_hr > 0.72
    if int(good.sum()) < 8:
        good = max_per_hr > float(torch.quantile(max_per_hr, 0.82))

    hr_pos = (torch.arange(nh_s, device=device)[good] * stride).cpu().numpy().astype(np.float64)
    lr_pos = (best_lr_idx[good] * stride).cpu().numpy().astype(np.float64)
    if len(hr_pos) == 0:
        return 0, 0.0, -pad_radius, pad_radius, 1.0

    nom_slope = float(lr_scan.meta.fps) / max(1.0, float(hr_scan.meta.fps))
    if abs(nom_slope - 1.0) < 0.004:
        nom_slope = 1.0

    slope = nom_slope
    if len(hr_pos) >= 24:
        sub_i = np.linspace(0, len(hr_pos) - 1, min(120, len(hr_pos))).astype(int)
        hp, lp = hr_pos[sub_i], lr_pos[sub_i]
        dh = hp[:, None] - hp[None, :]
        dl = lp[:, None] - lp[None, :]
        mask_p = dh > max(400.0, 0.15 * len(hr_emb))
        if mask_p.sum() >= 20:
            est_s = float(np.median(dl[mask_p] / dh[mask_p]))
            if 0.72 < est_s < 1.35:
                if abs(est_s - 1.0) < 0.003 and abs(nom_slope - 1.0) < 0.003:
                    slope = 1.0
                elif abs(est_s - nom_slope) < 0.015:
                    slope = nom_slope
                else:
                    slope = est_s

    diffs = np.round(lr_pos - slope * hr_pos).astype(np.int64)
    lo_d, hi_d = int(diffs.min()), int(diffs.max())
    bins = max(1, (hi_d - lo_d) // 8 + 1)
    hist, edges = np.histogram(diffs, bins=bins, range=(lo_d - 4, hi_d + 4))
    best_bin = int(np.argmax(hist))
    c_lo, c_hi = edges[best_bin] - 16, edges[best_bin + 1] + 16
    in_mode = diffs[(diffs >= c_lo) & (diffs <= c_hi)]
    best_offset = int(np.round(np.median(in_mode))) if len(in_mode) else int(np.median(diffs))

    p02, p98 = int(np.percentile(diffs, 2)), int(np.percentile(diffs, 98))
    off_min = max(-int(round(slope * len(hr_emb))) + 1, min(best_offset, max(p02, best_offset - 3600)) - pad_radius)
    off_max = min(len(lr_emb) - 1, max(best_offset, min(p98, best_offset + 3600)) + pad_radius)
    peak_sim = float(max_per_hr[good].median().item()) if int(good.sum()) else 0.0
    return best_offset, peak_sim, int(off_min), int(off_max), float(slope)


@torch.inference_mode()
def _fit_thumbnail_map_gpu(hr_scan: ScanData, lr_scan: ScanData, pairs: list[tuple[int, int]], device: torch.device) -> tuple[float, float, float, float]:
    if not pairs:
        return 1.0, 0.0, 1.0, 0.0
    H, W = 96, 128
    hs = torch.from_numpy(np.stack([hr_scan.small_gray[h] for h, _ in pairs])).to(device).unsqueeze(1).float()
    ls = torch.from_numpy(np.stack([lr_scan.small_gray[l] for _, l in pairs])).to(device).unsqueeze(1).float()

    def _bp_norm(x):
        gx = F.pad(x[:, :, :, 2:] - x[:, :, :, :-2], (1, 1, 0, 0))
        gy = F.pad(x[:, :, 2:, :] - x[:, :, :-2, :], (0, 0, 1, 1))
        e = torch.hypot(gx, gy)[:, :, 6:-6, 6:-6]
        e = e - e.mean(dim=(2, 3), keepdim=True)
        return e / (e.std(dim=(2, 3), keepdim=True) + 1e-4)

    eh = _bp_norm(hs)
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, H, device=device), torch.linspace(-1.0, 1.0, W, device=device), indexing="ij")
    best = (1.0, 0.0, 1.0, 0.0)
    best_sc = -1e9

    def _eval(sx, tx, sy, ty):
        g = torch.stack([xx * sx + tx * (2.0 / W), yy * sy + ty * (2.0 / H)], dim=-1).unsqueeze(0).expand(len(pairs), -1, -1, -1)
        lw = F.grid_sample(ls, g, mode="bilinear", padding_mode="border", align_corners=True)
        return float((eh * _bp_norm(lw)).mean().item())

    for sx in (0.86, 0.92, 0.98, 1.04, 1.12):
        for sy in (sx, sx * 0.94, sx * 1.06):
            sc = _eval(sx, 0.0, sy, 0.0)
            if sc > best_sc:
                best_sc, best = sc, (sx, 0.0, sy, 0.0)
    sx0, tx0, sy0, ty0 = best
    for step_s, step_t in ((0.025, 3.0), (0.009, 1.2), (0.003, 0.4)):
        for dsx in (-step_s, 0.0, step_s):
            for dsy in (-step_s, 0.0, step_s):
                sc = _eval(sx0 + dsx, tx0, sy0 + dsy, ty0)
                if sc > best_sc:
                    best_sc, sx0, sy0 = sc, sx0 + dsx, sy0 + dsy
        for dtx in (-step_t, 0.0, step_t):
            for dty in (-step_t, 0.0, step_t):
                sc = _eval(sx0, tx0 + dtx, sy0, ty0 + dty)
                if sc > best_sc:
                    best_sc, tx0, ty0 = sc, tx0 + dtx, ty0 + dty
    return float(sx0), float(tx0), float(sy0), float(ty0)


@torch.inference_mode()
def _build_bp_edge_bank_gpu(small_gray: np.ndarray, device: torch.device, tmap: tuple[float, float, float, float] | None = None) -> torch.Tensor:
    """Signed-Gradient Orientation Edge Bank (1728-d FP16: [lp, gx, gy, emag] at 18x24)."""
    N, H, W = small_gray.shape
    out = torch.empty((N, 1728), device=device, dtype=torch.float16)
    if tmap is not None:
        sx, tx, sy, ty = tmap
        yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, H, device=device), torch.linspace(-1.0, 1.0, W, device=device), indexing="ij")
        grid1 = torch.stack([xx * sx + tx * (2.0 / W), yy * sy + ty * (2.0 / H)], dim=-1).unsqueeze(0)
    else:
        grid1 = None

    for s in range(0, N, 1024):
        e = min(N, s + 1024)
        x = torch.from_numpy(small_gray[s:e]).to(device).unsqueeze(1).float()
        if grid1 is not None:
            x = F.grid_sample(x, grid1.expand(e - s, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=True)
        xi = x[:, :, 4:-4, 4:-4]
        gx = F.pad(xi[:, :, :, 2:] - xi[:, :, :, :-2], (1, 1, 0, 0))
        gy = F.pad(xi[:, :, 2:, :] - xi[:, :, :-2, :], (0, 0, 1, 1))
        emag = torch.log1p(torch.hypot(gx, gy))
        gx_s = torch.sign(gx) * torch.log1p(gx.abs())
        gy_s = torch.sign(gy) * torch.log1p(gy.abs())

        def _pn(t: torch.Tensor) -> torch.Tensor:
            p = F.interpolate(t, size=(18, 24), mode="area").flatten(1)
            return (p - p.mean(1, keepdim=True)) / (p.std(1, keepdim=True) + 1e-4)

        out[s:e] = F.normalize(torch.cat([
            0.40 * _pn(xi),
            0.55 * _pn(gx_s),
            0.55 * _pn(gy_s),
            0.50 * _pn(emag),
        ], dim=1), dim=1).half()
    return out


def _dp_uniform_gpu(costs: torch.Tensor, max_drift: int, lam_cad: float, lam_jmp: float) -> tuple[np.ndarray, np.ndarray]:
    """GPU O(T*K) Potts DP for wide Pass-1 search ranges (K > 1000, e.g. split films)."""
    T, K = costs.shape
    dev = costs.device
    dp = costs[0].clone()
    back = torch.zeros((T, K), device=dev, dtype=torch.int32)
    idx_ar = torch.arange(K, device=dev, dtype=torch.int32)
    for t in range(1, T):
        best_val = dp.clone()
        best_prev = idx_ar.clone()
        for d_step in range(1, min(max_drift + 1, K)):
            pen = lam_cad * float(d_step)
            c_l = dp[:-d_step] + pen
            m_l = c_l < best_val[d_step:]
            best_val[d_step:] = torch.where(m_l, c_l, best_val[d_step:])
            best_prev[d_step:] = torch.where(m_l, idx_ar[:-d_step], best_prev[d_step:])
            c_r = dp[d_step:] + pen
            m_r = c_r < best_val[:-d_step]
            best_val[:-d_step] = torch.where(m_r, c_r, best_val[:-d_step])
            best_prev[:-d_step] = torch.where(m_r, idx_ar[d_step:], best_prev[:-d_step])
        g_val, g_idx = torch.min(dp, dim=0)
        j_val = g_val + lam_jmp
        m_j = j_val < best_val
        best_val = torch.where(m_j, j_val, best_val)
        best_prev = torch.where(m_j, g_idx.to(torch.int32), best_prev)
        dp = costs[t] + best_val
        back[t] = best_prev
    back_np = back.cpu().numpy()
    costs_np = costs.cpu().numpy()
    state = int(torch.argmin(dp).item())
    path_idx = np.empty(T, dtype=np.int32)
    path_cost = np.empty(T, dtype=np.float32)
    for t in range(T - 1, -1, -1):
        path_idx[t] = state
        path_cost[t] = costs_np[t, state]
        state = int(back_np[t, state])
    return path_idx, path_cost


def _dp_1d_numpy(costs_np: np.ndarray, center_off: np.ndarray | None, max_drift: int, lam_cad: float, lam_jmp: float) -> tuple[np.ndarray, np.ndarray]:
    """Ultra-fast vectorized CPU NumPy O(T*K) Potts DP (~10 ms for T=3000, K=65 — zero CUDA kernel launch overhead!)."""
    T, K = costs_np.shape
    dp = costs_np[0].astype(np.float32).copy()
    back = np.zeros((T, K), dtype=np.int32)
    idx_ar = np.arange(K, dtype=np.int32)
    band_r = K // 2

    if center_off is None:
        for t in range(1, T):
            best_val = dp.copy()
            best_prev = idx_ar.copy()
            for d_step in range(1, min(max_drift + 1, K)):
                pen = lam_cad * float(d_step)
                c_l = dp[:-d_step] + pen
                m_l = c_l < best_val[d_step:]
                best_val[d_step:] = np.where(m_l, c_l, best_val[d_step:])
                best_prev[d_step:] = np.where(m_l, idx_ar[:-d_step], best_prev[d_step:])
                c_r = dp[d_step:] + pen
                m_r = c_r < best_val[:-d_step]
                best_val[:-d_step] = np.where(m_r, c_r, best_val[:-d_step])
                best_prev[:-d_step] = np.where(m_r, idx_ar[d_step:], best_prev[:-d_step])
            g_idx = int(np.argmin(dp))
            j_val = float(dp[g_idx]) + lam_jmp
            m_j = j_val < best_val
            best_val = np.where(m_j, j_val, best_val)
            best_prev = np.where(m_j, g_idx, best_prev)
            dp = costs_np[t] + best_val
            back[t] = best_prev
    else:
        for t in range(1, T):
            dc = int(center_off[t] - center_off[t - 1])
            g_idx = int(np.argmin(dp))
            g_min = float(dp[g_idx])
            if abs(dc) > band_r:
                best_val = np.full(K, g_min + lam_jmp * 0.5, dtype=np.float32)
                best_prev = np.full(K, g_idx, dtype=np.int32)
            else:
                best_val = np.full(K, g_min + lam_jmp, dtype=np.float32)
                best_prev = np.full(K, g_idx, dtype=np.int32)
                for d_step in range(-max_drift, max_drift + 1):
                    shift = dc - d_step
                    pen = lam_cad * float(abs(d_step))
                    k_lo = max(0, -shift)
                    k_hi = min(K, K - shift)
                    if k_hi > k_lo:
                        cand = dp[k_lo + shift : k_hi + shift] + pen
                        m = cand < best_val[k_lo:k_hi]
                        best_val[k_lo:k_hi] = np.where(m, cand, best_val[k_lo:k_hi])
                        best_prev[k_lo:k_hi] = np.where(m, idx_ar[k_lo + shift : k_hi + shift], best_prev[k_lo:k_hi])
            dp = costs_np[t] + best_val
            back[t] = best_prev

    state = int(np.argmin(dp))
    path_idx = np.empty(T, dtype=np.int32)
    path_cost = np.empty(T, dtype=np.float32)
    for t in range(T - 1, -1, -1):
        path_idx[t] = state
        path_cost[t] = costs_np[t, state]
        state = int(back[t, state])
    return path_idx, path_cost


@torch.inference_mode()
def solve_potts_offset_path(
    hr_scan: ScanData,
    lr_scan: ScanData,
    device: torch.device,
    anchor_stride: int = 0,
    window_half: int = 3,
    lambda_cadence: float = 0.004,
    lambda_jump: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, tuple[float, float, float, float]]:
    """V7 Hybrid GPU+NumPy 2-Pass Coarse-to-Fine Piecewise-VFR Potts-Jump DP (3x-6x faster, 1.7x finer!)."""
    best_off, peak_sim, off_min, off_max, slope = estimate_coarse_offset_range(hr_scan, lr_scan, device)
    nh, nl = len(hr_scan.embeddings), len(lr_scan.embeddings)

    eh_gpu = hr_scan._gpu_eh if (hr_scan._gpu_eh is not None and hr_scan._gpu_eh.device == device) else torch.from_numpy(hr_scan.embeddings).to(device, dtype=torch.float16)
    el_gpu = lr_scan._gpu_eh if (lr_scan._gpu_eh is not None and lr_scan._gpu_eh.device == device) else torch.from_numpy(lr_scan.embeddings).to(device, dtype=torch.float16)
    hr_scan._gpu_eh, lr_scan._gpu_eh = eh_gpu, el_gpu

    sample_hr = np.linspace(nh // 10, nh - nh // 10, 28).astype(int)
    t_pairs = []
    for h_i in sample_hr:
        l_est = int(round(slope * h_i + best_off))
        lo, hi = max(0, l_est - 24), min(nl, l_est + 25)
        if lo < hi and hr_scan.luma_std[h_i] > 0.08:
            sims = (el_gpu[lo:hi] @ eh_gpu[h_i]).float()
            mx, mi = sims.max(dim=0)
            if float(mx.item()) > 0.80:
                t_pairs.append((int(h_i), int(lo + mi.item())))
    tmap = _fit_thumbnail_map_gpu(hr_scan, lr_scan, t_pairs, device)

    bh_gpu = hr_scan._gpu_bh if (hr_scan._gpu_bh is not None and hr_scan._gpu_bh.device == device and hr_scan._gpu_bh_tmap is None) else _build_bp_edge_bank_gpu(hr_scan.small_gray, device, tmap=None)
    bl_gpu = lr_scan._gpu_bh if (lr_scan._gpu_bh is not None and lr_scan._gpu_bh.device == device and lr_scan._gpu_bh_tmap == tmap) else _build_bp_edge_bank_gpu(lr_scan.small_gray, device, tmap=tmap)
    hr_scan._gpu_bh, hr_scan._gpu_bh_tmap = bh_gpu, None
    lr_scan._gpu_bh, lr_scan._gpu_bh_tmap = bl_gpu, tmap

    is_vfr_or_mixed = (abs(slope - 1.0) > 0.004) or (abs(hr_scan.meta.fps - lr_scan.meta.fps) > 0.2)
    if hr_scan.meta.duration > 5 and abs(nh - hr_scan.meta.fps * hr_scan.meta.duration) / max(1.0, nh) > 0.010:
        is_vfr_or_mixed = True
    if lr_scan.meta.duration > 5 and abs(nl - lr_scan.meta.fps * lr_scan.meta.duration) / max(1.0, nl) > 0.010:
        is_vfr_or_mixed = True

    rel_np = np.arange(-window_half, window_half + 1, dtype=np.int64)
    W_len = len(rel_np)

    # Pass 1: Fast Coarse Global Search (stride=40 TV, 48 film)
    s1 = 48 if nh >= 60000 else 40
    anc1 = np.arange(window_half, max(window_half + 1, nh - window_half), s1, dtype=np.int32)
    if len(anc1) == 0 or anc1[-1] != nh - window_half - 1:
        anc1 = np.append(anc1, max(window_half, nh - window_half - 1)).astype(np.int32)
    offsets1 = np.arange(off_min, off_max + 1, dtype=np.int32)
    T1, K1 = len(anc1), len(offsets1)

    costs1 = torch.full((T1, K1), 2.0, device=device, dtype=torch.float32)
    aw1 = torch.from_numpy(np.clip((hr_scan.luma_std[anc1] - 0.03) / 0.06, 0.0, 1.0).astype(np.float32)).to(device)
    off1_t = torch.from_numpy(offsets1.astype(np.int64)).to(device)

    for t0 in range(0, T1, 64):
        t1 = min(T1, t0 + 64)
        C = t1 - t0
        anc_c = anc1[t0:t1].astype(np.int64)
        hr_idx_np = anc_c[:, None] + rel_np[None, :]
        hr_ok_np = (hr_idx_np[:, 0] >= 0) & (hr_idx_np[:, -1] < nh)
        hr_idx_cl = np.clip(hr_idx_np, 0, nh - 1)
        lr_base_np = np.round(hr_idx_cl.astype(np.float64) * slope).astype(np.int64)

        lr_min = max(0, int(lr_base_np.min()) + int(off_min))
        lr_max = min(nl, int(lr_base_np.max()) + int(off_max) + 1)
        if lr_max <= lr_min:
            continue
        L_sub = lr_max - lr_min

        hr_flat = torch.from_numpy(hr_idx_cl.reshape(-1)).to(device, dtype=torch.long)
        S_dino = (eh_gpu[hr_flat] @ el_gpu[lr_min:lr_max].T).float().view(C, W_len, L_sub)
        S_edge = (bh_gpu[hr_flat] @ bl_gpu[lr_min:lr_max].T).float().view(C, W_len, L_sub)

        lr_base_t = torch.from_numpy(lr_base_np).to(device, dtype=torch.long)
        lr_idx_t = lr_base_t[:, :, None] + off1_t[None, None, :]
        valid_ck = (lr_idx_t[:, 0, :] >= 0) & (lr_idx_t[:, -1, :] < nl) & torch.from_numpy(hr_ok_np).to(device)[:, None]
        rel_idx = (lr_idx_t - lr_min).clamp_(0, L_sub - 1)

        dino_m = torch.gather(S_dino, 2, rel_idx).mean(dim=1)
        edge_m = torch.gather(S_edge, 2, rel_idx).mean(dim=1)
        raw_c = 0.40 * (1.0 - dino_m) + 0.60 * (1.0 - edge_m)
        w_a = aw1[t0:t1, None]
        costs1[t0:t1] = torch.where(valid_ck, w_a * raw_c + (1.0 - w_a) * 0.5, costs1[t0:t1])

    md1 = 8 if is_vfr_or_mixed else 1
    if K1 > 1000:
        p1_idx, _ = _dp_uniform_gpu(costs1, max_drift=md1, lam_cad=lambda_cadence, lam_jmp=lambda_jump)
    else:
        p1_idx, _ = _dp_1d_numpy(costs1.cpu().numpy(), None, max_drift=md1, lam_cad=lambda_cadence, lam_jmp=lambda_jump)
    anc1_offs = offsets1[p1_idx]

    # Pass 2: Banded Ultra-Fine Refinement (stride=12 TV / 16 film, band +-32 -> K2=65, ~10 ms in NumPy!)
    s2 = int(anchor_stride) if anchor_stride > 0 else (16 if nh >= 60000 else 12)
    anc2 = np.arange(window_half, max(window_half + 1, nh - window_half), s2, dtype=np.int32)
    if len(anc2) == 0 or anc2[-1] != nh - window_half - 1:
        anc2 = np.append(anc2, max(window_half, nh - window_half - 1)).astype(np.int32)
    T2 = len(anc2)

    near1 = np.clip(np.searchsorted(anc1, anc2), 0, len(anc1) - 1)
    prev1 = np.maximum(0, near1 - 1)
    choose_prev = np.abs(anc2 - anc1[prev1]) <= np.abs(anc2 - anc1[near1])
    center_off = np.where(choose_prev, anc1_offs[prev1], anc1_offs[near1]).astype(np.int64)

    band_r = 32
    rel_off = np.arange(-band_r, band_r + 1, dtype=np.int64)
    K2 = len(rel_off)
    rel_off_t = torch.from_numpy(rel_off).to(device)
    costs2 = torch.full((T2, K2), 2.0, device=device, dtype=torch.float32)
    aw2 = torch.from_numpy(np.clip((hr_scan.luma_std[anc2] - 0.03) / 0.06, 0.0, 1.0).astype(np.float32)).to(device)

    jump_breaks = [0] + (np.flatnonzero(np.abs(np.diff(center_off)) > 64) + 1).tolist() + [T2]
    chunks: list[tuple[int, int]] = []
    for a, b in zip(jump_breaks[:-1], jump_breaks[1:]):
        for s_c in range(a, b, 128):
            chunks.append((s_c, min(b, s_c + 128)))

    for t0, t1 in chunks:
        C = t1 - t0
        anc_c = anc2[t0:t1].astype(np.int64)
        cen_c = center_off[t0:t1]
        hr_idx_np = anc_c[:, None] + rel_np[None, :]
        hr_ok_np = (hr_idx_np[:, 0] >= 0) & (hr_idx_np[:, -1] < nh)
        hr_idx_cl = np.clip(hr_idx_np, 0, nh - 1)
        lr_base_np = np.round(hr_idx_cl.astype(np.float64) * slope).astype(np.int64) + cen_c[:, None]

        lr_min = max(0, int(lr_base_np.min()) - band_r)
        lr_max = min(nl, int(lr_base_np.max()) + band_r + 1)
        if lr_max <= lr_min:
            continue
        L_sub = lr_max - lr_min

        hr_flat = torch.from_numpy(hr_idx_cl.reshape(-1)).to(device, dtype=torch.long)
        S_dino = (eh_gpu[hr_flat] @ el_gpu[lr_min:lr_max].T).float().view(C, W_len, L_sub)
        S_edge = (bh_gpu[hr_flat] @ bl_gpu[lr_min:lr_max].T).float().view(C, W_len, L_sub)

        lr_base_t = torch.from_numpy(lr_base_np).to(device, dtype=torch.long)
        lr_idx_t = lr_base_t[:, :, None] + rel_off_t[None, None, :]
        valid_ck = (lr_idx_t[:, 0, :] >= 0) & (lr_idx_t[:, -1, :] < nl) & torch.from_numpy(hr_ok_np).to(device)[:, None]
        rel_idx = (lr_idx_t - lr_min).clamp_(0, L_sub - 1)

        dino_m = torch.gather(S_dino, 2, rel_idx).mean(dim=1)
        edge_m = torch.gather(S_edge, 2, rel_idx).mean(dim=1)
        raw_c = 0.40 * (1.0 - dino_m) + 0.60 * (1.0 - edge_m)
        w_a = aw2[t0:t1, None]
        costs2[t0:t1] = torch.where(valid_ck, w_a * raw_c + (1.0 - w_a) * 0.5, costs2[t0:t1])

    # Stride-scaled cadence penalty keeps 3-frame cel holds rock-solid at stride=12!
    lam_cad_p2 = lambda_cadence * (20.0 / float(max(8, s2)))
    p2_idx, path_cost = _dp_1d_numpy(
        costs2.cpu().numpy(), center_off,
        max_drift=(3 if is_vfr_or_mixed else 1),
        lam_cad=lam_cad_p2,
        lam_jmp=lambda_jump,
    )
    anchor_offsets = (center_off + rel_off[p2_idx]).astype(np.int32)

    jumps = []
    for t in range(1, T2):
        d = int(anchor_offsets[t] - anchor_offsets[t - 1])
        if abs(d) >= 2:
            jumps.append({"hr_frame": int(anc2[t]), "from": int(anchor_offsets[t - 1]), "to": int(anchor_offsets[t]), "delta": d})

    info = {
        "coarse_offset": best_off,
        "coarse_peak_sim": round(peak_sim, 4),
        "slope": round(slope, 6),
        "thumbnail_map": [round(v, 4) for v in tmap],
        "search_range": [int(off_min), int(off_max)],
        "path_min": int(anchor_offsets.min()),
        "path_max": int(anchor_offsets.max()),
        "path_median_cost": round(float(np.median(path_cost)), 4),
        "discrete_jumps": jumps,
        "vfr_mode": is_vfr_or_mixed,
    }
    return anc2, anchor_offsets, path_cost, info, tmap


def detect_shots_dino(scan: ScanData, min_shot_len: int = 18) -> list[tuple[int, int]]:
    n = len(scan.embeddings)
    if n <= min_shot_len:
        return [(0, n)]
    e = scan.embeddings.astype(np.float32)
    sem_diff = 1.0 - np.sum(e[1:] * e[:-1], axis=1)
    score = sem_diff + 0.35 * scan.motion[1:]
    med = float(np.median(score))
    mad = float(np.median(np.abs(score - med))) * 1.4826
    thr = max(med + 7.5 * max(mad, 1e-4), float(np.quantile(score, 0.985)), 0.14)

    cands = np.flatnonzero(score >= thr) + 1
    ranked = sorted(cands.tolist(), key=lambda i: float(score[i - 1]), reverse=True)
    cuts: list[int] = []
    supp = max(1, min_shot_len // 2)
    for idx in ranked:
        if idx < min_shot_len or n - idx < min_shot_len:
            continue
        if all(abs(idx - c) >= supp for c in cuts):
            cuts.append(idx)
    pts = [0, *sorted(cuts), n]
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1) if pts[i + 1] - pts[i] >= 1]


@torch.inference_mode()
def match_shots_precise(
    hr_scan: ScanData,
    lr_scan: ScanData,
    anchors: np.ndarray,
    anchor_offsets: np.ndarray,
    tmap: tuple[float, float, float, float],
    device: torch.device,
    slope: float = 1.0,
    refine_radius: int = 12,
    margin_frames: int = 4,
    min_dino_sim: float = 0.72,
    max_shots: int = 0,
) -> list[MatchedShot]:
    """Joint HR+LR Hold-Interior & Low-Combing Shot Matcher."""
    shots = detect_shots_dino(hr_scan)
    eh = hr_scan._gpu_eh if (hr_scan._gpu_eh is not None and hr_scan._gpu_eh.device == device) else torch.from_numpy(hr_scan.embeddings).to(device, dtype=torch.float16)
    el = lr_scan._gpu_eh if (lr_scan._gpu_eh is not None and lr_scan._gpu_eh.device == device) else torch.from_numpy(lr_scan.embeddings).to(device, dtype=torch.float16)
    bh = hr_scan._gpu_bh if (hr_scan._gpu_bh is not None and hr_scan._gpu_bh.device == device and hr_scan._gpu_bh_tmap is None) else _build_bp_edge_bank_gpu(hr_scan.small_gray, device, tmap=None)
    bl = lr_scan._gpu_bh if (lr_scan._gpu_bh is not None and lr_scan._gpu_bh.device == device and lr_scan._gpu_bh_tmap == tmap) else _build_bp_edge_bank_gpu(lr_scan.small_gray, device, tmap=tmap)
    nh, nl = len(eh), len(el)

    comb_med = float(np.median(lr_scan.comb_score))
    comb_mad = float(np.median(np.abs(lr_scan.comb_score - comb_med))) * 1.4826
    comb_cap = comb_med + 4.5 * max(comb_mad, 1e-4)
    comb_bad_np = (lr_scan.comb_score > comb_cap).astype(np.float32)

    matched: list[MatchedShot] = []
    for s_idx, (s0, s1) in enumerate(shots):
        a0, a1 = s0 + margin_frames, s1 - margin_frames
        if a1 <= a0:
            continue
        mid = (a0 + a1) // 2
        near_a = int(np.argmin(np.abs(anchors - mid)))
        pred_off = int(anchor_offsets[near_a])

        shot_span = np.unique(np.linspace(a0, a1 - 1, min(13, a1 - a0)).astype(np.int32))
        lr_span_base = np.round(shot_span * slope).astype(np.int32)
        offs = np.arange(pred_off - refine_radius, pred_off + refine_radius + 1, dtype=np.int32)
        valid_offs = offs[(lr_span_base[0] + offs >= 0) & (lr_span_base[-1] + offs < nl)]
        if len(valid_offs) == 0:
            continue

        lr_lo = int(lr_span_base[0] + valid_offs[0])
        lr_hi = int(lr_span_base[-1] + valid_offs[-1]) + 1
        span_t = torch.from_numpy(shot_span).to(device, dtype=torch.long)
        lr_base_t = torch.from_numpy(lr_span_base).to(device, dtype=torch.long)
        offs_t = torch.from_numpy(valid_offs).to(device, dtype=torch.long)
        rel_grid = (lr_base_t[:, None] + offs_t[None, :]) - lr_lo

        Sd = (eh[span_t] @ el[lr_lo:lr_hi].T).float()
        Se = (bh[span_t] @ bl[lr_lo:lr_hi].T).float()
        d_mat = torch.gather(Sd, 1, rel_grid)
        e_mat = torch.gather(Se, 1, rel_grid)
        dino_m = d_mat.mean(dim=0)
        edge_m = e_mat.mean(dim=0)
        tie = 0.002 * (offs_t - pred_off).abs().clamp(max=4).float()
        costs = 0.35 * (1.0 - dino_m) + 0.65 * (1.0 - edge_m) + tie

        order = torch.argsort(costs)
        b0 = int(order[0].item())
        best_o = int(valid_offs[b0])
        margin = float((costs[order[1]] - costs[order[0]]).item()) if len(order) > 1 else 0.0

        cand_h = np.arange(a0, a1, dtype=np.int32)
        cand_l = np.round(cand_h * slope).astype(np.int32) + best_o
        ok_m = (cand_l >= 0) & (cand_l < nl)
        cand_h, cand_l = cand_h[ok_m], cand_l[ok_m]
        if len(cand_h) == 0:
            continue

        hm_max = np.maximum(hr_scan.motion[cand_h], hr_scan.motion[np.minimum(nh - 1, cand_h + 1)])
        lm_max = np.maximum(lr_scan.motion[cand_l], lr_scan.motion[np.minimum(nl - 1, cand_l + 1)])
        hr_hold = 1.0 / (1.0 + 35.0 * hm_max)
        lr_hold = 1.0 / (1.0 + 25.0 * lm_max)
        no_comb = 1.0 - 0.65 * comb_bad_np[cand_l]

        ch_t = torch.from_numpy(cand_h).to(device, dtype=torch.long)
        cl_t = torch.from_numpy(cand_l).to(device, dtype=torch.long)
        e_cand = (bh[ch_t] * bl[cl_t]).sum(dim=1).float().cpu().numpy()
        d_cand = (eh[ch_t] * el[cl_t]).sum(dim=1).float().cpu().numpy()

        det_n = hr_scan.complexity[cand_h] / (float(np.max(hr_scan.complexity[cand_h])) + 1e-6)
        pick_score = (0.35 + 0.65 * det_n) * (0.30 + 0.40 * hr_hold + 0.30 * lr_hold) * no_comb * np.clip(e_cand, 0.2, 1.0)

        p_best = int(np.argmax(pick_score))
        hr_pick = int(cand_h[p_best])
        lr_pick = int(cand_l[p_best])
        best_sim = float(d_cand[p_best])
        best_esim = float(e_cand[p_best])
        if best_sim < min_dino_sim:
            continue

        far_m = np.abs(cand_h - hr_pick) >= 12
        if bool(far_m.any()):
            p_alt = int(np.argmax(pick_score[far_m]))
            hr_pick_alt = int(cand_h[far_m][p_alt])
            lr_pick_alt = int(cand_l[far_m][p_alt])
        else:
            hr_pick_alt, lr_pick_alt = -1, -1

        matched.append(
            MatchedShot(
                shot_index=s_idx, hr_start=int(s0), hr_end=int(s1),
                hr_pick=hr_pick, lr_pick=lr_pick, offset=best_o,
                dino_sim=round(best_sim, 4), edge_sim=round(best_esim, 4), margin=round(margin, 4),
                motion_score=round(float(hr_scan.motion[a0:a1].mean()), 4),
                detail_score=round(float(hr_scan.complexity[hr_pick]), 5),
                hr_pick_alt=hr_pick_alt, lr_pick_alt=lr_pick_alt,
            )
        )

    if max_shots and len(matched) > max_shots:
        idx = sorted(set(np.linspace(0, len(matched) - 1, max_shots).astype(int)))
        matched = [matched[i] for i in idx]
    return matched


@torch.inference_mode()
def _fft_phase_corr_register_batch_gpu(
    frames_b: torch.Tensor,
    ref_1: torch.Tensor,
    max_shift_px: float = 14.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched GPU 2D FFT Phase-Correlation translation pre-registration (~0.15 ms for B=9!)."""
    B, _, H, W = frames_b.shape
    dev = frames_b.device
    m = max(12, min(H, W) // 16)
    g_b = (0.299 * frames_b[:, 0] + 0.587 * frames_b[:, 1] + 0.114 * frames_b[:, 2])[:, m:-m, m:-m]
    g_r = (0.299 * ref_1[:, 0] + 0.587 * ref_1[:, 1] + 0.114 * ref_1[:, 2])[:, m:-m, m:-m]
    hc, wc = g_b.shape[1], g_b.shape[2]

    g_b = g_b - F.avg_pool2d(F.pad(g_b.unsqueeze(1), (4, 4, 4, 4), mode="replicate"), 9, 1)[:, 0]
    g_r = g_r - F.avg_pool2d(F.pad(g_r.unsqueeze(1), (4, 4, 4, 4), mode="replicate"), 9, 1)[:, 0]
    win = torch.hann_window(hc, device=dev).view(1, hc, 1) * torch.hann_window(wc, device=dev).view(1, 1, wc)
    Fb = torch.fft.rfft2(g_b * win)
    Fr = torch.fft.rfft2(g_r * win)
    cps = Fr * torch.conj(Fb)
    cps = cps / (cps.abs() + 1e-4)
    corr = torch.fft.irfft2(cps, s=(hc, wc))

    R = int(math.ceil(max_shift_px))
    yy_idx = torch.cat([torch.arange(0, R + 1, device=dev), torch.arange(hc - R, hc, device=dev)])
    xx_idx = torch.cat([torch.arange(0, R + 1, device=dev), torch.arange(wc - R, wc, device=dev)])
    sub = corr.index_select(1, yy_idx).index_select(2, xx_idx)
    perm = torch.cat([torch.arange(R + 1, 2 * R + 1, device=dev), torch.arange(0, R + 1, device=dev)])
    sub = sub.index_select(1, perm).index_select(2, perm)

    S = 2 * R + 1
    flat_max = sub.reshape(B, -1).argmax(dim=1)
    py = flat_max // S
    px = flat_max % S
    b_ar = torch.arange(B, device=dev)
    peak_val = sub[b_ar, py, px]

    dx = (px - R).float()
    dy = (py - R).float()
    ok_x = (px > 0) & (px < S - 1)
    px_c = px.clamp(1, S - 2)
    xm, x0, xp = sub[b_ar, py, px_c - 1], sub[b_ar, py, px_c], sub[b_ar, py, px_c + 1]
    den_x = xm - 2.0 * x0 + xp
    dx = torch.where(ok_x & (den_x.abs() > 1e-6), dx + (0.5 * (xm - xp) / den_x.where(den_x.abs() > 1e-6, torch.ones_like(den_x))).clamp(-0.5, 0.5), dx)

    ok_y = (py > 0) & (py < S - 1)
    py_c = py.clamp(1, S - 2)
    ym, y0, yp = sub[b_ar, py_c - 1, px], sub[b_ar, py_c, px], sub[b_ar, py_c + 1, px]
    den_y = ym - 2.0 * y0 + yp
    dy = torch.where(ok_y & (den_y.abs() > 1e-6), dy + (0.5 * (ym - yp) / den_y.where(den_y.abs() > 1e-6, torch.ones_like(den_y))).clamp(-0.5, 0.5), dy)

    good = peak_val > 0.035
    dx = torch.where(good, dx.clamp(-max_shift_px, max_shift_px), torch.zeros_like(dx))
    dy = torch.where(good, dy.clamp(-max_shift_px, max_shift_px), torch.zeros_like(dy))

    yn = torch.linspace(-1.0, 1.0, H, device=dev)
    xn = torch.linspace(-1.0, 1.0, W, device=dev)
    yy_n, xx_n = torch.meshgrid(yn, xn, indexing="ij")
    grid = torch.stack([
        xx_n[None] - dx[:, None, None] * (2.0 / max(1.0, float(W - 1))),
        yy_n[None] - dy[:, None, None] * (2.0 / max(1.0, float(H - 1))),
    ], dim=-1)
    shifted = F.grid_sample(frames_b, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return shifted, dx, dy


@torch.inference_mode()
def _score_burst_against_lr_gpu(
    warped_raw: torch.Tensor,         # [B, 3, wh, ww] float 0..255
    cand_indices: list[int],
    initial_hr_idx: int,
    lr_s: torch.Tensor,               # [1, 3, wh, ww] float 0..255
    cn_model: ConvNeXtSmallBackbone,
    is_analog: bool = False,
) -> BurstLockResult:
    """Core V7 Burst Lock on pre-warped HR burst stack against a single candidate LR frame (~1.2 ms!)."""
    B, _, wh, ww = warped_raw.shape
    warped, pan_dx, pan_dy = _fft_phase_corr_register_batch_gpu(warped_raw, lr_s, max_shift_px=14.0)
    pan_mag = torch.hypot(pan_dx, pan_dy)
    pan_span = float((pan_dx.max() - pan_dx.min()).abs().item() + (pan_dy.max() - pan_dy.min()).abs().item())

    w_gray = 0.299 * warped[:, 0] + 0.587 * warped[:, 1] + 0.114 * warped[:, 2]
    w_sm = F.avg_pool2d(F.pad(w_gray.unsqueeze(1), (2, 2, 2, 2), mode="replicate"), 5, 1)[:, 0]
    m_b = int(min(24, max(10, round(float(pan_mag.max().item())) + 8)))

    clusters: list[list[int]] = [[0]]
    for i in range(1, B):
        j_head = clusters[-1][0]
        j_prev = clusters[-1][-1]
        d = (w_sm[i] - w_sm[j_head]).abs()[m_b:-m_b, m_b:-m_b]
        frac_chg = float((d > 12.0).float().mean().item())
        mean_d = float(d.mean().item())
        loc_max = float(F.avg_pool2d(d.unsqueeze(0).unsqueeze(0), 24, stride=12).amax().item())
        pan_d_head = float(torch.hypot(pan_dx[i] - pan_dx[j_head], pan_dy[i] - pan_dy[j_head]).item())
        pan_d_prev = float(torch.hypot(pan_dx[i] - pan_dx[j_prev], pan_dy[i] - pan_dy[j_prev]).item())
        if frac_chg < 0.0030 and mean_d < 1.6 and loc_max < 18.0 and pan_d_head < 0.85 and pan_d_prev < 0.70:
            clusters[-1].append(i)
        else:
            clusters.append([i])

    # Slow-pan-aware representative selection: even on gentle 0.3px/fr camera pans, prefer exact +-0 pan alignment!
    if pan_span >= 0.45:
        rep_local = [min(cl, key=lambda j: (round(float(pan_mag[j].item()), 1), abs(cand_indices[j] - initial_hr_idx))) for cl in clusters]
    else:
        rep_local = [min(cl, key=lambda j: abs(cand_indices[j] - initial_hr_idx)) for cl in clusters]
    n_uniq = len(rep_local)

    uniq_w = warped[rep_local]
    U = uniq_w.shape[0]
    lm, ls = lr_s.mean((2, 3), keepdim=True), lr_s.std((2, 3), keepdim=True).clamp(min=1e-4)
    um, us = uniq_w.mean((2, 3), keepdim=True), uniq_w.std((2, 3), keepdim=True).clamp(min=1e-4)
    uniq_m = ((uniq_w - um) / us * ls + lm).clamp(0.0, 255.0)

    # Strictly-Symmetric Zero-Phase 9x7 Wiener PSF on the closest drawing (matches blur + DVD ringing halos!)
    hr_g_all = 0.299 * uniq_m[:, 0:1] + 0.587 * uniq_m[:, 1:2] + 0.114 * uniq_m[:, 2:3]
    lr_g0 = 0.299 * lr_s[:, 0:1] + 0.587 * lr_s[:, 1:2] + 0.114 * lr_s[:, 2:3]
    q_best = int(torch.argmin((hr_g_all - lr_g0).abs().mean(dim=(1, 2, 3))).item())
    kx_w, ky_w, pw_w = estimate_symmetric_wiener_psf_gpu(hr_g_all[q_best : q_best + 1], lr_g0, rx=4, ry=3, ridge=0.08)
    uniq_psf = apply_sym_psf_rgb_gpu(uniq_m, kx_w, ky_w, pw_w)

    def _dmin_wrong_pose(f4_w: torch.Tensor, f4_l_in: torch.Tensor, f8_w: torch.Tensor, f8_l_in: torch.Tensor) -> tuple[float, float]:
        sg4 = shift_gain_decomposition(f4_w, f4_l_in, radius=2, border=3)
        sg8 = shift_gain_decomposition(f8_w, f8_l_in, radius=1, border=2)
        dm4_pk = float(F.avg_pool2d(sg4["dmin"].unsqueeze(1), 8, stride=4).amax().item())
        dm8_pk = float(F.avg_pool2d(sg8["dmin"].unsqueeze(1), 4, stride=2).amax().item())
        return dm4_pk, dm8_pk

    dm4_thr = 0.042 if is_analog else 0.028
    dm8_thr = 0.032 if is_analog else 0.024

    if n_uniq == 1:
        f4_sh, f8_sh = cn_model.forward_stages01(torch.cat([lr_s, uniq_psf], dim=0) * (1.0 / 255.0))
        dm4_pk, dm8_pk = _dmin_wrong_pose(f4_sh[1:2], f4_sh[0:1], f8_sh[1:2], f8_sh[0:1])
        best_idx = cand_indices[rep_local[0]]
        if dm4_pk > dm4_thr and dm8_pk > dm8_thr:
            return BurstLockResult(False, "wrong_pose_static_hold", best_idx, initial_hr_idx, best_idx - initial_hr_idx, B, 1, round(1.0 - dm4_pk, 4), 0.0, 0.0, 0.0, 0.0, 0.0)
        return BurstLockResult(True, "static_hold", best_idx, initial_hr_idx, best_idx - initial_hr_idx, B, 1, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0)

    spread = uniq_psf.amax(dim=0, keepdim=True) - uniq_psf.amin(dim=0, keepdim=True)
    move_map = F.avg_pool2d(spread.mean(dim=1, keepdim=True), 5, 1, 2)
    move_mask = (move_map > 9.0)
    move_mask[:, :, :m_b, :] = False; move_mask[:, :, -m_b:, :] = False
    move_mask[:, :, :, :m_b] = False; move_mask[:, :, :, -m_b:] = False
    move_px = int(move_mask.sum().item())
    if move_px < 40:
        u_pan = pan_mag[rep_local]
        best_u = int(torch.argmin(u_pan).item())
        best_idx = cand_indices[rep_local[best_u]]
        return BurstLockResult(True, "pan_locked" if pan_span >= 0.45 else "static_hold", best_idx, initial_hr_idx, best_idx - initial_hr_idx, B, n_uniq, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0)

    def _sobel(x: torch.Tensor):
        g = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        gx = F.pad(g[:, :, :, 2:] - g[:, :, :, :-2], (1, 1, 0, 0))
        gy = F.pad(g[:, :, 2:, :] - g[:, :, :-2, :], (0, 0, 1, 1))
        return gx, gy

    l_gx, l_gy = _sobel(lr_s)
    u_gx, u_gy = _sobel(uniq_psf)
    mw_bin = move_mask.float()
    mw = mw_bin * (move_map / (move_map.amax().clamp(min=12.0))).clamp(min=0.25)
    mw_sum = mw.sum().clamp(min=1.0)

    lr_bp = lr_s - F.avg_pool2d(F.pad(lr_s, (8, 8, 8, 8), mode="replicate"), 17, 1)
    uq_bp = uniq_psf - F.avg_pool2d(F.pad(uniq_psf, (8, 8, 8, 8), mode="replicate"), 17, 1)
    l1_move = ((uq_bp - lr_bp).abs().mean(dim=1, keepdim=True) * mw).sum(dim=(1, 2, 3)) / (mw_sum * 255.0)

    dot_g = ((u_gx * l_gx + u_gy * l_gy) * mw).sum(dim=(1, 2, 3))
    norm_u = torch.sqrt(((u_gx * u_gx + u_gy * u_gy) * mw).sum(dim=(1, 2, 3)).clamp(min=1e-4))
    norm_l = torch.sqrt(((l_gx * l_gx + l_gy * l_gy) * mw).sum(dim=(1, 2, 3)).clamp(min=1e-4))
    edge_cos = (dot_g / (norm_u * norm_l)).clamp(-1.0, 1.0)

    # Focused 64x64 Peak-Activity Box (locks small talking mouths / blinking eyes!)
    box_map = F.avg_pool2d(move_map * mw_bin, 64, stride=16)
    flat_pk = int(box_map.reshape(-1).argmax().item())
    by_pk, bx_pk = divmod(flat_pk, box_map.shape[-1])
    y0_pk, x0_pk = by_pk * 16, bx_pk * 16
    y1_pk, x1_pk = min(wh, y0_pk + 64), min(ww, x0_pk + 64)
    mw_pk = mw[:, :, y0_pk:y1_pk, x0_pk:x1_pk]
    if float(mw_pk.sum().item()) >= 16.0:
        dpk = ((u_gx[:, :, y0_pk:y1_pk, x0_pk:x1_pk] * l_gx[:, :, y0_pk:y1_pk, x0_pk:x1_pk]
                + u_gy[:, :, y0_pk:y1_pk, x0_pk:x1_pk] * l_gy[:, :, y0_pk:y1_pk, x0_pk:x1_pk]) * mw_pk).sum(dim=(1, 2, 3))
        nup = torch.sqrt(((u_gx[:, :, y0_pk:y1_pk, x0_pk:x1_pk] ** 2 + u_gy[:, :, y0_pk:y1_pk, x0_pk:x1_pk] ** 2) * mw_pk).sum(dim=(1, 2, 3)).clamp(min=1e-4))
        nlp = torch.sqrt(((l_gx[:, :, y0_pk:y1_pk, x0_pk:x1_pk] ** 2 + l_gy[:, :, y0_pk:y1_pk, x0_pk:x1_pk] ** 2) * mw_pk).sum(dim=(1, 2, 3)).clamp(min=1e-4))
        edge_cos_pk = (dpk / (nup * nlp)).clamp(-1.0, 1.0)
    else:
        edge_cos_pk = edge_cos

    f4, f8 = cn_model.forward_stages01(torch.cat([lr_s, uniq_psf], dim=0) * (1.0 / 255.0))
    f4_l, f4_u = f4[0:1], f4[1:]
    f8_l, f8_u = f8[0:1], f8[1:]
    mw4 = F.adaptive_max_pool2d(mw_bin, f4_l.shape[-2:])
    mw8 = F.adaptive_max_pool2d(mw_bin, f8_l.shape[-2:])
    cn4_map = 1.0 - (f4_u * f4_l).sum(dim=1, keepdim=True)
    cn8_map = 1.0 - (f8_u * f8_l).sum(dim=1, keepdim=True)
    cn4_dist = (cn4_map * mw4).sum(dim=(1, 2, 3)) / mw4.sum().clamp(min=1.0)
    cn8_dist = (cn8_map * mw8).sum(dim=(1, 2, 3)) / mw8.sum().clamp(min=1.0)
    py0_4, py1_4 = y0_pk // 4, max(y0_pk // 4 + 1, y1_pk // 4)
    px0_4, px1_4 = x0_pk // 4, max(x0_pk // 4 + 1, x1_pk // 4)
    cn4_pk = (cn4_map[:, :, py0_4:py1_4, px0_4:px1_4] * mw4[:, :, py0_4:py1_4, px0_4:px1_4]).sum(dim=(1, 2, 3)) / mw4[:, :, py0_4:py1_4, px0_4:px1_4].sum().clamp(min=1.0)
    cn_dist = 0.45 * cn4_dist + 0.35 * cn8_dist + 0.20 * cn4_pk

    u_pan = pan_mag[rep_local]
    pan_term = (0.045 * u_pan.clamp(max=8.0)) if pan_span >= 1.5 else torch.zeros_like(u_pan)

    edge_blend = 0.65 * edge_cos + 0.35 * edge_cos_pk
    loss = 0.44 * (1.0 - edge_blend) + 2.1 * l1_move + 1.00 * cn_dist + pan_term
    order = torch.argsort(loss)
    u0, u1 = int(order[0].item()), int(order[1].item())
    loss0, loss1 = float(loss[u0].item()), float(loss[u1].item())
    cn_gap = float((cn_dist[u1] - cn_dist[u0]).item())
    cn_rel_gap = cn_gap / max(1e-4, float(cn_dist[u1].item()))
    rel_margin = (loss1 - loss0) / max(1e-4, loss1)
    best_hr_idx = cand_indices[rep_local[u0]]

    # Multi-Neighbor Exact Linear Telecine Blend & Ghost Detector (checks u1, +-1, +-2!)
    A = uniq_psf[u0 : u0 + 1]
    neighbor_cands = []
    for cand_u in (u1, u0 - 1, u0 + 1, u0 - 2, u0 + 2):
        if 0 <= cand_u < U and cand_u != u0 and cand_u not in neighbor_cands:
            neighbor_cands.append(cand_u)

    blend_alpha = 0.0
    blend_drop = 0.0
    blend_min_mse = 0.0
    max_chg_frac = 0.0
    for cu in neighbor_cands:
        B_img = uniq_psf[cu : cu + 1]
        diff_ab = B_img - A
        chg_ab = (diff_ab.abs().mean(dim=1, keepdim=True) > 10.5)
        chg_ab[:, :, :m_b, :] = False; chg_ab[:, :, -m_b:, :] = False
        chg_ab[:, :, :, :m_b] = False; chg_ab[:, :, :, -m_b:] = False
        n_chg = int(chg_ab.sum().item())
        cf = n_chg / float(wh * ww)
        if cu == u1:
            max_chg_frac = cf
        if n_chg < 40:
            continue
        m3 = chg_ab.expand_as(diff_ab)
        d_vec = diff_ab[m3]
        y_vec = (lr_s - A)[m3]
        denom = float((d_vec * d_vec).sum().item()) + 1e-6
        alpha = max(-0.2, min(1.2, float((y_vec * d_vec).sum().item() / denom)))
        mse_a = float((y_vec * y_vec).mean().item())
        mse_b = float(((lr_s - B_img)[m3] ** 2).mean().item())
        mse_mix = float(((y_vec - alpha * d_vec) ** 2).mean().item())
        min_ab = min(mse_a, mse_b)
        bdrop = max(0.0, 1.0 - mse_mix / max(1e-4, min_ab))
        if (0.20 <= alpha <= 0.80 and bdrop > blend_drop and min_ab >= 40.0) or (blend_drop == 0.0 and cu == u1):
            blend_alpha = round(alpha, 3)
            blend_drop = round(bdrop, 3)
            blend_min_mse = min_ab
            max_chg_frac = max(max_chg_frac, cf)

        # V8 Localized 80x80 Peak-Box Sprite-Ghost Guard on direct temporal neighbors (u0 +- 1):
        # Catches small fast-moving sprite field-blend ghosts on noisy VHS/analog where whole-frame diff dilutes signal!
        if cu in (u0 - 1, u0 + 1) and wh >= 96 and ww >= 96:
            dmag_ab = diff_ab.abs().mean(dim=1, keepdim=True)
            dmag_ab[:, :, :m_b, :] = 0.0; dmag_ab[:, :, -m_b:, :] = 0.0
            dmag_ab[:, :, :, :m_b] = 0.0; dmag_ab[:, :, :, -m_b:] = 0.0
            bx_m = F.avg_pool2d(dmag_ab * (dmag_ab > 12.0).float(), 80, stride=16)
            pk_i = int(bx_m.reshape(-1).argmax().item())
            by_p, bx_p = divmod(pk_i, bx_m.shape[-1])
            y0_b, x0_b = by_p * 16, bx_p * 16
            y1_b, x1_b = min(wh, y0_b + 80), min(ww, x0_b + 80)
            chg_p = (dmag_ab[:, :, y0_b:y1_b, x0_b:x1_b] > 14.0)
            nc_p = int(chg_p.sum().item())
            if nc_p >= 200:
                diff_p = diff_ab[:, :, y0_b:y1_b, x0_b:x1_b]
                m3p = chg_p.expand_as(diff_p)
                dv_p = diff_p[m3p]
                yv_p = (lr_s[:, :, y0_b:y1_b, x0_b:x1_b] - A[:, :, y0_b:y1_b, x0_b:x1_b])[m3p]
                al_p = max(-0.2, min(1.2, float((yv_p * dv_p).sum().item() / (float((dv_p * dv_p).sum().item()) + 1e-6))))
                ma_p = float((yv_p * yv_p).mean().item())
                mb_p = float(((lr_s[:, :, y0_b:y1_b, x0_b:x1_b] - B_img[:, :, y0_b:y1_b, x0_b:x1_b])[m3p] ** 2).mean().item())
                mm_p = float(((yv_p - al_p * dv_p) ** 2).mean().item())
                min_p = min(ma_p, mb_p)
                bd_p = max(0.0, 1.0 - mm_p / max(1e-4, min_p))
                if 0.24 <= al_p <= 0.76 and bd_p >= 0.48 and min_p >= 220.0 and bd_p > blend_drop:
                    blend_alpha = round(al_p, 3)
                    blend_drop = round(bd_p, 3)
                    blend_min_mse = min_p
                    max_chg_frac = max(max_chg_frac, 0.0020)

    d01 = (uniq_psf[u0] - uniq_psf[u1]).abs().mean(dim=0)[m_b:-m_b, m_b:-m_b]
    u01_chg_frac = float((d01 > 12.0).float().mean().item())
    u01_mse_top = float((d01[d01 > 12.0] ** 2).mean().item()) if u01_chg_frac > 0.0005 else 0.0
    dm4_pk, dm8_pk = _dmin_wrong_pose(f4_u[u0 : u0 + 1], f4_l, f8_u[u0 : u0 + 1], f8_l)

    chg_frac = max_chg_frac
    verdict = "ok"
    accepted = True
    alpha_lo = 0.25 if rel_margin >= 0.35 else 0.20
    alpha_hi = 0.75 if rel_margin >= 0.35 else 0.80
    if chg_frac >= 0.0010 and alpha_lo <= blend_alpha <= alpha_hi and blend_drop >= 0.20 and blend_min_mse >= 45.0:
        verdict = "telecine_blend"
        accepted = False
    elif u01_chg_frac >= 0.0030 and u01_mse_top >= 260.0 and (
        (rel_margin < (0.050 if is_analog else 0.065) and cn_rel_gap < 0.13)
        or (n_uniq >= 4 and cn_rel_gap < 0.04 and rel_margin < 0.09 and float(edge_cos[u0].item()) < 0.86)
    ):
        verdict = "ambiguous_tie"
        accepted = False
    elif (chg_frac >= 0.0018 and (
        (float(edge_cos[u0].item()) < (0.50 if is_analog else 0.56) and float(cn_dist[u0].item()) > (0.035 if is_analog else 0.024))
        or (float(edge_cos_pk[u0].item()) < (0.40 if is_analog else 0.46) and float(cn4_pk[u0].item()) > (0.050 if is_analog else 0.036))
    )) or (dm4_pk > dm4_thr and dm8_pk > dm8_thr):
        verdict = "wrong_pose_outside_burst"
        accepted = False

    return BurstLockResult(
        accepted=accepted,
        verdict=verdict,
        best_hr_idx=best_hr_idx,
        initial_hr_idx=initial_hr_idx,
        burst_shift=best_hr_idx - initial_hr_idx,
        n_burst_frames=B,
        n_unique_drawings=n_uniq,
        winner_score=round(1.0 - loss0, 4),
        runner_up_score=round(1.0 - loss1, 4),
        winner_margin=round(rel_margin, 4),
        cn_gap=round(cn_gap, 4),
        blend_alpha=blend_alpha,
        blend_mse_drop=blend_drop,
    )


@torch.inference_mode()
def select_exact_burst_frame_gpu(
    burst_hr_dict: dict[int, np.ndarray],
    initial_hr_idx: int,
    lr_rgb_u8: np.ndarray,
    grid_norm: torch.Tensor,
    cn_model: ConvNeXtSmallBackbone,
    device: torch.device,
    is_analog: bool = False,
    hr_nv12_hw: tuple[int, int] | None = None,
    hr_bt709: bool = True,
    hr_full_range: bool = False,
) -> BurstLockResult:
    """CelEngine V8 Pan/Weave-Invariant Symmetric-Wiener-PSF + Peak-Box + Shift-Invariant D_min Burst Lock."""
    cand_indices = sorted(burst_hr_dict.keys())
    if not cand_indices:
        return BurstLockResult(False, "empty_burst", initial_hr_idx, initial_hr_idx, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if len(cand_indices) == 1:
        idx0 = cand_indices[0]
        return BurstLockResult(True, "static_hold", idx0, initial_hr_idx, idx0 - initial_hr_idx, 1, 1, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0)

    _, H_out, W_out, _ = grid_norm.shape
    ww = max(256, (min(W_out, 768) // 16) * 16)
    wh = max(192, (int(round(H_out * ww / float(W_out))) // 16) * 16)

    g_small = F.interpolate(grid_norm.permute(0, 3, 1, 2), size=(wh, ww), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
    lr_t = torch.from_numpy(lr_rgb_u8).to(device).permute(2, 0, 1).unsqueeze(0).float()
    lr_s = F.interpolate(lr_t, size=(wh, ww), mode="bicubic", align_corners=False).clamp(0.0, 255.0)

    if hr_nv12_hw is not None:
        hr_stack = nv12_batch_to_rgb_hq_gpu(
            np.stack([burst_hr_dict[i] for i in cand_indices], axis=0),
            hr_nv12_hw[0], hr_nv12_hw[1], device, bt709=hr_bt709, full_range=hr_full_range,
        )
    else:
        hr_stack = torch.stack([torch.from_numpy(burst_hr_dict[i]) for i in cand_indices]).to(device).permute(0, 3, 1, 2).float()
    B = hr_stack.shape[0]
    warped_raw = F.grid_sample(hr_stack, g_small.expand(B, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=True).clamp(0.0, 255.0)
    return _score_burst_against_lr_gpu(warped_raw, cand_indices, initial_hr_idx, lr_s, cn_model, is_analog=is_analog)


@torch.inference_mode()
def select_exact_joint_burst_gpu(
    burst_hr_dict: dict[int, np.ndarray],
    initial_hr_idx: int,
    burst_lr_dict: dict[int, np.ndarray],
    initial_lr_idx: int,
    grid_norm: torch.Tensor,
    cn_model: ConvNeXtSmallBackbone,
    device: torch.device,
    is_analog: bool = False,
    hr_nv12_hw: tuple[int, int] | None = None,
    hr_bt709: bool = True,
    hr_full_range: bool = False,
) -> tuple[BurstLockResult, int]:
    """V8 Automatic Zero-Extra-Seek Joint (HR +-4, LR +-1) Telecine-Blend Rescue Burst Lock (supports raw NV12 HR!)."""
    cand_indices = sorted(burst_hr_dict.keys())
    if not cand_indices or initial_lr_idx not in burst_lr_dict:
        return BurstLockResult(False, "empty_burst", initial_hr_idx, initial_hr_idx, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), initial_lr_idx
    if len(cand_indices) == 1:
        idx0 = cand_indices[0]
        return BurstLockResult(True, "static_hold", idx0, initial_hr_idx, idx0 - initial_hr_idx, 1, 1, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0), initial_lr_idx

    _, H_out, W_out, _ = grid_norm.shape
    ww = max(256, (min(W_out, 768) // 16) * 16)
    wh = max(192, (int(round(H_out * ww / float(W_out))) // 16) * 16)

    g_small = F.interpolate(grid_norm.permute(0, 3, 1, 2), size=(wh, ww), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
    if hr_nv12_hw is not None:
        hr_stack = nv12_batch_to_rgb_hq_gpu(
            np.stack([burst_hr_dict[i] for i in cand_indices], axis=0),
            hr_nv12_hw[0], hr_nv12_hw[1], device, bt709=hr_bt709, full_range=hr_full_range,
        )
    else:
        hr_stack = torch.stack([torch.from_numpy(burst_hr_dict[i]) for i in cand_indices]).to(device).permute(0, 3, 1, 2).float()
    B = hr_stack.shape[0]
    warped_raw = F.grid_sample(hr_stack, g_small.expand(B, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=True).clamp(0.0, 255.0)

    def _lr_to_s(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr).to(device).permute(2, 0, 1).unsqueeze(0).float()
        return F.interpolate(t, size=(wh, ww), mode="bicubic", align_corners=False).clamp(0.0, 255.0)

    bl0 = _score_burst_against_lr_gpu(warped_raw, cand_indices, initial_hr_idx, _lr_to_s(burst_lr_dict[initial_lr_idx]), cn_model, is_analog=is_analog)
    if bl0.accepted:
        return bl0, initial_lr_idx

    # Automatic LR +-1 Telecine-Blend / Tie Rescue on ALREADY-WARPED HR burst!
    best_rescue: tuple[BurstLockResult, int] | None = None
    for alt_lr in (initial_lr_idx - 1, initial_lr_idx + 1):
        if alt_lr not in burst_lr_dict:
            continue
        bl_alt = _score_burst_against_lr_gpu(warped_raw, cand_indices, initial_hr_idx, _lr_to_s(burst_lr_dict[alt_lr]), cn_model, is_analog=is_analog)
        if bl_alt.accepted and bl_alt.blend_mse_drop < 0.16:
            if best_rescue is None or bl_alt.winner_score > best_rescue[0].winner_score:
                bl_r = BurstLockResult(
                    accepted=True,
                    verdict=f"rescued_lr{alt_lr - initial_lr_idx:+d}",
                    best_hr_idx=bl_alt.best_hr_idx,
                    initial_hr_idx=initial_hr_idx,
                    burst_shift=bl_alt.burst_shift,
                    n_burst_frames=bl_alt.n_burst_frames,
                    n_unique_drawings=bl_alt.n_unique_drawings,
                    winner_score=bl_alt.winner_score,
                    runner_up_score=bl_alt.runner_up_score,
                    winner_margin=bl_alt.winner_margin,
                    cn_gap=bl_alt.cn_gap,
                    blend_alpha=bl_alt.blend_alpha,
                    blend_mse_drop=bl_alt.blend_mse_drop,
                )
                best_rescue = (bl_r, alt_lr)
    if best_rescue is not None:
        return best_rescue
    return bl0, initial_lr_idx


@torch.inference_mode()
def verify_rival_frames_gpu(
    aligned_hr_01: torch.Tensor,
    rival_hrs_01: list[torch.Tensor],
    lr_up_01: torch.Tensor,
    dino: DinoV2Reg,
) -> tuple[str, float, float]:
    """Legacy-compatible GPU Rival Verification kept for backwards compatibility."""
    if not rival_hrs_01:
        return "ok", 0.0, 0.0
    sz = (336, 336)
    off_s = F.interpolate(aligned_hr_01, size=sz, mode="area")
    lr_s = F.interpolate(lr_up_01, size=sz, mode="area")

    def _match_stats(src, ref):
        sm, ss = src.mean((2, 3), keepdim=True), src.std((2, 3), keepdim=True).clamp(min=1e-4)
        rm, rs = ref.mean((2, 3), keepdim=True), ref.std((2, 3), keepdim=True).clamp(min=1e-4)
        return (src - sm) * (rs / ss) + rm

    rivals_s = [F.interpolate(r, size=sz, mode="area") for r in rival_hrs_01]
    feats = dino.encode_dense(torch.cat([lr_s, off_s, *rivals_s], dim=0), target_hw=sz)
    f_lr, f_off, f_rivs = feats[0:1], feats[1:2], feats[2:]
    off_m = _match_stats(off_s, lr_s)
    worst_alpha = worst_dino_gap = 0.0
    verdict = "ok"
    for i, riv_s in enumerate(rivals_s):
        riv_m = _match_stats(riv_s, lr_s)
        diff_hr = riv_m - off_m
        mask = F.avg_pool2d(diff_hr.abs().mean(1, keepdim=True), 5, 1, 2) > 0.045
        if int(mask.sum().item()) < 32:
            continue
        m3 = mask.expand_as(diff_hr)
        d_vec, y_vec = diff_hr[m3], (lr_s - off_m)[m3]
        alpha = max(-0.5, min(1.5, float((y_vec * d_vec).sum().item() / (float((d_vec * d_vec).sum().item()) + 1e-6))))
        p_mask = F.adaptive_max_pool2d(mask.float(), f_lr.shape[-2:]) > 0.5
        dino_gap = float(((f_lr * f_rivs[i:i+1]).sum(1, keepdim=True)[p_mask].mean() - (f_lr * f_off).sum(1, keepdim=True)[p_mask].mean()).item()) if int(p_mask.sum().item()) >= 1 else 0.0
        worst_alpha = max(worst_alpha, alpha)
        worst_dino_gap = max(worst_dino_gap, dino_gap)
        if alpha >= 0.70 or (alpha >= 0.50 and dino_gap >= 0.04) or dino_gap >= 0.09:
            verdict = "wrong_frame"
        elif verdict != "wrong_frame" and 0.28 <= alpha < 0.70 and dino_gap >= -0.02:
            verdict = "blend"
    return verdict, round(worst_alpha, 3), round(worst_dino_gap, 4)
