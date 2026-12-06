"""CelEngine V8 Unified CLI — End-to-End 2025-2026 GPU-Native Anime Restoration Dataset Engine.

Subcommands (ONE maximum-accuracy, minimum-FP mode — no speed compromises):
  1. End-to-End Dataset Build (Auto-Crop -> Multi-NVDEC Parallel Scan -> 2-Pass Piecewise-VFR Potts DP ->
     Raw-NV12 Keyframe-Split Streaming Bursts -> Joint (HR +-4, LR +-1) Wiener Peak-Box Rescue + VHS Ghost Guard ->
     Spectral-Triharmonic Wiener-LCN Matched-Hessian TPS ESM Align + H_title FFT Fast-Path -> GPU Smart Tiler -> DINOv2 Dedup):
       python -I celengine_cli.py build <hr_video> <lr_video> --out <dir> [--clean] [--analog] [--tile-size 512]

  2. Unattended Multi-Show Batch Builder (reuses shared GPU models + cleaner across all jobs):
       python -I celengine_cli.py batch <jobs.json> --out-root <dir> [--clean] [--resume]

  3. Cross-Episode Collector & Final Dataset Assembler (OP/ED GPU DINOv2 Dedup + Optional Native GPU HR Clean):
       python -I celengine_cli.py collect --input <exports_root> --out <final_dataset> [--clean] [--hardlink] [--resume]

  4. Standalone Native GPU HR Cleaner (Portable CelPurify-T V2 -> Whole-Frame CelColor V2.6 -> V6.0 Surgical Optical De-Fringe):
       python -I celengine_cli.py clean <input_dir> --out <out_dir> [--aligned-full <dir>] [--hardlink] [--resume]

  5. Temporal Frame Matching Only:
       python -I celengine_cli.py match <hr_video> <lr_video> --out <dir>

  6. Unified Maximum-Accuracy, Minimum-FP V5 QC Engine (CRC <=2% FP + 7/7 Unilateral Text Detector):
       python -I celengine_cli.py qc <sources... | --all> --out <dir> [--sheet <dir>] [--summary-csv <csv>]

  7. Reproducible One-Command Live Benchmark Suite (verifies EVERY V5 metric directly through production code!):
       python -I celengine_cli.py bench [--out <dir>]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

warnings.filterwarnings("ignore", message="xFormers is not available.*", category=UserWarning)
warnings.filterwarnings("ignore", message="torch.meshgrid:.*", category=UserWarning)

# Configure persistent TorchInductor / Triton disk cache env BEFORE `import torch`
# (directories are created lazily inside CelEngineCleaner only when --clean actually runs!)
_CLI_WEIGHTS_DIR = Path(__file__).resolve().parent / "celengine" / "weights"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_CLI_WEIGHTS_DIR / "_inductor_cache"))
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
os.environ.setdefault("TRITON_CACHE_DIR", str(_CLI_WEIGHTS_DIR / "_triton_cache"))

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from celengine.aligner import CelEngineAligner
from celengine.cleaner import CelEngineCleaner, defringe_folder_gpu


def _resolve_color_matcher(args) -> tuple[str, str | None]:
    if bool(getattr(args, "no_bgcc", False)):
        return "none", None
    cm = str(getattr(args, "color_matcher", "celcolor")).lower()
    cw = getattr(args, "celcolor_weights", None)
    return cm, cw
from celengine.decoder import (
    can_stream_nv12_bursts,
    detect_content_crop,
    detect_content_crops_parallel,
    fetch_burst_single,
    fetch_frame_exact,
    fetch_frames_parallel,
    meta_color_flags,
    probe_video,
    read_frame_pts,
    read_keyframe_index,
    should_use_keyframe_segment_decode,
    stream_keyframe_segmented_frames,
    stream_keyframe_segmented_nv12,
)
from celengine.matcher import (
    match_shots_precise,
    scan_pair_parallel_gpu,
    select_exact_burst_frame_gpu,
    select_exact_joint_burst_gpu,
    solve_potts_offset_path,
    verify_decoded_against_scan,
)
from celengine.models import ConvNeXtSmallBackbone, DinoV2Reg, SeaRaftFlow, detect_unilateral_text_v5
from celengine.qc import EX_DEFAULT, OUT_DEFAULT, run_qc_v5
from celengine.telemetry import BatchTelemetry, JobTelemetry, format_status_table, inspect_status
from celengine.tiler import (
    compute_tile_quality_metrics,
    dedup_tiles_gpu,
    filter_post_clean_tiles,
    hybrid_dedup_indices_gpu,
    place_smart_tiles,
    verify_disjoint_split_gpu,
)


def _save_png(path: Path, rgb: np.ndarray):
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def _make_contact_sheet(tile_records: list[dict], tiles_hr_dir: Path, tiles_lr_dir: Path, out_jpg: Path, max_cells: int = 12):
    """Render 1:1 Native 512px (HR | LR | Pure Outline Cyan/Red Overlay | 3x Pixel-Nearest Zoom) inspection sheet!

    Pure Outline Overlay: HR Sobel edges in Cyan (B+G), LR Sobel edges in Red (R) -> aligned outlines appear pure WHITE,
    while any 1-2 px shift or bend stands out immediately in split Cyan/Red with ZERO color-cast distraction!
    """
    if not tile_records:
        return
    idxs = sorted(set(np.linspace(0, len(tile_records) - 1, min(max_cells, len(tile_records))).astype(int)))
    rows_img = []
    for i in idxs:
        r = tile_records[i]
        hr = cv2.imread(str(tiles_hr_dir / r["tile_file"]), cv2.IMREAD_COLOR)
        lr_raw = cv2.imread(str(tiles_lr_dir / r["tile_file"]), cv2.IMREAD_COLOR)
        if hr is None or lr_raw is None:
            continue
        sz = hr.shape[0]  # full 1:1 512x512!
        lr = cv2.resize(lr_raw, (sz, sz), interpolation=cv2.INTER_CUBIC)
        gh = cv2.GaussianBlur(cv2.cvtColor(hr, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
        gl = cv2.GaussianBlur(cv2.cvtColor(lr, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
        eh = np.hypot(cv2.Sobel(gh, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gh, cv2.CV_32F, 0, 1, ksize=3))
        el = np.hypot(cv2.Sobel(gl, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gl, cv2.CV_32F, 0, 1, ksize=3))
        eh_u = np.clip(eh / (np.percentile(eh, 99.0) + 1e-4) * 255.0, 0, 255).astype(np.uint8)
        el_u = np.clip(el / (np.percentile(el, 99.0) + 1e-4) * 255.0, 0, 255).astype(np.uint8)
        ov = np.stack([eh_u, eh_u, el_u], axis=-1)

        # 3x pixel-nearest zoom of the highest-edge-energy crop (scales cleanly for 512 & 768+ tiles!)
        zs = max(64, sz // 3)
        pad_z = zs // 2
        e_box = cv2.blur(eh + el, (min(128, zs), min(128, zs)))
        e_box[:pad_z, :] = 0; e_box[-pad_z:, :] = 0; e_box[:, :pad_z] = 0; e_box[:, -pad_z:] = 0
        cy, cx = np.unravel_index(np.argmax(e_box), e_box.shape)
        y0, x0 = max(0, min(sz - zs, cy - pad_z)), max(0, min(sz - zs, cx - pad_z))
        z_ov = cv2.resize(ov[y0 : y0 + zs, x0 : x0 + zs], (sz, sz), interpolation=cv2.INTER_NEAREST)

        strip = np.hstack([hr, lr, ov, z_ov])
        lbl = (f"s{r['sequence_index']:03d} ({r['x']},{r['y']}) ncc={r['tile_edge_ncc']:.3f} res95={r['res_p95_px']:.2f} "
               f"cn={r['cn_err_p98']:.3f} | HR | LR | Outline(W=ok,C/R=off) | 3x Zoom@({x0},{y0})")
        cv2.rectangle(strip, (0, 0), (sz * 4, 24), (0, 0, 0), -1)
        cv2.putText(strip, lbl, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        rows_img.append(strip)
    if rows_img:
        sep = np.full((4, rows_img[0].shape[1], 3), 50, np.uint8)
        stacked = []
        for idx_r, row in enumerate(rows_img):
            if idx_r > 0:
                stacked.append(sep)
            stacked.append(row)
        cv2.imwrite(str(out_jpg), np.vstack(stacked), [cv2.IMWRITE_JPEG_QUALITY, 94])


def _cmd_qc(args):
    ex = Path(args.root)
    srcs = list(args.sources)
    if args.all:
        sub = "tiles" if args.raw else "tiles_cleaned"
        srcs = sorted(p.name for p in ex.iterdir() if p.is_dir() and ((p / sub / "hr").is_dir() or (p / "aligned_full" / "hr").is_dir()))
    if not srcs:
        print("No sources specified. Pass source names or --all.")
        return 1
    run_qc_v5(
        srcs=srcs, ex_dir=ex, out_dir=Path(args.out), workers=args.workers, gpu_batch=args.batch,
        limit=args.limit, raw_tiles=args.raw, sheet_dir=args.sheet, summary_csv=args.summary_csv,
        move_bad=args.move_bad, device=args.device,
    )
    return 0


def _cmd_match(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dino = DinoV2Reg(device=args.device, bf16=True)
    t0 = time.perf_counter()
    if args.no_auto_crop:
        hr_crop, lr_crop = None, None
    else:
        hr_crop, lr_crop = detect_content_crops_parallel(args.hr_video, args.lr_video)
    hr_scan, lr_scan = scan_pair_parallel_gpu(args.hr_video, args.lr_video, dino, hr_crop=hr_crop, lr_crop=lr_crop, use_nvdec=not args.no_nvdec)
    anchors, anchor_offs, _, info, tmap = solve_potts_offset_path(hr_scan, lr_scan, dino.device)
    shots = match_shots_precise(hr_scan, lr_scan, anchors, anchor_offs, tmap, dino.device, slope=info["slope"], max_shots=args.max_shots)
    hr_scan._gpu_eh = hr_scan._gpu_bh = lr_scan._gpu_eh = lr_scan._gpu_bh = None
    dt = time.perf_counter() - t0
    payload = {
        "version": "celengine_v7",
        "hr_video": str(Path(args.hr_video).resolve()),
        "lr_video": str(Path(args.lr_video).resolve()),
        "hr_crop": hr_crop, "lr_crop": lr_crop,
        "elapsed_sec": round(dt, 2),
        "potts_info": info,
        "matched_shots": len(shots),
        "shots": [asdict(s) for s in shots],
    }
    (out / "match_v7.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"CelEngine V7 Match done in {dt:.1f}s | {len(shots)} shots | slope={info['slope']} | jumps={len(info['discrete_jumps'])} -> {out / 'match_v7.json'}")
    return 0


def _decode_hr_lr_concurrent(
    hr_video: str,
    lr_video: str,
    hr_indices: list[int],
    lr_indices: list[int],
    hr_crop: tuple[int, int, int, int],
    lr_crop: tuple[int, int, int, int],
    hr_pts: np.ndarray | None,
    lr_pts: np.ndarray | None,
    hr_workers: int = 12,
    lr_workers: int = 6,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Decode HR bursts and LR picks concurrently across CPU threads (zero thread oversubscription!)."""
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_hr = ex.submit(fetch_frames_parallel, hr_video, hr_indices, True, hr_crop, None, hr_workers, 2, hr_pts)
        f_lr = ex.submit(fetch_frames_parallel, lr_video, lr_indices, True, lr_crop, None, lr_workers, 1, lr_pts)
        return f_hr.result(), f_lr.result()


def _cmd_build(args, models_bundle: dict | None = None, batch_telemetry_hook=None):
    """Complete End-to-End CelEngine V7 Dataset Builder (Multi-NVDEC Scan + Keyframe-Split Streaming Decode + V7 Spectral-Triharmonic LCN Align + Joint LR+-1 Rescue)."""
    out = Path(args.out)
    want_clean = bool(getattr(args, "clean", False))
    json_log = bool(getattr(args, "json_log", False))
    if getattr(args, "resume", False) and (out / "manifest.json").exists():
        try:
            old_m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            if old_m.get("status") == "complete" and old_m.get("version") in ("celengine_v7", "celengine_v8") and (not want_clean or old_m.get("hr_cleaned", False)):
                if not json_log:
                    print(f"[RESUME] Skipping already-complete V7 build -> {out} ({old_m.get('tiles_kept', 0)} tiles, hr_cleaned={old_m.get('hr_cleaned', False)})", flush=True)
                return 0
        except Exception:
            pass

    name_tag = args.name or out.name
    hr_dir, lr_dir = out / "aligned_full" / "hr", out / "aligned_full" / "lr"
    thr_dir, tlr_dir = out / "tiles_cleaned" / "hr", out / "tiles_cleaned" / "lr"
    for d in (hr_dir, lr_dir, thr_dir, tlr_dir):
        d.mkdir(parents=True, exist_ok=True)

    stages_total = 7 if want_clean else 6
    telem = JobTelemetry(out, name_tag, stages_total=stages_total, json_stdout=json_log, on_update=batch_telemetry_hook)

    def _log(msg: str):
        if not json_log:
            print(msg, flush=True)

    try:
        t0 = time.perf_counter()
        telem.start_stage("probe_crop", 1, total=2, unit="videos")
        hr_meta, lr_meta = probe_video(args.hr_video), probe_video(args.lr_video)
        is_analog = bool(args.analog or any(k in Path(args.lr_video).name.lower() for k in ("vhs", "laserdisc", "_ld", " ld", "tape")))

        _log(f"[1/{stages_total}] Probing & Parallel Auto-Cropping (HR {hr_meta.width}x{hr_meta.height}@{hr_meta.fps:.3f} {hr_meta.codec}/{hr_meta.pix_fmt} | "
             f"LR {lr_meta.width}x{lr_meta.height}@{lr_meta.fps:.3f} SAR={lr_meta.sar:.3f} analog={is_analog})...")
        if args.no_auto_crop:
            hr_crop = (0, 0, hr_meta.width, hr_meta.height)
            lr_crop = (0, 0, lr_meta.width, lr_meta.height)
        else:
            hr_crop, lr_crop = detect_content_crops_parallel(args.hr_video, args.lr_video)
        _log(f"      Active content crop: HR={hr_crop} LR={lr_crop}")
        telem.set_section("video", {
            "hr": f"{hr_meta.width}x{hr_meta.height}@{hr_meta.fps:.3f} {hr_meta.codec}/{hr_meta.pix_fmt} ({hr_meta.frame_count}f)",
            "lr": f"{lr_meta.width}x{lr_meta.height}@{lr_meta.fps:.3f} {lr_meta.codec}/{lr_meta.pix_fmt} SAR={lr_meta.sar:.3f} ({lr_meta.frame_count}f)",
            "analog": is_analog,
            "hr_crop": list(hr_crop),
            "lr_crop": list(lr_crop),
        })

        if models_bundle is not None:
            dino, flow, cn, aligner = models_bundle["dino"], models_bundle["flow"], models_bundle["cn"], models_bundle["aligner"]
            aligner.reset_title_calibration()
        else:
            dino = DinoV2Reg(device=args.device, bf16=True)
            flow = SeaRaftFlow(device=args.device, bf16=True, iters=3)
            cn = ConvNeXtSmallBackbone(device=args.device, bf16=True)
            aligner = CelEngineAligner(flow, dino, cn)

        _log(f"[2/{stages_total}] V8 Multi-NVDEC Parallel Scan & 2-Pass Piecewise-VFR Potts-Jump DP...")
        t_scan = time.perf_counter()
        est_tot_f = hr_meta.frame_count + lr_meta.frame_count
        telem.start_stage("nvdec_scan", 2, total=est_tot_f, unit="frames")
        hr_scan, lr_scan = scan_pair_parallel_gpu(
            args.hr_video, args.lr_video, dino, hr_crop=hr_crop, lr_crop=lr_crop, use_nvdec=not args.no_nvdec,
            on_progress=lambda done, tot, dt_s, h_f, l_f: telem.progress(done, tot, rate=done / max(1e-3, dt_s), unit="fps", metrics={"hr_frames_scanned": h_f, "lr_frames_scanned": l_f}),
        )
        telem.start_stage("potts_dp", 2, total=1, unit="pass")
        anchors, anchor_offs, _, info, tmap = solve_potts_offset_path(hr_scan, lr_scan, dino.device)
        shots = match_shots_precise(hr_scan, lr_scan, anchors, anchor_offs, tmap, dino.device, slope=info["slope"], max_shots=args.max_shots)
        hr_scan._gpu_eh = hr_scan._gpu_bh = lr_scan._gpu_eh = lr_scan._gpu_bh = None
        _log(f"      Matched {len(shots)} shots (slope={info['slope']:.4f}, jumps={len(info['discrete_jumps'])}) in {time.perf_counter()-t_scan:.1f}s")

        target_w = lr_crop[2] * args.scale
        target_h = lr_crop[3] * args.scale

        hr_n_dec, lr_n_dec = len(hr_scan.small_gray), len(lr_scan.small_gray)
        # Reuse cached keyframe/PTS index from Stage 2 if already probed (concurrent if uncached -> zero extra wall time!)
        with ThreadPoolExecutor(max_workers=2) as _pk_ex:
            _f_hpk = _pk_ex.submit(read_keyframe_index, hr_meta.path)
            _f_lpk = _pk_ex.submit(read_keyframe_index, lr_meta.path)
            hr_pk, lr_pk = _f_hpk.result(), _f_lpk.result()
        hr_is_vfr = hr_meta.duration > 5 and abs(hr_n_dec - hr_meta.fps * hr_meta.duration) / max(1.0, hr_n_dec) > 0.012
        lr_is_vfr = lr_meta.duration > 5 and abs(lr_n_dec - lr_meta.fps * lr_meta.duration) / max(1.0, lr_n_dec) > 0.012
        hr_pts = (hr_pk[0] if hr_pk is not None else read_frame_pts(args.hr_video)) if hr_is_vfr else None
        lr_pts = (lr_pk[0] if lr_pk is not None else read_frame_pts(args.lr_video)) if lr_is_vfr else None
        if hr_pts is not None or lr_pts is not None:
            _log(f"      VFR detected -> exact PTS seek enabled (HR_pts={len(hr_pts) if hr_pts is not None else 'CFR'}, LR_pts={len(lr_pts) if lr_pts is not None else 'CFR'})")
        telem.set_section("potts", {
            "shots_matched": len(shots), "slope": info["slope"], "jumps": len(info["discrete_jumps"]),
            "hr_vfr": hr_pts is not None, "lr_vfr": lr_pts is not None,
        })

        # [3/N] Fast Batched Stage 3 Calibration: fits BOTH S_title(x,y) AND median H_title for V7 FFT Fast-Path!
        _log(f"[3/{stages_total}] Fitting Title-Level Static Bow S_title & Median Homography H_title (Batched GPU)...")
        telem.start_stage("static_bow", 3, total=16, unit="cal_frames")
        t_st = time.perf_counter()
        cal_idx = np.linspace(0, len(shots) - 1, min(16, len(shots))).astype(int) if shots else []
        cal_hr_ids = sorted({shots[ci].hr_pick for ci in cal_idx if 0 <= shots[ci].hr_pick < hr_n_dec})
        cal_lr_ids = sorted({shots[ci].lr_pick for ci in cal_idx if 0 <= shots[ci].lr_pick < lr_n_dec})
        cal_hr_f, cal_lr_f = _decode_hr_lr_concurrent(
            args.hr_video, args.lr_video, cal_hr_ids, cal_lr_ids, hr_crop, lr_crop, hr_pts, lr_pts, hr_workers=8, lr_workers=4
        ) if cal_hr_ids else ({}, {})
        cal_pairs = []
        for ci in cal_idx:
            s = shots[ci]
            if s.hr_pick in cal_hr_f and s.lr_pick in cal_lr_f:
                lr_up = cv2.resize(cal_lr_f[s.lr_pick], (target_w, target_h), interpolation=cv2.INTER_CUBIC)
                cal_pairs.append((cal_hr_f[s.hr_pick], lr_up))
        use_static = len(cal_pairs) >= 4
        if use_static:
            aligner.fit_title_static_field(cal_pairs, lr_sar=lr_meta.sar, is_analog=is_analog, batch_size=8)
        del cal_hr_f, cal_lr_f, cal_pairs
        _log(f"      Fitted static field + H_title(fft_ready={aligner.title_homography is not None}) in {time.perf_counter()-t_st:.2f}s")

        # [4-5/N] V8 Double-Buffered Zero-Swscale Raw-NV12 Keyframe-Split NVDEC / 16w Streaming Seek +
        #         Batched GPU Align (B=8) + NV12 Joint (HR +-rad, LR +-1) Wiener Peak-Box Rescue + GPU Tiler!
        cleaner_backend = str(getattr(args, "cleaner", "celpurify")).lower()
        temporal_frames = max(1, min(9, int(getattr(args, "temporal_frames", 9))))
        celpurify_weights = getattr(args, "celpurify_weights", None)
        color_matcher, celcolor_weights = _resolve_color_matcher(args)
        use_bgcc = color_matcher != "none"
        want_df_build = not bool(getattr(args, "no_defringe", False))
        df_str_build = float(getattr(args, "defringe_strength", 0.80))
        inline_celpurify = want_clean and (not args.no_tiles) and (cleaner_backend == "celpurify")
        rad = max(int(args.burst_radius), temporal_frames // 2) if inline_celpurify else int(args.burst_radius)
        gpu_bs = 8
        dec_workers = 16
        in_flight_window = 28
        hr_bt709, hr_full_range = meta_color_flags(hr_meta)
        use_kf_seg = should_use_keyframe_segment_decode(hr_meta, len(shots), use_nvdec=not args.no_nvdec, pts_kf=hr_pk)
        lr_use_kf_global = should_use_keyframe_segment_decode(lr_meta, len(shots), use_nvdec=not args.no_nvdec, pts_kf=lr_pk)
        hr_nv12_ok = can_stream_nv12_bursts(hr_meta, crop=hr_crop, use_nvdec=not args.no_nvdec)
        hr_hw_kf = (not args.no_nvdec) and ("10" not in hr_meta.pix_fmt.lower()) and ("12" not in hr_meta.pix_fmt.lower())
        if use_kf_seg:
            dec_mode_lbl = "4-Seg Raw-NV12 NVDEC" if hr_nv12_ok else ("4-Seg Keyframe-Split NVDEC" if hr_hw_kf else "4-Seg Keyframe-Split CPU")
        else:
            dec_mode_lbl = f"Streaming Seek ({dec_workers}w)"
        _log(f"[4/{stages_total}] {dec_mode_lbl} + V8 Batched GPU Align (B={gpu_bs}) + Joint (HR+-{rad}, LR+-1) Rescue + GPU Tiler ({len(shots)} shots)...")
        t_al = time.perf_counter()

        kept_seqs: list[dict] = []
        all_tiles: list[dict] = []
        rejected_counts: dict[str, int] = {}
        burst_shifts_hist: dict[int, int] = {}
        temporal_t_hist: dict[int, int] = {}
        lr_rescues_count = 0
        png_pool = ThreadPoolExecutor(max_workers=8)
        png_futs: deque = deque()

        inline_cleaner = None
        inline_clean_tiles = 0
        inline_clean_sec = 0.0
        if inline_celpurify:
            inline_cleaner = models_bundle.get("cleaner") if models_bundle is not None else None
            if (
                inline_cleaner is None
                or getattr(inline_cleaner, "backend", None) != "celpurify"
                or getattr(inline_cleaner, "color_matcher", None) != color_matcher
            ):
                inline_cleaner = CelEngineCleaner(
                    device=args.device,
                    tile_size=args.tile_size,
                    compile_models=not bool(getattr(args, "no_compile", False)),
                    defringe=want_df_build,
                    defringe_strength=df_str_build,
                    n_tiles_hint=(0 if models_bundle is not None else max(1, len(shots) * args.tiles_per_frame)),
                    backend="celpurify",
                    celpurify_weights=celpurify_weights,
                    temporal_frames=temporal_frames,
                    use_bgcc=use_bgcc,
                    color_matcher=color_matcher,
                    celcolor_weights=celcolor_weights,
                )
                if models_bundle is not None:
                    models_bundle["cleaner"] = inline_cleaner

        def _drain_png_pool(limit: int = 48):
            while len(png_futs) > limit:
                png_futs.popleft().result()

        def _decode_and_verify_shot(item: tuple):
            s, hp_try, lp_try = item
            h_ids = [idx for idx in range(hp_try - rad, hp_try + rad + 1) if 0 <= idx < hr_n_dec]
            l_ids = [idx for idx in range(lp_try - 1, lp_try + 2) if 0 <= idx < lr_n_dec]
            burst_hr = fetch_burst_single(hr_meta, h_ids, crop=hr_crop, threads=2, frame_pts=hr_pts)
            burst_lr = fetch_burst_single(lr_meta, l_ids, crop=lr_crop, threads=1, frame_pts=lr_pts) if l_ids else {}
            if hp_try not in burst_hr or lp_try not in burst_lr:
                return (s, hp_try, lp_try, None, None, "decode_missing", None)
            ok_hr, _ = verify_decoded_against_scan(burst_hr[hp_try], hr_scan, hp_try, min_ncc=0.72)
            ok_lr, _ = verify_decoded_against_scan(burst_lr[lp_try], lr_scan, lp_try, min_ncc=0.72)
            if not ok_hr or not ok_lr:
                return (s, hp_try, lp_try, None, None, "seek_thumbnail_mismatch", None)
            return (s, hp_try, lp_try, burst_hr, burst_lr, None, None)

        def _decode_wave_kf(wave_items: list[tuple]) -> list[tuple]:
            """Decode an entire wave using 4-seg Raw-NV12 HR NVDEC + 4-seg CPU/2-seg NVDEC RGB24 LR with parallel per-side fallback."""
            h_want = sorted({idx for _, hp, _ in wave_items for idx in range(hp - rad, hp + rad + 1) if 0 <= idx < hr_n_dec})
            l_want = sorted({idx for _, _, lp in wave_items for idx in range(lp - 1, lp + 2) if 0 <= idx < lr_n_dec})
            lr_pf = lr_meta.pix_fmt.lower()
            lr_cpu_segs = 4 if ("yuvj" in lr_pf or "10" in lr_pf or "12" in lr_pf or lr_meta.height <= 576) else 2
            with ThreadPoolExecutor(max_workers=2) as ex2:
                f_hr = ex2.submit(stream_keyframe_segmented_nv12, hr_meta.path, h_want, hr_crop, 4, not args.no_nvdec, hr_pk)
                if lr_use_kf_global:
                    f_lr = ex2.submit(stream_keyframe_segmented_frames, lr_meta.path, l_want, lr_crop, lr_cpu_segs, not args.no_nvdec, lr_pk)
                else:
                    f_lr = ex2.submit(fetch_frames_parallel, lr_meta.path, l_want, True, lr_crop, None, 8, 1, lr_pts)
                hr_map, hr_nv12_hw = f_hr.result()
                lr_map = f_lr.result()

            out_items: list[tuple | None] = [None] * len(wave_items)
            fb_jobs: list[tuple[int, tuple, dict | None, dict | None, bool, bool]] = []
            for pos_i, item in enumerate(wave_items):
                s, hp_try, lp_try = item
                b_hr = {idx: hr_map[idx] for idx in range(hp_try - rad, hp_try + rad + 1) if idx in hr_map}
                b_lr = {idx: lr_map[idx] for idx in range(lp_try - 1, lp_try + 2) if idx in lr_map}
                ok_h = (hp_try in b_hr) and verify_decoded_against_scan(b_hr[hp_try], hr_scan, hp_try, min_ncc=0.72, nv12_hw=hr_nv12_hw)[0]
                ok_l = (lp_try in b_lr) and verify_decoded_against_scan(b_lr[lp_try], lr_scan, lp_try, min_ncc=0.72)[0]
                if ok_h and ok_l:
                    out_items[pos_i] = (s, hp_try, lp_try, b_hr, b_lr, None, hr_nv12_hw)
                else:
                    fb_jobs.append((pos_i, item, b_hr if ok_h else None, b_lr if ok_l else None, ok_h, ok_l))

            if fb_jobs:
                def _fix_one(job: tuple):
                    pos_i, item, keep_hr, keep_lr, ok_h, ok_l = job
                    s, hp_try, lp_try = item
                    if keep_hr is not None:
                        b_hr_f, nv_hw_f = keep_hr, hr_nv12_hw
                    else:
                        h_ids = [idx for idx in range(hp_try - rad, hp_try + rad + 1) if 0 <= idx < hr_n_dec]
                        b_hr_f = fetch_burst_single(hr_meta, h_ids, crop=hr_crop, threads=2, frame_pts=hr_pts)
                        nv_hw_f = None
                        ok_h = (hp_try in b_hr_f) and verify_decoded_against_scan(b_hr_f[hp_try], hr_scan, hp_try, min_ncc=0.72)[0]
                    if keep_lr is not None:
                        b_lr_f = keep_lr
                    else:
                        l_ids = [idx for idx in range(lp_try - 1, lp_try + 2) if 0 <= idx < lr_n_dec]
                        b_lr_f = fetch_burst_single(lr_meta, l_ids, crop=lr_crop, threads=1, frame_pts=lr_pts) if l_ids else {}
                        ok_l = (lp_try in b_lr_f) and verify_decoded_against_scan(b_lr_f[lp_try], lr_scan, lp_try, min_ncc=0.72)[0]
                    if hp_try not in b_hr_f or lp_try not in b_lr_f:
                        return pos_i, (s, hp_try, lp_try, None, None, "decode_missing", None)
                    if not ok_h or not ok_l:
                        return pos_i, (s, hp_try, lp_try, None, None, "seek_thumbnail_mismatch", None)
                    return pos_i, (s, hp_try, lp_try, b_hr_f, b_lr_f, None, nv_hw_f)

                with ThreadPoolExecutor(max_workers=min(12, len(fb_jobs))) as fb_ex:
                    for pos_i, fixed in fb_ex.map(_fix_one, fb_jobs):
                        out_items[pos_i] = fixed
            return out_items  # type: ignore[return-value]

        def _record_fail(s, rk: str, is_fallback: bool, next_fallbacks: list):
            if (not is_fallback) and s.hr_pick_alt >= 0 and s.lr_pick_alt >= 0:
                next_fallbacks.append((s, s.hr_pick_alt, s.lr_pick_alt))
            else:
                rejected_counts[rk] = rejected_counts.get(rk, 0) + 1

        def _align_mixed_batch(hr_frames: list[np.ndarray], lr_frames: list[np.ndarray], nv12_flags: list[tuple[int, int] | None]):
            """Run align_batch seamlessly whether batch is uniform NV12, uniform RGB24, or mixed fallback."""
            if all(f == nv12_flags[0] for f in nv12_flags):
                return aligner.align_batch(
                    hr_frames, lr_frames,
                    target_hw=(target_h, target_w), lr_sar=lr_meta.sar, is_analog=is_analog,
                    use_static_field=use_static, use_iclk=True, run_text_check=True,
                    return_maps=True, keep_gpu_maps=True,
                    hr_nv12_hw=nv12_flags[0], hr_bt709=hr_bt709, hr_full_range=hr_full_range,
                )
            out_mix: list = [None] * len(hr_frames)
            groups: dict[tuple[int, int] | None, list[int]] = {}
            for i_m, nf in enumerate(nv12_flags):
                groups.setdefault(nf, []).append(i_m)
            for nf, idxs in groups.items():
                sub = aligner.align_batch(
                    [hr_frames[k] for k in idxs], [lr_frames[k] for k in idxs],
                    target_hw=(target_h, target_w), lr_sar=lr_meta.sar, is_analog=is_analog,
                    use_static_field=use_static, use_iclk=True, run_text_check=True,
                    return_maps=True, keep_gpu_maps=True,
                    hr_nv12_hw=nf, hr_bt709=hr_bt709, hr_full_range=hr_full_range,
                )
                for k, r_v in zip(idxs, sub):
                    out_mix[k] = r_v
            return out_mix

        def _process_gpu_batch(batch_decoded: list[tuple], is_fallback: bool, next_fallbacks: list):
            """Align, joint (HR +-rad, LR +-1) burst-lock/rescue, relock, tile, optional inline CelPurify-T V2 (T<=9), and queue async PNG writes."""
            nonlocal lr_rescues_count, inline_clean_tiles, inline_clean_sec
            if not batch_decoded:
                return
            al_res = _align_mixed_batch(
                [burst_hr[hp] for _, hp, _, burst_hr, _, _, _ in batch_decoded],
                [burst_lr[lp] for _, _, lp, _, burst_lr, _, _ in batch_decoded],
                [nv_hw for _, _, _, _, _, _, nv_hw in batch_decoded],
            )
            ready_items = []
            relock_queue = []
            for pos, ((s, hp_try, lp_try, burst_hr, burst_lr, _, nv_hw), (al_u8, diag, maps)) in enumerate(zip(batch_decoded, al_res)):
                if not diag.accepted:
                    _record_fail(s, diag.reject_reason.split("(")[0], is_fallback, next_fallbacks)
                    continue
                bl, chosen_lr = select_exact_joint_burst_gpu(
                    burst_hr, hp_try, burst_lr, lp_try, maps.grid_norm, cn, flow.device,
                    is_analog=is_analog, hr_nv12_hw=nv_hw, hr_bt709=hr_bt709, hr_full_range=hr_full_range,
                )
                if not bl.accepted:
                    _record_fail(s, f"burst_{bl.verdict}", is_fallback, next_fallbacks)
                    continue
                if chosen_lr != lp_try:
                    lr_rescues_count += 1
                if bl.best_hr_idx != hp_try or chosen_lr != lp_try:
                    relock_queue.append((pos, s, hp_try, chosen_lr, burst_hr, burst_lr[chosen_lr], bl, nv_hw))
                else:
                    ready_items.append((pos, s, hp_try, chosen_lr, burst_lr[chosen_lr], bl.best_hr_idx, bl, al_u8, diag, maps, burst_hr, nv_hw))

            if relock_queue:
                rl_res = _align_mixed_batch(
                    [burst_hr[bl.best_hr_idx] for _, _, _, _, burst_hr, _, bl, _ in relock_queue],
                    [lr_rgb for _, _, _, _, _, lr_rgb, _, _ in relock_queue],
                    [nv_hw for _, _, _, _, _, _, _, nv_hw in relock_queue],
                )
                for (pos, s, hp_try, chosen_lr, burst_hr_rl, lr_rgb, bl, nv_hw_rl), (al_u8, diag, maps) in zip(relock_queue, rl_res):
                    if not diag.accepted:
                        _record_fail(s, "relock_" + diag.reject_reason.split("(")[0], is_fallback, next_fallbacks)
                    else:
                        ready_items.append((pos, s, hp_try, chosen_lr, lr_rgb, bl.best_hr_idx, bl, al_u8, diag, maps, burst_hr_rl, nv_hw_rl))

            # Emit strictly in original shot order!
            ready_items.sort(key=lambda x: x[0])
            for _, s, hp_try, lp_try, lr_rgb, chosen_hr, bl, aligned_hr, diag, maps, burst_hr_it, nv_hw_it in ready_items:
                ol, or_, ot, ob = diag.oob_border_px
                trim_l = int(math.ceil(ol / args.scale)) * args.scale
                trim_r = int(math.ceil(or_ / args.scale)) * args.scale
                trim_t = int(math.ceil(ot / args.scale)) * args.scale
                trim_b = int(math.ceil(ob / args.scale)) * args.scale
                if trim_l + trim_r < target_w // 4 and trim_t + trim_b < target_h // 4:
                    y1_h = target_h - trim_b if trim_b else target_h
                    x1_h = target_w - trim_r if trim_r else target_w
                    y1_l = lr_rgb.shape[0] - (trim_b // args.scale) if trim_b else lr_rgb.shape[0]
                    x1_l = lr_rgb.shape[1] - (trim_r // args.scale) if trim_r else lr_rgb.shape[1]
                    hr_save = aligned_hr[trim_t:y1_h, trim_l:x1_h]
                    lr_save = lr_rgb[trim_t // args.scale : y1_l, trim_l // args.scale : x1_l]
                    trim_box = (trim_l, trim_t, x1_h, y1_h)
                    if maps.aligned_t is not None:
                        maps.aligned_t = maps.aligned_t[:, :, trim_t:y1_h, trim_l:x1_h]
                    if maps.lr_t is not None:
                        maps.lr_t = maps.lr_t[:, :, trim_t:y1_h, trim_l:x1_h]
                    if maps.res_map_t is not None:
                        maps.res_map_t = maps.res_map_t[trim_t:y1_h, trim_l:x1_h]
                    if maps.cn_err_t is not None:
                        maps.cn_err_t = maps.cn_err_t[trim_t:y1_h, trim_l:x1_h]
                    if maps.valid_mask_t is not None:
                        maps.valid_mask_t = maps.valid_mask_t[trim_t:y1_h, trim_l:x1_h]
                    if maps.text_boxes and (trim_l or trim_t):
                        maps.text_boxes = [(bx - trim_l, by - trim_t, bw, bh) for bx, by, bw, bh in maps.text_boxes]
                else:
                    hr_save, lr_save = aligned_hr, lr_rgb
                    trim_box = (0, 0, target_w, target_h)

                tile_specs = []
                if not args.no_tiles:
                    tile_specs = place_smart_tiles(
                        hr_save, lr_save, maps, scale=args.scale, tile_size=args.tile_size,
                        max_tiles=args.tiles_per_frame, is_analog=is_analog,
                    )
                    if not tile_specs:
                        _record_fail(s, "no_clean_tile", is_fallback, next_fallbacks)
                        continue

                # Tile-only temporal CelPurify-T V2 (up to T=9 surrounding frames warped ONLY at tile x,y!)
                cleaned_hr_tiles: list[np.ndarray] | None = None
                t_used = 0
                if inline_celpurify and inline_cleaner is not None and tile_specs:
                    t_cp0 = time.perf_counter()
                    cleaned_hr_tiles, t_used = inline_cleaner.clean_frame_tiles_temporal(
                        full_hr_u8=hr_save,
                        full_lr_u8=lr_save,
                        tile_xy=[(ts.x, ts.y) for ts in tile_specs],
                        burst_hr=burst_hr_it,
                        chosen_hr=chosen_hr,
                        grid_norm_full=maps.grid_norm,
                        trim_box=trim_box,
                        scale=args.scale,
                        max_frames=temporal_frames,
                        nv12_hw=nv_hw_it,
                        hr_bt709=hr_bt709,
                        hr_full_range=hr_full_range,
                        defringe_params=None,
                    )
                    inline_clean_sec += time.perf_counter() - t_cp0
                    inline_clean_tiles += len(cleaned_hr_tiles)
                    temporal_t_hist[t_used] = temporal_t_hist.get(t_used, 0) + 1

                burst_shifts_hist[bl.burst_shift] = burst_shifts_hist.get(bl.burst_shift, 0) + 1
                seq_idx = len(kept_seqs)
                fname = f"seq_{seq_idx:04d}_f000.png"
                png_futs.append(png_pool.submit(_save_png, hr_dir / fname, hr_save))
                png_futs.append(png_pool.submit(_save_png, lr_dir / fname, lr_save))

                seq_tiles_out = []
                for ti, ts in enumerate(tile_specs):
                    tfile = f"{name_tag}__seq_{seq_idx:04d}_f000__x{ts.x}_y{ts.y}.png"
                    ht = cleaned_hr_tiles[ti] if cleaned_hr_tiles is not None else hr_save[ts.y : ts.y + ts.tile_size, ts.x : ts.x + ts.tile_size]
                    lt = lr_save[ts.lr_y : ts.lr_y + ts.lr_tile_size, ts.lr_x : ts.lr_x + ts.lr_tile_size]
                    png_futs.append(png_pool.submit(_save_png, thr_dir / tfile, ht))
                    png_futs.append(png_pool.submit(_save_png, tlr_dir / tfile, lt))
                    trec = {"sequence_index": seq_idx, "source_frame": fname, "tile_file": tfile, **asdict(ts)}
                    if t_used > 0:
                        trec["temporal_T"] = t_used
                    seq_tiles_out.append(trec)
                    all_tiles.append(trec)

                kept_seqs.append({
                    "sequence_index": seq_idx,
                    "scene_index": s.shot_index,
                    "used_fallback_pick": is_fallback,
                    "file": fname,
                    "hr_center": chosen_hr,
                    "lr_center": lp_try,
                    "offset": lp_try - chosen_hr,
                    "dp_initial_hr": hp_try,
                    "burst_shift": bl.burst_shift,
                    "burst_verdict": bl.verdict,
                    "burst_n_unique": bl.n_unique_drawings,
                    "burst_margin": bl.winner_margin,
                    "burst_cn_gap": bl.cn_gap,
                    "blend_alpha": bl.blend_alpha,
                    "blend_mse_drop": bl.blend_mse_drop,
                    "temporal_T": t_used,
                    "align_scores": [diag.edge_ncc],
                    "tiles_exported": len(seq_tiles_out),
                    **asdict(diag),
                })
                _drain_png_pool(limit=64)

        def _run_pass(pass_items: list[tuple], is_fallback: bool) -> list[tuple]:
            """Double-buffered Keyframe-Split NVDEC waves (dense primary pass) or continuous 16w seek loop."""
            next_fallbacks: list[tuple] = []
            n_tot = len(pass_items)
            if n_tot == 0:
                return next_fallbacks
            telem.start_stage("fallback_recovery" if is_fallback else "align_tile", 5 if is_fallback else 4, total=n_tot, unit="shots")
            done_shots = 0
            last_t = time.perf_counter()

            def _maybe_progress():
                nonlocal last_t
                now_t = time.perf_counter()
                if now_t - last_t >= 2.5 or done_shots >= n_tot:
                    last_t = now_t
                    telem.progress(
                        done_shots, n_tot, unit="shots/s",
                        metrics={
                            "pairs_kept": len(kept_seqs),
                            "tiles_cut": len(all_tiles),
                            "lr_rescues": lr_rescues_count,
                            "mean_edge_ncc": round(float(np.mean([k["edge_ncc"] for k in kept_seqs])), 4) if kept_seqs else 0.0,
                            "mean_bend_p99_px": round(float(np.mean([k["bend_p99_px"] for k in kept_seqs])), 4) if kept_seqs else 0.0,
                        },
                    )

            if (not is_fallback) and use_kf_seg and n_tot >= 48:
                # Double-Buffered Waves with small fast-start Wave 0 (32 shots, ~2s cold wait!) so RTX 5090 starts
                # aligning immediately while remaining balanced ~120-160-shot waves decode in the background!
                if n_tot > 80:
                    w0 = 32
                    rem = n_tot - w0
                    n_rem = max(1, int(math.ceil(rem / 150.0)))
                    wsz = int(math.ceil(rem / float(n_rem)))
                    waves = [pass_items[:w0]] + [pass_items[w0 + i : w0 + i + wsz] for i in range(0, rem, wsz)]
                else:
                    waves = [pass_items]
                with ThreadPoolExecutor(max_workers=1) as wave_ex:
                    next_fut = wave_ex.submit(_decode_wave_kf, waves[0])
                    for wi in range(len(waves)):
                        decoded_wave = next_fut.result()
                        if wi + 1 < len(waves):
                            next_fut = wave_ex.submit(_decode_wave_kf, waves[wi + 1])
                        valid_buf: list[tuple] = []
                        for res in decoded_wave:
                            done_shots += 1
                            s, _, _, _, _, fail_rk, _ = res
                            if fail_rk is not None:
                                _record_fail(s, fail_rk, is_fallback, next_fallbacks)
                            else:
                                valid_buf.append(res)
                            if len(valid_buf) >= gpu_bs:
                                _process_gpu_batch(valid_buf, is_fallback, next_fallbacks)
                                valid_buf.clear()
                                _maybe_progress()
                        if valid_buf:
                            _process_gpu_batch(valid_buf, is_fallback, next_fallbacks)
                            valid_buf.clear()
                            _maybe_progress()
                        del decoded_wave
                return next_fallbacks

            valid_buf = []
            in_flight: deque = deque()
            it_idx = 0
            with ThreadPoolExecutor(max_workers=dec_workers) as dec_pool:
                while it_idx < n_tot and len(in_flight) < in_flight_window:
                    in_flight.append(dec_pool.submit(_decode_and_verify_shot, pass_items[it_idx]))
                    it_idx += 1

                while in_flight:
                    res = in_flight.popleft().result()
                    if it_idx < n_tot:
                        in_flight.append(dec_pool.submit(_decode_and_verify_shot, pass_items[it_idx]))
                        it_idx += 1
                    done_shots += 1
                    s, hp_try, lp_try, burst_hr, burst_lr, fail_rk, _ = res
                    if fail_rk is not None:
                        _record_fail(s, fail_rk, is_fallback, next_fallbacks)
                    else:
                        valid_buf.append(res)
                    if len(valid_buf) >= gpu_bs or (not in_flight and valid_buf):
                        _process_gpu_batch(valid_buf, is_fallback, next_fallbacks)
                        valid_buf.clear()
                        _maybe_progress()
            return next_fallbacks

        primary_items = [(s, s.hr_pick, s.lr_pick) for s in shots]
        fallback_items = _run_pass(primary_items, is_fallback=False)
        n_after_prim = len(kept_seqs)
        if fallback_items:
            _log(f"[5/{stages_total}] Lazy Intra-Shot Backup Recovery on {len(fallback_items)} failed primary shots...")
            _run_pass(fallback_items, is_fallback=True)
        else:
            _log(f"[5/{stages_total}] Lazy Intra-Shot Backup Recovery: 0 shots needed fallback")

        while png_futs:
            png_futs.popleft().result()
        png_pool.shutdown(wait=True)
        _log(f"      Aligned {len(kept_seqs)}/{len(shots)} clean pairs (+{len(kept_seqs)-n_after_prim} fallback, {lr_rescues_count} LR+-1 telecine rescues) & cut {len(all_tiles)} smart tiles in {time.perf_counter()-t_al:.1f}s")

        # [6/N] GPU DINOv2 Perceptual Deduplication!
        telem.start_stage("dedup", 6, total=len(all_tiles), unit="tiles")
        n_dedup_dropped = 0
        kept_tiles = all_tiles
        if not args.no_tiles and not args.no_dedup and len(all_tiles) >= 2:
            t_dd = time.perf_counter()
            kept_tiles, n_dedup_dropped = dedup_tiles_gpu(all_tiles, thr_dir, tlr_dir, dino, sim_threshold=args.dedup_sim)
            _log(f"[6/{stages_total}] GPU DINOv2 Perceptual Dedup: kept {len(kept_tiles)}/{len(all_tiles)} tiles (dropped {n_dedup_dropped} near-dups) in {time.perf_counter()-t_dd:.2f}s")
        else:
            _log(f"[6/{stages_total}] Dedup skipped ({len(kept_tiles)} tiles kept)")

        # [7/7] Native GPU HR Cleaning:
        #   - Default (`celpurify`): tiles were ALREADY temporally cleaned inline (T<=9 tile-only bursts + Whole-Frame BGCCv4);
        #     now run fast title-wide Stage 3.5 GPU Optical De-Fringe on surviving deduplicated tiles (~0.5s)!
        #   - Optional (`legacy`): GateRV3 -> FastPrism576 NHWC +32px Halo -> Whole-Frame Batched BGCCv4 -> Optical De-Fringe.
        hr_cleaned = False
        clean_stats = None
        if want_clean and not args.no_tiles and kept_tiles:
            telem.start_stage("clean_hr", 7, total=len(kept_tiles), unit="tiles")
            want_df = want_df_build
            df_str = df_str_build
            if inline_celpurify:
                df_stats = None
                t_df0 = time.perf_counter()
                if want_df:
                    df_stats = defringe_folder_gpu(
                        hr_dir=thr_dir,
                        out_hr_dir=thr_dir,
                        device=args.device,
                        strength=df_str,
                        batch_size=16,
                        resume=False,
                        hardlink_lr=False,
                    )
                dt_df = time.perf_counter() - t_df0
                tot_f_t = sum(temporal_t_hist.values())
                mean_t = (
                    sum(k * v for k, v in temporal_t_hist.items()) / tot_f_t
                    if tot_f_t > 0
                    else 0.0
                )
                tot_clean_s = inline_clean_sec + dt_df
                clean_stats = {
                    "backend": "celpurify",
                    "temporal_frames_max": temporal_frames,
                    "mean_temporal_T": round(mean_t, 2),
                    "temporal_T_histogram": {str(k): v for k, v in sorted(temporal_t_hist.items())},
                    "total": len(kept_tiles),
                    "cleaned": len(kept_tiles),
                    "inline_tiles_cleaned": inline_clean_tiles,
                    "whole_frame_context_tiles": len(kept_tiles),
                    "standalone_tiles": 0,
                    "color_matcher": color_matcher,
                    "use_bgcc": use_bgcc,
                    "defringe_enabled": want_df,
                    "defringe_strength": df_str,
                    "defringe_params": (df_stats["defringe_params"] if df_stats is not None else {}),
                    "celpurify_bgcc_sec": round(inline_clean_sec, 2),
                    "defringe_sec": round(dt_df, 2),
                    "elapsed_sec": round(tot_clean_s, 2),
                    "tiles_per_sec": round(inline_clean_tiles / max(1e-3, tot_clean_s), 2),
                }
                hr_cleaned = True
                telem.progress(len(kept_tiles), len(kept_tiles), rate=clean_stats["tiles_per_sec"], unit="tiles/s")
                cm_lbl = {"celcolor": "->CelColorV2.6", "bgcc": "->BGCCv4", "none": ""}.get(color_matcher, "")
                _log(
                    f"[7/7] Native GPU HR Clean (CelPurify-T V2 tile-temporal mean_T={mean_t:.2f}"
                    f"{cm_lbl}{'->OpticalDeFringeV6' if want_df else ''}): "
                    f"{len(kept_tiles)} kept ({inline_clean_tiles} inline) tiles "
                    f"in {tot_clean_s:.1f}s ({clean_stats['tiles_per_sec']:.1f} tiles/s)"
                )
            else:
                cleaner = models_bundle.get("cleaner") if models_bundle is not None else None
                if (
                    cleaner is None
                    or getattr(cleaner, "backend", None) != cleaner_backend
                    or getattr(cleaner, "color_matcher", None) != color_matcher
                ):
                    cleaner = CelEngineCleaner(
                        device=args.device,
                        tile_size=args.tile_size,
                        compile_models=not bool(getattr(args, "no_compile", False)),
                        defringe=want_df,
                        defringe_strength=df_str,
                        n_tiles_hint=(0 if models_bundle is not None else len(kept_tiles)),
                        backend=cleaner_backend,
                        celpurify_weights=celpurify_weights,
                        temporal_frames=temporal_frames,
                        use_bgcc=use_bgcc,
                        color_matcher=color_matcher,
                        celcolor_weights=celcolor_weights,
                    )
                    if models_bundle is not None:
                        models_bundle["cleaner"] = cleaner
                c_recs = [
                    {
                        "hr": thr_dir / tr["tile_file"],
                        "lr": tlr_dir / tr["tile_file"],
                        "out_hr": thr_dir / tr["tile_file"],
                        "out_lr": None,
                        "full_hr": hr_dir / tr["source_frame"],
                        "full_lr": lr_dir / tr["source_frame"],
                        "x": tr["x"],
                        "y": tr["y"],
                        "group": name_tag,
                    }
                    for tr in kept_tiles
                ]
                clean_stats = cleaner.clean_records(
                    c_recs, resume=False, batch_size=8, scale=args.scale,
                    defringe=want_df, defringe_strength=df_str,
                    on_progress=lambda d_n, tot_n, dt_c: telem.progress(d_n, tot_n, rate=d_n / max(1e-3, dt_c), unit="tiles/s", metrics={"cleaner_tps": round(d_n / max(1e-3, dt_c), 2)}),
                )
                hr_cleaned = True
                cm_lbl = {"celcolor": "->CelColorV2.6", "bgcc": "->BGCCv4", "none": ""}.get(color_matcher, "")
                _log(
                    f"[7/7] Native GPU HR Clean (Legacy GateRV3->FastPrism576{cm_lbl}{'->OpticalDeFringeV6' if want_df else ''}): "
                    f"{clean_stats['cleaned']} tiles ({clean_stats['whole_frame_context_tiles']} whole-frame halo) "
                    f"in {clean_stats['elapsed_sec']:.1f}s ({clean_stats['tiles_per_sec']:.1f} tiles/s)"
                )

        post_filter_stats = {"dropped_empty": 0, "dropped_credit_shift": 0, "dropped_credit_cap": 0, "kept_credit_aligned": 0}
        if not args.no_tiles and kept_tiles:
            t_pf = time.perf_counter()
            kept_tiles, post_filter_stats = filter_post_clean_tiles(
                kept_tiles,
                thr_dir,
                tlr_dir,
                min_clean_edge_dens=0.025,
                max_credit_res_p95=0.65,
                max_credit_tiles=2,
                remove_files=True,
            )
            n_anc = sum(1 for tr in kept_tiles if tr.get("is_clean_anchor", False))
            _log(
                f"      [HYGIENE] Post-clean filter ({time.perf_counter()-t_pf:.2f}s): kept {len(kept_tiles)} tiles "
                f"(empty -{post_filter_stats['dropped_empty']}, shifted_credit -{post_filter_stats['dropped_credit_shift']}, "
                f"credit_cap -{post_filter_stats['dropped_credit_cap']}, aligned_credit={post_filter_stats['kept_credit_aligned']}, "
                f"clean_anchors={n_anc})"
            )
            # Emit per-tile training metadata index (`dataset_index.jsonl`) for downstream SR trainers!
            idx_lines = []
            for tr in kept_tiles:
                row = {
                    "tile_file": tr["tile_file"],
                    "hr_rel": f"tiles_cleaned/hr/{tr['tile_file']}",
                    "lr_rel": f"tiles_cleaned/lr/{tr['tile_file']}",
                    "show": re.sub(r"(_ep\d+|_p\d+|_part\d+|_a$|_b$|_r$).*$", "", name_tag, flags=re.IGNORECASE),
                    "source": name_tag,
                    "analog": is_analog,
                    "lr_w": int(lr_crop[2]),
                    "lr_h": int(lr_crop[3]),
                    "tile_size": int(tr.get("tile_size", args.tile_size)),
                    "temporal_T": int(tr.get("temporal_T", 0)),
                    "tile_edge_ncc": tr.get("tile_edge_ncc", 0.0),
                    "res_mean_px": tr.get("res_mean_px", 0.0),
                    "res_p95_px": tr.get("res_p95_px", 0.0),
                    "cn_err_mean": tr.get("cn_err_mean", 0.0),
                    "cn_err_p98": tr.get("cn_err_p98", 0.0),
                    "edge_dens_clean": tr.get("edge_dens_clean", 0.0),
                    "flat_frac_clean": tr.get("flat_frac_clean", 0.0),
                    "bicubic_l1": tr.get("bicubic_l1", 0.0),
                    "bicubic_psnr": tr.get("bicubic_psnr", 0.0),
                    "lr_blockiness_8x8": tr.get("lr_blockiness_8x8", 1.0),
                    "luma_mean": tr.get("luma_mean", 0.0),
                    "luma_std": tr.get("luma_std", 0.0),
                    "q4_edge_density": tr.get("q4_edge_density", []),
                    "is_credit_text": tr.get("is_credit_text", False),
                    "is_clean_anchor": tr.get("is_clean_anchor", False),
                    "quality_score": tr.get("quality_score", 0.0),
                }
                idx_lines.append(json.dumps(row))
            (out / "dataset_index.jsonl").write_text("\n".join(idx_lines) + ("\n" if idx_lines else ""), encoding="utf-8")

        if args.contact_sheet and kept_tiles:
            _make_contact_sheet(kept_tiles, thr_dir, tlr_dir, out / "contact_sheet_v8.jpg", max_cells=16)

        dt = time.perf_counter() - t0
        manifest = {
            "status": "complete",
            "version": "celengine_v8",
            "hr_cleaned": hr_cleaned,
            "cleaner_stats": clean_stats,
            "config": {
                "hr_video": str(Path(args.hr_video).resolve()),
                "lr_video": str(Path(args.lr_video).resolve()),
                "scale": args.scale,
                "tile_size": args.tile_size,
                "tiles_per_frame": args.tiles_per_frame,
                "analog_mode": is_analog,
                "burst_radius": rad,
                "dedup_sim": args.dedup_sim,
                "hr_cleaned": hr_cleaned,
                "cleaner": cleaner_backend,
                "temporal_frames": temporal_frames,
                "precision": 0,
            },
            "hr_info": asdict(hr_meta),
            "lr_info": asdict(lr_meta),
            "hr_crop": {"x": hr_crop[0], "y": hr_crop[1], "width": hr_crop[2], "height": hr_crop[3]},
            "lr_crop": {"x": lr_crop[0], "y": lr_crop[1], "width": lr_crop[2], "height": lr_crop[3]},
            "potts_info": info,
            "burst_shifts_histogram": {str(k): v for k, v in sorted(burst_shifts_hist.items())},
            "lr_telecine_rescues": lr_rescues_count,
            "shots_matched": len(shots),
            "pairs_kept": len(kept_seqs),
            "tiles_before_dedup": len(all_tiles),
            "tiles_kept": len(kept_tiles),
            "tiles_dedup_dropped": n_dedup_dropped,
            "post_clean_filter": post_filter_stats,
            "rejected": rejected_counts,
            "mean_edge_ncc": round(float(np.mean([s["edge_ncc"] for s in kept_seqs])), 4) if kept_seqs else 0.0,
            "mean_bend_p99_px": round(float(np.mean([s["bend_p99_px"] for s in kept_seqs])), 4) if kept_seqs else 0.0,
            "mean_bend_p95_80_px": round(float(np.mean([s.get("bend_p95_80_px", 0.0) for s in kept_seqs])), 4) if kept_seqs else 0.0,
            "elapsed_sec": round(dt, 2),
            "sequences": kept_seqs,
            "tiles": kept_tiles,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        align_keep = {
            "source": name_tag,
            "generator": "celengine_v8",
            "kept": [s["file"] for s in kept_seqs],
            "set_aside": {},
            "exact_borders": True,
            "lines": {"zero_bend_analytical": True, "max_tile_res_p95": 1.05, "max_tile_cn_p98": 0.030},
        }
        (out / "align_keep.json").write_text(json.dumps(align_keep, indent=2), encoding="utf-8")
        telem.complete({
            "shots_matched": len(shots),
            "pairs_kept": len(kept_seqs),
            "tiles_kept": len(kept_tiles),
            "tiles_dedup_dropped": n_dedup_dropped,
            "lr_telecine_rescues": lr_rescues_count,
            "mean_edge_ncc": manifest["mean_edge_ncc"],
            "mean_bend_p99_px": manifest["mean_bend_p99_px"],
            "mean_bend_p95_80_px": manifest["mean_bend_p95_80_px"],
            "hr_cleaned": hr_cleaned,
            "rejected": rejected_counts,
        })
        _log(
            f"CelEngine V8 Build COMPLETE in {dt:.1f}s | pairs={len(kept_seqs)}/{len(shots)} | "
            f"tiles={len(kept_tiles)} (dedup -{n_dedup_dropped}, lr_rescues={lr_rescues_count}) | mean_ncc={manifest['mean_edge_ncc']:.3f} | "
            f"mean_bend99={manifest['mean_bend_p99_px']:.3f}px b95_80={manifest['mean_bend_p95_80_px']:.3f}px | rejected={rejected_counts} -> {out}"
        )
        return 0
    except Exception as exc:
        telem.fail(f"{type(exc).__name__}: {exc}")
        raise


def _cmd_bench(args):
    """ONE Reproducible CLI Command verifying ALL CelEngine V5 tables directly through production code!"""
    out = Path(args.out) if args.out else Path("bench_out")
    out.mkdir(parents=True, exist_ok=True)
    ex_dir = Path(args.root)
    if not ex_dir.is_dir():
        raise FileNotFoundError(
            f"Benchmark exports directory not found: {ex_dir}\n"
            f"Pass `--root <existing_exports_dir>` (or set CELENGINE_EXPORTS_DIR)."
        )
    dev = torch.device(args.device)

    print("=" * 100)
    print("CELENGINE V8 REPRODUCIBLE LIVE BENCHMARK SUITE (100% THROUGH PRODUCTION MODULES)")
    print("=" * 100)

    flow = SeaRaftFlow(device=dev, bf16=True, iters=3)
    dino = DinoV2Reg(device=dev, bf16=True)
    cn = ConvNeXtSmallBackbone(device=dev, bf16=True)
    aligner = CelEngineAligner(flow, dino, cn)
    # Warm up CUDA kernels so first source's ms/frame reflects true steady-state throughput!
    _dum = np.zeros((480, 640, 3), dtype=np.uint8)
    aligner.align_frame(_dum, _dum, target_hw=(480, 640), use_static_field=False, use_iclk=False, run_text_check=False)

    # ------------------------------------------------------------------
    # TABLE 1: 7-Source-Kind Live Aligner Head-to-Head vs Bendel RIFE!
    # ------------------------------------------------------------------
    print("\n[TABLE 1] V8 SPECTRAL-TRIHARMONIC WIENER-LCN TPS B-SPLINE ESM ALIGNER vs BENDEL RIFE ACROSS ALL 7 SOURCE KINDS (LIVE DECODED)")
    sources = [
        ("dp_ova_ep07", "Standard DVD", False),
        ("orange_road_ep11", "DVD (Re-export p2)", False),
        ("totoro_dvd", "16:9 Squeezed PAL", False),
        ("nausicaa_dvd_p2", "16:9 Squeezed NTSC", False),
        ("evangelion_sbs_ep01_a", "10-bit TV Capture", False),
        ("ako_ld", "LaserDisc", True),
        ("mononoke_vhs_r", "VHS Tape", True),
    ]
    print(f"  {'Source':22s} {'Kind':19s} {'Ref':3s} | {'V8 NCC':7s} {'Bend99':7s} {'Jacobian':11s} {'ms/fr':6s} | {'Bendel NCC':10s} {'Delta':7s}")
    print("  " + "-" * 100)
    t1_v5, t1_ref, t1_b99, t1_ms = [], [], [], []
    for src, kind, is_ana in sources:
        mp = ex_dir / src / "manifest.json"
        if not mp.exists():
            continue
        mj = json.loads(mp.read_text(encoding="utf-8"))
        ref_prec = f"p{mj.get('config', {}).get('precision', '?')}"
        hi, li, hc, lc = mj["hr_info"], mj["lr_info"], mj["hr_crop"], mj["lr_crop"]
        lr_meta = probe_video(li["path"])
        valid_seqs = [s for s in mj["sequences"] if (ex_dir / src / "aligned_full" / "hr" / f"seq_{s['sequence_index']:04d}_f000.png").exists()]
        picks = [valid_seqs[i] for i in np.linspace(0, len(valid_seqs) - 1, min(args.align_samples, len(valid_seqs))).astype(int)]

        s_v5, s_ref, s_b99, s_ms, jlo_l, jhi_l = [], [], [], [], [], []
        for s in picks:
            fn = f"seq_{s['sequence_index']:04d}_f000.png"
            hr_raw = fetch_frame_exact(hi["path"], s["hr_center"], hi["fps"], hi["width"], hi["height"], rgb=True, crop=(hc["x"], hc["y"], hc["width"], hc["height"]))
            lr_raw = fetch_frame_exact(li["path"], s["lr_center"], li["fps"], li["width"], li["height"], rgb=True, crop=(lc["x"], lc["y"], lc["width"], lc["height"]))
            if hr_raw is None or lr_raw is None:
                continue
            th, tw = lr_raw.shape[0] * 2, lr_raw.shape[1] * 2
            _, d = aligner.align_frame(hr_raw, lr_raw, target_hw=(th, tw), lr_sar=lr_meta.sar, is_analog=is_ana, use_static_field=False, use_iclk=True, run_text_check=False)

            ex_hr = cv2.cvtColor(cv2.imread(str(ex_dir / src / "aligned_full" / "hr" / fn)), cv2.COLOR_BGR2RGB)
            ex_lr = cv2.cvtColor(cv2.imread(str(ex_dir / src / "aligned_full" / "lr" / fn)), cv2.COLOR_BGR2RGB)
            ex_lru = cv2.resize(ex_lr, (ex_hr.shape[1], ex_hr.shape[0]), interpolation=cv2.INTER_CUBIC)
            gh = cv2.GaussianBlur(cv2.cvtColor(ex_hr, cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
            gl = cv2.GaussianBlur(cv2.cvtColor(ex_lru, cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
            eh = np.hypot(cv2.Sobel(gh, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gh, cv2.CV_32F, 0, 1, ksize=3))[16:-16, 16:-16].ravel()
            el = np.hypot(cv2.Sobel(gl, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gl, cv2.CV_32F, 0, 1, ksize=3))[16:-16, 16:-16].ravel()
            eh -= eh.mean(); el -= el.mean()
            rncc = float(np.dot(eh, el) / (np.linalg.norm(eh) * np.linalg.norm(el) + 1e-6))

            s_v5.append(d.edge_ncc); s_ref.append(rncc); s_b99.append(d.bend_p99_px); s_ms.append(d.elapsed_ms)
            jlo_l.append(d.jacobian_min); jhi_l.append(d.jacobian_max)
        if s_v5:
            m5, mr = float(np.mean(s_v5)), float(np.mean(s_ref))
            print(f"  {src:22s} {kind:19s} {ref_prec:3s} | {m5:7.3f} {np.mean(s_b99):6.3f}p {min(jlo_l):.2f}..{max(jhi_l):.2f} {np.mean(s_ms):6.1f} | {mr:10.3f} {m5-mr:+7.3f}")
            t1_v5.extend(s_v5); t1_ref.extend(s_ref); t1_b99.extend(s_b99); t1_ms.extend(s_ms)
    print("  " + "-" * 96)
    print(f"  OVERALL ({len(t1_v5)} live frames): V8 NCC={np.mean(t1_v5):.3f} vs Bendel={np.mean(t1_ref):.3f} ({np.mean(t1_v5)-np.mean(t1_ref):+.3f}) | "
          f"mean bend99={np.mean(t1_b99):.3f} px | mean={np.mean(t1_ms):.1f} ms/frame")

    # ------------------------------------------------------------------
    # TABLE 2: V8 +-4 Burst Symmetric-Wiener Peak-Box + Ghost-Guard Exact-Frame Lock!
    # ------------------------------------------------------------------
    print("\n[TABLE 2] V8 +-4 BURST SYMMETRIC-WIENER PEAK-BOX + GHOST-GUARD EXACT-FRAME LOCK & TELECINE BLEND REJECTION")
    mp_or = ex_dir / "orange_road_ep11" / "manifest.json"
    if mp_or.exists():
        mj = json.loads(mp_or.read_text(encoding="utf-8"))
        hi, li, hc, lc = mj["hr_info"], mj["lr_info"], mj["hr_crop"], mj["lr_crop"]
        valid_s = [s for s in mj["sequences"] if (ex_dir / "orange_road_ep11" / "aligned_full" / "hr" / f"seq_{s['sequence_index']:04d}_f000.png").exists()]
        picks = [valid_s[i] for i in np.linspace(5, len(valid_s) - 6, min(15, len(valid_s) - 10)).astype(int)]
        clean_ok = wrong_tested = wrong_recovered = wrong_rejected = blend_rejected = blend_tested = 0
        for s in picks:
            hc_i, lc_i = s["hr_center"], s["lr_center"]
            burst = fetch_frames_parallel(hi["path"], list(range(hc_i - 4, hc_i + 5)), rgb=True, crop=(hc["x"], hc["y"], hc["width"], hc["height"]))
            lr_f = fetch_frame_exact(li["path"], lc_i, li["fps"], li["width"], li["height"], rgb=True, crop=(lc["x"], lc["y"], lc["width"], lc["height"]))
            if lr_f is None or hc_i not in burst:
                continue
            th, tw = lr_f.shape[0] * 2, lr_f.shape[1] * 2
            _, diag, maps = aligner.align_frame(burst[hc_i], lr_f, target_hw=(th, tw), use_static_field=False, use_iclk=True, run_text_check=False, return_maps=True)
            if not diag.accepted:
                continue
            bl_clean = select_exact_burst_frame_gpu(burst, hc_i, lr_f, maps.grid_norm, cn, dev)
            # Check clean acceptance (same drawing as hc_i -> pixel diff < 2.0 OR index within +-1!)
            same_as_gt = float(np.abs(burst[bl_clean.best_hr_idx].astype(np.float32) - burst[hc_i].astype(np.float32)).mean()) < 2.0
            if bl_clean.accepted and (abs(bl_clean.best_hr_idx - hc_i) <= 1 or same_as_gt):
                clean_ok += 1
            # Test 1: Planted wrong initial pick (find a genuinely DIFFERENT drawing inside +-3 burst!)
            diff_cands = [k for k in burst if abs(k - hc_i) >= 2 and float(np.abs(burst[k].astype(np.float32) - burst[hc_i].astype(np.float32)).mean()) > 2.5]
            if diff_cands:
                wrong_tested += 1
                bad_init = diff_cands[0]
                bl_off = select_exact_burst_frame_gpu(burst, bad_init, lr_f, maps.grid_norm, cn, dev)
                rec_diff = float(np.abs(burst[bl_off.best_hr_idx].astype(np.float32) - burst[hc_i].astype(np.float32)).mean())
                if bl_off.accepted and (abs(bl_off.best_hr_idx - hc_i) <= 1 or rec_diff < 2.0):
                    wrong_recovered += 1
                elif not bl_off.accepted:
                    wrong_rejected += 1
            # Test 2: Real-LR 50/50 telecine blend on moving shots!
            if bl_clean.n_unique_drawings >= 2:
                f0 = burst[bl_clean.best_hr_idx]
                f_other = max(burst.values(), key=lambda x: float(np.abs(x.astype(np.float32) - f0.astype(np.float32)).mean()))
                if float(np.abs(f_other.astype(np.float32) - f0.astype(np.float32)).mean()) > 4.0:
                    lr_f2 = fetch_frame_exact(li["path"], lc_i + (2 if bl_clean.best_hr_idx <= hc_i else -2), li["fps"], li["width"], li["height"], rgb=True, crop=(lc["x"], lc["y"], lc["width"], lc["height"]))
                    if lr_f2 is not None and float(np.abs(lr_f2.astype(np.float32) - lr_f.astype(np.float32)).mean()) > 3.5:
                        blend_tested += 1
                        lr_blend = (0.5 * lr_f.astype(np.float32) + 0.5 * lr_f2.astype(np.float32)).astype(np.uint8)
                        bl_b = select_exact_burst_frame_gpu(burst, hc_i, lr_blend, maps.grid_norm, cn, dev)
                        if not bl_b.accepted:
                            blend_rejected += 1
        print(f"  Clean Exact Pairs Accepted:       {clean_ok}/{len(picks)}")
        print(f"  Planted Wrong-Drawing Handled:    {wrong_recovered + wrong_rejected}/{wrong_tested} (exact recovered={wrong_recovered}, rejected={wrong_rejected})")
        print(f"  Real-LR 50/50 Telecine Blends:    {blend_rejected}/{blend_tested} rejected!")

    # ------------------------------------------------------------------
    # TABLE 3: V5 Unilateral Text Detector on Orange Road Hard Cases!
    # ------------------------------------------------------------------
    print("\n[TABLE 3] V5 COLOR-AGNOSTIC UNILATERAL TEXT DETECTOR (ORANGE ROAD 2026-12-04 OPUS HARD CASES)")
    or_idx_p = ex_dir.parent / "review" / "orange_road" / "index.json"
    or_ss_p = ex_dir.parent / "review" / "orange_road" / "subtitle_split_2026-12-04.json"
    if or_idx_p.exists() and or_ss_p.exists():
        by_id = {int(c["i"]): c for c in json.loads(or_idx_p.read_text(encoding="utf-8"))}
        ss = json.loads(or_ss_p.read_text(encoding="utf-8"))
        tgroups = [
            ("Missed Short/Top/Green Subs", [64, 164, 176, 338, 358, 463, 702]),
            ("Standard Burned-In Subs (40)", ss["subtitle_cells"][:40]),
            ("Clean Restored Negatives (94)", [2, 4, 6, 14, 16, 19, 20, 22, 23, 27, 32, 33, 34, 35, 38, 39, 40, 42, 48, 50,
                                               51, 58, 59, 62, 66, 67, 69, 73, 75, 83, 87, 89, 94, 98, 102, 103, 105, 106, 108, 109,
                                               185, 191, 199, 200, 205, 206, 207, 208, 209, 214, 218, 224, 226, 244, 245, 247,
                                               412, 418, 431, 432, 435, 437, 447, 457, 462, 466, 473, 482, 485, 487, 488, 494,
                                               599, 600, 601, 602, 608, 609, 629, 630, 649, 653, 658, 660, 662, 672, 673, 684, 685, 699, 701, 709, 716, 732]),
        ]
        for gname, ids in tgroups:
            hits = tot = 0
            scs = []
            for cid in ids:
                c = by_id[cid]
                src, fn = c["source"], c["frame"]
                base = ex_dir / (src if (ex_dir / src).exists() else (src[:-2] if src.endswith("_r") else src + "_r"))
                for sub in ("aligned_full", "removed_bad/aligned_full"):
                    hp, lp = base / sub / "hr" / fn, base / sub / "lr" / fn
                    if hp.exists() and lp.exists():
                        hr = cv2.cvtColor(cv2.imread(str(hp)), cv2.COLOR_BGR2RGB)
                        lr = cv2.cvtColor(cv2.imread(str(lp)), cv2.COLOR_BGR2RGB)
                        sc, _, _ = detect_unilateral_text_v5(hr, lr, dev)
                        scs.append(sc); tot += 1
                        if sc >= 1.50: hits += 1
                        break
            print(f"  {gname:32s}: {hits:2d}/{tot:2d} ({100.0*hits/max(1,tot):5.1f}%) | min={min(scs):.3f} med={np.median(scs):.3f} max={max(scs):.3f}")

    # ------------------------------------------------------------------
    # TABLE 4: Live Production V5 QC End-to-End Verification on Sample Sources!
    # ------------------------------------------------------------------
    print("\n[TABLE 4] V5 PRODUCTION QC LIVE SWEEP VERIFICATION (DVD / LaserDisc / VHS)")
    qc_srcs = [s for s in ("dp_ova_ep07", "ako_ld", "mononoke_vhs_r") if (ex_dir / s / "manifest.json").exists()]
    if qc_srcs:
        run_qc_v5(qc_srcs, ex_dir=ex_dir, out_dir=out / "qc_live", limit=15, workers=10, gpu_batch=8, device=args.device)

    print("\n" + "=" * 100)
    print(f"CelEngine V8 Live Benchmark Suite COMPLETE -> {out}")
    print("=" * 100)
    return 0


def _cmd_batch(args):
    """Unattended multi-show / multi-episode batch re-exporter reusing ONE shared GPU model bundle across all jobs!

    Writes real-time `<out_root>/batch_status.json`, `<out_root>/batch_events.jsonl`, and incremental `batch_summary.csv`.
    Fault-isolated per job: one bad video records its exact error and continues remaining jobs cleanly!
    """
    import csv
    jobs = json.loads(Path(args.jobs_json).read_text(encoding="utf-8"))
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    b_telem = BatchTelemetry(out_root, [j["name"] for j in jobs])
    models_bundle = None
    rows = []

    def _write_csv():
        with open(out_root / "batch_summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["name", "status", "shots", "pairs", "tiles", "ncc", "bend99", "hr_cleaned", "sec", "error"])
            w.writeheader(); w.writerows(rows)

    for i, job in enumerate(jobs):
        name = job["name"]
        if not getattr(args, "json_log", False):
            print(f"\n=== BATCH [{i+1}/{len(jobs)}] {name} ===", flush=True)
        out_job = out_root / name
        if args.resume and (out_job / "manifest.json").exists():
            try:
                old_m = json.loads((out_job / "manifest.json").read_text(encoding="utf-8"))
                if old_m.get("status") == "complete" and old_m.get("version") in ("celengine_v7", "celengine_v8") and (not args.clean or old_m.get("hr_cleaned", False)):
                    if not getattr(args, "json_log", False):
                        print(f"[RESUME] Skipping already-complete build -> {out_job} ({old_m.get('tiles_kept', 0)} tiles, hr_cleaned={old_m.get('hr_cleaned', False)})", flush=True)
                    b_telem.mark_done(name, old_m, resumed=True)
                    rows.append({
                        "name": name, "status": "resumed", "shots": old_m["shots_matched"], "pairs": old_m["pairs_kept"],
                        "tiles": old_m["tiles_kept"], "ncc": old_m["mean_edge_ncc"], "bend99": old_m["mean_bend_p99_px"],
                        "hr_cleaned": bool(old_m.get("hr_cleaned", False)), "sec": old_m["elapsed_sec"], "error": "",
                    })
                    _write_csv()
                    continue
            except Exception:
                pass
        if models_bundle is None:
            dino = DinoV2Reg(device=args.device, bf16=True)
            flow = SeaRaftFlow(device=args.device, bf16=True, iters=3)
            cn = ConvNeXtSmallBackbone(device=args.device, bf16=True)
            models_bundle = {"dino": dino, "flow": flow, "cn": cn, "aligner": CelEngineAligner(flow, dino, cn)}
        b_args = argparse.Namespace(
            hr_video=job["hr_video"],
            lr_video=job["lr_video"],
            out=str(out_job),
            name=name,
            analog=bool(job.get("analog", False)),
            scale=int(job.get("scale", args.scale)),
            tile_size=int(job.get("tile_size", args.tile_size)),
            tiles_per_frame=int(job.get("tiles_per_frame", args.tiles_per_frame)),
            burst_radius=int(job.get("burst_radius", args.burst_radius)),
            dedup_sim=float(args.dedup_sim),
            max_shots=int(job.get("max_shots", args.max_shots)),
            no_auto_crop=bool(job.get("no_auto_crop", False)),
            no_tiles=False,
            no_dedup=bool(args.no_dedup),
            no_nvdec=bool(args.no_nvdec),
            clean=bool(args.clean),
            cleaner=str(getattr(args, "cleaner", "celpurify")),
            temporal_frames=int(getattr(args, "temporal_frames", 9)),
            celpurify_weights=getattr(args, "celpurify_weights", None),
            color_matcher=str(getattr(args, "color_matcher", "celcolor")),
            celcolor_weights=getattr(args, "celcolor_weights", None),
            no_bgcc=bool(getattr(args, "no_bgcc", False)),
            no_compile=bool(args.no_compile),
            no_defringe=bool(getattr(args, "no_defringe", False)),
            defringe_strength=float(getattr(args, "defringe_strength", 0.80)),
            contact_sheet=bool(args.contact_sheet),
            resume=bool(args.resume),
            json_log=bool(getattr(args, "json_log", False)),
            device=args.device,
        )
        try:
            rc = _cmd_build(b_args, models_bundle=models_bundle, batch_telemetry_hook=lambda st, _nm=name: b_telem.update_job(_nm, st))
            mp = out_job / "manifest.json"
            if rc == 0 and mp.exists():
                m = json.loads(mp.read_text(encoding="utf-8"))
                b_telem.mark_done(name, m, resumed=False)
                rows.append({
                    "name": name, "status": "ok", "shots": m["shots_matched"], "pairs": m["pairs_kept"],
                    "tiles": m["tiles_kept"], "ncc": m["mean_edge_ncc"], "bend99": m["mean_bend_p99_px"],
                    "hr_cleaned": bool(m.get("hr_cleaned", False)), "sec": m["elapsed_sec"], "error": "",
                })
            else:
                b_telem.mark_error(name, f"rc={rc}")
                rows.append({"name": name, "status": f"err_{rc}", "shots": 0, "pairs": 0, "tiles": 0, "ncc": 0, "bend99": 0, "hr_cleaned": False, "sec": 0, "error": f"rc={rc}"})
        except Exception as exc:
            err_s = f"{type(exc).__name__}: {exc}"
            print(f"[BATCH ERROR] {name}: {err_s}", flush=True)
            b_telem.mark_error(name, err_s)
            rows.append({"name": name, "status": "error", "shots": 0, "pairs": 0, "tiles": 0, "ncc": 0, "bend99": 0, "hr_cleaned": False, "sec": 0, "error": err_s})
        _write_csv()

    b_telem.finish()
    _write_csv()
    n_err = sum(1 for r in rows if r["status"] not in ("ok", "resumed"))
    print(f"\nBatch COMPLETE: {len(rows)-n_err}/{len(rows)} ok ({n_err} errors) -> {out_root / 'batch_status.json'}", flush=True)
    return 0 if n_err == 0 else 2


def _cmd_collect(args):
    """Assemble final clean training dataset (`hr/` + `lr/`) across all exported shows with Cross-Episode GPU DINOv2 Dedup
    and optional Native GPU HR Cleaning (runs ONLY on unique post-dedup surviving tiles, zero double-cleaning!).

    Recommended full-library workflow:
      1. `celengine_cli.py batch jobs.json --out-root exports --resume`   (fast export, no wasted OP/ED cleaning)
      2. `celengine_cli.py collect --input exports --out final_ds --clean --hardlink --resume`
         -> Dedup cross-episode OP/ED FIRST, then clean ONLY unique tiles with +32px real halo + Whole-Frame Grid-Free BGCCv4!
    """
    import re, shutil
    in_root = Path(args.input)
    out_dir = Path(args.out)
    val_split = max(0.0, min(0.45, float(getattr(args, "val_split", 0.0))))
    if val_split > 0.0:
        hr_out, lr_out = out_dir / "train" / "hr", out_dir / "train" / "lr"
        val_hr_out, val_lr_out = out_dir / "val" / "hr", out_dir / "val" / "lr"
        val_hr_out.mkdir(parents=True, exist_ok=True)
        val_lr_out.mkdir(parents=True, exist_ok=True)
    else:
        hr_out, lr_out = out_dir / "hr", out_dir / "lr"
        val_hr_out = val_lr_out = None
    hr_out.mkdir(parents=True, exist_ok=True)
    lr_out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    telem = JobTelemetry(out_dir, f"collect:{in_root.name}", stages_total=2 if args.clean else 1, json_stdout=bool(getattr(args, "json_log", False)))
    telem.start_stage("cross_ep_dedup", 1, total=1, unit="shows")
    dino = DinoV2Reg(device=args.device, bf16=True)

    # Group source folders by show prefix (e.g. orange_road_ep01..19 -> "orange_road") for fast cross-episode OP/ED dedup!
    show_re = re.compile(r"(_ep\d+|_p\d+|_part\d+|_a$|_b$|_r$).*$", re.IGNORECASE)
    tile_re = re.compile(r"(?:^|__)(seq_\d+_f\d+)__x(\d+)_y(\d+)\.png$", re.IGNORECASE)
    by_show: dict[str, list[Path]] = {}
    for d in sorted(in_root.iterdir()):
        if d.is_dir() and (d / "tiles_cleaned" / "hr").is_dir():
            sh = show_re.sub("", d.name)
            by_show.setdefault(sh, []).append(d)

    total_in = total_kept = total_dup = 0
    per_show_stats = {}
    clean_queue: list[dict] = []
    all_kept_records: list[dict] = []

    for sh, dirs in sorted(by_show.items()):
        # Gather all tiles + quality scores + full-frame coordinates across every episode of this show
        recs = []
        for d in dirs:
            qmap = {}
            tmeta = {}
            trec_full = {}
            ep_cleaned = False
            ep_analog = False
            ep_lr_w, ep_lr_h = 720, 480
            mp = d / "manifest.json"
            if mp.exists():
                m = json.loads(mp.read_text(encoding="utf-8"))
                ep_cleaned = bool(m.get("hr_cleaned", False))
                ep_analog = bool(m.get("config", {}).get("analog_mode", False))
                lc = m.get("lr_crop") or m.get("lr_info") or {}
                ep_lr_w = int(lc.get("width", 720))
                ep_lr_h = int(lc.get("height", 480))
                for tr in m.get("tiles", []):
                    tf = tr["tile_file"]
                    qmap[tf] = float(tr.get("tile_edge_ncc", 0.8)) - 0.15 * float(tr.get("res_p95_px", 0.5))
                    tmeta[tf] = (tr.get("source_frame"), tr.get("x"), tr.get("y"))
                    trec_full[tf] = tr
            af_dir = d / "aligned_full"
            has_af = (af_dir / "hr").is_dir() and (af_dir / "lr").is_dir()
            for hp in sorted((d / "tiles_cleaned" / "hr").glob("*.png")):
                lp = d / "tiles_cleaned" / "lr" / hp.name
                if not lp.exists():
                    continue
                f_hr = f_lr = None
                tx = ty = None
                if has_af:
                    if hp.name in tmeta and tmeta[hp.name][0]:
                        sf, tx, ty = tmeta[hp.name]
                        cand_h, cand_l = af_dir / "hr" / sf, af_dir / "lr" / sf
                        if cand_h.exists() and cand_l.exists():
                            f_hr, f_lr = cand_h, cand_l
                    else:
                        mm = tile_re.search(hp.name)
                        if mm:
                            sf = mm.group(1) + ".png"
                            cand_h, cand_l = af_dir / "hr" / sf, af_dir / "lr" / sf
                            if cand_h.exists() and cand_l.exists():
                                f_hr, f_lr = cand_h, cand_l
                                tx, ty = int(mm.group(2)), int(mm.group(3))
                recs.append({
                    "hr": hp, "lr": lp, "name": hp.name, "q": qmap.get(hp.name, 0.8),
                    "ep_cleaned": ep_cleaned, "ep_name": d.name, "show": sh,
                    "analog": ep_analog, "lr_w": ep_lr_w, "lr_h": ep_lr_h,
                    "tr_meta": trec_full.get(hp.name, {}),
                    "full_hr": f_hr, "full_lr": f_lr, "x": tx, "y": ty,
                })
        if not recs:
            continue
        total_in += len(recs)
        recs.sort(key=lambda r: r["q"], reverse=True)

        # Hybrid GPU DINOv2 + 64-bit DCT pHash cross-episode OP/ED/flashback deduplication!
        kept_i, d_stats = hybrid_dedup_indices_gpu(
            hr_paths=[r["hr"] for r in recs],
            dino=dino,
            sim_threshold=float(args.dedup_sim),
            batch_size=128,
        )

        n_dup = len(recs) - len(kept_i)
        total_kept += len(kept_i)
        total_dup += n_dup
        per_show_stats[sh] = {
            "episodes": len(dirs), "tiles_in": len(recs), "tiles_kept": len(kept_i),
            "cross_ep_dups": n_dup, "dedup_breakdown": d_stats,
        }
        for k in kept_i:
            all_kept_records.append(recs[k])
        print(
            f"  {sh:24s} ({len(dirs):2d} eps): kept {len(kept_i):5d}/{len(recs):5d} tiles "
            f"(dropped {n_dup:4d}: dino={d_stats['dropped_dino']}, phash={d_stats['dropped_phash_same']}+{d_stats['dropped_phash_dihed']})",
            flush=True,
        )

    # Strictly episode/show-disjoint train/val assignment + cross-split zero-leakage verification!
    val_ep_set: set[str] = set()
    val_leakage_dropped = 0
    if val_split > 0.0 and all_kept_records:
        ep_counts: dict[str, int] = {}
        ep_show: dict[str, str] = {}
        for r in all_kept_records:
            en = r["ep_name"]
            ep_counts[en] = ep_counts.get(en, 0) + 1
            ep_show[en] = r["show"]
        # Prefer holding out whole episodes from multi-episode shows, or whole shows if single-episode
        by_sh_eps: dict[str, list[str]] = {}
        for en, sh in ep_show.items():
            by_sh_eps.setdefault(sh, []).append(en)
        target_val = max(1, int(round(len(all_kept_records) * val_split)))
        cur_val = 0
        # First pass: hold out last episode of multi-episode shows until target reached
        for sh in sorted(by_sh_eps.keys()):
            eps = sorted(by_sh_eps[sh])
            if len(eps) >= 2 and cur_val < target_val:
                pick = eps[-1]
                val_ep_set.add(pick)
                cur_val += ep_counts[pick]
        # Second pass: if still below target, hold out smallest remaining shows/episodes
        if cur_val < target_val:
            rem_eps = [en for en in sorted(ep_counts.keys(), key=lambda e: ep_counts[e]) if en not in val_ep_set]
            for en in rem_eps:
                if cur_val >= target_val or len(val_ep_set) >= len(ep_counts) - 1:
                    break
                val_ep_set.add(en)
                cur_val += ep_counts[en]

        tr_recs = [r for r in all_kept_records if r["ep_name"] not in val_ep_set]
        va_recs = [r for r in all_kept_records if r["ep_name"] in val_ep_set]
        if tr_recs and va_recs:
            leaked_vi = verify_disjoint_split_gpu(
                [r["hr"] for r in tr_recs],
                [r["hr"] for r in va_recs],
                dino=dino,
            )
            if leaked_vi:
                leaked_set = set(leaked_vi)
                val_leakage_dropped = len(leaked_set)
                va_recs = [r for i, r in enumerate(va_recs) if i not in leaked_set]
                all_kept_records = tr_recs + va_recs
                total_kept = len(all_kept_records)
            print(
                f"  [VAL-SPLIT] Episode-disjoint split: train={len(tr_recs)} val={len(va_recs)} "
                f"(val_episodes={sorted(val_ep_set)}, cross_split_leaks_removed={val_leakage_dropped})",
                flush=True,
            )
        elif len(ep_counts) < 2:
            print("  [VAL-SPLIT] Only 1 episode/source found; keeping all tiles in train/ (need >=2 for episode-disjoint val).", flush=True)

    ep_kept_counts: dict[str, int] = {}
    for r in all_kept_records:
        en = r["ep_name"]
        ep_kept_counts[en] = ep_kept_counts.get(en, 0) + 1

    for r in all_kept_records:
        is_val = r["ep_name"] in val_ep_set
        r["split"] = "val" if is_val else "train"
        dst_h = (val_hr_out if is_val and val_hr_out is not None else hr_out) / r["name"]
        dst_l = (val_lr_out if is_val and val_lr_out is not None else lr_out) / r["name"]
        r["dst_h"], r["dst_l"] = dst_h, dst_l
        if args.clean:
            grp_key = r["ep_name"] if ep_kept_counts.get(r["ep_name"], 0) >= 8 else r["show"]
            clean_queue.append({
                "hr": r["hr"], "lr": r["lr"], "out_hr": dst_h, "out_lr": dst_l,
                "full_hr": r["full_hr"], "full_lr": r["full_lr"], "x": r["x"], "y": r["y"],
                "already_cleaned": r["ep_cleaned"],
                "group": grp_key,
            })
        else:
            if args.hardlink:
                for src_f, dst_f in ((r["hr"], dst_h), (r["lr"], dst_l)):
                    if not dst_f.exists():
                        try:
                            dst_f.hardlink_to(src_f)
                        except OSError:
                            shutil.copy2(src_f, dst_f)
            else:
                for src_f, dst_f in ((r["hr"], dst_h), (r["lr"], dst_l)):
                    if not (args.resume and dst_f.exists()):
                        shutil.copy2(src_f, dst_f)

    clean_stats = None
    if args.clean and clean_queue:
        telem.start_stage("clean_hr", 2, total=len(clean_queue), unit="tiles")
        # Release DINOv2 before compiling/running cleaner so full VRAM & L2 are free!
        del dino
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Lazy cleaner instantiation: skip 20-25s GPU model init if EVERY tile is already resumed or pre-cleaned!
        def _link_or_copy_fast(src: Path, dst: Path):
            if src.resolve() == dst.resolve() or dst.exists():
                return
            dst.parent.mkdir(parents=True, exist_ok=True)
            if args.hardlink:
                try:
                    dst.hardlink_to(src)
                    return
                except OSError:
                    pass
            shutil.copy2(src, dst)

        need_gpu = any(
            not (bool(args.resume) and r["out_hr"].exists() and r["out_hr"].stat().st_size >= 1024)
            and not r.get("already_cleaned", False)
            for r in clean_queue
        )
        if not need_gpu:
            t_fast = time.perf_counter()
            n_skip_f = n_reused_f = 0
            for r in clean_queue:
                if bool(args.resume) and r["out_hr"].exists() and r["out_hr"].stat().st_size >= 1024:
                    _link_or_copy_fast(r["lr"], r["out_lr"])
                    n_skip_f += 1
                else:
                    _link_or_copy_fast(r["hr"], r["out_hr"])
                    _link_or_copy_fast(r["lr"], r["out_lr"])
                    n_reused_f += 1
            prev_dfp = {}
            prev_dm = out_dir / "dataset_manifest.json"
            if prev_dm.exists():
                try:
                    prev_dfp = json.loads(prev_dm.read_text(encoding="utf-8")).get("cleaner_stats", {}).get("defringe_params", {})
                except Exception:
                    prev_dfp = {}
            clean_stats = {
                "total": len(clean_queue), "cleaned": 0, "reused_already_cleaned": n_reused_f,
                "skipped_resume": n_skip_f, "whole_frame_context_tiles": 0, "standalone_tiles": 0,
                "defringe_enabled": not bool(getattr(args, "no_defringe", False)),
                "defringe_params": prev_dfp, "elapsed_sec": round(time.perf_counter() - t_fast, 2), "tiles_per_sec": 0.0,
            }
        else:
            want_df = not bool(getattr(args, "no_defringe", False))
            df_str = float(getattr(args, "defringe_strength", 0.80))
            cm_co, cw_co = _resolve_color_matcher(args)
            cleaner = CelEngineCleaner(
                device=args.device,
                tile_size=args.tile_size,
                compile_models=not bool(args.no_compile),
                defringe=want_df,
                defringe_strength=df_str,
                n_tiles_hint=len(clean_queue),
                backend=str(getattr(args, "cleaner", "celpurify")),
                celpurify_weights=getattr(args, "celpurify_weights", None),
                temporal_frames=int(getattr(args, "temporal_frames", 9)),
                use_bgcc=(cm_co != "none"),
                color_matcher=cm_co,
                celcolor_weights=cw_co,
            )
            clean_stats = cleaner.clean_records(
                clean_queue,
                resume=bool(args.resume),
                batch_size=8,
                hardlink_lr=bool(args.hardlink),
                defringe=want_df,
                defringe_strength=df_str,
                on_progress=lambda d_n, tot_n, dt_c: telem.progress(d_n, tot_n, rate=d_n / max(1e-3, dt_c), unit="tiles/s", metrics={"cleaner_tps": round(d_n / max(1e-3, dt_c), 2)}),
            )
        print(
            f"  [CLEAN] Cleaned {clean_stats['cleaned']} tiles ({clean_stats['whole_frame_context_tiles']} whole-frame halo, "
            f"{clean_stats['reused_already_cleaned']} reused already-cleaned, {clean_stats['skipped_resume']} resumed) "
            f"in {clean_stats['elapsed_sec']:.1f}s ({clean_stats['tiles_per_sec']:.1f} tiles/s)",
            flush=True,
        )

    # Build unified dataset_index.jsonl with LinMix <=4x capped show balancing + NTIRE area_weight + paired quality priors!
    if all_kept_records:
        show_counts: dict[str, int] = {}
        for r in all_kept_records:
            show_counts[r["show"]] = show_counts.get(r["show"], 0) + 1
        mean_sh = float(np.mean(list(show_counts.values())))
        raw_areas = [math.sqrt(max(1.0, float(r["lr_w"] * r["lr_h"]))) for r in all_kept_records]
        mean_area = float(np.mean(raw_areas))

        def _enrich_collect_row(item: tuple[dict, float]) -> dict:
            r, raw_a = item
            tm = dict(r.get("tr_meta") or {})
            newly_cleaned = bool(args.clean and not r.get("ep_cleaned", False))
            if newly_cleaned or "edge_dens_clean" not in tm or "quality_score" not in tm:
                hp = r["dst_h"] if r["dst_h"].exists() else r["hr"]
                lp = r["dst_l"] if r["dst_l"].exists() else r["lr"]
                hb = cv2.imread(str(hp), cv2.IMREAD_COLOR)
                lb = cv2.imread(str(lp), cv2.IMREAD_COLOR)
                if hb is not None and lb is not None:
                    tm.update(compute_tile_quality_metrics(cv2.cvtColor(hb, cv2.COLOR_BGR2RGB), cv2.cvtColor(lb, cv2.COLOR_BGR2RGB), tm))
            area_w = raw_a / max(1e-6, mean_area)
            # LinMix <=4-pass repetition cap: inverse show balance strictly clamped to [0.25, 4.0]!
            sh_w = float(np.clip(mean_sh / max(1.0, float(show_counts[r["show"]])), 0.25, 4.0))
            return {
                "tile_file": r["name"],
                "hr_rel": str(r["dst_h"].relative_to(out_dir)).replace("\\", "/"),
                "lr_rel": str(r["dst_l"].relative_to(out_dir)).replace("\\", "/"),
                "split": r["split"],
                "show": r["show"],
                "episode": r["ep_name"],
                "analog": bool(r["analog"]),
                "lr_w": int(r["lr_w"]),
                "lr_h": int(r["lr_h"]),
                "temporal_T": int(tm.get("temporal_T", 0)),
                "tile_edge_ncc": float(tm.get("tile_edge_ncc", 0.0)),
                "res_p95_px": float(tm.get("res_p95_px", 0.0)),
                "cn_err_p98": float(tm.get("cn_err_p98", 0.0)),
                "edge_dens_clean": float(tm.get("edge_dens_clean", 0.0)),
                "flat_frac_clean": float(tm.get("flat_frac_clean", 0.0)),
                "bicubic_l1": float(tm.get("bicubic_l1", 0.0)),
                "bicubic_psnr": float(tm.get("bicubic_psnr", 0.0)),
                "lr_blockiness_8x8": float(tm.get("lr_blockiness_8x8", 1.0)),
                "q4_edge_density": tm.get("q4_edge_density", []),
                "is_credit_text": bool(tm.get("is_credit_text", False)),
                "is_clean_anchor": bool(tm.get("is_clean_anchor", False)),
                "quality_score": float(tm.get("quality_score", 0.0)),
                "area_weight": round(area_w, 4),
                "show_balance_weight": round(sh_w, 4),
                "_raw_w": area_w * sh_w,
            }

        with ThreadPoolExecutor(max_workers=8) as ex:
            idx_rows = list(ex.map(_enrich_collect_row, zip(all_kept_records, raw_areas)))
        mean_rw = float(np.mean([x["_raw_w"] for x in idx_rows]))
        out_lines = []
        for row in idx_rows:
            row["sample_weight"] = round(min(4.0, row.pop("_raw_w") / max(1e-6, mean_rw)), 4)
            out_lines.append(json.dumps(row))
        (out_dir / "dataset_index.jsonl").write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    dt = time.perf_counter() - t0
    summary = {
        "version": "celengine_v8",
        "hr_cleaned": bool(args.clean),
        "cleaner_stats": clean_stats,
        "elapsed_sec": round(dt, 2),
        "dedup_sim": args.dedup_sim,
        "val_split": val_split,
        "val_episodes": sorted(val_ep_set),
        "val_leakage_dropped": val_leakage_dropped,
        "total_tiles_in": total_in,
        "total_tiles_kept": total_kept,
        "total_cross_ep_dups_dropped": total_dup,
        "shows": per_show_stats,
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    telem.complete({"total_tiles_in": total_in, "total_tiles_kept": total_kept, "cross_ep_dups_dropped": total_dup, "hr_cleaned": bool(args.clean)})
    print(f"CelEngine V8 Collect COMPLETE in {dt:.1f}s | {total_kept}/{total_in} clean deduplicated tiles (hr_cleaned={bool(args.clean)}) -> {out_dir}")
    return 0


def _cmd_clean(args):
    """Standalone Native GPU HR Cleaner: Portable CelPurify-T V2 -> Whole-Frame CelColor V2.6 -> V6.0 Surgical Optical De-Fringe.

    Accepts either:
      - An episode export folder containing `tiles_cleaned/{hr,lr}` (auto-detects `aligned_full/`!)
      - A tiles folder containing `hr/` and `lr/` (auto-detects sibling `../aligned_full/` if present!)
    Outputs strictly 512x512 cleaned HR tiles to `<out>/hr/` and untouched 256x256 LR tiles to `<out>/lr/` (unless `--hr-only`).
    """
    in_dir = Path(args.input_dir)
    out_dir = Path(args.out)

    if (in_dir / "tiles_cleaned" / "hr").is_dir() and (in_dir / "tiles_cleaned" / "lr").is_dir():
        hr_dir, lr_dir = in_dir / "tiles_cleaned" / "hr", in_dir / "tiles_cleaned" / "lr"
        auto_af = in_dir / "aligned_full"
    elif (in_dir / "hr").is_dir() and (in_dir / "lr").is_dir():
        hr_dir, lr_dir = in_dir / "hr", in_dir / "lr"
        auto_af = in_dir.parent / "aligned_full"
    else:
        print(f"ERROR: Could not find hr/ & lr/ (or tiles_cleaned/hr & lr) under {in_dir}")
        return 1

    af_dir = Path(args.aligned_full) if args.aligned_full else (auto_af if (auto_af / "hr").is_dir() and (auto_af / "lr").is_dir() else None)
    if args.no_whole_frame:
        af_dir = None

    telem = JobTelemetry(out_dir, f"clean:{in_dir.name}", stages_total=1, json_stdout=bool(getattr(args, "json_log", False)))
    n_clean_pngs = len(list(hr_dir.glob("*.png")))
    telem.start_stage("clean_hr", 1, total=n_clean_pngs, unit="tiles")
    want_df = not bool(getattr(args, "no_defringe", False))
    df_str = float(getattr(args, "defringe_strength", 0.80))
    cm_cl, cw_cl = _resolve_color_matcher(args)
    cleaner = CelEngineCleaner(
        device=args.device,
        tile_size=args.tile_size,
        compile_models=not bool(args.no_compile),
        defringe=want_df,
        defringe_strength=df_str,
        n_tiles_hint=n_clean_pngs,
        backend=str(getattr(args, "cleaner", "celpurify")),
        celpurify_weights=getattr(args, "celpurify_weights", None),
        temporal_frames=int(getattr(args, "temporal_frames", 9)),
        use_bgcc=(cm_cl != "none"),
        color_matcher=cm_cl,
        celcolor_weights=cw_cl,
    )
    out_hr = out_dir / "hr"
    out_lr = None if args.hr_only else (out_dir / "lr")
    stats = cleaner.clean_folder(
        hr_dir=hr_dir,
        lr_dir=lr_dir,
        out_hr_dir=out_hr,
        out_lr_dir=out_lr,
        aligned_full_dir=af_dir,
        resume=bool(args.resume),
        batch_size=int(args.batch),
        hardlink_lr=bool(args.hardlink),
        defringe=want_df,
        defringe_strength=df_str,
        on_progress=lambda d_n, tot_n, dt_c: telem.progress(d_n, tot_n, rate=d_n / max(1e-3, dt_c), unit="tiles/s", metrics={"cleaner_tps": round(d_n / max(1e-3, dt_c), 2)}),
    )
    telem.complete({"hr_cleaned": True, **stats})
    print(
        f"CelEngine V8 Clean COMPLETE in {stats['elapsed_sec']:.1f}s | "
        f"cleaned={stats['cleaned']}/{stats['total']} ({stats['tiles_per_sec']:.1f} tiles/s) | "
        f"whole_frame_halo={stats['whole_frame_context_tiles']} standalone={stats['standalone_tiles']} skipped={stats['skipped_resume']} -> {out_dir}",
        flush=True,
    )
    return 0


def _cmd_defringe(args):
    """Standalone GPU Surgical Optical De-Fringe & De-Rim on already-cleaned HR tile folders (0s model load!).

    Auto-groups multi-show folders by `prefix__`, calibrates per-show optical parameters on GPU (~0.35s/show),
    fixes BOTH asymmetric RGB plane shifts AND symmetric warm-brown 35mm/Prism line rims, leaves Green 100%
    untouched, and hardlinks/copies clean shows untouched (`0.000%` pixels modified)!
    """
    in_dir = Path(args.input_dir)
    out_dir = Path(args.out)
    if (in_dir / "hr").is_dir():
        hr_dir = in_dir / "hr"
        lr_dir = (in_dir / "lr") if (in_dir / "lr").is_dir() else None
    elif (in_dir / "tiles_cleaned" / "hr").is_dir():
        hr_dir = in_dir / "tiles_cleaned" / "hr"
        lr_dir = (in_dir / "tiles_cleaned" / "lr") if (in_dir / "tiles_cleaned" / "lr").is_dir() else None
    else:
        hr_dir = in_dir
        lr_dir = None

    out_hr = out_dir / "hr" if lr_dir is not None and not args.hr_only else out_dir
    out_lr = (out_dir / "lr") if (lr_dir is not None and not args.hr_only) else None
    stats = defringe_folder_gpu(
        hr_dir=hr_dir,
        out_hr_dir=out_hr,
        lr_dir=lr_dir,
        out_lr_dir=out_lr,
        device=args.device,
        strength=float(args.strength),
        batch_size=int(args.batch),
        resume=bool(args.resume),
        hardlink_lr=bool(args.hardlink),
    )
    (out_dir / "defringe_manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        f"CelEngine V8 Optical De-Fringe COMPLETE in {stats['elapsed_sec']:.1f}s | "
        f"defringed={stats['defringed']} clean_passthrough={stats['clean_passthrough']} skipped={stats['skipped_resume']} "
        f"({stats['tiles_per_sec']:.1f} tiles/s) -> {out_dir}",
        flush=True,
    )
    return 0


_LLM_GUIDE_TEMPLATE = """# CELENGINE V8 -- LLM OPERATIONAL SPEC
python: {python_cmd}
cli:    {cli_path}

## INVARIANTS
- Output tiles: HR=512x512 RGB PNG, LR=256x256 RGB PNG (1:1 identical filenames; also supports `--tile-size 768` -> 768x768 HR / 384x384 LR).
- Every `build` and `collect` emits `dataset_index.jsonl` with per-tile alignment, clean edge density, LR blockiness, `is_clean_anchor`, `quality_score`, `area_weight`, and `sample_weight` (capped <=4.0x).
- Always run Python with `-I`. Always pass `--resume` on unattended batches/collects.
- Zero double-cleaning: `manifest.json["hr_cleaned"]=true` is auto-checked by `collect --clean`.
- Feed RAW videos directly (MKV/MP4/AVI/TS/M2TS/MOV/WEBM) -- NEVER pre-crop/deinterlace/FPS-convert:
  auto-handles pillarbox/letterbox crop, squeezed 16:9 PAL/NTSC SAR/DAR, VFR PTS seek,
  mixed 23.976/25/29.97 FPS slope, 10-bit H.264/HEVC, split films, eyecatches, LaserDisc & VHS.
- Set `"analog": true` (or `--analog`) for LaserDisc/VHS/tape (auto-detected if LR name matches vhs|laserdisc|_ld|tape).
- Default HR cleaning (`--clean` / `clean`) is 100% self-contained (CelPurify-T V2 -> Whole-Frame CelColor V2.6 -> V6.0 Surgical Optical De-Fringe) with ZERO external VSR-Dataset-Creator dependency;
  VSR-Dataset-Creator is only needed if opting into `--cleaner legacy` or `--color-matcher bgcc`.

## AUTONOMOUS MULTI-SHOW / MULTI-FORMAT PIPELINE (RECOMMENDED FOR DOZENS OF VIDEOS)
# 1. Queue shows/formats into one validated jobs.json (repeat with --append):
  queue --out jobs.json --hr-dir <BD_DIR> --lr-dir <DVD_DIR> --show <slug>
  queue --out jobs.json --append --pair film_ld "<BD.mkv>" "<LD.mkv>" --analog
  queue --out jobs.json --append --from-manifests <existing_exports_root>

# 2. Run unattended batch export (shared GPU models, fault-isolated per job, auto-resume):
  batch jobs.json --out-root <EXPORTS_DIR> --resume [--contact-sheet]
  # Omit --clean on multi-episode batch so cross-episode OP/ED duplicates are dropped BEFORE cleaning!

# 3. Cross-episode OP/ED hybrid DINOv2+pHash dedup + optional episode-disjoint --val-split + Native GPU HR Clean ONLY unique surviving tiles:
  collect --input <EXPORTS_DIR> --out <FINAL_DS> --clean --hardlink --resume [--val-split 0.10]
  # Outputs: <FINAL_DS>/hr/ & lr/ (or train/ + val/ with --val-split), dataset_manifest.json, dataset_index.jsonl

## SINGLE MOVIE / SINGLE EPISODE ONE-SHOT
  build "<HR_VIDEO>" "<LR_VIDEO>" --out <OUT_DIR> --name <slug> [--analog] --clean --contact-sheet --resume

## STANDALONE GPU CLEANER & OPTICAL DE-FRINGE
  # Full GPU clean (CelPurify-T V2 -> Whole-Frame CelColor V2.6 -> V6.0 Surgical Optical De-Fringe):
  clean <episode_or_tiles_dir> --out <OUT_DIR> --hardlink --resume [--color-matcher celcolor|bgcc|none] [--no-defringe] [--defringe-strength 0.80]
  # Optical de-fringe + de-halation ONLY on already-cleaned HR tile folders (0s model load, ~250 tiles/s, clean shows pass through untouched):
  defringe <cleaned_dataset_dir> --out <OUT_DIR> --hardlink --resume [--strength 0.80]

## LIVE OBSERVABILITY (RUN ANYTIME DURING BACKGROUND RUNS)
  status <EXPORTS_DIR_OR_JOB_DIR> [--json] [--tail-events 10]
  # Atomic telemetry files updated every ~2.5s & on every stage transition:
  #   <EXPORTS_DIR>/batch_status.json   (all queued/running/complete/error jobs + totals)
  #   <EXPORTS_DIR>/batch_events.jsonl  (append-only batch lifecycle JSONL)
  #   <OUT_DIR>/status.json             (stage 1..7, done/total, %, rate, ETA, NCC, bend99, rejects)
  #   <OUT_DIR>/pipeline.jsonl          (append-only per-stage & progress JSONL)
  #   <OUT_DIR>/manifest.json           (final per-shot & per-tile diagnostics)

## JOBS.JSON SCHEMA
[{{"name":"show_ep01","hr_video":"/path/to/ep01_bd.mkv","lr_video":"/path/to/ep01_dvd.mkv","analog":false}}]
# Optional per-job keys: scale(2), tile_size(512), tiles_per_frame(3), burst_radius(4), max_shots(0), no_auto_crop(false)

## SUBCOMMANDS
  guide    [--json]               Print this LLM operational spec
  queue    --out <jobs.json> ...  Auto-match & ffprobe-validate multi-format video pairs into jobs.json
  build    <hr> <lr> --out <dir>  Full single-pair build (+ optional --clean, --json-log)
  batch    <jobs.json> --out-root Unattended multi-show queue runner (shared models/cleaner, fault-isolated)
  collect  --input <dir> --out    Cross-episode OP/ED dedup + optional --clean (includes auto GPU optical de-fringe)
  clean    <in_dir> --out <dir>   Standalone GPU cleaner + Stage 3.5 optical de-fringe (auto-detects aligned_full/)
  defringe <in_dir> --out <dir>   Standalone GPU optical de-fringe + warm-rim fix only (no Denoise/Prism/BGCC)
  status   <dir> [--json]         Live per-show/episode/stage telemetry inspector
  match    <hr> <lr> --out <dir>  Temporal scan + Potts-Jump DP only
  qc       <srcs|--all> --out     Unified V5 GPU QC sweep
  bench    --root <dir> [--out]   Live production benchmark verification suite

## GUARDRAILS
- Never pass --no-compile for >100 tiles (persistent Triton disk cache reloads once -> 15+ tiles/s).
- Pass --json-log on build/batch/collect/clean for pure JSONL stdout streaming.
- On job error in batch: inspect `status <out_root> --json`, fix bad input, re-run same `batch --resume`.
"""


def _cmd_guide(args):
    python_cmd = f"{sys.executable} -I"
    cli_path = str(Path(__file__).resolve())
    guide_text = _LLM_GUIDE_TEMPLATE.format(python_cmd=python_cmd, cli_path=cli_path)
    if args.json:
        payload = {
            "version": "celengine_v8",
            "python": python_cmd,
            "cli": cli_path,
            "invariants": {"hr_tile_px": 512, "lr_tile_px": 256, "no_double_clean_key": "hr_cleaned", "isolated_flag": "-I"},
            "recommended_library_flow": [
                "queue --out jobs.json --hr-dir <BD_DIR> --lr-dir <LR_DIR> --show <slug>",
                "batch jobs.json --out-root <EXPORTS> --resume",
                "collect --input <EXPORTS> --out <FINAL_DS> --clean --hardlink --resume",
            ],
            "single_run_flow": "build <HR> <LR> --out <DIR> --name <slug> [--analog] --clean --contact-sheet --resume",
            "status_cmd": "status <EXPORTS_OR_JOB_DIR> --json",
            "guide_text": guide_text,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(guide_text)
    return 0


_VIDEO_EXTS = {".mkv", ".mp4", ".avi", ".ts", ".m2ts", ".mov", ".webm", ".m4v", ".mpg", ".mpeg", ".vob"}


def _extract_ep_key(stem: str) -> str | None:
    s = re.sub(r"\[[^\]]*\]|\([^\)]*\)", " ", stem)
    for pat in (
        r"[sS]\d+\s*[eE](\d{1,3})",
        r"(?:ep|episode|e|part|pt|ova|vol)[\s._-]*(\d{1,3})\b",
        r"(?:^|[\s._-])(\d{1,3})(?:[\s._-]|$)",
    ):
        m = re.search(pat, s, re.IGNORECASE)
        if m:
            return f"{int(m.group(1)):02d}"
    return None


def _cmd_queue(args):
    """Build & ffprobe-validate a multi-format JSON batch queue from --pair, --hr-dir/--lr-dir, or --from-manifests."""
    out_p = Path(args.out)
    jobs: list[dict] = []
    if args.append and out_p.exists():
        jobs = json.loads(out_p.read_text(encoding="utf-8"))
    existing_names = {j["name"] for j in jobs}

    def _add_job(name: str, hr_p: str, lr_p: str, force_analog: bool = False):
        hp, lp = Path(hr_p), Path(lr_p)
        if not hp.exists() or not lp.exists():
            print(f"  [SKIP MISSING] {name}: hr_exists={hp.exists()} lr_exists={lp.exists()}", flush=True)
            return
        if name in existing_names:
            print(f"  [SKIP DUP NAME] {name}", flush=True)
            return
        is_ana = bool(force_analog or any(k in lp.name.lower() for k in ("vhs", "laserdisc", "_ld", " ld", "tape")))
        hm, lm = probe_video(str(hp)), probe_video(str(lp))
        entry = {
            "name": name,
            "hr_video": str(hp.resolve()),
            "lr_video": str(lp.resolve()),
            "analog": is_ana,
        }
        jobs.append(entry)
        existing_names.add(name)
        print(
            f"  [OK] {name:26s} | HR {hm.width}x{hm.height}@{hm.fps:.2f} {hm.codec}/{hm.pix_fmt} "
            f"| LR {lm.width}x{lm.height}@{lm.fps:.2f} SAR={lm.sar:.3f} analog={is_ana}",
            flush=True,
        )

    for nm, hp, lp in (args.pair or []):
        _add_job(nm, hp, lp, force_analog=bool(args.analog))

    if args.hr_dir and args.lr_dir:
        hdir, ldir = Path(args.hr_dir), Path(args.lr_dir)
        h_vids = sorted(p for p in hdir.iterdir() if p.is_file() and p.suffix.lower() in _VIDEO_EXTS)
        l_vids = sorted(p for p in ldir.iterdir() if p.is_file() and p.suffix.lower() in _VIDEO_EXTS)
        show = args.show or re.sub(r"[^a-z0-9]+", "_", hdir.name.lower()).strip("_")[:24]
        h_by_ep = {k: p for p in h_vids if (k := _extract_ep_key(p.stem)) is not None}
        l_by_ep = {k: p for p in l_vids if (k := _extract_ep_key(p.stem)) is not None}
        common_eps = sorted(set(h_by_ep) & set(l_by_ep))
        if common_eps:
            for ep in common_eps:
                _add_job(f"{show}_ep{ep}", str(h_by_ep[ep]), str(l_by_ep[ep]), force_analog=bool(args.analog))
        elif len(h_vids) == len(l_vids) and h_vids:
            for idx, (hp, lp) in enumerate(zip(h_vids, l_vids), 1):
                _add_job(f"{show}_ep{idx:02d}", str(hp), str(lp), force_analog=bool(args.analog))
        else:
            print(f"  [WARN] Could not auto-match {len(h_vids)} HR vs {len(l_vids)} LR files in {hdir} / {ldir}", flush=True)

    if args.from_manifests:
        root_m = Path(args.from_manifests)
        for d in sorted(root_m.iterdir()):
            mp = d / "manifest.json"
            if d.is_dir() and mp.exists():
                m = json.loads(mp.read_text(encoding="utf-8"))
                cfg = m.get("config", {})
                hp = cfg.get("hr_video") or m.get("hr_info", {}).get("path")
                lp = cfg.get("lr_video") or m.get("lr_info", {}).get("path")
                if hp and lp:
                    _add_job(d.name, hp, lp, force_analog=bool(cfg.get("analog_mode", False)))

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    print(f"Queue SAVED: {len(jobs)} validated jobs -> {out_p}", flush=True)
    return 0


def _cmd_status(args):
    """Inspect live structured status across a batch root, single build dir, or collect output."""
    target = Path(args.path)
    info = inspect_status(target)
    if args.tail_events > 0:
        for ev_name in ("batch_events.jsonl", "pipeline.jsonl"):
            ep = target / ev_name
            if ep.exists():
                lines = [ln for ln in ep.read_text(encoding="utf-8").splitlines() if ln.strip()]
                info["tail_events"] = [json.loads(ln) for ln in lines[-args.tail_events :]]
                break
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(format_status_table(info))
        if info.get("tail_events"):
            print(f"\n  Last {len(info['tail_events'])} events:")
            for ev in info["tail_events"]:
                ev_t = ev.get("event", "")
                ts = ev.get("ts", "")
                if "stage" in ev:
                    print(f"    {ts} {ev_t:14s} job={ev.get('job','')} stage={ev.get('stage','')} {ev.get('done','')}/{ev.get('total','')} ({ev.get('pct','')}%) {ev.get('rate','')} {ev.get('unit','')}")
                else:
                    extra = " ".join(f"{k}={v}" for k, v in ev.items() if k not in ("ts", "event") and v not in ("", None))
                    print(f"    {ts} {ev_t:14s} {extra}")
    return 0


def main():
    p = argparse.ArgumentParser(
        description="CelEngine V8 -- End-to-End GPU-Native Anime Dataset Engine (run `celengine_cli.py guide` for LLM operational spec)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_g = sub.add_parser("guide", help="Print compact LLM-oriented operational spec, schemas & autonomous batch workflows")
    p_g.add_argument("--json", action="store_true", help="Emit machine-readable JSON spec")
    p_g.set_defaults(func=_cmd_guide)

    p_q = sub.add_parser("queue", help="Build & ffprobe-validate a multi-format JSON batch queue (pairs, dirs, or existing manifests)")
    p_q.add_argument("--out", required=True, help="Output jobs.json path")
    p_q.add_argument("--pair", nargs=3, action="append", metavar=("NAME", "HR_VIDEO", "LR_VIDEO"), help="Add one explicit (name, hr, lr) pair (repeatable)")
    p_q.add_argument("--hr-dir", default=None, help="Directory of HR episodes to auto-match against --lr-dir")
    p_q.add_argument("--lr-dir", default=None, help="Directory of LR episodes to auto-match against --hr-dir")
    p_q.add_argument("--show", default=None, help="Show name prefix for --hr-dir/--lr-dir jobs")
    p_q.add_argument("--from-manifests", default=None, help="Import all pairs from an existing exports/ folder containing */manifest.json")
    p_q.add_argument("--analog", action="store_true", help="Mark newly added jobs as analog (LD/VHS/tape)")
    p_q.add_argument("--append", action="store_true", help="Append to existing --out jobs.json instead of overwriting")
    p_q.set_defaults(func=_cmd_queue)

    p_st = sub.add_parser("status", help="Inspect live per-show / per-episode / per-stage pipeline status & metrics")
    p_st.add_argument("path", help="Batch --out-root, single build --out dir, or collect --out dir")
    p_st.add_argument("--json", action="store_true", help="Emit raw structured JSON")
    p_st.add_argument("--tail-events", type=int, default=0, help="Also display last N JSONL pipeline events")
    p_st.set_defaults(func=_cmd_status)

    p_qc = sub.add_parser("qc", help="Single-mode maximum-accuracy, minimum-FP V5 GPU QC engine (CRC <=2% FP)")
    p_qc.add_argument("sources", nargs="*", help="Source names under --root")
    p_qc.add_argument("--all", action="store_true", help="Scan all sources under --root")
    p_qc.add_argument("--root", default=str(EX_DEFAULT))
    p_qc.add_argument("--out", default=str(OUT_DEFAULT))
    p_qc.add_argument("--workers", type=int, default=12)
    p_qc.add_argument("--batch", type=int, default=8)
    p_qc.add_argument("--limit", type=int, default=0)
    p_qc.add_argument("--raw", action="store_true")
    p_qc.add_argument("--sheet", default=None)
    p_qc.add_argument("--summary-csv", default=None)
    p_qc.add_argument("--move-bad", action="store_true")
    p_qc.add_argument("--device", default="cuda")
    p_qc.set_defaults(func=_cmd_qc)

    p_m = sub.add_parser("match", help="Temporal matching only (scale_cuda NVDEC + Slope-Aware Potts-Jump DP)")
    p_m.add_argument("hr_video")
    p_m.add_argument("lr_video")
    p_m.add_argument("--out", required=True)
    p_m.add_argument("--max-shots", type=int, default=0)
    p_m.add_argument("--no-auto-crop", action="store_true")
    p_m.add_argument("--no-nvdec", action="store_true")
    p_m.add_argument("--device", default="cuda")
    p_m.set_defaults(func=_cmd_match)

    p_b = sub.add_parser("build", help="Full V8 end-to-end pipeline: Multi-NVDEC Scan -> 2-Pass VFR DP -> Raw-NV12 Bursts -> Joint Rescue + Ghost Guard -> Wiener-LCN Align -> GPU Tiler")
    p_b.add_argument("hr_video")
    p_b.add_argument("lr_video")
    p_b.add_argument("--out", required=True)
    p_b.add_argument("--name", default=None, help="Dataset prefix for tile filenames (defaults to output dir name)")
    p_b.add_argument("--analog", action="store_true", help="Force analog VHS/LD 1D scanline TBC & bow profile")
    p_b.add_argument("--scale", type=int, default=2)
    p_b.add_argument("--tile-size", type=int, default=512)
    p_b.add_argument("--tiles-per-frame", type=int, default=3)
    p_b.add_argument("--burst-radius", type=int, default=4, help="Blu-ray burst half-width for exact +-0 drawing lock (default 4)")
    p_b.add_argument("--dedup-sim", type=float, default=0.980, help="Hybrid GPU DINOv2 + 64-bit DCT pHash dedup cosine threshold (default 0.980)")
    p_b.add_argument("--max-shots", type=int, default=0)
    p_b.add_argument("--no-auto-crop", action="store_true")
    p_b.add_argument("--no-tiles", action="store_true")
    p_b.add_argument("--no-dedup", action="store_true")
    p_b.add_argument("--no-nvdec", action="store_true")
    p_b.add_argument("--clean", action="store_true", help="Run native GPU HR Cleaner (default: CelPurify-T V2 tile-temporal T<=9 -> CelColor V2.6 -> OpticalDeFringe V6)")
    p_b.add_argument("--cleaner", choices=["celpurify", "legacy"], default="celpurify", help="HR cleaner backend: 'celpurify' (default, 3.83M T<=9) or 'legacy' (GateRV3+FastPrism576)")
    p_b.add_argument("--temporal-frames", type=int, choices=[1, 3, 5, 7, 9], default=9, help="Max surrounding HR frames used per tile in CelPurify-T V2 (default 9)")
    p_b.add_argument("--celpurify-weights", default=None, help="Optional custom CelPurify-T V2 weights path (.safetensors/.pt)")
    p_b.add_argument("--color-matcher", choices=["celcolor", "bgcc", "none"], default="celcolor", help="Color matcher: 'celcolor' (default portable CelColor V2.6), 'bgcc' (legacy BGCCv4), or 'none'")
    p_b.add_argument("--celcolor-weights", default=None, help="Optional custom CelColor V2.6 weights path (.safetensors/.pt)")
    p_b.add_argument("--no-bgcc", action="store_true", help="Deprecated alias for --color-matcher none")
    p_b.add_argument("--no-defringe", action="store_true", help="Disable automatic Stage 3.5 GPU V6.0 surgical optical de-fringe during --clean")
    p_b.add_argument("--defringe-strength", type=float, default=0.80, help="Optical de-fringe & de-halation strength (default 0.80)")
    p_b.add_argument("--no-compile", action="store_true", help="Disable Triton CUDA-Graph compilation for cleaner (faster startup for tiny test runs)")
    p_b.add_argument("--contact-sheet", action="store_true", help="Save 1:1 + 3x Outline-Only visual inspection contact_sheet_v8.jpg")
    p_b.add_argument("--resume", action="store_true", help="Skip if output manifest.json is already complete")
    p_b.add_argument("--json-log", action="store_true", help="Stream structured JSONL progress events to stdout")
    p_b.add_argument("--device", default="cuda")
    p_b.set_defaults(func=_cmd_build)

    p_ba = sub.add_parser("batch", help="Unattended multi-show / multi-episode batch re-export from JSON job list")
    p_ba.add_argument("jobs_json", help="JSON array of {name, hr_video, lr_video, analog?}")
    p_ba.add_argument("--out-root", required=True)
    p_ba.add_argument("--scale", type=int, default=2)
    p_ba.add_argument("--tile-size", type=int, default=512)
    p_ba.add_argument("--tiles-per-frame", type=int, default=3)
    p_ba.add_argument("--burst-radius", type=int, default=4)
    p_ba.add_argument("--dedup-sim", type=float, default=0.980)
    p_ba.add_argument("--max-shots", type=int, default=0)
    p_ba.add_argument("--no-dedup", action="store_true")
    p_ba.add_argument("--no-nvdec", action="store_true")
    p_ba.add_argument("--clean", action="store_true", help="Run native GPU HR Cleaner inside each job (shares ONE cleaner across all jobs)")
    p_ba.add_argument("--cleaner", choices=["celpurify", "legacy"], default="celpurify")
    p_ba.add_argument("--temporal-frames", type=int, choices=[1, 3, 5, 7, 9], default=9)
    p_ba.add_argument("--celpurify-weights", default=None)
    p_ba.add_argument("--color-matcher", choices=["celcolor", "bgcc", "none"], default="celcolor")
    p_ba.add_argument("--celcolor-weights", default=None)
    p_ba.add_argument("--no-bgcc", action="store_true")
    p_ba.add_argument("--no-defringe", action="store_true", help="Disable Stage 3.5 optical de-fringe during --clean")
    p_ba.add_argument("--defringe-strength", type=float, default=0.80)
    p_ba.add_argument("--no-compile", action="store_true")
    p_ba.add_argument("--contact-sheet", action="store_true")
    p_ba.add_argument("--resume", action="store_true")
    p_ba.add_argument("--json-log", action="store_true", help="Stream structured JSONL progress events to stdout")
    p_ba.add_argument("--device", default="cuda")
    p_ba.set_defaults(func=_cmd_batch)

    p_co = sub.add_parser("collect", help="Assemble final dataset (hr/ + lr/) with cross-episode GPU DINOv2 OP/ED dedup & optional native GPU HR clean")
    p_co.add_argument("--input", required=True, help="Root folder of CelEngine V5 exported shows/episodes")
    p_co.add_argument("--out", required=True, help="Final training dataset directory (writes hr/, lr/, dataset_manifest.json)")
    p_co.add_argument("--dedup-sim", type=float, default=0.980, help="Hybrid DINOv2 + DCT pHash cross-episode dedup threshold")
    p_co.add_argument("--val-split", type=float, default=0.0, help="Optional episode/show-disjoint validation split fraction (e.g. 0.10) with zero-leakage check")
    p_co.add_argument("--clean", action="store_true", help="Clean surviving unique tiles with native GPU HR Cleaner (default: CelPurify-T V2 -> CelColor V2.6 -> OpticalDeFringe V6)")
    p_co.add_argument("--cleaner", choices=["celpurify", "legacy"], default="celpurify")
    p_co.add_argument("--temporal-frames", type=int, choices=[1, 3, 5, 7, 9], default=9)
    p_co.add_argument("--celpurify-weights", default=None)
    p_co.add_argument("--color-matcher", choices=["celcolor", "bgcc", "none"], default="celcolor")
    p_co.add_argument("--celcolor-weights", default=None)
    p_co.add_argument("--no-bgcc", action="store_true")
    p_co.add_argument("--no-defringe", action="store_true", help="Disable Stage 3.5 optical de-fringe during --clean")
    p_co.add_argument("--defringe-strength", type=float, default=0.80)
    p_co.add_argument("--no-compile", action="store_true")
    p_co.add_argument("--tile-size", type=int, default=512)
    p_co.add_argument("--hardlink", action="store_true", help="Hardlink LR (and already-cleaned HR) PNGs instead of copying (instant, zero extra disk space)")
    p_co.add_argument("--resume", action="store_true", help="Skip tiles already written in --out/hr")
    p_co.add_argument("--json-log", action="store_true")
    p_co.add_argument("--device", default="cuda")
    p_co.set_defaults(func=_cmd_collect)

    p_cl = sub.add_parser("clean", help="Standalone Native GPU HR Cleaner (default: CelPurify-T V2 -> Whole-Frame CelColor V2.6 -> OpticalDeFringe V6)")
    p_cl.add_argument("input_dir", help="Episode dir (containing tiles_cleaned/) OR tile dir (containing hr/ and lr/)")
    p_cl.add_argument("--out", required=True, help="Output directory (writes 512x512 hr/ and untouched 256x256 lr/)")
    p_cl.add_argument("--cleaner", choices=["celpurify", "legacy"], default="celpurify")
    p_cl.add_argument("--temporal-frames", type=int, choices=[1, 3, 5, 7, 9], default=9)
    p_cl.add_argument("--celpurify-weights", default=None)
    p_cl.add_argument("--color-matcher", choices=["celcolor", "bgcc", "none"], default="celcolor")
    p_cl.add_argument("--celcolor-weights", default=None)
    p_cl.add_argument("--no-bgcc", action="store_true")
    p_cl.add_argument("--aligned-full", default=None, help="Optional explicit aligned_full/ dir for +32px real halo + whole-frame color context (auto-detected if omitted)")
    p_cl.add_argument("--no-whole-frame", action="store_true", help="Disable auto-detected aligned_full/ whole-frame context (use standalone 512x512 reflect-pad mode)")
    p_cl.add_argument("--tile-size", type=int, default=512)
    p_cl.add_argument("--batch", type=int, default=8)
    p_cl.add_argument("--hr-only", action="store_true", help="Write only cleaned hr/ (do not copy/hardlink lr/)")
    p_cl.add_argument("--hardlink", action="store_true", help="Hardlink untouched 256x256 lr/ PNGs instead of copying")
    p_cl.add_argument("--resume", action="store_true", help="Skip already-cleaned tiles in --out/hr")
    p_cl.add_argument("--no-compile", action="store_true")
    p_cl.add_argument("--no-defringe", action="store_true", help="Disable Stage 3.5 optical de-fringe & de-halation")
    p_cl.add_argument("--defringe-strength", type=float, default=0.80)
    p_cl.add_argument("--json-log", action="store_true")
    p_cl.add_argument("--device", default="cuda")
    p_cl.set_defaults(func=_cmd_clean)

    p_df = sub.add_parser("defringe", help="Standalone GPU V6.0 Surgical Optical De-Fringe & De-Halation on already-cleaned HR tiles (0s model load)")
    p_df.add_argument("input_dir", help="Dataset dir (hr/ + lr/) or HR tile dir")
    p_df.add_argument("--out", required=True, help="Output directory")
    p_df.add_argument("--strength", type=float, default=0.80, help="Subtlety strength (default 0.80)")
    p_df.add_argument("--batch", type=int, default=16)
    p_df.add_argument("--hr-only", action="store_true")
    p_df.add_argument("--hardlink", action="store_true", help="Hardlink LR and clean-passthrough HR tiles")
    p_df.add_argument("--resume", action="store_true")
    p_df.add_argument("--device", default="cuda")
    p_df.set_defaults(func=_cmd_defringe)

    p_bn = sub.add_parser("bench", help="ONE reproducible command printing all live V5 benchmarks through production code")
    p_bn.add_argument("--root", default=str(EX_DEFAULT))
    p_bn.add_argument("--out", default=None)
    p_bn.add_argument("--align-samples", type=int, default=5)
    p_bn.add_argument("--device", default="cuda")
    p_bn.set_defaults(func=_cmd_bench)

    args = p.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
