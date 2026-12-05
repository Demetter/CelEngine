"""CelEngine V7 — End-to-End 2025-2026 GPU-Native Anime Restoration Dataset Engine.

Complete pipeline from raw videos -> clean, deduplicated, zero-bend, exact-frame training tiles:
  1. Decoder V7 (`decoder.py`): Multi-NVDEC parallel IDR-keyframe scan (2,492 fps) + keyframe-split streaming bursts.
  2. Matcher V7 (`matcher.py`): Hybrid 2-pass Piecewise-VFR Potts DP (3x-6x faster) + Symmetric-Wiener Peak-Box Joint (HR +-4, LR +-1) Telecine-Rescue Burst Lock.
  3. Aligner V7 (`aligner.py`): Continuum Spectral-Triharmonic LCN Exact-Adjoint TPS B-Spline ESM + H_title FFT Fast-Path + 56-knot Joint 1D Analog TBC.
  4. Smart Tiler & Dedup V7 (`tiler.py`): True post-align GPU Smart Tiler (0.4 ms) + GPU DINOv2 Perceptual Dedup.
  5. Native HR Cleaner (`cleaner.py` + `defringe.py`): GateRV3 -> FastPrism576 (+32px real halo) -> Whole-Frame BGCCv4 -> Luminance-Locked C-inf Optical De-Fringe.
  6. Unified QC (`qc.py`): ROI-UNB Tight-Box Local-Z ConvNeXt+DINOv2-504+SEA-RAFT+Native-1x CRC Engine + 47/47 Text Detector.
"""
__version__ = "7.0.0"

from .aligner import AlignDiagnostics, AlignMaps, CelEngineAligner
from .cleaner import CelEngineCleaner, WholeFrameColorContext, defringe_folder_gpu, extract_context_patch_rgb
from .decoder import (
    VideoMeta,
    detect_content_crop,
    fetch_burst_single,
    fetch_frame_exact,
    fetch_frames_parallel,
    probe_video,
    read_keyframe_index,
    should_use_keyframe_segment_decode,
    stream_keyframe_segmented_frames,
)
from .defringe import OpticalDeFringeParams, apply_optical_defringe_batch_gpu, calibrate_optical_defringe_gpu
from .matcher import (
    BurstLockResult,
    MatchedShot,
    ScanData,
    match_shots_precise,
    scan_pair_parallel_gpu,
    select_exact_burst_frame_gpu,
    select_exact_joint_burst_gpu,
    solve_potts_offset_path,
    verify_decoded_against_scan,
)
from .models import ConvNeXtSmallBackbone, DinoV2Reg, SeaRaftFlow, detect_unilateral_text_v5
from .qc import run_qc_v5
from .telemetry import BatchTelemetry, JobTelemetry, format_status_table, inspect_status
from .tiler import SmartTileSpec, dedup_tiles_gpu, place_smart_tiles

__all__ = [
    "__version__",
    "AlignDiagnostics",
    "AlignMaps",
    "BatchTelemetry",
    "BurstLockResult",
    "CelEngineAligner",
    "CelEngineCleaner",
    "ConvNeXtSmallBackbone",
    "DinoV2Reg",
    "JobTelemetry",
    "MatchedShot",
    "OpticalDeFringeParams",
    "ScanData",
    "SeaRaftFlow",
    "SmartTileSpec",
    "VideoMeta",
    "WholeFrameColorContext",
    "apply_optical_defringe_batch_gpu",
    "calibrate_optical_defringe_gpu",
    "dedup_tiles_gpu",
    "defringe_folder_gpu",
    "detect_content_crop",
    "detect_unilateral_text_v5",
    "extract_context_patch_rgb",
    "fetch_burst_single",
    "fetch_frame_exact",
    "fetch_frames_parallel",
    "format_status_table",
    "inspect_status",
    "match_shots_precise",
    "place_smart_tiles",
    "probe_video",
    "read_keyframe_index",
    "run_qc_v5",
    "scan_pair_parallel_gpu",
    "select_exact_burst_frame_gpu",
    "select_exact_joint_burst_gpu",
    "should_use_keyframe_segment_decode",
    "solve_potts_offset_path",
    "stream_keyframe_segmented_frames",
]
