"""CelEngine V8 — End-to-End 2025-2026 GPU-Native Anime Restoration Dataset Engine.

Complete pipeline from raw videos -> clean, deduplicated, zero-bend, exact-frame training tiles:
  1. Decoder V8 (`decoder.py`): Multi-NVDEC parallel IDR-keyframe scan (2,492 fps) + Zero-Swscale Raw-NV12 keyframe-split bursts + exact movie decode-cost routing.
  2. Matcher V8 (`matcher.py`): Hybrid 2-pass Piecewise-VFR Potts DP + NV12 GPU-Direct Symmetric-Wiener Peak-Box Joint (HR +-4, LR +-1) Burst Lock + 80x80 VHS Sprite-Ghost Guard.
  3. Aligner V8 (`aligner.py`): Continuum Spectral-Triharmonic Mid-Pyramid Wiener-LCN Matched-Hessian TPS B-Spline ESM + Dark-Ink Ridge + H_title FFT Fast-Path + Post-L4 Joint 1D Analog TBC.
  4. Smart Tiler & Dedup V8.5 (`tiler.py`): Grain-immune 5x5 GPU Smart Tiler (0.4 ms) + Joint Bad-Tail Guard + Post-Clean Hygiene Gate + Hybrid DINOv2+pHash Dedup + Episode-Disjoint Split Leakage Verifier.
  5. Native HR Cleaner V8 (`cleaner.py` + `celpurify.py` + `celcolor.py` + `defringe.py`): Portable CelPurify-T V2 -> Whole-Frame CelColor V2.6 -> V6.0 Surgical Green-Locked Optical De-Fringe (zero VSR-Dataset-Creator dependency!).
  6. Unified QC (`qc.py`): ROI-UNB Tight-Box Local-Z ConvNeXt+DINOv2-504+SEA-RAFT+Native-1x CRC Engine + 47/47 Text Detector.
"""
__version__ = "8.5.0"

from .aligner import AlignDiagnostics, AlignMaps, CelEngineAligner
from .celcolor import CELCOLOR_V2_WEIGHTS, CelColor, CelColorContext, load_celcolor
from .celpurify import (
    CELPURIFY_V2_WEIGHTS,
    CELPURIFY_V3_WEIGHTS,
    CELPURIFY_WEIGHTS,
    CelPurifyV2,
    CelPurifyV3,
    extract_aligned_tile_bursts_gpu,
    load_celpurify,
    load_celpurify_v2,
)
from .cleaner import CelEngineCleaner, WholeFrameColorContext, defringe_folder_gpu, extract_context_patch_rgb
from .decoder import (
    VideoMeta,
    can_stream_nv12_bursts,
    detect_content_crop,
    fetch_burst_single,
    fetch_frame_exact,
    fetch_frames_parallel,
    meta_color_flags,
    nv12_batch_to_rgb_hq_gpu,
    probe_video,
    read_keyframe_index,
    should_use_keyframe_segment_decode,
    stream_keyframe_segmented_frames,
    stream_keyframe_segmented_nv12,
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
from .tiler import (
    SmartTileSpec,
    compute_tile_quality_metrics,
    dct_phash_64,
    dedup_tiles_gpu,
    dihedral_phashes_64,
    filter_post_clean_tiles,
    hybrid_dedup_indices_gpu,
    is_bilateral_credit_roll,
    place_smart_tiles,
    verify_disjoint_split_gpu,
)

__all__ = [
    "__version__",
    "AlignDiagnostics",
    "AlignMaps",
    "BatchTelemetry",
    "BurstLockResult",
    "CELCOLOR_V2_WEIGHTS",
    "CELPURIFY_V2_WEIGHTS",
    "CELPURIFY_V3_WEIGHTS",
    "CELPURIFY_WEIGHTS",
    "CelColor",
    "CelColorContext",
    "CelEngineAligner",
    "CelEngineCleaner",
    "CelPurifyV2",
    "CelPurifyV3",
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
    "can_stream_nv12_bursts",
    "compute_tile_quality_metrics",
    "dct_phash_64",
    "dedup_tiles_gpu",
    "dihedral_phashes_64",
    "filter_post_clean_tiles",
    "hybrid_dedup_indices_gpu",
    "is_bilateral_credit_roll",
    "verify_disjoint_split_gpu",
    "defringe_folder_gpu",
    "detect_content_crop",
    "detect_unilateral_text_v5",
    "extract_aligned_tile_bursts_gpu",
    "extract_context_patch_rgb",
    "fetch_burst_single",
    "fetch_frame_exact",
    "fetch_frames_parallel",
    "format_status_table",
    "inspect_status",
    "load_celcolor",
    "load_celpurify",
    "load_celpurify_v2",
    "match_shots_precise",
    "meta_color_flags",
    "nv12_batch_to_rgb_hq_gpu",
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
    "stream_keyframe_segmented_nv12",
]
