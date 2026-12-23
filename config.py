"""
config.py - Cau hinh tham so tap trung cho he thong giai ma da cap do (read_code_final.py).

Ho tro 3 che do van hanh:
  - FAST     : Uu tien toc do xu ly (Levels 1-5, thoi gian thap)
  - BALANCED : Can bang giua toc do va ty le doc (Levels 1-9 voi ngan sach thoi gian toi uu)
  - MAXIMUM  : Uu tien toi da kha nang doc ma (Full Levels 1-9, giai chap da PSF & MDS-OSD-3)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple


@dataclass
class DecoderConfig:
    """Cau hinh day du cho pipeline 9 cap do."""

    mode: str = "balanced"
    max_time_s: float = 10.0

    # Ngan sach thoi gian theo nhom cap do (ty le cua max_time_s) de Level 8-9 KHONG BAO GIO bi doi thoi gian
    budget_l1_l2_ratio: float = 0.15
    budget_l4_l5_ratio: float = 0.25
    budget_l6_l7_ratio: float = 0.10
    # Phan con lai (>= 50%) danh rieng cho Level 8 & Level 9 khi can

    formats: Tuple[str, ...] = (
        "DataMatrix",
        "QRCode",
        "MicroQRCode",
        "RMQRCode",
        "Code128",
        "Code39",
        "Code93",
        "PDF417",
        "EAN13",
        "EAN8",
        "UPCA",
        "UPCE",
        "ITF",
        "Codabar",
        "Aztec",
        "DataBar",
    )

    multi_code_policy: str = "reject_different"

    # Profiling & Level 1-2 (Fast Path)
    profile_max_dim: int = 480
    level1_max_widths: Tuple[int, ...] = (1200,)
    enable_fast_roi_path: bool = True
    fast_roi_max_pads: int = 2
    fast_roi_pre_short_side: int = 380
    quiet_zone_px: int = 24
    clahe_clip_limit: float = 3.0
    clahe_grid_size: Tuple[int, int] = (8, 8)
    percentile_lo: float = 1.0
    percentile_hi: float = 99.0

    # Level 3: ROI Detection
    roi_max_candidates: int = 4
    roi_min_area_ratio: float = 0.0008
    roi_max_area_ratio: float = 0.75
    roi_pad_ratio: float = 0.12
    roi_detect_max_dim: int = 1200

    # Level 4: Geometry & Perspective
    enable_perspective_rectify: bool = True
    enable_rotation_deskew: bool = True
    enable_coarse_angle_sweep: bool = True
    aspect_factors_fast: Tuple[float, ...] = (0.5,)
    aspect_factors_full: Tuple[float, ...] = (0.5, 2.0, 0.45, 0.55, 0.4, 0.6)

    # Level 5: Adaptive Preprocessing
    enable_chromatic_channels: bool = True
    enable_texture_dpm: bool = True
    enable_mahalanobis: bool = True
    enable_wiener_deconv: bool = True
    wiener_sigmas: Tuple[float, ...] = (3.0, 5.0)
    wiener_k_values: Tuple[float, ...] = (0.015,)
    dpm_blur_kernels: Tuple[int, ...] = (5,)
    dpm_std_kernels: Tuple[int, ...] = (7, 11, 15)
    roi_decode_scales: Tuple[float, ...] = (0.40, 0.28)
    l5_max_rois: int = 2

    # Level 6: Multi-Decoder
    enable_pylibdmtx: bool = True
    pylibdmtx_timeout_ms: int = 200
    enable_opencv_detectors: bool = True

    # Level 7: Parameter & Color-Space Search
    enable_pca_search: bool = True
    enable_opponent_search: bool = True
    opponent_step: float = 0.25
    opponent_max_dirs: int = 12

    # Level 8: Structural Grid Resampling
    enable_grid_resampling: bool = True
    grid_max_side: int = 720
    grid_symbol_sizes: Tuple[int, ...] = (18, 16, 14, 12, 20, 22, 24, 10, 26)
    grid_min_coarse_ncc: float = 0.28
    grid_enable_qlda: bool = True
    grid_max_erasure: int = 8
    grid_enable_chase: bool = False

    # Level 9: Specialized Hard-Image Recovery (Box Deconv + Bipolar Wall + MDS-OSD)
    enable_level9: bool = True
    enable_box_deconv: bool = True
    enable_bipolar_wall: bool = True
    enable_osd: bool = True
    osd_max_order: int = 2
    osd_min_agree_all: float = 0.86
    osd_min_agree_erased: float = 0.74
    osd_min_corr: float = 0.65
    box_deconv_max_grids: int = 6
    bipolar_box_top_k: int = 20

    max_level: int = 9
    verify_with_independent_decoder: bool = True
    debug: bool = False
    debug_dir: str | None = None

    def copy(self) -> "DecoderConfig":
        return DecoderConfig(**asdict(self))


def get_mode_config(mode: str = "balanced", **overrides) -> DecoderConfig:
    """Tra ve DecoderConfig toi uu theo che do FAST / BALANCED / MAXIMUM."""
    m = str(mode).strip().lower()
    if m == "fast":
        cfg = DecoderConfig(
            mode="fast",
            max_time_s=1.2,
            max_level=5,
            budget_l1_l2_ratio=0.45,
            budget_l4_l5_ratio=0.55,
            level1_max_widths=(1200,),
            enable_fast_roi_path=True,
            fast_roi_max_pads=2,
            fast_roi_pre_short_side=360,
            roi_max_candidates=3,
            l5_max_rois=2,
            enable_perspective_rectify=True,
            enable_rotation_deskew=True,
            enable_coarse_angle_sweep=False,
            aspect_factors_fast=(0.5,),
            aspect_factors_full=(0.5,),
            enable_chromatic_channels=True,
            enable_texture_dpm=True,
            enable_mahalanobis=True,
            enable_wiener_deconv=False,
            dpm_blur_kernels=(5,),
            dpm_std_kernels=(7, 11),
            roi_decode_scales=(0.40,),
            enable_pylibdmtx=False,
            enable_opencv_detectors=True,
            enable_pca_search=False,
            enable_opponent_search=False,
            enable_grid_resampling=False,
            enable_level9=False,
        )
    elif m == "balanced":
        cfg = DecoderConfig(
            mode="balanced",
            max_time_s=12.0,
            max_level=9,
            budget_l1_l2_ratio=0.06,
            budget_l4_l5_ratio=0.10,
            budget_l6_l7_ratio=0.03,
            level1_max_widths=(1200,),
            enable_fast_roi_path=True,
            fast_roi_max_pads=2,
            fast_roi_pre_short_side=380,
            roi_max_candidates=4,
            l5_max_rois=2,
            enable_perspective_rectify=True,
            enable_rotation_deskew=True,
            enable_coarse_angle_sweep=True,
            aspect_factors_fast=(0.5,),
            aspect_factors_full=(0.5, 2.0, 0.45, 0.55),
            enable_chromatic_channels=True,
            enable_texture_dpm=True,
            enable_mahalanobis=True,
            enable_wiener_deconv=True,
            wiener_sigmas=(3.0, 5.0),
            wiener_k_values=(0.015,),
            dpm_blur_kernels=(5,),
            dpm_std_kernels=(7, 11, 15),
            roi_decode_scales=(0.40, 0.28),
            enable_pylibdmtx=False,
            pylibdmtx_timeout_ms=100,
            enable_opencv_detectors=True,
            enable_pca_search=True,
            enable_opponent_search=True,
            opponent_step=0.25,
            opponent_max_dirs=10,
            enable_grid_resampling=True,
            grid_max_side=640,
            grid_symbol_sizes=(18, 16, 14, 12, 20, 22),
            grid_enable_qlda=True,
            grid_max_erasure=8,
            grid_enable_chase=False,
            enable_level9=True,
            enable_box_deconv=True,
            enable_bipolar_wall=True,
            enable_osd=True,
            osd_max_order=2,
            box_deconv_max_grids=10,
            bipolar_box_top_k=24,
        )
    elif m == "maximum":
        cfg = DecoderConfig(
            mode="maximum",
            max_time_s=30.0,
            max_level=9,
            budget_l1_l2_ratio=0.04,
            budget_l4_l5_ratio=0.08,
            budget_l6_l7_ratio=0.03,
            level1_max_widths=(1200, 2000),
            enable_fast_roi_path=True,
            fast_roi_max_pads=2,
            fast_roi_pre_short_side=400,
            roi_max_candidates=4,
            l5_max_rois=2,
            enable_perspective_rectify=True,
            enable_rotation_deskew=True,
            enable_coarse_angle_sweep=True,
            aspect_factors_fast=(0.5,),
            aspect_factors_full=(0.5, 2.0, 0.45, 0.55, 0.4, 0.6, 0.7),
            enable_chromatic_channels=True,
            enable_texture_dpm=True,
            enable_mahalanobis=True,
            enable_wiener_deconv=True,
            wiener_sigmas=(2.5, 4.0, 6.0),
            wiener_k_values=(0.02, 0.006),
            dpm_blur_kernels=(5, 9),
            dpm_std_kernels=(7, 11, 15),
            roi_decode_scales=(0.40, 0.50, 0.28),
            enable_pylibdmtx=True,
            pylibdmtx_timeout_ms=140,
            enable_opencv_detectors=True,
            enable_pca_search=True,
            enable_opponent_search=True,
            opponent_step=0.25,
            opponent_max_dirs=14,
            enable_grid_resampling=True,
            grid_max_side=620,
            grid_symbol_sizes=(18, 16, 14, 12, 20, 22, 24, 10, 26),
            grid_enable_qlda=True,
            grid_max_erasure=8,
            grid_enable_chase=False,
            enable_level9=True,
            enable_box_deconv=True,
            enable_bipolar_wall=True,
            enable_osd=True,
            osd_max_order=3,
            box_deconv_max_grids=12,
            bipolar_box_top_k=30,
        )
    else:
        raise ValueError(f"Unsupported mode: {mode!r}. Expected 'fast', 'balanced', or 'maximum'.")

    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


MODE_PRESETS: Dict[str, DecoderConfig] = {
    "fast": get_mode_config("fast"),
    "balanced": get_mode_config("balanced"),
    "maximum": get_mode_config("maximum"),
}
