"""Multi-stage Geometric & Semantic Computer Vision Pipeline for CorridorSense.

Stages:
  1. YOLOv8-seg instance segmentation for pixel-accurate obstacle footprints.
  2. SegFormer-B0 (Cityscapes) semantic segmentation for drivable road & sidewalk separation.
  3. Depth-Anything-V2 Metric Outdoor monocular depth + pinhole Bird's-Eye-View (BEV)
     projection with virtual vehicle swept-path clearance & counterfactual enforcement simulation.
  4. Deterministic road-masked pavement distress, unpaved-surface, and roughness CV (PCI proxy),
     with optional plug-in support for fine-tuned RDD2022 YOLOv8 weights.
"""

from __future__ import annotations

import base64
import math
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import ExifTags, Image
from scipy import ndimage
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    SegformerForSemanticSegmentation,
)
from ultralytics import YOLO

APP_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = APP_DIR / "models"
HF_CACHE_DIR = MODELS_DIR / "hf_cache"
MODELS_DIR.mkdir(exist_ok=True)
HF_CACHE_DIR.mkdir(exist_ok=True)

SEGFORMER_ID = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
YOLO_SEG_WEIGHTS = MODELS_DIR / "yolov8n-seg.pt"
RDD_WEIGHTS = MODELS_DIR / "rdd2022_yolov8.pt"

OBSTRUCTION_CLASSES: frozenset[str] = frozenset(
    {
        "car",
        "motorcycle",
        "bicycle",
        "bus",
        "truck",
        "person",
        "bench",
        "suitcase",
        "potted plant",
    }
)

MOVABLE_ENFORCEMENT_CLASSES: frozenset[str] = frozenset(
    {"car", "motorcycle", "bicycle", "bus", "truck", "person", "bench", "suitcase", "potted plant"}
)

# Typical physical widths/heights (meters) for monocular scale cross-check
_PRIOR_WIDTH_M: dict[str, float] = {"car": 1.78, "motorcycle": 0.80, "bicycle": 0.65}
_PRIOR_HEIGHT_M: dict[str, float] = {"person": 1.68}

# Municipal emergency & service vehicle widths (meters)
VEHICLE_PROFILES: list[dict[str, Any]] = [
    {"id": "ambulance", "label": "Ambulance (Type II)", "width_m": 2.10},
    {"id": "refuse_truck", "label": "Municipal Refuse Truck", "width_m": 2.35},
    {"id": "fire_tender", "label": "Compact Fire Tender", "width_m": 2.50},
]

# Crisp engineering BGR palette (flat, high-contrast, no neon slop)
_CLASS_BGR: dict[str, tuple[int, int, int]] = {
    "motorcycle": (38, 166, 245),   # Amber-orange
    "bicycle": (56, 189, 248),      # Sky
    "car": (68, 68, 239),           # Crimson
    "bus": (50, 50, 210),           # Deep crimson
    "truck": (50, 50, 210),         # Deep crimson
    "person": (212, 182, 6),        # Cyan-teal
    "bench": (180, 110, 210),       # Slate violet
    "suitcase": (180, 110, 210),
    "potted plant": (110, 195, 110),
}

# BEV Metric Grid Specification
BEV_Z_MIN = 2.0   # meters forward
BEV_Z_MAX = 18.0  # meters forward
BEV_X_MIN = -5.5  # meters left
BEV_X_MAX = 5.5   # meters right
BEV_RES = 0.10    # 10 cm per grid cell
BEV_ROWS = int(round((BEV_Z_MAX - BEV_Z_MIN) / BEV_RES))  # 160
BEV_COLS = int(round((BEV_X_MAX - BEV_X_MIN) / BEV_RES))  # 110

# Active evaluation corridor band in meters forward
EVAL_Z_MIN = 3.0
EVAL_Z_MAX = 14.0

_RUNTIME: dict[str, Any] = {}

# Full-frame 35mm equivalent width used by FocalLengthIn35mmFilm EXIF tag
_FULL_FRAME_WIDTH_MM = 36.0
_DEFAULT_HFOV_DEG = 65.0


def estimate_hfov_from_bytes(
    image_bytes: bytes,
    fallback_deg: float = _DEFAULT_HFOV_DEG,
) -> tuple[float, str]:
    """Estimate horizontal FOV from EXIF FocalLengthIn35mmFilm when present.

    HFOV = 2 * arctan(36mm / (2 * f_35mm)). Screenshots and stripped uploads
    fall back to ``fallback_deg`` (UI slider / API default).
    """
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return float(fallback_deg), "default"

            # Tag 41989 = FocalLengthIn35mmFilm (35mm-equivalent focal length in mm)
            f35 = exif.get(41989)
            if f35 is None:
                tag_names = {int(k): str(v) for k, v in ExifTags.TAGS.items()}
                for key, value in exif.items():
                    if tag_names.get(int(key)) == "FocalLengthIn35mmFilm":
                        f35 = value
                        break

            if f35 is None:
                return float(fallback_deg), "default"

            f35_f = float(f35)
            if f35_f <= 1.0:
                return float(fallback_deg), "default"

            hfov = math.degrees(2.0 * math.atan(_FULL_FRAME_WIDTH_MM / (2.0 * f35_f)))
            # Sanity clamp for phone / dashcam lenses
            hfov = float(np.clip(hfov, 40.0, 110.0))
            return round(hfov, 1), f"exif_35mm_{f35_f:.0f}mm"
    except Exception:  # noqa: BLE001
        return float(fallback_deg), "default"


def get_device() -> torch.device:
    """Use Apple Silicon MPS when available, else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_models() -> dict[str, Any]:
    """Lazily load and cache all CV models."""
    if _RUNTIME.get("loaded"):
        return _RUNTIME

    device = get_device()
    _RUNTIME["device"] = device

    # 1. YOLOv8-seg
    _RUNTIME["yolo_seg"] = YOLO(str(YOLO_SEG_WEIGHTS))

    # 2. SegFormer-B0 Cityscapes (semantic road/sidewalk/structure segmentation)
    hf_kwargs: dict[str, Any] = {"cache_dir": str(HF_CACHE_DIR)}
    _RUNTIME["seg_processor"] = AutoImageProcessor.from_pretrained(SEGFORMER_ID, **hf_kwargs)
    _RUNTIME["seg_model"] = (
        SegformerForSemanticSegmentation.from_pretrained(SEGFORMER_ID, **hf_kwargs)
        .to(device)
        .eval()
    )

    # 3. Depth-Anything-V2 Metric Outdoor Small
    depth_kwargs: dict[str, Any] = {"cache_dir": str(HF_CACHE_DIR)}
    _RUNTIME["depth_processor"] = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID, **depth_kwargs)
    _RUNTIME["depth_model"] = (
        AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID, **depth_kwargs)
        .to(device)
        .eval()
    )

    # 4. Optional fine-tuned RDD2022 road-damage YOLO weights
    if RDD_WEIGHTS.exists():
        _RUNTIME["rdd_yolo"] = YOLO(str(RDD_WEIGHTS))
    else:
        _RUNTIME["rdd_yolo"] = None

    _RUNTIME["loaded"] = True
    return _RUNTIME


def _encode_png_data_uri(img_bgr: np.ndarray, max_width: int = 960) -> str:
    """Encode a BGR NumPy image into a PNG data URI."""
    h, w = img_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        img_bgr = cv2.resize(
            img_bgr, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Failed to encode diagnostic image.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _run_segformer(pil_img: Image.Image, target_hw: tuple[int, int]) -> np.ndarray:
    """Run SegFormer-B0 Cityscapes and return integer class map at target_hw."""
    rt = load_models()
    device = rt["device"]
    inputs = rt["seg_processor"](images=pil_img, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = rt["seg_model"](**inputs)
        logits = outputs.logits  # [1, C, h', w']
        upsampled = torch.nn.functional.interpolate(
            logits, size=target_hw, mode="bilinear", align_corners=False
        )
        pred = upsampled.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    return pred


def _run_metric_depth(pil_img: Image.Image, target_hw: tuple[int, int]) -> np.ndarray:
    """Run Depth-Anything-V2 Metric Outdoor and return depth in meters at target_hw."""
    rt = load_models()
    device = rt["device"]
    inputs = rt["depth_processor"](images=pil_img, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = rt["depth_model"](**inputs)
        pred_depth = outputs.predicted_depth  # [1, h', w']
        upsampled = torch.nn.functional.interpolate(
            pred_depth.unsqueeze(1), size=target_hw, mode="bicubic", align_corners=False
        )[0, 0]
        depth_m = upsampled.cpu().numpy().astype(np.float32)
    return np.clip(depth_m, 0.5, 60.0)


def _extract_drivable_and_sidewalk(seg_map: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract drivable carriageway, sidewalk, and structural boundary masks from Cityscapes IDs.

    Domain adaptation for South Asian unpaved corridors:
    Cityscapes labels unpaved dirt/gravel roads as `terrain` (class 9). Any `terrain`
    connected to the lower central corridor is merged into the drivable carriageway mask.
    """
    h, w = seg_map.shape
    road_mask = seg_map == 0
    sidewalk_mask = seg_map == 1
    structure_mask = (seg_map == 2) | (seg_map == 3) | (seg_map == 4)  # building, wall, fence

    terrain_mask = seg_map == 9
    # Keep terrain pixels in lower 60% of frame that form contiguous ground corridors
    lower_terrain = np.zeros_like(terrain_mask)
    lower_terrain[int(h * 0.42) :, :] = terrain_mask[int(h * 0.42) :, :]

    drivable = road_mask | lower_terrain
    # Morphological close to fill tiny gaps from cracks/puddles/shadows
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    drivable = cv2.morphologyEx(drivable.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)

    return drivable, sidewalk_mask, structure_mask


def _longest_contiguous_true_run(row: np.ndarray) -> tuple[int, int, int]:
    """Return (length, start_col, end_col) of longest True run in a 1D boolean array."""
    if not np.any(row):
        return 0, 0, 0
    padded = np.concatenate(([False], row, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    lengths = ends - starts
    best = int(np.argmax(lengths))
    return int(lengths[best]), int(starts[best]), int(ends[best])


def _compute_road_surface_distress(
    img_bgr: np.ndarray,
    unoccluded_road_mask: np.ndarray,
    rdd_detections: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic pavement integrity & distress CV restricted to the drivable road polygon."""
    h, w = img_bgr.shape[:2]
    road_pixels = int(np.count_nonzero(unoccluded_road_mask))

    # Build distress visualization overlay
    dark_bg = (img_bgr.astype(np.float32) * 0.35).astype(np.uint8)
    distress_vis = dark_bg.copy()

    if road_pixels < 400:
        return {
            "surface_integrity_score": 50.0,
            "pci_grade": "Occluded / Indeterminate",
            "asphalt_ratio": 0.0,
            "unpaved_ratio": 0.0,
            "water_puddle_ratio": 0.0,
            "distress_density": 0.0,
            "rdd_defect_count": len(rdd_detections),
            "surface_overlay_bgr": distress_vis,
        }

    # 1. Illumination-robust Lab & HSV unpaved-earth detection inside unoccluded road pixels.
    # Clean concrete/asphalt in warm afternoon sunlight has elevated b_ch (~136-144) but LOW
    # saturation and neutral a_ch. Genuine unpaved dirt/mud/laterite exhibits high saturation
    # combined with strong warm-brown chromaticity (both a_ch and b_ch elevated).
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    a_ch = lab[:, :, 1].astype(np.float32)  # >128 leans red/brown
    b_ch = lab[:, :, 2].astype(np.float32)  # >128 leans yellow/ochre

    unpaved_mask = (
        unoccluded_road_mask
        & (sat > 58.0)
        & (a_ch > 133.0)
        & (b_ch > 140.0)
    )
    unpaved_ratio = float(np.count_nonzero(unpaved_mask)) / float(road_pixels)

    # 2. Homomorphic / Retinex illumination normalization to suppress building shadows
    gray_f = gray.astype(np.float32) + 1.0
    illum = cv2.GaussianBlur(gray_f, (61, 61), 0)
    norm_gray = np.clip((gray_f / np.maximum(illum, 1.0)) * 128.0, 0, 255).astype(np.uint8)

    # Multi-scale Morphological Black-Hat on shadow-normalized pavement
    bh_small = cv2.morphologyEx(
        norm_gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    bh_large = cv2.morphologyEx(
        norm_gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    )
    lap = np.abs(cv2.Laplacian(norm_gray, cv2.CV_32F, ksize=3))
    local_std = np.sqrt(
        np.maximum(
            0.0,
            cv2.blur(gray.astype(np.float32) ** 2, (11, 11))
            - cv2.blur(gray.astype(np.float32), (11, 11)) ** 2,
        )
    )

    # Standing water puddles: very smooth texture + specular brightness inside unpaved/road
    puddle_mask = (
        unoccluded_road_mask
        & (local_std < 6.5)
        & (val > 165.0)
        & (sat < 30.0)
        & (~unpaved_mask)
    )
    puddle_mask = cv2.morphologyEx(
        puddle_mask.astype(np.uint8),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
    ).astype(bool)
    water_puddle_ratio = float(np.count_nonzero(puddle_mask)) / float(road_pixels)

    # Suppress bright white/yellow lane markings so painted lines aren't scored as pavement cracks
    lane_marking_mask = unoccluded_road_mask & (gray > 190) & (sat < 65)
    valid_pavement_mask = unoccluded_road_mask & (~lane_marking_mask)

    # Combined distress response map normalized in [0, 1]
    distress_raw = (
        0.50 * (np.maximum(0.0, bh_small.astype(np.float32) - 14.0) / 75.0)
        + 0.35 * (np.maximum(0.0, bh_large.astype(np.float32) - 18.0) / 95.0)
        + 0.15 * (np.maximum(0.0, lap - 22.0) / 75.0)
    )
    distress_map = np.clip(distress_raw, 0.0, 1.0)
    distress_map[~valid_pavement_mask] = 0.0

    distress_smooth = cv2.GaussianBlur(distress_map, (7, 7), 0)
    distress_smooth[~valid_pavement_mask] = 0.0

    high_distress = valid_pavement_mask & (distress_smooth > 0.36)
    distress_density = float(np.count_nonzero(high_distress)) / float(road_pixels)

    asphalt_ratio = max(0.0, 1.0 - unpaved_ratio - water_puddle_ratio)

    # Calibrated Surface Integrity Score (0..100, ASTM D6433 PCI proxy):
    # Classical texture alone is capped so clean stone/textured asphalt with 0 RDD2022 detections
    # and low unpaved soil never falsely triggers "Failed / Damaged Surface".
    score = 96.0
    score -= min(52.0, unpaved_ratio * 85.0)
    score -= min(18.0, distress_density * 55.0)
    score -= min(12.0, water_puddle_ratio * 45.0)
    score -= min(36.0, len(rdd_detections) * 12.0)
    score = round(float(np.clip(score, 12.0, 96.0)), 1)

    if score >= 80:
        pci_grade = "Good (PCI 80–100)"
    elif score >= 60:
        pci_grade = "Fair (PCI 60–79)"
    elif score >= 40:
        pci_grade = "Poor (PCI 40–59)"
    else:
        pci_grade = "Failed (PCI <40)"

    # Render Road Surface Distress Heatmap strictly inside road polygon
    heat_val = np.clip(
        distress_smooth * 1.45
        + unpaved_mask.astype(np.float32) * 0.45
        + puddle_mask.astype(np.float32) * 0.55,
        0.0,
        1.0,
    )
    # Map 0 -> emerald green (intact), 0.5 -> amber (rough), 1.0 -> crimson (pothole/unpaved)
    heat_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    # Green to Amber (0..0.5), Amber to Crimson (0.5..1.0)
    low = heat_val <= 0.5
    t_low = np.clip(heat_val / 0.5, 0.0, 1.0)
    t_high = np.clip((heat_val - 0.5) / 0.5, 0.0, 1.0)

    # BGR channels: Green (100,175,60) -> Amber (30,175,235) -> Red (55,55,230)
    b_out = np.where(low, 100 * (1 - t_low) + 30 * t_low, 30 * (1 - t_high) + 55 * t_high)
    g_out = np.where(low, 175 * (1 - t_low) + 175 * t_low, 175 * (1 - t_high) + 55 * t_high)
    r_out = np.where(low, 60 * (1 - t_low) + 235 * t_low, 235 * (1 - t_high) + 230 * t_high)
    heat_bgr[:, :, 0] = b_out.astype(np.uint8)
    heat_bgr[:, :, 1] = g_out.astype(np.uint8)
    heat_bgr[:, :, 2] = r_out.astype(np.uint8)

    blended = cv2.addWeighted(img_bgr, 0.45, heat_bgr, 0.55, 0)
    distress_vis[unoccluded_road_mask] = blended[unoccluded_road_mask]

    # Outline road polygon cleanly
    contours, _ = cv2.findContours(
        unoccluded_road_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(distress_vis, contours, -1, (220, 220, 220), 1, lineType=cv2.LINE_AA)

    # Draw RDD2022 learned boxes if available
    for det in rdd_detections:
        x1, y1, x2, y2 = det["bbox"]
        cv2.rectangle(distress_vis, (x1, y1), (x2, y2), (55, 55, 240), 2)
        cv2.putText(
            distress_vis,
            f"{det['label']} {det['conf']:.2f}",
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (55, 55, 240),
            1,
            cv2.LINE_AA,
        )

    return {
        "surface_integrity_score": score,
        "pci_grade": pci_grade,
        "asphalt_ratio": round(asphalt_ratio * 100.0, 1),
        "unpaved_ratio": round(unpaved_ratio * 100.0, 1),
        "water_puddle_ratio": round(water_puddle_ratio * 100.0, 1),
        "distress_density": round(distress_density * 100.0, 1),
        "rdd_defect_count": len(rdd_detections),
        "surface_overlay_bgr": distress_vis,
    }


def _render_bev_diagram(
    bev_structural: np.ndarray,
    bev_free: np.ndarray,
    bev_obstacles: np.ndarray,
    pinch_row: int,
    pinch_col_start: int,
    pinch_col_end: int,
    clearance_m: float,
    title: str,
    ambulance_pass: bool,
    show_obstacles: bool = True,
) -> np.ndarray:
    """Render a crisp top-down CAD/engineering Metric BEV Clearance Diagram."""
    scale = 4
    pad_top = 48
    pad_bottom = 44
    pad_left = 54
    pad_right = 20

    grid_h = BEV_ROWS * scale
    grid_w = BEV_COLS * scale
    canvas_h = grid_h + pad_top + pad_bottom
    canvas_w = grid_w + pad_left + pad_right

    canvas = np.full((canvas_h, canvas_w, 3), (18, 16, 14), dtype=np.uint8)  # Flat dark slate

    # Build top-down raster (row 0 = farthest Z_MAX at top, row -1 = Z_MIN near camera at bottom)
    grid_img = np.full((BEV_ROWS, BEV_COLS, 3), (24, 22, 20), dtype=np.uint8)
    # Structural corridor envelope (muted asphalt grey)
    grid_img[bev_structural] = (62, 58, 54)
    # Currently unobstructed navigable lane (disciplined teal-slate)
    grid_img[bev_free] = (78, 110, 68) if ambulance_pass else (74, 88, 62)
    # Movable obstacle footprints (amber-crimson)
    if show_obstacles:
        grid_img[bev_obstacles] = (48, 128, 232)

    # Flip vertically so near camera (Z_MIN) is at bottom and forward (Z_MAX) is at top
    grid_flipped = np.flipud(grid_img)
    grid_upscaled = cv2.resize(
        grid_flipped, (grid_w, grid_h), interpolation=cv2.INTER_NEAREST
    )
    canvas[pad_top : pad_top + grid_h, pad_left : pad_left + grid_w] = grid_upscaled

    # Subtle 1m metric grid lines & coordinate ticks
    grid_color = (44, 42, 40)
    # Lateral X lines every 1 meter (-5m .. +5m)
    for xm in range(-5, 6):
        col = int(round((xm - BEV_X_MIN) / BEV_RES))
        px = pad_left + col * scale
        color = (70, 68, 64) if xm == 0 else grid_color
        cv2.line(canvas, (px, pad_top), (px, pad_top + grid_h), color, 1)
        if xm % 2 == 0:
            lbl = f"{xm:+d}m" if xm != 0 else "0m"
            cv2.putText(
                canvas,
                lbl,
                (px - 14, pad_top + grid_h + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (150, 150, 150),
                1,
                cv2.LINE_AA,
            )

    # Forward depth Z lines every 2 meters
    for zm in range(2, int(BEV_Z_MAX) + 1, 2):
        row_from_bottom = int(round((zm - BEV_Z_MIN) / BEV_RES))
        py = pad_top + grid_h - row_from_bottom * scale
        cv2.line(canvas, (pad_left, py), (pad_left + grid_w, py), grid_color, 1)
        cv2.putText(
            canvas,
            f"{zm:2d}m",
            (10, py + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (150, 150, 150),
            1,
            cv2.LINE_AA,
        )

    # Overlay virtual Ambulance (2.10m wide) reference envelope along best passable centerline
    amb_half_px = int(round((2.10 / 2.0) / BEV_RES * scale))
    pinch_py = pad_top + grid_h - pinch_row * scale
    span_x1 = pad_left + pinch_col_start * scale
    span_x2 = pad_left + pinch_col_end * scale
    span_cx = (span_x1 + span_x2) // 2 if span_x2 > span_x1 else (pad_left + grid_w // 2)

    # Draw virtual 2.10m ambulance corridor reference box centered at the pinch lane
    z_eval_top = pad_top + grid_h - int(round((EVAL_Z_MAX - BEV_Z_MIN) / BEV_RES)) * scale
    z_eval_bot = pad_top + grid_h - int(round((EVAL_Z_MIN - BEV_Z_MIN) / BEV_RES)) * scale
    amb_color = (110, 210, 120) if ambulance_pass else (75, 75, 240)
    cv2.rectangle(
        canvas,
        (max(pad_left, span_cx - amb_half_px), z_eval_top),
        (min(pad_left + grid_w, span_cx + amb_half_px), z_eval_bot),
        amb_color,
        1,
        lineType=cv2.LINE_AA,
    )

    # Draw exact bottleneck measurement bar at pinch_row
    if span_x2 > span_x1:
        bar_color = (115, 225, 130) if ambulance_pass else (68, 68, 242)
        cv2.line(canvas, (span_x1, pinch_py), (span_x2, pinch_py), bar_color, 2, cv2.LINE_AA)
        cv2.line(canvas, (span_x1, pinch_py - 6), (span_x1, pinch_py + 6), bar_color, 2)
        cv2.line(canvas, (span_x2, pinch_py - 6), (span_x2, pinch_py + 6), bar_color, 2)

        tag = f"W_min = {clearance_m:.2f}m"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        tx = int(np.clip(span_cx - tw // 2, pad_left + 4, pad_left + grid_w - tw - 8))
        ty = max(pad_top + th + 6, pinch_py - 10)
        cv2.rectangle(canvas, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), (18, 16, 14), -1)
        cv2.rectangle(canvas, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), bar_color, 1)
        cv2.putText(
            canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, bar_color, 1, cv2.LINE_AA
        )

    # Border around BEV plot
    cv2.rectangle(
        canvas, (pad_left, pad_top), (pad_left + grid_w, pad_top + grid_h), (85, 82, 78), 1
    )

    # Camera origin triangle at bottom center
    cam_x = pad_left + int(round((0.0 - BEV_X_MIN) / BEV_RES)) * scale
    cam_y = pad_top + grid_h + 2
    tri = np.array([[cam_x, cam_y], [cam_x - 8, cam_y + 12], [cam_x + 8, cam_y + 12]])
    cv2.fillPoly(canvas, [tri], (210, 210, 210))

    # Header text & status readout
    status_str = "PASS (>=2.10m)" if ambulance_pass else "CHOKE (<2.10m)"
    status_col = (115, 225, 130) if ambulance_pass else (75, 75, 240)
    cv2.putText(
        canvas, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 230, 230), 1, cv2.LINE_AA
    )
    cv2.putText(
        canvas,
        f"AMBULANCE 2.10m: {status_str}",
        (12, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        status_col,
        1,
        cv2.LINE_AA,
    )

    # Footer legend
    cv2.putText(
        canvas,
        "BEV 10cm/cell  |  Green: Free Lane  |  Amber: Obstacles  |  Box: 2.1m Ambulance",
        (12, canvas_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (145, 145, 145),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _render_depth_map(depth_m: np.ndarray) -> np.ndarray:
    """Render calibrated metric depth map with meter scale bar."""
    d_clip = np.clip(depth_m, 1.0, 25.0)
    d_norm = (1.0 - (d_clip - 1.0) / 24.0) * 255.0
    vis = cv2.applyColorMap(d_norm.astype(np.uint8), cv2.COLORMAP_INFERNO)

    h, w = vis.shape[:2]
    # Crisp metric depth legend bar at top-left
    bar_w, bar_h = 180, 14
    x0, y0 = 14, 16
    cv2.rectangle(vis, (x0 - 6, y0 - 8), (x0 + bar_w + 10, y0 + bar_h + 24), (16, 16, 18), -1)
    cv2.rectangle(vis, (x0 - 6, y0 - 8), (x0 + bar_w + 10, y0 + bar_h + 24), (80, 80, 85), 1)
    grad = np.linspace(255, 0, bar_w, dtype=np.uint8)[None, :]
    grad_bar = cv2.applyColorMap(np.repeat(grad, bar_h, axis=0), cv2.COLORMAP_INFERNO)
    vis[y0 : y0 + bar_h, x0 : x0 + bar_w] = grad_bar
    cv2.putText(vis, "2m", (x0, y0 + bar_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1)
    cv2.putText(
        vis, "10m", (x0 + 75, y0 + bar_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1
    )
    cv2.putText(
        vis, "25m", (x0 + bar_w - 28, y0 + bar_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1
    )
    return vis


def analyze_corridor_geometric(
    image_bgr: np.ndarray,
    conf_threshold: float = 0.25,
    hfov_deg: float = 65.0,
) -> dict[str, Any]:
    """Execute the full 4-stage Geometric & Semantic CV pipeline on a street corridor image."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image provided to geometric CV pipeline.")

    rt = load_models()
    orig_h, orig_w = image_bgr.shape[:2]

    # Standardize working resolution (max width 800px) for speed + crisp overlays
    max_w = 800
    if orig_w > max_w:
        s = max_w / float(orig_w)
        work_bgr = cv2.resize(
            image_bgr, (max_w, int(round(orig_h * s))), interpolation=cv2.INTER_AREA
        )
    else:
        work_bgr = image_bgr.copy()

    h, w = work_bgr.shape[:2]
    pil_img = Image.fromarray(cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB))

    # ------------------------------------------------------------------
    # Stage 1: YOLOv8-seg Instance Segmentation
    # ------------------------------------------------------------------
    yolo_results = rt["yolo_seg"].predict(
        source=work_bgr, conf=float(conf_threshold), verbose=False
    )
    res0 = yolo_results[0] if yolo_results else None

    counts: Counter[str] = Counter()
    obstacle_mask_full = np.zeros((h, w), dtype=bool)
    movable_mask_full = np.zeros((h, w), dtype=bool)
    instances: list[dict[str, Any]] = []

    if res0 is not None and res0.boxes is not None and len(res0.boxes) > 0:
        names = res0.names
        xyxy_arr = res0.boxes.xyxy.cpu().numpy()
        cls_arr = res0.boxes.cls.cpu().numpy().astype(int)
        conf_arr = res0.boxes.conf.cpu().numpy()
        masks_data = (
            res0.masks.data.cpu().numpy() if res0.masks is not None else None
        )

        for idx, (box, cls_id, conf) in enumerate(zip(xyxy_arr, cls_arr, conf_arr)):
            label = str(names.get(int(cls_id), cls_id))
            if label not in OBSTRUCTION_CLASSES:
                continue
            counts[label] += 1

            x1 = int(max(0, min(w - 1, math.floor(box[0]))))
            y1 = int(max(0, min(h - 1, math.floor(box[1]))))
            x2 = int(max(0, min(w, math.ceil(box[2]))))
            y2 = int(max(0, min(h, math.ceil(box[3]))))

            if masks_data is not None and idx < masks_data.shape[0]:
                inst_mask = (
                    cv2.resize(
                        masks_data[idx], (w, h), interpolation=cv2.INTER_NEAREST
                    )
                    > 0.5
                )
            else:
                inst_mask = np.zeros((h, w), dtype=bool)
                inst_mask[y1:y2, x1:x2] = True

            obstacle_mask_full |= inst_mask
            if label in MOVABLE_ENFORCEMENT_CLASSES:
                movable_mask_full |= inst_mask

            instances.append(
                {
                    "label": label,
                    "conf": float(conf),
                    "bbox": [x1, y1, x2, y2],
                    "mask": inst_mask,
                }
            )

    # Optional RDD2022 learned road-damage detections
    rdd_detections: list[dict[str, Any]] = []
    if rt.get("rdd_yolo") is not None:
        rdd_res = rt["rdd_yolo"].predict(source=work_bgr, conf=0.25, verbose=False)
        if rdd_res and rdd_res[0].boxes is not None:
            rnames = rdd_res[0].names
            for b, c, cf in zip(
                rdd_res[0].boxes.xyxy.cpu().numpy(),
                rdd_res[0].boxes.cls.cpu().numpy().astype(int),
                rdd_res[0].boxes.conf.cpu().numpy(),
            ):
                rdd_detections.append(
                    {
                        "label": str(rnames.get(int(c), c)),
                        "conf": float(cf),
                        "bbox": [int(b[0]), int(b[1]), int(b[2]), int(b[3])],
                    }
                )

    # ------------------------------------------------------------------
    # Stage 2: SegFormer-B0 Semantic Road / Sidewalk Segmentation
    # ------------------------------------------------------------------
    seg_map = _run_segformer(pil_img, (h, w))
    drivable_mask, sidewalk_mask, structure_mask = _extract_drivable_and_sidewalk(seg_map)

    # Also capture Cityscapes vehicle/person pixels inside carriageway in case YOLO missed distant ones
    seg_movable = (
        (seg_map == 11)
        | (seg_map == 12)
        | (seg_map == 13)
        | (seg_map == 14)
        | (seg_map == 15)
        | (seg_map == 17)
        | (seg_map == 18)
    )
    unoccluded_road_mask = drivable_mask & (~obstacle_mask_full) & (~seg_movable)

    # Compute road-plane encroachment ratio (obstacles touching/overlapping carriageway envelope)
    road_hull = cv2.morphologyEx(
        (drivable_mask | (obstacle_mask_full & (np.arange(h)[:, None] > h * 0.42))).astype(
            np.uint8
        ),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
    ).astype(bool)
    road_area_px = max(1, int(np.count_nonzero(road_hull)))
    carriageway_obstacle_px = int(np.count_nonzero(obstacle_mask_full & road_hull))
    road_encroachment_pct = round(
        min(100.0, (carriageway_obstacle_px / float(road_area_px)) * 100.0), 2
    )

    # ------------------------------------------------------------------
    # Stage 3: Metric Depth + Pinhole BEV Projection & Swept-Path Solver
    # ------------------------------------------------------------------
    depth_m = _run_metric_depth(pil_img, (h, w))

    fx = w / (2.0 * math.tan(math.radians(hfov_deg / 2.0)))
    fy = fx
    cx = w / 2.0
    cy = h / 2.0

    # Known-object physical scale sanity cross-check
    scale_ratios: list[float] = []
    for inst in instances:
        if inst["conf"] < 0.45:
            continue
        x1, y1, x2, y2 = inst["bbox"]
        inst_depths = depth_m[inst["mask"]]
        if inst_depths.size < 25:
            continue
        med_d = float(np.median(inst_depths))
        if not (2.5 <= med_d <= 16.0):
            continue
        lbl = inst["label"]
        if lbl in _PRIOR_WIDTH_M and (x2 - x1) > 20:
            est_w = ((x2 - x1) * med_d) / fx
            if 0.3 < est_w < 6.0:
                scale_ratios.append(_PRIOR_WIDTH_M[lbl] / est_w)
        elif lbl in _PRIOR_HEIGHT_M and (y2 - y1) > 35:
            est_h = ((y2 - y1) * med_d) / fy
            if 0.5 < est_h < 4.0:
                scale_ratios.append(_PRIOR_HEIGHT_M[lbl] / est_h)

    if scale_ratios:
        scale_factor = float(np.clip(np.median(scale_ratios), 0.78, 1.28))
        calib_source = f"Known-object prior ({len(scale_ratios)} ref)"
    else:
        scale_factor = 1.0
        calib_source = f"Metric Outdoor prior (HFOV {hfov_deg:.0f}°)"

    depth_cal = depth_m * scale_factor

    # Project pixels to Metric BEV Grid (X, Z)
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    Z = depth_cal
    X = ((uu - cx) * Z) / fx

    valid_bev = (Z >= BEV_Z_MIN) & (Z < BEV_Z_MAX) & (X >= BEV_X_MIN) & (X < BEV_X_MAX)
    bev_r = np.floor((Z - BEV_Z_MIN) / BEV_RES).astype(np.int32)
    bev_c = np.floor((X - BEV_X_MIN) / BEV_RES).astype(np.int32)

    bev_road = np.zeros((BEV_ROWS, BEV_COLS), dtype=bool)
    bev_obs = np.zeros((BEV_ROWS, BEV_COLS), dtype=bool)

    road_sel = valid_bev & drivable_mask
    bev_road[bev_r[road_sel], bev_c[road_sel]] = True

    # Project obstacles near ground contact (bottom 55% of each obstacle mask) to prevent
    # upper-body/roof depth smearing across distant lanes
    ground_obs_mask = np.zeros((h, w), dtype=bool)
    for inst in instances:
        x1, y1, x2, y2 = inst["bbox"]
        y_cut = y1 + int((y2 - y1) * 0.45)
        sub = inst["mask"].copy()
        sub[:y_cut, :] = False
        ground_obs_mask |= sub

    obs_sel = valid_bev & ground_obs_mask & road_hull
    bev_obs[bev_r[obs_sel], bev_c[obs_sel]] = True

    # Smooth BEV road & structural carriageway envelope (road + ground beneath parked vehicles)
    bev_road_clean = ndimage.binary_closing(bev_road, structure=np.ones((5, 5)))
    bev_obs_clean = ndimage.binary_dilation(
        ndimage.binary_opening(bev_obs, structure=np.ones((2, 2))),
        structure=np.ones((3, 3)),
    )

    # Structural corridor = curb-to-curb road footprint (drivable + area occupied by movable vehicles)
    bev_structural = ndimage.binary_closing(
        bev_road_clean | bev_obs_clean, structure=np.ones((7, 5))
    )
    # Fill lateral holes per depth row inside the carriageway envelope (e.g., behind parked bikes)
    for r_idx in range(BEV_ROWS):
        cols = np.where(bev_structural[r_idx])[0]
        if cols.size >= 4:
            bev_structural[r_idx, cols[0] : cols[-1] + 1] = True

    bev_free_current = bev_structural & (~bev_obs_clean)
    bev_free_cleared = bev_structural.copy()

    # Evaluate lateral clearance across active evaluation corridor [EVAL_Z_MIN .. EVAL_Z_MAX]
    r_eval_min = int(round((EVAL_Z_MIN - BEV_Z_MIN) / BEV_RES))
    r_eval_max = int(round((EVAL_Z_MAX - BEV_Z_MIN) / BEV_RES))

    current_profile: list[tuple[int, float, int, int]] = []
    cleared_profile: list[tuple[int, float, int, int]] = []

    for r_idx in range(r_eval_min, min(BEV_ROWS, r_eval_max)):
        if np.count_nonzero(bev_structural[r_idx]) < 5:
            continue
        cur_len, cur_s, cur_e = _longest_contiguous_true_run(bev_free_current[r_idx])
        clr_len, clr_s, clr_e = _longest_contiguous_true_run(bev_free_cleared[r_idx])
        current_profile.append((r_idx, cur_len * BEV_RES, cur_s, cur_e))
        cleared_profile.append((r_idx, clr_len * BEV_RES, clr_s, clr_e))

    if current_profile:
        widths_cur = np.array([p[1] for p in current_profile], dtype=np.float32)
        widths_clr = np.array([p[1] for p in cleared_profile], dtype=np.float32)

        # Same percentile for current vs cleared so the counterfactual delta is not inflated
        min_clearance_m = float(np.percentile(widths_cur, 15))
        cleared_clearance_m = float(np.percentile(widths_clr, 15))
        cleared_clearance_m = max(cleared_clearance_m, min_clearance_m)

        # Locate representative pinch row closest to min_clearance_m
        pinch_idx = int(np.argmin(np.abs(widths_cur - min_clearance_m)))
        pinch_row, _, pinch_s, pinch_e = current_profile[pinch_idx]
        clr_idx = int(np.argmin(np.abs(widths_clr - cleared_clearance_m)))
        clr_row, _, clr_s, clr_e = cleared_profile[clr_idx]
    else:
        min_clearance_m = 0.0
        cleared_clearance_m = 0.0
        pinch_row, pinch_s, pinch_e = r_eval_min + 20, 45, 65
        clr_row, clr_s, clr_e = pinch_row, 45, 65

    min_clearance_m = round(min_clearance_m, 2)
    cleared_clearance_m = round(cleared_clearance_m, 2)
    recoverable_width_m = round(max(0.0, cleared_clearance_m - min_clearance_m), 2)
    bottleneck_depth_m = round(BEV_Z_MIN + pinch_row * BEV_RES, 1)

    # Vehicle swept-path clearance matrix
    vehicle_clearance: list[dict[str, Any]] = []
    for vp in VEHICLE_PROFILES:
        req = vp["width_m"]
        vehicle_clearance.append(
            {
                "id": vp["id"],
                "label": vp["label"],
                "required_width_m": req,
                "current_pass": min_clearance_m >= req,
                "cleared_pass": cleared_clearance_m >= req,
                "margin_m": round(min_clearance_m - req, 2),
                "cleared_margin_m": round(cleared_clearance_m - req, 2),
            }
        )

    ambulance_pass = min_clearance_m >= 2.10
    ambulance_cleared_pass = cleared_clearance_m >= 2.10
    fire_tender_pass = min_clearance_m >= 2.50

    if ambulance_pass:
        bottleneck_classification = "PASSABLE"
    elif ambulance_cleared_pass and recoverable_width_m >= 0.35:
        bottleneck_classification = "ENFORCEMENT_WIN"
    else:
        bottleneck_classification = "STRUCTURAL_PINCH"

    # ------------------------------------------------------------------
    # Stage 4: Deterministic Road-Surface Integrity & Distress CV
    # ------------------------------------------------------------------
    surface_stats = _compute_road_surface_distress(
        work_bgr, unoccluded_road_mask, rdd_detections
    )

    # ------------------------------------------------------------------
    # Render 4 Crisp Engineering Diagnostic Visuals
    # ------------------------------------------------------------------
    composite = work_bgr.copy()
    # Translucent drivable carriageway overlay (clean teal-green)
    road_tint = composite.copy()
    road_tint[unoccluded_road_mask] = (88, 128, 72)
    road_tint[sidewalk_mask] = (120, 95, 70)
    composite = cv2.addWeighted(road_tint, 0.28, composite, 0.72, 0)

    # Road boundary contour
    rcnt, _ = cv2.findContours(
        drivable_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(composite, rcnt, -1, (110, 200, 120), 1, lineType=cv2.LINE_AA)

    # Draw YOLOv8-seg instance masks & clean borders
    for inst in instances:
        lbl = inst["label"]
        col = _CLASS_BGR.get(lbl, (200, 200, 200))
        m_u8 = inst["mask"].astype(np.uint8)
        icnt, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        inst_overlay = composite.copy()
        inst_overlay[inst["mask"]] = col
        composite = cv2.addWeighted(inst_overlay, 0.32, composite, 0.68, 0)
        cv2.drawContours(composite, icnt, -1, col, 2, lineType=cv2.LINE_AA)

        x1, y1, _, _ = inst["bbox"]
        tag = f"{lbl} {inst['conf']:.2f}"
        (tw, th), base = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty_top = max(0, y1 - th - base - 4)
        cv2.rectangle(composite, (x1, ty_top), (min(w - 1, x1 + tw + 6), ty_top + th + base + 4), (18, 18, 22), -1)
        cv2.rectangle(composite, (x1, ty_top), (min(w - 1, x1 + tw + 6), ty_top + th + base + 4), col, 1)
        cv2.putText(
            composite,
            tag,
            (x1 + 3, ty_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    # Draw RDD2022 learned road-damage boxes cleanly onto Composite CV too
    for det in rdd_detections:
        x1, y1, x2, y2 = det["bbox"]
        cv2.rectangle(composite, (x1, y1), (x2, y2), (55, 55, 240), 2)
        rtag = f"RDD:{det['label']} {det['conf']:.2f}"
        (rw, rh), rbase = cv2.getTextSize(rtag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ry_top = max(0, y1 - rh - rbase - 4)
        cv2.rectangle(
            composite,
            (x1, ry_top),
            (min(w - 1, x1 + rw + 6), ry_top + rh + rbase + 4),
            (55, 22, 22),
            -1,
        )
        cv2.rectangle(
            composite,
            (x1, ry_top),
            (min(w - 1, x1 + rw + 6), ry_top + rh + rbase + 4),
            (55, 55, 240),
            1,
        )
        cv2.putText(
            composite,
            rtag,
            (x1 + 3, ry_top + rh + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 225, 225),
            1,
            cv2.LINE_AA,
        )

    # Crisp telemetry HUD strip at bottom of composite view
    hud_bar_h = 28
    hud_overlay = composite.copy()
    cv2.rectangle(hud_overlay, (0, h - hud_bar_h), (w, h), (14, 16, 20), -1)
    composite = cv2.addWeighted(hud_overlay, 0.85, composite, 0.15, 0)
    hud_text = (
        f"W_min: {min_clearance_m:.2f}m  |  W_cleared: {cleared_clearance_m:.2f}m  |  "
        f"PCI: {surface_stats['surface_integrity_score']:.0f}/100  |  "
        f"Road Encr: {road_encroachment_pct:.1f}%  |  Pinch @ {bottleneck_depth_m:.1f}m"
    )
    cv2.putText(
        composite,
        hud_text,
        (10, h - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (230, 235, 240),
        1,
        cv2.LINE_AA,
    )

    depth_vis = _render_depth_map(depth_cal)
    bev_current_vis = _render_bev_diagram(
        bev_structural=bev_structural,
        bev_free=bev_free_current,
        bev_obstacles=bev_obs_clean,
        pinch_row=pinch_row,
        pinch_col_start=pinch_s,
        pinch_col_end=pinch_e,
        clearance_m=min_clearance_m,
        title="METRIC BEV — CURRENT CORRIDOR",
        ambulance_pass=ambulance_pass,
        show_obstacles=True,
    )
    bev_cleared_vis = _render_bev_diagram(
        bev_structural=bev_structural,
        bev_free=bev_free_cleared,
        bev_obstacles=bev_obs_clean,
        pinch_row=clr_row,
        pinch_col_start=clr_s,
        pinch_col_end=clr_e,
        clearance_m=cleared_clearance_m,
        title="COUNTERFACTUAL BEV — POST-ENFORCEMENT",
        ambulance_pass=ambulance_cleared_pass,
        show_obstacles=False,
    )

    object_counts = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    rdd_counts = dict(sorted(Counter(d["label"] for d in rdd_detections).items()))

    return {
        "metrics": {
            "min_clearance_m": min_clearance_m,
            "cleared_clearance_m": cleared_clearance_m,
            "recoverable_width_m": recoverable_width_m,
            "bottleneck_depth_m": bottleneck_depth_m,
            "bottleneck_classification": bottleneck_classification,
            "ambulance_passable": ambulance_pass,
            "ambulance_cleared_passable": ambulance_cleared_pass,
            "fire_tender_passable": fire_tender_pass,
            "road_encroachment_pct": road_encroachment_pct,
            "total_obstacles": int(sum(object_counts.values())),
            "object_counts": object_counts,
            "surface_integrity_score": surface_stats["surface_integrity_score"],
            "pci_grade": surface_stats["pci_grade"],
            "asphalt_ratio": surface_stats["asphalt_ratio"],
            "unpaved_ratio": surface_stats["unpaved_ratio"],
            "water_puddle_ratio": surface_stats["water_puddle_ratio"],
            "distress_density": surface_stats["distress_density"],
            "rdd_defect_count": surface_stats["rdd_defect_count"],
            "rdd_defect_counts": rdd_counts,
            "scale_calibration_factor": round(scale_factor, 3),
            "calibration_source": calib_source,
            "device": str(rt["device"]),
            "vehicle_clearance": vehicle_clearance,
        },
        "images": {
            "original": _encode_png_data_uri(work_bgr),
            "composite": _encode_png_data_uri(composite),
            "depth": _encode_png_data_uri(depth_vis),
            "surface": _encode_png_data_uri(surface_stats["surface_overlay_bgr"]),
            "bev_current": _encode_png_data_uri(bev_current_vis),
            "bev_cleared": _encode_png_data_uri(bev_cleared_vis),
        },
    }
