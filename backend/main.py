"""FastAPI Backend for CorridorSense (No-Map Batch Upload + 4-Stage CV + Local SLM Reporter)."""

from __future__ import annotations

import os
import sys
import time
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src.geometric_cv import (  # noqa: E402
    RDD_WEIGHTS,
    analyze_corridor_geometric,
    estimate_hfov_from_bytes,
    get_device,
)
from src.slm_reporter import (  # noqa: E402
    SLM_MODEL_ID,
    generate_aggregated_batch_report,
    generate_image_simple_report,
    is_slm_cached,
)
from src.triage_agent import audit_single_corridor  # noqa: E402

DEMO_DIR = APP_DIR / "demo_images"
SAMPLE_DIR = APP_DIR / "sample_images"
PUBLIC_DEMO = os.getenv("CORRIDORSENSE_PUBLIC_DEMO") == "1"
FRONTEND_DIST = APP_DIR / "frontend" / "dist"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

app = FastAPI(
    title="CorridorSense CV + SLM Audit API",
    version="2.1.0",
    description="4-Stage Geometric & Semantic CV + Local Small Language Model Municipal Reporter",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _list_sample_files() -> list[Path]:
    directories = (SAMPLE_DIR,) if PUBLIC_DEMO else (DEMO_DIR, SAMPLE_DIR)
    for directory in directories:
        if not directory.is_dir():
            continue
        images = sorted(
            (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.name.lower(),
        )
        if images:
            return images
    return []


def _pretty_name(filename: str) -> str:
    stem = Path(filename).stem
    return stem.replace("_", " ").replace("-", " ").title()


def _audit_single_image(
    filename: str,
    raw_bytes: bytes,
    conf_threshold: float,
    hfov_deg: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    pil_img = Image.open(BytesIO(raw_bytes)).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # Prefer EXIF FocalLengthIn35mmFilm when present; otherwise keep UI/API default
    resolved_hfov, hfov_source = estimate_hfov_from_bytes(raw_bytes, fallback_deg=hfov_deg)

    # 1. Pure Computer Vision (4-stage geometric & semantic pipeline)
    cv_out = analyze_corridor_geometric(
        image_bgr=bgr,
        conf_threshold=conf_threshold,
        hfov_deg=resolved_hfov,
    )
    cv_out["metrics"]["hfov_deg"] = resolved_hfov
    cv_out["metrics"]["hfov_source"] = hfov_source

    # 2. Structured engineering triage classification
    audit_obj = audit_single_corridor(cv_out["metrics"])
    audit_dict = audit_obj.model_dump()

    # 3. Local Small Language Model plain-English report for this image
    simple_report, slm_engine = generate_image_simple_report(
        filename=_pretty_name(filename),
        metrics=cv_out["metrics"],
        audit=audit_dict,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "id": str(uuid.uuid4())[:8],
        "filename": filename,
        "display_name": _pretty_name(filename),
        "inference_ms": elapsed_ms,
        "metrics": cv_out["metrics"],
        "audit": audit_dict,
        "simple_report": simple_report,
        "slm_engine": slm_engine,
        "images": cv_out["images"],
    }


def _compute_batch_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "total_corridors": 0,
            "ambulance_pass_count": 0,
            "ambulance_fail_count": 0,
            "fire_tender_pass_count": 0,
            "enforcement_wins": 0,
            "structural_pinches": 0,
            "capital_paving_sites": 0,
            "worst_clearance_m": 0.0,
            "mean_pci_score": 0.0,
        }
    total = len(records)
    amb_pass = sum(1 for r in records if r["metrics"]["ambulance_passable"])
    fire_pass = sum(1 for r in records if r["metrics"]["fire_tender_passable"])
    enf_wins = sum(
        1 for r in records if r["metrics"]["bottleneck_classification"] == "ENFORCEMENT_WIN"
    )
    structural = sum(
        1 for r in records if r["metrics"]["bottleneck_classification"] == "STRUCTURAL_PINCH"
    )
    paving = sum(
        1
        for r in records
        if r["audit"]["intervention_cost_tier"] == "High Cost (Civil Engineering / Paving)"
    )
    worst_w = min(float(r["metrics"]["min_clearance_m"]) for r in records)
    mean_pci = sum(float(r["metrics"]["surface_integrity_score"]) for r in records) / total

    return {
        "total_corridors": total,
        "ambulance_pass_count": amb_pass,
        "ambulance_fail_count": total - amb_pass,
        "fire_tender_pass_count": fire_pass,
        "enforcement_wins": enf_wins,
        "structural_pinches": structural,
        "capital_paving_sites": paving,
        "worst_clearance_m": round(worst_w, 2),
        "mean_pci_score": round(mean_pci, 1),
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": str(get_device()),
        "slm_model": SLM_MODEL_ID,
        "slm_cached": is_slm_cached(),
        "rdd2022_weights_loaded": RDD_WEIGHTS.exists(),
        "sample_count": len(_list_sample_files()),
    }


@app.post("/api/audit/sample-gallery")
def audit_sample_gallery(
    conf_threshold: float = 0.25,
    hfov_deg: float = 65.0,
) -> dict[str, Any]:
    files = _list_sample_files()
    if not files:
        raise HTTPException(status_code=404, detail="No images found in demo_images/ or sample_images/.")

    t_start = time.perf_counter()
    records = [
        _audit_single_image(p.name, p.read_bytes(), conf_threshold, hfov_deg)
        for p in files
    ]
    records.sort(
        key=lambda r: (
            r["audit"]["severity_score"],
            -r["metrics"]["min_clearance_m"],
            -r["metrics"]["surface_integrity_score"],
        ),
        reverse=True,
    )
    summary = _compute_batch_summary(records)
    aggregated_report = generate_aggregated_batch_report(records, summary)
    return {
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "summary": summary,
        "aggregated_report": aggregated_report,
        "records": records,
    }


@app.post("/api/audit/batch")
async def audit_batch(
    files: list[UploadFile] = File(...),
    conf_threshold: float = Form(0.25),
    hfov_deg: float = Form(65.0),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one street corridor image.")

    t_start = time.perf_counter()
    records: list[dict[str, Any]] = []
    for idx, upload in enumerate(files):
        raw = await upload.read()
        if not raw:
            continue
        fname = upload.filename or f"street_{idx + 1}.jpg"
        records.append(_audit_single_image(fname, raw, conf_threshold, hfov_deg))

    records.sort(
        key=lambda r: (
            r["audit"]["severity_score"],
            -r["metrics"]["min_clearance_m"],
        ),
        reverse=True,
    )
    summary = _compute_batch_summary(records)
    aggregated_report = generate_aggregated_batch_report(records, summary)
    return {
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "summary": summary,
        "aggregated_report": aggregated_report,
        "records": records,
    }


if (FRONTEND_DIST / "index.html").is_file():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/")
    def serve_spa() -> FileResponse:
        return FileResponse(FRONTEND_DIST / "index.html")
