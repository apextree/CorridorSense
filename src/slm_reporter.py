"""Local Small Language Model (SLM) reporter using Qwen2.5-0.5B-Instruct.

Role separation:
  - Computer Vision models (YOLOv8-seg + SegFormer-B0 + Depth-Anything-V2 Metric + Pavement PCI)
    perform 100% of visual perception and physical measurement.
  - This local SLM strictly consumes the structured CV telemetry JSON to write:
      1. A clean, plain-English 2-sentence report for each uploaded street image.
      2. An aggregated municipal action summary combining all audited images.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

APP_DIR = Path(__file__).resolve().parent.parent
HF_CACHE_DIR = APP_DIR / "models" / "hf_cache"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

SLM_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

_SLM_RUNTIME: dict[str, Any] = {}


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def is_slm_cached() -> bool:
    return any(HF_CACHE_DIR.glob("models--Qwen--Qwen2.5-0.5B-Instruct*"))


def load_slm() -> dict[str, Any]:
    """Lazily load and cache the local Qwen2.5-0.5B-Instruct Small Language Model."""
    if _SLM_RUNTIME.get("loaded"):
        return _SLM_RUNTIME

    device = _get_device()
    kwargs: dict[str, Any] = {"cache_dir": str(HF_CACHE_DIR)}

    tokenizer = AutoTokenizer.from_pretrained(SLM_MODEL_ID, **kwargs)
    dtype = torch.float16 if device.type == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        SLM_MODEL_ID,
        dtype=dtype,
        **kwargs,
    ).to(device)
    model.eval()

    _SLM_RUNTIME.update(
        {
            "loaded": True,
            "device": device,
            "tokenizer": tokenizer,
            "model": model,
            "model_name": SLM_MODEL_ID,
        }
    )
    return _SLM_RUNTIME


def _has_hallucinated_numbers(text: str, allowed_numbers: set[str]) -> bool:
    """Reject SLM text if it invents currency, unverified percentages, or numbers not in CV facts."""
    lower = text.lower()
    if "$" in text or "per square meter" in lower or "congestion by" in lower:
        return True
    found = re.findall(r"\d+(?:\.\d+)?", text)
    for num in found:
        # Allow exact match or rounded integer version of an allowed number
        if num not in allowed_numbers and str(int(round(float(num)))) not in allowed_numbers:
            return True
    return False


def _trim_to_complete_sentence(text: str) -> str:
    text = text.strip()
    if text and text[-1] in ".!?":
        return text
    last_period = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
    return text[: last_period + 1].strip() if last_period > 25 else text


def _run_slm_chat(system_prompt: str, user_prompt: str, max_new_tokens: int = 180) -> str:
    """Run deterministic greedy generation on the local Small Language Model."""
    rt = load_slm()
    tokenizer = rt["tokenizer"]
    model = rt["model"]
    device = rt["device"]

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(device)

    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.eos_token_id,
        )

    gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
    raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    # Clean any stray markdown code fences or extra blank lines
    raw = re.sub(r"```[a-zA-Z]*\n?|```", "", raw).strip()
    return _trim_to_complete_sentence(raw)


def _fallback_image_report(filename: str, metrics: dict[str, Any], audit: dict[str, Any]) -> str:
    w_min = float(metrics.get("min_clearance_m", 0.0))
    w_clr = float(metrics.get("cleared_clearance_m", w_min))
    pci = float(metrics.get("surface_integrity_score", 0.0))
    amb = "can pass" if metrics.get("ambulance_passable") else "cannot pass"
    cls = metrics.get("bottleneck_classification", "PASSABLE")
    extra = (
        f" Clearing parked obstructions would widen the lane to {w_clr:.2f}m and restore access."
        if cls == "ENFORCEMENT_WIN"
        else ""
    )
    return (
        f"This street has {w_min:.2f}m of clear width (an ambulance {amb}) and a road surface "
        f"score of {pci:.0f}/100 ({audit.get('primary_defect')}).{extra} "
        f"Recommended action: {audit.get('recommended_action')}"
    )


def generate_image_simple_report(
    filename: str,
    metrics: dict[str, Any],
    audit: dict[str, Any],
) -> tuple[str, str]:
    """Generate a clean, plain-English 2-sentence report strictly grounded in CV facts.

    Returns:
        (report_text, engine_name)
    """
    w_min = float(metrics.get("min_clearance_m", 0.0))
    w_clr = float(metrics.get("cleared_clearance_m", w_min))
    pci = float(metrics.get("surface_integrity_score", 0.0))
    amb_ok = bool(metrics.get("ambulance_passable", False))
    cls = str(metrics.get("bottleneck_classification", "PASSABLE"))
    obs = metrics.get("object_counts", {})
    obs_str = ", ".join(f"{v} {k}(s)" for k, v in obs.items()) if obs else "no major obstacles"
    rdd = metrics.get("rdd_defect_counts", {})
    rdd_str = (
        ", ".join(f"{v} {k.replace('_', ' ')}(s)" for k, v in rdd.items())
        if rdd
        else "none"
    )

    amb_fact = "Ambulance (2.10m) CAN pass safely." if amb_ok else "Ambulance (2.10m) CANNOT pass (BLOCKED)."
    if cls == "ENFORCEMENT_WIN":
        fix_fact = (
            f"Removing parked vehicles/obstacles widens the street to {w_clr:.2f}m and restores ambulance access."
        )
    elif cls == "STRUCTURAL_PINCH":
        fix_fact = (
            f"Even if vehicles are removed, the alley is only {w_clr:.2f}m wide, so use compact responder units and clear static stalls."
        )
    else:
        fix_fact = str(audit.get("recommended_action", "Maintain routine inspection."))

    system_prompt = (
        "Rewrite the verified road inspection facts below into exactly 2 short, clear, "
        "plain-English sentences for a city official. Do NOT change any numbers or flip "
        "whether an ambulance can or cannot pass. No bullet points."
    )
    user_prompt = (
        f"Street: {filename}\n"
        f"- Measured clear width: {w_min:.2f} meters\n"
        f"- {amb_fact}\n"
        f"- Road surface score: {pci:.0f}/100 ({audit.get('primary_defect')})\n"
        f"- Detected road damage (RDD2022 model): {rdd_str}\n"
        f"- Detected traffic/obstacles: {obs_str}\n"
        f"- Required action: {fix_fact}"
    )

    allowed_nums = {
        f"{w_min:.2f}",
        f"{w_clr:.2f}",
        str(int(round(w_min))),
        str(int(round(w_clr))),
        str(int(round(pci))),
        "100",
        "2.1",
        "2.10",
        "0",
    }
    for count in obs.values():
        allowed_nums.add(str(int(count)))
    for count in rdd.values():
        allowed_nums.add(str(int(count)))

    try:
        text = _run_slm_chat(system_prompt, user_prompt, max_new_tokens=135)
        # Guardrail: never flip ambulance passability, and never invent numbers
        lower = text.lower()
        contradiction = (
            (not amb_ok and ("can pass" in lower or "fitting inside" in lower or "wide enough" in lower))
            or (amb_ok and ("cannot pass" in lower or "no ambulance passing" in lower or "unsuitable" in lower or "blocked" in lower))
        )
        if (
            len(text) >= 40
            and not contradiction
            and not _has_hallucinated_numbers(text, allowed_nums)
        ):
            return text, "Qwen2.5-0.5B-Instruct (Local SLM)"
    except Exception:  # noqa: BLE001
        pass

    return _fallback_image_report(filename, metrics, audit), "Deterministic CV Report"


def generate_aggregated_batch_report(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate all audited street images into a clean, easy-to-read municipal report."""
    if not records:
        return {
            "engine": "None",
            "executive_summary": "Upload street photos to generate an aggregated inspection report.",
            "priority_actions": [],
        }

    compact_items = [
        {
            "street": r["display_name"],
            "width_m": r["metrics"]["min_clearance_m"],
            "cleared_width_m": r["metrics"]["cleared_clearance_m"],
            "ambulance_pass": r["metrics"]["ambulance_passable"],
            "bottleneck": r["metrics"]["bottleneck_classification"],
            "surface_pci": r["metrics"]["surface_integrity_score"],
            "issue": r["audit"]["primary_defect"],
            "cost_tier": r["audit"]["intervention_cost_tier"],
        }
        for r in records
    ]

    # Deterministic priority bullets (always accurate & zero hallucination on names/numbers)
    priority_actions: list[dict[str, str]] = []
    for r in records:
        m = r["metrics"]
        a = r["audit"]
        if not m["ambulance_passable"] and m["bottleneck_classification"] == "ENFORCEMENT_WIN":
            priority_actions.append(
                {
                    "tag": "QUICK WIN",
                    "tone": "warn",
                    "street": r["display_name"],
                    "detail": (
                        f"Clear parked vehicles/vendors to expand width from {m['min_clearance_m']:.2f}m "
                        f"to {m['cleared_clearance_m']:.2f}m — immediately restores ambulance access."
                    ),
                }
            )
        elif a["intervention_cost_tier"] == "High Cost (Civil Engineering / Paving)":
            priority_actions.append(
                {
                    "tag": "PAVING",
                    "tone": "fail",
                    "street": r["display_name"],
                    "detail": (
                        f"Schedule resurfacing & drainage repair (Surface PCI {m['surface_integrity_score']:.0f}/100; "
                        f"{m['unpaved_ratio']:.0f}% unpaved/degraded)."
                    ),
                }
            )
        elif not m["ambulance_passable"]:
            priority_actions.append(
                {
                    "tag": "BLOCKED",
                    "tone": "fail",
                    "street": r["display_name"],
                    "detail": (
                        f"Structural pinch at {m['min_clearance_m']:.2f}m (<2.10m ambulance limit); "
                        f"clear static encroachments and route compact emergency responders."
                    ),
                }
            )
        else:
            priority_actions.append(
                {
                    "tag": "PASSABLE",
                    "tone": "pass",
                    "street": r["display_name"],
                    "detail": (
                        f"Passable ({m['min_clearance_m']:.2f}m width, PCI {m['surface_integrity_score']:.0f}/100); "
                        "keep on routine monitoring."
                    ),
                }
            )

    # Use local SLM to synthesize a single smooth executive paragraph (never a raw list)
    system_prompt = (
        "Write one smooth, professional 2-sentence executive summary paragraph for a city mayor "
        "based strictly on the audit summary below. Do not use bullet points or lists."
    )
    user_prompt = (
        f"Summary: We audited {summary['total_corridors']} street photos. "
        f"{summary['ambulance_fail_count']} streets currently block a 2.10m ambulance. "
        f"{summary['enforcement_wins']} blocked streets can be reopened immediately with low-cost traffic enforcement. "
        f"{summary['capital_paving_sites']} streets need civil road paving, and the average pavement score is {summary['mean_pci_score']:.0f}/100."
    )

    engine = "Deterministic CV Summary"
    exec_summary = (
        f"Across {summary['total_corridors']} audited street images, "
        f"{summary['ambulance_fail_count']} currently block standard 2.10m ambulance access "
        f"and average pavement integrity is {summary['mean_pci_score']:.0f}/100. "
        f"{summary['enforcement_wins']} blocked street(s) can be reopened immediately through "
        f"low-cost traffic enforcement without construction, while {summary['capital_paving_sites']} "
        f"degraded street(s) require capital resurfacing."
    )

    allowed_nums = {
        str(summary["total_corridors"]),
        str(summary["ambulance_fail_count"]),
        str(summary["ambulance_pass_count"]),
        str(summary["enforcement_wins"]),
        str(summary["capital_paving_sites"]),
        str(int(round(summary["mean_pci_score"]))),
        "100",
        "2.1",
        "2.10",
    }

    try:
        slm_text = _run_slm_chat(system_prompt, user_prompt, max_new_tokens=130)
        if (
            len(slm_text) >= 50
            and "\n-" not in slm_text
            and str(summary["total_corridors"]) in slm_text
            and not _has_hallucinated_numbers(slm_text, allowed_nums)
        ):
            exec_summary = slm_text
            engine = "Qwen2.5-0.5B-Instruct (Local SLM)"
    except Exception:  # noqa: BLE001
        pass

    return {
        "engine": engine,
        "executive_summary": exec_summary,
        "priority_actions": priority_actions,
    }
