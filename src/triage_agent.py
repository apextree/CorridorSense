"""Rule-based triage for the width and surface estimates."""

from __future__ import annotations

from typing import Any

from src.schemas import CorridorAudit

_VEHICLE_CLASSES = {"motorcycle", "bicycle", "car", "bus", "truck"}
_PEDESTRIAN_VENDOR_CLASSES = {"person", "bench", "suitcase", "potted plant"}



def audit_single_corridor(cv_metrics: dict[str, Any]) -> CorridorAudit:
    """Translate geometric and surface measurements into review priorities."""
    w_min = float(cv_metrics["min_clearance_m"])
    w_cleared = float(cv_metrics.get("cleared_clearance_m", w_min))
    surface_score = float(cv_metrics.get("surface_integrity_score", 75.0))
    unpaved_ratio = float(cv_metrics.get("unpaved_ratio", 0.0))
    water_ratio = float(cv_metrics.get("water_puddle_ratio", 0.0))
    distress_density = float(cv_metrics.get("distress_density", 0.0))
    b_class = str(cv_metrics.get("bottleneck_classification", "PASSABLE"))
    counts: dict[str, int] = dict(cv_metrics.get("object_counts", {}))
    total_obs = int(cv_metrics.get("total_obstacles", sum(counts.values())))
    encr_pct = float(cv_metrics.get("road_encroachment_pct", 0.0))
    recoverable = max(0.0, round(w_cleared - w_min, 2))

    vehicle_count = sum(counts.get(c, 0) for c in _VEHICLE_CLASSES)
    ped_vendor_count = sum(counts.get(c, 0) for c in _PEDESTRIAN_VENDOR_CLASSES)
    two_wheeler_count = counts.get("motorcycle", 0) + counts.get("bicycle", 0)

    emergency_pass = w_min >= 2.10
    if w_min < 1.80:
        clearance_status = "Critical Choke (<1.8m)"
    elif w_min < 3.00:
        clearance_status = "Restricted (1.8m - 3.0m)"
    else:
        clearance_status = "Passable (>3.0m)"

    rdd_count = int(cv_metrics.get("rdd_defect_count", 0))

    # Decide primary defect from quantitative geometric + learned RDD2022 + surface signals
    failed_surface = (surface_score < 50.0) or (unpaved_ratio >= 38.0)
    learned_damage = rdd_count >= 1
    severe_surface = (surface_score < 62.0) or (rdd_count >= 2) or (unpaved_ratio >= 25.0)
    moderate_surface = learned_damage or (surface_score < 70.0)

    if failed_surface:
        primary_defect = "Unpaved / Damaged Road Surface"
        cost_tier = "High Cost (Civil Engineering / Paving)"
        action = (
            f"Queue segment for municipal base-course resurfacing and drainage grading "
            f"(Surface PCI {surface_score:.0f}/100; {unpaved_ratio:.0f}% unpaved/degraded, "
            f"{rdd_count} learned RDD2022 defect(s))."
        )
        severity = 5 if (surface_score < 38.0 or not emergency_pass) else 4
    elif not emergency_pass and b_class == "ENFORCEMENT_WIN":
        if vehicle_count >= ped_vendor_count and vehicle_count > 0:
            primary_defect = "Two-Wheeler / Vehicle Encroachment"
            cost_tier = "Low Cost (Traffic Enforcement)"
            action = (
                f"Dispatch ward traffic marshals to clear curb-side parked vehicles/two-wheelers; "
                f"the width estimate suggests +{recoverable:.2f}m recovery (to {w_cleared:.2f}m), above the ambulance width threshold."
            )
        else:
            primary_defect = "Pedestrian / Vendor Bottleneck"
            cost_tier = "Low Cost (Traffic Enforcement)"
            action = (
                f"Enforce pedestrian/vendor setback markings along the active choke point to recover "
                f"+{recoverable:.2f}m of carriageway width ({w_min:.2f}m -> {w_cleared:.2f}m)."
            )
        severity = 5 if w_min < 1.60 else 4
    elif not emergency_pass:
        # Structural pinch or dense crowd/vendor/vehicle obstruction
        if ped_vendor_count > vehicle_count and ped_vendor_count >= 4:
            primary_defect = "Pedestrian / Vendor Bottleneck"
            cost_tier = "Low Cost (Traffic Enforcement)"
            action = (
                f"Clear congested market vendors and pedestrian choke points reducing corridor width "
                f"to {w_min:.2f}m; designate compact responder routing for permanent narrow geometry."
            )
        elif vehicle_count > 0:
            primary_defect = "Two-Wheeler / Vehicle Encroachment"
            cost_tier = "Low Cost (Traffic Enforcement)"
            action = (
                f"Restrict curb-side parking along this narrow corridor ({w_min:.2f}m clearance) "
                "and designate compact responder routing until encroachment is cleared."
            )
        else:
            primary_defect = "Construction Debris / Dumping"
            cost_tier = "Medium Cost (Sanitation / Clearance)"
            action = (
                f"Dispatch municipal clearance crew to remove edge material/debris restricting "
                f"navigable clearance to {w_min:.2f}m (<2.10m ambulance threshold)."
            )
        severity = 5 if w_min < 1.55 else 4
    elif severe_surface:
        primary_defect = "Unpaved / Damaged Road Surface"
        cost_tier = "High Cost (Civil Engineering / Paving)"
        action = (
            f"Schedule targeted asphalt patching and pothole repair "
            f"({rdd_count} RDD2022 defect(s) detected; Surface PCI {surface_score:.0f}/100)."
        )
        severity = 4 if (rdd_count >= 2 or surface_score < 58.0) else 3
    elif moderate_surface:
        primary_defect = "Unpaved / Damaged Road Surface"
        cost_tier = "Medium Cost (Sanitation / Clearance)" if rdd_count == 1 else "High Cost (Civil Engineering / Paving)"
        action = (
            f"Schedule preventive crack sealing / patching "
            f"({rdd_count} RDD2022 defect(s); Surface PCI {surface_score:.0f}/100)."
        )
        severity = 3
    elif encr_pct >= 18.0 and total_obs >= 3:
        primary_defect = (
            "Two-Wheeler / Vehicle Encroachment"
            if two_wheeler_count >= ped_vendor_count
            else "Pedestrian / Vendor Bottleneck"
        )
        cost_tier = "Low Cost (Traffic Enforcement)"
        action = (
            f"Maintain curb-side parking enforcement to keep carriageway width ({w_min:.2f}m) "
            "above the 2.50m fire-tender safety margin."
        )
        severity = 3 if w_min < 2.50 else 2
    else:
        primary_defect = "Clear Corridor"
        cost_tier = "No Action Required"
        action = (
            f"Maintain routine periodic inspection; corridor satisfies emergency clearance "
            f"({w_min:.2f}m) with PCI {surface_score:.0f}/100 surface integrity."
        )
        severity = 1 if (w_min >= 2.80 and surface_score >= 78.0) else 2

    counts_str = ", ".join(f"{k}:{v}" for k, v in counts.items()) if counts else "none"
    reasoning = (
        f"The top-down projection estimated clear width W_min={w_min:.2f}m "
        f"(post-enforcement counterfactual W_cleared={w_cleared:.2f}m, {total_obs} segmented obstacles: {counts_str}). "
        f"Road-masked pavement CV scored Surface Integrity {surface_score:.0f}/100 "
        f"({unpaved_ratio:.0f}% unpaved/soil, {water_ratio:.0f}% standing water, {distress_density:.1f}% distress density)."
    )

    return CorridorAudit(
        primary_defect=primary_defect,
        severity_score=severity,
        emergency_vehicle_passable=emergency_pass,
        estimated_clearance_status=clearance_status,
        recommended_action=action,
        intervention_cost_tier=cost_tier,
        technical_reasoning=reasoning,
    )
