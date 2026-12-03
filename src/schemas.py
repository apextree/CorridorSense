"""Structured Pydantic schemas for CorridorSense municipal triage outputs."""

from typing import Literal

from pydantic import BaseModel, Field


class CorridorAudit(BaseModel):
    """Structured municipal corridor triage assessment."""

    primary_defect: Literal[
        "Two-Wheeler / Vehicle Encroachment",
        "Unpaved / Damaged Road Surface",
        "Construction Debris / Dumping",
        "Pedestrian / Vendor Bottleneck",
        "Clear Corridor",
    ] = Field(
        description="Primary physical obstruction or road-surface defect observed in the corridor."
    )
    severity_score: int = Field(
        ge=1,
        le=5,
        description="Triage severity rating from 1 (Minor/Nominal) to 5 (Critical/Impassable).",
    )
    emergency_vehicle_passable: bool = Field(
        description="True if the estimated clearance meets the application's 2.10 m ambulance threshold."
    )
    estimated_clearance_status: Literal[
        "Passable (>3.0m)",
        "Restricted (1.8m - 3.0m)",
        "Critical Choke (<1.8m)",
    ] = Field(
        description="Estimated unobstructed navigable corridor width."
    )
    recommended_action: str = Field(
        description="Concise, 1-sentence actionable municipal work-order directive."
    )
    intervention_cost_tier: Literal[
        "Low Cost (Traffic Enforcement)",
        "Medium Cost (Sanitation / Clearance)",
        "High Cost (Civil Engineering / Paving)",
        "No Action Required",
    ] = Field(
        description="Municipal budget and operational cost tier for the recommended intervention."
    )
    technical_reasoning: str = Field(
        description="Summary of the estimated widths, occupancy, and visible surface condition."
    )
