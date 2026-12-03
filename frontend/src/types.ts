export interface VehicleClearance {
  id: string;
  label: string;
  required_width_m: number;
  current_pass: boolean;
  cleared_pass: boolean;
  margin_m: number;
  cleared_margin_m: number;
}

export interface CorridorMetrics {
  min_clearance_m: number;
  cleared_clearance_m: number;
  recoverable_width_m: number;
  bottleneck_depth_m: number;
  bottleneck_classification: 'PASSABLE' | 'ENFORCEMENT_WIN' | 'STRUCTURAL_PINCH';
  ambulance_passable: boolean;
  ambulance_cleared_passable: boolean;
  fire_tender_passable: boolean;
  road_encroachment_pct: number;
  total_obstacles: number;
  object_counts: Record<string, number>;
  surface_integrity_score: number;
  pci_grade: string;
  asphalt_ratio: number;
  unpaved_ratio: number;
  water_puddle_ratio: number;
  distress_density: number;
  rdd_defect_count: number;
  scale_calibration_factor: number;
  calibration_source: string;
  device: string;
  vehicle_clearance: VehicleClearance[];
}

export interface CorridorAuditDecision {
  primary_defect: string;
  severity_score: number;
  emergency_vehicle_passable: boolean;
  estimated_clearance_status: string;
  recommended_action: string;
  intervention_cost_tier: string;
  technical_reasoning: string;
}

export interface CorridorImages {
  original: string;
  composite: string;
  depth: string;
  surface: string;
  bev_current: string;
  bev_cleared: string;
}

export interface CorridorRecord {
  id: string;
  filename: string;
  display_name: string;
  inference_ms: number;
  metrics: CorridorMetrics;
  audit: CorridorAuditDecision;
  simple_report: string;
  slm_engine: string;
  images: CorridorImages;
}

export interface BatchSummary {
  total_corridors: number;
  ambulance_pass_count: number;
  ambulance_fail_count: number;
  fire_tender_pass_count: number;
  enforcement_wins: number;
  structural_pinches: number;
  capital_paving_sites: number;
  worst_clearance_m: number;
  mean_pci_score: number;
}

export interface PriorityActionItem {
  tag: string;
  tone: 'pass' | 'warn' | 'fail';
  street: string;
  detail: string;
}

export interface AggregatedReport {
  engine: string;
  executive_summary: string;
  priority_actions: PriorityActionItem[];
}

export interface AuditBatchResponse {
  elapsed_s: number;
  summary: BatchSummary;
  aggregated_report: AggregatedReport;
  records: CorridorRecord[];
}

export interface HealthStatus {
  status: string;
  device: string;
  slm_model: string;
  slm_cached: boolean;
  rdd2022_weights_loaded: boolean;
  sample_count: number;
}
