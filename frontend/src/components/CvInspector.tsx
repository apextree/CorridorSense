import React, { useState } from 'react';
import { CorridorRecord } from '../types';

interface CvInspectorProps {
  record: CorridorRecord | null;
}

type ViewportLayer = 'composite' | 'depth' | 'surface' | 'original';

export const CvInspector: React.FC<CvInspectorProps> = ({ record }) => {
  const [layer, setLayer] = useState<ViewportLayer>('composite');
  const [simulateEnforcement, setSimulateEnforcement] = useState(false);
  const [showTechDetails, setShowTechDetails] = useState(false);

  if (!record) {
    return (
      <div style={{ padding: '48px 0' }}>
        <div className="label">No Street Selected</div>
        <p style={{ marginTop: 10, color: 'var(--ink-secondary)' }}>
          Select an audited street from the left index to inspect CV layers and metric BEV clearance.
        </p>
      </div>
    );
  }

  const { metrics, audit, images } = record;
  const activeWidth = simulateEnforcement
    ? metrics.cleared_clearance_m
    : metrics.min_clearance_m;
  const activeBevImg = simulateEnforcement ? images.bev_cleared : images.bev_current;
  const activeAmbPass = simulateEnforcement
    ? metrics.ambulance_cleared_passable
    : metrics.ambulance_passable;

  return (
    <div className="enter">
      {/* Header */}
      <div className="inspector-header">
        <div>
          <div className="label">
            {audit.primary_defect} &middot; {audit.intervention_cost_tier}
          </div>
          <h1 className="report-title" style={{ marginTop: 6 }}>
            {record.display_name}
          </h1>
        </div>

        <div className="inspector-figures">
          <div className="figure-block">
            <span className="label">Clear Width</span>
            <span
              className="figure-val"
              style={{ color: activeWidth >= 2.1 ? 'var(--ink)' : 'var(--accent)' }}
            >
              {activeWidth.toFixed(2)}m
            </span>
          </div>
          <div className="figure-block">
            <span className="label">Surface PCI</span>
            <span
              className="figure-val"
              style={{
                color: metrics.surface_integrity_score < 60 ? 'var(--accent)' : 'var(--ink)',
              }}
            >
              {metrics.surface_integrity_score.toFixed(0)}/100
            </span>
          </div>
          <div className="figure-block">
            <span className="label">Ambulance 2.1m</span>
            <span className={`marker ${activeAmbPass ? 'marker-solid' : 'marker-critical'}`}>
              {activeAmbPass ? 'PASS' : 'BLOCKED'}
            </span>
          </div>
        </div>
      </div>

      {/* Asymmetric 7 / 5 Visual Diagnostics */}
      <div className="viewport-split">
        <div className="viewport-module">
          <div className="module-bar">
            <span className="label">01 / Optical &amp; Semantic Layer</span>
            <div className="layer-tabs">
              {(
                [
                  ['composite', 'CV'],
                  ['depth', 'Depth'],
                  ['surface', 'Surface'],
                  ['original', 'Raw'],
                ] as [ViewportLayer, string][]
              ).map(([key, lbl]) => (
                <button
                  key={key}
                  className={`layer-tab ${layer === key ? 'active' : ''}`}
                  onClick={() => setLayer(key)}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>
          <div className="viewport-frame">
            <img src={images[layer]} alt={`${record.filename} - ${layer}`} />
          </div>
        </div>

        <div className="viewport-module">
          <div className="module-bar">
            <span className="label">02 / Top-Down BEV</span>
            <div className="layer-tabs">
              <button
                className={`layer-tab ${!simulateEnforcement ? 'active' : ''}`}
                onClick={() => setSimulateEnforcement(false)}
              >
                Current
              </button>
              <button
                className={`layer-tab ${simulateEnforcement ? 'active-accent' : ''}`}
                onClick={() => setSimulateEnforcement(true)}
              >
                If Cleared (+{metrics.recoverable_width_m.toFixed(1)}m)
              </button>
            </div>
          </div>
          <div className="viewport-frame">
            <img src={activeBevImg} alt="Top-Down Metric BEV Clearance" />
          </div>
        </div>
      </div>

      {/* Asymmetric 5 / 7 Vehicle Fit + Plain-English Street Report */}
      <div className="detail-split">
        <div className="detail-module">
          <div className="label" style={{ marginBottom: 12 }}>
            Emergency Vehicle Envelope {simulateEnforcement ? '(Post-Enforcement)' : '(Current)'}
          </div>
          {metrics.vehicle_clearance.map((vc) => {
            const pass = simulateEnforcement ? vc.cleared_pass : vc.current_pass;
            const margin = simulateEnforcement ? vc.cleared_margin_m : vc.margin_m;
            const pct = Math.min(100, Math.max(6, (activeWidth / 3.2) * 100));
            return (
              <div key={vc.id} className="vehicle-line">
                <span>
                  <strong>{vc.label}</strong>{' '}
                  <span className="mono" style={{ color: 'var(--ink-secondary)', fontSize: 11 }}>
                    {vc.required_width_m.toFixed(2)}m
                  </span>
                </span>
                <div className="metric-bar-track">
                  <div
                    className="metric-bar-fill"
                    style={{
                      width: `${pct}%`,
                      background: pass ? 'var(--ink)' : 'var(--accent)',
                    }}
                  />
                </div>
                <span
                  className="mono"
                  style={{
                    textAlign: 'right',
                    fontSize: 12,
                    fontWeight: 600,
                    color: pass ? 'var(--ink)' : 'var(--accent)',
                  }}
                >
                  {margin >= 0 ? `+${margin.toFixed(2)}m` : `${margin.toFixed(2)}m`}
                </span>
              </div>
            );
          })}
        </div>

        <div className="detail-module">
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'baseline',
              marginBottom: 12,
            }}
          >
            <span className="label">Street Inspection Summary</span>
            <span className="mono" style={{ fontSize: 11, color: 'var(--ink-secondary)' }}>
              {record.slm_engine}
            </span>
          </div>
          <p style={{ fontSize: 15, lineHeight: 1.65, color: 'var(--ink)', maxWidth: '60ch' }}>
            {record.simple_report}
          </p>
        </div>
      </div>

      {/* Collapsible Raw CV Telemetry */}
      <div className="tech-accordion">
        <button
          className="tech-accordion-btn"
          onClick={() => setShowTechDetails((v) => !v)}
        >
          <span className="label">
            {showTechDetails ? '−' : '+'} Technical CV Telemetry &amp; Calibration (
            {metrics.total_obstacles} Obstacles &middot; {record.inference_ms.toFixed(0)} ms)
          </span>
          <span className="mono" style={{ fontSize: 11, color: 'var(--ink-secondary)' }}>
            {metrics.calibration_source}
          </span>
        </button>

        {showTechDetails && (
          <div className="tech-grid">
            <div className="tech-cell">
              <div className="label">Pinch Distance</div>
              <div className="mono" style={{ fontSize: 15, fontWeight: 600, marginTop: 4 }}>
                {metrics.bottleneck_depth_m.toFixed(1)}m
              </div>
            </div>
            <div className="tech-cell">
              <div className="label">Road Encroachment</div>
              <div className="mono" style={{ fontSize: 15, fontWeight: 600, marginTop: 4 }}>
                {metrics.road_encroachment_pct.toFixed(1)}%
              </div>
            </div>
            <div className="tech-cell">
              <div className="label">Unpaved / Earth</div>
              <div className="mono" style={{ fontSize: 15, fontWeight: 600, marginTop: 4 }}>
                {metrics.unpaved_ratio.toFixed(0)}%
              </div>
            </div>
            <div className="tech-cell">
              <div className="label">RDD2022 Defects</div>
              <div className="mono" style={{ fontSize: 15, fontWeight: 600, marginTop: 4 }}>
                {metrics.rdd_defect_count}
              </div>
            </div>
            <div className="tech-cell">
              <div className="label">Scale Factor</div>
              <div className="mono" style={{ fontSize: 15, fontWeight: 600, marginTop: 4 }}>
                {metrics.scale_calibration_factor.toFixed(2)}x
              </div>
            </div>
            <div className="tech-cell">
              <div className="label">Segmented Classes</div>
              <div className="mono" style={{ fontSize: 12, marginTop: 4 }}>
                {Object.entries(metrics.object_counts)
                  .map(([k, v]) => `${k}:${v}`)
                  .join(', ') || 'None'}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
