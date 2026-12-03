import React from 'react';
import { AggregatedReport, BatchSummary, CorridorRecord } from '../types';

interface ReportViewProps {
  records: CorridorRecord[];
  summary: BatchSummary;
  aggregatedReport: AggregatedReport;
  elapsedS: number | null;
  onInspect: (id: string) => void;
}

export const ReportView: React.FC<ReportViewProps> = ({
  records,
  summary,
  aggregatedReport,
  elapsedS,
  onInspect,
}) => {
  return (
    <div className="dossier-stage">
      <div className="swiss-grid">
        {/* Asymmetric Header */}
        <div className="col-12 dossier-header enter">
          <div className="label">
            Municipal Street Audit Dossier &middot; {summary.total_corridors} Corridor(s)
            {elapsedS !== null ? ` · ${elapsedS.toFixed(1)}s` : ''}
          </div>
          <h1 className="dossier-title">Corridor Navigability &amp; Surface Report</h1>
        </div>

        {/* 4-Module Proportional Metric Strip */}
        <div className="col-12 enter enter-d1">
          <div className="kpi-module-grid">
            <div className="kpi-module">
              <div className="label">01 / Audited</div>
              <div className="kpi-num">{summary.total_corridors}</div>
              <div className="kpi-note">Street-level frames analyzed</div>
            </div>
            <div className="kpi-module">
              <div className="label">02 / Ambulance Blocked</div>
              <div
                className={`kpi-num ${summary.ambulance_fail_count > 0 ? 'kpi-num-accent' : ''}`}
              >
                {summary.ambulance_fail_count}
              </div>
              <div className="kpi-note">Below 2.10m clear width</div>
            </div>
            <div className="kpi-module">
              <div className="label">03 / Enforcement Wins</div>
              <div className="kpi-num">{summary.enforcement_wins}</div>
              <div className="kpi-note">Reopened by clearing obstacles</div>
            </div>
            <div className="kpi-module">
              <div className="label">04 / Mean Surface PCI</div>
              <div
                className={`kpi-num ${summary.mean_pci_score < 60 ? 'kpi-num-accent' : ''}`}
              >
                {summary.mean_pci_score.toFixed(0)}/100
              </div>
              <div className="kpi-note">{summary.capital_paving_sites} paving priority site(s)</div>
            </div>
          </div>
        </div>

        {/* Asymmetric 4 / 8 Executive Briefing */}
        <div className="col-4 exec-block enter enter-d2">
          <div className="label">Executive Synthesis</div>
          <div
            className="mono"
            style={{ fontSize: 12, color: 'var(--ink-secondary)', marginTop: 10 }}
          >
            MODEL: {aggregatedReport.engine}
          </div>
          <p
            style={{
              fontSize: 13,
              color: 'var(--ink-secondary)',
              marginTop: 14,
              lineHeight: 1.6,
            }}
          >
            All physical widths (meters) and pavement integrity scores are computed deterministically
            by the 4-stage CV pipeline prior to language synthesis.
          </p>
        </div>

        <div className="col-8 exec-block enter enter-d2">
          <p className="exec-prose">{aggregatedReport.executive_summary}</p>

          <table className="priority-table">
            <thead>
              <tr>
                <th style={{ width: 120 }}>Status</th>
                <th style={{ width: 210 }}>Corridor</th>
                <th>Recommended Action</th>
              </tr>
            </thead>
            <tbody>
              {aggregatedReport.priority_actions.map((item, idx) => (
                <tr key={idx}>
                  <td>
                    <span
                      className={`marker ${
                        item.tone === 'fail'
                          ? 'marker-critical'
                          : item.tone === 'warn'
                          ? 'marker-solid'
                          : ''
                      }`}
                    >
                      {item.tag}
                    </span>
                  </td>
                  <td style={{ fontWeight: 600 }}>{item.street}</td>
                  <td style={{ color: 'var(--ink-secondary)' }}>{item.detail}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Per-Image Street Dossiers */}
        <div className="col-12 enter enter-d3">
          <div className="section-rule">
            <span className="label">Individual Street Dossiers ({records.length})</span>
            <span className="mono" style={{ fontSize: 11, color: 'var(--ink-secondary)' }}>
              ORDERED BY SEVERITY &amp; CLEARANCE DEFICIT
            </span>
          </div>

          <div className="street-dossier-list">
            {records.map((rec, index) => {
              const m = rec.metrics;
              const a = rec.audit;
              const isCritical = !m.ambulance_passable || m.surface_integrity_score < 60;
              const statusLabel =
                m.bottleneck_classification === 'ENFORCEMENT_WIN'
                  ? 'ENFORCEMENT WIN'
                  : m.bottleneck_classification === 'STRUCTURAL_PINCH'
                  ? 'STRUCTURAL PINCH'
                  : m.surface_integrity_score < 60
                  ? 'DAMAGED SURFACE'
                  : 'PASSABLE';

              return (
                <article key={rec.id} className="street-dossier">
                  <div className="street-photo-cell" onClick={() => onInspect(rec.id)}>
                    <img src={rec.images.composite} alt={rec.display_name} />
                  </div>

                  <div className="street-body-cell">
                    <div>
                      <div className="street-head">
                        <div>
                          <div className="label">
                            {String(index + 1).padStart(2, '0')} &middot; {a.primary_defect}
                          </div>
                          <h3 className="street-title" style={{ marginTop: 4 }}>
                            {rec.display_name}
                          </h3>
                        </div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                          <span className={`marker ${isCritical ? 'marker-critical' : ''}`}>
                            {statusLabel}
                          </span>
                          <span className="mono" style={{ fontSize: 12, fontWeight: 600 }}>
                            SEV {a.severity_score}/5
                          </span>
                        </div>
                      </div>

                      <p className="street-report-copy" style={{ marginTop: 14 }}>
                        {rec.simple_report}
                      </p>
                    </div>

                    <div className="street-metrics-bar">
                      <div className="metric-inline-group">
                        <div className="metric-inline">
                          <span className="label">Clear Width</span>
                          <span
                            className="metric-inline-val"
                            style={{
                              color: m.ambulance_passable ? 'var(--ink)' : 'var(--accent)',
                            }}
                          >
                            {m.min_clearance_m.toFixed(2)}m
                            {m.recoverable_width_m >= 0.35
                              ? ` -> ${m.cleared_clearance_m.toFixed(2)}m`
                              : ''}
                          </span>
                        </div>
                        <div className="metric-inline">
                          <span className="label">Surface PCI</span>
                          <span
                            className="metric-inline-val"
                            style={{
                              color:
                                m.surface_integrity_score < 60 ? 'var(--accent)' : 'var(--ink)',
                            }}
                          >
                            {m.surface_integrity_score.toFixed(0)}/100
                          </span>
                        </div>
                        <div className="metric-inline">
                          <span className="label">Ambulance 2.1m</span>
                          <span
                            className="metric-inline-val"
                            style={{
                              color: m.ambulance_passable ? 'var(--ink)' : 'var(--accent)',
                            }}
                          >
                            {m.ambulance_passable ? 'PASS' : 'BLOCKED'}
                          </span>
                        </div>
                        <div className="metric-inline">
                          <span className="label">Cost Tier</span>
                          <span className="metric-inline-val" style={{ fontSize: 12 }}>
                            {a.intervention_cost_tier}
                          </span>
                        </div>
                      </div>

                      <button className="btn btn-sm" onClick={() => onInspect(rec.id)}>
                        Inspect CV &rarr;
                      </button>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
