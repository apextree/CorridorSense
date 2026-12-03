import React, { useEffect, useRef, useState } from 'react';
import {
  AggregatedReport,
  AuditBatchResponse,
  BatchSummary,
  CorridorRecord,
  HealthStatus,
} from './types';
import { ReportView } from './components/ReportView';
import { CvInspector } from './components/CvInspector';

type ActiveTab = 'report' | 'inspector';

export default function App() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [records, setRecords] = useState<CorridorRecord[]>([]);
  const [summary, setSummary] = useState<BatchSummary | null>(null);
  const [aggregatedReport, setAggregatedReport] = useState<AggregatedReport | null>(null);
  const [elapsedS, setElapsedS] = useState<number | null>(null);

  const [activeTab, setActiveTab] = useState<ActiveTab>('report');
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const [confThreshold, setConfThreshold] = useState(0.25);
  const [hfovDeg, setHfovDeg] = useState(65);
  const [showCalib, setShowCalib] = useState(false);

  const [loadingMsg, setLoadingMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    fetch('/api/health')
      .then((r) => r.json())
      .then((data: HealthStatus) => setHealth(data))
      .catch(() => setErrorMsg('Backend API offline. Start FastAPI on port 8000.'));
  }, []);

  const selectedRecord = records.find((r) => r.id === selectedId) ?? null;

  const applyBatchResponse = (data: AuditBatchResponse) => {
    setRecords(data.records);
    setSummary(data.summary);
    setAggregatedReport(data.aggregated_report);
    setElapsedS(data.elapsed_s);
    if (data.records.length > 0) {
      setSelectedId(data.records[0].id);
    }
    setActiveTab('report');
  };

  const handleAuditSampleGallery = async () => {
    setErrorMsg(null);
    setLoadingMsg('AUDITING SAMPLE GALLERY — 4-STAGE GEOMETRIC CV + RDD2022 + LOCAL SLM...');
    try {
      const resp = await fetch(
        `/api/audit/sample-gallery?conf_threshold=${confThreshold}&hfov_deg=${hfovDeg}`,
        { method: 'POST' }
      );
      if (!resp.ok) throw new Error(await resp.text());
      applyBatchResponse(await resp.json());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Sample audit failed.');
    } finally {
      setLoadingMsg(null);
    }
  };

  const handleUploadFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList).filter((f) => /\.(jpe?g|png|webp)$/i.test(f.name));
    if (files.length === 0) return;

    setErrorMsg(null);
    setLoadingMsg(`AUDITING ${files.length} STREET PHOTO(S) — CV PIPELINE + LOCAL SLM...`);
    try {
      const form = new FormData();
      files.forEach((f) => form.append('files', f));
      form.append('conf_threshold', String(confThreshold));
      form.append('hfov_deg', String(hfovDeg));
      const resp = await fetch('/api/audit/batch', { method: 'POST', body: form });
      if (!resp.ok) throw new Error(await resp.text());
      applyBatchResponse(await resp.json());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Batch upload failed.');
    } finally {
      setLoadingMsg(null);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleExportCsv = () => {
    if (records.length === 0) return;
    const headers = [
      'filename',
      'min_clearance_m',
      'cleared_clearance_m',
      'bottleneck_classification',
      'ambulance_passable',
      'surface_integrity_score',
      'rdd_defect_count',
      'severity_score',
      'primary_defect',
      'intervention_cost_tier',
      'simple_report',
    ];
    const rows = records.map((r) =>
      [
        r.filename,
        r.metrics.min_clearance_m,
        r.metrics.cleared_clearance_m,
        r.metrics.bottleneck_classification,
        r.metrics.ambulance_passable,
        r.metrics.surface_integrity_score,
        r.metrics.rdd_defect_count,
        r.audit.severity_score,
        r.audit.primary_defect,
        r.audit.intervention_cost_tier,
        r.simple_report,
      ]
        .map((v) => `"${String(v).replace(/"/g, '""')}"`)
        .join(',')
    );
    const csv = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'corridorsense_audit_report.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      className="app-shell"
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        handleUploadFiles(e.dataTransfer.files);
      }}
    >
      {/* Top Structural Bar */}
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-cell">
            {/* Minimal Bauhaus Geometric Brand Mark */}
            <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true">
              <rect x="0" y="0" width="9" height="20" fill="#1A1A1A" />
              <circle cx="14.5" cy="5.5" r="4.5" fill="#E63946" />
              <line x1="10" y1="19" x2="20" y2="11" stroke="#1A1A1A" strokeWidth="2" />
            </svg>
            <span className="brand-wordmark">CorridorSense</span>
            {health && (
              <span className="brand-index">
                {health.device.toUpperCase()} / CV+SLM
              </span>
            )}
          </div>

          <nav className="nav-cell">
            {records.length > 0 && (
              <>
                <button
                  className={`nav-link ${activeTab === 'report' ? 'active' : ''}`}
                  onClick={() => setActiveTab('report')}
                >
                  01 Report ({records.length})
                </button>
                <button
                  className={`nav-link ${activeTab === 'inspector' ? 'active' : ''}`}
                  onClick={() => setActiveTab('inspector')}
                >
                  02 CV Inspector
                </button>
              </>
            )}
          </nav>

          <div className="actions-cell">
            <button
              className="btn btn-ghost btn-sm"
              onClick={() => setShowCalib((v) => !v)}
            >
              {showCalib ? 'Close Calib' : 'Calibration'}
            </button>

            {records.length > 0 && (
              <button className="btn btn-sm" onClick={handleExportCsv}>
                CSV
              </button>
            )}

            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              multiple
              style={{ display: 'none' }}
              onChange={(e) => e.target.files && handleUploadFiles(e.target.files)}
            />
            <button
              className="btn btn-sm"
              disabled={!!loadingMsg}
              onClick={() => fileInputRef.current?.click()}
            >
              Upload Photos
            </button>
            <button
              className="btn btn-accent btn-sm"
              disabled={!!loadingMsg}
              onClick={handleAuditSampleGallery}
            >
              Run Demo
            </button>
          </div>
        </div>
      </header>

      {/* Collapsible Calibration Strip */}
      {showCalib && (
        <div className="calib-strip">
          <div className="calib-inner">
            <div className="param-field">
              <span>YOLO Confidence</span>
              <input
                type="range"
                min={0.15}
                max={0.7}
                step={0.05}
                value={confThreshold}
                onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
              />
              <span className="mono">{confThreshold.toFixed(2)}</span>
            </div>
            <div className="param-field">
              <span>Camera Horizontal FOV</span>
              <input
                type="range"
                min={50}
                max={85}
                step={5}
                value={hfovDeg}
                onChange={(e) => setHfovDeg(parseInt(e.target.value, 10))}
              />
              <span className="mono">{hfovDeg}&deg;</span>
            </div>
          </div>
        </div>
      )}

      {loadingMsg && <div className="status-strip">{loadingMsg}</div>}
      {errorMsg && <div className="status-strip status-strip-error">{errorMsg}</div>}
      {dragOver && (
        <div className="status-strip">DROP STREET PHOTOGRAPHS TO INITIATE BATCH AUDIT</div>
      )}

      {/* Main Content */}
      {records.length === 0 ? (
        <main className="poster-stage">
          <div className="swiss-grid">
            {/* Left 7 Columns: Asymmetric Poster Headline + Upload Module */}
            <div className="col-7 enter">
              <div className="label">
                Municipal Street Corridor Telemetry &middot; Offline CV + Local SLM
              </div>
              <h1 className="poster-headline">
                STREET
                <br />
                NAVIGABILITY
                <br />
                AUDITOR.
              </h1>
              <p className="poster-lead">
                Upload street-level photographs to measure unobstructed emergency-vehicle clearance
                in meters, detect South Asian road-surface damage via fine-tuned RDD2022 weights,
                and generate a prioritized municipal action report on-device.
              </p>

              <div
                className={`poster-upload-box ${dragOver ? 'drag-active' : ''}`}
                onClick={() => fileInputRef.current?.click()}
              >
                <div>
                  <div className="label">Batch Image Input</div>
                  <div style={{ fontSize: 15, fontWeight: 600, marginTop: 6 }}>
                    Drop street photographs here or select files from disk
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--ink-secondary)', marginTop: 4 }}>
                    Supports JPG, PNG, WEBP &middot; Runs 100% locally on Apple Silicon
                  </div>
                </div>
                <div className="poster-actions">
                  <button
                    className="btn btn-accent"
                    disabled={!!loadingMsg}
                    onClick={(e) => {
                      e.stopPropagation();
                      fileInputRef.current?.click();
                    }}
                  >
                    Select Street Photos
                  </button>
                  <button
                    className="btn btn-ink"
                    disabled={!!loadingMsg}
                    onClick={(e) => {
                      e.stopPropagation();
                      handleAuditSampleGallery();
                    }}
                  >
                    Run South Asian Demo Batch
                  </button>
                </div>
              </div>
            </div>

            {/* Right 5 Columns: Geometric Abstraction + System Specification */}
            <div className="col-5 poster-geometry-panel enter enter-d1">
              <div className="bauhaus-svg-frame">
                <svg viewBox="0 0 400 400" width="100%" height="100%" aria-hidden="true">
                  {/* Mathematical Grid Lines */}
                  <line x1="100" y1="0" x2="100" y2="400" stroke="#E5E5E0" strokeWidth="1" />
                  <line x1="200" y1="0" x2="200" y2="400" stroke="#E5E5E0" strokeWidth="1" />
                  <line x1="300" y1="0" x2="300" y2="400" stroke="#E5E5E0" strokeWidth="1" />
                  <line x1="0" y1="100" x2="400" y2="100" stroke="#E5E5E0" strokeWidth="1" />
                  <line x1="0" y1="200" x2="400" y2="200" stroke="#E5E5E0" strokeWidth="1" />
                  <line x1="0" y1="300" x2="400" y2="300" stroke="#E5E5E0" strokeWidth="1" />
                  {/* Solid Bauhaus Forms */}
                  <rect x="0" y="200" width="200" height="200" fill="#1A1A1A" />
                  <circle cx="280" cy="140" r="110" fill="#E63946" />
                  <circle cx="200" cy="200" r="140" fill="none" stroke="#1A1A1A" strokeWidth="2" />
                  {/* Müller-Brockmann Diagonal Tension */}
                  <line x1="0" y1="400" x2="400" y2="0" stroke="#1A1A1A" strokeWidth="2" />
                  <rect x="240" y="240" width="160" height="40" fill="#1A1A1A" />
                </svg>
              </div>

              <div className="spec-list">
                <div className="label">Perception &amp; Synthesis Stack</div>
                <div className="spec-row">
                  <span>01 / Obstacles</span>
                  <span className="mono">YOLOv8n-seg</span>
                </div>
                <div className="spec-row">
                  <span>02 / Road Plane</span>
                  <span className="mono">SegFormer-B0</span>
                </div>
                <div className="spec-row">
                  <span>03 / Metric BEV</span>
                  <span className="mono">Depth-Anything-V2</span>
                </div>
                <div className="spec-row">
                  <span>04 / Road Damage</span>
                  <span className="mono">
                    {health?.rdd2022_weights_loaded ? 'RDD2022 India (Fine-Tuned)' : 'PCI Heuristic'}
                  </span>
                </div>
                <div className="spec-row" style={{ borderBottom: 'none' }}>
                  <span>05 / Reporting</span>
                  <span className="mono">Qwen2.5-0.5B (Local)</span>
                </div>
              </div>
            </div>
          </div>
        </main>
      ) : activeTab === 'report' && summary && aggregatedReport ? (
        <ReportView
          records={records}
          summary={summary}
          aggregatedReport={aggregatedReport}
          elapsedS={elapsedS}
          onInspect={(id) => {
            setSelectedId(id);
            setActiveTab('inspector');
          }}
        />
      ) : (
        <main className="inspector-stage">
          <div className="swiss-grid">
            <aside className="col-3 index-rail">
              <div className="label">Audited Index ({records.length})</div>
              <div className="index-list">
                {records.map((r, idx) => (
                  <div
                    key={r.id}
                    className={`index-item ${r.id === selectedId ? 'active' : ''}`}
                    onClick={() => setSelectedId(r.id)}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div className="label" style={{ fontSize: 10 }}>
                        {String(idx + 1).padStart(2, '0')} &middot; PCI{' '}
                        {r.metrics.surface_integrity_score.toFixed(0)}
                      </div>
                      <div className="index-item-name" style={{ marginTop: 2 }}>
                        {r.display_name}
                      </div>
                    </div>
                    <span
                      className="mono"
                      style={{
                        fontSize: 12,
                        fontWeight: 600,
                        color: r.metrics.ambulance_passable ? 'var(--ink)' : 'var(--accent)',
                      }}
                    >
                      {r.metrics.min_clearance_m.toFixed(2)}m
                    </span>
                  </div>
                ))}
              </div>
            </aside>

            <section className="col-9">
              <CvInspector record={selectedRecord} />
            </section>
          </div>
        </main>
      )}
    </div>
  );
}
