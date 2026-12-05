"""Embedded Search, QueryGraph & Playback Inspector UI for VIDENTRA Workstation."""

UI_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>VIDENTRA — Multi-Event Video Retrieval Workstation</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0F172A;
      --bg-elev: #151E31;
      --card: #1B2336;
      --muted-surface: #272F42;
      --primary: #38BDF8;
      --primary-hover: #0EA5E9;
      --secondary: #22C55E;
      --warn: #F59E0B;
      --danger: #EF4444;
      --purple: #A855F7;
      --text: #F8FAFC;
      --text-muted: #94A3B8;
      --border: #334155;
      --border-strong: #475569;
      --grid-cols: 3;
      --font-sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body { max-width: 100%; overflow-x: hidden; }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: var(--font-sans);
      padding: 18px 22px 48px;
      line-height: 1.5;
      font-size: 14px;
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
      }
    }
    .container { max-width: 1460px; margin: 0 auto; }

    /* Header & Telemetry Strip */
    .header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      margin-bottom: 14px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 12px;
      gap: 14px;
      flex-wrap: wrap;
    }
    .brand-row { display: flex; align-items: center; gap: 10px; }
    .brand-icon {
      width: 34px; height: 34px; border-radius: 8px;
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.2), rgba(34, 197, 94, 0.18));
      border: 1px solid rgba(56, 189, 248, 0.45);
      display: inline-flex; align-items: center; justify-content: center;
      color: var(--primary); flex-shrink: 0;
    }
    .header h1 {
      font-size: 20px; font-weight: 700; letter-spacing: 0.5px; color: var(--text);
      display: flex; align-items: center; gap: 8px;
    }
    .brand-tag {
      font-family: var(--font-mono); font-size: 11px; font-weight: 600;
      padding: 2px 7px; border-radius: 4px;
      background: rgba(56, 189, 248, 0.14); color: var(--primary);
      border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .subtitle { font-size: 12px; color: var(--text-muted); margin-top: 2px; }
    .header-actions { display: flex; gap: 7px; flex-wrap: wrap; align-items: center; }

    .health-strip {
      display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
      margin-bottom: 14px; padding: 8px 12px; border-radius: 8px;
      background: var(--bg-elev); border: 1px solid var(--border);
      font-size: 12px; font-family: var(--font-mono);
    }
    .health-pill {
      display: inline-flex; align-items: center; gap: 5px;
      padding: 3px 8px; border-radius: 5px;
      background: var(--muted-surface); border: 1px solid var(--border);
      color: var(--text);
    }
    .health-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--text-muted); }
    .health-dot.ok { background: var(--secondary); box-shadow: 0 0 8px rgba(34, 197, 94, 0.6); }
    .health-dot.warn { background: var(--warn); }
    .health-dot.err { background: var(--danger); }

    /* Search & Controls */
    .search-panel {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 10px; padding: 14px 16px; margin-bottom: 14px;
    }
    .query-box { display: flex; gap: 10px; margin-bottom: 10px; align-items: stretch; }
    .query-input-wrap { position: relative; flex: 1; display: flex; align-items: center; }
    .query-input-icon {
      position: absolute; left: 12px; color: var(--text-muted); pointer-events: none;
      display: inline-flex; align-items: center;
    }
    .query-input {
      width: 100%; background: #0B1120; border: 1px solid var(--border-strong);
      border-radius: 7px; padding: 10px 44px 10px 36px;
      color: var(--text); font-size: 14px; font-family: var(--font-sans); outline: none;
      transition: border-color 0.15s ease;
    }
    .query-input:focus { border-color: var(--primary); }
    .query-slash-hint {
      position: absolute; right: 10px; font-family: var(--font-mono); font-size: 11px;
      color: var(--text-muted); background: var(--muted-surface); border: 1px solid var(--border);
      border-radius: 4px; padding: 1px 6px; pointer-events: none;
    }

    .btn {
      background: var(--primary); color: #081226; border: none; border-radius: 7px;
      padding: 8px 14px; font-weight: 600; font-size: 13px; font-family: var(--font-sans);
      cursor: pointer; transition: background 0.15s ease, border-color 0.15s ease;
      display: inline-flex; align-items: center; gap: 6px; white-space: nowrap;
    }
    .btn:hover:not(:disabled) { background: var(--primary-hover); }
    .btn:disabled { opacity: 0.55; cursor: not-allowed; }
    .btn-accent-green { background: rgba(34, 197, 94, 0.16); color: #4ADE80; border: 1px solid rgba(34, 197, 94, 0.45); }
    .btn-accent-green:hover:not(:disabled) { background: rgba(34, 197, 94, 0.28); }
    .btn-secondary { background: var(--muted-surface); color: var(--text); border: 1px solid var(--border-strong); }
    .btn-secondary:hover:not(:disabled) { background: #323B54; border-color: #64748B; }
    .btn-sm { padding: 5px 10px; font-size: 12px; }
    .btn-pin.pinned { background: rgba(245, 158, 11, 0.2); border-color: var(--warn); color: #FBBF24; }

    .quick-samples {
      display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
      margin-bottom: 10px; font-size: 12px;
    }
    .quick-sample-label { color: var(--text-muted); font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.4px; }
    .sample-pill {
      background: var(--bg-elev); color: #CBD5E1; border: 1px solid var(--border);
      border-radius: 14px; padding: 3px 10px; font-size: 11px; cursor: pointer;
      max-width: 310px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
      transition: border-color 0.15s ease, color 0.15s ease;
    }
    .sample-pill:hover { border-color: var(--primary); color: var(--text); }

    .controls {
      display: flex; gap: 12px; flex-wrap: wrap; align-items: center;
      font-size: 12px; color: var(--text-muted);
      padding-top: 8px; border-top: 1px solid rgba(51, 65, 85, 0.6);
    }
    .control-item { display: flex; align-items: center; gap: 6px; }
    .select-ctl, .input-ctl {
      background: #0B1120; color: var(--text); border: 1px solid var(--border-strong);
      border-radius: 5px; padding: 5px 8px; font-size: 12px; font-family: var(--font-sans); outline: none;
    }
    .select-ctl:focus, .input-ctl:focus { border-color: var(--primary); }
    .checkbox-ctl {
      display: inline-flex; align-items: center; gap: 5px; cursor: pointer; user-select: none; color: var(--text);
    }
    .checkbox-ctl input { accent-color: var(--primary); width: 14px; height: 14px; cursor: pointer; }

    .segmented {
      display: inline-flex; background: #0B1120; border: 1px solid var(--border-strong);
      border-radius: 6px; padding: 2px; gap: 2px;
    }
    .seg-btn {
      background: transparent; color: var(--text-muted); border: none; border-radius: 4px;
      padding: 3px 8px; font-size: 11px; font-weight: 600; cursor: pointer;
      font-family: var(--font-mono);
    }
    .seg-btn.active { background: var(--primary); color: #081226; }

    /* Banners */
    .banner {
      padding: 10px 14px; border-radius: 8px; margin-bottom: 12px; font-size: 13px;
      display: none; align-items: center; gap: 10px; border: 1px solid;
    }
    .banner-loading { background: rgba(56, 189, 248, 0.12); border-color: rgba(56, 189, 248, 0.4); color: var(--primary); }
    .banner-error { background: rgba(239, 68, 68, 0.12); border-color: rgba(239, 68, 68, 0.4); color: #FCA5A5; }
    .banner-degraded { background: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.4); color: #FCD34D; display: none; }
    .spinner {
      width: 15px; height: 15px; border: 2px solid var(--primary);
      border-top-color: transparent; border-radius: 50%; animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    /* QueryGraph & Shortlist */
    .graph-panel {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 10px; padding: 12px 16px; margin-bottom: 12px; display: none;
    }
    .graph-title {
      font-size: 12px; font-weight: 600; color: var(--primary); margin-bottom: 8px;
      display: flex; justify-content: space-between; align-items: center;
    }
    .chip {
      display: inline-flex; align-items: center; gap: 4px; padding: 3px 8px;
      border-radius: 12px; font-size: 11px; margin: 2px 4px 2px 0; border: 1px solid;
    }
    .chip-entity { background: rgba(56, 189, 248, 0.12); border-color: rgba(56, 189, 248, 0.35); color: #7DD3FC; }
    .chip-pred { background: rgba(168, 85, 247, 0.14); border-color: rgba(168, 85, 247, 0.38); color: #D8B4FE; }
    .chip-logic { background: rgba(34, 197, 94, 0.12); border-color: rgba(34, 197, 94, 0.35); color: #86EFAC; }
    .chip-btn { cursor: pointer; }
    .chip-btn:hover { filter: brightness(1.15); }

    .shortlist-tray {
      background: var(--bg-elev); border: 1px solid rgba(245, 158, 11, 0.38);
      border-radius: 10px; padding: 10px 14px; margin-bottom: 12px; display: none;
    }
    .shortlist-header {
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
      margin-bottom: 8px; font-size: 12px;
    }
    .shortlist-chips { display: flex; flex-wrap: wrap; gap: 6px; }
    .pinned-chip {
      display: inline-flex; align-items: center; gap: 6px; padding: 4px 9px;
      background: var(--card); border: 1px solid var(--border-strong); border-radius: 6px;
      font-family: var(--font-mono); font-size: 11px; color: var(--text); cursor: pointer;
    }
    .pinned-chip:hover { border-color: var(--primary); }

    /* Meta & Live Latency Breakdown */
    .meta-bar {
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
      gap: 8px; margin-bottom: 8px; font-size: 13px; color: var(--text-muted);
    }
    .latency-bar {
      display: none; flex-wrap: wrap; align-items: center; gap: 8px;
      margin-bottom: 14px; padding: 8px 12px; border-radius: 8px;
      background: var(--bg-elev); border: 1px solid var(--border);
      font-family: var(--font-mono); font-size: 11px;
    }
    .lat-track {
      flex: 1; min-width: 180px; height: 8px; border-radius: 99px;
      background: #0B1120; overflow: hidden; display: flex;
    }
    .lat-seg { height: 100%; }
    .lat-pills { display: flex; flex-wrap: wrap; gap: 8px; color: var(--text-muted); }
    .lat-pills strong { color: var(--text); }

    /* Results Grid */
    .grid {
      display: grid;
      grid-template-columns: repeat(var(--grid-cols), minmax(0, 1fr));
      gap: 14px;
    }
    .grid.cols-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .grid.cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .grid.cols-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    .grid.cols-5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }
    @media (max-width: 1200px) { .grid, .grid.cols-4, .grid.cols-5 { grid-template-columns: repeat(min(var(--grid-cols), 3), minmax(0, 1fr)); } }
    @media (max-width: 860px) { .grid, .grid.cols-3, .grid.cols-4, .grid.cols-5 { grid-template-columns: repeat(min(var(--grid-cols), 2), minmax(0, 1fr)); } }
    @media (max-width: 560px) { .grid, .grid.cols-2, .grid.cols-3, .grid.cols-4, .grid.cols-5 { grid-template-columns: 1fr; } }

    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      overflow: hidden; transition: border-color 0.15s ease, transform 0.15s ease;
      display: flex; flex-direction: column;
    }
    .card:hover { border-color: var(--primary); transform: translateY(-2px); }
    .thumb-wrap {
      position: relative; background: #070B14; aspect-ratio: 16 / 9; cursor: pointer; overflow: hidden;
    }
    .thumb { width: 100%; height: 100%; object-fit: cover; display: block; }
    .rank-shortcut-badge {
      position: absolute; top: 7px; left: 7px;
      background: rgba(15, 23, 42, 0.88); border: 1px solid rgba(56, 189, 248, 0.55);
      color: var(--primary); font-family: var(--font-mono); font-size: 11px; font-weight: 700;
      padding: 2px 6px; border-radius: 4px;
    }
    .thumb-time-pill {
      position: absolute; bottom: 7px; right: 7px;
      background: rgba(15, 23, 42, 0.88); color: var(--text);
      font-family: var(--font-mono); font-size: 11px; padding: 2px 7px;
      border-radius: 4px; border: 1px solid rgba(255,255,255,0.16);
    }
    .card-body { padding: 11px 13px; flex: 1; display: flex; flex-direction: column; gap: 6px; }
    .vid-title {
      font-family: var(--font-mono); font-size: 13px; font-weight: 600; color: var(--primary);
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .time-info { font-family: var(--font-mono); font-size: 12px; color: var(--text); }
    .frame-info { font-family: var(--font-mono); font-size: 11px; color: var(--text-muted); }

    /* Card Multi-Event E1..EK Timeline Bar */
    .card-event-timeline {
      margin-top: 2px; display: flex; flex-direction: column; gap: 4px;
    }
    .card-tl-track {
      position: relative; height: 7px; border-radius: 4px; background: #0B1120;
      border: 1px solid var(--border); overflow: hidden;
    }
    .card-tl-seg {
      position: absolute; top: 0; bottom: 0; border-radius: 2px; opacity: 0.92;
    }
    .card-tl-legend { display: flex; flex-wrap: wrap; gap: 4px; }
    .ev-mini-pill {
      font-family: var(--font-mono); font-size: 10px; padding: 1px 5px;
      border-radius: 4px; background: #0B1120; border: 1px solid var(--border);
      color: var(--text); display: inline-flex; align-items: center; gap: 4px;
    }
    .ev-dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }

    .score-badge { display: flex; justify-content: space-between; align-items: center; font-size: 11px; margin-top: 2px; }
    .evidence-badges { display: flex; flex-wrap: wrap; gap: 4px; }
    .badge {
      padding: 2px 7px; border-radius: 4px; font-weight: 600; font-size: 10px;
      text-transform: uppercase; letter-spacing: 0.25px;
    }
    .badge-supported { background: rgba(34, 197, 94, 0.18); color: #4ADE80; border: 1px solid rgba(34, 197, 94, 0.35); }
    .badge-partial { background: rgba(245, 158, 11, 0.18); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.35); }
    .badge-contradicted { background: rgba(239, 68, 68, 0.18); color: #F87171; border: 1px solid rgba(239, 68, 68, 0.35); }
    .badge-unknown { background: rgba(148, 163, 184, 0.16); color: #CBD5E1; border: 1px solid rgba(148, 163, 184, 0.3); }
    .badge-ocr { background: rgba(56, 189, 248, 0.16); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.35); }
    .badge-asr { background: rgba(168, 85, 247, 0.18); color: #D8B4FE; border: 1px solid rgba(168, 85, 247, 0.35); }
    .badge-visual { background: rgba(34, 197, 94, 0.15); color: #86EFAC; border: 1px solid rgba(34, 197, 94, 0.35); }

    .card-footer {
      padding: 8px 13px; border-top: 1px solid var(--border);
      display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap;
    }

    /* Multi-Event Keyframe Strip & Interactive Feedback */
    .card-kf-strip {
      display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 4px; margin-top: 4px;
    }
    .card-kf-tile {
      position: relative; aspect-ratio: 16 / 9; border-radius: 4px; overflow: hidden;
      background: #070B14; border: 1px solid var(--border); cursor: pointer;
    }
    .card-kf-tile img { width: 100%; height: 100%; object-fit: cover; display: block; }
    .card-kf-tag {
      position: absolute; bottom: 2px; left: 2px; font-family: var(--font-mono); font-size: 9px;
      font-weight: 700; padding: 0 4px; border-radius: 3px; background: rgba(2, 6, 23, 0.86); color: #F8FAFC;
    }
    .banner-translation {
      background: rgba(56, 189, 248, 0.10); border-color: rgba(56, 189, 248, 0.35); color: #BAE6FD;
      display: none; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    }
    .feedback-tray {
      background: rgba(15, 23, 42, 0.92); border: 1px solid rgba(56, 189, 248, 0.35);
      border-radius: 10px; padding: 9px 14px; margin-bottom: 12px; display: none;
      justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; font-size: 12px;
    }
    .btn-rf-pos.active { background: rgba(34, 197, 94, 0.22); border-color: #22C55E; color: #86EFAC; }
    .btn-rf-neg.active { background: rgba(239, 68, 68, 0.22); border-color: #EF4444; color: #FCA5A5; }

    /* Modal Inspector (preserving required geometry selectors) */
    .modal-overlay {
      position: fixed; inset: 0; background: rgba(2, 6, 23, 0.88);
      display: none; justify-content: center; align-items: center; z-index: 1000; padding: 14px;
    }
    .modal {
      background: var(--card); border: 1px solid var(--border-strong); border-radius: 12px;
      width: 100%; max-width: 1280px; max-height: 94vh; display: flex; flex-direction: column; overflow: hidden;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65);
    }
    .modal.theater { max-width: 98vw; max-height: 97vh; }
    .modal-header {
      padding: 12px 18px; border-bottom: 1px solid var(--border);
      display: flex; justify-content: space-between; align-items: center; gap: 12px;
      background: var(--bg-elev); flex-wrap: wrap; flex-shrink: 0; position: relative; z-index: 10;
    }
    .modal-header-actions { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
    .modal-body { padding: 16px; overflow-y: auto; display: flex; flex-direction: column; gap: 14px; }
    .inspector-layout { display: grid; grid-template-columns: 1fr; gap: 14px; align-items: start; }
    .inspector-layout.split-view { grid-template-columns: minmax(0, 1.85fr) minmax(300px, 1fr); }
    .inspector-primary { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
    .inspector-sidebar { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
    .video-container {
      position: relative; width: 100%; flex-shrink: 0; aspect-ratio: 16 / 9;
      min-height: 360px; max-height: 74vh; background: #000; border-radius: 8px;
      overflow: hidden; border: 1px solid var(--border);
    }
    .modal.theater .video-container { min-height: 460px; max-height: 78vh; }
    video { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; display: block; }
    .player-status {
      position: absolute; top: 10px; right: 10px;
      background: rgba(15, 23, 42, 0.85); color: var(--text);
      font-size: 11px; padding: 4px 9px; border-radius: 4px;
      border: 1px solid rgba(255,255,255,0.18); pointer-events: none; display: none;
    }
    .timeline-bar-wrap {
      background: var(--bg-elev); border: 1px solid var(--border);
      border-radius: 8px; padding: 10px 12px; display: flex; flex-direction: column; gap: 6px;
    }
    .timeline-meta {
      display: flex; justify-content: space-between; align-items: center;
      font-size: 12px; color: var(--text-muted); font-family: var(--font-mono);
    }
    .timeline-track {
      position: relative; height: 12px; background: #0B1120; border-radius: 99px;
      border: 1px solid var(--border-strong); cursor: pointer; overflow: hidden;
    }
    .timeline-moment-window {
      position: absolute; top: 0; bottom: 0; background: rgba(56, 189, 248, 0.34);
      border-left: 2px solid var(--primary); border-right: 2px solid var(--primary); pointer-events: none;
    }
    .timeline-event-seg {
      position: absolute; top: 2px; bottom: 2px; border-radius: 3px; opacity: 0.85; pointer-events: none;
    }
    .timeline-playhead {
      position: absolute; top: 0; bottom: 0; width: 3px; background: var(--secondary);
      border-radius: 2px; pointer-events: none; transform: translateX(-1px);
    }
    .jump-pills { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
    .jump-pill {
      background: var(--muted-surface); color: var(--text); border: 1px solid var(--border-strong);
      border-radius: 16px; padding: 4px 11px; font-size: 12px; font-family: var(--font-mono);
      cursor: pointer; display: inline-flex; align-items: center; gap: 5px;
    }
    .jump-pill:hover { border-color: var(--primary); color: var(--primary); }
    .jump-pill-primary { background: rgba(56, 189, 248, 0.16); border-color: rgba(56, 189, 248, 0.45); color: var(--primary); }

    .inspector-controls {
      display: flex; gap: 8px; flex-wrap: wrap; align-items: center;
      background: var(--bg-elev); padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border);
    }
    .inspector-card {
      background: var(--bg-elev); border: 1px solid var(--border); border-radius: 8px; padding: 12px;
    }
    .inspector-card-header {
      display: flex; justify-content: space-between; align-items: center;
      gap: 8px; flex-wrap: wrap; margin-bottom: 8px; font-size: 12px;
    }
    .evidence-tabs { display: flex; gap: 4px; flex-wrap: wrap; }
    .evidence-tab {
      background: #0B1120; color: var(--text-muted); border: 1px solid var(--border);
      border-radius: 4px; padding: 3px 8px; font-size: 11px; cursor: pointer;
    }
    .evidence-tab.active { background: var(--primary); border-color: var(--primary); color: #081226; font-weight: 600; }
    .frame-preview {
      max-width: 100%; max-height: 210px; border-radius: 6px;
      border: 1px solid var(--border); background: #000; object-fit: contain;
    }
    .filmstrip-row { display: flex; gap: 8px; overflow-x: auto; padding-bottom: 6px; }
    .filmstrip-item {
      flex: 0 0 auto; width: 118px; background: #0B1120; border: 1px solid var(--border);
      border-radius: 6px; padding: 4px; cursor: pointer; text-align: center;
      font-size: 11px; color: var(--text-muted); font-family: var(--font-mono);
    }
    .filmstrip-item:hover { border-color: var(--primary); color: var(--text); }
    .filmstrip-item.active { border-color: var(--secondary); background: rgba(34, 197, 94, 0.14); color: var(--text); }
    .filmstrip-item img { width: 100%; height: 66px; object-fit: cover; border-radius: 4px; display: block; margin-bottom: 3px; }
    .shortcuts-hint { font-size: 11px; color: var(--text-muted); margin-left: auto; }
    .kbd {
      display: inline-block; padding: 1px 5px; font-size: 10px; font-family: var(--font-mono);
      background: var(--muted-surface); border: 1px solid var(--border-strong);
      border-radius: 4px; color: var(--text); pointer-events: none;
    }
    .toast {
      position: fixed; bottom: 20px; right: 20px; background: #1E293B; color: var(--text);
      padding: 10px 16px; border-radius: 8px; border: 1px solid var(--primary);
      font-size: 13px; z-index: 2000; display: none; box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    }
    .startup-overlay {
      position: fixed; inset: 0; z-index: 3000;
      display: none; align-items: center; justify-content: center; padding: 20px;
      background: rgba(8, 12, 22, 0.88); backdrop-filter: blur(12px);
    }
    .startup-overlay.active { display: flex; }
    .startup-card {
      width: 100%; max-width: 600px; background: linear-gradient(180deg, #11192D 0%, #0C1323 100%);
      border: 1px solid rgba(99, 102, 241, 0.35); border-radius: 16px; padding: 24px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65);
    }
    .startup-head {
      display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 14px;
    }
    .startup-title-wrap { display: flex; align-items: center; gap: 12px; }
    .startup-spinner {
      width: 24px; height: 24px; border-radius: 50%; flex-shrink: 0;
      border: 2.5px solid rgba(99, 102, 241, 0.25); border-top-color: #6366F1;
      animation: startupSpin 0.85s linear infinite;
    }
    @keyframes startupSpin { to { transform: rotate(360deg); } }
    .startup-title { font-size: 17px; font-weight: 700; color: #F8FAFC; letter-spacing: -0.01em; }
    .startup-sub { font-size: 12.5px; color: var(--text-muted); margin-top: 2px; }
    .startup-elapsed {
      font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #A5B4FC;
      background: rgba(99, 102, 241, 0.14); border: 1px solid rgba(99, 102, 241, 0.3);
      padding: 4px 9px; border-radius: 999px; white-space: nowrap;
    }
    .startup-meter-label {
      display: flex; justify-content: space-between; font-size: 12px; color: #CBD5E1; margin-bottom: 6px;
      font-family: 'JetBrains Mono', monospace;
    }
    .startup-track {
      width: 100%; height: 9px; border-radius: 999px; overflow: hidden;
      background: rgba(148, 163, 184, 0.14); border: 1px solid rgba(148, 163, 184, 0.18);
      margin-bottom: 14px;
    }
    .startup-fill {
      height: 100%; width: 0%; border-radius: 999px;
      background: linear-gradient(90deg, #4F46E5 0%, #10B981 100%);
      transition: width 0.28s ease;
    }
    .startup-fill.vram {
      background: linear-gradient(90deg, #0EA5E9 0%, #8B5CF6 100%);
    }
    .startup-stages {
      display: flex; flex-direction: column; gap: 8px; margin-top: 8px; margin-bottom: 12px;
    }
    .startup-stage-row {
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      padding: 9px 12px; border-radius: 10px;
      background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(148, 163, 184, 0.14);
      font-size: 12.5px;
    }
    .startup-stage-row.loading {
      border-color: rgba(99, 102, 241, 0.55); background: rgba(79, 70, 229, 0.12);
    }
    .startup-stage-row.ready { border-color: rgba(16, 185, 129, 0.35); }
    .startup-stage-row.degraded { border-color: rgba(245, 158, 11, 0.45); }
    .startup-stage-name { color: #E2E8F0; font-weight: 500; }
    .startup-stage-detail { color: var(--text-muted); font-size: 11.5px; margin-left: 6px; }
    .startup-stage-badge {
      font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 2px 8px;
      border-radius: 999px; white-space: nowrap; text-transform: uppercase;
      background: rgba(148, 163, 184, 0.14); color: #94A3B8;
    }
    .startup-stage-badge.loading { background: rgba(99, 102, 241, 0.25); color: #C7D2FE; }
    .startup-stage-badge.ready { background: rgba(16, 185, 129, 0.2); color: #6EE7B7; }
    .startup-stage-badge.degraded { background: rgba(245, 158, 11, 0.2); color: #FCD34D; }
    .startup-error {
      display: none; margin-top: 10px; padding: 10px 12px; border-radius: 8px;
      background: rgba(239, 68, 68, 0.14); border: 1px solid rgba(239, 68, 68, 0.45);
      color: #FCA5A5; font-size: 12.5px;
    }
    @media (max-width: 960px) {
      .inspector-layout,
      .inspector-layout.split-view { grid-template-columns: 1fr; }
    }
    @media (max-width: 720px) {
      body { padding: 12px; }
      .modal-overlay { padding: 8px; }
      .modal-body { padding: 12px; }
      .video-container { min-height: 220px; }
    }
  </style>
</head>
<body>
  <div id="startupOverlay" class="startup-overlay" role="dialog" aria-modal="true" aria-labelledby="startupTitle">
    <div class="startup-card">
      <div class="startup-head">
        <div class="startup-title-wrap">
          <div id="startupSpinner" class="startup-spinner" aria-hidden="true"></div>
          <div>
            <div id="startupTitle" class="startup-title">Đang khởi tạo mô hình VIDENTRA</div>
            <div id="startupMessage" class="startup-sub">Nạp sẵn Fast Reranker + Dịch thuật VI→EN + VPG Grounder (RTX 3060 6GB)...</div>
          </div>
        </div>
        <span id="startupElapsed" class="startup-elapsed">0.0s</span>
      </div>
      <div class="startup-meter-label">
        <span>Tiến độ nạp</span>
        <span id="startupProgressText">0%</span>
      </div>
      <div class="startup-track"><div id="startupProgressBar" class="startup-fill"></div></div>
      <div class="startup-meter-label">
        <span>CUDA VRAM (RTX 3060)</span>
        <span id="startupVramText">-- / -- MiB</span>
      </div>
      <div class="startup-track"><div id="startupVramBar" class="startup-fill vram"></div></div>
      <div id="startupStageList" class="startup-stages"></div>
      <div id="startupErrorBanner" class="startup-error">
        <div id="startupErrorText"></div>
        <button id="startupRetryBtn" class="btn btn-secondary btn-sm" style="margin-top:8px;" onclick="pollStartupHealth()">Kiểm tra lại /health</button>
      </div>
    </div>
  </div>

  <div class="container">
    <header class="header">
      <div class="brand-row">
        <div class="brand-icon" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="23 7 16 12 23 17 23 7"></polygon>
            <rect x="1" y="5" width="15" height="14" rx="2" ry="2"></rect>
          </svg>
        </div>
        <div>
          <h1>VIDENTRA <span class="brand-tag">VBS/HCMC WORKSTATION</span></h1>
          <div class="subtitle">Lean 3-Stage VPG Cascade • Adaptive 48f/128f • PTS Timeline &amp; Multi-Event Grounding</div>
        </div>
      </div>
      <div class="header-actions">
        <button id="exportAicKisBtn" class="btn btn-accent-green btn-sm" onclick="exportData('aic_kis')">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
          Export Đáp Án (video_id, frame_index)
        </button>
        <button id="exportTrakeBtn" class="btn btn-secondary btn-sm" onclick="exportData('aic_trake')">Export AIC TRAKE</button>
        <button class="btn btn-secondary btn-sm" onclick="exportData('vbs_csv')">Export VBS CSV</button>
        <button class="btn btn-secondary btn-sm" onclick="exportData('csv')">Export CSV</button>
        <button class="btn btn-secondary btn-sm" onclick="exportData('json')">Export JSON</button>
      </div>
    </header>

    <!-- Live System Health Telemetry Strip -->
    <div id="healthTelemetryStrip" class="health-strip" aria-live="polite">
      <span class="health-pill"><span id="healthStatusDot" class="health-dot"></span> <span id="healthStatusText">Checking engine...</span></span>
      <span class="health-pill" id="healthDevicePill">Device: --</span>
      <span class="health-pill" id="healthCorpusPill">Corpus: --</span>
      <span class="health-pill" id="healthCascadePill">Cascade: --</span>
      <span class="health-pill" id="healthLlmPill">LLM: --</span>
      <span class="health-pill" id="healthVlmPill">VLM: --</span>
      <span class="health-pill" id="healthTranslatorPill">Translator: --</span>
      <span class="health-pill" id="healthVramPill">VRAM: --</span>
    </div>

    <div class="search-panel">
      <div class="query-box">
        <div class="query-input-wrap">
          <span class="query-input-icon" aria-hidden="true">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
          </span>
          <input type="text" id="queryInput" class="query-input" placeholder="Nhập mô tả đa sự kiện (VD: A woman enters the room, picks up a guitar, and sits down)..." autofocus>
          <span class="query-slash-hint">/</span>
        </div>
        <button id="searchBtn" type="button" class="btn">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
          Tìm kiếm
        </button>
      </div>

      <div id="quickSampleRow" class="quick-samples">
        <span class="quick-sample-label">Mẫu Multi-Event:</span>
        <button type="button" class="sample-pill" onclick="runQuickSample(this.textContent)">A man is standing behind a couch, wearing a protective head covering. He is covering a couch with plastic, and tapes it in place. He speaks to the camera about what he did a little longer.</button>
        <button type="button" class="sample-pill" onclick="runQuickSample(this.textContent)">People are playing soccer in an indoor soccer arena. Two of the men hug on the court. A person kicks a ball into the goal.</button>
        <button type="button" class="sample-pill" onclick="runQuickSample(this.textContent)">A blonde woman stands by a bridge yelling. A brunette extends  purple and red yarn to the woman. The woman is hallucinating this and is then doing an interview. A group of people in a classroom cheerfully knit away and play with yarn. The blonde woman hallucinates seeing the woman who gave her the yarn, and starts laughing hysterically. The group cheerfully displays their yarn.</button>
        <button type="button" class="sample-pill" onclick="runQuickSample(this.textContent)">A man wearing a green outfit is leading a camel. Two people are sitting on top of the camel. A man is walking next to the camel.</button>
      </div>

      <div class="controls">
        <label class="control-item">Top-K:
          <select id="topKSelect" class="select-ctl">
            <option value="5">5</option>
            <option value="10" selected>10</option>
            <option value="20">20</option>
            <option value="50">50</option>
            <option value="100">100 (AI Challenge)</option>
          </select>
        </label>
        <label class="control-item">Chế độ:
          <select id="modeSelect" class="select-ctl">
            <option value="fast">Fast (Visual Vector)</option>
            <option value="accurate" selected>Accurate (QueryGraph + Multimodal)</option>
          </select>
        </label>
        <label class="control-item">Xếp hạng:
          <select id="rankModeSelect" class="select-ctl">
            <option value="moment" selected>Moment Ranking</option>
            <option value="diverse_video">Diverse Video</option>
          </select>
        </label>
        <label class="control-item">Dataset:
          <input id="datasetInput" list="datasetPresets" class="input-ctl" type="text" placeholder="Tất cả (tuỳ chọn)" style="width:124px;">
          <datalist id="datasetPresets">
            <option value="msrvtt"></option>
            <option value="avc"></option>
            <option value="qvhighlights"></option>
          </datalist>
        </label>
        <label class="control-item">Backend:
          <select id="backendSelect" class="select-ctl">
            <option value="auto" selected>Auto</option>
            <option value="siglip2">SigLIP2</option>
            <option value="clip">CLIP</option>
          </select>
        </label>
        <label class="checkbox-ctl" title="Bật Lean 3-Stage VPG Cascade + Adaptive 48f/128f">
          <input type="checkbox" id="leanVpgChk" checked>
          <span>Lean VPG Cascade</span>
        </label>
        <label class="checkbox-ctl" title="Tăng đa dạng kết quả Top-10 bằng Maximal Marginal Relevance">
          <input type="checkbox" id="mmrDiversityChk">
          <span>MMR Diversity</span>
        </label>
        <label class="checkbox-ctl" title="Tự động dịch truy vấn tiếng Việt sang tiếng Anh trước khi tìm kiếm">
          <input type="checkbox" id="translateViChk" checked>
          <span>Dịch VI→EN</span>
        </label>
        <label class="checkbox-ctl">
          <input type="checkbox" id="verifyRelationsChk">
          <span>Verify relations</span>
        </label>
        <div class="control-item" style="margin-left:auto;">
          <span>Grid:</span>
          <div id="gridDensityControls" class="segmented">
            <button type="button" class="seg-btn" data-cols="2">2</button>
            <button type="button" class="seg-btn active" data-cols="3">3</button>
            <button type="button" class="seg-btn" data-cols="4">4</button>
            <button type="button" class="seg-btn" data-cols="5">5</button>
          </div>
        </div>
      </div>
    </div>

    <div id="loadingBar" class="banner banner-loading">
      <span class="spinner"></span>
      <span>Đang truy vấn đa phương thức và tổng hợp chuỗi sự kiện...</span>
    </div>
    <div id="errorBanner" class="banner banner-error"></div>
    <div id="degradedBanner" class="banner banner-degraded"></div>
    <div id="translationBanner" class="banner banner-translation"></div>

    <!-- Active Relevance Feedback Tray -->
    <div id="feedbackTray" class="feedback-tray">
      <div>
        <strong style="color:var(--primary);">Interactive Feedback (&lt;10 ms):</strong>
        <span id="feedbackSummaryText" style="color:var(--text-muted);">Chưa chọn phản hồi</span>
      </div>
      <div style="display:flex; gap:6px; flex-wrap:wrap;">
        <button type="button" class="btn btn-sm" onclick="submitRelevanceFeedback()">Tái xếp hạng tức thì</button>
        <button type="button" class="btn btn-secondary btn-sm" onclick="clearFeedbackSelections()">Đặt lại</button>
      </div>
    </div>

    <!-- QueryGraph Inspector -->
    <div class="graph-panel" id="graphPanel">
      <div class="graph-title">
        <span>Phân tích Truy vấn (QueryGraph v1)</span>
        <span id="graphStatusBadge" class="badge badge-supported">validated</span>
      </div>
      <div id="graphEntities" style="margin-bottom: 6px;"></div>
      <div id="graphPredicates"></div>
    </div>

    <!-- Shortlist Pinning Tray -->
    <div id="shortlistTray" class="shortlist-tray">
      <div class="shortlist-header">
        <div><strong style="color:#FBBF24;">Shortlist Đã Ghim (<span id="shortlistCount">0</span>)</strong> <span style="color:var(--text-muted);">• Nhấn phím <span class="kbd">P</span> hoặc nút Ghim để chọn ứng viên nộp bài</span></div>
        <div style="display:flex; gap:6px; flex-wrap:wrap;">
          <button class="btn btn-accent-green btn-sm" onclick="exportPinned('aic_kis')">Export Đáp Án Đã Ghim (video_id, frame_index)</button>
          <button class="btn btn-secondary btn-sm" onclick="exportPinned('aic_trake')">Export Pinned TRAKE</button>
          <button class="btn btn-secondary btn-sm" onclick="clearShortlist()">Xóa hết</button>
        </div>
      </div>
      <div id="shortlistChips" class="shortlist-chips"></div>
    </div>

    <div class="meta-bar">
      <span id="resultsMeta">Chưa có tìm kiếm. Nhập câu hỏi và nhấn Tìm kiếm (hoặc phím <span class="kbd">/</span> để gõ nhanh, <span class="kbd">1</span>–<span class="kbd">9</span> mở nhanh Inspector).</span>
      <span id="timingsMeta" style="font-family:var(--font-mono);"></span>
    </div>

    <!-- Live Stage Latency Breakdown Bar -->
    <div id="latencyBreakdownBar" class="latency-bar">
      <div class="lat-track" id="latencyTrack"></div>
      <div class="lat-pills" id="latencyPills"></div>
    </div>

    <div class="grid" id="resultsGrid"></div>
  </div>

  <!-- Modal Inspector -->
  <div class="modal-overlay" id="modalOverlay" onclick="closeModalOnBg(event)">
    <div class="modal" id="inspectorModal" role="dialog" aria-modal="true" aria-labelledby="modalVideoId">
      <div class="modal-header">
        <div>
          <strong id="modalVideoId" style="color:var(--primary); font-family:var(--font-mono); font-size:14px;"></strong>
          <div id="modalTiming" style="font-size:12px; color:var(--text-muted); margin-top:2px; font-family:var(--font-mono);"></div>
        </div>
        <div class="modal-header-actions">
          <button type="button" id="prevCandidateBtn" class="btn btn-secondary btn-sm">Prev (<span class="kbd">[</span>)</button>
          <button type="button" id="nextCandidateBtn" class="btn btn-secondary btn-sm">Next (<span class="kbd">]</span>)</button>
          <button type="button" id="modalPinBtn" class="btn btn-secondary btn-sm btn-pin" onclick="togglePinActive()">Ghim (<span class="kbd">P</span>)</button>
          <button type="button" id="layoutToggleBtn" class="btn btn-secondary btn-sm" onclick="toggleSplitLayout()">Chia 2 cột</button>
          <button type="button" id="theaterToggleBtn" class="btn btn-secondary btn-sm" onclick="toggleTheaterMode()">Phóng to (F)</button>
          <button type="button" id="modalCloseBtn" class="btn btn-secondary btn-sm">Đóng (Esc)</button>
        </div>
      </div>
      <div class="modal-body">
        <div id="inspectorLayout" class="inspector-layout">
          <div class="inspector-primary">
            <div class="video-container">
              <video id="player" controls preload="metadata" playsinline></video>
              <div id="playerStatus" class="player-status">Đang tải...</div>
            </div>

            <div class="timeline-bar-wrap">
              <div class="timeline-meta">
                <span id="playerTimeDisplay">00:00.00 / 00:00.00</span>
                <span id="momentWindowDisplay">Khoảnh khắc: --</span>
              </div>
              <div id="timelineTrack" class="timeline-track" title="Nhấn để tua đến vị trí trên timeline" onclick="seekFromTimeline(event)">
                <div id="timelineMomentWindow" class="timeline-moment-window" style="left:0%; width:0%;"></div>
                <div id="timelineEventSegments"></div>
                <div id="timelinePlayhead" class="timeline-playhead" style="left:0%;"></div>
              </div>
            </div>

            <div id="momentJumpPills" class="jump-pills"></div>

            <div class="inspector-card">
              <div class="inspector-card-header">
                <strong style="color:var(--primary);">Duyệt Keyframes Lân Cận (Neighbor Filmstrip)</strong>
                <span id="neighborMeta" style="color:var(--text-muted); font-size:11px; font-family:var(--font-mono);"></span>
              </div>
              <div id="neighborFilmstrip" class="filmstrip-row">
                <span style="color:var(--text-muted); font-size:12px;">Đang tải các frame lân cận...</span>
              </div>
            </div>

            <div class="inspector-controls">
              <button class="btn btn-sm" onclick="replayMoment()">Replay Moment (<span class="kbd">R</span>)</button>
              <button type="button" class="btn btn-secondary btn-sm" onclick="expandClipContext(5)">Mở rộng ±5s</button>
              <button class="btn btn-secondary btn-sm" onclick="seekRelative(-5)">−5s (<span class="kbd">←</span>)</button>
              <button class="btn btn-secondary btn-sm" onclick="seekRelative(5)">+5s (<span class="kbd">→</span>)</button>
              <label class="control-item" style="font-size:12px; color:var(--text-muted);">Tốc độ:
                <select id="playbackSpeedSelect" class="select-ctl" style="padding:4px 8px; font-size:12px;" onchange="setPlaybackSpeed(this.value)">
                  <option value="0.75">0.75x</option>
                  <option value="1" selected>1x</option>
                  <option value="1.25">1.25x</option>
                  <option value="1.5">1.5x</option>
                </select>
              </label>
              <button class="btn btn-secondary btn-sm" onclick="stepFrame(-1)">−1 Frame (<span class="kbd">,</span>)</button>
              <button class="btn btn-secondary btn-sm" onclick="stepFrame(1)">+1 Frame (<span class="kbd">.</span>)</button>
              <button class="btn btn-secondary btn-sm" onclick="copyInfo()">Copy Video + Frame</button>
              <button type="button" id="promoteRepKfBtn" class="btn btn-accent-green btn-sm" onclick="promoteActiveOrdinalAsRep()">Đặt làm Keyframe xuất</button>
              <span class="shortcuts-hint">
                <span class="kbd">Space</span> Play/Pause • <span class="kbd">←</span>/<span class="kbd">→</span> ±5s • <span class="kbd">[</span>/<span class="kbd">]</span> Ứng viên • <span class="kbd">P</span> Ghim • <span class="kbd">F</span> Phóng to
              </span>
            </div>
          </div>

          <div class="inspector-sidebar">
            <div id="modalEvidenceBox" class="inspector-card">
              <div class="inspector-card-header">
                <strong style="color:var(--primary);">Bằng chứng đa phương thức (Evidence Items)</strong>
                <div id="evidenceFilterTabs" class="evidence-tabs">
                  <button class="evidence-tab active" data-filter="all" onclick="setEvidenceFilter('all')">Tất cả</button>
                  <button class="evidence-tab" data-filter="visual" onclick="setEvidenceFilter('visual')">Visual</button>
                  <button class="evidence-tab" data-filter="ocr" onclick="setEvidenceFilter('ocr')">OCR</button>
                  <button class="evidence-tab" data-filter="asr" onclick="setEvidenceFilter('asr')">ASR</button>
                </div>
              </div>
              <div id="modalEvidenceList" style="display:flex; flex-wrap:wrap; gap:6px;"></div>
            </div>

            <div class="inspector-card">
              <div class="inspector-card-header">
                <strong style="color:var(--primary);">Exact Bit-Level Decoded Frame (Ledger Verification)</strong>
              </div>
              <div class="frame-verify-row" style="display:flex; flex-direction:column; gap:10px;">
                <img id="exactFrameImg" class="frame-preview" alt="Exact Frame">
                <div id="frameDetails" style="font-size:12px; color:var(--text-muted); line-height:1.6; font-family:var(--font-mono);"></div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <div class="toast" id="toast"></div>

  <script>
    const EVENT_COLORS = ["#38BDF8", "#22C55E", "#F59E0B", "#A855F7", "#EC4899", "#14B8A6"];
    let currentResults = [];
    let activeResultIndex = -1;
    let activeMoment = null;
    let currentOrdinal = 0;
    let currentFrameObjectUrl = null;
    let inspectorToken = 0;
    let seekAbortController = null;
    let clipWindowStartSec = 0;
    let clipWindowEndSec = 0;
    let clipWindowPadSec = 0;
    let activeEvidenceFilter = "all";
    const pinnedMap = new Map();
    let lastSearchedQuery = "";
    const feedbackPosSet = new Set();
    const feedbackNegSet = new Set();

    function escapeHtml(text) {
      return String(text || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function showToast(msg) {
      const t = document.getElementById("toast");
      t.textContent = msg;
      t.style.display = "block";
      setTimeout(() => { t.style.display = "none"; }, 2600);
    }

    function setLoading(isLoading) {
      document.getElementById("loadingBar").style.display = isLoading ? "flex" : "none";
      document.getElementById("searchBtn").disabled = isLoading;
    }

    function showErrorBanner(msg) {
      const el = document.getElementById("errorBanner");
      if (!msg) {
        el.style.display = "none";
        el.textContent = "";
        return;
      }
      el.textContent = msg;
      el.style.display = "flex";
    }

    function renderDegradedBanner(data) {
      const el = document.getElementById("degradedBanner");
      const diag = (data && data.diagnostics) || {};
      const degradedObj = diag.degraded || {};
      const degradedChannels = Object.keys(degradedObj).filter((k) => degradedObj[k]);
      const warnings = (data && Array.isArray(data.warnings)) ? data.warnings : [];
      const isDegraded = (data && data.status === "degraded") || degradedChannels.length > 0;
      if (!isDegraded && warnings.length === 0) {
        el.style.display = "none";
        el.innerHTML = "";
        return;
      }
      const parts = [];
      if (isDegraded) {
        const detail = degradedChannels.length > 0 ? degradedChannels.join(", ") : "một số kênh bị suy giảm";
        parts.push(`<strong>Chế độ suy giảm (Degraded):</strong> ${escapeHtml(detail)}`);
      }
      if (warnings.length > 0) {
        parts.push(`<strong>Lưu ý:</strong> ${warnings.map(escapeHtml).join(" • ")}`);
      }
      el.innerHTML = parts.join("<br>");
      el.style.display = "block";
    }

    function renderStartupOverlay(h) {
      const overlay = document.getElementById("startupOverlay");
      const msgEl = document.getElementById("startupMessage");
      const elapsedEl = document.getElementById("startupElapsed");
      const pctText = document.getElementById("startupProgressText");
      const pctBar = document.getElementById("startupProgressBar");
      const vramText = document.getElementById("startupVramText");
      const vramBar = document.getElementById("startupVramBar");
      const listEl = document.getElementById("startupStageList");
      const errBanner = document.getElementById("startupErrorBanner");
      const errText = document.getElementById("startupErrorText");
      const spinnerEl = document.getElementById("startupSpinner");
      const searchBtn = document.getElementById("searchBtn");
      const queryInput = document.getElementById("queryInput");

      const st = (h && h.startup) ? h.startup : { status: "ready", progress_pct: 100, stages: [] };
      const status = String(st.status || "ready");
      const isLoading = status === "loading";
      const isError = status === "error";

      if (overlay) {
        overlay.classList.toggle("active", isLoading || isError);
      }
      if (searchBtn) searchBtn.disabled = isLoading;
      if (queryInput) queryInput.disabled = isLoading;
      if (spinnerEl) spinnerEl.style.display = isLoading ? "block" : "none";

      if (msgEl && st.message) msgEl.textContent = st.message;
      const elapsedSec = Number(st.elapsed_ms || 0) / 1000.0;
      if (elapsedEl) elapsedEl.textContent = `${elapsedSec.toFixed(1)}s`;
      const pct = Math.max(0, Math.min(100, Number(st.progress_pct ?? (isLoading ? 0 : 100))));
      if (pctText) pctText.textContent = `${pct}%`;
      if (pctBar) pctBar.style.width = `${pct}%`;

      const alloc = st.vram_allocated_mib ?? h?.vram_allocated_mib;
      const res = st.vram_reserved_mib ?? h?.vram_reserved_mib;
      const total = st.vram_total_mib ?? h?.vram_total_mib;
      if (vramText && vramBar) {
        if (alloc !== null && alloc !== undefined && total) {
          vramText.textContent = `${Number(alloc).toFixed(0)} MiB alloc (${Number(res ?? alloc).toFixed(0)} MiB res) / ${Number(total).toFixed(0)} MiB`;
          const vPct = Math.max(0, Math.min(100, Math.round((Number(res ?? alloc) / Number(total)) * 100)));
          vramBar.style.width = `${vPct}%`;
        } else {
          vramText.textContent = "CPU / VRAM N/A";
          vramBar.style.width = "0%";
        }
      }

      if (listEl) {
        const stages = Array.isArray(st.stages) ? st.stages : [];
        listEl.innerHTML = stages.map((s) => {
          const sStat = String(s.status || "pending");
          const detailHtml = s.detail ? `<span class="startup-stage-detail">${escapeHtml(String(s.detail))}</span>` : "";
          const msTxt = (s.elapsed_ms !== null && s.elapsed_ms !== undefined) ? ` (${(Number(s.elapsed_ms) / 1000).toFixed(1)}s)` : "";
          return `<div class="startup-stage-row ${escapeHtml(sStat)}">
            <div><span class="startup-stage-name">${escapeHtml(String(s.label || s.id))}</span>${detailHtml}</div>
            <span class="startup-stage-badge ${escapeHtml(sStat)}">${escapeHtml(sStat)}${escapeHtml(msTxt)}</span>
          </div>`;
        }).join("");
      }

      if (errBanner && errText) {
        if (isError && st.error) {
          errBanner.style.display = "block";
          errText.textContent = String(st.error);
        } else {
          errBanner.style.display = "none";
        }
      }
    }

    async function refreshHealthTelemetry(dataOpt = null) {
      const dot = document.getElementById("healthStatusDot");
      const txt = document.getElementById("healthStatusText");
      const devP = document.getElementById("healthDevicePill");
      const corP = document.getElementById("healthCorpusPill");
      const casP = document.getElementById("healthCascadePill");
      const llmP = document.getElementById("healthLlmPill");
      const vlmP = document.getElementById("healthVlmPill");
      const trP = document.getElementById("healthTranslatorPill");
      const vramP = document.getElementById("healthVramPill");
      try {
        let h = dataOpt;
        if (!h) {
          const resp = await fetch("/health");
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          h = await resp.json();
        }
        renderStartupOverlay(h);
        const stStatus = String(h?.startup?.status || "ready");
        if (stStatus === "loading") {
          dot.className = "health-dot warn";
          txt.textContent = `Preloading (${h?.startup?.progress_pct ?? 0}%)`;
        } else if (stStatus === "error") {
          dot.className = "health-dot err";
          txt.textContent = "Startup Error";
        } else {
          dot.className = `health-dot ${h.engine_active ? "ok" : "warn"}`;
          txt.textContent = h.engine_active ? `Engine Online (${h.backend})` : "Engine Standby";
        }
        devP.textContent = `Device: ${h.device || (h.cuda_available ? "cuda" : "cpu")}`;
        corP.textContent = `Corpus: ${h.indexed_videos ?? 0} videos • ${h.indexed_vectors ?? 0} vectors`;
        const feats = [];
        if (h.vpg_loaded) feats.push("VPG");
        if (h.multibackbone_ready) feats.push("3-BB");
        if (h.dense128_ready) feats.push("+128f");
        if (h.lean_vpg_cascade) feats.push("Lean-Cascade");
        if (h.fast_reranker_mode && h.fast_reranker_mode !== "off") feats.push(`FastRerank(${h.fast_reranker_mode})`);
        casP.textContent = `Grounding: ${feats.length ? feats.join(" + ") : "Base"}`;
        if (llmP) {
          if (h.llm_enabled) {
            llmP.textContent = h.llm_loaded ? "LLM: Qwen2.5-1.5B NF4 Loaded" : "LLM: Qwen2.5-1.5B Pending";
          } else {
            llmP.textContent = "LLM: Rules-Only";
          }
        }
        if (vlmP) {
          if (h.vlm_enabled) {
            vlmP.textContent = h.vlm_loaded ? "VLM: Qwen2.5-VL-3B NF4 Loaded" : "VLM: Qwen2.5-VL-3B Pending";
          } else {
            vlmP.textContent = "VLM: Off (Low-Latency)";
          }
        }
        if (trP) {
          if (h.translator_backend && h.translator_backend !== "off") {
            trP.textContent = `Translator: ${h.translator_backend}${h.translator_loaded ? " Ready" : ""}`;
          } else {
            trP.textContent = "Translator: Off";
          }
        }
        if (vramP) {
          vramP.textContent = (h.vram_allocated_mib !== null && h.vram_allocated_mib !== undefined && h.vram_total_mib)
            ? `VRAM: ${Number(h.vram_allocated_mib).toFixed(0)}/${Number(h.vram_total_mib).toFixed(0)} MiB`
            : "VRAM: CPU";
        }
        return h;
      } catch (err) {
        dot.className = "health-dot err";
        txt.textContent = "Health check error";
        return null;
      }
    }

    let _startupPollTimer = null;
    async function pollStartupHealth() {
      if (_startupPollTimer) {
        clearTimeout(_startupPollTimer);
        _startupPollTimer = null;
      }
      const h = await refreshHealthTelemetry();
      const status = String(h?.startup?.status || "loading");
      if (!h || status === "loading") {
        _startupPollTimer = setTimeout(pollStartupHealth, 450);
      } else {
        const qi = document.getElementById("queryInput");
        if (qi && !qi.disabled && document.activeElement === document.body) {
          qi.focus();
        }
      }
    }

    function setGridDensity(cols) {
      const n = Math.min(5, Math.max(2, Number(cols) || 3));
      document.documentElement.style.setProperty("--grid-cols", String(n));
      const gridEl = document.getElementById("resultsGrid");
      if (gridEl) {
        gridEl.classList.remove("cols-2", "cols-3", "cols-4", "cols-5");
        gridEl.classList.add(`cols-${n}`);
        gridEl.dataset.cols = String(n);
      }
      document.querySelectorAll("#gridDensityControls .seg-btn").forEach((b) => {
        b.classList.toggle("active", Number(b.getAttribute("data-cols")) === n);
      });
    }

    function runQuickSample(text) {
      const inp = document.getElementById("queryInput");
      inp.value = String(text || "").trim();
      performSearch();
    }

    document.getElementById("queryInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") performSearch();
    });

    window.addEventListener("keydown", (e) => {
      const overlay = document.getElementById("modalOverlay");
      const modalOpen = overlay.style.display === "flex";
      const tag = (document.activeElement && document.activeElement.tagName || "").toLowerCase();
      const inFormControl = tag === "input" || tag === "textarea" || tag === "select";

      if (e.ctrlKey && e.key === "Enter") {
        e.preventDefault();
        performSearch();
        return;
      }

      if (modalOpen) {
        if (e.key === "Escape") { closeModal(); return; }
        if (inFormControl) return;
        if (e.key === " " || e.code === "Space") { e.preventDefault(); togglePlayPause(); }
        else if (e.key === "ArrowLeft") { e.preventDefault(); seekRelative(-5); }
        else if (e.key === "ArrowRight") { e.preventDefault(); seekRelative(5); }
        else if (e.key === "r" || e.key === "R") { replayMoment(); }
        else if (e.key === "f" || e.key === "F") { toggleTheaterMode(); }
        else if (e.key === "[") { e.preventDefault(); cycleCandidate(-1); }
        else if (e.key === "]") { e.preventDefault(); cycleCandidate(1); }
        else if (e.key === "p" || e.key === "P") { togglePinActive(); }
        else if (e.key === ",") { stepFrame(-1); }
        else if (e.key === ".") { stepFrame(1); }
        return;
      }

      if (inFormControl) return;
      if (e.key === "/") {
        e.preventDefault();
        document.getElementById("queryInput").focus();
      } else if (/^[1-9]$/.test(e.key)) {
        const idx = parseInt(e.key, 10) - 1;
        if (idx >= 0 && idx < currentResults.length) {
          openInspector(idx);
        }
      }
    });

    function formatTimeSec(sec) {
      if (!Number.isFinite(sec) || sec < 0) return "00:00.00";
      const mins = Math.floor(sec / 60);
      const rem = sec - mins * 60;
      return `${String(mins).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
    }

    function updateTimelineUI() {
      const player = document.getElementById("player");
      const timeDisplay = document.getElementById("playerTimeDisplay");
      const momentDisplay = document.getElementById("momentWindowDisplay");
      const playhead = document.getElementById("timelinePlayhead");
      const winEl = document.getElementById("timelineMomentWindow");
      const segsEl = document.getElementById("timelineEventSegments");

      const clipSpan = Math.max(0.5, clipWindowEndSec - clipWindowStartSec);
      const dur = (Number.isFinite(player.duration) && player.duration > 0) ? player.duration : clipSpan;
      const cur = Number.isFinite(player.currentTime) ? player.currentTime : 0;
      const absCur = clipWindowStartSec + cur;
      timeDisplay.textContent = `${formatTimeSec(absCur)} / ${formatTimeSec(clipWindowStartSec + dur)} (Clip ${formatTimeSec(cur)})`;

      playhead.style.left = dur > 0 ? `${Math.min(100, Math.max(0, (cur / dur) * 100))}%` : "0%";
      segsEl.innerHTML = "";

      if (activeMoment) {
        const startSec = Number(activeMoment.moment_start_seconds || 0);
        const endSec = Number(activeMoment.moment_end_seconds || startSec);
        momentDisplay.textContent = `Đoạn clip: ${clipWindowStartSec.toFixed(2)}s – ${clipWindowEndSec.toFixed(2)}s (Yêu cầu: ${startSec.toFixed(2)}s – ${endSec.toFixed(2)}s)`;
        const leftPct = Math.min(100, Math.max(0, ((startSec - clipWindowStartSec) / dur) * 100));
        const rightPct = Math.min(100, Math.max(leftPct, ((endSec - clipWindowStartSec) / dur) * 100));
        winEl.style.left = `${leftPct}%`;
        winEl.style.width = `${Math.max(1.5, rightPct - leftPct)}%`;

        const spans = Array.isArray(activeMoment.event_spans) ? activeMoment.event_spans : [];
        spans.forEach((sp, i) => {
          const s = Number(sp.start_sec || 0);
          const e = Number(sp.end_sec || s);
          const relStart = Math.max(0, s - clipWindowStartSec);
          const relEnd = Math.min(dur, Math.max(relStart, e - clipWindowStartSec));
          const lPct = Math.min(100, Math.max(0, (relStart / dur) * 100));
          const wPct = Math.max(1.5, Math.min(100 - lPct, ((relEnd - relStart) / dur) * 100));
          const seg = document.createElement("div");
          seg.className = "timeline-event-seg";
          seg.style.left = `${lPct}%`;
          seg.style.width = `${wPct}%`;
          seg.style.background = EVENT_COLORS[i % EVENT_COLORS.length];
          segsEl.appendChild(seg);
        });
      } else {
        momentDisplay.textContent = "Đoạn clip: --";
        winEl.style.left = "0%";
        winEl.style.width = "0%";
      }
    }

    function seekFromTimeline(event) {
      const player = document.getElementById("player");
      const track = document.getElementById("timelineTrack");
      const dur = Number.isFinite(player.duration) && player.duration > 0
        ? player.duration
        : Math.max(0.5, clipWindowEndSec - clipWindowStartSec);
      if (dur <= 0) return;
      const rect = track.getBoundingClientRect();
      if (!rect || rect.width <= 0) return;
      const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
      seekPlayerSafely(clipWindowStartSec + ratio * dur, false);
    }

    function toggleTheaterMode() {
      const modal = document.getElementById("inspectorModal");
      const btn = document.getElementById("theaterToggleBtn");
      if (!modal || !btn) return;
      const isTheater = modal.classList.toggle("theater");
      btn.textContent = isTheater ? "Thu gọn (F)" : "Phóng to (F)";
    }

    function toggleSplitLayout() {
      const layout = document.getElementById("inspectorLayout");
      const btn = document.getElementById("layoutToggleBtn");
      if (!layout || !btn) return;
      const isSplit = layout.classList.toggle("split-view");
      btn.textContent = isSplit ? "1 cột lớn" : "Chia 2 cột";
    }

    (function setupPlayerEvents() {
      const player = document.getElementById("player");
      const statusEl = document.getElementById("playerStatus");
      player.addEventListener("waiting", () => { statusEl.textContent = "Đang đệm video..."; statusEl.style.display = "block"; });
      player.addEventListener("seeking", () => { statusEl.textContent = "Đang tua..."; statusEl.style.display = "block"; });
      ["canplay", "seeked", "playing", "pause"].forEach((evt) => {
        player.addEventListener(evt, () => { statusEl.style.display = "none"; updateTimelineUI(); });
      });
      ["loadedmetadata", "timeupdate", "durationchange"].forEach((evt) => {
        player.addEventListener(evt, updateTimelineUI);
      });
      player.addEventListener("error", () => {
        if (player.getAttribute("src")) {
          statusEl.textContent = "Không thể phát luồng video.";
          statusEl.style.display = "block";
        }
      });
    })();

    function renderLatencyBreakdown(timings, diagnostics) {
      const bar = document.getElementById("latencyBreakdownBar");
      const track = document.getElementById("latencyTrack");
      const pills = document.getElementById("latencyPills");
      if (!timings || timings.elapsed_ms == null) {
        bar.style.display = "none";
        return;
      }
      const tParse = Number(timings.t_parse_ms || 0);
      const tEncode = Number(timings.t_encode_ms || 0);
      const tShort = Number(timings.t_faiss_ms || 0) + Number(timings.t_fts5_ms || 0);
      const tVpg = Number(timings.t_vpg_ms || timings.t_fusion_ms || 0);
      const tVlm = Number(timings.t_vlm_ms || 0);
      const tBound = Number(timings.t_boundary_ms || 0);
      const tTotal = Math.max(0.1, Number(timings.t_total_ms || timings.elapsed_ms || 1));

      const segs = [
        { name: "Parse", val: tParse, color: "#64748B" },
        { name: "Encode", val: tEncode, color: "#38BDF8" },
        { name: "Shortlist", val: tShort, color: "#22C55E" },
        { name: "VPG/Ground", val: tVpg > 0 ? tVpg : Math.max(0, tBound - tVlm), color: "#F59E0B" },
        { name: "VLM", val: tVlm, color: "#A855F7" },
      ];
      track.innerHTML = segs.map((s) => {
        const w = Math.max(0, (s.val / tTotal) * 100);
        return w > 0.5 ? `<div class="lat-seg" style="width:${w.toFixed(1)}%; background:${s.color};" title="${s.name}: ${s.val.toFixed(1)} ms"></div>` : "";
      }).join("");

      const pathTag = diagnostics && diagnostics.stage2_retrieval_path
        ? `<span style="color:var(--primary);">[${escapeHtml(diagnostics.stage2_retrieval_path)}]</span>`
        : "";
      pills.innerHTML = segs.map((s) => `<span><span style="color:${s.color};">●</span> ${s.name}: <strong>${s.val.toFixed(1)}ms</strong></span>`).join("")
        + ` <span>Total: <strong>${tTotal.toFixed(1)}ms</strong></span> ${pathTag}`;
      bar.style.display = "flex";
    }

    function renderTranslationBanner(data) {
      const el = document.getElementById("translationBanner");
      if (!el) return;
      const tr = data && data.diagnostics && data.diagnostics.translation;
      if (!tr || !tr.applied || !tr.translated_text) {
        el.style.display = "none";
        el.innerHTML = "";
        return;
      }
      el.innerHTML = `<div><strong>VI → EN (${escapeHtml(tr.backend || "translator")}):</strong> <span style="font-family:var(--font-mono);">${escapeHtml(tr.translated_text)}</span></div><span style="font-family:var(--font-mono); font-size:11px; color:var(--text-muted);">${Number(tr.latency_ms || 0).toFixed(1)} ms${tr.cache_hit ? " (cache)" : ""}</span>`;
      el.style.display = "flex";
    }

    function applySearchPayload(query, data, isPartial = false, ttfrMs = null) {
      lastSearchedQuery = query;
      const durMap = data.video_durations || {};
      currentResults = (data.results || []).map((r) => (
        r.video_duration_seconds == null && durMap[r.video_id] != null
          ? { ...r, video_duration_seconds: durMap[r.video_id] }
          : r
      ));
      renderDegradedBanner(data);
      renderTranslationBanner(data);
      const statusText = isPartial
        ? `${currentResults.length} kết quả cho "${query}" • ⚡ Kết quả tức thì (${Math.round(ttfrMs || 0)} ms) — Đang tinh chỉnh bằng VLM...`
        : `${currentResults.length} kết quả cho "${query}" • Status: ${data.status}`;
      document.getElementById("resultsMeta").textContent = statusText;
      const elapsedVal = data.timings && data.timings.elapsed_ms != null ? Number(data.timings.elapsed_ms) : null;
      if (isPartial) {
        document.getElementById("timingsMeta").textContent = elapsedVal != null ? `TTFR ${elapsedVal.toFixed(0)} ms...` : "Streaming...";
      } else if (elapsedVal != null) {
        document.getElementById("timingsMeta").textContent = (ttfrMs != null && ttfrMs < elapsedVal)
          ? `TTFR ${ttfrMs.toFixed(0)} ms • Total ${elapsedVal.toFixed(1)} ms`
          : `${elapsedVal.toFixed(2)} ms`;
      } else {
        document.getElementById("timingsMeta").textContent = "";
      }
      renderLatencyBreakdown(data.timings, data.diagnostics);
      renderQueryGraph(data.query_graph);
      renderGrid(currentResults);
    }

    async function performSearch() {
      const query = document.getElementById("queryInput").value.trim();
      if (!query) return;

      const topK = parseInt(document.getElementById("topKSelect").value, 10);
      const mode = document.getElementById("modeSelect").value;
      const rankMode = document.getElementById("rankModeSelect").value;
      const dataset = document.getElementById("datasetInput").value.trim();
      const backend = document.getElementById("backendSelect").value;
      const verifyRelations = document.getElementById("verifyRelationsChk").checked;
      const leanVpg = document.getElementById("leanVpgChk").checked;
      const mmrChecked = document.getElementById("mmrDiversityChk")?.checked || false;
      const translateVi = document.getElementById("translateViChk")?.checked ?? true;

      const filters = {};
      if (dataset) filters.dataset = dataset;
      if (backend && backend !== "auto") filters.backend = backend;

      const reqBody = JSON.stringify({
        query,
        top_k: topK,
        mode,
        ranking_mode: rankMode,
        filters,
        verify_relations: verifyRelations,
        lean_vpg: leanVpg,
        diversity_lambda: mmrChecked ? 0.85 : null,
        translate_vi: translateVi,
      });

      showErrorBanner("");
      setLoading(true);
      document.getElementById("resultsMeta").textContent = "Đang tìm kiếm...";

      let ttfrMs = null;
      const tClient0 = performance.now();
      try {
        let resp = await fetch("/v1/search/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: reqBody,
        });
        if (resp.status === 404 || resp.status === 405) {
          resp = await fetch("/v1/search", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: reqBody,
          });
        }
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

        const ctype = (resp.headers.get("content-type") || "").toLowerCase();
        if (ctype.includes("text/event-stream") && resp.body) {
          const reader = resp.body.getReader();
          const decoder = new TextDecoder();
          let buffer = "";
          while (true) {
            const { value, done } = await reader.read();
            if (value) buffer += decoder.decode(value, { stream: !done });
            let sepIdx = buffer.indexOf("\n\n");
            while (sepIdx !== -1) {
              const block = buffer.slice(0, sepIdx);
              buffer = buffer.slice(sepIdx + 2);
              let evName = "message";
              const dataLines = [];
              for (const rawLine of block.split(/\r?\n/)) {
                if (rawLine.startsWith("event:")) evName = rawLine.slice(6).trim();
                else if (rawLine.startsWith("data:")) dataLines.push(rawLine.slice(5).trim());
              }
              if (dataLines.length > 0) {
                const payload = JSON.parse(dataLines.join("\n"));
                if (evName === "error") {
                  throw new Error(payload.detail || "Streaming error");
                }
                if (evName === "partial") {
                  if (ttfrMs === null) {
                    ttfrMs = (payload.timings && payload.timings.elapsed_ms != null)
                      ? Number(payload.timings.elapsed_ms)
                      : (performance.now() - tClient0);
                  }
                  applySearchPayload(query, payload, true, ttfrMs);
                } else if (evName === "final") {
                  applySearchPayload(query, payload, false, ttfrMs);
                }
              }
              sepIdx = buffer.indexOf("\n\n");
            }
            if (done) break;
          }
        } else {
          const data = await resp.json();
          applySearchPayload(query, data, false, null);
        }
        refreshHealthTelemetry();
      } catch (err) {
        showErrorBanner(`Lỗi tìm kiếm: ${err.message}`);
        document.getElementById("resultsMeta").textContent = "Tìm kiếm thất bại.";
      } finally {
        setLoading(false);
      }
    }

    function renderQueryGraph(qg) {
      const panel = document.getElementById("graphPanel");
      if (!qg) { panel.style.display = "none"; return; }
      panel.style.display = "block";
      const statusBadge = document.getElementById("graphStatusBadge");
      const parserStatus = qg.parser?.status || "unknown";
      statusBadge.textContent = parserStatus;
      statusBadge.className = `badge ${parserStatus === "validated" ? "badge-supported" : "badge-partial"}`;

      const entDiv = document.getElementById("graphEntities");
      entDiv.innerHTML = "<strong>Thực thể:</strong> ";
      if (qg.entities && qg.entities.length > 0) {
        qg.entities.forEach((e) => {
          entDiv.innerHTML += `<span class="chip chip-entity">${escapeHtml(e.mention)} (${escapeHtml(e.type)})</span>`;
        });
      } else {
        entDiv.innerHTML += "<span style='color:var(--text-muted); font-size:12px;'>Không có thực thể riêng lẻ</span>";
      }

      const predDiv = document.getElementById("graphPredicates");
      predDiv.innerHTML = "<strong>Vị từ:</strong> ";
      if (qg.predicates && qg.predicates.length > 0) {
        qg.predicates.forEach((p) => {
          const val = p.value ? `: "${escapeHtml(p.value)}"` : "";
          const pol = p.polarity === "negative" ? " [NOT]" : "";
          predDiv.innerHTML += `<span class="chip chip-pred">${escapeHtml(p.kind)}${pol}${val}</span>`;
        });
      } else {
        predDiv.innerHTML += "<span style='color:var(--text-muted); font-size:12px;'>Không có ràng buộc vị từ</span>";
      }
    }

    function summarizeEvidenceBadges(item) {
      const evs = Array.isArray(item.evidence) ? item.evidence : [];
      const counts = { visual: 0, ocr: 0, asr: 0, other: 0 };
      evs.forEach((ev) => {
        const k = String(ev.kind || ev.modality || "").toLowerCase();
        if (k.includes("ocr")) counts.ocr += 1;
        else if (k.includes("asr") || k.includes("audio") || k.includes("speech")) counts.asr += 1;
        else if (k.includes("visual") || k.includes("frame")) counts.visual += 1;
        else counts.other += 1;
      });
      const badges = [];
      if (counts.visual > 0) badges.push(`<span class="badge badge-visual">Visual ×${counts.visual}</span>`);
      if (counts.ocr > 0) badges.push(`<span class="badge badge-ocr">OCR ×${counts.ocr}</span>`);
      if (counts.asr > 0) badges.push(`<span class="badge badge-asr">ASR ×${counts.asr}</span>`);
      if (counts.other > 0) badges.push(`<span class="badge badge-unknown">Evidence ×${counts.other}</span>`);
      return badges.join("");
    }

    function buildCardKeyframeStripHtml(item, cardIdx) {
      const spans = Array.isArray(item.event_spans) ? item.event_spans : [];
      const tiles = [];
      for (let i = 0; i < Math.min(4, spans.length); i++) {
        const sp = spans[i];
        let ord = sp.anchor_ordinal;
        if (ord == null && sp.start_ordinal != null && sp.end_ordinal != null) {
          ord = Math.round(0.5 * (Number(sp.start_ordinal) + Number(sp.end_ordinal)));
        }
        if (ord != null) {
          const url = `/v1/frames/${encodeURIComponent(item.video_id)}/${ord}`;
          const col = EVENT_COLORS[i % EVENT_COLORS.length];
          tiles.push(`<div class="card-kf-tile" onclick="openInspector(${cardIdx}); event.stopPropagation();" title="E${i + 1}: ${escapeHtml(sp.clause_text || '')}"><img src="${url}" loading="lazy" alt="E${i + 1}"><span class="card-kf-tag" style="border-left:2px solid ${col};">E${i + 1}</span></div>`);
        }
      }
      if (tiles.length === 0 && Array.isArray(item.evidence_frame_indices)) {
        const evIdx = item.evidence_frame_indices.slice(0, 4);
        evIdx.forEach((ord, i) => {
          const url = `/v1/frames/${encodeURIComponent(item.video_id)}/${ord}`;
          tiles.push(`<div class="card-kf-tile" onclick="openInspector(${cardIdx}); event.stopPropagation();"><img src="${url}" loading="lazy" alt="F${i + 1}"><span class="card-kf-tag">#${i + 1}</span></div>`);
        });
      }
      return tiles.length > 0 ? `<div class="card-kf-strip">${tiles.join("")}</div>` : "";
    }

    function updateFeedbackTray() {
      const tray = document.getElementById("feedbackTray");
      const summary = document.getElementById("feedbackSummaryText");
      if (!tray || !summary) return;
      if (feedbackPosSet.size === 0 && feedbackNegSet.size === 0) {
        tray.style.display = "none";
        return;
      }
      tray.style.display = "flex";
      summary.textContent = `+ Giống: ${feedbackPosSet.size} • − Loại: ${feedbackNegSet.size}`;
    }

    function toggleFeedbackMark(videoId, kind) {
      if (kind === "pos") {
        feedbackNegSet.delete(videoId);
        if (feedbackPosSet.has(videoId)) feedbackPosSet.delete(videoId);
        else feedbackPosSet.add(videoId);
      } else {
        feedbackPosSet.delete(videoId);
        if (feedbackNegSet.has(videoId)) feedbackNegSet.delete(videoId);
        else feedbackNegSet.add(videoId);
      }
      updateFeedbackTray();
      renderGrid(currentResults);
    }

    function clearFeedbackSelections() {
      feedbackPosSet.clear();
      feedbackNegSet.clear();
      updateFeedbackTray();
      renderGrid(currentResults);
    }

    async function submitRelevanceFeedback() {
      const q = lastSearchedQuery || document.getElementById("queryInput").value.trim();
      if (!q) return;
      const topK = parseInt(document.getElementById("topKSelect").value, 10) || 10;
      const mmrChecked = document.getElementById("mmrDiversityChk")?.checked || false;
      const candIds = currentResults.map((r) => r.video_id);
      try {
        const resp = await fetch("/v1/search/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query: q,
            positive_video_ids: Array.from(feedbackPosSet),
            negative_video_ids: Array.from(feedbackNegSet),
            candidate_video_ids: candIds,
            top_k: topK,
            diversity_lambda: mmrChecked ? 0.85 : null,
          }),
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        if (Array.isArray(data.results)) {
          currentResults = data.results;
          document.getElementById("timingsMeta").textContent = `Feedback ${Number(data.latency_ms || 0).toFixed(1)} ms`;
          renderGrid(currentResults);
          showToast(`Đã tái xếp hạng trong ${Number(data.latency_ms || 0).toFixed(1)} ms`);
        }
      } catch (err) {
        showErrorBanner(`Lỗi feedback: ${err.message}`);
      }
    }

    function buildCardEventTimelineHtml(item) {
      const spans = Array.isArray(item.event_spans) ? item.event_spans : [];
      if (spans.length === 0) return "";
      const maxSpanEnd = Math.max(...spans.map((s) => Number(s.end_sec || 0)), Number(item.moment_end_seconds || 0));
      const dur = Number(item.video_duration_seconds) > 0 ? Number(item.video_duration_seconds) : Math.max(1, maxSpanEnd);
      const segs = spans.map((sp, i) => {
        const s = Number(sp.start_sec || 0);
        const e = Number(sp.end_sec || s);
        const leftPct = Math.min(98, Math.max(0, (s / dur) * 100));
        const widthPct = Math.max(3, Math.min(100 - leftPct, ((e - s) / dur) * 100));
        const col = EVENT_COLORS[i % EVENT_COLORS.length];
        return `<div class="card-tl-seg" style="left:${leftPct.toFixed(1)}%; width:${widthPct.toFixed(1)}%; background:${col};" title="E${i + 1}: ${escapeHtml(sp.clause_text || '')} (${s.toFixed(1)}-${e.toFixed(1)}s)"></div>`;
      }).join("");
      const pills = spans.map((sp, i) => {
        const col = EVENT_COLORS[i % EVENT_COLORS.length];
        return `<span class="ev-mini-pill"><span class="ev-dot" style="background:${col};"></span>E${i + 1}: ${Number(sp.start_sec || 0).toFixed(1)}–${Number(sp.end_sec || 0).toFixed(1)}s</span>`;
      }).join("");
      return `<div class="card-event-timeline"><div class="card-tl-track">${segs}</div><div class="card-tl-legend">${pills}</div></div>`;
    }

    function momentPinKey(item) {
      return `${item.video_id}:${item.moment_start_seconds}:${item.moment_end_seconds}`;
    }

    function togglePin(idx) {
      const item = currentResults[idx];
      if (!item) return;
      const key = momentPinKey(item);
      if (pinnedMap.has(key)) {
        pinnedMap.delete(key);
        showToast(`Đã bỏ ghim ${item.video_id}`);
      } else {
        pinnedMap.set(key, item);
        showToast(`Đã ghim ${item.video_id} vào Shortlist`);
      }
      renderShortlist();
      renderGrid(currentResults);
      updateModalPinBtn();
    }

    function togglePinActive() {
      if (activeResultIndex >= 0) togglePin(activeResultIndex);
    }

    function clearShortlist() {
      pinnedMap.clear();
      renderShortlist();
      renderGrid(currentResults);
      updateModalPinBtn();
    }

    function renderShortlist() {
      const tray = document.getElementById("shortlistTray");
      const countEl = document.getElementById("shortlistCount");
      const chipsEl = document.getElementById("shortlistChips");
      countEl.textContent = String(pinnedMap.size);
      if (pinnedMap.size === 0) {
        tray.style.display = "none";
        chipsEl.innerHTML = "";
        return;
      }
      tray.style.display = "block";
      chipsEl.innerHTML = "";
      pinnedMap.forEach((item, key) => {
        const chip = document.createElement("div");
        chip.className = "pinned-chip";
        const rep = item.representative_original_frame_index || item.start_original_frame_index || 0;
        chip.innerHTML = `<span>${escapeHtml(item.video_id)} • #${rep} (${Number(item.moment_start_seconds || 0).toFixed(1)}–${Number(item.moment_end_seconds || 0).toFixed(1)}s)</span>`;
        chip.onclick = () => {
          const foundIdx = currentResults.findIndex((r) => momentPinKey(r) === key);
          if (foundIdx >= 0) openInspector(foundIdx);
        };
        const rm = document.createElement("button");
        rm.className = "btn btn-secondary btn-sm";
        rm.style.padding = "1px 6px";
        rm.textContent = "×";
        rm.onclick = (e) => {
          e.stopPropagation();
          pinnedMap.delete(key);
          renderShortlist();
          renderGrid(currentResults);
          updateModalPinBtn();
        };
        chip.appendChild(rm);
        chipsEl.appendChild(chip);
      });
    }

    function updateModalPinBtn() {
      const btn = document.getElementById("modalPinBtn");
      if (!btn || !activeMoment) return;
      const isPinned = pinnedMap.has(momentPinKey(activeMoment));
      btn.classList.toggle("pinned", isPinned);
      btn.innerHTML = isPinned ? `Đã ghim (<span class="kbd">P</span>)` : `Ghim (<span class="kbd">P</span>)`;
    }

    function renderGrid(results) {
      const grid = document.getElementById("resultsGrid");
      grid.innerHTML = "";

      if (!results || results.length === 0) {
        grid.innerHTML = `<div style="grid-column: 1/-1; text-align:center; padding: 48px; color:var(--text-muted);">Không tìm thấy khoảnh khắc phù hợp.</div>`;
        return;
      }

      results.forEach((item, idx) => {
        const card = document.createElement("div");
        card.className = "card";
        const repOrd = item.representative_original_frame_index || 0;
        const thumbUrl = `/v1/frames/${encodeURIComponent(item.video_id)}/${repOrd}`;
        const startVal = Number(item.moment_start_seconds || 0);
        const endVal = Number(item.moment_end_seconds || startVal);
        const startSec = startVal.toFixed(2);
        const endSec = endVal.toFixed(2);
        const durSec = Math.max(0, endVal - startVal).toFixed(2);
        const score = Number(item.ranking_score || 0).toFixed(4);
        const isPinned = pinnedMap.has(momentPinKey(item));

        let badgeClass = "badge-partial";
        if (item.match_status === "supported") badgeClass = "badge-supported";
        else if (item.match_status === "contradicted") badgeClass = "badge-contradicted";
        else if (item.match_status === "unknown") badgeClass = "badge-unknown";

        const unresolvedWarn = (item.unresolved_predicates && item.unresolved_predicates.length > 0)
          ? `<div style="font-size:11px; color:#f87171;">Chưa giải quyết: ${item.unresolved_predicates.map(escapeHtml).join(", ")}</div>`
          : "";

        const evidenceBadges = summarizeEvidenceBadges(item);
        const eventTimelineHtml = buildCardEventTimelineHtml(item);
        const kfStripHtml = buildCardKeyframeStripHtml(item, idx);
        const isPos = feedbackPosSet.has(item.video_id);
        const isNeg = feedbackNegSet.has(item.video_id);
        const rankShortcutHtml = idx < 9 ? `<span class="rank-shortcut-badge">#${idx + 1}</span>` : `<span class="rank-shortcut-badge">#${idx + 1}</span>`;

        card.innerHTML = `
          <div class="thumb-wrap" onclick="openInspector(${idx})">
            <img src="${thumbUrl}" class="thumb" alt="Thumbnail ${escapeHtml(item.video_id)}" loading="lazy" onerror="this.removeAttribute('src'); this.alt='Không có thumbnail';">
            ${rankShortcutHtml}
            <span class="thumb-time-pill">${startSec}s – ${endSec}s</span>
          </div>
          <div class="card-body">
            <div class="vid-title" title="${escapeHtml(item.video_id)}">${escapeHtml(item.video_id)}</div>
            <div class="time-info">${startSec}s → ${endSec}s (${durSec}s)</div>
            <div class="frame-info">Frame ordinal: ${item.start_original_frame_index ?? 0} → ${item.end_original_frame_index ?? 0} (rep: ${repOrd})</div>
            ${kfStripHtml}
            ${eventTimelineHtml}
            <div class="score-badge">
              <span class="badge ${badgeClass}">${escapeHtml(item.match_status || "unknown")}</span>
              <span style="color:var(--text-muted); font-family:var(--font-mono);">Score: <strong>${score}</strong></span>
            </div>
            ${evidenceBadges ? `<div class="evidence-badges">${evidenceBadges}</div>` : ""}
            ${unresolvedWarn}
          </div>
          <div class="card-footer">
            <button class="btn btn-sm" onclick="openInspector(${idx})">Mở Inspector</button>
            <button class="btn btn-secondary btn-sm btn-pin ${isPinned ? "pinned" : ""}" onclick="togglePin(${idx})">${isPinned ? "Đã ghim" : "Ghim"}</button>
            <button type="button" class="btn btn-secondary btn-sm btn-rf-pos ${isPos ? "active" : ""}" onclick='toggleFeedbackMark(${JSON.stringify(item.video_id)}, "pos")'>+ Giống</button>
            <button type="button" class="btn btn-secondary btn-sm btn-rf-neg ${isNeg ? "active" : ""}" onclick='toggleFeedbackMark(${JSON.stringify(item.video_id)}, "neg")'>− Loại</button>
            <button class="btn btn-secondary btn-sm" onclick='searchSimilar(${JSON.stringify(item.video_id)}, ${startVal}, ${repOrd})'>Tương tự</button>
            <button class="btn btn-secondary btn-sm" onclick='copySingle(${JSON.stringify(item.video_id)}, ${repOrd})'>Copy ID</button>
          </div>
        `;
        grid.appendChild(card);
      });
    }

    function seekPlayerSafely(absTargetSeconds, autoPlay = false) {
      const player = document.getElementById("player");
      const token = inspectorToken;
      const rawAbs = Number.isFinite(absTargetSeconds) ? Math.max(0, absTargetSeconds) : clipWindowStartSec;
      const safeLocal = Math.max(0, rawAbs - clipWindowStartSec);

      if (seekAbortController) {
        seekAbortController.abort();
        seekAbortController = null;
      }

      const applySeek = () => {
        if (token !== inspectorToken) return;
        const maxDur = Number.isFinite(player.duration) && player.duration > 0 ? player.duration : null;
        const clamped = maxDur !== null ? Math.min(safeLocal, Math.max(0, maxDur - 0.05)) : safeLocal;
        try {
          player.currentTime = clamped;
        } catch (_) {}
        if (autoPlay) {
          player.play().catch(() => {});
        }
      };

      if (player.readyState >= 1) {
        applySeek();
      } else {
        seekAbortController = new AbortController();
        player.addEventListener("loadedmetadata", applySeek, {
          once: true,
          signal: seekAbortController.signal,
        });
      }
    }

    function renderJumpPills(item) {
      const container = document.getElementById("momentJumpPills");
      container.innerHTML = "";
      const startSec = Number(item.moment_start_seconds || 0);
      const endSec = Number(item.moment_end_seconds || startSec);
      const midSec = (startSec + endSec) / 2;

      const pills = [
        { label: `Bắt đầu (${startSec.toFixed(2)}s)`, sec: startSec, primary: true, dotColor: null },
        { label: `Giữa (${midSec.toFixed(2)}s)`, sec: midSec, primary: false, dotColor: null },
        { label: `Kết thúc (${endSec.toFixed(2)}s)`, sec: endSec, primary: false, dotColor: null },
      ];

      const spans = Array.isArray(item.event_spans) ? item.event_spans : [];
      spans.forEach((sp, i) => {
        const s = Number(sp.start_sec || 0);
        const e = Number(sp.end_sec || s);
        const mid = Number.isFinite(sp.anchor_sec) ? Number(sp.anchor_sec) : s;
        const clauseSnip = sp.clause_text ? ` • ${String(sp.clause_text).slice(0, 28)}` : "";
        pills.push({
          label: `E${i + 1}: ${s.toFixed(1)}–${e.toFixed(1)}s${clauseSnip}`,
          sec: mid,
          primary: false,
          dotColor: EVENT_COLORS[i % EVENT_COLORS.length],
        });
      });

      pills.forEach((p) => {
        const btn = document.createElement("button");
        btn.className = `jump-pill ${p.primary ? "jump-pill-primary" : ""}`;
        if (p.dotColor) {
          btn.innerHTML = `<span class="ev-dot" style="background:${p.dotColor};"></span><span>${escapeHtml(p.label)}</span>`;
        } else {
          btn.textContent = p.label;
        }
        btn.onclick = () => seekPlayerSafely(p.sec, true);
        container.appendChild(btn);
      });
    }

    function classifyEvidenceModality(ev) {
      const k = String(ev.kind || ev.modality || "").toLowerCase();
      if (k.includes("ocr")) return "ocr";
      if (k.includes("asr") || k.includes("audio") || k.includes("speech")) return "asr";
      if (k.includes("visual") || k.includes("frame")) return "visual";
      return "other";
    }

    function setEvidenceFilter(filter) {
      activeEvidenceFilter = filter || "all";
      document.querySelectorAll("#evidenceFilterTabs .evidence-tab").forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute("data-filter") === activeEvidenceFilter);
      });
      renderEvidenceList(activeMoment);
    }

    function renderEvidenceList(item) {
      const evList = document.getElementById("modalEvidenceList");
      if (!evList) return;
      evList.innerHTML = "";
      const allEv = item && Array.isArray(item.evidence) ? item.evidence : [];
      const filtered = activeEvidenceFilter === "all"
        ? allEv
        : allEv.filter((ev) => classifyEvidenceModality(ev) === activeEvidenceFilter);

      if (filtered.length > 0) {
        filtered.forEach((ev) => {
          const chip = document.createElement("span");
          const hasTs = Number.isFinite(ev.timestamp_us);
          chip.className = `chip chip-logic ${hasTs ? "chip-btn" : ""}`;
          const label = ev.evidence_id || (hasTs ? `${(ev.timestamp_us / 1e6).toFixed(2)}s` : "item");
          chip.textContent = `${ev.kind || "evidence"}: ${label}`;
          if (hasTs) {
            chip.title = "Nhấn để nhảy tới thời điểm bằng chứng";
            chip.onclick = () => seekPlayerSafely(ev.timestamp_us / 1e6, true);
          }
          evList.appendChild(chip);
        });
      } else if (allEv.length > 0) {
        evList.innerHTML = "<span style='color:var(--text-muted);'>Không có bằng chứng thuộc kênh đã lọc.</span>";
      } else {
        evList.innerHTML = "<span style='color:var(--text-muted);'>Chỉ có bằng chứng khung hình đại diện.</span>";
      }
    }

    function loadActiveClipSegment(padSec = 0) {
      if (!activeMoment) return;
      const startSec = Number.isFinite(activeMoment.start_ms)
        ? activeMoment.start_ms / 1000.0
        : Number(activeMoment.moment_start_seconds || 0);
      const endSec = Number.isFinite(activeMoment.end_ms)
        ? activeMoment.end_ms / 1000.0
        : Number(activeMoment.moment_end_seconds || startSec);
      const vidDur = Number(activeMoment.video_duration_seconds) > 0 ? Number(activeMoment.video_duration_seconds) : null;
      clipWindowPadSec = Math.max(0, Number(padSec) || 0);
      clipWindowStartSec = Math.max(0, startSec - clipWindowPadSec);
      clipWindowEndSec = Math.max(clipWindowStartSec + 1.0, endSec + clipWindowPadSec);
      if (vidDur !== null) {
        clipWindowEndSec = Math.min(vidDur, clipWindowEndSec);
      }
      document.getElementById("modalTiming").textContent =
        `Chỉ phát đoạn yêu cầu: ${clipWindowStartSec.toFixed(2)}s → ${clipWindowEndSec.toFixed(2)}s | Score: ${Number(activeMoment.ranking_score || 0).toFixed(4)} | Rep KF: #${currentOrdinal}`;

      const player = document.getElementById("player");
      const speedSel = document.getElementById("playbackSpeedSelect");
      player.playbackRate = parseFloat(speedSel.value || "1");
      const stEl = document.getElementById("playerStatus");
      stEl.textContent = "Đang cắt & chuẩn hóa H.264 đoạn yêu cầu...";
      stEl.style.display = "block";
      player.src = `/v1/media/${encodeURIComponent(activeMoment.video_id)}/clip?start=${clipWindowStartSec.toFixed(2)}&end=${clipWindowEndSec.toFixed(2)}`;
      seekPlayerSafely(clipWindowStartSec, false);
      updateTimelineUI();
    }

    function expandClipContext(deltaSec = 5) {
      if (!activeMoment) return;
      loadActiveClipSegment(clipWindowPadSec + Number(deltaSec || 5));
      showToast(`Đã mở rộng đoạn clip thêm ±${deltaSec}s`);
    }

    function promoteActiveOrdinalAsRep() {
      if (!activeMoment) return;
      activeMoment.representative_original_frame_index = currentOrdinal;
      if (activeResultIndex >= 0 && currentResults[activeResultIndex]) {
        currentResults[activeResultIndex].representative_original_frame_index = currentOrdinal;
      }
      if (pinnedMap.has(activeMoment.video_id)) {
        const p = pinnedMap.get(activeMoment.video_id);
        p.representative_original_frame_index = currentOrdinal;
      }
      document.getElementById("modalTiming").textContent =
        `Chỉ phát đoạn yêu cầu: ${clipWindowStartSec.toFixed(2)}s → ${clipWindowEndSec.toFixed(2)}s | Score: ${Number(activeMoment.ranking_score || 0).toFixed(4)} | Rep KF: #${currentOrdinal}`;
      renderGrid(currentResults);
      showToast(`Đã đặt Frame #${currentOrdinal} làm Keyframe đại diện Export AIC KIS cho ${activeMoment.video_id}`);
    }

    function openInspector(idx) {
      const item = currentResults[idx];
      if (!item) return;
      inspectorToken += 1;
      activeResultIndex = idx;
      activeMoment = item;
      currentOrdinal = item.representative_original_frame_index ?? item.start_original_frame_index ?? 0;

      document.getElementById("modalVideoId").textContent = `#${idx + 1} • ${item.video_id}`;
      updateModalPinBtn();
      renderJumpPills(item);
      setEvidenceFilter("all");
      loadActiveClipSegment(0);

      const repTime = Number.isFinite(item.representative_timestamp_seconds)
        ? Number(item.representative_timestamp_seconds)
        : Number(item.moment_start_seconds || 0);
      loadExactFrame(item.video_id, currentOrdinal);
      loadNeighborKeyframes(item.video_id, repTime);
      document.getElementById("modalOverlay").style.display = "flex";
    }

    function cycleCandidate(delta) {
      if (!currentResults || currentResults.length === 0) return;
      const nextIdx = (activeResultIndex + delta + currentResults.length) % currentResults.length;
      openInspector(nextIdx);
    }

    function closeModal() {
      inspectorToken += 1;
      activeResultIndex = -1;
      activeMoment = null;
      if (seekAbortController) { seekAbortController.abort(); seekAbortController = null; }
      const player = document.getElementById("player");
      player.pause();
      player.removeAttribute("src");
      player.load();
      updateTimelineUI();
      document.getElementById("playerStatus").style.display = "none";
      document.getElementById("modalOverlay").style.display = "none";
    }

    function closeModalOnBg(e) {
      if (e.target.id === "modalOverlay") closeModal();
    }

    function togglePlayPause() {
      const player = document.getElementById("player");
      if (player.paused) player.play().catch(() => {});
      else player.pause();
    }

    function seekRelative(deltaSeconds) {
      const player = document.getElementById("player");
      seekPlayerSafely(clipWindowStartSec + Math.max(0, (player.currentTime || 0) + deltaSeconds), false);
    }

    function setPlaybackSpeed(rate) {
      const parsed = parseFloat(rate);
      if (Number.isFinite(parsed) && parsed > 0) document.getElementById("player").playbackRate = parsed;
    }

    function replayMoment() {
      if (!activeMoment) return;
      seekPlayerSafely(clipWindowStartSec, true);
    }

    function stepFrame(delta) {
      if (!activeMoment) return;
      currentOrdinal = Math.max(0, currentOrdinal + delta);
      loadExactFrame(activeMoment.video_id, currentOrdinal);
    }

    async function loadExactFrame(videoId, ordinal) {
      const img = document.getElementById("exactFrameImg");
      const details = document.getElementById("frameDetails");
      details.innerHTML = "Đang nạp frame từ server...";
      try {
        const url = `/v1/frames/${encodeURIComponent(videoId)}/${ordinal}`;
        const resp = await fetch(url);
        if (!resp.ok) {
          details.innerHTML = `<span style="color:#f87171;">Lỗi nạp frame: HTTP ${resp.status}</span>`;
          return;
        }
        const pts = resp.headers.get("X-PTS") || "N/A";
        const tsUs = resp.headers.get("X-Timestamp-Us") || "N/A";
        const rev = resp.headers.get("X-Timeline-Revision") || "N/A";
        const blob = await resp.blob();
        if (currentFrameObjectUrl) URL.revokeObjectURL(currentFrameObjectUrl);
        currentFrameObjectUrl = URL.createObjectURL(blob);
        img.src = currentFrameObjectUrl;
        const parsedTs = parseInt(tsUs, 10);
        const tsDisplay = Number.isFinite(parsedTs) ? `${tsUs} µs (${(parsedTs / 1e6).toFixed(4)}s)` : "N/A";
        details.innerHTML = `
          <div><strong>Ordinal:</strong> ${ordinal}</div>
          <div><strong>PTS:</strong> ${escapeHtml(pts)}</div>
          <div><strong>Timestamp:</strong> ${escapeHtml(tsDisplay)}</div>
          <div><strong>Revision:</strong> ${escapeHtml(rev)}</div>
        `;
      } catch (err) {
        details.innerHTML = `<span style="color:#f87171;">Lỗi: ${escapeHtml(err.message)}</span>`;
      }
    }

    function copyInfo() {
      if (!activeMoment) return;
      const text = `${activeMoment.video_id}:${currentOrdinal} [${activeMoment.moment_start_seconds}-${activeMoment.moment_end_seconds}s]`;
      navigator.clipboard.writeText(text).then(() => showToast("Đã sao chép: " + text)).catch(() => {});
    }

    function copySingle(vid, ord) {
      const text = `${vid}:${ord}`;
      navigator.clipboard.writeText(text).then(() => showToast("Đã sao chép: " + text)).catch(() => {});
    }

    async function loadNeighborKeyframes(videoId, centerSec) {
      const strip = document.getElementById("neighborFilmstrip");
      const meta = document.getElementById("neighborMeta");
      if (!strip) return;
      strip.innerHTML = "<span style='color:var(--text-muted); font-size:12px;'>Đang tải keyframe lân cận...</span>";
      try {
        const url = `/v1/videos/${encodeURIComponent(videoId)}/neighbors?timestamp=${encodeURIComponent(centerSec.toFixed(2))}&window=25&limit=15`;
        const resp = await fetch(url);
        if (!resp.ok) {
          strip.innerHTML = "<span style='color:var(--text-muted); font-size:12px;'>Không có keyframe lân cận.</span>";
          if (meta) meta.textContent = "";
          return;
        }
        const data = await resp.json();
        const list = data.neighbors || [];
        if (meta) meta.textContent = `${list.length} keyframes (±25s)`;
        strip.innerHTML = "";
        if (list.length === 0) {
          strip.innerHTML = "<span style='color:var(--text-muted); font-size:12px;'>Không có keyframe lân cận.</span>";
          return;
        }
        list.forEach((kf) => {
          const item = document.createElement("div");
          item.className = `filmstrip-item ${kf.is_anchor ? "active" : ""}`;
          item.innerHTML = `<img src="${kf.thumb_url}" alt="${kf.pts_time}s" loading="lazy"><span>${Number(kf.pts_time).toFixed(1)}s (#${kf.source_frame_index})</span>`;
          item.onclick = () => {
            currentOrdinal = kf.source_frame_index;
            seekPlayerSafely(kf.pts_time, false);
            loadExactFrame(videoId, kf.source_frame_index);
            strip.querySelectorAll(".filmstrip-item").forEach((el) => el.classList.remove("active"));
            item.classList.add("active");
          };
          strip.appendChild(item);
        });
      } catch (err) {
        strip.innerHTML = `<span style='color:var(--text-muted); font-size:12px;'>Không thể tải filmstrip: ${escapeHtml(err.message)}</span>`;
      }
    }

    async function searchSimilar(videoId, tsSec, frameOrd) {
      const topK = parseInt(document.getElementById("topKSelect").value, 10);
      const rankMode = document.getElementById("rankModeSelect").value;
      const dataset = document.getElementById("datasetInput").value.trim();
      const filters = dataset ? { dataset } : {};
      showErrorBanner("");
      setLoading(true);
      document.getElementById("resultsMeta").textContent = `Đang tìm cảnh tương tự ${videoId} @ ${Number(tsSec).toFixed(1)}s...`;
      try {
        const resp = await fetch("/v1/search/similar", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            video_id: videoId,
            timestamp_seconds: Number(tsSec),
            frame_index: Number(frameOrd),
            top_k: topK,
            ranking_mode: rankMode,
            filters,
          }),
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        const durMap = data.video_durations || {};
        currentResults = (data.results || []).map((r) => (
          r.video_duration_seconds == null && durMap[r.video_id] != null
            ? { ...r, video_duration_seconds: durMap[r.video_id] }
            : r
        ));
        renderDegradedBanner(data);
        document.getElementById("resultsMeta").textContent = `${currentResults.length} cảnh tương tự với ${videoId} • Status: ${data.status}`;
        document.getElementById("timingsMeta").textContent = data.timings && data.timings.elapsed_ms != null ? `${data.timings.elapsed_ms} ms` : "";
        renderLatencyBreakdown(data.timings, data.diagnostics);
        renderQueryGraph(null);
        renderGrid(currentResults);
      } catch (err) {
        showErrorBanner(`Lỗi tìm cảnh tương tự: ${err.message}`);
      } finally {
        setLoading(false);
      }
    }

    async function exportPayload(rows, format) {
      if (!rows || rows.length === 0) {
        showToast("Chưa có kết quả để xuất.");
        return;
      }
      try {
        const resp = await fetch("/v1/exports", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ results: rows, format }),
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const blob = await resp.blob();
        const a = document.createElement("a");
        const objUrl = URL.createObjectURL(blob);
        a.href = objUrl;
        const ext = format === "json" ? "json" : "csv";
        a.download = `videntra_${format}.${ext}`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(objUrl), 1000);
        showToast(`Đã xuất file ${format.toUpperCase()}`);
      } catch (err) {
        showToast("Lỗi xuất file: " + err.message);
      }
    }

    function exportData(format) {
      return exportPayload(currentResults, format);
    }

    function exportPinned(format) {
      return exportPayload(Array.from(pinnedMap.values()), format);
    }

    document.addEventListener("DOMContentLoaded", () => {
      pollStartupHealth();
      setGridDensity(3);
      const searchBtnEl = document.getElementById("searchBtn");
      if (searchBtnEl) {
        searchBtnEl.addEventListener("click", (ev) => {
          ev.preventDefault();
          performSearch();
        });
      }
      document.querySelectorAll("#gridDensityControls .seg-btn").forEach((btn) => {
        btn.addEventListener("click", (ev) => {
          ev.preventDefault();
          setGridDensity(Number(btn.getAttribute("data-cols")));
        });
      });
      const prevBtn = document.getElementById("prevCandidateBtn");
      const nextBtn = document.getElementById("nextCandidateBtn");
      const closeBtn = document.getElementById("modalCloseBtn");
      if (prevBtn) prevBtn.addEventListener("click", (ev) => { ev.preventDefault(); cycleCandidate(-1); });
      if (nextBtn) nextBtn.addEventListener("click", (ev) => { ev.preventDefault(); cycleCandidate(1); });
      if (closeBtn) closeBtn.addEventListener("click", (ev) => { ev.preventDefault(); closeModal(); });
    });
  </script>
</body>
</html>
"""


def render_ui_html() -> str:
    """Return the embedded standalone Search & Playback Inspector HTML."""
    return UI_HTML
