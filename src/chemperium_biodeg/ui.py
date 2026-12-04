"""Zero-dependency local browser interface: ``chemperium-biodeg ui``."""

from __future__ import annotations

import base64
import io
import json
import socket
import sys
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from . import __version__
from .io import (
    CAVEATS,
    UserInputError,
    merge_extra_columns,
    read_smiles_file,
    write_results,
)
from .models import ModelFilesError, PathLike, registry
from .scoring import BiodegPredictor, safe_view

_MAX_BODY_BYTES = 25 * 1024 * 1024  # 25 MB upload cap

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>chemperium-biodeg — OECD 301D Predictor</title>
<style>
  :root {
    --bg: #f6f8fb; --card: #ffffff; --border: #dce3ec; --text: #1c2430; --muted: #5a6778;
    --accent: #1d5fa7; --accent-hover: #164b85;
    --a-bg: #d8f3dc; --a-fg: #1b5e20;
    --b-bg: #e9f7ef; --b-fg: #256d3c;
    --c-bg: #fff3cd; --c-fg: #7a5600;
    --d-bg: #ffe5cc; --d-fg: #8c3f00;
    --e-bg: #f8d7da; --e-fg: #842029;
    --warn-bg: #fff8dc; --warn-fg: #6b4e00;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.45; }
  header { background: #142842; color: #fff; padding: 18px 24px; }
  header h1 { margin: 0; font-size: 1.35rem; font-weight: 600; }
  header p { margin: 4px 0 0; font-size: 0.9rem; color: #c7d6ea; }
  main { max-width: 1180px; margin: 22px auto; padding: 0 18px 48px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px;
          padding: 18px 20px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(16,24,40,.04); }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; }
  .tab { border: 1px solid var(--border); background: #f0f4f9; color: var(--text); padding: 7px 14px;
         border-radius: 7px; cursor: pointer; font-weight: 500; font-size: 0.92rem; }
  .tab.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  textarea { width: 100%; min-height: 120px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
             font-size: 0.9rem; padding: 10px 12px; border: 1px solid var(--border); border-radius: 7px; resize: vertical; }
  .dropzone { border: 2px dashed #b5c4d8; border-radius: 8px; padding: 24px; text-align: center;
              background: #fafcff; cursor: pointer; }
  .dropzone.drag { border-color: var(--accent); background: #eef5ff; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 14px; margin-top: 12px; }
  .controls label { display: inline-flex; align-items: center; gap: 6px; font-size: 0.92rem; cursor: pointer; }
  button.primary { background: var(--accent); color: #fff; border: none; border-radius: 7px;
                   padding: 9px 18px; font-size: 0.95rem; font-weight: 600; cursor: pointer; }
  button.primary:hover { background: var(--accent-hover); }
  button.primary:disabled { opacity: 0.6; cursor: wait; }
  button.secondary { background: #fff; color: var(--text); border: 1px solid var(--border); border-radius: 7px;
                     padding: 7px 13px; font-size: 0.88rem; cursor: pointer; }
  button.secondary:hover { background: #f2f5f9; }
  .hint { color: var(--muted); font-size: 0.85rem; margin-top: 6px; }
  .status-banner { padding: 10px 14px; border-radius: 7px; margin-bottom: 14px; font-size: 0.92rem; display: none; }
  .status-banner.info { background: #e8f1fb; color: #123c69; display: block; }
  .status-banner.error { background: var(--e-bg); color: var(--e-fg); display: block; }
  .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 14px; }
  .stat { background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
  .stat .num { font-size: 1.35rem; font-weight: 700; }
  .stat .lbl { font-size: 0.8rem; color: var(--muted); }
  .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #edf1f6; vertical-align: top; }
  th { background: #f3f6fa; font-weight: 600; position: sticky; top: 0; white-space: nowrap; }
  td.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; max-width: 260px; word-break: break-all; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 600; font-size: 0.8rem; white-space: nowrap; }
  .scale-A { background: var(--a-bg); color: var(--a-fg); }
  .scale-B { background: var(--b-bg); color: var(--b-fg); }
  .scale-C { background: var(--c-bg); color: var(--c-fg); }
  .scale-D { background: var(--d-bg); color: var(--d-fg); }
  .scale-E { background: var(--e-bg); color: var(--e-fg); }
  .rel-yes { background: #e6f4ea; color: #1b5e20; }
  .rel-no { background: var(--warn-bg); color: var(--warn-fg); }
  .warn-cell { color: var(--warn-fg); background: #fffdf2; font-size: 0.82rem; }
  .actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; margin-bottom: 12px; }
  details summary { cursor: pointer; font-weight: 600; }
  details ul { margin: 10px 0 0; padding-left: 20px; font-size: 0.88rem; color: #334155; }
  details li { margin-bottom: 6px; }
  .hidden { display: none; }
</style>
</head>
<body>
<header>
  <h1>chemperium-biodeg</h1>
  <p>OECD 301D closed-bottle ready biodegradability predictor &middot; runs locally, no internet needed once models are cached</p>
</header>
<main>
  <div id="banner" class="status-banner"></div>

  <div class="card">
    <div class="tabs">
      <button type="button" class="tab active" id="tab-paste" onclick="setMode('paste')">Paste SMILES</button>
      <button type="button" class="tab" id="tab-file" onclick="setMode('file')">Upload Spreadsheet / SDF</button>
    </div>

    <div id="pane-paste">
      <textarea id="smiles-input" placeholder="Enter one SMILES per line (optionally followed by a space, tab, or comma and a compound name):&#10;CCO  ethanol&#10;Clc1ccc(Cl)cc1  1,4-dichlorobenzene"></textarea>
      <div class="hint">Tip: in ChemDraw, select a structure and choose <b>Edit &rarr; Copy As &rarr; SMILES</b>.</div>
    </div>

    <div id="pane-file" class="hidden">
      <div class="dropzone" id="dropzone" onclick="document.getElementById('file-input').click()">
        <div id="file-label"><b>Click to choose a file</b> or drag and drop here</div>
        <div class="hint">Supports .xlsx, .csv (comma or European semicolon), .tsv, .sdf, .smi, and .txt</div>
      </div>
      <input type="file" id="file-input" class="hidden" accept=".csv,.tsv,.xlsx,.xls,.sdf,.smi,.txt">
      <div class="controls">
        <label>SMILES column (optional):
          <input type="text" id="smiles-col" placeholder="auto-detect" style="padding:5px 8px;border:1px solid var(--border);border-radius:6px;">
        </label>
      </div>
    </div>

    <div class="controls">
      <button type="button" class="primary" id="run-btn" onclick="runPredict()">Predict Biodegradability</button>
      <button type="button" class="secondary" onclick="loadExamples()">Load example molecules</button>
      <label><input type="checkbox" id="opt-desalt"> Strip salts / counterions (keep largest fragment)</label>
      <label><input type="checkbox" id="opt-full" onchange="renderResults()"> Show full diagnostic columns</label>
    </div>
  </div>

  <div id="results-card" class="card hidden">
    <div class="actions">
      <div style="font-weight:600;font-size:1.05rem;">Results</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button type="button" class="secondary" onclick="downloadFile('csv')">Download CSV</button>
        <button type="button" class="secondary" id="xlsx-btn" onclick="downloadFile('xlsx')">Download Excel (.xlsx)</button>
      </div>
    </div>
    <div id="summary-grid" class="summary-grid"></div>
    <div class="table-wrap"><table id="results-table"></table></div>
  </div>

  <div class="card">
    <details>
      <summary>Read before using the numbers (key caveats &amp; five-step scale)</summary>
      <ul id="caveats-list"></ul>
    </details>
  </div>
</main>
<script>
let mode = "paste";
let uploadedFile = null;
let lastResponse = null;
let hasOpenpyxl = false;

function setMode(m) {
  mode = m;
  document.getElementById("tab-paste").classList.toggle("active", m === "paste");
  document.getElementById("tab-file").classList.toggle("active", m === "file");
  document.getElementById("pane-paste").classList.toggle("hidden", m !== "paste");
  document.getElementById("pane-file").classList.toggle("hidden", m !== "file");
}

function showBanner(msg, kind) {
  const b = document.getElementById("banner");
  if (!msg) { b.className = "status-banner"; b.textContent = ""; return; }
  b.className = "status-banner " + kind;
  b.textContent = msg;
}

function loadExamples() {
  setMode("paste");
  document.getElementById("smiles-input").value = [
    "CCO\tethanol",
    "Clc1ccc(Cl)cc1\t1,4-dichlorobenzene",
    "CC(C)(C)c1ccc(O)cc1\t4-tert-butylphenol",
    "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]\tsodium dodecyl sulfate (salt)",
    "64-17-5\texample CAS mistake"
  ].join("\\n");
  showBanner("Loaded 5 example entries (including a salt and a CAS number to demonstrate warnings).", "info");
}

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) selectFile(fileInput.files[0]);
});
dropzone.addEventListener("dragover", e => { e.preventDefault(); dropzone.classList.add("drag"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
dropzone.addEventListener("drop", e => {
  e.preventDefault(); dropzone.classList.remove("drag");
  if (e.dataTransfer.files.length) selectFile(e.dataTransfer.files[0]);
});

function selectFile(f) {
  const reader = new FileReader();
  reader.onload = () => {
    const b64 = reader.result.split(",")[1] || "";
    uploadedFile = { name: f.name, content_b64: b64 };
    document.getElementById("file-label").innerHTML = "Selected: <b>" + escapeHtml(f.name) + "</b> (" + Math.round(f.size / 1024) + " KB)";
  };
  reader.readAsDataURL(f);
}

function escapeHtml(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

async function runPredict() {
  const btn = document.getElementById("run-btn");
  const desalt = document.getElementById("opt-desalt").checked;
  let payload = { desalt };
  if (mode === "paste") {
    const text = document.getElementById("smiles-input").value.trim();
    if (!text) { showBanner("Please paste at least one SMILES string first (or click 'Load example molecules').", "error"); return; }
    payload.text = text;
  } else {
    if (!uploadedFile) { showBanner("Please choose a file to upload first.", "error"); return; }
    payload.filename = uploadedFile.name;
    payload.file_b64 = uploadedFile.content_b64;
    const col = document.getElementById("smiles-col").value.trim();
    if (col) payload.smiles_column = col;
  }
  btn.disabled = true;
  showBanner("Scoring molecules... (the very first run loads the models and may take ~10-60 s)", "info");
  try {
    const res = await fetch("/api/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) {
      showBanner(data.error || "Scoring failed.", "error");
      return;
    }
    lastResponse = data;
    showBanner("", "");
    renderResults();
  } catch (err) {
    showBanner("Could not reach the local server: " + err.message, "error");
  } finally {
    btn.disabled = false;
  }
}

function renderResults() {
  if (!lastResponse) return;
  document.getElementById("results-card").classList.remove("hidden");
  const full = document.getElementById("opt-full").checked;
  const rows = full ? lastResponse.full_rows : lastResponse.safe_rows;
  const cols = full ? lastResponse.full_columns : lastResponse.safe_columns;
  const s = lastResponse.summary;
  document.getElementById("summary-grid").innerHTML = [
    ["Scored", s.ok + " / " + s.total],
    ["Likely RB (A-B)", s.rb_count],
    ["Borderline / NRB (C-E)", s.nrb_count],
    ["Reliable", s.reliable_count],
    ["With warnings", s.warn_count]
  ].map(([l, v]) => `<div class="stat"><div class="num">${v}</div><div class="lbl">${l}</div></div>`).join("");

  const thead = "<thead><tr>" + cols.map(c => "<th>" + escapeHtml(c) + "</th>").join("") + "</tr></thead>";
  const tbody = "<tbody>" + rows.map(r => "<tr>" + cols.map(c => formatCell(c, r[c], r)).join("") + "</tr>").join("") + "</tbody>";
  document.getElementById("results-table").innerHTML = thead + tbody;
}

function formatCell(col, val, row) {
  if (val === null || val === undefined || val === "") {
    if (col === "deg" && (row.scale === "A" || row.scale === "B")) {
      return "<td style='color:#64748b'>&mdash; (RB)</td>";
    }
    return "<td style='color:#94a3b8'>&mdash;</td>";
  }
  if (col === "scale") {
    return `<td><span class="badge scale-${escapeHtml(val)}">${escapeHtml(val)}</span></td>`;
  }
  if (col === "reliable") {
    return val ? `<td><span class="badge rel-yes">High</span></td>`
               : `<td><span class="badge rel-no">Check warnings</span></td>`;
  }
  if (col === "rb" || col === "deg_show" || col === "in_training_set" || col === "in_distillation_set") {
    return `<td>${val ? "Yes" : "No"}</td>`;
  }
  if (col === "deg" && typeof val === "number") {
    return `<td>${(val * 100).toFixed(1)}% (${val.toFixed(3)})</td>`;
  }
  if (typeof val === "number") {
    return `<td>${val.toFixed(3)}</td>`;
  }
  if (col === "warnings") {
    return `<td class="warn-cell">${escapeHtml(val)}</td>`;
  }
  if (col === "smiles" || col === "canonical_smiles") {
    return `<td class="mono">${escapeHtml(val)}</td>`;
  }
  return `<td>${escapeHtml(val)}</td>`;
}

async function downloadFile(fmt) {
  if (!lastResponse) return;
  if (fmt === "xlsx" && !hasOpenpyxl) {
    showBanner("Excel download needs openpyxl. Run: pip install \\"chemperium-biodeg[excel]\\" (or use Download CSV).", "error");
    return;
  }
  const full = document.getElementById("opt-full").checked;
  const res = await fetch("/api/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ format: fmt, full, token: lastResponse.token })
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    showBanner(err.error || "Export failed.", "error");
    return;
  }
  const blob = await res.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "biodeg_predictions." + fmt;
  a.click();
  URL.revokeObjectURL(a.href);
}

fetch("/api/health").then(r => r.json()).then(d => {
  hasOpenpyxl = !!d.has_openpyxl;
  if (!hasOpenpyxl) document.getElementById("xlsx-btn").title = "Install openpyxl to enable Excel export";
  document.getElementById("caveats-list").innerHTML = (d.caveats || [])
    .map(([t, body]) => `<li><b>${escapeHtml(t)}:</b> ${escapeHtml(body)}</li>`).join("");
}).catch(() => {});
</script>
</body>
</html>
"""


def _parse_pasted_lines(text: str) -> Tuple[List[str], Optional[pd.DataFrame]]:
    smiles: List[str] = []
    names: List[str] = []
    has_names = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "\t" in line:
            parts = line.split("\t", 1)
        elif "," in line and " " not in line.split(",", 1)[0]:
            parts = line.split(",", 1)
        else:
            parts = line.split(None, 1)
        smiles.append(parts[0].strip())
        if len(parts) > 1 and parts[1].strip():
            has_names = True
            names.append(parts[1].strip())
        else:
            names.append("")
    extra = pd.DataFrame({"name": names}) if has_names else None
    return smiles, extra


def _df_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        clean: Dict[str, Any] = {}
        for k, v in row.items():
            if v is None or v is pd.NA or (isinstance(v, float) and pd.isna(v)):
                clean[str(k)] = None
            elif hasattr(v, "item"):
                clean[str(k)] = v.item()
            else:
                clean[str(k)] = v
        records.append(clean)
    return records


def _has_openpyxl() -> bool:
    try:
        import openpyxl  # noqa: F401
        return True
    except ImportError:
        return False


class _UIState:
    def __init__(self, model_dir: Optional[PathLike] = None, predictor: Optional[BiodegPredictor] = None) -> None:
        self.model_dir = model_dir
        self._predictor = predictor
        self._lock = threading.Lock()
        self._last_results: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}
        self._counter = 0

    def get_predictor(self) -> BiodegPredictor:
        with self._lock:
            if self._predictor is None:
                self._predictor = BiodegPredictor(self.model_dir)
            return self._predictor

    def score_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        desalt = bool(payload.get("desalt", False))
        if payload.get("file_b64"):
            filename = Path(str(payload.get("filename") or "upload.csv")).name
            raw_bytes = base64.b64decode(payload["file_b64"])
            with tempfile.TemporaryDirectory() as tmp:
                fpath = Path(tmp) / filename
                fpath.write_bytes(raw_bytes)
                smiles, extra = read_smiles_file(fpath, smiles_column=payload.get("smiles_column") or None)
        else:
            text = str(payload.get("text") or "")
            smiles, extra = _parse_pasted_lines(text)

        if not smiles:
            raise UserInputError("No molecules found in the input.")

        predictor = self.get_predictor()
        with self._lock:
            full_df = predictor.score(smiles, desalt=desalt)
        safe_df = safe_view(full_df)
        if extra is not None:
            full_out = merge_extra_columns(full_df, extra)
            safe_out = merge_extra_columns(safe_df, extra)
        else:
            full_out, safe_out = full_df, safe_df

        with self._lock:
            self._counter += 1
            token = str(self._counter)
            # Keep only the latest few results in memory
            if len(self._last_results) >= 5:
                oldest = next(iter(self._last_results))
                del self._last_results[oldest]
            self._last_results[token] = (safe_out, full_out)

        ok = int((full_df["status"] == "ok").sum())
        rb_count = int(full_df["scale"].isin(["A", "B"]).sum())
        nrb_count = int(full_df["scale"].isin(["C", "D", "E"]).sum())
        rel_count = int(full_df["reliable"].eq(True).sum())
        warn_count = int((full_df["warnings"].fillna("") != "").sum())

        return {
            "token": token,
            "safe_columns": list(safe_out.columns),
            "safe_rows": _df_to_records(safe_out),
            "full_columns": list(full_out.columns),
            "full_rows": _df_to_records(full_out),
            "summary": {
                "total": len(full_df),
                "ok": ok,
                "rb_count": rb_count,
                "nrb_count": nrb_count,
                "reliable_count": rel_count,
                "warn_count": warn_count,
            },
        }

    def export_bytes(self, token: str, fmt: str, full: bool) -> Tuple[bytes, str]:
        with self._lock:
            pair = self._last_results.get(token)
        if pair is None:
            raise UserInputError("No results available to download; please run a prediction first.")
        df = pair[1] if full else pair[0]
        if fmt == "xlsx":
            with tempfile.TemporaryDirectory() as tmp:
                out_path = Path(tmp) / "biodeg_predictions.xlsx"
                write_results(
                    df,
                    out_path,
                    full=full,
                    version=__version__,
                    release=registry().get("release", ""),
                )
                return out_path.read_bytes(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return buf.getvalue().encode("utf-8"), "text/csv; charset=utf-8"


def make_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    model_dir: Optional[PathLike] = None,
    predictor: Optional[BiodegPredictor] = None,
) -> ThreadingHTTPServer:
    """Create the local HTTP server (exposed for testing and embedding)."""
    state = _UIState(model_dir=model_dir, predictor=predictor)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, data: Dict[str, Any]) -> None:
            raw = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                raw = _HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/health":
                self._send_json(HTTPStatus.OK, {
                    "version": __version__,
                    "release": registry().get("release", ""),
                    "has_openpyxl": _has_openpyxl(),
                    "caveats": CAVEATS,
                })
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            # a page on another site cannot send JSON here without a preflight, which this server does not answer
            if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Content-Type must be application/json."})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > _MAX_BODY_BYTES:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Upload exceeds 25 MB limit."})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON request."})
                return

            try:
                if self.path == "/api/score":
                    self._send_json(HTTPStatus.OK, state.score_payload(body))
                elif self.path == "/api/export":
                    raw, content_type = state.export_bytes(
                        str(body.get("token") or ""),
                        str(body.get("format") or "csv"),
                        bool(body.get("full", False)),
                    )
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except (UserInputError, ModelFilesError) as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            except Exception as e:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Unexpected error: {e}"})

    try:
        return ThreadingHTTPServer((host, port), Handler)
    except OSError:
        if port == 0:
            raise
        # Fall back to an ephemeral port if the default port is already in use
        return ThreadingHTTPServer((host, 0), Handler)


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    model_dir: Optional[PathLike] = None,
    open_browser: bool = True,
) -> None:
    """Start the local browser UI and block until Ctrl-C."""
    server = make_server(host, port, model_dir=model_dir)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"chemperium-biodeg UI running at {url} (press Ctrl+C to stop)", file=sys.stderr, flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping chemperium-biodeg UI.", file=sys.stderr)
    finally:
        server.server_close()
