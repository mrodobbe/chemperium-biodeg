"""Mistake-proof file I/O and terminal formatting for experimental workflows."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import chem

SMILES_COLUMN_CANDIDATES = ("isosmiles", "smiles", "canonical_smiles", "smi", "structure_smiles")

CAVEATS = [
    ("p_cal depends on the population",
     "Fitted on the 595-molecule training set (19.5% RB). On a panel with a very different share of RB molecules "
     "p_cal is biased, though the ranking (AUC) is unaffected."),
    ("deg is only informative for NRB predictions (scale C, D, E)",
     "Typical cross-validation error is ~12 percentage points in the 5-50% range, and it cannot rank molecules above "
     "60%. In the default summary view, deg is blank for scale A and B molecules."),
    ("deg_sigma is a relative uncertainty, not +-1 sigma",
     "In cross-validation, |error| <= 2*sigma held for only 63% of predictions."),
    ("Reliability gate is a screening flag",
     "Defaults (sigma <= 0.15, s_nn >= 0.50, margin >= 0.30) were not re-derived for these models. Check the "
     "warnings column to see which condition triggered."),
    ("Salts and mixtures",
     "The models were trained on single-fragment molecules. Multi-fragment SMILES (containing '.') are flagged in "
     "the warnings column; use --desalt to keep the largest fragment."),
    ("Large molecules (>= 120 bonds with hydrogens) are skipped",
     "Assigned status 'skipped_bond_limit' with empty predictions."),
    ("Training-set molecules",
     "Rows flagged as in the training set were seen during fine-tuning and are not independent estimates."),
]


class UserInputError(ValueError):
    """Raised for actionable user-input or file-format problems."""


def _detect_csv_delimiter(path: Path) -> str:
    """Detect comma vs semicolon vs tab delimiter (handles European Excel semicolon CSVs)."""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        sample_lines = []
        for _ in range(10):
            line = f.readline()
            if not line:
                break
            if line.strip():
                sample_lines.append(line)
    if not sample_lines:
        return ","
    header = sample_lines[0]
    counts = {sep: header.count(sep) for sep in (",", ";", "\t")}
    if max(counts.values()) > 0:
        # Prefer the delimiter that appears most consistently in the header line
        best = max(counts, key=lambda k: (counts[k], k == ","))
        return best
    try:
        dialect = csv.Sniffer().sniff("".join(sample_lines), delimiters=",;\t")
        return dialect.delimiter
    except csv.Error:
        return ","


def _find_smiles_column(columns: List[str], requested: Optional[str], source_name: str) -> str:
    if requested:
        if requested in columns:
            return requested
        lower_map = {str(c).strip().lower(): c for c in columns}
        if requested.strip().lower() in lower_map:
            return lower_map[requested.strip().lower()]
        raise UserInputError(
            f"column '{requested}' not found in {source_name}. "
            f"Available columns: {list(columns)}"
        )
    lower_map = {str(c).strip().lower(): c for c in columns}
    for cand in SMILES_COLUMN_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    raise UserInputError(
        f"no SMILES column found in {source_name}. "
        f"Available columns: {list(columns)}. Pass --smiles-column <name>."
    )


def _clean_smiles_series(series: pd.Series) -> List[str]:
    out: List[str] = []
    for val in series.tolist():
        if val is None or (isinstance(val, float) and pd.isna(val)):
            out.append("")
        else:
            text = str(val).strip()
            out.append("" if text.lower() in {"nan", "none"} else text)
    return out


def _read_sdf(path: Path) -> Tuple[List[str], Optional[pd.DataFrame]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    try:
        supplier = Chem.SDMolSupplier(str(path))
        smiles: List[str] = []
        rows: List[Dict[str, str]] = []
        for idx, mol in enumerate(supplier, start=1):
            if mol is None:
                smiles.append("")
                rows.append({"sdf_name": f"record_{idx}"})
            else:
                smiles.append(chem.canonical(mol))
                props = {"sdf_name": mol.GetProp("_Name") if mol.HasProp("_Name") else f"record_{idx}"}
                for prop_name in mol.GetPropNames():
                    props[prop_name] = mol.GetProp(prop_name)
                rows.append(props)
    finally:
        RDLogger.EnableLog("rdApp.*")
    extra = pd.DataFrame(rows) if rows else None
    return smiles, extra


def _read_smi_or_txt(path: Path) -> Tuple[List[str], Optional[pd.DataFrame]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    non_empty = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    if not non_empty:
        return [], None
    # Detect optional header line like "smiles name" or "SMILES"
    first_tokens = non_empty[0].split(None, 1)
    if first_tokens[0].lower() in SMILES_COLUMN_CANDIDATES:
        non_empty = non_empty[1:]
    smiles: List[str] = []
    names: List[str] = []
    has_names = False
    for ln in non_empty:
        parts = ln.split(None, 1)
        smiles.append(parts[0])
        if len(parts) > 1:
            has_names = True
            names.append(parts[1].strip())
        else:
            names.append("")
    extra = pd.DataFrame({"name": names}) if has_names else None
    return smiles, extra


def read_smiles_file(path: Path, smiles_column: Optional[str] = None) -> Tuple[List[str], Optional[pd.DataFrame]]:
    """Read SMILES (and optional metadata columns) from CSV, TSV, Excel, SDF, SMI or TXT."""
    path = Path(path)
    if not path.exists():
        raise UserInputError(f"input file not found: {path}")
    if path.is_dir():
        raise UserInputError(f"expected a file, got a folder: {path}")

    suffix = path.suffix.lower()
    if suffix == ".sdf":
        return _read_sdf(path)
    if suffix in {".smi", ".txt"}:
        return _read_smi_or_txt(path)

    if suffix in {".xlsx", ".xls"}:
        try:
            df = pd.read_excel(path, dtype=object)
        except ImportError as e:
            raise UserInputError(
                'Reading Excel files requires openpyxl. Install it with: pip install "chemperium-biodeg[excel]"'
            ) from e
        except Exception as e:
            raise UserInputError(f"could not read Excel file {path}: {e}") from e
    elif suffix == ".tsv":
        try:
            df = pd.read_csv(path, sep="\t", dtype=object, encoding="utf-8-sig", keep_default_na=False)
        except Exception as e:
            raise UserInputError(f"could not read TSV file {path}: {e}") from e
    else:
        sep = _detect_csv_delimiter(path)
        try:
            df = pd.read_csv(path, sep=sep, dtype=object, encoding="utf-8-sig", keep_default_na=False)
        except Exception as e:
            raise UserInputError(f"could not read CSV file {path}: {e}") from e

    if len(df.columns) == 0:
        raise UserInputError(f"input file {path} has no columns")
    col = _find_smiles_column(list(df.columns), smiles_column, path.name)
    smiles = _clean_smiles_series(df[col])
    other_cols = [c for c in df.columns if c != col]
    extra = df[other_cols].reset_index(drop=True) if other_cols else None
    return smiles, extra


def merge_extra_columns(out: pd.DataFrame, extra: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Append input metadata columns to ``out`` without creating duplicate column names."""
    if extra is None or extra.empty:
        return out
    existing = set(out.columns)
    renamed = {}
    for col in extra.columns:
        name = str(col)
        if name in existing:
            candidate = f"input_{name}"
            i = 2
            while candidate in existing:
                candidate = f"input_{i}_{name}"
                i += 1
            renamed[col] = candidate
            existing.add(candidate)
        else:
            existing.add(name)
    extra_clean = extra.rename(columns=renamed).reset_index(drop=True)
    return pd.concat([out.reset_index(drop=True), extra_clean], axis=1)


def _write_excel(out: pd.DataFrame, path: Path, *, full: bool, version: str, release: str) -> None:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError as e:
        raise UserInputError(
            'Writing Excel (.xlsx) files requires openpyxl. Install it with: pip install "chemperium-biodeg[excel]" '
            "or choose a .csv output filename."
        ) from e

    wb = Workbook()
    ws = wb.active
    ws.title = "Predictions"

    header_font = Font(bold=True)
    header_fill = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")
    scale_fills = {
        "A": PatternFill(start_color="D8F3DC", end_color="D8F3DC", fill_type="solid"),
        "B": PatternFill(start_color="E9F7EF", end_color="E9F7EF", fill_type="solid"),
        "C": PatternFill(start_color="FFF3CD", end_color="FFF3CD", fill_type="solid"),
        "D": PatternFill(start_color="FFE5CC", end_color="FFE5CC", fill_type="solid"),
        "E": PatternFill(start_color="F8D7DA", end_color="F8D7DA", fill_type="solid"),
    }
    warn_fill = PatternFill(start_color="FFF8DC", end_color="FFF8DC", fill_type="solid")

    columns = list(out.columns)
    ws.append(columns)
    for col_idx in range(1, len(columns) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill

    scale_col = columns.index("scale") + 1 if "scale" in columns else None
    warn_col = columns.index("warnings") + 1 if "warnings" in columns else None

    for row_idx, row in enumerate(out.itertuples(index=False, name=None), start=2):
        excel_row = [None if pd.isna(v) else (bool(v) if isinstance(v, (bool, np.bool_)) else v) for v in row]
        ws.append(excel_row)
        if scale_col is not None:
            s_val = excel_row[scale_col - 1]
            if s_val in scale_fills:
                ws.cell(row=row_idx, column=scale_col).fill = scale_fills[s_val]
        if warn_col is not None and excel_row[warn_col - 1]:
            ws.cell(row=row_idx, column=warn_col).fill = warn_fill

    ws.freeze_panes = "A2"
    for col_idx, col_name in enumerate(columns, start=1):
        max_len = len(str(col_name))
        for row_idx in range(2, min(len(out) + 2, 202)):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 3, 10), 55)

    info = wb.create_sheet(title="Model Info & Caveats")
    info.append(["Field", "Value"])
    info.cell(row=1, column=1).font = header_font
    info.cell(row=1, column=2).font = header_font
    meta_rows = [
        ("Package", f"chemperium-biodeg {version}"),
        ("Model release", release or "unknown"),
        ("Generated (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")),
        ("Output mode", "full diagnostic columns" if full else "summary view (deg blank for scale A/B)"),
        ("Zenodo DOI", "https://doi.org/10.5281/zenodo.24740692"),
        ("", ""),
        ("Read before using the numbers", ""),
    ]
    for k, v in meta_rows:
        info.append([k, v])
    info.cell(row=len(meta_rows) + 1, column=1).font = header_font
    for title, text in CAVEATS:
        info.append([title, text])
    info.column_dimensions["A"].width = 42
    info.column_dimensions["B"].width = 95

    wb.save(path)


def write_results(
    out: pd.DataFrame,
    path: Path,
    *,
    full: bool = False,
    version: str = "",
    release: str = "",
) -> None:
    """Write scoring output to CSV or Excel (``.xlsx``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".xlsx":
        _write_excel(out, path, full=full, version=version, release=release)
    else:
        out.to_csv(path, index=False)


def _fmt_cell(col: str, val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)) or val is pd.NA:
        return "-"
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, float):
        return f"{val:.3f}"
    text = str(val)
    if col == "smiles" and len(text) > 34:
        return text[:31] + "..."
    return text


def format_terminal_table(df: pd.DataFrame) -> str:
    """Format a compact aligned text table for interactive terminal display."""
    cols = list(df.columns)
    rows = [[_fmt_cell(c, row[i]) for i, c in enumerate(cols)] for row in df.itertuples(index=False, name=None)]
    widths = [max([len(c)] + [len(r[i]) for r in rows]) for i, c in enumerate(cols)]
    header = "  ".join(c.ljust(widths[i]) for i, c in enumerate(cols))
    sep = "  ".join("-" * widths[i] for i in range(len(cols)))
    body = ["  ".join(r[i].ljust(widths[i]) for i in range(len(cols))) for r in rows]
    return "\n".join([header, sep, *body])


def format_run_summary(full_df: pd.DataFrame) -> str:
    """Return a concise, plain-English summary of a scoring run."""
    n = len(full_df)
    ok = int((full_df["status"] == chem.OK).sum()) if "status" in full_df else 0
    lines = [f"Scored {ok}/{n} molecules."]
    if ok < n:
        bad = full_df.loc[full_df["status"] != chem.OK, "status"].value_counts().to_dict()
        lines.append("  Not scored: " + ", ".join(f"{k}={v}" for k, v in bad.items()))
    if ok > 0 and "scale" in full_df:
        counts = full_df["scale"].value_counts().to_dict()
        parts = [f"{step}={counts[step]}" for step in ("A", "B", "C", "D", "E") if step in counts]
        if parts:
            lines.append("  Scale (A=very likely RB .. E=persistent): " + ", ".join(parts))
    if ok > 0 and "reliable" in full_df:
        rel = int(full_df["reliable"].eq(True).sum())
        flagged = ok - rel
        lines.append(f"  Reliability gate: {rel} passed, {flagged} flagged (check the 'warnings' column)")
    if "in_training_set" in full_df:
        in_train = int(full_df["in_training_set"].eq(True).sum())
        if in_train:
            lines.append(f"  Note: {in_train} molecule(s) are in the training set (not independent predictions).")
    if "warnings" in full_df:
        salts = int(full_df["warnings"].fillna("").str.contains("multi-fragment", regex=False).sum())
        if salts:
            lines.append(
                f"  Note: {salts} molecule(s) contain salts/mixtures ('.'). Re-run with --desalt to keep the largest fragment."
            )
    return "\n".join(lines)
