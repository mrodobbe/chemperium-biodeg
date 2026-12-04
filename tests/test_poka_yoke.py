"""Tests for mistake-proof (poka-yoke) input handling, warnings, CLI, Excel export, and local UI."""

from __future__ import annotations

import base64
import json
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chemperium_biodeg import chem, cli, io as bio_io, safe_view, ui


def test_diagnose_invalid_gives_actionable_reasons():
    assert "empty" in chem.diagnose_invalid("")
    assert "empty" in chem.diagnose_invalid("   ")
    assert "empty" in chem.diagnose_invalid(None)
    assert "empty" in chem.diagnose_invalid(float("nan"))
    assert "CAS" in chem.diagnose_invalid("64-17-5")
    assert "InChI" in chem.diagnose_invalid("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3")
    assert "chemical name" in chem.diagnose_invalid("sodium dodecyl sulfate")
    assert "chemical name" in chem.diagnose_invalid("ethanol")
    assert "invalid SMILES" in chem.diagnose_invalid("C1CC")


def test_multi_fragment_and_largest_fragment():
    mol_salt, status, _ = chem.parse("CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]")
    assert status == chem.OK
    assert chem.is_multi_fragment(mol_salt)

    mol_single, _, _ = chem.parse("CCO")
    assert not chem.is_multi_fragment(mol_single)

    stripped_smi, changed = chem.largest_fragment("CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]")
    assert changed is True
    assert "." not in stripped_smi and "Na" not in stripped_smi

    same, changed2 = chem.largest_fragment("CCO")
    assert changed2 is False and same == "CCO"


def test_safe_view_masks_deg_for_scale_a_and_b():
    df = pd.DataFrame({
        "smiles": ["CCO", "CC(=O)O", "c1ccccc1", "Clc1ccc(Cl)cc1"],
        "scale": ["A", "B", "C", "E"],
        "scale_label": ["Very likely RB", "Likely RB", "Borderline", "Very likely NRB (persistent)"],
        "rb": pd.array([True, True, False, False], dtype="boolean"),
        "deg": [0.85, 0.62, 0.41, 0.03],
        "deg_show": pd.array([False, False, True, True], dtype="boolean"),
        "reliable": pd.array([True, False, True, True], dtype="boolean"),
        "warnings": ["", "near decision boundary", "", ""],
        "status": ["ok", "ok", "ok", "ok"],
        "p_raw": [0.95, 0.70, 0.40, 0.05],
    })
    out = safe_view(df)
    assert list(out.columns) == ["smiles", "scale", "scale_label", "rb", "deg", "reliable", "warnings", "status"]
    assert pd.isna(out.at[0, "deg"]) and pd.isna(out.at[1, "deg"])
    assert out.at[2, "deg"] == pytest.approx(0.41)
    assert out.at[3, "deg"] == pytest.approx(0.03)
    # Original DataFrame must remain unmutated
    assert df.at[0, "deg"] == pytest.approx(0.85)


def test_read_smiles_file_supports_semicolon_csv_tsv_smi_sdf_and_blanks(tmp_path):
    # European semicolon CSV with blank SMILES cell
    semi = tmp_path / "eu.csv"
    semi.write_text("Name;SMILES;Note\nEthanol;CCO;ok\nMissing;;blank\n", encoding="utf-8")
    smiles, extra = bio_io.read_smiles_file(semi)
    assert smiles == ["CCO", ""]
    assert list(extra.columns) == ["Name", "Note"]

    # TSV with case-insensitive column name
    tsv = tmp_path / "compounds.tsv"
    tsv.write_text("id\tIsoSMILES\n1\tCCO\n", encoding="utf-8")
    smiles_t, extra_t = bio_io.read_smiles_file(tsv)
    assert smiles_t == ["CCO"] and list(extra_t.columns) == ["id"]

    # .smi file with header and names
    smi = tmp_path / "list.smi"
    smi.write_text("smiles name\nCCO ethanol\nClc1ccc(Cl)cc1 dcb\n", encoding="utf-8")
    smiles_s, extra_s = bio_io.read_smiles_file(smi)
    assert smiles_s == ["CCO", "Clc1ccc(Cl)cc1"]
    assert list(extra_s["name"]) == ["ethanol", "dcb"]

    # .sdf file
    from rdkit import Chem
    sdf = tmp_path / "mols.sdf"
    w = Chem.SDWriter(str(sdf))
    m = Chem.MolFromSmiles("CCO")
    m.SetProp("_Name", "ethanol")
    w.write(m)
    w.close()
    smiles_sdf, extra_sdf = bio_io.read_smiles_file(sdf)
    assert smiles_sdf == ["CCO"]
    assert extra_sdf.at[0, "sdf_name"] == "ethanol"


def test_read_smiles_file_missing_column_lists_available_columns(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("Compound,Formula\nEthanol,C2H6O\n", encoding="utf-8")
    with pytest.raises(bio_io.UserInputError, match="Compound"):
        bio_io.read_smiles_file(p)


def test_merge_extra_columns_renames_collisions():
    out = pd.DataFrame({"smiles": ["CCO"], "status": ["ok"]})
    extra = pd.DataFrame({"status": ["lab_ok"], "name": ["ethanol"]})
    merged = bio_io.merge_extra_columns(out, extra)
    assert list(merged.columns) == ["smiles", "status", "input_status", "name"]
    assert merged.at[0, "input_status"] == "lab_ok"


def test_write_excel_includes_caveats_sheet(tmp_path):
    pytest.importorskip("openpyxl")
    import openpyxl

    df = pd.DataFrame({
        "smiles": ["CCO", "Clc1ccc(Cl)cc1"],
        "scale": ["A", "E"],
        "scale_label": ["Very likely RB", "Very likely NRB (persistent)"],
        "rb": pd.array([True, False], dtype="boolean"),
        "deg": [np.nan, 0.04],
        "reliable": pd.array([True, True], dtype="boolean"),
        "warnings": ["", "in training set"],
        "status": ["ok", "ok"],
    })
    out_path = tmp_path / "results.xlsx"
    bio_io.write_results(df, out_path, full=False, version="0.1.0", release="2026-11")
    wb = openpyxl.load_workbook(out_path)
    assert wb.sheetnames == ["Predictions", "Model Info & Caveats"]
    ws = wb["Predictions"]
    assert ws["A1"].value == "smiles"
    assert ws["E2"].value is None  # masked deg
    assert ws["E3"].value == pytest.approx(0.04)


def test_cli_clean_errors_and_overwrite_guard(tmp_path, capsys):
    # Missing input file -> clean error, exit code 2
    rc = cli.main(["score", str(tmp_path / "missing.csv")])
    assert rc == 2
    assert "not found" in capsys.readouterr().err

    # Overwriting input file is refused
    inp = tmp_path / "in.csv"
    inp.write_text("smiles\nCCO\n", encoding="utf-8")
    rc2 = cli.main(["score", str(inp), "-o", str(inp)])
    assert rc2 == 2
    assert "same as the input file" in capsys.readouterr().err

    # --version works
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0


class _StubPredictor:
    def score(self, smiles, *, desalt=False):
        rows = []
        for s in smiles:
            if s == "CCO":
                rows.append({
                    "smiles": s, "canonical_smiles": "CCO", "status": "ok",
                    "p_raw": 0.95, "sigma": 0.02, "rb": True, "p_cal": 0.85,
                    "s_nn": 0.9, "margin": 0.45, "reliable": True,
                    "deg": 0.80, "deg_sigma": 0.05, "deg_show": False,
                    "scale": "A", "scale_label": "Very likely RB",
                    "in_training_set": False, "in_distillation_set": False,
                    "warnings": "",
                })
            else:
                rows.append({
                    "smiles": s, "canonical_smiles": None, "status": "invalid_smiles",
                    "p_raw": np.nan, "sigma": np.nan, "rb": pd.NA, "p_cal": np.nan,
                    "s_nn": np.nan, "margin": np.nan, "reliable": pd.NA,
                    "deg": np.nan, "deg_sigma": np.nan, "deg_show": pd.NA,
                    "scale": None, "scale_label": None,
                    "in_training_set": pd.NA, "in_distillation_set": pd.NA,
                    "warnings": chem.diagnose_invalid(s),
                })
        return pd.DataFrame(rows)


def test_local_ui_server_endpoints():
    server = ui.make_server("127.0.0.1", 0, predictor=_StubPredictor())
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200
            assert b"chemperium-biodeg" in r.read()

        with urllib.request.urlopen(f"{base}/api/health") as r:
            health = json.loads(r.read().decode("utf-8"))
            assert "caveats" in health and len(health["caveats"]) >= 5

        # Paste mode
        req = urllib.request.Request(
            f"{base}/api/score",
            data=json.dumps({"text": "CCO\tethanol\n64-17-5\tcas_test"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            res = json.loads(r.read().decode("utf-8"))
        assert res["summary"]["total"] == 2
        assert res["summary"]["ok"] == 1
        assert res["safe_rows"][0]["deg"] is None  # masked for scale A
        assert "CAS" in res["safe_rows"][1]["warnings"]

        # File upload mode (base64 semicolon CSV)
        csv_b64 = base64.b64encode(b"Name;SMILES\nEthanol;CCO\n").decode("ascii")
        req2 = urllib.request.Request(
            f"{base}/api/score",
            data=json.dumps({"filename": "eu.csv", "file_b64": csv_b64}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req2) as r:
            res2 = json.loads(r.read().decode("utf-8"))
        assert res2["safe_rows"][0]["Name"] == "Ethanol"

        # Export CSV
        req3 = urllib.request.Request(
            f"{base}/api/export",
            data=json.dumps({"token": res2["token"], "format": "csv", "full": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req3) as r:
            csv_text = r.read().decode("utf-8")
        assert "Ethanol" in csv_text and "Very likely RB" in csv_text
    finally:
        server.shutdown()
        server.server_close()
