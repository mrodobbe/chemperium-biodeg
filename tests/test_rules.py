"""Tests that need no model weights: calibration, threshold, scale, parsing, fingerprints."""
import csv
import json
import math
from importlib import resources

import numpy as np
import pytest

from chemperium_biodeg import Scale, assign_scale, calibrate, chem

THRESHOLD = 0.6534343434343434


def _calibrator():
    # the classifier's calibrator.json is registered; its values are fixed by the paper
    return 0.9830753096614546, -1.2206985059842306


def test_registry_lists_calibrator_and_threshold():
    reg = json.loads(resources.files("chemperium_biodeg").joinpath("data/models.json").read_text())
    files = reg["classifier"]["files"]
    assert "calibrator.json" in files and "oof_threshold.json" in files
    assert reg["classifier"]["optional"] == ["distill_set_smiles.txt"]


def test_threshold_round_trip():
    coef, intercept = _calibrator()
    assert f"{calibrate(np.array([THRESHOLD]), coef, intercept)[0]:.4f}" == "0.3550"


def test_calibration_is_monotone_and_clipped():
    coef, intercept = _calibrator()
    p = np.array([0.0, 1e-9, 0.1, 0.5, 0.9, 1 - 1e-9, 1.0])
    out = calibrate(p, coef, intercept)
    assert np.all(np.diff(out) >= 0)
    assert out[0] == out[1] and out[-1] == out[-2]


def _oof(data):
    with open(data / "classifier_oof_predictions.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return np.array([float(r["y_true"]) for r in rows]), np.array([float(r["y_prob"]) for r in rows])


def test_oof_threshold_rederived(data):
    y, p = _oof(data)
    assert len(y) == 595

    def mcc(t):
        pred = p >= t
        tp = float(np.sum(pred & (y == 1))); tn = float(np.sum(~pred & (y == 0)))
        fp = float(np.sum(pred & (y == 0))); fn = float(np.sum(~pred & (y == 1)))
        den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return (tp * tn - fp * fn) / den if den else 0.0

    grid = np.linspace(0.01, 0.99, 100)
    best = grid[int(np.argmax([mcc(t) for t in grid]))]
    assert best == THRESHOLD


def test_platt_refit(data):
    """Newton-Raphson ML fit on logit(p), as in the calibrator's fitting script."""
    y, p = _oof(data)
    x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    a, b = 1.0, 0.0
    for _ in range(100):
        q = 1 / (1 + np.exp(-(a * x + b)))
        r, w = q - y, q * (1 - q)
        g0, g1 = np.sum(r * x), np.sum(r)
        h00, h01, h11 = np.sum(w * x * x), np.sum(w * x), np.sum(w)
        det = h00 * h11 - h01 * h01
        da, db = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
        a, b = a - da, b - db
        if abs(da) + abs(db) < 1e-10:
            break
    coef, intercept = _calibrator()
    assert abs(a - coef) <= 1e-4 and abs(b - intercept) <= 1e-4


@pytest.mark.parametrize("p_cal, deg, expected", [
    (0.70, 0.0, "A"), (0.6999, 0.9, "B"), (0.355, 0.0, "B"), (0.3549, 0.35, "C"),
    (0.3549, 0.3499, "D"), (0.0, 0.10, "D"), (0.0, 0.0999, "E"), (0.2, 0.0, "E"),
    (float("nan"), 0.5, None), (0.2, float("nan"), None),
])
def test_scale_boundaries(p_cal, deg, expected):
    assert assign_scale(np.array([p_cal]), np.array([deg]), Scale())[0] == expected


def test_parse_status(data):
    with open(data / "over_bond_limit.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    for r in rows:
        mol, status, n_bonds = chem.parse(r["isosmiles"])
        assert status == chem.SKIPPED, r["family"]
        assert n_bonds == int(r["bonds_after_AddHs"]), r["family"]
    assert chem.parse("not a smiles")[1] == chem.INVALID
    assert chem.parse("")[1] == chem.INVALID
    assert chem.parse("CCO")[1] == chem.OK


def test_morgan_matches_legacy_api():
    from rdkit import Chem
    try:
        from rdkit.Chem import AllChem
        legacy = AllChem.GetMorganFingerprintAsBitVect
    except AttributeError:
        pytest.skip("legacy Morgan API not available in this RDKit")
    for s in chem.training_set()["isosmiles"]:
        m = Chem.MolFromSmiles(s)
        assert chem.morgan(m) == legacy(m, 2, nBits=2048), s
