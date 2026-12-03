"""Tests that run the production models (skipped when the model files are not available)."""
import csv

import numpy as np
import pandas as pd
import pytest

from chemperium_biodeg import chem

pytestmark = pytest.mark.models
TOL = 1e-6


def test_groth50_parity(predictor, data):
    smiles = pd.read_csv(data / "groth_50.csv")["isosmiles"].tolist()
    raw = predictor.predict_raw(smiles)
    clf = pd.read_csv(data / "groth50_classifier_preds.csv", index_col=0).set_index("smiles")
    reg = pd.read_csv(data / "groth50_regressor_preds.csv", index_col=0).set_index("smiles")
    assert len(raw) == len(clf) == len(reg) == 50
    raw = raw.loc[clf.index]
    assert np.max(np.abs(raw["p_raw"] - clf.iloc[:, 0])) <= TOL
    assert np.max(np.abs(raw["sigma"] - clf.iloc[:, 1])) <= TOL
    raw = raw.loc[reg.index]
    assert np.max(np.abs(raw["deg_mean"] - reg.iloc[:, 0])) <= TOL
    assert np.max(np.abs(raw["deg_sigma"] - reg.iloc[:, 1])) <= TOL


def test_skipped_and_invalid_rows_are_kept(predictor, data):
    with open(data / "over_bond_limit.csv", newline="") as f:
        big = [r["isosmiles"] for r in csv.DictReader(f)]
    out = predictor.score(["CCO", "not a smiles"] + big + ["CCO"])
    assert len(out) == 2 + len(big) + 1
    assert list(out["status"]) == ["ok", chem.INVALID] + [chem.SKIPPED] * len(big) + ["ok"]
    bad = out[out["status"] != "ok"]
    assert bad["p_raw"].isna().all() and bad["scale"].isna().all() and bad["rb"].isna().all()
    assert out.loc[0, "p_raw"] == out.loc[len(out) - 1, "p_raw"]


def test_score_columns_are_consistent(predictor, data):
    smiles = pd.read_csv(data / "groth_50.csv")["isosmiles"].tolist()
    out = predictor.score(smiles)
    assert (out["status"] == "ok").all()
    assert out["rb"].tolist() == (out["p_raw"] >= predictor.threshold).tolist()
    assert ((out["deg"] >= 0) & (out["deg"] <= 1)).all()
    assert set(out["scale"]) <= set("ABCDE")
    assert out["deg_show"].tolist() == out["scale"].isin(["C", "D", "E"]).tolist()
    assert out["reliable"].tolist() == ((out["sigma"] <= 0.15) & (out["s_nn"] >= 0.5)
                                        & ((out["p_raw"] - 0.5).abs() >= 0.3)).tolist()
    assert not out["in_training_set"].any()  # Groth-50 was removed from the training set


def test_training_molecules_are_flagged(predictor):
    train = chem.training_set()["isosmiles"].head(20).tolist()
    out = predictor.score(train)
    ok = out["status"] == "ok"
    assert out.loc[ok, "in_training_set"].all()
    assert np.allclose(out.loc[ok, "s_nn"], 1.0)


def test_distillation_molecules_are_flagged(predictor):
    path = predictor.root / "paper_model_2026-11-02" / "distill_set_smiles.txt"
    if not path.exists():
        pytest.skip("distill_set_smiles.txt not present")
    with open(path, encoding="utf-8") as f:
        sample = [next(f).strip() for _ in range(5)]
    out = predictor.score(sample + ["CCO"])
    ok = out["status"] == "ok"
    assert out.loc[ok, "in_distillation_set"].iloc[:-1].all()
