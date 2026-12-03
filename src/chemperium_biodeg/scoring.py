"""SMILES in, the paper's predictions out."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from . import chem
from .models import PathLike, cache_dir, registry, resolve_model_dir, verify

logger = logging.getLogger(__name__)

EPS = 1e-6

#: Label of each step of the five-step scale.
SCALE_LABELS = {
    "A": "Very likely RB",
    "B": "Likely RB",
    "C": "Borderline",
    "D": "Partly degradable",
    "E": "Very likely NRB (persistent)",
}


@dataclass(frozen=True)
class Gate:
    """Reliability gate for the classifier. All three conditions must hold.

    The defaults are the paper's cut-offs. They were tuned on an earlier model and have not been
    re-derived for the production model, so treat them as configurable.
    """

    max_sigma: float = 0.15
    min_snn: float = 0.50
    min_margin: float = 0.30  # |p_raw - 0.5|, symmetric margin on the raw probability


@dataclass(frozen=True)
class Scale:
    """Five-step scale. Lower bounds are inclusive."""

    a_min_pcal: float = 0.70
    b_min_pcal: float = 0.355
    c_min_deg: float = 0.35
    d_min_deg: float = 0.10


def calibrate(p: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    """Platt calibration on the logit of the raw ensemble-mean probability."""
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    z = coef * np.log(p / (1 - p)) + intercept
    return 1.0 / (1.0 + np.exp(-z))


def assign_scale(p_cal: np.ndarray, deg: np.ndarray, scale: Scale = Scale()) -> np.ndarray:
    """Map calibrated P(RB) and predicted degradation (0-1) to the A-E scale; NaN in -> None out."""
    p_cal = np.asarray(p_cal, dtype=float)
    deg = np.asarray(deg, dtype=float)
    out = np.full(p_cal.shape, None, dtype=object)
    have = ~np.isnan(p_cal)
    out[have & (p_cal >= scale.a_min_pcal)] = "A"
    out[have & (p_cal >= scale.b_min_pcal) & (p_cal < scale.a_min_pcal)] = "B"
    low = have & (p_cal < scale.b_min_pcal) & ~np.isnan(deg)
    out[low & (deg >= scale.c_min_deg)] = "C"
    out[low & (deg >= scale.d_min_deg) & (deg < scale.c_min_deg)] = "D"
    out[low & (deg < scale.d_min_deg)] = "E"
    return out


def _check_activation(models: Sequence, expected: str, what: str) -> None:
    found = {getattr(m, "activation", None) for m in models}
    if found != {expected}:
        raise RuntimeError(
            f"{what}: loaded output activation {sorted(map(str, found))}, expected '{expected}'. "
            "chemperium>=1.0.6 is required to load these models on the probability scale."
        )


class BiodegPredictor:
    """Loads both production ensembles once and scores SMILES.

    Args:
        model_dir: Folder holding the two model folders. Default: ``$CHEMPERIUM_BIODEG_MODELS`` or the cache.
        verify_files: Check every model file against its registered SHA-256 before loading.
        gate: Reliability-gate cut-offs.
        scale: Five-step-scale boundaries.
        chunk_size: Number of unique molecules sent to the models at a time.
    """

    def __init__(
        self,
        model_dir: Optional[PathLike] = None,
        *,
        verify_files: bool = True,
        gate: Gate = Gate(),
        scale: Scale = Scale(),
        chunk_size: int = 5000,
    ) -> None:
        from chemperium.training.unified_predict import Predictor

        reg = registry()
        self.root = resolve_model_dir(model_dir)
        optional = verify(self.root) if verify_files else {}
        clf_dir = self.root / reg["classifier"]["folder"]
        reg_dir = self.root / reg["regressor"]["folder"]

        with open(clf_dir / "calibrator.json", encoding="utf-8") as f:
            cal = json.load(f)
        if cal.get("method") != "platt" or not str(cal.get("input", "")).startswith("logit"):
            raise RuntimeError(f"unexpected calibrator: {cal}")
        self.coef, self.intercept = float(cal["coef"]), float(cal["intercept"])
        with open(clf_dir / "oof_threshold.json", encoding="utf-8") as f:
            self.threshold = float(json.load(f)["optimal_threshold_oof"])

        self._clf = Predictor(str(clf_dir / "ensemble"))
        self._reg = Predictor(str(reg_dir / "ensemble"))
        _check_activation(self._clf._models, "sigmoid", "classifier")
        _check_activation(self._reg._models, "linear", "regressor")

        distill_path = clf_dir / "distill_set_smiles.txt"
        self._distill_path = distill_path if distill_path.exists() and optional.get(
            f"{reg['classifier']['folder']}/distill_set_smiles.txt", True) else None
        self._distill_sha = reg["classifier"]["files"].get("distill_set_smiles.txt", "")
        self._distill: Optional[set] = None
        self._ref = chem.Reference(chem.training_set()["isosmiles"].tolist())

        self.gate, self.scale, self.chunk_size = gate, scale, int(chunk_size)

    # ------------------------------------------------------------------

    def _distill_set(self) -> Optional[set]:
        """Canonical SMILES of the distillation set, cached on disk per RDKit version (built once)."""
        if self._distill is not None or self._distill_path is None:
            return self._distill
        from rdkit import rdBase

        cache = cache_dir() / f"distill_canonical_{self._distill_sha[:16]}_rdkit{rdBase.rdkitVersion}.txt"
        if cache.exists():
            with open(cache, encoding="utf-8") as f:
                self._distill = {line.rstrip("\n") for line in f}
            return self._distill
        with open(self._distill_path, encoding="utf-8") as f:
            self._distill = chem.canonical_set(line.strip() for line in f if line.strip())
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.writelines(f"{c}\n" for c in sorted(self._distill))
            tmp.replace(cache)
        except OSError as e:  # the cache is a convenience; scoring still works without it
            logger.warning("could not write %s: %s", cache, e)
        return self._distill

    def predict_raw(self, smiles: Sequence[str]) -> pd.DataFrame:
        """Ensemble outputs for parseable SMILES: p_raw, sigma, deg_mean (unclipped), deg_sigma.

        Indexed by the input SMILES string. Molecules the models drop are absent.
        """
        frames = []
        for i in range(0, len(smiles), self.chunk_size):
            chunk = list(smiles[i:i + self.chunk_size])
            c = self._clf.predict(chunk)["dataframe"]
            r = self._reg.predict(chunk)["dataframe"]
            c = c.set_index("smiles")
            r = r.set_index("smiles")
            pc = [col for col in c.columns if col.endswith("_prediction")][0]
            uc = [col for col in c.columns if col.endswith("_uncertainty")][0]
            pr = [col for col in r.columns if col.endswith("_prediction")][0]
            ur = [col for col in r.columns if col.endswith("_uncertainty")][0]
            frames.append(pd.DataFrame({
                "p_raw": c[pc].astype(float), "sigma": c[uc].astype(float),
                "deg_mean": r[pr].astype(float), "deg_sigma": r[ur].astype(float),
            }).dropna(subset=["p_raw", "deg_mean"]))
        if not frames:
            return pd.DataFrame(columns=["p_raw", "sigma", "deg_mean", "deg_sigma"])
        return pd.concat(frames)

    def score(self, smiles: Union[str, Iterable[str]]) -> pd.DataFrame:
        """Score SMILES. One output row per input, in input order; see the README for the columns."""
        if isinstance(smiles, str):
            smiles = [smiles]
        smiles = list(smiles)

        unique = list(dict.fromkeys(smiles))
        mols, status, size = {}, {}, {}
        for s in unique:
            mols[s], status[s], size[s] = chem.parse(s)
        # size-sorted batches need less padding in the graph models (about 2x faster; outputs equal to float32 noise)
        ok = sorted((s for s in unique if status[s] == chem.OK), key=lambda s: size[s])
        raw = self.predict_raw(ok) if ok else self.predict_raw([])
        for s in ok:
            if s not in raw.index:
                status[s] = chem.FAILED

        out = pd.DataFrame({"smiles": smiles})
        out["status"] = [status[s] for s in smiles]
        out["canonical_smiles"] = [chem.canonical(mols[s]) if mols[s] is not None else None for s in smiles]
        scored = out["status"] == chem.OK
        idx = out.loc[scored, "smiles"]

        nan = np.full(len(out), np.nan)
        for col in ("p_raw", "sigma", "deg_mean", "deg_sigma"):
            vals = nan.copy()
            vals[scored.to_numpy()] = raw.loc[idx, col].to_numpy(dtype=float)
            out[col] = vals

        out["rb"] = pd.array(np.where(scored, out["p_raw"] >= self.threshold, pd.NA), dtype="boolean")
        out["p_cal"] = np.where(scored, calibrate(out["p_raw"].fillna(0.5), self.coef, self.intercept), np.nan)

        snn = nan.copy()
        if scored.any():
            snn[scored.to_numpy()] = self._ref.s_nn([mols[s] for s in idx])
        out["s_nn"] = snn
        out["margin"] = (out["p_raw"] - 0.5).abs()
        g = self.gate
        reliable = (out["sigma"] <= g.max_sigma) & (out["s_nn"] >= g.min_snn) & (out["margin"] >= g.min_margin)
        out["reliable"] = pd.array(np.where(scored, reliable, pd.NA), dtype="boolean")

        out["deg"] = out["deg_mean"].clip(0.0, 1.0)
        out["scale"] = assign_scale(out["p_cal"].to_numpy(), out["deg"].to_numpy(), self.scale)
        out["scale_label"] = [SCALE_LABELS.get(x) if x else None for x in out["scale"]]
        out["deg_show"] = pd.array(np.where(scored, out["scale"].isin(["C", "D", "E"]), pd.NA), dtype="boolean")

        can = out["canonical_smiles"]
        out["in_training_set"] = pd.array(
            [c in self._ref.train_canonical if c is not None else pd.NA for c in can], dtype="boolean")
        distill = self._distill_set()
        if distill is None:
            out["in_distillation_set"] = pd.array([pd.NA] * len(out), dtype="boolean")
        else:
            out["in_distillation_set"] = pd.array(
                [c in distill if c is not None else pd.NA for c in can], dtype="boolean")

        cols = ["smiles", "canonical_smiles", "status", "p_raw", "sigma", "rb", "p_cal", "s_nn", "margin",
                "reliable", "deg", "deg_sigma", "deg_show", "scale", "scale_label", "in_training_set",
                "in_distillation_set"]
        return out[cols]


_default: Optional[BiodegPredictor] = None


def score(smiles: Union[str, Iterable[str]], model_dir: Optional[PathLike] = None) -> pd.DataFrame:
    """Score SMILES with a cached :class:`BiodegPredictor` (models are loaded on the first call)."""
    global _default
    if _default is None or (model_dir is not None and Path(model_dir).expanduser() != _default.root):
        _default = BiodegPredictor(model_dir)
    return _default.score(smiles)
