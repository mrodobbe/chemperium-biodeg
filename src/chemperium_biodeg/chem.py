"""Molecule handling: parsing status, canonical SMILES and nearest-neighbour similarity."""

from __future__ import annotations

from importlib import resources
from typing import Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

BOND_LIMIT = 120  # chemperium's graph models skip molecules with >= 120 bonds after AddHs
OK, INVALID, SKIPPED, FAILED = "ok", "invalid_smiles", "skipped_bond_limit", "failed_featurization"

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def parse(smiles: str) -> Tuple[Optional[Chem.Mol], str, int]:
    """Parse a SMILES the way chemperium's loader does; return ``(mol, status, bonds_after_AddHs)``."""
    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None
    finally:
        RDLogger.EnableLog("rdApp.*")
    if mol is None:
        return None, INVALID, 0
    n_bonds = Chem.AddHs(mol).GetNumBonds()
    return mol, (SKIPPED if n_bonds >= BOND_LIMIT else OK), n_bonds


def canonical(mol: Chem.Mol) -> str:
    """RDKit canonical isomeric SMILES."""
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def morgan(mol: Chem.Mol) -> DataStructs.ExplicitBitVect:
    """Morgan fingerprint, radius 2, 2048 bits (same bits as GetMorganFingerprintAsBitVect(m, 2, 2048))."""
    return _MORGAN.GetFingerprint(mol)


def canonical_set(smiles: Iterable[str]) -> Set[str]:
    """Canonical isomeric SMILES of every parseable SMILES."""
    RDLogger.DisableLog("rdApp.*")
    try:
        return {canonical(m) for m in (Chem.MolFromSmiles(s) for s in smiles) if m is not None}
    finally:
        RDLogger.EnableLog("rdApp.*")


def training_set() -> pd.DataFrame:
    """The 595 closed-bottle molecules the production models were fine-tuned on."""
    with resources.files("chemperium_biodeg").joinpath("data/training_set.csv").open("r", encoding="utf-8") as f:
        return pd.read_csv(f)


class Reference:
    """Training-set fingerprints and canonical SMILES, built once."""

    def __init__(self, train_smiles: Sequence[str]):
        mols = [Chem.MolFromSmiles(s) for s in train_smiles]
        if any(m is None for m in mols):
            raise ValueError("training set contains an unparsable SMILES")
        self.fps = [morgan(m) for m in mols]
        self.train_canonical: Set[str] = {canonical(m) for m in mols}

    def s_nn(self, mols: List[Chem.Mol]) -> np.ndarray:
        """Maximum Tanimoto similarity of each molecule to the training set."""
        return np.array([max(DataStructs.BulkTanimotoSimilarity(morgan(m), self.fps)) for m in mols], dtype=float)
