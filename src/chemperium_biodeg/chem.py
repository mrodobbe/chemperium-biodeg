"""Molecule handling: parsing status, canonical SMILES and nearest-neighbour similarity."""

from __future__ import annotations

from importlib import resources
import re
from typing import Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

BOND_LIMIT = 120  # chemperium's graph models skip molecules with >= 120 bonds after AddHs
OK, INVALID, SKIPPED, FAILED = "ok", "invalid_smiles", "skipped_bond_limit", "failed_featurization"

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_CAS_RE = re.compile(r"^\d{2,7}-\d{2}-\d$")
_NAME_WORD_RE = re.compile(r"^[A-Za-z]{4,}$")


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


def is_multi_fragment(mol: Chem.Mol) -> bool:
    """Return True when the molecule contains disconnected fragments (e.g. a salt or mixture)."""
    return len(Chem.GetMolFrags(mol)) > 1


def largest_fragment(smiles: str) -> Tuple[str, bool]:
    """Keep the largest fragment of a multi-fragment SMILES (by heavy atoms, then total atoms).

    Returns ``(smiles_out, stripped)``. Invalid or single-fragment inputs are returned unchanged.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return smiles, False
    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromSmiles(smiles)
    finally:
        RDLogger.EnableLog("rdApp.*")
    if mol is None:
        return smiles, False
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) <= 1:
        return smiles, False
    best = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), m.GetNumAtoms(), canonical(m)))
    return canonical(best), True


def diagnose_invalid(smiles: object) -> str:
    """Return a plain-English reason why an input could not be parsed as SMILES."""
    if smiles is None or (isinstance(smiles, float) and np.isnan(smiles)):
        return "empty SMILES"
    text = str(smiles).strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "n/a"}:
        return "empty SMILES"
    if _CAS_RE.match(text):
        return "looks like a CAS number, not a SMILES string"
    if text.startswith("InChI="):
        return "looks like an InChI string, not a SMILES string"
    if any(ch.isspace() for ch in text):
        return "looks like a chemical name or contains spaces, not a SMILES string"
    if _NAME_WORD_RE.match(text):
        return "looks like a chemical name, not a SMILES string"
    return "invalid SMILES (RDKit could not parse)"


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
