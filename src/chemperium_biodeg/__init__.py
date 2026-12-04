"""chemperium-biodeg: OECD 301D closed-bottle ready-biodegradability predictions from SMILES.

    >>> from chemperium_biodeg import score
    >>> score(["CCO", "c1ccccc1Cl"])[["smiles", "p_cal", "scale_label"]]
"""

__version__ = "0.1.0"

from .models import ModelFilesError, fetch, verify  # noqa: E402
from .scoring import SCALE_LABELS, BiodegPredictor, Gate, Scale, assign_scale, calibrate, safe_view, score  # noqa: E402

__all__ = [
    "__version__",
    "score",
    "safe_view",
    "BiodegPredictor",
    "Gate",
    "Scale",
    "SCALE_LABELS",
    "assign_scale",
    "calibrate",
    "fetch",
    "verify",
    "ModelFilesError",
]
