import os
from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"
LOCAL_MODELS = Path(__file__).parent.parent / "models"


def _model_dir():
    if os.environ.get("CHEMPERIUM_BIODEG_MODELS"):
        return Path(os.environ["CHEMPERIUM_BIODEG_MODELS"])
    if LOCAL_MODELS.is_dir():
        return LOCAL_MODELS
    return None


@pytest.fixture(scope="session")
def predictor():
    root = _model_dir()
    if root is None:
        pytest.skip("model files not available (set CHEMPERIUM_BIODEG_MODELS)")
    from chemperium_biodeg import BiodegPredictor

    return BiodegPredictor(root)


@pytest.fixture(scope="session")
def data():
    return DATA
