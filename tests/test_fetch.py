"""Download and verification of the model files, on a small stand-in archive (no weights, no network)."""
import hashlib
import zipfile

import pytest

from chemperium_biodeg import models


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A registry and a matching zip archive with two tiny 'model' folders, and an empty cache."""
    reg = {"release": "test", "archive": {}}
    zpath = tmp_path / "models.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for key, folder in (("classifier", "clf"), ("regressor", "reg")):
            content = f"weights of the {key}".encode()
            z.writestr(f"{folder}/ensemble/model_0.safetensors", content)
            reg[key] = {"folder": folder, "optional": [],
                        "files": {"ensemble/model_0.safetensors": hashlib.sha256(content).hexdigest()}}
    reg["archive"] = {"url": zpath.as_uri(), "sha256": hashlib.sha256(zpath.read_bytes()).hexdigest(), "doi": None}
    cache = tmp_path / "cache"
    monkeypatch.setattr(models, "registry", lambda: reg)
    monkeypatch.setattr(models, "cache_dir", lambda: cache)
    monkeypatch.delenv(models.ENV_VAR, raising=False)
    monkeypatch.delenv(models.OFFLINE_VAR, raising=False)
    return reg, cache


def test_fetch_downloads_and_verifies(release, tmp_path):
    dest = tmp_path / "dest"
    assert models.fetch(dest) == dest
    assert (dest / "clf" / "ensemble" / "model_0.safetensors").read_bytes() == b"weights of the classifier"
    assert models.verify(dest) == {}


def test_models_are_downloaded_on_first_use(release, capsys):
    _, cache = release
    assert models.resolve_model_dir() == cache
    assert "downloading" in capsys.readouterr().err
    assert models.resolve_model_dir() == cache          # second call: already there
    assert capsys.readouterr().err == ""


def test_offline_does_not_download(release, monkeypatch):
    _, cache = release
    monkeypatch.setenv(models.OFFLINE_VAR, "1")
    with pytest.raises(models.ModelFilesError, match=models.OFFLINE_VAR):
        models.resolve_model_dir()
    assert not cache.exists()


def test_no_archive_registered(release):
    reg, _ = release
    reg["archive"]["url"] = None
    with pytest.raises(models.ModelFilesError, match="no public archive"):
        models.resolve_model_dir()


def test_explicit_folder_is_never_replaced_by_a_download(release, tmp_path):
    with pytest.raises(models.ModelFilesError, match="does not contain"):
        models.resolve_model_dir(tmp_path / "empty")


def test_failed_download_names_the_url_and_the_alternative(release, tmp_path):
    reg, _ = release
    reg["archive"]["url"] = (tmp_path / "not_published.zip").as_uri()
    with pytest.raises(models.ModelFilesError, match="Could not download") as err:
        models.fetch(tmp_path / "dest")
    assert "not_published.zip" in str(err.value) and models.ENV_VAR in str(err.value)


def test_altered_archive_is_rejected(release, tmp_path):
    reg, _ = release
    reg["archive"]["sha256"] = "0" * 64
    with pytest.raises(models.ModelFilesError, match="does not match"):
        models.fetch(tmp_path / "dest")


def test_altered_file_is_rejected(release, tmp_path):
    reg, _ = release
    reg["classifier"]["files"]["ensemble/model_0.safetensors"] = "0" * 64
    with pytest.raises(models.ModelFilesError, match="sha256 mismatch"):
        models.fetch(tmp_path / "dest")
