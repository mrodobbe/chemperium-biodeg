"""Locate, verify and download the production model files.

The weights are not part of the Python package. They are looked up, in this order:

1. the ``model_dir`` argument,
2. the ``CHEMPERIUM_BIODEG_MODELS`` environment variable,
3. the user cache directory, where :func:`fetch` puts the published archive.

If they are in none of these, the published archive is downloaded to the user cache, unless the
``CHEMPERIUM_BIODEG_OFFLINE`` environment variable is set.

Every file listed in ``data/models.json`` is checked against its SHA-256 before use.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from importlib import resources
from pathlib import Path
from typing import Dict, Optional, Union

ENV_VAR = "CHEMPERIUM_BIODEG_MODELS"
OFFLINE_VAR = "CHEMPERIUM_BIODEG_OFFLINE"
PathLike = Union[str, os.PathLike]


class ModelFilesError(RuntimeError):
    """Model files are missing, incomplete or do not match the registry."""


def registry() -> Dict:
    """The model registry shipped with the package (file names and SHA-256 hashes)."""
    with resources.files("chemperium_biodeg").joinpath("data/models.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def cache_dir() -> Path:
    """Per-user cache directory for downloaded models."""
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "chemperium-biodeg" / registry()["release"]


def resolve_model_dir(model_dir: Optional[PathLike] = None) -> Path:
    """Return the directory that holds both model folders, downloading them on first use.

    Raises :class:`ModelFilesError` with instructions when they cannot be found or downloaded.
    """
    reg = registry()

    def complete(root: Path) -> bool:
        return all((root / reg[k]["folder"] / "ensemble").is_dir() for k in ("classifier", "regressor"))

    for value, source in ((model_dir, "model_dir"), (os.environ.get(ENV_VAR), ENV_VAR)):
        if value:
            root = Path(value).expanduser()
            if complete(root):
                return root
            raise ModelFilesError(
                f"{source}={root} does not contain {reg['classifier']['folder']}/ and {reg['regressor']['folder']}/."
            )
    if complete(cache_dir()):
        return cache_dir()
    local = (f"point {ENV_VAR} (or model_dir=) at a folder that contains {reg['classifier']['folder']}/ and "
             f"{reg['regressor']['folder']}/")
    if not reg["archive"].get("url"):
        raise ModelFilesError(
            f"Model files not found, and this version of chemperium-biodeg has no public archive to download: {local}."
        )
    if os.environ.get(OFFLINE_VAR):
        raise ModelFilesError(
            f"Model files not found, and {OFFLINE_VAR} is set. Run `chemperium-biodeg fetch` on a machine with "
            f"internet access, or {local}."
        )
    print(f"chemperium-biodeg: downloading the model files (about 200 MB, once) to {cache_dir()}", file=sys.stderr)
    return fetch()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(model_dir: Optional[PathLike] = None) -> Dict[str, bool]:
    """Check every registered file against its SHA-256.

    Returns a mapping of optional files to whether they are present. Raises
    :class:`ModelFilesError` if a required file is missing or any file is altered.
    """
    root = resolve_model_dir(model_dir)
    reg = registry()
    present: Dict[str, bool] = {}
    problems = []
    for key in ("classifier", "regressor"):
        entry = reg[key]
        for rel, expected in entry["files"].items():
            path = root / entry["folder"] / rel
            if not path.exists():
                if rel in entry["optional"]:
                    present[f"{entry['folder']}/{rel}"] = False
                    continue
                problems.append(f"missing: {entry['folder']}/{rel}")
                continue
            if _sha256(path) != expected:
                problems.append(f"sha256 mismatch: {entry['folder']}/{rel}")
            elif rel in entry["optional"]:
                present[f"{entry['folder']}/{rel}"] = True
    if problems:
        raise ModelFilesError("Model files do not match the registry:\n  " + "\n  ".join(problems))
    return present


def _download_with_progress(url: str, dest_path: Path) -> None:
    """Download ``url`` to ``dest_path`` with lightweight progress output on stderr."""
    with urllib.request.urlopen(url, timeout=60) as r, open(dest_path, "wb") as f:
        total_hdr = r.headers.get("Content-Length") if r.headers else None
        total = int(total_hdr) if total_hdr and total_hdr.isdigit() else 0
        downloaded = 0
        is_tty = sys.stderr.isatty()
        last_pct = -1
        while True:
            chunk = r.read(1 << 18)  # 256 KB
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 / total)
                if is_tty and pct != last_pct:
                    print(
                        f"\rchemperium-biodeg: downloading {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct}%)",
                        end="",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_pct = pct
        if is_tty and last_pct >= 0:
            print(file=sys.stderr)


def build_distill_cache(model_dir: Optional[PathLike] = None) -> Optional[Path]:
    """Pre-build the RDKit-versioned canonical SMILES index for ``distill_set_smiles.txt``.

    Returns the cache file path, or ``None`` if ``distill_set_smiles.txt`` is absent.
    """
    reg = registry()
    root = resolve_model_dir(model_dir)
    clf = reg["classifier"]
    distill_path = root / clf["folder"] / "distill_set_smiles.txt"
    if not distill_path.exists():
        return None
    from rdkit import rdBase

    from . import chem

    sha = clf["files"].get("distill_set_smiles.txt", "")
    cache = cache_dir() / f"distill_canonical_{sha[:16]}_rdkit{rdBase.rdkitVersion}.txt"
    if cache.exists():
        return cache
    print(
        "chemperium-biodeg: indexing the distillation set (once per RDKit version, ~1 min)...",
        file=sys.stderr,
        flush=True,
    )
    with open(distill_path, encoding="utf-8") as f:
        canonical_smiles = chem.canonical_set(line.strip() for line in f if line.strip())
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(f"{c}\n" for c in sorted(canonical_smiles))
    tmp.replace(cache)
    return cache


def fetch(dest: Optional[PathLike] = None, url: Optional[str] = None, force: bool = False) -> Path:
    """Download and unpack the published model archive into ``dest`` (default: the cache dir)."""
    reg = registry()
    archive = reg["archive"]
    url = url or archive.get("url")
    if not url:
        raise ModelFilesError(
            "No public model archive is registered in this version of chemperium-biodeg yet. "
            f"Point {ENV_VAR} at a local copy of the model folders instead."
        )
    dest = Path(dest).expanduser() if dest else cache_dir()
    if not force:
        try:
            present = verify(dest)
            if present.get(f"{reg['classifier']['folder']}/distill_set_smiles.txt"):
                try:
                    build_distill_cache(dest)
                except OSError:
                    pass
            return dest
        except ModelFilesError:
            pass
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "models.zip"
        try:
            _download_with_progress(url, zpath)
        except (urllib.error.URLError, OSError) as e:
            raise ModelFilesError(
                f"Could not download the model files from {url}: {e}. Check the internet connection, or point "
                f"{ENV_VAR} at a local copy of the model folders."
            ) from e
        if archive.get("sha256") and _sha256(zpath) != archive["sha256"]:
            raise ModelFilesError(f"Downloaded archive does not match the registered sha256 ({url}).")
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                target = (dest / member).resolve()
                if not str(target).startswith(str(dest.resolve())):
                    raise ModelFilesError(f"Unsafe path in archive: {member}")
            z.extractall(dest)
    present = verify(dest)
    if present.get(f"{reg['classifier']['folder']}/distill_set_smiles.txt"):
        try:
            build_distill_cache(dest)
        except OSError:
            pass
    return dest
