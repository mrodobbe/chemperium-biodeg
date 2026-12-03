"""Sphinx configuration for the chemperium-biodeg documentation.

The package is documented from the source tree. Its modules import chemperium (and so PyTorch) only when
models are loaded, so the build needs NumPy, pandas and RDKit but not chemperium.
"""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_ext"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
os.environ.setdefault("COLUMNS", "100")  # stable width for the generated --help text

from chemperium_biodeg import __version__  # noqa: E402

project = "chemperium-biodeg"
author = "Maarten R. Dobbelaere"
copyright = "2026, Maarten R. Dobbelaere"
version = release = __version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",
    "cli_help",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build"]

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3

autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    # add once the chemperium docs are online:
    # "chemperium": ("https://chemperium.readthedocs.io/en/latest/", None),
}

html_theme = "sphinx_rtd_theme"
html_title = f"chemperium-biodeg {release}"
html_show_sourcelink = False
