"""Sphinx configuration for the simulatr documentation.

Build with ``pixi run docs``. The setup wires numpydoc into autodoc so that
the numpydoc-style docstrings in the package become the API reference.
"""

from __future__ import annotations

import os
import sys
from datetime import date
from importlib.metadata import version as _version

sys.path.insert(0, os.path.abspath(".."))

project = "simulatr"
author = "Meagan Lang"
copyright = f"{date.today().year}, {author}"

try:
    release = _version("simulatr")
except Exception:
    release = "0.0.1"
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.extlinks",
    "myst_parser",
    "numpydoc",
    "sphinx_copybutton",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
master_doc = "index"

autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_rtype = True
napoleon_use_param = True

numpydoc_show_class_members = False
numpydoc_class_members_toctree = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "sympy": ("https://docs.sympy.org/latest", None),
}

extlinks = {
    "issue": ("https://github.com/langmm/simulatr/issues/%s", "#%s"),
    "pr": ("https://github.com/langmm/simulatr/pull/%s", "#%s"),
}

html_theme = "sphinx_book_theme"
html_static_path = ["_static"]
html_title = f"{project} {release}"
html_theme_options = {
    "repository_url": "https://github.com/langmm/simulatr",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_edit_page_button": True,
    "use_issues_button": True,
    "use_repository_button": True,
}
html_context = {
    "github_user": "langmm",
    "github_repo": "simulatr",
    "github_version": "main",
    "doc_path": "docs",
}

htmlhelp_basename = f"{project}-doc"

# --- doctest (sphinx.ext.doctest) -----------------------------------------
# The example snippets in usage.rst are executed as doctests. They assume a
# repository checkout (for bundled resources such as
# simulatr/apsimx_data/Clock.json) and that the vignettes work from the
# repository root, so we chdir there before each test and restore afterwards.
#
# Simulation/network dependent examples are gated with ``:skipif:`` against the
# ``sim_installed`` / ``soilmat_available`` globals defined in
# ``doctest_global_setup`` (which is exec'd, so it must be a string).

import pathlib

_repo_root = pathlib.Path(__file__).resolve().parent.parent


doctest_global_setup = f"""
import os
import pathlib

_repo_root = {str(_repo_root)!r}

try:
    from simulatr.apsimx import ApsimXEngine
    sim_installed = bool(ApsimXEngine.is_installed())
except Exception:
    sim_installed = False

soilmat_available = sim_installed and bool(os.environ.get('SOILMAT_URL'))

from simulatr import ApsimXFile, replace_data_dir
_model = ApsimXFile.from_crop_name("Wheat", dst='Wheat-Existing.apsimx')
_model.write(overwrite=True)
_data_dir = os.path.join(_repo_root, "doctests_data")
os.mkdir(_data_dir)
replace_data_dir(data_dir=_data_dir)

os.chdir(_repo_root)
"""


doctest_global_cleanup = f"""
import glob
import os
import shutil

_repo_root = {str(_repo_root)!r}
_patterns = [
    'Wheat-*.apsimx',
    'wheat-copy.apsimx',
    'Wheat-Hartog-Generated-Interactive.db',
    "Wheat-Hartog-Generated-Interactive-Interactive.db",
]

for _pattern_base in _patterns:
    for _pattern in glob.glob(os.path.join(_repo_root, _pattern_base)):
        try:
            os.remove(_pattern)
        except OSError:
            pass

shutil.rmtree(_data_dir, ignore_errors=True)
"""

# numpydoc renders a docstring References section as a footnote-style citation,
# which Sphinx flags as unreferenced because no inline [1] marker points at it.
# The references are rendered correctly, so the warning is noise here.
suppress_warnings = ["ref.citation"]

latex_documents = [
    (master_doc, f"{project}.tex", f"{project} Documentation", author, "manual"),
]
man_pages = [(master_doc, project, f"{project} Documentation", [author], 1)]
texinfo_documents = [
    (
        master_doc,
        project,
        f"{project} Documentation",
        author,
        project,
        "An interface for running simulators as reinforement learning environments, tools for agentic AI, and as interactive processes",
        "Miscellaneous",
    ),
]
