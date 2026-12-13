# =============================================================================
# FILE: project_environment.py
# PURPOSE: Makes sure scripts run with this project's own .venv Python, and keeps model
#   downloads, pip caches and temporary files inside .venv (mainly .venv/cache).
# WHERE IT FITS: Called near the top of handwriting_ocr.py, loaders.py, reference_ocr.py,
#   eval.py, setup_project.py, smoke_test.py and the scripts in tools/, before any model or
#   package is downloaded or loaded.
# MAIN PARTS: configure_environment
# =============================================================================
"""Keep downloaded assets inside the project's virtual environment."""

import os
from pathlib import Path
import sys


# -----------------------------------------------------------------------------
# configure_environment()
# Summary: Checks that the running Python is the project's .venv and points all cache and
#   temp folders into .venv, so nothing is downloaded elsewhere on the machine.
# How it works:
#   1. Work out the project folder from this file's location.
#   2. Stop with an error if sys.prefix is not the project's .venv folder.
#   3. Create folders under .venv/cache (Hugging Face, torch, pip, general cache) and
#      .venv/tmp.
#   4. Set the matching environment variables (HF_HOME, HF_HUB_CACHE, TRANSFORMERS_CACHE,
#      TORCH_HOME, PIP_CACHE_DIR, XDG_CACHE_HOME, TMPDIR and others) to those folders.
# Returns: the project root folder as a Path.
# -----------------------------------------------------------------------------
def configure_environment():
    root = Path(__file__).resolve().parent
    venv = root / ".venv"
    if Path(sys.prefix).resolve() != venv.resolve():
        raise RuntimeError("Run with this project's .venv Python interpreter.")
    cache = venv / "cache"
    locations = {
        "HF_HOME": cache / "huggingface",
        "HF_HUB_CACHE": cache / "huggingface" / "hub",
        "HUGGINGFACE_HUB_CACHE": cache / "huggingface" / "hub",
        "TRANSFORMERS_CACHE": cache / "huggingface" / "hub",
        "HF_XET_CACHE": cache / "huggingface" / "xet",
        "TORCH_HOME": cache / "torch",
        "XDG_CACHE_HOME": cache,
        "PIP_CACHE_DIR": cache / "pip",
        "TMPDIR": venv / "tmp",
    }
    for key, path in locations.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    return root
