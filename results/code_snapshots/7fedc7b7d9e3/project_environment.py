"""Keep downloaded assets inside the project's virtual environment."""

import os
from pathlib import Path
import sys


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
