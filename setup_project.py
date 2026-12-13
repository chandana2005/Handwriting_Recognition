# =============================================================================
# FILE: setup_project.py
# PURPOSE: One-step project setup: installs the requirements into the project's .venv,
#   refreshes requirements.lock.txt and runs the Phase 0 smoke test.
# WHERE IT FITS: Run once after cloning, or after changing requirements.txt; not part of
#   the OCR pipeline itself.
# MAIN PARTS: main
# =============================================================================
"""Install core dependencies and run Phase 0 using this project's venv."""

import subprocess
import sys

from project_environment import configure_environment


# -----------------------------------------------------------------------------
# main()
# Summary: Installs and checks the dependencies, records exact versions, then confirms the
#   model works by running smoke_test.py.
# How it works:
#   1. Call configure_environment to confirm the .venv and set the cache folders.
#   2. Run "pip install -r requirements.txt".
#   3. Run "pip check" to catch conflicting package versions.
#   4. Save the output of "pip freeze" to requirements.lock.txt.
#   5. Run smoke_test.py. Each step stops the setup if it fails.
# Returns: nothing.
# -----------------------------------------------------------------------------
def main():
    root = configure_environment()
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(root / "requirements.txt")],
        cwd=root, check=True,
    )
    subprocess.run([sys.executable, "-m", "pip", "check"], cwd=root, check=True)
    lock = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (root / "requirements.lock.txt").write_text(lock)
    subprocess.run([sys.executable, str(root / "smoke_test.py")], cwd=root, check=True)


if __name__ == "__main__":
    main()
