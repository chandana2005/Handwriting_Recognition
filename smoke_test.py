# =============================================================================
# FILE: smoke_test.py
# PURPOSE: Phase 0 check that the OCR model loads and can read one sample scan, saving the
#   transcript and an environment report to outputs/phase0/. It does not measure accuracy.
# WHERE IT FITS: Run by setup_project.py after installing requirements, or on its own to
#   confirm the environment works before using handwriting_ocr.py or eval.py.
# MAIN PARTS: main
# =============================================================================
"""Run Phase 0 and save a reproducible environment and smoke-test report."""

import hashlib
import json
from pathlib import Path
import platform
import sys
import time

from project_environment import configure_environment

ROOT = configure_environment()


# -----------------------------------------------------------------------------
# main()
# Summary: Loads the OCR, reads one sample scan and writes a report describing the
#   environment and the outcome.
# How it works:
#   1. Set the torch seed to 0 and create outputs/phase0/.
#   2. Start a report with Python, platform, torch version, CUDA/MPS availability, the
#      SHA-256 of handwriting_ocr.py and the contents of ocr_config.json.
#   3. Create HandwritingOCR, read "Scanned_20261212-1516.jpg" as plain text, and save the
#      result as smoke.json and smoke.txt.
#   4. Mark status "passed" if the transcript is not empty, otherwise "empty_transcript";
#      on any error record "failed" with the error, then re-raise it.
#   5. Whether it passed or failed, record the elapsed time, the size of the Hugging Face
#      cache and the downloaded snapshots of the configured model, then write
#      environment.json and print the report.
# Returns: nothing.
# -----------------------------------------------------------------------------
def main():
    import torch
    from handwriting_ocr import HandwritingOCR

    torch.manual_seed(0)
    output = ROOT / "outputs" / "phase0"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "python": sys.version,
        "prefix": sys.prefix,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "source_sha256": hashlib.sha256((ROOT / "handwriting_ocr.py").read_bytes()).hexdigest(),
        "accuracy_measured": False,
        "config": json.loads((ROOT / "ocr_config.json").read_text()),
    }
    start = time.monotonic()
    try:
        ocr = HandwritingOCR()
        result = ocr.recognize(ROOT / "Handwritten Dataset" / "Scanned_20261212-1516.jpg", document_type="text")
        ocr.save_transcript(result, str(output / "smoke.json"))
        ocr.save_transcript(result, str(output / "smoke.txt"))
        report["status"] = "passed" if result["transcript"].strip() else "empty_transcript"
        report["device"] = result["device"]
        print(result["transcript"])
    except Exception as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        raise
    finally:
        report["elapsed_seconds"] = round(time.monotonic() - start, 2)
        cache = ROOT / ".venv" / "cache" / "huggingface"
        report["model_cache_bytes"] = sum(p.stat().st_size for p in cache.rglob("*") if p.is_file() and not p.is_symlink())
        report["model_snapshots"] = [p.name for p in cache.glob("hub/models--" + json.loads((ROOT / "ocr_config.json").read_text())["model_name"].replace("/", "--") + "/snapshots/*") if p.is_dir()]
        (output / "environment.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
