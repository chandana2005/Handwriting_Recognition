# Phase 0 report — 13 December 2026

The goal is inference-only OCR for handwritten shopping lists, followed by
structured item names, quantities and units. Generalisation is to be measured
with grouped DEV/TEST splits; no accuracy has been measured yet.

## Completed

- Preserved the copied Windows environment in `.venv_windows_backup/` and
  created a native macOS environment at `.venv` (Python 3.13.6).
- Installed all core requirements into `.venv`, without changing the existing
  version pins. `pip check` passes and all ten core imports resolve inside it.
- Refreshed `requirements.lock.txt` for this Mac. The imported Windows lockfile
  is preserved in `.venv_windows_backup/requirements.lock.original.txt`.
- Confirmed the existing OCR code already matched section 9, with `__init__`
  corrected. No segmentation thresholds or recognition algorithms were tuned.
- Added interpreter enforcement and local cache configuration in
  `project_environment.py`. Package and model downloads are in `.venv/cache/`.
- Pinned the downloaded base TrOCR revision in `ocr_config.json`.
- Added `setup_project.py` and `smoke_test.py` to automate setup and validation.
- Set VS Code's default interpreter and ignored input data and the old venv.
- Left both supplied planning files and the dataset unchanged.

## Measured smoke result

- PyTorch: 2.15.0; CUDA: unavailable; inference device: CPU.
- Source: `Handwritten Dataset/Scanned_20261212-1516.jpg`.
- Ten detected crops produced ten transcript lines. This is NOT evidence that
  all ten true items were found: the transcript includes obvious errors.
- Initial download plus inference: 250.95 seconds.
- Offline rerun using the pinned cached revision: 11.38 seconds.
- Hugging Face cache: 1,334,746,114 bytes (about 1.33 GB; not measured network traffic).
- Model revision: `eaacaf452b06415df8f10bb6fad3a4c11e609406`.
- Transcript and machine-readable environment report: `outputs/phase0/`.
- Apple MPS was visible outside the sandbox but unavailable inside it; neither
  run used MPS. The reference pipeline selects CUDA or CPU only.

## Commands

The system interpreter was used only to create the venv, as required to
bootstrap an environment. All subsequent Python/pip commands used `.venv`.

```sh
mv .venv .venv_windows_backup
/opt/homebrew/bin/python3 -m venv .venv
.venv/bin/python -m pip --cache-dir .venv/cache/pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m pip freeze
.venv/bin/python smoke_test.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python smoke_test.py
.venv/bin/python -m compileall -q handwriting_ocr.py project_environment.py smoke_test.py setup_project.py
```

The freeze output was written to `requirements.lock.txt` by a venv Python
subprocess. Network downloads required sandbox escalation; the offline rerun
succeeded within the sandbox.

For future setup and smoke validation, run `.venv/bin/python setup_project.py`.

## Remaining plan

This is the Phase 0 checkpoint specified by Prompt 0. Phase 1 has not started:
no ground-truth labels, split manifest, evaluation harness or baseline metrics
exist yet. No TEST evaluation or training was performed. TexTeller remains
optional and was not installed or tested. Assumptions are quantity-only lists
and Python plus CLI consumption.

Labels can be drafted automatically, but cannot honestly be marked human-verified
without a human review. New-writer data also cannot be manufactured by automation.
