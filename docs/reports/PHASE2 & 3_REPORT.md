# Phases 2 and 3 — input handling and layout

**DEV comparisons remain provisional: labels and boxes are still unverified. TEST has not been evaluated.**

## Implemented

- `loaders.py` opens images, HEIC and every PDF page, honours EXIF orientation, composites transparency onto white, and limits the processing image to 1600 pixels on its longest side. PDFs render at 220 dpi before that limit. Source files remain unchanged.
- `layout.py` removes fine scan texture and long tilted rules, estimates the writing scale from components, detects candidate column gutters, and finds row peaks within each column. It retains the last line and maps boxes back to the source frame.
- Orientation uses word shapes to find the text axis and the pinned TrOCR model on interior rows to distinguish upright from upside-down text. All four rotations are probed; uncertain decisions are flagged in page metadata.
- Aligned quantity fields are checked before treating them as an independent column. These checks use short OCR probes and a generic unit pattern, not a grocery lexicon or ground-truth contents.
- `HandwritingOCR.recognize()` preserves the single-image interface and returns a `pages` array for multi-page PDFs. Each page includes raw readings and source-coordinate boxes. The maths implementation is retained through `reference_ocr.py`; its optional model was not installed or tested.
- The original reference implementation and baseline result are preserved. The evaluator supports `baseline`, `input` and `layout` variants, stores source snapshots and refuses to overwrite named evaluations.

## Validation

All 20 source files / 22 pages load successfully, including TEST inputs checked for loading only. No TEST orientation, segmentation or recognition results were computed.

| DEV pipeline | Load failures | Box recall | Box precision | CER | WER |
|---|---:|---:|---:|---:|---:|
| Original baseline | 6 | 20.4% | 25.3% | 4125.1% | 2850.1% |
| Input handling + original line finder | 0 | 37.7% | 41.8% | N/A | N/A |
| Input handling + new layout | 0 | 70.9% | 68.1% | 44.7% | 86.0% |

The input-only comparison measures segmentation; recognition was deliberately not rerun on the old detector. N/A means unmeasured. All rates are means within list groups followed by an equal mean across groups. The original extreme CER/WER include insertions from the 195-crop failure and are not capped at 100%.

| DEV capture | Pages | Box recall | Box precision | CER | WER |
|---|---:|---:|---:|---:|---:|
| heic | 2 | 36.9% | 34.8% | 55.7% | 80.9% |
| pdf | 4 | 56.8% | 52.3% | 41.6% | 76.5% |
| photo | 3 | 66.7% | 59.7% | 87.3% | 98.1% |
| scan | 6 | 87.3% | 86.4% | 34.3% | 87.3% |
| rotated | 1 | 37.5% | 33.3% | 87.4% | 96.2% |

The rotated category overlaps HEIC. Structured-item accuracy remains zero delivered triples because parsing is still a later phase. Per-item review-rate metrics remain N/A; page-level orientation warnings are not substituted for item review flags.

## Acceptance examples

| DEV input | Draft true items | Baseline crops | New crops | New matched boxes |
|---|---:|---:|---:|---:|
| list.png | 38 | 19 | 38 | 38 |
| Scanned_20261212-1516.jpg | 10 | 10 | 10 | 7 |
| Scanned_20261212-1504.jpg | 14 | 195 | 14 | 14 |

The sideways HEIC receives a 90° anticlockwise correction. Its upright image and boxes are saved as `results/debug/rotated_heic_upright.png`.

Box overlays: `results/debug/list.png` and `results/debug/Scanned_20261212-1516.png`. The original red/green baseline overlays remain beside them under `baseline_*.png`.

## Per-page diagnostics

| DEV input | Page | Rotation CCW | Orientation review | Crops / true items | CER |
|---|---:|---:|---|---:|---:|
| 24381.pdf | 1 | 0 | False | 13 / 10 | 85.8% |
| 24381.pdf | 2 | 0 | False | 10 / 10 | 42.3% |
| 24381.pdf | 3 | 0 | False | 11 / 10 | 43.8% |
| DocScanner Dec 12, 2026 3-06 PM.pdf | 1 | 0 | False | 17 / 17 | 25.9% |
| IMG20261212170000.heic | 1 | 0 | False | 11 / 11 | 24.1% |
| IMG20261212170052.heic | 1 | 90 | False | 9 / 8 | 87.4% |
| Scanned_20261212-1444-01.jpg | 1 | 0 | True | 38 / 38 | 44.9% |
| Scanned_20261212-1444-02.jpg | 1 | 0 | False | 25 / 25 | 42.1% |
| Scanned_20261212-1502.jpg | 1 | 0 | False | 11 / 11 | 24.8% |
| Scanned_20261212-1504.jpg | 1 | 0 | False | 14 / 14 | 32.7% |
| Scanned_20261212-1516.jpg | 1 | 0 | False | 10 / 10 | 30.8% |
| Scanned_20261212-1517.jpg | 1 | 0 | False | 11 / 10 | 23.4% |
| WhatsApp Image 2026-12-12 at 3.19.03 PM.jpeg | 1 | 0 | False | 14 / 15 | 120.5% |
| WhatsApp Image 2026-12-12 at 3.19.41 PM.jpeg | 1 | 0 | True | 27 / 20 | 108.9% |
| list.png | 1 | 0 | False | 38 / 38 | 10.9% |

## Limits of these results

- Ground-truth text and approximate boxes are still drafts. Loose box extents, particularly on HEIC and PDF pages, can reduce IoU scores even when the correct row is found. No labels were adjusted to improve the measurements.
- Headers, uneven handwriting, mixed layout blocks and ambiguous orientation can still create errors. Confidence-based orientation is not a guarantee; review metadata must be retained.
- Some quantities are unreadable in the source scans. Loading or better segmentation cannot restore information that was not captured.
- These 12 list families have unknown writers and repeated content. The DEV improvement is not a generalisation claim. No lexicon, model-size comparison, batching change, fine-tuning or final TEST run was performed.

## Reproduce

```sh
.venv/bin/python eval.py --pipeline layout --allow-unverified --out results/new_layout_dev.json
.venv/bin/python eval.py --pipeline input --segmentation-only --allow-unverified --out results/new_input_dev.json
.venv/bin/python -m pytest -q
.venv/bin/python tools/report_phase23.py
```

All packages and model/orientation caches stay inside `.venv`. No new dependencies or model downloads were needed. The orientation cache is invalidated by pixel, code or model changes.

Twenty-eight automated tests passed. They cover loaders, all four rotation decisions with controlled scoring, coordinate transforms, uneven columns, slanted page edges, quantity-field validation, multi-page output and evaluation safeguards.

Saved results include `results/phase23/layout_dev.json`, `input_dev.json`, `loaders.json` and the earlier DEV diagnostic iterations. `results/code_snapshots/` preserves executable sources for the later runs.

Current code/configuration hash: `c3b6bc7df367dace42e7261942425cc820d4d495c991b117f5a7ddcfb4bb57d8`.

The next planned work is recognition batching/model comparison and item parsing (Phases 4 and 5). Ground-truth verification remains outstanding; the TEST lock has not been changed.
