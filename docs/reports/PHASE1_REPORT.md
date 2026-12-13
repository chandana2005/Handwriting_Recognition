# Phase 1 — draft labels and DEV baseline

**All scores are provisional. No labels or boxes have been human-verified.**

Visually transcribed 22 pages from 20 files: 402 annotations, 399 active items and 3 crossed-out entries preserved separately. 17 active annotations are uncertain. No TrOCR output was used to draft the labels.

## Split fixed before inference

| Split | Groups | Pages | Active items |
|---|---:|---:|---:|
| DEV | 8 | 15 | 247 |
| TEST | 4 | 7 | 152 |

Eight of twelve groups are DEV (66.7%). The grouping is conservative and content-based; all writers remain unknown. These are not writer-disjoint results.

- DEV: bulk_staples_variants, fruit_variants, milk_names_variants, pantry_extras_variants, produce_names, rice_pantry, rice_vegetables, soy_milk_variants.
- TEST: basic_staples_variants, masala_names, numbered_milk_quantities, pantry_pdf_pair.

Manifest SHA-256: `185c4983b996c57bcfb3813d6e7cfeec61d217ad0feca81bcbde9f523f83888e`.

## Baseline by capture type

Rates are averaged over pages within each group, then equally over groups. Load failures are retained as empty predictions. The rotated row overlaps HEIC; it is not an additional input.

| Capture | Pages | Groups | Load failures | CER ↓ | WER ↓ | Box recall ↑ | Box precision ↑ | Delivered item accuracy ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| heic | 2 | 1 | 2 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% |
| pdf | 4 | 2 | 4 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% |
| photo | 3 | 2 | 0 | 77.1% | 88.9% | 23.3% | 25.8% | 0.0% |
| scan | 6 | 5 | 0 | 6538.5% | 4500.0% | 31.2% | 41.4% | 0.0% |
| rotated | 1 | 1 | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% |
| ALL DEV | 15 | 8 | 6 | 4125.1% | 2850.1% | 20.4% | 25.3% | 0.0% |

**Item accuracy is zero because the reference pipeline does not emit name/quantity/unit triples. This does not mean every recognised word was wrong.** Needs-review rate and accuracy on explicitly unflagged items are N/A because the reference pipeline has no review flags. The harness supports those fields for future predictions.

Uncertain labels are excluded from the structured-accuracy denominator. CER/WER currently include the literal `?` placeholders and therefore depend on imperfect drafts. Draft geometry also affects the box scores. These values are a smoke baseline, not evidence of generalisation.

## Failure evidence

- All four DEV PDF pages and both HEIC images fail in the original OpenCV loader. Review previews use Pillow/PyMuPDF solely for annotation and are not passed to baseline inference.

| DEV input | True items | Detected crops | Matched boxes | CER |
|---|---:|---:|---:|---:|
| Scanned_20261212-1444-01.jpg | 38 | 22 | 6 | 69.6% |
| Scanned_20261212-1444-02.jpg | 25 | 15 | 5 | 67.6% |
| Scanned_20261212-1502.jpg | 11 | 7 | 5 | 79.1% |
| Scanned_20261212-1504.jpg | 14 | 195 | 0 | 32446.0% |
| Scanned_20261212-1516.jpg | 10 | 10 | 5 | 32.1% |
| Scanned_20261212-1517.jpg | 10 | 10 | 10 | 28.6% |
| WhatsApp Image 2026-12-12 at 3.19.03 PM.jpeg | 15 | 15 | 8 | 74.5% |
| WhatsApp Image 2026-12-12 at 3.19.41 PM.jpeg | 20 | 16 | 4 | 84.5% |
| list.png | 38 | 19 | 0 | 65.0% |

- The high-resolution, textured `Scanned_20261212-1504.jpg` yields 195 thin, almost full-width strips for 14 labelled items. Noise crops produce long unrelated text, causing many insertions and a large runtime. CER/WER can exceed 100%; they are not clamped.
- Two-column pages are fed to a row-based, single-column detector. Full-width crops can combine unrelated left/right items, and quantities can be trimmed away. This is consistent with the low box recall and the saved crops/overlays; thresholds were not tuned.
- `Scanned_20261212-1516.jpg` illustrates why a correct crop count is insufficient: an edge-shadow crop can replace a missed item. See the overlay below before accepting its ten detected crops as ten correct items.
- Recognition includes substitutions even on isolated name-only lines. The baseline preserves the raw readings in JSON for diagnosis; there is no lexicon correction or parser yet.

## Reproduction and artefacts

```sh
.venv/bin/python eval.py --split dev --allow-unverified --out results/dev_new.json
.venv/bin/python tools/build_review.py
.venv/bin/python tools/report_phase1.py
.venv/bin/python -m pytest -q
```

- `results/baseline.json`: complete baseline with raw predictions, per-page and group metrics, pinned model configuration, code and label hashes.
- `results/baseline_<timestamp>_<hash>.json`: immutable-by-convention archived copy; evaluator refuses to overwrite an existing named result.
- `results/cpu_diagnostic.json`: an isolated one-thread DEV crop timing check; the actual baseline remained on its default CPU execution, with no model/segmentation/decoding change.
- `results/baseline_interrupted.json`: first interrupted attempt, retained for traceability. JSON serialisation of NumPy box coordinates was fixed, with no OCR algorithm or threshold change.
- `results/review/index.html`: image, text and box review for all 22 pages; no TEST predictions.
- `ground_truth/README.md`: annotation schema, uncertainty and review conventions.
- `results/debug/baseline_*.png`: DEV ground-truth boxes in green, baseline predictions in red.
- `split_lock.json`: split fingerprint. TEST requires `--final`, verified text and boxes, and a one-shot run marker. The tested refusal paths did not execute TEST inference.

Code/configuration hash: `be2de5b166d62f11c945c3febf8678a7690e715b321a7d565d8c72cc613768d7`.

All execution used `.venv`; the existing pinned base model was read offline. No additional packages/models were installed. The reference `handwriting_ocr.py` is unchanged from Phase 0. Eleven evaluation tests passed, including failure accounting, one-to-one matching, group weighting, missing review capabilities and TEST guards.

## Phase 1 checkpoint

No Phase 2 changes, TEST scores, training or fresh-writer claims were made. The next step in the supplied plan is human proofreading of labels and boxes before input/layout improvements. Do not mark the labels verified automatically. Twenty files with repeated lists are insufficient to establish performance on unseen writers.
