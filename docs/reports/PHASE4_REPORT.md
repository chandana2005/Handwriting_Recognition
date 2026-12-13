# Phase 4 — recognition (batching, aspect cap, confidence, crossed-out)

**All DEV numbers are provisional: ground-truth labels and boxes are still
unverified, and TEST has not been touched. Item accuracy is still 0 because the
parser is Phase 5, not because every reading is wrong.**

Phase 4 changes how the detected line crops are read, not how they are found, so
the segmentation numbers are unchanged from Phase 2/3 by design. The comparison
below is the Phase 2/3 layout pipeline reading crops one at a time versus the new
batched, aspect-capped reader on the same crops, same DEV split, same pinned
base model and greedy decoding.

## Implemented

- **`recognition.py`** holds the new reading code. `handwriting_ocr.py` and
  `eval.py` both call it, so the evaluator measures the same code the pipeline
  runs — not a separate copy.
- **Batched TrOCR.** A page's line crops are read in batches of 8 instead of one
  call each. Greedy decoding per line is unchanged, so a line that is not split
  reads identically; only the throughput changes. On the 38-line `list.png` this
  is **18.9 s batched vs 27.7 s per crop on CPU (×1.47)**; the gap is wider on GPU.
- **Aspect-ratio cap.** The TrOCR processor squashes every crop into a fixed
  384×384 square, so a very wide line is badly distorted. A crop wider than 8×
  its height is split into pieces, each within the cap, and the readings joined.
  Cuts fall **only in genuine whitespace between words** — never a hard cut
  through a word — and a wide crop with no such gap is left whole. 27 of 259 DEV
  crops (10.4%) were wide enough to split.
- **Per-line confidence, 0–1.** Each line carries `confidence` (the
  token-geometric-mean probability) and `min_confidence` (the least confident
  token, a sharper low-reading signal). Across DEV these range 0.08–0.997,
  mean 0.63 — a usable spread for the Phase 5 review flag.
- **Crossed-out detection.** `detect_strikethrough` flags a line with a long
  horizontal stroke across the middle of the writing (an underline at the
  baseline is not flagged). It runs on the pre-inpaint crop so the struck line is
  still visible, and it flags for review rather than deleting text. Two DEV lines
  were flagged. In the pipeline output a struck line sets `needs_review = true`;
  `raw` is always preserved.
- **Model override.** `HandwritingOCR(model_name=..., model_revision=...)` lets
  `trocr-large-handwritten` be benchmarked without editing `ocr_config.json`. The
  default keeps the pinned base model. The comparison itself is **not run yet** —
  see "Decision pending".

## DEV result (provisional)

Reading quality only; segmentation recall/precision are unchanged at 70.9% / 68.1%.

| DEV overall | Phase 2/3 | Phase 4 | Δ |
|---|---:|---:|---:|
| CER ↓ | 44.73% | **43.97%** | −0.76 |
| WER ↓ | 86.01% | 86.09% | +0.08 |

| DEV capture | CER before → after | WER before → after |
|---|---|---|
| heic | 55.7% → **37.0%** (−18.7) | 80.9% → 78.0% (−2.9) |
| rotated | 87.4% → **45.0%** (−42.3) | 96.2% → 84.6% (−11.5) |
| pdf | 41.6% → 41.7% (+0.1) | 76.5% → 77.7% (+1.3) |
| scan | 34.3% → 34.5% (+0.2) | 87.3% → 87.3% (0.0) |
| photo | 87.3% → 96.5% (+9.3) | 98.1% → 98.7% (+0.6) |

**Reading of the result.** The aspect cap is a clear win exactly where it should
be — the HEIC and rotated-HEIC lists, which have long wide lines ("vanilla soy
milk", "tomato ketchup") that the square resize was crushing. CER there roughly
halves. Scans and PDFs, whose lines were already within the cap, are unchanged.

The photo category gets worse, but this is one page, not the change: the
`...3.19.03 PM.jpeg` WhatsApp photo already read at **120% CER** before Phase 4
(more errors than characters — the low-light, compressed image is close to
unreadable), and splitting its wide noise lines produced yet more spurious text
(152%). With only three photo pages, that one failure swings the category mean.
It is a capture-quality failure, not a splitting failure, so no threshold was
bent to mask it. Net across all of DEV the change is a small CER improvement with
flat WER.

## Decision pending: base vs large model

The brief asks to benchmark `trocr-base-handwritten` against
`trocr-large-handwritten` and keep the larger model only if it clearly wins. The
large model is roughly a **1.5 GB download**. Per the brief and the organisation's
rules I have **not** downloaded it. Say the word and I will pin its revision, run
the same DEV harness, and report base-vs-large CER and item accuracy (item
accuracy needs the Phase 5 parser to be meaningful, so the richest comparison is
best run alongside Phase 5).

## What is deliberately *not* claimed

- **Review metrics stay N/A.** The point of a review flag is "does flagging catch
  the errors?", and that cannot be measured until the parser gives an item
  accuracy to flag against (Phase 5). The pipeline emits `needs_review` for struck
  lines, but the evaluator does not yet score needs-review rate or unflagged
  accuracy, to avoid reporting a misleading 0%.
- **Item accuracy is still 0 / N-A.** No parser yet.
- **No generalisation claim.** 12 list families, unknown writers, repeated
  content, unverified labels. These are DEV diagnostics.

## Reproduce

```sh
.venv/bin/python -m pytest -q
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python eval.py \
    --split dev --pipeline layout --allow-unverified \
    --out results/phase23/layout_dev_phase4.json
```

- Canonical result: `results/phase23/layout_dev_phase4.json` (with a timestamped
  provenance copy beside it). Compared against the Phase 2/3
  `results/phase23/layout_dev.json`.
- New tests: `split_wide` cuts at a whitespace gap and leaves narrow crops whole;
  `detect_strikethrough` flags crossed-out text only. 30 tests pass.
- All inference used `.venv` and the already-cached base model offline. No new
  packages or model downloads.

## Still outstanding before this is trustworthy

1. **You proofread `ground_truth/` and set `"verified": true`.** Every DEV number
   above rests on draft labels until you do. This is the anti-overfitting gate.
2. **Phase 5** (parser + generic lexicon → real item accuracy and a meaningful
   review flag), then the base-vs-large decision.
3. **TEST stays locked** until the end, run once with `--final`.
