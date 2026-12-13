# Layout fixes: one item per box — 13 December 2026

**Provisional: DEV split only, unverified draft labels. TEST was not touched.**

## Result

| DEV | Before | After | Change |
|---|---:|---:|---:|
| **Items fully right** (name + quantity + unit) | 31.7% | **36.1%** | **+4.4** |
| Lines found (recall / precision) | 70.9% / 68.1% | 75.3% / 72.2% | +4.4 / +4.1 |
| Items flagged for review | 60.5% | 57.3% | −3.2 |
| Accuracy of unflagged items | 62.1% | 65.5% | +3.4 |
| Confidently wrong | 11 | 10 | −1 |

4 of 8 list groups improved and none got worse; 9 items gained and 1 lost on
the same 230 true items; the bootstrap 95% interval for the gain is +0.3 to
+11.8 points. PDFs gained most (27.7% → 44.3%). It passes the rule fixed before
the runs: higher item accuracy, more groups better than worse, similar run time.

## What was wrong

The diagnosis came from the saved large-model run before any code changed. Of 55
"missed" items, only 4 had no box nearby. The rest had a box that did not line up
with the item: 30 slightly misaligned, 14 split across two boxes, 11 sharing a box
with a neighbour. Drawing the boxes on the pages showed why:

1. **A letter's tail sent it to the wrong row.** Each blob of ink was given to the
   row containing its centre point. A "g" with a long tail (in "kg", "500g") has
   its centre point in the row below, so "Rice - 3 kg" lost its "g" to the Wheat
   row. The model read "Rice - 3k", and the Wheat box stretched up into the Rice
   row.
2. **Boxes followed every stroke**, so one long tail stretched a box over two
   rows.
3. **Crops did not blank out neighbouring rows.** The teammate's original code
   painted out ink belonging to the rows above and below before reading; the
   new layout code had dropped that step, so a crop could show the model parts of
   two lines.

Cropping the page down to the list area would have removed only 6 junk boxes (a
"Date" header, page-bottom marks) and would not have changed item accuracy.

## What changed (`layout.py`)

| Switch (default on) | What it does | Measured effect |
|---|---|---|
| `ASSIGN_BY_BODY` | A blob belongs to the row holding most of its *body* (pixels within 0.3 line spacings of a row's centre line), not the row containing its centre point. The 0.3 is half the minimum gap between row centres, so bands never overlap. | the main gain |
| `CLIP_ROWS` | A box may reach only 0.25 line spacings above and 0.35 below its row band. | about +1.5 points |
| `MASK_NEIGHBOURS` | Other rows' ink is painted out of each crop before reading, as the original code did. | no item change; slightly cleaner reading (CER 36.2% → 35.4%) |

Each switch can be turned off from `eval.py` (`--centre-owner`, `--no-row-clip`,
`--no-neighbour-mask`). With all three off, the evaluation reproduces the
previous default exactly, reading for reading (verified).

A side effect, fixed in `parser.py`: with ownership by body, a margin tick now
belongs to its row and was read as a letter ("I Wheat - 10 kg"). When a line has
its own quantity and unit, a lone "i", "l" or "|" in front of the name is now
treated like list numbering and removed. "Ice cream" is unaffected (tested).
Parser accuracy on the human transcriptions stays 230/230.

## Measured runs (same code for L0–L3)

| Run | Body | Clip | Mask | Item acc. | Recall | CER |
|---|:-:|:-:|:-:|---:|---:|---:|
| L0 old behaviour | – | – | – | 31.7% | 70.9% | 35.2% |
| L1 all on | ✓ | ✓ | ✓ | 35.7% | 75.3% | 35.4% |
| L2 no mask | ✓ | ✓ | – | 35.7% | 75.3% | 36.2% |
| L3 no clip | ✓ | – | ✓ | 34.2% | 72.9% | 36.2% |
| **L4 final** (L1 + parser tick rule) | ✓ | ✓ | ✓ | **36.1%** | 75.3% | 35.4% |

L4's readings are identical to L1's; only the parser changed.

## Not done: splitting a page into blocks

Two phone photos still fail on layout:

- `WhatsApp … 3.19.03 PM`: a short second column (Cabbage, Lemons) sits only at
  the top right. The column finder looks for a gap down the whole page, so it
  misses it, and the model reads "Rice -5 kg . Cabbage - 1 Pc" as one line.
- `WhatsApp … 3.19.41 PM`: a drawn line separates two blocks, and the bottom
  block is written on a different slant from the top, so its boxes cut across
  rows.

Fixing these means processing a page in blocks (each with its own columns and
straightening), or splitting a line where *both* halves are complete items. It
is a larger change and affects 2 of the 15 DEV pages, so it is proposed
separately rather than fitted here.

## Reproduce

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python eval.py --split dev --pipeline layout --allow-unverified --out results/layout_fix/<new>.json
.venv/bin/python eval.py --split dev --pipeline layout --allow-unverified \
    --centre-owner --no-row-clip --no-neighbour-mask --out results/layout_fix/<old>.json
.venv/bin/python tools/compare_models.py results/layout_fix/L0_old.json results/layout_fix/L4_final.json
```

Tests: 67 pass. New ones build a synthetic page where a "g" tail drops its centre
point into the next row (and show the old rule gets it wrong), check that
neighbouring ink is painted out of crops, and check the tick rule.
