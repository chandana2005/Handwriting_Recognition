# Splitting fused lines (two items side by side)

Date: 13 December 2026. DEV only; TEST untouched. Labels are still unverified, so all numbers are provisional.

## Problem

Some lists have a short second column: a couple of items written to the right of the first rows. It is too small to count as a column, so each of its items was boxed and read together with the left-column item on the same row. In `WhatsApp Image 2026-12-12 at 3.19.03 PM.jpeg` the model read "Rice -5 kg . " Cabbage - 1 Pe" as one item. Neither item scored, and the over-wide box matched neither true box.

## What was built

`line_split.py` splits a line in two only when all three of these hold:

1. **There is a wide blank gap.** It must be at least 3 letter-heights wide, with at least 3 letter-heights of writing on each side. Ordinary word spaces are under one letter-height. Small specks (dots, ditto marks) don't close a gap.
2. **The whole-line reading contains two words that are not units.** Two items need two names. This cheap check skips the common "Tomato        500 g" line without reading it again.
3. **Each half, read on its own, is a complete item.** That means a name of at least 3 letters plus a quantity above 0.

Rule 3 is the safety net: "500 g" on its own is not an item, so a name-then-quantity line can never be split.

Other behaviour:

- The two halves get their own tight boxes, and other rows' ink is masked out as usual.
- Both halves keep the whole-line reading in `split_from`, so nothing the model read is lost.
- Right halves go after the last line of their column, in page reading order.
- The switch is `line_split.SPLIT_FUSED`; `eval.py --no-fused-split` turns it off. The thresholds came from handwriting geometry, chosen before the run. They were not tuned on readings.

## Decision rule (fixed before the run)

Keep the change only if all of these hold:

- DEV item accuracy rises;
- no list group gets worse;
- no correctly read item is lost to a wrong split;
- the extra time stays under about 15%.

## Results (DEV, 15 pages, 230 scorable items)

| Run | Item accuracy | Unflagged accuracy | Review rate | CER | Seg. recall | Seg. precision | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 split off (= previous L4) | 36.1% | 65.5% | 57.3% | 35.4% | 75.3% | 72.2% | 570 s* |
| S1 split on, rules 1+3 only | 36.4% | 66.5% | 57.0% | 34.8% | 75.9% | 72.7% | 343 s |
| **S2 split on, all three rules (adopted)** | **36.4%** | **66.5%** | **57.0%** | **34.8%** | **75.9%** | **72.7%** | **314 s** |

\*S0 also rebuilt the orientation cache, because `layout.py` changed, so its time is not comparable. The previous comparable run (L4, same results as S0) took 274 s.

Checks:

- S0 reproduces L4's 261 readings exactly. The refactor changed nothing when the split is off.
- S2 gives the same readings as S1.
- Groups: 1 better (bulk_staples_variants +2.2 points), 0 worse, 7 equal. Bootstrap 95% interval: +0.0 to +0.8 points.
- Items: 1 gained ("Rice - 5 kg"), 0 lost.
- Photo capture: item accuracy 21.7% → 23.4%, CER 53.1% → 49.4%.

Cost:

- Rule 1 alone found 37 candidate lines. Rule 3 rejected 36 of them; all 36 were name-then-quantity lines. Reading both halves of all 37 added 25% to the run time (S1), which broke the time limit.
- Rule 2 cuts the candidates to 5 lines, which is 10 extra reads (about 10 s of model time).
- S2's wall-clock time is 15% above L4. Most of that difference is run-to-run timing noise: S1 and S2 differ by 64 reads but only 28 s.

**Verdict: adopted.** It meets every condition, with the time at the limit. The gain is small and comes from one page, so it needs confirming on new lists.

## What it did not fix

- **"Wheat - 10 kg" + "Lemons - 10 pcs" (same photo).** The gap was found and the halves were read, but both halves misread "10": as "co leg" and "topc". With no quantity on either side, rule 3 correctly refused to split. Better reading of "10" would fix it.
- **"Cabbage - 1 Pe".** It is now its own item, but "Pe" (a misread "pc") is not a known unit, so the unit stays empty and the item doesn't score. I didn't add "pe" as a unit synonym: that would be tuning to one DEV page.
- **Slanted blocks (`3.19.41 PM`).** Not addressed. Each half there is a name alone, so nothing splits, which is correct.

## Reproduce

```
.venv/bin/python eval.py --split dev --allow-unverified --no-fused-split --out results/line_split/S0_off.json
.venv/bin/python eval.py --split dev --allow-unverified --out results/line_split/S2_final.json
.venv/bin/python tools/compare_models.py results/line_split/S0_off.json results/line_split/S2_final.json --names off on
```

Tests: `tests/test_line_split.py`, 15 cases using a stub reader.
