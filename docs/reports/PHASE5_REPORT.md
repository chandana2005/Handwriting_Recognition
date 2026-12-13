# Phase 5 — structuring (parser, lexicon, review flag)

**All DEV numbers are provisional: ground-truth labels and boxes are still
unverified, and TEST has not been touched.** This is the phase that first
produces structured items (name, quantity, unit), so it is the first time a real
item accuracy can be measured.

## Headline

| DEV pipeline | Item accuracy ↑ | Needs review | Accuracy of unflagged ↑ | Errors caught by flag ↑ | Confidently wrong ↓ |
|---|---:|---:|---:|---:|---:|
| Baseline (teammate code) | 0.0% | N/A | N/A | N/A | N/A |
| Phase 5, first pass | 19.2% | 72.8% | 46.2% | 85.7% | 18 |
| **Phase 5, final** | **22.9%** | **71.7%** | **61.3%** | **90.5%** | **11** |

*Item accuracy* = the share of true items where name **and** quantity **and**
unit are all right, averaged per list group. *Accuracy of unflagged* = of the
items the system did **not** flag for review, how many are fully right.
*Confidently wrong* = wrong and not flagged: the dangerous kind.

**What this means in plain words.** About one item in four is now read
completely right with no help. The system flags about 7 in 10 items for a
human to check, and that flag catches 9 in 10 of the mistakes. An item that is
*not* flagged is right about 6 times in 10. That is not good enough to trust
without review, and the report below shows why: most of the loss happens before
the parser, in finding the lines and reading the handwriting.

## Implemented

- **`parser.py`** turns one reading into `{name, quantity, unit}`:
  - both word orders: "Tomato - 1 kg" and "1kg tomato" / "1 lt vanilla soy milk";
  - plain, mixed and unicode fractions: "1/2", "1 1/2", "2 1/4", "½", "1½";
  - multipliers "x12" / "2x";
  - units normalised to the closed set `kg, g, l, ml, pcs, pack, bundle, dozen,
    bottle` (or none), including loose spellings and slips ("kgs", "lt", "pkts",
    "pckt", "box", and the cursive "leg" / "lkg" for kg). One- and two-letter
    tokens must match exactly, so a stray letter is never read as a unit;
  - noise from the margin and from numbered lists ("&2 . Bananas", "3- Oranges",
    "7.Kiwi", "8 Onions - 3 kg") is removed without touching real quantities
    such as "1.5 kg" or "500 g".
- **`grocery_lexicon.py`**: about 300 common Indian and international groceries,
  written by hand and **not** taken from the ground-truth files (brief 6.7). A
  header comment says so, to stop anyone adding a test answer later.
- **Name snapping** replaces a reading with a lexicon name only on a very close
  match (similarity ≥ 88). A plural or singular of a known grocery is accepted
  as written ("carrots" stays "carrots").
- **Review flag** (`needs_review = true`) when the line was crossed out, read
  with low confidence (< 0.40), has no name, has a zero quantity, or its name
  is not a known grocery. **`raw` is always kept unchanged.**
- **Output schema** now follows section 5: each page returns `source`, `page`,
  `items` (each with `raw`, `name`, `quantity`, `unit`, `confidence`,
  `needs_review`, `box`), `transcript` and `device`. The key was renamed from
  `lines` to `items` to match.
- **`eval.py`** now scores structured items through the same `parser.py` the
  pipeline uses, and has `--no-name-snap` to measure the lexicon on its own.
  The code hash now includes `recognition.py`, `parser.py` and
  `grocery_lexicon.py`. Before this, two Phase 4 runs with different code got
  the same hash.

## Is the parser itself right?

Given the **human** transcription of every DEV item instead of the model's
reading, the parser reproduces the labelled name, quantity and unit for
**230 of 230 items (100%)**. So the parser is not where accuracy is lost; the
losses come from line finding and handwriting recognition. (This check uses
DEV labels only and decides no threshold.)

## What changed between the first and final pass

One round of fixes, each a general rule driven by a pattern of errors across
DEV, not by one image:

1. **Snapping was turning plurals into singulars**: oranges → orange, carrots →
   carrot, lemons → lemon, pickles → pickle, bell peppers → bell pepper. The
   model had read these correctly and snapping broke them. Six of the 18
   confidently-wrong items came from this one bug. Plurals of known groceries
   are now accepted as written.
2. **The first snapping scorer (`WRatio`) shortened names**: "semolina (rava)"
   was snapped down to "rava" because it rewards a word found *inside* a longer
   name. Replaced by a whole-string comparison (`token_sort_ratio`).
3. **List numbering in its messy forms** (see above). Numbered lists are an
   explicit layout in the brief, and the locked TEST split has a numbered group,
   so this is a requirement, not tuning to the DEV pages.
4. A zero quantity is flagged; a stray "/" between number and unit ("3/kg") is
   tolerated.

The similarity cut-off was **not** lowered to rescue "Horlocks" → "Horlicks"
(similarity 87.5). A missed snap is safe, because the item is flagged; a wrong
snap is confidently wrong. No threshold was changed to fix a single image.

Snapping now helps: item accuracy is 22.9% with it and 21.5% without
(`--no-name-snap`). Without snapping every item is flagged by design, because
no name is "known", so the flag quality of that run means nothing.

## By capture type (final)

| Capture | Pages | Item accuracy | Needs review | Accuracy of unflagged |
|---|---:|---:|---:|---:|
| scan | 6 | 27.9% | 71.2% | 76.7% |
| photo | 3 | 18.1% | 71.4% | 31.2% |
| pdf | 4 | 14.4% | 79.8% | 51.4% |
| rotated (HEIC) | 1 | 12.5% | 55.6% | 25.0% |
| heic | 2 | 6.2% | 64.1% | 12.5% |

Clean scans do best. HEIC phone photos do worst, partly because their draft
label boxes are loose (see limits below).

## Ten most frequent errors (final, pooled over DEV)

| # | Error | Count | Example (truth → model reading → parsed) | Likely cause |
|---:|---|---:|---|---|
| 1 | Extra box, no true item | 71 | 24381.pdf: a box reading "Butte ." | Layout: header text, split lines, loose draft boxes |
| 2 | True item, no box found | 55 | 24381.pdf: "kiwi - 1 kg" missed | Layout, plus loose draft boxes failing the overlap test |
| 3 | Whole line misread | 41 | "Apples - 1 kg" → "# supplies - to" | Recognition |
| 4 | Name misread only | 35 | "Mangoes - 5 kgs" → "Mangales , 5 kg" | Recognition (not close enough to snap, so flagged) |
| 5 | Name, quantity and unit all off | 10 | "Melon - 1/2 kg" → "( be Melch - 1/ 3. kg." | Recognition |
| 6 | Name and unit off | 9 | "carrots - 4 kgs" → "a.carrots - 4,hgs." | Recognition ("kgs" read as "hgs") |
| 7 | Quantity and unit missing | 7 | "1 lt Vanilla soy milk" → "we vanilla soy milk" | Quantity lost from the crop or misread |
| 8 | Name and quantity off | 5 | "carrots - 1 kg" → "giloumots -91 kg" | Recognition |
| 9 | Quantity digits misread | 4 | "Mango - 5 kg" → "Mango 95kg." | Recognition of digits |
| 10 | Quantity misread, unit missing | 3 | "Apple - 4 kg" → "Apple . \" 1.139 ." | Recognition |

Errors 1 and 2 (126 together) are about **finding lines**. Errors 3 to 10 are
almost all about **reading handwriting**. The parser contributes almost nothing.

## The 11 confidently-wrong items

Every one has the right name but a wrong or missing quantity:

| File | Truth | Model reading | Parsed | Conf. |
|---|---|---|---|---:|
| 24381.pdf | Mango - 5 kg | 4 . Mango 95kg. | mango, 95, kg | 0.74 |
| 24381.pdf | Pears - 1/2 kg | 5 . Peans-- " | peas, –, – | 0.45 |
| IMG20261212170052.heic | 1 lt Vanilla soy milk | we vanilla soy milk | vanilla soy milk, –, – | 0.77 |
| Scanned_20261212-1444-01.jpg | Butter - 1/2 kg | Butter - 4/2kg | butter, 2, kg | 0.77 |
| Scanned_20261212-1444-01.jpg | Apple - 4 kg | 9 . Apple . " 1.139 . | apple, 1.139, – | 0.63 |
| Scanned_20261212-1444-02.jpg | TAMARIND - 250 g | Tamarind " " 25 | tamarind, 25, – | 0.68 |
| Scanned_20261212-1444-02.jpg | RASAM POWDER - 100 g | Rasam powder . | rasam powder, –, – | 0.75 |
| WhatsApp … 3.19.41 PM.jpeg | OATS - 500 g | Oats - 50. | oats, 50, – | 0.58 |
| WhatsApp … 3.19.41 PM.jpeg | white egg - 12 pc | white . egg - | white egg, –, – | 0.75 |
| list.png | Butter - 1/2 kg | Butter - 12 kg | butter, 12, kg | 0.89 |
| list.png | Cardamom - 50 g | Cardamom 250 g | cardamom, 250, g | 0.51 |

The flag checks the name and the overall confidence, but **not whether the
quantity is believable**. Two patterns: digits misread with confidence (½ read
as "12" or "4/2"; 5 → 95), and quantities missing from the crop. Candidate
rules, **not applied** because each would be one more threshold fitted to the
same 15 DEV pages:

- flag on the least-confident token: its median is 0.57 for correct items and
  0.26 for wrong ones, so it separates them;
- flag a number with no unit when the number is large or has decimals
  ("25", "50.", "1.139");
- flag a line that ends in a dangling dash ("white . egg -").

Each would raise the review rate. Your call whether to try them.

## Limits of these results

- Labels and boxes are drafts. Loose draft boxes, especially on HEIC and PDF
  pages, make some items count as "missed" plus "extra" when the right line was
  actually found. Proofreading the boxes will move errors 1 and 2.
- 12 list families, unknown writers, many repeated lists. These are DEV
  diagnostics, not a claim about handwriting the system has never seen.
- The lexicon is generic but still small (about 300 entries). A name outside it
  is flagged even when read correctly. That costs review effort, not accuracy.

## Heads-up for the next step (Phase 6 decision gate)

The brief allows fine-tuning only if (a) item accuracy is below your target,
(b) recognition, rather than layout or parsing, is the proven bottleneck, and
(c) there are lists from at least ~10 different writers outside TEST. Today
(b) is only half true, because line finding causes as many errors as reading,
and (c) is not met: all writers are unknown and the 20 files repeat lists. So
the gate currently says **do not fine-tune**. The base-vs-large model
comparison you deferred is now meaningful, because item accuracy exists to
compare on.

## Reproduce

```sh
.venv/bin/python -m pytest -q                       # 61 tests
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python eval.py \
    --split dev --pipeline layout --allow-unverified --out results/phase5/<new>.json
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python eval.py \
    --split dev --pipeline layout --allow-unverified --no-name-snap --out results/phase5/<new>.json
.venv/bin/python tools/report_phase5.py
```

- Final results: `results/phase5/structured_dev.json` and
  `structured_dev_nosnap.json`, each with a timestamped copy. The first pass is
  kept in `results/phase5/first_pass/` so the before/after can be traced.
- New tests in `tests/test_parser.py` cover both word orders, all fraction
  forms, multipliers, unit slips, numbering noise, bracket handling, plural-safe
  and length-safe snapping, and the review flag.
- Everything ran inside `.venv` on the cached base model, offline. No new
  packages and no model downloads. TEST was not evaluated.

## Still outstanding

1. **Proofread `ground_truth/` and set `"verified": true`.** Every number here
   rests on draft labels until you do.
2. Decide on the optional quantity-plausibility flag rules above.
3. Phase 6 gate and, if you want it, the base-vs-large comparison (about a
   1.5 GB download; I will ask before downloading).
4. TEST stays locked until Phase 7, run once.
