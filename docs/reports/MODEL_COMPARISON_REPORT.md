# Base vs large TrOCR model, DEV comparison — 13 December 2026

**Provisional: DEV split only, unverified draft labels. TEST was not touched.**

## Answer

**Use `trocr-large-handwritten`.** It raises item accuracy (name, quantity and
unit all right) from **22.9% to 31.5%** on DEV, for about twice the reading time.
The brief's rule is to keep the larger model only if it *clearly* wins for the
extra cost. It does:

- 7 of the 8 DEV list groups improve; 1 gets worse;
- on the same 230 true items, 33 are right only with large and 13 only with base;
- resampling the 8 groups gives a 95% interval of **+2.7 to +15.5 points** for
  the gain, so the improvement is not explained by chance on this data.

## What was compared

Both runs used **identical code** (same code hash `f8536eacc812`): same pages,
same line boxes, same orientation decisions on every page, same parser and
lexicon, greedy decoding. The only difference is the recognition model:

| | Base (current) | Large |
|---|---|---|
| Model | `microsoft/trocr-base-handwritten` | `microsoft/trocr-large-handwritten` |
| Pinned revision | `eaacaf45…` | `e68501f4…` |
| Size | 334M parameters, ~1.3 GB | 558M parameters, ~2.2 GB |
| Speed (this Mac, CPU, warm, 38 lines) | 0.50 s per line | **0.98 s per line** |

## Results (DEV)

| | Base | Large | Change |
|---|---:|---:|---:|
| **Item accuracy** | 22.9% | **31.5%** | **+8.6** |
| Items flagged for review | 71.7% | 60.6% | −11.2 (less checking) |
| Accuracy of unflagged items | 61.3% | 62.7% | +1.5 |
| Errors caught by the flag | 90.5% | 88.5% | −2.0 |
| Confidently wrong items | 11 | 11 | same |
| Character error rate | 44.0% | 39.5% | −4.5 |
| Word error rate | 86.1% | 82.0% | −4.1 |
| Line-finding recall / precision | 70.9% / 68.1% | 70.9% / 68.1% | unchanged |

| Capture | Base item acc. | Large item acc. |
|---|---:|---:|
| scan | 27.9% | **40.1%** |
| pdf | 14.4% | **26.0%** |
| photo | 18.1% | **22.4%** |
| heic | 6.2% | 0.0% |
| rotated (HEIC) | 12.5% | 0.0% |

| List group | Base | Large |
|---|---:|---:|
| rice_vegetables | 18.2% | 45.5% |
| fruit_variants | 17.0% | 34.4% |
| bulk_staples_variants | 27.1% | 35.0% |
| produce_names | 42.9% | 50.0% |
| rice_pantry | 11.8% | 17.6% |
| milk_names_variants | 50.0% | 55.0% |
| pantry_extras_variants | 10.0% | 14.6% |
| soy_milk_variants (the HEIC photos) | 6.2% | 0.0% |

Typical large-model wins: "Apples - 1 kg" read as "supplies - to" by base and
correctly by large; "Kinki" → "Kiwi", "Carmots" → "Carrots", "Barranas" →
"Bananas", "Floney" → "Honey".

## The one exception: the HEIC phone photos

Large does worse on the two HEIC photos (one list group, 19 items). This was
checked: orientation and line boxes are identical for both models, so it is the
reading itself. The two models trade small wins and losses there (large gets
"500g ginger" and "500g garlic"; base gets "1kg tomato"). The 6.2% → 0% drop is
one item. Large's higher error rate on these pages comes mostly from inventing
long text on junk boxes that are not items ("the other projects the other c").
On a sample this small, it is a reason to watch phone photos, not to reject the
model.

## Cost of switching

- Reading is about twice as slow on CPU: roughly 20 s instead of 10 s for a
  20-item list on this Mac. A GPU would make both much faster.
- 2.2 GB of disk (already downloaded into `.venv/cache`) and more memory.
- The review flag behaves the same: 11 confidently-wrong items either way, all
  quantity misreads (see PHASE5_REPORT.md).

## What else would raise accuracy, in order of likely payoff

These are recommendations, not measured results:

1. **Line finding** is now the biggest single loss (126 of the errors: 71 extra
   boxes and 55 missed items). Proofreading the draft boxes will show how much
   of that is real and how much is loose labelling.
2. **The quantity-plausibility review rules** in PHASE5_REPORT.md would not
   raise accuracy, but would stop most confidently-wrong items going out
   unflagged.
3. **Beam search** (reading several candidate texts instead of one) is allowed
   by the brief with a fixed beam count. It often helps TrOCR a little, but makes
   it slower again. Untested.
4. **Fine-tuning** stays ruled out by the Phase 6 gate until there are lists
   from about 10 different writers.

## Reproduce

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python eval.py --split dev --pipeline layout --allow-unverified --out results/phase5b/<base>.json
.venv/bin/python eval.py --split dev --pipeline layout --allow-unverified \
    --model-name microsoft/trocr-large-handwritten \
    --model-revision e68501f437cd2587ae5d68ee457964cac824ddee --out results/phase5b/<large>.json
.venv/bin/python tools/compare_models.py results/phase5b/base_dev.json results/phase5b/large_dev.json --names base large
```

Changes made for this comparison: `eval.py` accepts `--model-name` and
`--model-revision` (both required together, so the revision is always pinned)
and records the model actually used. The orientation cache key now includes the
model, so a different model never reuses another model's orientation decisions.
Result files now record the real recognition settings (`max_new_tokens` 64,
`max_aspect` 8, `batch_size` 8). Since Phase 4 they had wrongly said 128.

## Settings tuning for the large model (13 December 2026)

Large became the default. Two settings were then re-checked on DEV, with this
rule fixed **before** the runs: keep a change only if item accuracy rises, more
list groups improve than get worse, and the extra time is reasonable. All three
runs share code hash `cea14a9577d1`; only the setting differs.

| Run | Item accuracy | Groups better / worse | CER | Time (DEV) | Decision |
|---|---:|---|---:|---:|---|
| A. Large, greedy, wide-line splitting on | 31.5% | — | 39.5% | 8:39* | previous default |
| B. Large, beam search (4 readings) | 30.4% | 2 / 2 | 51.3% | 14:33 | **rejected**: no gain, slower, invents more text |
| C. Large, greedy, splitting **off** | 31.7% | 2 / 1 | **35.2%** | 4:39 | **adopted** |

\* Run A also rebuilt the orientation cache for the new model, so its time is
not comparable with C's.

Turning splitting off is a tie on item accuracy (bootstrap interval −0.9 to +1.4
points), but the large model reads raw text clearly better without it,
especially on phone photos (HEIC CER 58.5% → 31.0%, rotated 87.4% → 37.8%). The
splitting code stays (`recognition.SPLIT_ASPECT`, `--max-aspect 8`) because it
helped the base model.

**Retraining (true fine-tuning) was not done.** The brief allows it only with
lists from about 10 different writers. These 20 files have unknown writers and
repeat the same lists, so retraining would memorise them and do worse on new
handwriting. It would also train on labels that have not been proofread.

Results: `results/tuning_large/A_default.json`, `B_beams4.json`, `C_nosplit.json`.
