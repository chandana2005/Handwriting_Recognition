# Handwritten Shopping-List Reader

Turns a photo, scan or PDF of a **handwritten shopping list** into a structured list of items:

```
"Rice - 5 kg"   →   name: rice   quantity: 5   unit: kg   needs_review: false
```

- Every item keeps the model's original reading (`raw`), so nothing is silently changed.
- Items the reader is unsure about are flagged `needs_review`, for a person to check.
- It runs offline on an ordinary laptop CPU. The only download is the model, once, at set-up.
- It works on **macOS and Windows** (Linux works like macOS).

**Use it when** you want to digitise handwritten grocery lists and are happy to check the flagged items by hand. It isn't yet accurate enough to run unattended; see [Project status](#project-status-and-what-to-improve) at the end.

---

## 1. Set-up (first time only)

You need **Python 3.13** (developed and tested with 3.13.6) and about **5 GB of free disk space**: the packages take about 2.5 GB and the model about 2.2 GB.

The project always runs with its own Python environment in the folder `.venv`. The scripts refuse to run with any other Python, so packages and the model stay inside the project.

### macOS / Linux (Terminal)

```bash
cd path/to/handwriting_ocr_project
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python smoke_test.py        # first run downloads the model (~2.2 GB)
```

### Windows (PowerShell or Command Prompt)

```powershell
cd path\to\handwriting_ocr_project
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe smoke_test.py   # first run downloads the model (~2.2 GB)
```

Notes:

- **No "activate" step is needed.** Every command calls the project's Python directly. This also avoids the PowerShell "scripts are disabled" error.
- **Don't copy `.venv` between computers or operating systems.** Create it fresh on each machine.
- **NVIDIA GPU (optional, Windows/Linux):** install the CUDA build of PyTorch, using the command from <https://pytorch.org>, *before* `requirements.txt`. The code picks the GPU automatically. Everything also works on CPU.
- **Exact versions:** `requirements.lock.txt` lists the exact versions used on the development Mac. Install it instead of `requirements.txt` if you need an identical set-up.
- **Shortcut:** `setup_project.py` installs the packages, refreshes the lock file and runs the smoke test in one go.
- **Windows status:** the current code was developed and tested on macOS. The Windows steps are the standard equivalents and haven't been re-tested since the latest changes.

---

## 2. Test it yourself (is it working as intended?)

Run these four checks in order from the project folder. Each one tells you something different.

| # | What it checks | macOS / Linux | Windows | What a pass looks like |
|---|---|---|---|---|
| 1 | Set-up: packages installed, model loads | `.venv/bin/python smoke_test.py` | `.venv\Scripts\python.exe smoke_test.py` | Finishes without errors and writes `outputs/phase0/smoke.json`. |
| 2 | Logic: parser, layout, splitting and scoring rules (no model, ~2 s) | `.venv/bin/python -m pytest -q` | `.venv\Scripts\python.exe -m pytest -q` | `87 passed`. |
| 3 | One real list, checked against its answer key (~1 min) | `.venv/bin/python read_list.py "Handwritten Dataset/list.png" --check` | `.venv\Scripts\python.exe read_list.py "Handwritten Dataset\list.png" --check` | A list of items, then ✓/✗ per item. Currently **33 of 38 (87%)** fully right on this page. |
| 4 | Overall accuracy on all practice pages (~5 min) | `.venv/bin/python eval.py --split dev --allow-unverified --out results/my_run.json` | `.venv\Scripts\python.exe eval.py --split dev --allow-unverified --out results\my_run.json` | The last line shows `"item_accuracy": 0.364...`, matching the current best run (36.4%). |

After step 4, compare your run with the current best:
`.venv/bin/python tools/compare_models.py results/line_split/S2_final.json results/my_run.json` (Windows: `.venv\Scripts\python.exe tools\compare_models.py results\line_split\S2_final.json results\my_run.json`). If nothing in the code changed, every difference should be 0.

Notes:

- `eval.py` refuses to overwrite a result, so choose a new `--out` name each time.
- After code changes, the first run of step 3 or 4 takes a few minutes longer while the page-orientation cache rebuilds.
- `read_list.py` refuses the sealed TEST pages (for example `list1.png`). Those are read only once, by the final evaluation.

## 3. Everyday commands

Only the path to Python differs between the two systems:

| Task | macOS / Linux | Windows |
|---|---|---|
| Read any list | `.venv/bin/python read_list.py "path/to/list.jpg"` | `.venv\Scripts\python.exe read_list.py "path\to\list.jpg"` |
| Read a list and save the full result | `.venv/bin/python read_list.py "path/to/list.jpg" --out outputs/list.json` | `.venv\Scripts\python.exe read_list.py "path\to\list.jpg" --out outputs\list.json` |
| Check the set-up works | `.venv/bin/python smoke_test.py` | `.venv\Scripts\python.exe smoke_test.py` |
| Run the automated tests (~2 s, no model needed) | `.venv/bin/python -m pytest -q` | `.venv\Scripts\python.exe -m pytest -q` |
| Measure accuracy on the practice set (~5 min) | `.venv/bin/python eval.py --split dev --allow-unverified --out results/my_run.json` | `.venv\Scripts\python.exe eval.py --split dev --allow-unverified --out results\my_run.json` |
| Compare two runs | `.venv/bin/python tools/compare_models.py results/line_split/S2_final.json results/my_run.json` | `.venv\Scripts\python.exe tools\compare_models.py results\line_split\S2_final.json results\my_run.json` |
| Rebuild the answer-key review page | `.venv/bin/python tools/build_review.py` | `.venv\Scripts\python.exe tools\build_review.py` |

### Use it from your own Python code

```python
from project_environment import configure_environment
configure_environment()                      # keep caches inside .venv
from handwriting_ocr import HandwritingOCR

ocr = HandwritingOCR()
result = ocr.recognize("Handwritten Dataset/list.png")      # PNG, JPEG, HEIC or PDF
for page in result.get("pages", [result]):                  # a PDF can have several pages
    for item in page["items"]:
        print(item["name"], item["quantity"], item["unit"], item["needs_review"])
```

Each item contains:

| Field | Meaning |
|---|---|
| `raw` | Exactly what the model read. |
| `name`, `quantity`, `unit` | The structured item. The unit is one of kg, g, l, ml, pcs, pack, bundle, dozen, bottle, or empty. |
| `needs_review` | Whether a person should check it. |
| `confidence` | The model's confidence, from 0 to 1. |
| `struck` | Whether the line looks crossed out. |
| `box`, `box_normalised` | Where the item is on the page. |
| `split_from` | Present only when one written line held two items: the original whole-line reading. |

---

## 4. How it works

1. **Open the page** (`loaders.py`). Reads PNG, JPEG, HEIC or PDF, and turns the page upright.
2. **Clean the page** (`layout.py`). Removes ruled lines, shadows and specks.
3. **Find the items** (`layout.py`). Finds columns, then boxes each written line.
4. **Split fused lines** (`line_split.py`). If one box holds two items side by side, it becomes two.
5. **Read each box** (`recognition.py`). Uses Microsoft's TrOCR-large handwriting model.
6. **Understand the reading** (`parser.py` + `grocery_lexicon.py`). Splits it into name, quantity and unit, and corrects near-miss grocery spellings.
7. **Flag doubtful items** (`parser.py`). A low-confidence reading, a crossed-out line, an unknown name or a quantity of zero all set `needs_review`.

`handwriting_ocr.py` runs these steps in order. `eval.py` measures how well they work.

---

## 5. What every file and folder does

### Main code: the pipeline

| File | Purpose |
|---|---|
| `read_list.py` | **Try it from the terminal.** Reads a list and prints the items; `--check` compares them with the answer key (practice pages only); `--out` saves JSON. |
| `handwriting_ocr.py` | **Start here (for code).** `HandwritingOCR().recognize(path)` runs the whole pipeline and returns the items. |
| `loaders.py` | Opens images, iPhone HEIC photos and PDF pages (at 220 dpi). Fixes phone-photo rotation. Shrinks pages to at most 1600 px. |
| `layout.py` | Cleans the page, finds columns, boxes each written line, and blanks out neighbouring lines' ink before reading. |
| `line_split.py` | Splits a box holding two side-by-side items, only when each half is a complete item. |
| `recognition.py` | Sends the boxes to TrOCR in batches, returns text with a confidence score, and detects crossed-out lines. |
| `parser.py` | Turns "Rice - 5 kg" into name / quantity / unit. Handles fractions (½, 1/2), list numbers and ticks. Decides `needs_review`. |
| `grocery_lexicon.py` | About 300 common grocery names, used to correct near misses ("Tamerind" → "tamarind"). It never contains answer-key items. |
| `reference_ocr.py` | The teammate's original code, kept unchanged as the baseline that improvements are compared against. |
| `project_environment.py` | Makes every script use `.venv` and keeps the model and caches inside `.venv/cache/`. |

### Settings and set-up

| File | Purpose |
|---|---|
| `ocr_config.json` | Which recognition model to use, pinned to an exact version so results are repeatable. |
| `requirements.txt` | The packages the pipeline needs. Works on macOS and Windows. |
| `requirements.lock.txt` | The exact package versions on the development machine. |
| `requirements-math.txt` | Optional, separate maths-formula reader (TexTeller). Install it only in a separate `.venv_math`. Not used for shopping lists. |
| `setup_project.py` | One command: installs packages, refreshes the lock file and runs the smoke test. |
| `smoke_test.py` | Quick health check that the model loads and reads a sample page. Writes to `outputs/phase0/`. |
| `.gitignore` | Keeps environments, caches, run outputs and the private dataset out of version control. |
| `.vscode/settings.json` | Points VS Code at the project's `.venv` Python (macOS path). On Windows, pick `.venv\Scripts\python.exe` in VS Code instead. |

### Measuring accuracy

| File / folder | Purpose |
|---|---|
| `eval.py` | Scores the pipeline against the answer key. It never overwrites a result, records a fingerprint of the code used, and refuses to touch the sealed TEST set without `--final`. |
| `manifest.csv` | One row per page: its list group, capture type (photo, scan, pdf, heic), whether it is rotated, and whether it is DEV (practice) or TEST (sealed exam). |
| `split_lock.json` | Locks the DEV/TEST split so it can't be changed quietly. |
| `ground_truth/` | The answer key: one JSON file per page, with the correct items and their boxes. `ground_truth/README.md` explains the format and how to proofread. **Not yet proofread.** |
| `tests/test_parser.py` | Checks the name / quantity / unit parser on many written forms. |
| `tests/test_loaders_layout.py` | Checks file loading (PDF, HEIC, rotation) and the line-boxing rules. |
| `tests/test_line_split.py` | Checks when a line is, and isn't, split in two. |
| `tests/test_evaluation.py` | Checks the scoring, the box matching and the TEST lock. |
| `tools/compare_models.py` | Compares two saved runs fairly: per-group changes, items won and lost, and a confidence interval. |
| `tools/build_review.py` | Builds `results/review/index.html`, a visual page for checking the answer key. |
| `tools/report_phase1.py`, `report_phase23.py`, `report_phase5.py` | Regenerate the numbers behind the matching reports. |
| `tools/draft_labels.py` | One-time script that drafted the answer key. **Don't re-run it**: it would overwrite proofread labels. |

### Results, data and documents

| Folder | Purpose |
|---|---|
| `Handwritten Dataset/` | The original list images and PDFs (20 files, 22 pages). **Read-only**: never edited. |
| `results/` | Every evaluation run, saved as JSON and grouped by step. See the next table. |
| `outputs/` | Files the pipeline writes: smoke-test output (`phase0/`) and saved transcripts. |
| `docs/claudecontext.txt` | The original project brief: goals, rules and phases. |
| `docs/promptplannedearlier.txt` | The step-by-step plan used to build the project. |
| `docs/reports/` | One report per step: what was tried, the measured result and the decision. See section 6. |

Inside `results/`:

| Subfolder / file | Contents |
|---|---|
| `baseline.json` | Score of the teammate's original code: the starting point. |
| `phase23/` | Runs after the page-opening and layout work. |
| `phase5/` | Runs after the parser was added (with and without spelling correction). |
| `phase5b/` | Base vs large model comparison. |
| `tuning_large/` | Settings tried on the large model (beam search, wide-line splitting). |
| `layout_fix/` | Runs for the letter-tail and box fixes. |
| `line_split/` | Runs for the fused-line split. **`S2_final.json` is the current best run.** |
| `review/` | The answer-key review page (`index.html`) and its preview images. |
| `debug/` | Overlay pictures showing the boxes the pipeline drew. |
| `code_snapshots/` | A copy of the code behind each run, so any result can be traced back. |

### Generated automatically (safe to ignore)

| Folder | What it is |
|---|---|
| `.venv/` | The project's Python environment, with the model (~2.2 GB) in `.venv/cache/`. Created during set-up. |
| `__pycache__/`, `.pytest_cache/` | Python and test caches, rebuilt automatically. |

---

## 6. The reports (`docs/reports/`)

Read them in this order to follow the project's history.

| Report | In short |
|---|---|
| `PHASE0_REPORT.md` | Set-up: the environment works and the model runs. |
| `PHASE1_REPORT.md` | Built the answer key and the scoring tool. The original code scored 0% items fully right. |
| `PHASE23_REPORT.md` | Opens PDF/HEIC, turns pages upright, removes ruled lines and finds columns. |
| `PHASE4_REPORT.md` | Batched reading, confidence scores and crossed-out line detection. |
| `PHASE5_REPORT.md` | Added the parser and review flags: 0% → 22.9%. |
| `MODEL_COMPARISON_REPORT.md` | Base vs large model: the large model wins (→ 31.5%). Settings tuned (→ 31.7%). Retraining not advised yet. |
| `LAYOUT_REPORT.md` | Fixed boxes cut wrongly by letter tails, like the "g" in "kg" (→ 36.1%). |
| `LINE_SPLIT_REPORT.md` | Splits lines holding two side-by-side items (→ 36.4%). |

---

## 7. Ground rules for anyone changing the code

- **TEST is sealed.** Tune on DEV only. TEST runs once at the very end (`eval.py --final`) and can't run twice.
- **Measure every change.** Run `eval.py` before and after, then compare with `tools/compare_models.py`. Keep a change only if accuracy rises and no list group gets worse.
- **Keep raw readings.** Flag uncertain items; never hide or overwrite them.
- **Never add answer-key items to `grocery_lexicon.py`.** That would inflate the score.
- **Don't edit `Handwritten Dataset/`** or re-run `tools/draft_labels.py`.

---

## Project status and what to improve

### Where the project stands (13 December 2026)

| Measure (practice set, 15 pages, 230 items) | Result |
|---|---|
| Items read fully right (name + quantity + unit) | **36.4%** (the original code: 0%) |
| Items flagged for review | 57% |
| Accuracy of items *not* flagged | 66.5% |
| Wrong items that get flagged | about 90% |
| By input type | PDF 44%, flatbed scan 40%, phone photo 23%, HEIC photo 0%, sideways page 0% |
| Speed | about 1 second per line on a laptop CPU |

**In one line:** the pipeline is complete from start to finish, and it's honest about its doubts. Most mistakes get flagged. But it gets only about a third of items fully right, so a person still needs to check the flagged half.

The numbers are **provisional** until the answer key is proofread, and the sealed TEST set hasn't been run yet.

### What would improve accuracy

Most important first:

1. **Proofread the answer key** (`ground_truth/`, using `results/review/index.html`). This makes every number trustworthy. It doesn't raise accuracy itself, but nothing else can be judged properly without it.
2. **Collect more lists from more people.** About 10 or more different writers, written the way real users write. This is the biggest single lever: it allows **fine-tuning (retraining) the model** on this kind of handwriting, which usually helps most with misread numbers ("10" read as "io") and units ("kg" read as "leg").
3. **Better phone-photo handling.** Flatten skewed photos (perspective correction), straighten each block of writing separately, and cope with shadows and printed headers. Phone photos are what real users send, and they're currently the weakest input type.
4. **Fix HEIC and sideways pages.** Turning these pages upright is still unreliable. These pages currently score 0%.
5. **A second, number-focused check on quantities.** Most of the confidently wrong items are misread quantities. A sanity rule ("12 kg butter" is unlikely) or a second reading of just the number would catch more of them.
6. **Benchmark other recognisers** through the same `eval.py`. This could include newer open handwriting models, or cloud OCR services such as Azure AI Document Intelligence, Google Cloud Vision or Amazon Textract. Cloud services send images off the device and cost money per page, so weigh privacy and cost.
7. **Grow the grocery word list from real usage**, including regional names (for example, rava and ragi), never from the answer key.

### Features that would make it more useful

- **A command-line tool**, so anyone can run `python -m handwriting_ocr my_list.jpg --out outputs/` without writing code. Already planned.
- **Batch mode**: process a whole folder of lists at once.
- **Export to CSV or Excel**, ready for ordering or inventory systems.
- **A simple review screen**: show only the flagged items next to their image snippets, for quick correction.
- **A small web or API service**, so a phone app or website can send photos and get items back.
- **Support for regional scripts and mixed-language lists** (for example, Tamil or Hindi with English).
- **GPU support by default** for faster processing of large batches.

---

*Scope: transcription and structuring only. The optional maths path (`document_type="math"`, needs TexTeller in a separate `.venv_math`) only transcribes; it doesn't grade or mark anything.*
