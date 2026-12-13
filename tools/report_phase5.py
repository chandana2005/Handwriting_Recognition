# =============================================================================
# FILE: tools/report_phase5.py
# PURPOSE: Analyses the saved Phase 5 DEV results (item parsing, with and without
#          the lexicon snap) and prints Markdown tables for the Phase 5 report:
#          overall and per-capture scores, how well the needs_review flag works,
#          and the ten most common error types. It never runs OCR or touches TEST.
# WHEN TO RUN: When you need the Phase 5 numbers again, after results/baseline.json
#          and results/phase5/structured_dev*.json exist. It only prints to the
#          screen; copy the output into the report by hand. It writes no files.
#          macOS:   .venv/bin/python tools/report_phase5.py
#          Windows: .venv\Scripts\python.exe tools\report_phase5.py
#          Its analyse function is also used by tools/compare_models.py.
# MAIN PARTS: pct, load, classify, analyse, main
# =============================================================================
"""Analyse saved Phase 5 DEV evaluations. Never runs OCR or touches TEST."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_environment import configure_environment
ROOT = configure_environment()
from eval import match_boxes, item_equal, normalise  # noqa: E402


# -----------------------------------------------------------------------------
# pct(v)
# Summary: Turns a fraction such as 0.25 into "25.0%", or "N/A" when missing.
# Returns: A text string.
# -----------------------------------------------------------------------------
def pct(v):
    return 'N/A' if v is None else f'{v * 100:.1f}%'


# -----------------------------------------------------------------------------
# load(name)
# Summary: Reads a JSON file given by its path relative to the project folder.
# Returns: The parsed JSON (usually a dict of saved results).
# -----------------------------------------------------------------------------
def load(name):
    return json.loads((ROOT / name).read_text())


# -----------------------------------------------------------------------------
# classify(truth, pred)
# Summary: Describes in words how a predicted item differs from its true item,
#          for example "name + quantity missing".
# How it works:
#   1. Compares the names after eval.normalise; adds "name" if they differ.
#   2. Compares quantities (allowing a tiny rounding gap); if they differ, adds
#      "quantity missing", "quantity extra" or "quantity value".
#   3. Compares units; if they differ, adds "unit missing", "unit extra" or
#      "unit <true>-><predicted>".
#   4. Joins the parts found with " + ".
# Returns: A text label (empty if nothing differs).
# -----------------------------------------------------------------------------
def classify(truth, pred):
    """Name the way one matched item is wrong, most specific first."""
    wrong = []
    if normalise(truth['name']) != normalise(pred.get('name') or ''):
        wrong.append('name')
    a, b = truth['quantity'], pred.get('quantity')
    if not ((a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-8)):
        wrong.append('quantity missing' if b is None else 'quantity extra' if a is None else 'quantity value')
    if truth['unit'] != pred.get('unit'):
        tu, pu = truth['unit'], pred.get('unit')
        wrong.append('unit missing' if pu is None else 'unit extra' if tu is None else f'unit {tu}->{pu}')
    return ' + '.join(wrong)


# -----------------------------------------------------------------------------
# analyse(result)
# Summary: Goes through one saved evaluation and counts error types and how the
#          needs_review flag lines up with right and wrong items.
# How it works:
#   1. For each page, loads the answer key, drops crossed-out items and converts
#      true boxes to 0-1 fractions of the image size.
#   2. Pairs true and predicted boxes with eval.match_boxes.
#   3. For each pair with a non-uncertain true item, checks correctness with
#      eval.item_equal, counts it under (correct?, flagged?), and if wrong counts
#      its error type from classify, keeping the first example of each type.
#   4. Counts non-uncertain true items with no paired box as "missed (no box
#      found)" and predicted boxes with no pair as "extra box (no true item)".
# Returns: (errors, examples, flag): error-type counts, one example per type as
#          (file, true item, prediction), and counts keyed by (correct, flagged).
# -----------------------------------------------------------------------------
def analyse(result):
    errors = Counter()
    examples = {}
    flag = Counter()  # (correct?, flagged?)
    for page in result['pages']:
        label = json.loads((ROOT / page['ground_truth']).read_text())
        truth = [t for t in label['items'] if not t.get('excluded', False)]
        predicted = page['prediction'].get('items', [])
        width, height = label['image_size']
        gt_boxes = [[t['box'][0] / width, t['box'][1] / height, t['box'][2] / width, t['box'][3] / height] for t in truth]
        pairs = match_boxes(gt_boxes, [p['box_normalised'] for p in predicted])
        matched_t = {i for i, _ in pairs}
        matched_p = {j for _, j in pairs}
        for i, j in pairs:
            t, p = truth[i], predicted[j]
            if t.get('uncertain'):
                continue
            correct = item_equal(t, p)
            flag[(correct, bool(p.get('needs_review')))] += 1
            if not correct:
                kind = classify(t, p)
                errors[kind] += 1
                examples.setdefault(kind, (page['file'], t, p))
        for i, t in enumerate(truth):
            if i not in matched_t and not t.get('uncertain'):
                errors['missed (no box found)'] += 1
                examples.setdefault('missed (no box found)', (page['file'], t, None))
        for j, p in enumerate(predicted):
            if j not in matched_p:
                errors['extra box (no true item)'] += 1
                examples.setdefault('extra box (no true item)', (page['file'], None, p))
    return errors, examples, flag


# -----------------------------------------------------------------------------
# main()
# Summary: Prints the Phase 5 analysis as Markdown.
# How it works:
#   1. Loads the baseline result and the two Phase 5 results (parse with lexicon
#      snap, and parse only without snap).
#   2. Prints an overall table: item accuracy, needs-review rate, accuracy of
#      unflagged items, CER and box recall for all three.
#   3. Prints a per-capture table for the parse + snap result.
#   4. For both Phase 5 results, uses analyse to print flag quality: false alarms
#      on correct items, errors caught, and confidently wrong items.
#   5. For parse + snap, also prints the ten most frequent error types with one
#      example each.
# Returns: Nothing; prints the tables to the screen.
# -----------------------------------------------------------------------------
def main():
    baseline = load('results/baseline.json')
    snap = load('results/phase5/structured_dev.json')
    nosnap = load('results/phase5/structured_dev_nosnap.json')
    m = lambda r: r['overall']['metrics']
    out = ['## Overall DEV (provisional)', '',
           '| Pipeline | Item accuracy | Needs review | Accuracy of unflagged | CER | Box recall |',
           '|---|---:|---:|---:|---:|---:|']
    for label, r in [('Baseline (teammate code)', baseline), ('Phase 5, parse only (no snap)', nosnap),
                     ('Phase 5, parse + lexicon snap', snap)]:
        x = m(r)
        out.append(f"| {label} | {pct(x['item_accuracy'])} | {pct(x['needs_review_rate'])} | "
                   f"{pct(x['unflagged_item_accuracy'])} | {pct(x['cer'])} | {pct(x['segmentation_recall'])} |")
    out += ['', '## By capture (parse + snap)', '',
            '| Capture | Pages | Item accuracy | Needs review | Accuracy of unflagged |', '|---|---:|---:|---:|---:|']
    for cap, data in snap['by_capture'].items():
        x = data['metrics']
        out.append(f"| {cap} | {data['pages']} | {pct(x['item_accuracy'])} | {pct(x['needs_review_rate'])} | "
                   f"{pct(x['unflagged_item_accuracy'])} |")
    for title, r in [('parse + snap', snap), ('parse only', nosnap)]:
        errors, examples, flag = analyse(r)
        wrong = flag[(False, True)] + flag[(False, False)]
        right = flag[(True, True)] + flag[(True, False)]
        out += ['', f'## Flag quality ({title}), matched non-uncertain items, pooled', '',
                f'- Correct items: {right}; of these flagged: {flag[(True, True)]} '
                f'({pct(flag[(True, True)] / right if right else None)} false alarms).',
                f'- Wrong items: {wrong}; of these flagged: {flag[(False, True)]} '
                f'({pct(flag[(False, True)] / wrong if wrong else None)} of errors caught).',
                f'- Wrong but NOT flagged (confidently wrong): {flag[(False, False)]}.']
        if title == 'parse + snap':
            out += ['', '## Ten most frequent errors (parse + snap, pooled counts)', '',
                    '| # | Error | Count | Example (file: truth → prediction) |', '|---:|---|---:|---|']
            for rank, (kind, count) in enumerate(errors.most_common(10), 1):
                file, t, p = examples[kind]
                truth = f"\"{t['raw']}\"" if t else '—'
                pred = (f"\"{p['raw']}\" → ({p.get('name')!r}, {p.get('quantity')}, {p.get('unit')!r})"
                        if p else '—')
                out.append(f'| {rank} | {kind} | {count} | {file}: {truth} → {pred} |')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
