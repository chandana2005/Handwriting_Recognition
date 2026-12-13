# =============================================================================
# FILE: tools/compare_models.py
# PURPOSE: Compares two saved DEV evaluation results (for example trocr-base vs
#          trocr-large) and prints Markdown tables of the differences, without
#          running OCR. It shows overall, per-capture and per-group changes, a
#          bootstrap interval, and which individual items each one got right.
# WHEN TO RUN: After eval.py has saved two DEV results you want to compare. Paths
#          are relative to the project folder. For example:
#          macOS:   .venv/bin/python tools/compare_models.py results/a.json results/b.json --names base large
#          Windows: .venv\Scripts\python.exe tools\compare_models.py results/a.json results/b.json --names base large
#          It only prints to the screen; it writes no files.
# MAIN PARTS: pct, per_item, bootstrap, main
# =============================================================================
"""Compare two saved DEV evaluations (e.g. trocr-base vs trocr-large).

Reads saved results only; never runs OCR or touches TEST. Besides the averages
it reports paired evidence, because with 8 DEV list groups a small difference in
the mean can be noise: per-group deltas, and per-item wins and losses on the
same true items.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_environment import configure_environment
ROOT = configure_environment()
from eval import match_boxes, item_equal  # noqa: E402
from tools.report_phase5 import analyse  # noqa: E402

KEYS = ('item_accuracy', 'unflagged_item_accuracy', 'needs_review_rate', 'cer', 'wer',
        'segmentation_recall', 'segmentation_precision')


# -----------------------------------------------------------------------------
# pct(v)
# Summary: Turns a fraction such as 0.873 into a percentage string like "87.3%",
#          or "N/A" when the value is missing.
# Returns: A text string.
# -----------------------------------------------------------------------------
def pct(v):
    return 'N/A' if v is None else f'{v * 100:.1f}%'


# -----------------------------------------------------------------------------
# per_item(result)
# Summary: For one saved evaluation, records whether each true item in the answer
#          key was read correctly, so two results can be compared item by item.
# How it works:
#   1. For each page in the result, loads its answer-key JSON and keeps only the
#      items that are not crossed out (excluded).
#   2. Converts the true boxes to 0-1 fractions of the image size so they line up
#      with the predicted boxes.
#   3. Pairs true boxes with predicted boxes using eval.match_boxes.
#   4. Skips items marked uncertain; for the rest, checks with eval.item_equal
#      whether the paired prediction matches (no pair counts as wrong).
# Returns: A dict keyed by (file, page, item id) whose value is
#          (correct?, true raw text, predicted raw text or None).
# -----------------------------------------------------------------------------
def per_item(result):
    """{(page key, true item id): correct?} for matched, non-uncertain items."""
    out = {}
    for page in result['pages']:
        label = json.loads((ROOT / page['ground_truth']).read_text())
        truth = [t for t in label['items'] if not t.get('excluded', False)]
        predicted = page['prediction'].get('items', [])
        width, height = label['image_size']
        boxes = [[t['box'][0] / width, t['box'][1] / height, t['box'][2] / width, t['box'][3] / height] for t in truth]
        matched = dict(match_boxes(boxes, [p['box_normalised'] for p in predicted]))
        for i, t in enumerate(truth):
            if t.get('uncertain'):
                continue
            j = matched.get(i)
            out[(page['file'], page['page'], t['id'])] = (j is not None and item_equal(t, predicted[j]), t['raw'],
                                                          predicted[j]['raw'] if j is not None else None)
    return out


# -----------------------------------------------------------------------------
# bootstrap(deltas, rounds=10000, seed=0)
# Summary: Estimates a 95% range for the average per-group difference, to show
#          whether a change could just be noise from having few groups.
# How it works:
#   1. Starts a random number generator with a fixed seed so results repeat.
#   2. Many times (rounds), picks the same number of group deltas at random with
#      replacement and takes their mean.
#   3. Sorts all these means and reads off the 2.5% and 97.5% points.
# Returns: A (low, high) pair of fractions.
# -----------------------------------------------------------------------------
def bootstrap(deltas, rounds=10000, seed=0):
    """95% interval for the mean group delta, resampling groups."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(deltas) for _ in deltas) / len(deltas) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


# -----------------------------------------------------------------------------
# main()
# Summary: Reads the two result files named on the command line and prints a
#          Markdown comparison of them.
# How it works:
#   1. Reads arguments: result A, result B and optional --names for the labels.
#   2. Prints an overall table of the main metrics (item accuracy, needs-review
#      rate, CER, WER, box recall/precision) with the change from A to B.
#   3. Prints item accuracy and CER for each capture type (photo, scan, etc.).
#   4. Prints item accuracy per list group, counts groups better/worse/equal, and
#      adds the bootstrap 95% interval of the mean group change.
#   5. Uses per_item on both results to count items right only with A, only with
#      B, or with both, and lists up to eight examples of each kind.
#   6. Uses analyse from tools/report_phase5.py to report, for each result, how
#      many errors the needs_review flag caught and how many were confidently wrong.
# Returns: Nothing; prints the report to the screen.
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--names', nargs=2, default=['A', 'B'])
    args = ap.parse_args()
    a, b = (json.loads((ROOT / p).read_text()) for p in (args.a, args.b))
    na, nb = args.names
    out = [f'| DEV overall | {na} | {nb} | Δ |', '|---|---:|---:|---:|']
    for k in KEYS:
        x, y = a['overall']['metrics'][k], b['overall']['metrics'][k]
        d = 'N/A' if x is None or y is None else f'{(y - x) * 100:+.1f}'
        out.append(f'| {k} | {pct(x)} | {pct(y)} | {d} |')
    out += ['', f'| Capture | {na} item acc | {nb} item acc | {na} CER | {nb} CER |', '|---|---:|---:|---:|---:|']
    for cap in a['by_capture']:
        x, y = a['by_capture'][cap]['metrics'], b['by_capture'][cap]['metrics']
        out.append(f"| {cap} | {pct(x['item_accuracy'])} | {pct(y['item_accuracy'])} | {pct(x['cer'])} | {pct(y['cer'])} |")
    out += ['', f'| Group | {na} item acc | {nb} item acc | Δ |', '|---|---:|---:|---:|']
    deltas = []
    for g in a['overall']['by_group']:
        x, y = a['overall']['by_group'][g]['item_accuracy'], b['overall']['by_group'][g]['item_accuracy']
        deltas.append(y - x)
        out.append(f'| {g} | {pct(x)} | {pct(y)} | {(y - x) * 100:+.1f} |')
    lo, hi = bootstrap(deltas)
    better = sum(d > 1e-9 for d in deltas)
    worse = sum(d < -1e-9 for d in deltas)
    out += ['', f'Groups better with {nb}: {better}; worse: {worse}; equal: {len(deltas) - better - worse}. '
                f'Bootstrap 95% interval of the mean group delta: {lo * 100:+.1f} to {hi * 100:+.1f} points.']
    ia, ib = per_item(a), per_item(b)
    common = ia.keys() & ib.keys()
    only_a = [k for k in common if ia[k][0] and not ib[k][0]]
    only_b = [k for k in common if ib[k][0] and not ia[k][0]]
    out += ['', f'Paired items ({len(common)} true items): right only with {na}: {len(only_a)}; '
                f'right only with {nb}: {len(only_b)}; right with both: '
                f'{sum(ia[k][0] and ib[k][0] for k in common)}.']
    for title, keys, src in ((f'Right only with {nb}', only_b, ib), (f'Right only with {na}', only_a, ia)):
        out += ['', f'{title} (up to 8):']
        for k in sorted(keys)[:8]:
            other = ia if src is ib else ib
            out.append(f'- {k[0]}: truth "{src[k][1]}"; {nb if src is ib else na} read "{src[k][2]}", '
                       f'{na if src is ib else nb} read "{other[k][2]}"')
    for name, r in ((na, a), (nb, b)):
        _, _, flag = analyse(r)
        wrong = flag[(False, True)] + flag[(False, False)]
        out.append(f'\n{name}: errors caught by flag {pct(flag[(False, True)] / wrong if wrong else None)}; '
                   f'confidently wrong {flag[(False, False)]}.')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
