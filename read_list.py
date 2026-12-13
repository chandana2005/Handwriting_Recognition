# =============================================================================
# FILE: read_list.py
# PURPOSE: Read a handwritten shopping list from the terminal and print the
#          items found. With --check, also compare them with the answer key, to
#          see whether the reader is working as intended.
# HOW TO RUN:
#   macOS/Linux: .venv/bin/python read_list.py "Handwritten Dataset/list.png" --check
#   Windows:     .venv\Scripts\python.exe read_list.py "Handwritten Dataset\list.png" --check
# OPTIONS: --check (compare with the answer key; practice/DEV pages only)
#          --out FILE.json (also save the full result)
# NOTE: Refuses the sealed TEST pages listed in manifest.csv; they are read
#       only once, by the final evaluation.
# MAIN PARTS: print_items, check_against_answer_key, sealed_test_files, main
# =============================================================================
"""Read a handwritten shopping list and print the items, optionally checked
against the answer key. Never compares against the sealed TEST pages."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

from project_environment import configure_environment

ROOT = configure_environment()


# -----------------------------------------------------------------------------
# print_items(items)
# Summary: Prints one line per item: OK or CHECK (needs review), the name,
#          quantity, unit, confidence, and the model's raw reading.
# Returns: nothing.
# -----------------------------------------------------------------------------
def print_items(items):
    print(f"  {'':5}  {'name':28} {'qty':>6}  {'unit':6} {'conf':>5}   raw reading")
    for item in items:
        flag = 'CHECK' if item['needs_review'] else 'ok'
        quantity = '' if item['quantity'] is None else f"{item['quantity']:g}"
        confidence = '' if item.get('confidence') is None else f"{item['confidence']:.2f}"
        print(f"  {flag:5}  {item['name'][:28]:28} {quantity:>6}  {item['unit'] or '':6} {confidence:>5}   {item['raw']}")


# -----------------------------------------------------------------------------
# check_against_answer_key(source, page_number, items)
# Summary: Compares the items read from one page with that page's answer key
#          and prints which true items were read fully right.
# How it works:
#   1. Looks the file and page up in manifest.csv; stops if it isn't there.
#   2. Refuses TEST pages: they stay sealed until the final run.
#   3. Matches each true item to a predicted box by position (the same
#      matching eval.py uses), then checks name, quantity and unit.
#   4. Prints a tick or cross per true item and the page score.
# Returns: nothing.
# -----------------------------------------------------------------------------
def check_against_answer_key(source, page_number, items):
    from eval import match_boxes, item_equal
    with (ROOT / 'manifest.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f)
                if Path(r['file']).name == source.name and int(r['page']) == page_number]
    if not rows:
        print('  (no answer key: this file is not in the dataset, so there is nothing to compare)')
        return
    row = rows[0]
    if row['split'] != 'dev':
        print('  (comparison refused: this page is in the sealed TEST set, which is scored only once at the end)')
        return
    label = json.loads((ROOT / row['ground_truth']).read_text())
    truth = [t for t in label['items'] if not t.get('excluded', False)]
    width, height = label['image_size']
    true_boxes = [[t['box'][0] / width, t['box'][1] / height, t['box'][2] / width, t['box'][3] / height] for t in truth]
    matched = dict(match_boxes(true_boxes, [i['box_normalised'] for i in items]))
    scorable = right = 0
    print(f"\n  Answer key comparison (labels {'proofread' if label.get('verified') else 'NOT yet proofread'}):")
    for index, t in enumerate(truth):
        found = items[matched[index]] if index in matched else None
        if t.get('uncertain'):
            mark = ' ? '
        else:
            scorable += 1
            ok = found is not None and item_equal(t, found)
            right += ok
            mark = ' ✓ ' if ok else ' ✗ '
        read = 'not found' if found is None else f"{found['name']} | {found['quantity']} | {found['unit']}"
        print(f"  {mark} expected: {t['name']} | {t['quantity']} | {str(t['unit']):<8}  read: {read}")
    print(f"\n  Fully right: {right} of {scorable} items ({100 * right / scorable:.0f}%)" if scorable else '')
    print('  (? = unreadable even for a person; not scored)')


# -----------------------------------------------------------------------------
# sealed_test_files()
# Summary: Names of the dataset files in the sealed TEST set (from manifest.csv).
# Returns: a set of file names.
# -----------------------------------------------------------------------------
def sealed_test_files():
    with (ROOT / 'manifest.csv').open(newline='') as f:
        return {Path(r['file']).name for r in csv.DictReader(f) if r['split'] == 'test'}


# -----------------------------------------------------------------------------
# main()
# Summary: Command-line entry point.
# How it works:
#   1. Reads the arguments, checks the file exists, and refuses sealed TEST
#      pages from the dataset (exit code 2).
#   2. Uses the downloaded model offline if it is already cached.
#   3. Runs the full pipeline (HandwritingOCR.recognize) on the file.
#   4. Prints the items for each page, plus the answer-key check if asked.
#   5. Saves the full result as JSON if --out is given.
# Returns: 0 on success, 1 if the file is missing, 2 for a sealed TEST page.
# -----------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help='image (PNG/JPEG/HEIC) or PDF of a handwritten list')
    parser.add_argument('--check', action='store_true', help='compare with the answer key (DEV pages only)')
    parser.add_argument('--out', type=Path, help='also save the full result as JSON')
    args = parser.parse_args(argv)
    if not args.path.exists():
        print(f'File not found: {args.path}')
        return 1
    if args.path.name in sealed_test_files():
        print(f'{args.path.name} is a sealed TEST page. It is read only once, by the final '
              'evaluation, so nobody tunes the project to it. Try a practice (DEV) file instead.')
        return 2
    config = json.loads((ROOT / 'ocr_config.json').read_text())
    cached = ROOT / '.venv/cache/huggingface/hub' / ('models--' + config['model_name'].replace('/', '--'))
    if cached.exists():
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from handwriting_ocr import HandwritingOCR
    print(f'Reading {args.path.name} ... (loading the model takes a little while the first time)')
    result = HandwritingOCR().recognize(str(args.path))
    for page in result.get('pages', [result]):
        print(f"\nPage {page['page']}: {len(page['items'])} items "
              f"({sum(i['needs_review'] for i in page['items'])} flagged CHECK for a person)")
        print_items(page['items'])
        if args.check:
            check_against_answer_key(args.path, page['page'], page['items'])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str) + '\n')
        print(f'\nSaved full result to {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
