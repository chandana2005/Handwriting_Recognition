# =============================================================================
# FILE: tools/report_phase1.py
# PURPOSE: Rebuilds docs/reports/PHASE1_REPORT.md (draft labels and the original
#          baseline scores) from saved results, and draws two box overlay images
#          in results/debug/. It runs no OCR.
# WHEN TO RUN: Only when the Phase 1 report needs regenerating, after
#          results/baseline.json exists. It overwrites the report and overlays.
#          macOS:   .venv/bin/python tools/report_phase1.py
#          Windows: .venv\Scripts\python.exe tools\report_phase1.py
# MAIN PARTS: percentage, main
# =============================================================================
"""Create the Phase 1 report and DEV overlays from saved results, without inference."""
from pathlib import Path
import csv
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from project_environment import configure_environment
ROOT=configure_environment()


# -----------------------------------------------------------------------------
# percentage(value)
# Summary: Turns a fraction such as 0.25 into "25.0%", or "N/A" when missing.
# Returns: A text string.
# -----------------------------------------------------------------------------
def percentage(value):
    return 'N/A' if value is None else f'{100*value:.1f}%'


# -----------------------------------------------------------------------------
# main()
# Summary: Writes the Phase 1 report from the saved baseline result and the
#          answer key, then saves baseline overlay images for two DEV pages.
# How it works:
#   1. Loads results/baseline.json, manifest.csv and every answer-key JSON, and
#      counts all, active (not crossed-out) and uncertain items.
#   2. Adds a table of groups, pages and active items for the DEV and TEST splits,
#      and lists the group names in each.
#   3. Adds a table of baseline scores by capture type plus an "ALL DEV" row, then
#      a per-page table for pages that loaded, followed by fixed explanatory text.
#   4. Writes everything to docs/reports/PHASE1_REPORT.md.
#   5. For list.png and Scanned_20261212-1516.jpg, draws true boxes in green and
#      numbered predicted boxes in red on the preview, and saves them as
#      results/debug/baseline_<name>.png.
# Returns: Nothing; writes the report and overlay images.
# -----------------------------------------------------------------------------
def main():
    from PIL import Image,ImageDraw
    result=json.loads((ROOT/'results/baseline.json').read_text())
    rows=list(csv.DictReader((ROOT/'manifest.csv').open()))
    labels=[json.loads((ROOT/r['ground_truth']).read_text()) for r in rows]
    all_items=[i for label in labels for i in label['items']]
    active=[i for i in all_items if not i['excluded']]
    overall=result['overall']['metrics']
    report=['# Phase 1 — draft labels and DEV baseline',
        '', '**All scores are provisional. No labels or boxes have been human-verified.**', '',
        f"Visually transcribed {len(labels)} pages from {len({r['file'] for r in rows})} files: {len(all_items)} annotations, {len(active)} active items and {len(all_items)-len(active)} crossed-out entries preserved separately. {sum(i['uncertain'] for i in active)} active annotations are uncertain. No TrOCR output was used to draft the labels.",
        '', '## Split fixed before inference', '',
        '| Split | Groups | Pages | Active items |', '|---|---:|---:|---:|']
    for split in ('dev','test'):
        selected=[(r,l) for r,l in zip(rows,labels) if r['split']==split]
        report.append(f"| {split.upper()} | {len({r['group'] for r,l in selected})} | {len(selected)} | {sum(not i['excluded'] for r,l in selected for i in l['items'])} |")
    report += ['', 'Eight of twelve groups are DEV (66.7%). The grouping is conservative and content-based; all writers remain unknown. These are not writer-disjoint results.', '']
    for split in ('dev','test'):
        report.append(f"- {split.upper()}: "+', '.join(sorted({r['group'] for r in rows if r['split']==split}))+'.')
    report += ['', 'Manifest SHA-256: `'+result['manifest_sha256']+'`.', '',
        '## Baseline by capture type', '',
        'Rates are averaged over pages within each group, then equally over groups. Load failures are retained as empty predictions. The rotated row overlaps HEIC; it is not an additional input.', '',
        '| Capture | Pages | Groups | Load failures | CER ↓ | WER ↓ | Box recall ↑ | Box precision ↑ | Delivered item accuracy ↑ |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for capture,data in [*result['by_capture'].items(),('ALL DEV',result['overall'])]:
        m=data['metrics']
        values=[percentage(m[k]) for k in ('cer','wer','segmentation_recall','segmentation_precision','item_accuracy')]
        report.append(f"| {capture} | {data['pages']} | {data['groups']} | {data['load_failures']} | "+' | '.join(values)+' |')
    report += ['',
        '**Item accuracy is zero because the reference pipeline does not emit name/quantity/unit triples. This does not mean every recognised word was wrong.** Needs-review rate and accuracy on explicitly unflagged items are N/A because the reference pipeline has no review flags. The harness supports those fields for future predictions.', '',
        'Uncertain labels are excluded from the structured-accuracy denominator. CER/WER currently include the literal `?` placeholders and therefore depend on imperfect drafts. Draft geometry also affects the box scores. These values are a smoke baseline, not evidence of generalisation.', '',
        '## Failure evidence', '',
        '- All four DEV PDF pages and both HEIC images fail in the original OpenCV loader. Review previews use Pillow/PyMuPDF solely for annotation and are not passed to baseline inference.',
        '', '| DEV input | True items | Detected crops | Matched boxes | CER |', '|---|---:|---:|---:|---:|']
    for row in result['pages']:
        if row['metrics']['load_failed']:continue
        m=row['metrics'];report.append(f"| {row['file']} | {m['reference_items']} | {m['predicted_items']} | {m['segmentation_matches']} | {percentage(m['cer'])} |")
    report += ['',
        '- The high-resolution, textured `Scanned_20261212-1504.jpg` yields 195 thin, almost full-width strips for 14 labelled items. Noise crops produce long unrelated text, causing many insertions and a large runtime. CER/WER can exceed 100%; they are not clamped.',
        '- Two-column pages are fed to a row-based, single-column detector. Full-width crops can combine unrelated left/right items, and quantities can be trimmed away. This is consistent with the low box recall and the saved crops/overlays; thresholds were not tuned.',
        '- `Scanned_20261212-1516.jpg` illustrates why a correct crop count is insufficient: an edge-shadow crop can replace a missed item. See the overlay below before accepting its ten detected crops as ten correct items.',
        '- Recognition includes substitutions even on isolated name-only lines. The baseline preserves the raw readings in JSON for diagnosis; there is no lexicon correction or parser yet.', '',
        '## Reproduction and artefacts', '',
        '```sh', '.venv/bin/python eval.py --split dev --allow-unverified --out results/dev_new.json', '.venv/bin/python tools/build_review.py', '.venv/bin/python tools/report_phase1.py', '.venv/bin/python -m pytest -q', '```', '',
        '- `results/baseline.json`: complete baseline with raw predictions, per-page and group metrics, pinned model configuration, code and label hashes.',
        '- `results/baseline_<timestamp>_<hash>.json`: immutable-by-convention archived copy; evaluator refuses to overwrite an existing named result.',
        '- `results/cpu_diagnostic.json`: an isolated one-thread DEV crop timing check; the actual baseline remained on its default CPU execution, with no model/segmentation/decoding change.',
        '- `results/baseline_interrupted.json`: first interrupted attempt, retained for traceability. JSON serialisation of NumPy box coordinates was fixed, with no OCR algorithm or threshold change.',
        '- `results/review/index.html`: image, text and box review for all 22 pages; no TEST predictions.',
        '- `ground_truth/README.md`: annotation schema, uncertainty and review conventions.',
        '- `results/debug/baseline_*.png`: DEV ground-truth boxes in green, baseline predictions in red.',
        '- `split_lock.json`: split fingerprint. TEST requires `--final`, verified text and boxes, and a one-shot run marker. The tested refusal paths did not execute TEST inference.', '',
        'Code/configuration hash: `'+result['code_hash']+'`.', '',
        'All execution used `.venv`; the existing pinned base model was read offline. No additional packages/models were installed. The reference `handwriting_ocr.py` is unchanged from Phase 0. Eleven evaluation tests passed, including failure accounting, one-to-one matching, group weighting, missing review capabilities and TEST guards.', '',
        '## Phase 1 checkpoint', '',
        'No Phase 2 changes, TEST scores, training or fresh-writer claims were made. The next step in the supplied plan is human proofreading of labels and boxes before input/layout improvements. Do not mark the labels verified automatically. Twenty files with repeated lists are insufficient to establish performance on unseen writers.', '']
    (ROOT/'docs/reports/PHASE1_REPORT.md').write_text('\n'.join(report))
    debug=ROOT/'results/debug';debug.mkdir(exist_ok=True)
    for row in result['pages']:
        if row['file'] not in ('list.png','Scanned_20261212-1516.jpg'):continue
        label=json.loads((ROOT/row['ground_truth']).read_text())
        im=Image.open(ROOT/label['preview']).convert('RGB');draw=ImageDraw.Draw(im)
        for i in label['items']:
            if not i['excluded']:draw.rectangle(i['box'],outline='#009e40',width=3)
        width,height=im.size
        for i,p in enumerate(row['prediction']['items'],1):
            a,b,c,d=p['box_normalised'];box=[a*width,b*height,c*width,d*height]
            draw.rectangle(box,outline='#e32636',width=3);draw.text((box[0],box[1]),str(i),fill='#e32636')
        im.save(debug/f"baseline_{Path(row['file']).stem}.png")
    print('Saved docs/reports/PHASE1_REPORT.md and baseline DEV overlays.')


if __name__=='__main__':main()
