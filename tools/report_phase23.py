# =============================================================================
# FILE: tools/report_phase23.py
# PURPOSE: Rebuilds docs/reports/PHASE23_REPORT.md (input handling and layout
#          results) from saved DEV results, and saves box overlay images in
#          results/debug/. It never runs OCR or a TEST evaluation.
# WHEN TO RUN: Only when the Phase 2/3 report needs regenerating, after
#          results/baseline.json and results/phase23/*.json exist. It overwrites
#          the report and overlays.
#          macOS:   .venv/bin/python tools/report_phase23.py
#          Windows: .venv\Scripts\python.exe tools\report_phase23.py
# MAIN PARTS: pct, main
# =============================================================================
"""Report Phase 2/3 saved DEV evaluations; never invokes OCR or TEST evaluation."""
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from project_environment import configure_environment
ROOT=configure_environment()


# -----------------------------------------------------------------------------
# pct(value)
# Summary: Turns a fraction such as 0.25 into "25.0%", or "N/A" when missing.
# Returns: A text string.
# -----------------------------------------------------------------------------
def pct(value):return 'N/A' if value is None else f'{value*100:.1f}%'


# -----------------------------------------------------------------------------
# main()
# Summary: Draws the Phase 2/3 overlay images and writes the Phase 2/3 report
#          comparing the original baseline with the new input handling and layout.
# How it works:
#   1. Loads the saved baseline, input-only, layout and loader-check results.
#   2. For list.png and Scanned_20261212-1516.jpg, draws the new layout's numbered
#      boxes in blue on the preview and saves them in results/debug/.
#   3. Finds the sideways (rotated) DEV page, reloads it, re-runs only the layout
#      step (no text reading) with its saved rotation, and saves the upright image
#      with boxes as results/debug/rotated_heic_upright.png.
#   4. Builds the report: what was implemented, a pipeline comparison table
#      (load failures, box recall/precision, CER, WER), a per-capture table, crop
#      counts for three example pages and a per-page diagnostics table.
#   5. Adds limits and reproduction notes and writes docs/reports/PHASE23_REPORT.md.
# Returns: Nothing; writes the report and overlay images.
# -----------------------------------------------------------------------------
def main():
    from PIL import Image,ImageDraw
    import cv2
    from loaders import load_page
    from layout import analyse
    baseline=json.loads((ROOT/'results/baseline.json').read_text())
    inputs=json.loads((ROOT/'results/phase23/input_dev.json').read_text())
    current=json.loads((ROOT/'results/phase23/layout_dev.json').read_text())
    loaded=json.loads((ROOT/'results/phase23/loaders.json').read_text())
    pages={p['file']:p for p in current['pages']}
    prior={p['file']:p for p in baseline['pages']}
    debug=ROOT/'results/debug';debug.mkdir(exist_ok=True)
    for name in ('list.png','Scanned_20261212-1516.jpg'):
        page=pages[name];label=json.loads((ROOT/page['ground_truth']).read_text())
        image=Image.open(ROOT/label['preview']).convert('RGB');draw=ImageDraw.Draw(image)
        width,height=image.size
        for number,line in enumerate(page['prediction']['items'],1):
            a,b,c,d=line['box_normalised'];box=[a*width,b*height,c*width,d*height]
            draw.rectangle(box,outline='#005edb',width=3)
            draw.text((box[0],max(0,box[1]-12)),str(number),fill='#005edb')
        image.save(debug/Path(name).with_suffix('.png').name)
    sideways=next(p for p in current['pages'] if p['rotated']=='true')
    source=load_page(ROOT/'Handwritten Dataset'/sideways['file'],int(sideways['page']))
    rejected=sideways['prediction']['orientation'].get('column_validation',{}).get('quantity_column_rejected',False)
    analysis=analyse(cv2.cvtColor(source.rgb,cv2.COLOR_RGB2GRAY),sideways['prediction']['rotation_ccw'],split_columns=not rejected)
    image=Image.fromarray(analysis.gray).convert('RGB');draw=ImageDraw.Draw(image)
    for box in analysis.boxes:draw.rectangle(box,outline='#005edb',width=3)
    image.save(debug/'rotated_heic_upright.png')
    report=['# Phases 2 and 3 — input handling and layout', '',
        '**DEV comparisons remain provisional: labels and boxes are still unverified. TEST has not been evaluated.**', '',
        '## Implemented', '',
        '- `loaders.py` opens images, HEIC and every PDF page, honours EXIF orientation, composites transparency onto white, and limits the processing image to 1600 pixels on its longest side. PDFs render at 220 dpi before that limit. Source files remain unchanged.',
        '- `layout.py` removes fine scan texture and long tilted rules, estimates the writing scale from components, detects candidate column gutters, and finds row peaks within each column. It retains the last line and maps boxes back to the source frame.',
        '- Orientation uses word shapes to find the text axis and the pinned TrOCR model on interior rows to distinguish upright from upside-down text. All four rotations are probed; uncertain decisions are flagged in page metadata.',
        '- Aligned quantity fields are checked before treating them as an independent column. These checks use short OCR probes and a generic unit pattern, not a grocery lexicon or ground-truth contents.',
        '- `HandwritingOCR.recognize()` preserves the single-image interface and returns a `pages` array for multi-page PDFs. Each page includes raw readings and source-coordinate boxes. The maths implementation is retained through `reference_ocr.py`; its optional model was not installed or tested.',
        '- The original reference implementation and baseline result are preserved. The evaluator supports `baseline`, `input` and `layout` variants, stores source snapshots and refuses to overwrite named evaluations.', '',
        '## Validation', '',
        f"All {len(loaded)} source files / {sum(p['pages'] for p in loaded)} pages load successfully, including TEST inputs checked for loading only. No TEST orientation, segmentation or recognition results were computed.", '',
        '| DEV pipeline | Load failures | Box recall | Box precision | CER | WER |',
        '|---|---:|---:|---:|---:|---:|']
    for name,result in [('Original baseline',baseline),('Input handling + original line finder',inputs),('Input handling + new layout',current)]:
        m=result['overall']['metrics']
        report.append(f"| {name} | {result['overall']['load_failures']} | {pct(m['segmentation_recall'])} | {pct(m['segmentation_precision'])} | {pct(m['cer'])} | {pct(m['wer'])} |")
    report += ['', 'The input-only comparison measures segmentation; recognition was deliberately not rerun on the old detector. N/A means unmeasured. All rates are means within list groups followed by an equal mean across groups. The original extreme CER/WER include insertions from the 195-crop failure and are not capped at 100%.', '',
        '| DEV capture | Pages | Box recall | Box precision | CER | WER |', '|---|---:|---:|---:|---:|---:|']
    for capture,data in current['by_capture'].items():
        m=data['metrics'];report.append(f"| {capture} | {data['pages']} | {pct(m['segmentation_recall'])} | {pct(m['segmentation_precision'])} | {pct(m['cer'])} | {pct(m['wer'])} |")
    report += ['', 'The rotated category overlaps HEIC. Structured-item accuracy remains zero delivered triples because parsing is still a later phase. Per-item review-rate metrics remain N/A; page-level orientation warnings are not substituted for item review flags.', '',
        '## Acceptance examples', '', '| DEV input | Draft true items | Baseline crops | New crops | New matched boxes |', '|---|---:|---:|---:|---:|']
    for name in ('list.png','Scanned_20261212-1516.jpg','Scanned_20261212-1504.jpg'):
        m=pages[name]['metrics'];b=prior[name]['metrics']
        report.append(f"| {name} | {m['reference_items']} | {b['predicted_items']} | {m['predicted_items']} | {m['segmentation_matches']} |")
    report += ['',f"The sideways HEIC receives a {sideways['prediction']['rotation_ccw']}° anticlockwise correction. Its upright image and boxes are saved as `results/debug/rotated_heic_upright.png`.", '',
        'Box overlays: `results/debug/list.png` and `results/debug/Scanned_20261212-1516.png`. The original red/green baseline overlays remain beside them under `baseline_*.png`.', '',
        '## Per-page diagnostics', '', '| DEV input | Page | Rotation CCW | Orientation review | Crops / true items | CER |', '|---|---:|---:|---|---:|---:|']
    for p in current['pages']:
        m=p['metrics'];prediction=p['prediction']
        report.append(f"| {p['file']} | {p['page']} | {prediction.get('rotation_ccw','N/A')} | {prediction.get('orientation',{}).get('needs_review','N/A')} | {m['predicted_items']} / {m['reference_items']} | {pct(m['cer'])} |")
    report += ['', '## Limits of these results', '',
        '- Ground-truth text and approximate boxes are still drafts. Loose box extents, particularly on HEIC and PDF pages, can reduce IoU scores even when the correct row is found. No labels were adjusted to improve the measurements.',
        '- Headers, uneven handwriting, mixed layout blocks and ambiguous orientation can still create errors. Confidence-based orientation is not a guarantee; review metadata must be retained.',
        '- Some quantities are unreadable in the source scans. Loading or better segmentation cannot restore information that was not captured.',
        '- These 12 list families have unknown writers and repeated content. The DEV improvement is not a generalisation claim. No lexicon, model-size comparison, batching change, fine-tuning or final TEST run was performed.', '',
        '## Reproduce', '', '```sh',
        '.venv/bin/python eval.py --pipeline layout --allow-unverified --out results/new_layout_dev.json',
        '.venv/bin/python eval.py --pipeline input --segmentation-only --allow-unverified --out results/new_input_dev.json',
        '.venv/bin/python -m pytest -q',
        '.venv/bin/python tools/report_phase23.py', '```', '',
        'All packages and model/orientation caches stay inside `.venv`. No new dependencies or model downloads were needed. The orientation cache is invalidated by pixel, code or model changes.', '',
        'Twenty-eight automated tests passed. They cover loaders, all four rotation decisions with controlled scoring, coordinate transforms, uneven columns, slanted page edges, quantity-field validation, multi-page output and evaluation safeguards.', '',
        'Saved results include `results/phase23/layout_dev.json`, `input_dev.json`, `loaders.json` and the earlier DEV diagnostic iterations. `results/code_snapshots/` preserves executable sources for the later runs.', '',
        'Current code/configuration hash: `'+current['code_hash']+'`.', '',
        'The next planned work is recognition batching/model comparison and item parsing (Phases 4 and 5). Ground-truth verification remains outstanding; the TEST lock has not been changed.', '']
    (ROOT/'docs/reports/PHASE23_REPORT.md').write_text('\n'.join(report))
    print('Saved docs/reports/PHASE23_REPORT.md and DEV debug overlays.')


if __name__=='__main__':main()
