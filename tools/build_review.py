# =============================================================================
# FILE: tools/build_review.py
# PURPOSE: Builds results/review/index.html, a local web page that shows every
#          page image next to its answer-key items so a person can proofread the
#          labels and boxes in ground_truth/. It also re-saves the preview images.
# WHEN TO RUN: After editing any ground_truth/ JSON or manifest.csv, when you want
#          a fresh proofreading page. From the project folder run:
#          macOS:   .venv/bin/python tools/build_review.py
#          Windows: .venv\Scripts\python.exe tools\build_review.py
#          Then open results/review/index.html in a browser. It runs no OCR.
# MAIN PARTS: main
# =============================================================================
"""Regenerate local review previews and an interactive label/box review page."""
import html
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from project_environment import configure_environment
ROOT=configure_environment()


# -----------------------------------------------------------------------------
# main()
# Summary: Creates the review previews and the single HTML proofreading page for
#          every page listed in manifest.csv.
# How it works:
#   1. Reads manifest.csv and, for each row, loads that page's answer-key JSON.
#   2. Opens the source file (renders the PDF page at 150 dpi, or opens the image
#      and applies its EXIF rotation), shrinks it to fit 1200x1600 and checks the
#      size matches the label's image_size before saving it as the preview.
#   3. For each labelled item, adds an SVG rectangle for its box and a table row
#      (raw text, name, quantity, unit, status: draft / uncertain / crossed out).
#   4. Wraps each page in a section showing split, group, verified flags, notes
#      and a link to the label JSON.
#   5. Joins all sections with the page styles, a warning note and a small script
#      that highlights a box when its table row is hovered, focused or clicked.
#   6. Writes results/review/index.html and prints how many pages it covered.
# Returns: Nothing; writes the preview images and results/review/index.html.
# -----------------------------------------------------------------------------
def main():
    import csv
    import pillow_heif
    import pymupdf
    from PIL import Image, ImageOps
    pillow_heif.register_heif_opener()
    out=ROOT/'results/review';out.mkdir(parents=True,exist_ok=True)
    with (ROOT/'manifest.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    sections=[]
    for n,row in enumerate(rows):
        label=json.loads((ROOT/row['ground_truth']).read_text())
        source=ROOT/'Handwritten Dataset'/row['file']
        if source.suffix.lower()=='.pdf':
            with pymupdf.open(source) as doc:
                pix=doc[int(row['page'])-1].get_pixmap(dpi=150)
                image=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
        else:
            with Image.open(source) as opened:image=ImageOps.exif_transpose(opened).convert('RGB')
        image.thumbnail((1200,1600))
        assert list(image.size)==label['image_size']
        preview=ROOT/label['preview'];image.save(preview)
        table=[];rectangles=[]
        for i,item in enumerate(label['items']):
            x0,y0,x1,y1=item['box'];box_id=f'box-{n}-{i}'
            rectangles.append(f'<rect id="{box_id}" x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}"/>')
            status='crossed out' if item.get('excluded') else ('uncertain' if item.get('uncertain') else 'draft')
            cells=[str(i+1),item['raw'],item['name'],str(item['quantity']) if item['quantity'] is not None else 'not specified / unreadable',item['unit'] or 'not specified / unreadable',status]
            table.append(f'<tr tabindex="0" data-box="{box_id}">'+''.join(f'<td>{html.escape(c)}</td>' for c in cells)+'</tr>')
        width,height=label['image_size']
        title=html.escape(f"{row['file']} — page {row['page']}")
        svg=f'<svg viewBox="0 0 {width} {height}"><image href="{preview.name}" width="{width}" height="{height}"/>'+''.join(rectangles)+'</svg>'
        link=html.escape('../../'+row['ground_truth'],quote=True)
        sections.append(f'''<section id="page-{n}"><h2>{title}</h2>
<p>{row['split'].upper()} · {row['group']} · verified: {str(label['verified']).lower()} · boxes verified: {str(label.get('boxes_verified',False)).lower()} · <a href="{link}">Open label JSON</a></p>
<p>{html.escape(label.get('notes',''))}</p>
<div class="page"><div class="image">{svg}</div><div class="labels"><table><thead><tr><th>#</th><th>Raw text</th><th>Name</th><th>Quantity</th><th>Unit</th><th>Status</th></tr></thead><tbody>{''.join(table)}</tbody></table></div></div></section>''')
    contents='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Draft OCR label review</title>
<style>body{font:15px system-ui;margin:24px;color:#17212b}h1{font-size:28px}h2{font-size:20px}section{border-top:2px solid #ccd7df;margin-top:35px;padding-top:12px}.page{display:grid;grid-template-columns:minmax(300px,1fr) minmax(420px,1fr);gap:20px}.image{align-self:start;position:sticky;top:10px}svg{width:100%;max-height:85vh}rect{fill:transparent;stroke:transparent;stroke-width:4}rect.active{fill:#f8b40033;stroke:#d84c00}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:8px;border-bottom:1px solid #ddd}tr:focus,tr:hover{background:#fff2bf;outline:0}thead{background:#e7f0f7}.warning{padding:16px;background:#fff2bf;max-width:1000px}@media(max-width:850px){.page{display:block}.image{position:static}svg{max-height:70vh}}</style>
<h1>Draft ground-truth review</h1><p class="warning">All labels and boxes are unverified. These are visual drafts, not TrOCR output. Hover or focus a table row to highlight its approximate box. Review against the image; edit the linked JSON. Set <code>verified</code> and <code>boxes_verified</code> to true only after checking them. This page never changes those flags automatically.</p>
<p>Raw text omits list numbering and headings. Missing written quantities and units are null; unreadable fields use ?. Crossed-out entries are retained but excluded from active-item metrics. Do not copy unclear quantities from other variants. No TEST predictions are displayed.</p>
'''+''.join(sections)+'''<script>document.querySelectorAll('[data-box]').forEach(row=>{const show=()=>{document.querySelectorAll('rect.active').forEach(r=>r.classList.remove('active'));document.getElementById(row.dataset.box).classList.add('active')};row.addEventListener('mouseenter',show);row.addEventListener('focus',show);row.addEventListener('click',show)});</script></html>'''
    (out/'index.html').write_text(contents)
    print('Review pages:',len(rows),'->',out/'index.html')


if __name__=='__main__':main()
