# Draft labels — Phase 1

These 22 JSON files were drafted by visually inspecting all 20 source files
(22 pages). TrOCR predictions were not used to create or correct them. All
`verified` and `boxes_verified` flags are false. There are 402 annotations:
399 active items and 3 crossed-out items retained with `excluded: true`.
Seventeen active annotations are marked uncertain.

Open `results/review/index.html` to compare images, item text and draft boxes.
Hover a row to highlight its box. Edit the corresponding JSON, then regenerate
the review page with `.venv/bin/python tools/build_review.py`. A human should
set `verified: true` only after checking the text/fields, and
`boxes_verified: true` only after checking the boxes. The agent does not set
these flags on the owner's behalf.

## Annotation conventions

- `raw` preserves the visible active wording, case and spelling, with readable
  spacing. List numbering, headings, check marks and redundant crossed-out
  corrections are not item text. Hyphen spacing is transcribed consistently.
- `name` is lower case with whitespace cleaned. It is not a lexicon or a source
  for a future lexicon. Visible misspellings remain visible (e.g. Complain).
- `quantity` is numeric, including decimal representations of fractions.
  It is null when absent or unreadable; no default quantity of one is invented.
- `unit` uses kg, g, l, ml, pcs, pack, bottle, bundle or dozen. Written box/packet
  is treated as pack; bunch as bundle. An absent unit stays null, including
  entries such as Eggs - 10. Unit conversion between g/kg is not performed.
- `?` in raw denotes an unreadable field; `uncertain: true` flags it. A quantity
  missing from a washed-out scan is not filled from a clearer duplicate.
- `excluded: true` preserves a visibly crossed-out entire entry. Corrected words
  within an otherwise active entry are transcribed using the active wording.
- `box` is `[x0, y0, x1, y1]` in the review preview's pixels, with right/bottom
  exclusive. `image_size` specifies that coordinate frame. Boxes are approximate
  visual drafts, independent of the baseline detector, and require review.
- Reading order is left column before right column. On the WhatsApp pantry page,
  the upper-left and upper-right blocks precede the lower full-width block.
- The sideways HEIC retains its displayed orientation and mapped boxes; item
  order follows the text's logical reading direction.

The three-page PDF has `__p001`, `__p002`, `__p003` suffixes. Other PDFs also
use a page suffix so future multi-page inputs cannot collide.

## Split integrity

`manifest.csv` holds list-family grouping and the fixed DEV/TEST assignment.
`split_lock.json` records its SHA-256. Do not move a difficult case into DEV
because its TEST score is poor. The 12 groups are content families, not known
writers. Basic staple variants and the two pantry PDFs are conservatively kept
in their respective families; no writer independence is claimed.

Annotation inspection of TEST inputs is necessary to draft labels. No TEST
predictions or metrics were produced. If grouping is later found wrong, document
the correction before any final TEST run; do not silently regenerate the lock.

`tools/draft_labels.py` is the initial transcription record and refuses to
replace existing labels. Current JSON files are authoritative, including later
visual refinements to boxes and human corrections.
