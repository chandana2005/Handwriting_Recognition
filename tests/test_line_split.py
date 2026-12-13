# =============================================================================
# FILE: tests/test_line_split.py
# PURPOSE: Protects line_split.py, which splits one detected line holding two side-by-side items
#          (for example "Rice - 5 kg      Cabbage - 1 pc") into two separate items.
# HOW TO RUN: .venv/bin/python -m pytest -q tests/test_line_split.py   (Windows: .venv\Scripts\python.exe -m pytest -q tests/test_line_split.py)
# MAIN PARTS: _analysis builds a synthetic page; StubReader and _whole stand in for TrOCR readings;
#             tests cover complete_item, two_words, when a split is tried, accepted or rejected, the
#             on/off switch, specks in the gap, and masking of other lines' ink in half crops.
# =============================================================================
"""Fused-column line splitting (line_split.py), with a stub reader instead of TrOCR."""
import numpy as np
import pytest

import line_split
from layout import Analysis
from line_split import complete_item, split_fused_lines, candidate_split

CH = 10  # letter height of the synthetic page


# -----------------------------------------------------------------------------
# _analysis
# Summary: Builds a fake page as a layout.Analysis. Each row is a list of (x0, x1) ink blocks
#          10 px tall; every row gets one line box around its ink, and an owner map records
#          which row each ink pixel belongs to. Optional specks add tiny 2 x 2 dots.
# Returns: An Analysis with a white page, black ink, one column and a letter height of 10.
# -----------------------------------------------------------------------------
def _analysis(rows, specks=()):
    """A synthetic page. ``rows`` is a list of lists of (x0, x1) ink spans; row
    n occupies y in [30n+5, 30n+15). Each row is one line box spanning its ink."""
    height, width = 30 * len(rows), 300
    ink = np.zeros((height, width), np.uint8)
    owner = np.full((height, width), -1, np.int32)
    boxes = []
    for number, spans in enumerate(rows):
        top = 30 * number + 5
        for x0, x1 in spans:
            ink[top:top + CH, x0:x1] = 255
            owner[top:top + CH, x0:x1] = number
        boxes.append((min(s[0] for s in spans) - 2, top - 2, max(s[1] for s in spans) + 2, top + CH + 2))
    for x, y, number in specks:
        ink[y:y + 2, x:x + 2] = 255
        owner[y:y + 2, x:x + 2] = number
    clean = np.where(ink > 0, 0, 255).astype(np.uint8)
    return Analysis(clean, clean, ink, boxes, [(0, width)], np.eye(3), (width, height), 0, 0., float(CH),
                    owner, 255.)


# -----------------------------------------------------------------------------
# StubReader
# Summary: A fake text reader used in place of TrOCR. It hands back the queued texts in order
#          and remembers every batch of crops it was asked to read.
# Returns: (when called) one reading dict per crop, with fixed confidence values.
# -----------------------------------------------------------------------------
class StubReader:
    """Returns the queued texts in order and records how many crops it read."""
    # __init__: stores the texts to return and an empty list of calls.
    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = []

    # __call__: records the crops and returns the next queued text for each crop.
    def __call__(self, crops):
        self.calls.append(crops)
        return [{'raw': self.texts.pop(0), 'confidence': .9, 'min_confidence': .8} for _ in crops]


# -----------------------------------------------------------------------------
# _whole
# Summary: Builds the whole-line readings the pipeline would already have for each line.
# Returns: A list of reading dicts (raw text plus fixed confidence values).
# -----------------------------------------------------------------------------
def _whole(texts):
    return [{'raw': t, 'confidence': .9, 'min_confidence': .8} for t in texts]


# -----------------------------------------------------------------------------
# test_complete_item_needs_name_and_quantity
# Checks: A half-line counts as a full item only if it has a name (3+ letters) and a positive
#         quantity; quantity alone, name alone, zero quantity or empty text do not count.
# How: For each sample text, assert complete_item() returns the expected True/False.
# -----------------------------------------------------------------------------
@pytest.mark.parametrize('text,expected', [
    ('Rice - 5 kg', True), ('Cabbage - 1 pc', True), ('Eggs 12', True),
    ('500 g', False), ('Rice', False), ('- 2 kg', False), ('Oil - 0 L', False), ('', False),
])
def test_complete_item_needs_name_and_quantity(text, expected):
    assert complete_item(text) is expected


# -----------------------------------------------------------------------------
# test_two_complete_halves_are_split_and_right_half_goes_after_its_column
# Checks: A line with a wide gap whose two halves both read as full items is split, and the
#         right-hand item is placed after the last line of the column, keeping list order.
# How: Page with a fused first row and two plain rows; the stub reads two full items. Assert
#      the order and owners, that both halves keep the whole-line text in split_from, and
#      that the left and right boxes sit either side of the gap.
# -----------------------------------------------------------------------------
def test_two_complete_halves_are_split_and_right_half_goes_after_its_column():
    analysis = _analysis([[(10, 60), (160, 210)], [(10, 60)], [(10, 70)]])
    reader = StubReader(['Rice - 5 kg', 'Cabbage - 1 pc'])
    whole = _whole(['Rice - 5 kg . Cabbage - 1 pc', 'Wheat - 10 kg', 'Ragi - 2 kg'])
    lines = split_fused_lines(analysis, analysis.crops(), whole, reader)
    assert [line[2]['raw'] for line in lines] == ['Rice - 5 kg', 'Wheat - 10 kg', 'Ragi - 2 kg', 'Cabbage - 1 pc']
    assert [line[3] for line in lines] == [0, 1, 2, 0]
    # The whole-line reading is kept on both halves; untouched lines carry nothing.
    assert lines[0][2]['split_from'] == lines[3][2]['split_from'] == 'Rice - 5 kg . Cabbage - 1 pc'
    assert 'split_from' not in lines[1][2]
    left, right = lines[0][0], lines[3][0]
    assert left[2] <= 70 and right[0] >= 150


# -----------------------------------------------------------------------------
# test_two_words_ignores_units
# Checks: The cheap pre-check wants at least two real words (3+ letters, not units) before
#         trying a split, so "Milk - 2 litre" or "Tomato - 500 g" is not read again.
# How: For each sample text, assert line_split.two_words() returns the expected True/False.
# -----------------------------------------------------------------------------
@pytest.mark.parametrize('text,expected', [
    ('Rice -5 kg . Cabbage - 1 Pe', True), ('Tea Dust - 250 g', True),
    ('Tomato - 500 g', False), ('Milk - 2 litre', False), ('', False),
])
def test_two_words_ignores_units(text, expected):
    assert line_split.two_words(text) is expected


# -----------------------------------------------------------------------------
# test_single_name_line_is_not_read_again
# Checks: A line with a gap but only one name ("Tomato 500 g") is left alone, saving the
#         extra model reads.
# How: Run split_fused_lines and assert one line comes back and the reader was never called.
# -----------------------------------------------------------------------------
def test_single_name_line_is_not_read_again():
    analysis = _analysis([[(10, 60), (160, 210)]])
    reader = StubReader([])
    lines = split_fused_lines(analysis, analysis.crops(), _whole(['Tomato 500 g']), reader)
    assert len(lines) == 1 and reader.calls == []


# -----------------------------------------------------------------------------
# test_quantity_alone_on_the_right_keeps_the_line_whole
# Checks: When the right half is only a quantity ("- 250 g"), the split is tried but rejected
#         and the original line, box and reading are kept.
# How: Stub reads "Tea Dust" and "- 250 g"; assert one read batch, one line with the whole
#      reading and original box, and no split_from.
# -----------------------------------------------------------------------------
def test_quantity_alone_on_the_right_keeps_the_line_whole():
    analysis = _analysis([[(10, 60), (160, 210)]])
    reader = StubReader(['Tea Dust', '- 250 g'])
    whole = _whole(['Tea Dust - 250 g'])
    lines = split_fused_lines(analysis, analysis.crops(), whole, reader)
    assert len(reader.calls) == 1  # it was tried ...
    assert len(lines) == 1 and lines[0][2]['raw'] == 'Tea Dust - 250 g' and lines[0][0] == analysis.boxes[0]
    assert 'split_from' not in lines[0][2]  # ... and rejected


# -----------------------------------------------------------------------------
# test_ordinary_word_gap_is_not_a_candidate
# Checks: A normal space between words (1.5 letter heights) is not mistaken for a gap between
#         two items.
# How: Run split_fused_lines on such a row; assert one line and no reader calls.
# -----------------------------------------------------------------------------
def test_ordinary_word_gap_is_not_a_candidate():
    analysis = _analysis([[(10, 60), (75, 140)]])  # 1.5 letter-heights apart
    reader = StubReader([])
    lines = split_fused_lines(analysis, analysis.crops(), _whole(['Rice - 5 kg']), reader)
    assert len(lines) == 1 and reader.calls == []


# -----------------------------------------------------------------------------
# test_specks_in_the_gutter_do_not_close_it
# Checks: Tiny dots of ink (dust, ditto marks) inside the gap do not stop it being seen as a
#         gap between two items.
# How: Add two 2 x 2 specks in the gap of row 0; assert candidate_split() still returns halves.
# -----------------------------------------------------------------------------
def test_specks_in_the_gutter_do_not_close_it():
    analysis = _analysis([[(10, 60), (160, 210)]], specks=[(100, 10, 0), (120, 12, 0)])
    assert candidate_split(analysis, 0) is not None


# -----------------------------------------------------------------------------
# test_switch_off_reads_nothing_extra
# Checks: With the SPLIT_FUSED switch turned off, no line is split and nothing extra is read.
# How: Set SPLIT_FUSED to False; assert one line comes back and the reader was never called.
# -----------------------------------------------------------------------------
def test_switch_off_reads_nothing_extra(monkeypatch):
    monkeypatch.setattr(line_split, 'SPLIT_FUSED', False)
    analysis = _analysis([[(10, 60), (160, 210)]])
    reader = StubReader([])
    lines = split_fused_lines(analysis, analysis.crops(), _whole(['x']), reader)
    assert len(lines) == 1 and reader.calls == []


# -----------------------------------------------------------------------------
# test_half_crop_masks_other_lines_ink
# Checks: When a crop box overlaps another line, that line's ink is painted white so the
#         reader sees only the line it is meant to read.
# How: Crop a box covering both rows for row 0; assert row 1's ink is white and row 0's ink
#      is still black.
# -----------------------------------------------------------------------------
def test_half_crop_masks_other_lines_ink():
    analysis = _analysis([[(10, 60), (160, 210)], [(10, 60)]])
    # A box covering both rows: row 1's ink must be painted out of row 0's crop.
    crop = analysis.crop((0, 0, 300, 60), 0)
    assert (crop[35:45, 10:60] == 255).all() and (crop[5:15, 10:60] == 0).all()
