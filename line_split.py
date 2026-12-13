# =============================================================================
# FILE: line_split.py
# PURPOSE: Finds line boxes that actually hold two list items side by side
#          (e.g. "Rice - 5 kg      Cabbage - 1 pc") and splits them into two
#          lines, only when it is clearly safe to do so.
# WHERE IT FITS: Runs after layout.py has boxed the lines and recognition.py
#          has read them; uses parser.py to judge whether each half is a
#          complete item. Its output lines go on to parser.py.
# MAIN PARTS: SPLIT_FUSED, GAP, MIN_SIDE, SPECK, two_words, complete_item,
#          widest_gap, candidate_split, split_fused_lines
# =============================================================================
"""Split a line box that holds two list items side by side (a fused column).

A short second column (say two items written to the right of the first two rows)
is too small for ``layout.find_columns`` to accept as a column, so each of its
items ends up glued to the left-column item on the same row: "Rice - 5 kg ...
Cabbage - 1 pc" is boxed and read as one line.

The fix is deliberately conservative. A line is split in two only when:

1. it has an internal blank gap at least ``GAP`` letter-heights wide (ordinary
   word spaces are well under one letter-height; small specks such as dots or
   ditto marks do not break a gap), with enough writing on both sides; and
2. the whole-line reading has at least two non-unit words (a cheap check that
   skips the extra reads for ordinary "name ... quantity" lines); and
3. each side, read on its own, is a complete item: a name *and* a quantity.

Rule 3 is the safety net. "Tomato        500 g" has a wide gap, but "500 g" on
its own has no name, so the line stays whole. No lexicon, no labels: the test
is purely "does each half look like an item".

The thresholds come from handwriting geometry and were fixed before the DEV run
(see docs/reports/LINE_SPLIT_REPORT.md); they were not tuned on any page's readings.
"""
import re

import cv2
import numpy as np

from parser import parse_item, normalise_unit

# Master switch (eval.py --no-fused-split turns it off).
SPLIT_FUSED = True
# Minimum blank gap between the two halves, in letter-heights. Word spaces in
# handwriting are roughly 0.3-1 letter-height; a column gutter is several.
GAP = 3.0
# Each side must have at least this much writing, in letter-heights: a name and
# a number need several letters.
MIN_SIDE = 3.0
# Ink blobs smaller than this (both ways, in letter-heights) are specks, dots
# or ditto marks: they may sit in a gutter without closing it.
SPECK = 0.5


# -----------------------------------------------------------------------------
# two_words(text)
# Summary: Quick test on a whole-line reading: does it have at least two
#          words that could be item names? Lines that fail are not split.
# How it works:
#   1. Finds every run of 3 or more letters (digits and underscores excluded).
#   2. Drops the ones that are unit words (normalise_unit recognises them,
#      e.g. "kgs", "pack").
#   3. Checks whether 2 or more words remain: "Rice 5 kg Cabbage 1 pc" passes,
#      "Tomato 500 g" does not.
# Returns: True if there are at least two non-unit words, else False.
# -----------------------------------------------------------------------------
def two_words(text):
    """Cheap pre-check on the whole-line reading: two items need two names, so
    the line must contain at least two words of 3+ letters that are not units.
    Skips the extra reads for the common "Tomato        500 g" line."""
    words = [w for w in re.findall(r'[^\W\d_]{3,}', text or '') if not normalise_unit(w.lower())]
    return len(words) >= 2


# -----------------------------------------------------------------------------
# complete_item(text)
# Summary: Checks whether one half's reading looks like a full item.
# How it works:
#   1. Parses the text with parser.parse_item.
#   2. Counts the letters in the parsed name.
#   3. Passes only if the name has 3 or more letters and the quantity is a
#      number above 0: "Cabbage 1 pc" passes, "500 g" (no name) fails.
# Returns: True for a complete item, else False.
# -----------------------------------------------------------------------------
def complete_item(text):
    """True if a reading parses as a whole item: a name and a positive quantity."""
    parsed = parse_item(text or '')
    letters = sum(c.isalpha() for c in parsed['name'])
    return letters >= 3 and parsed['quantity'] is not None and parsed['quantity'] > 0


# -----------------------------------------------------------------------------
# widest_gap(ink, char_height)
# Summary: Finds the widest blank vertical strip inside a line's writing,
#          ignoring tiny specks such as dots or ditto marks.
# How it works:
#   1. Labels each separate blob of ink; if there is no ink, returns None.
#   2. Treats a blob as solid writing only if its width or height is at least
#      SPECK (0.5) letter-heights; smaller blobs are specks and are ignored.
#   3. Marks every column that contains solid writing, and finds the leftmost
#      and rightmost such columns (the extent of the writing).
#   4. Within that extent, finds runs of blank columns and picks the widest.
#   5. Returns None if there is no writing or no blank run inside it.
# Returns: a tuple (gap_start, gap_end, left, right) in column positions, where
#          left/right are the writing's edges; or None.
# -----------------------------------------------------------------------------
def widest_gap(ink, char_height):
    """(start, end) of the widest blank column run inside ``ink``, ignoring
    specks; or None when there is no internal gap."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if count <= 1:
        return None
    speck = char_height * SPECK
    solid = (stats[:, cv2.CC_STAT_WIDTH] >= speck) | (stats[:, cv2.CC_STAT_HEIGHT] >= speck)
    solid[0] = False
    occupied = solid[labels].any(axis=0)
    columns = np.flatnonzero(occupied)
    if columns.size == 0:
        return None
    left, right = int(columns[0]), int(columns[-1]) + 1
    blank = ~occupied[left:right]
    edges = np.diff(np.r_[False, blank, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if starts.size == 0:
        return None
    widest = int(np.argmax(ends - starts))
    return left + int(starts[widest]), left + int(ends[widest]), left, right


# -----------------------------------------------------------------------------
# candidate_split(analysis, number)
# Summary: Decides from the image alone whether line box ``number`` has a gap
#          wide enough to be two items, and if so works out the two half boxes.
# How it works:
#   1. Takes the ink inside the line's box, keeping only ink that belongs to
#      this line when an owner map is available. A letter height of 0 or less
#      gives None.
#   2. Finds the widest blank gap with widest_gap; no gap gives None.
#   3. Rejects the split if the gap is narrower than GAP (3) letter-heights,
#      or if either side has less than MIN_SIDE (3) letter-heights of writing.
#   4. Cuts at the middle of the gap. Each half is trimmed to its own writing
#      plus a small padding (at least 2 pixels), kept inside the original box.
#   5. If either half has no ink, gives None.
# Returns: a list of two boxes [(x0, y0, x1, y1) left, (x0, y0, x1, y1) right],
#          or None if the line should not be split.
# -----------------------------------------------------------------------------
def candidate_split(analysis, number):
    """Two half boxes for line ``number`` if it has a gutter wide enough, else None."""
    x0, y0, x1, y1 = analysis.boxes[number]
    ink = analysis.ink[y0:y1, x0:x1] > 0
    if analysis.owner is not None:
        ink &= analysis.owner[y0:y1, x0:x1] == number
    char_height = analysis.char_height
    if char_height <= 0:
        return None
    found = widest_gap(ink.astype(np.uint8) * 255, char_height)
    if found is None:
        return None
    start, end, left, right = found
    if end - start < GAP * char_height:
        return None
    if start - left < MIN_SIDE * char_height or right - end < MIN_SIDE * char_height:
        return None
    middle = (start + end) // 2
    pad = max(2, round(char_height * .15))
    halves = []
    for lo, hi in ((0, middle), (middle, x1 - x0)):
        ys, xs = np.nonzero(ink[:, lo:hi])
        if xs.size == 0:
            return None
        # Each half is trimmed to its own writing, so a half that sits higher
        # or lower than the other (a slanted photo) gets its own tight box.
        halves.append((max(x0, x0 + lo + int(xs.min()) - pad), max(y0, y0 + int(ys.min()) - pad),
                       min(x1, x0 + lo + int(xs.max()) + 1 + pad), min(y1, y0 + int(ys.max()) + 1 + pad)))
    return halves


# -----------------------------------------------------------------------------
# split_fused_lines(analysis, crops, readings, read)
# Summary: Main entry point. Splits every line that holds two side-by-side
#          items and returns the page's lines in reading order.
# How it works:
#   1. Pairs each line box with its crop, reading and index. If splitting is
#      switched off (SPLIT_FUSED) or there are no boxes, returns these as is.
#   2. Keeps as candidates only lines whose reading passes two_words and whose
#      image passes candidate_split.
#   3. Crops all candidate halves and reads them in one call to ``read``.
#   4. Accepts a split only if both the left and right half readings pass
#      complete_item; each half's reading keeps the whole-line text in
#      ``split_from``.
#   5. Rebuilds the line list: an accepted line is replaced by its left half,
#      and its right half is held back and added after the last line of the
#      same column, so a short second column is read after the first.
# Returns: a list of (box, crop, reading, owner) tuples, where owner is the
#          index of the original line box.
# -----------------------------------------------------------------------------
def split_fused_lines(analysis, crops, readings, read):
    """Split fused lines and return the page's lines in reading order.

    ``read`` takes a list of crops and returns one reading dict per crop (the
    same shape ``recognition.read_lines`` returns). Returns a list of
    ``(box, crop, reading, owner)`` where ``owner`` is the index of the original
    line box. A split line's two readings carry ``split_from``: the untouched
    reading of the whole line, so nothing the model read is thrown away.
    Right halves are placed after the last line of their column, so a short
    second column is read after the first, as on the page.
    """
    lines = [(box, crop, reading, number)
             for number, (box, crop, reading) in enumerate(zip(analysis.boxes, crops, readings))]
    if not SPLIT_FUSED or not analysis.boxes:
        return lines
    candidates = {}
    for number in range(len(analysis.boxes)):
        if not two_words(readings[number]['raw']):
            continue
        halves = candidate_split(analysis, number)
        if halves is not None:
            candidates[number] = halves
    if not candidates:
        return lines
    half_crops = [analysis.crop(box, number) for number, halves in candidates.items() for box in halves]
    half_readings = read(half_crops)
    accepted = {}
    for index, (number, halves) in enumerate(candidates.items()):
        left, right = half_readings[2 * index], half_readings[2 * index + 1]
        if complete_item(left['raw']) and complete_item(right['raw']):
            whole = readings[number]['raw']
            accepted[number] = [(halves[0], half_crops[2 * index], dict(left, split_from=whole)),
                                (halves[1], half_crops[2 * index + 1], dict(right, split_from=whole))]
    if not accepted:
        return lines

    # column_of: returns the index of the page column whose x-range holds the
    # box's left edge, or the last column if none does.
    def column_of(box):
        for position, (c0, c1) in enumerate(analysis.columns):
            if c0 <= box[0] < c1:
                return position
        return len(analysis.columns) - 1

    out, pending = [], []
    for position, line in enumerate(lines):
        box, crop, reading, number = line
        if number in accepted:
            (left_box, left_crop, left_reading), right = accepted[number]
            out.append((left_box, left_crop, left_reading, number))
            pending.append((right[0], right[1], right[2], number))
        else:
            out.append(line)
        last_in_column = (position + 1 == len(lines)
                          or column_of(lines[position + 1][0]) != column_of(box))
        if last_in_column:
            out.extend(pending)
            pending = []
    return out
