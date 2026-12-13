# =============================================================================
# FILE: reference_ocr.py
# PURPOSE: The teammate's original handwriting OCR code: it finds each written line on a page and reads it with TrOCR (or, for maths pages, with TexTeller and TrOCR side by side).
# WHERE IT FITS: Kept unchanged in behaviour as the baseline for comparison. handwriting_ocr.HandwritingOCR subclasses the HandwritingOCR class here, and newer files reuse its helpers (binarize, estimate_skew, estimate_line_pitch, tidy_spacing, find_rules, find_lines, read_grayscale).
# MAIN PARTS: tidy_spacing, mean_confidence, has_repetition_loop, choose_reading, read_grayscale, binarize, estimate_skew, straighten, find_rules, estimate_line_pitch, text_components, trim_stray_marks, find_lines, HandwritingOCR
# =============================================================================
import os
import re
import json

from project_environment import configure_environment

configure_environment()

import cv2
import numpy as np
import torch
from PIL import Image


# -----------------------------------------------------------------------------
# tidy_spacing(text)
# Summary: Removes the stray spaces TrOCR puts before closing punctuation and after opening brackets, so 'word .' becomes 'word.'.
# How it works:
#   1. Delete any whitespace that comes just before . , : ; ! ? ) ] or }.
#   2. Delete any whitespace that comes just after ( [ or {.
# Returns: the tidied text string.
# -----------------------------------------------------------------------------
def tidy_spacing(text):
    """Remove the spaces TrOCR puts around punctuation.

    TrOCR was trained on transcripts written as 'word .' and 'tune , time',
    so it outputs them that way. Hyphens and dashes are left alone.
    """
    text = re.sub(r"\s+([.,:;!?)\]}])", r"\1", text)
    text = re.sub(r"([(\[{])\s+", r"\1", text)
    return text


# ---------------------------------
# Math path helpers
# ---------------------------------

# How much more sure TexTeller must be than TrOCR (in average log-probability
# per token) before a line is kept as a formula. On the math test pages,
# TexTeller beat TrOCR by 0.12 or more on every formula line, but was
# also slightly ahead on one line of words ("to 38220 and 196 to obtain HCf").
TEXT_MARGIN = 0.05


# -----------------------------------------------------------------------------
# mean_confidence(scores, tokens)
# Summary: Measures how sure a model was about the text it generated, as the average log-probability of each token it picked.
# How it works:
#   1. For each generation step, turn the raw scores into log-probabilities (log-softmax).
#   2. Take the log-probability of the token that was actually chosen at that step.
#   3. Average these values over all steps.
# Returns: a float; 0 means completely sure, more negative means less sure.
# -----------------------------------------------------------------------------
def mean_confidence(scores, tokens):
    """Average log-probability a model gave to each token it chose.

    scores holds the model's raw scores for every step of generation, and
    tokens the token chosen at each step. 0 means completely sure; the
    further below 0, the less sure.
    """
    chosen = [
        torch.log_softmax(step[0].float(), dim=-1)[token]
        for step, token in zip(scores, tokens)
    ]
    return float(torch.stack(chosen).mean())


# -----------------------------------------------------------------------------
# has_repetition_loop(latex)
# Summary: Spots a model that got stuck, by checking whether any piece of 6 or more characters repeats 3 or more times in a row.
# Returns: True if such a repeat is found, otherwise False.
# -----------------------------------------------------------------------------
def has_repetition_loop(latex):
    """True if a piece of 6 or more characters repeats 3 or more times in a
    row, a sign that the model got stuck and wrote the same thing until it
    ran out of room."""
    return re.search(r"(.{6,}?)\1{2,}", latex, flags=re.DOTALL) is not None


# -----------------------------------------------------------------------------
# choose_reading(latex, latex_confidence, text, text_confidence)
# Summary: Decides whether to keep TexTeller's LaTeX reading or TrOCR's plain-text reading for one line of a maths page.
# How it works:
#   1. TexTeller wins only if its confidence beats TrOCR's by more than TEXT_MARGIN (0.05) and its output has no repetition loop.
#   2. If it wins, strip any surrounding \[ \] or $$ markers, squeeze the LaTeX onto one line and wrap it in single $ signs.
#   3. Otherwise return TrOCR's text with its punctuation spacing tidied.
# Returns: the chosen reading as a string.
# -----------------------------------------------------------------------------
def choose_reading(latex, latex_confidence, text, text_confidence):
    """Pick TexTeller's or TrOCR's reading of one line.

    TexTeller's reading wins only if it is clearly more confident and not
    stuck in a loop. It is returned on one line between $ signs; TrOCR's
    reading is returned as plain text.
    """
    if (latex_confidence > text_confidence + TEXT_MARGIN
            and not has_repetition_loop(latex)):
        latex = re.sub(r"^\s*(\\\[|\$\$)|(\\\]|\$\$)\s*$", "", latex)
        return "$" + " ".join(latex.split()) + "$"

    return tidy_spacing(text)


# -----------------------------------------------------------------------------
# read_grayscale(image_path)
# Summary: Opens an image file as a grayscale array, working with non-English file paths and placing see-through images on white paper.
# How it works:
#   1. Read the raw bytes with numpy and decode them with OpenCV as grayscale (cv2.imread fails on some Windows paths).
#   2. Raise ValueError if the file could not be decoded.
#   3. Decode again unchanged to see whether the image has an alpha (transparency) channel of the same size.
#   4. If it does, scale alpha to 0-1 and blend the image over white (255), so transparent areas become paper instead of black.
# Returns: a uint8 grayscale image.
# -----------------------------------------------------------------------------
def read_grayscale(image_path):
    """Read an image file as grayscale.

    Reads the bytes first and decodes them, because cv2.imread can't open
    paths with non-English letters on Windows.

    An image with a see-through background is laid on white paper. Read
    plainly, see-through pixels take whatever colour is stored under them,
    often black, which turns the whole page black.
    """
    data = np.fromfile(image_path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    has_alpha = (raw is not None and raw.ndim == 3
                 and raw.shape[2] in (2, 4) and raw.shape[:2] == image.shape)

    if has_alpha:
        alpha = raw[..., -1].astype(np.float32)
        if np.issubdtype(raw.dtype, np.integer):
            alpha /= np.iinfo(raw.dtype).max
        image = image * alpha + 255 * (1 - alpha)
        image = np.clip(np.rint(image), 0, 255).astype(np.uint8)

    return image


# ---------------------------------
# Line detection helpers
# ---------------------------------

# -----------------------------------------------------------------------------
# binarize(image)
# Summary: Splits a grayscale page into ink and paper using an adaptive Gaussian threshold (31-pixel neighbourhood, offset 15), so uneven lighting is handled.
# Returns: a binary image with ink pixels 255 and paper 0.
# -----------------------------------------------------------------------------
def binarize(image):
    """Ink pixels 255, paper 0."""
    return cv2.adaptiveThreshold(
        image, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31, 15
    )


# -----------------------------------------------------------------------------
# estimate_skew(binary, max_angle=5.0)
# Summary: Finds the small rotation angle that makes the page's lines of writing level.
# How it works:
#   1. Scale large images down so the longest side is at most 1000 pixels (the angle does not change).
#   2. List every angle from -max_angle to +max_angle in 0.1 degree steps.
#   3. For each angle, rotate the ink image and add up the ink in each row; score how sharp that row profile is (sum of squared differences between neighbouring rows).
#   4. Keep the angle with the highest score, because level lines pile their ink into the fewest rows.
# Returns: the best angle in degrees, as a float.
# -----------------------------------------------------------------------------
def estimate_skew(binary, max_angle=5.0):
    """Angle in degrees that levels the page's lines.

    Tries every angle up to max_angle either way, 0.1 degrees apart, and
    keeps the one whose row-ink profile has the sharpest peaks: when lines
    of writing (and ruled lines) are level, their ink piles into as few
    rows as possible. The sharpness can have narrow peaks and false bumps,
    so a coarse search refined around its best angle can miss the right one.
    """

    # Large photos are scaled down first; the angle doesn't change
    scale = min(1.0, 1000.0 / max(binary.shape))
    if scale < 1.0:
        binary = cv2.resize(binary, None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_AREA)

    height, width = binary.shape
    centre = (width / 2, height / 2)

    # sharpness: rotates the ink image by the given angle and scores how peaky its row-ink profile is (higher = more level).
    def sharpness(angle):
        matrix = cv2.getRotationMatrix2D(centre, float(angle), 1.0)
        rotated = cv2.warpAffine(binary, matrix, (width, height),
                                 flags=cv2.INTER_NEAREST, borderValue=0)
        profile = rotated.sum(axis=1, dtype=np.float64)
        return float(np.sum(np.diff(profile) ** 2))

    angles = np.round(np.arange(-max_angle, max_angle + 1e-9, 0.1), 1)
    return float(max(angles, key=sharpness))


# -----------------------------------------------------------------------------
# straighten(image, binary)
# Summary: Rotates a slightly tilted page so its lines are level, but leaves tiny tilts alone to avoid blurring thin pen strokes.
# How it works:
#   1. Estimate the tilt angle with estimate_skew; if it is under 0.5 degrees, return the image as it is.
#   2. Work out the paper colour as the median brightness of the non-ink pixels (255 if there are none).
#   3. Rotate the image about its centre, filling the uncovered corners with that paper colour.
# Returns: the (possibly rotated) grayscale image.
# -----------------------------------------------------------------------------
def straighten(image, binary):
    """Rotate a slightly tilted photo so its lines are level.

    Tilts under 0.5 degrees are left alone: line detection copes with
    them, and rotating blurs thin pen strokes, which costs accuracy. The
    corners uncovered by the rotation are filled with the paper colour.
    """

    angle = estimate_skew(binary)
    if abs(angle) < 0.5:
        return image

    height, width = image.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    background = image[binary == 0]
    paper = int(np.median(background)) if background.size else 255

    return cv2.warpAffine(image, matrix, (width, height),
                          flags=cv2.INTER_LINEAR,
                          borderValue=paper)


# -----------------------------------------------------------------------------
# find_rules(binary)
# Summary: Builds a mask of long straight strokes such as notebook rules, margin lines and underlines, so they can be removed before reading the handwriting.
# How it works:
#   1. Morphological opening with a wide flat kernel (at least 40 px, or a tenth of the page width) keeps only long horizontal strokes.
#   2. Opening with a tall thin kernel (at least 40 px, or a quarter of the page height) keeps only long vertical strokes.
#   3. Combine the two and dilate by 3x3 to catch the soft edge pixels around each rule.
# Returns: a binary mask (255 where a rule is).
# -----------------------------------------------------------------------------
def find_rules(binary):
    """Mask of long straight strokes: notebook rules, margin lines and
    underlines. Handwriting strokes are much shorter than the kernels."""

    height, width = binary.shape

    horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, width // 10), 1))
    )

    vertical = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, height // 4)))
    )

    rules = cv2.bitwise_or(horizontal, vertical)

    # Include the anti-aliased edge pixels around each rule
    return cv2.dilate(rules, np.ones((3, 3), np.uint8))


# -----------------------------------------------------------------------------
# estimate_line_pitch(profile)
# Summary: Estimates the distance in pixels between neighbouring text lines from how the row-ink profile repeats.
# How it works:
#   1. Smooth the profile with a 5-row moving average and subtract its mean.
#   2. If the result is all zero (no variation), give up and return None.
#   3. Compute the autocorrelation (how well the profile matches a shifted copy of itself), normalised so a shift of 0 scores 1.
#   4. Walk shifts from 10 pixels upwards and return the first one that is a local peak (within 5 rows either side) and stronger than 0.05.
# Returns: the line spacing in pixels, or None if no repeat is found.
# -----------------------------------------------------------------------------
def estimate_line_pitch(profile):
    """Distance in pixels between neighbouring text lines, from the
    autocorrelation of the row-ink profile. None if there is no repeat.

    Takes the first repeat stronger than 0.05. Unevenly spaced lines, or a
    page left slightly tilted, give only a weak repeat at the true spacing
    (about 0.1); passing it over picks a multiple of the spacing, which
    makes every letter look too small to be writing.
    """

    smooth = np.convolve(profile, np.ones(5) / 5, mode="same")
    centred = smooth - smooth.mean()
    energy = float(np.dot(centred, centred))

    if energy == 0:
        return None

    autocorr = np.correlate(centred, centred, mode="full")
    autocorr = autocorr[len(centred) - 1:] / energy

    for lag in range(10, len(autocorr) - 5):
        window = autocorr[lag - 5:lag + 6]
        if autocorr[lag] > 0.05 and autocorr[lag] == window.max():
            return lag

    return None


# -----------------------------------------------------------------------------
# text_components(stats, pitch, width, height)
# Summary: Decides, for each connected blob of ink, whether it could be part of handwriting or is noise to ignore.
# How it works:
#   1. Mark specks: blobs smaller than max(4, 1% of pitch squared) pixels.
#   2. Mark broken pieces of ruled lines: blobs at most 2 px tall and at least 4 px wide.
#   3. Mark side marks: narrow blobs (under 0.3 of the line pitch) lying within 3% of the left or right edge.
#   4. Mark cut-off tails: short blobs (under half the pitch) touching the top or bottom edge.
#   5. Everything not marked is text; label 0 (the background) is always excluded.
# Returns: a boolean array, one entry per blob label.
# -----------------------------------------------------------------------------
def text_components(stats, pitch, width, height):
    """For each connected blob of ink, whether it can be part of a word.

    Left out: specks of dust, pieces of a faint ruled line that broke up
    during thresholding, marks along the left or right edge of the page,
    and the tails of a line cut off by the top or bottom edge.
    """

    x = stats[:, cv2.CC_STAT_LEFT]
    y = stats[:, cv2.CC_STAT_TOP]
    w = stats[:, cv2.CC_STAT_WIDTH]
    h = stats[:, cv2.CC_STAT_HEIGHT]
    area = stats[:, cv2.CC_STAT_AREA]

    speck = area < max(4, 0.01 * pitch * pitch)
    broken_rule = (h <= 2) & (w >= 4)

    edge = 0.03 * width
    side_mark = ((x + w <= edge) | (x >= width - edge)) & (w < 0.3 * pitch)
    cut_off = ((y == 0) | (y + h >= height)) & (h < 0.5 * pitch)

    is_text = ~(speck | broken_rule | side_mark | cut_off)
    is_text[0] = False  # label 0 is the background
    return is_text


# -----------------------------------------------------------------------------
# trim_stray_marks(own, pitch)
# Summary: Finds the left and right edges of a line's real writing, dropping stray marks at either end.
# How it works:
#   1. Find the columns that contain ink and split them into pieces wherever the gap is wider than 1.5 line spacings.
#   2. A piece counts as stray if it is narrower than half a line spacing, holds under 3% of the line's ink, or ends above the middle row of the line's writing (a tail hanging from the line above).
#   3. Drop stray pieces from the left end, then from the right end, always keeping at least one piece.
# Returns: (left column, right column) of the remaining writing, both inclusive.
# -----------------------------------------------------------------------------
def trim_stray_marks(own, pitch):
    """Left and right column of a line's writing, given a mask of its ink.

    The columns are split wherever there is a gap wider than 1.5 line
    spacings. A piece at either end is left out as a stray mark if it is
    narrower than half a line spacing, holds under 3% of the line's ink
    (blots, show-through from the back of the page), or ends above the
    middle of the line's writing (letter tails hanging down from the line
    above; real words reach down to the baseline).
    """

    column_ink = own.sum(axis=0)
    cols = np.flatnonzero(column_ink)
    breaks = np.flatnonzero(np.diff(cols) > 1.5 * pitch)
    starts = np.concatenate(([cols[0]], cols[breaks + 1]))
    ends = np.concatenate((cols[breaks], [cols[-1]]))
    total = column_ink.sum()
    middle_row = np.nonzero(own)[0].mean()

    # stray: True if piece i is too narrow, too faint, or hangs above the line's middle row.
    def stray(i):
        piece = own[:, starts[i]:ends[i] + 1]
        narrow = ends[i] - starts[i] + 1 < 0.5 * pitch
        faint = piece.sum() < 0.03 * total
        hanging = np.flatnonzero(piece.any(axis=1))[-1] < middle_row
        return narrow or faint or hanging

    first, last = 0, len(starts) - 1
    while first < last and stray(first):
        first += 1
    while last > first and stray(last):
        last -= 1

    return int(starts[first]), int(ends[last])


# -----------------------------------------------------------------------------
# find_lines(ink)
# Summary: Splits a page of ink (rules already removed) into separate text lines and gives each line a tight box.
# How it works:
#   1. Count ink per row, estimate the line spacing (pitch); if none is found, treat all the ink as one line.
#   2. Label connected blobs of ink, keep only those that look like text, and smooth the row profile of that text.
#   3. Pick peaks in the profile (highest first, at least 0.6 pitch apart) as line centres, and cut between neighbouring peaks at the middle of the lowest stretch.
#   4. Give each blob to the line its centre falls in; blobs taller than 1.5 pitch are split row by row instead.
#   5. For each line, trim stray marks, find its top/bottom/left/right, and drop lines with under 10% of the median line's ink.
#   6. Pad each box a little (vertically max(2, pitch/6), horizontally max(4, pitch/4)), clipped to the page.
# Returns: (lines, owner) where lines is a list of (line number, (top, bottom, left, right)) and owner gives each ink pixel's line number or -1.
# -----------------------------------------------------------------------------
def find_lines(ink):
    """Split a page of ink (rules already removed) into text lines.

    Each line shows up as a peak in the row-ink profile. Peaks are taken
    at least 0.6 line spacings apart, and neighbouring lines are divided
    at the lowest point between their peaks. Each blob of ink then goes to
    the line its centre falls in, so a letter's tail that hangs into the
    next line still belongs to its own line.

    Returns (lines, owner):
      lines  list of (line number, (top, bottom, left, right)), top to
             bottom; bottom and right are exclusive
      owner  array the size of the page giving the line number of every
             ink pixel, or -1
    """

    height, width = ink.shape
    owner = np.full((height, width), -1, dtype=np.int32)

    raw_profile = np.sum(ink > 0, axis=1).astype(float)
    rows_with_ink = np.flatnonzero(raw_profile)
    if rows_with_ink.size == 0:
        return [], owner

    pitch = estimate_line_pitch(raw_profile)
    if pitch is None:
        # No repeating lines: treat all the ink as one line
        pitch = max(20, int(rows_with_ink[-1] - rows_with_ink[0] + 1))

    _, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (ink > 0).astype(np.uint8), connectivity=8
    )
    text = text_components(stats, pitch, width, height)[labels]

    profile = text.sum(axis=1).astype(float)
    if not profile.any():
        return [], owner

    window = max(3, pitch // 4) | 1
    smooth = np.convolve(profile, np.ones(window) / window, mode="same")

    # Candidate peaks, highest first, kept if far enough from those taken
    floor = 0.1 * smooth.max()
    candidates = [
        y for y in range(1, height - 1)
        if smooth[y] >= floor
        and smooth[y] >= smooth[y - 1]
        and smooth[y] > smooth[y + 1]
    ]
    candidates.sort(key=lambda y: smooth[y], reverse=True)

    min_gap = int(0.6 * pitch)
    peaks = []
    for y in candidates:
        if all(abs(y - p) >= min_gap for p in peaks):
            peaks.append(y)
    peaks.sort()

    # Divide neighbouring peaks at the middle of the lowest stretch
    cuts = [0]
    for upper, lower in zip(peaks, peaks[1:]):
        between = smooth[upper:lower + 1]
        lowest = np.flatnonzero(between <= between.min() + 1e-9)
        cuts.append(upper + int(lowest[len(lowest) // 2]))
    cuts.append(height)

    # Give every blob to the line its centre is in. A blob taller than
    # 1.5 line spacings (two lines joined by a stroke) is split row by row.
    row_line = np.searchsorted(cuts, np.arange(height), side="right") - 1
    centre_rows = np.clip(centroids[:, 1].astype(int), 0, height - 1)
    blob_line = row_line[centre_rows]
    tall = stats[:, cv2.CC_STAT_HEIGHT] > 1.5 * pitch

    owner = np.where(tall[labels], row_line[:, None], blob_line[labels])
    owner[labels == 0] = -1

    # Box each line around its own writing
    found = []
    for number in range(len(peaks)):
        own = text & (owner == number)

        if not own.any():
            continue

        left, right = trim_stray_marks(own, pitch)
        rows = np.flatnonzero(own[:, left:right + 1].any(axis=1))
        amount = int(own[:, left:right + 1].sum())

        found.append((number, rows[0], rows[-1], left, right, amount))

    if not found:
        return [], owner

    median_amount = float(np.median([f[5] for f in found]))
    pad_y = max(2, pitch // 6)
    pad_x = max(4, pitch // 4)

    lines = []
    for number, top, bottom, left, right, amount in found:

        # Too little ink to be a line of writing
        if amount < 0.1 * median_amount:
            continue

        lines.append((number, (
            max(0, top - pad_y),
            min(height, bottom + pad_y + 1),
            max(0, left - pad_x),
            min(width, right + pad_x + 1),
        )))

    return lines, owner


# -----------------------------------------------------------------------------
# HandwritingOCR
# Summary: The original OCR engine: finds the lines on a page, then reads them with TrOCR (text pages) or TexTeller plus TrOCR (maths pages).
# How it works:
#   1. Models are loaded lazily, only when first needed.
#   2. _analyse_page straightens and cleans the page and finds the line boxes; prepare_line_images cuts out each line.
#   3. recognize_text / recognize_math read the lines; recognize picks between them and save_transcript writes the result.
# Returns: (class) used through its methods; subclassed by handwriting_ocr.HandwritingOCR.
# -----------------------------------------------------------------------------
class HandwritingOCR:

    # -----------------------------------------------------------------------------
    # __init__(self)
    # Summary: Sets up an empty engine: picks the device and leaves all models unloaded until they are needed.
    # How it works:
    #   1. Use the GPU ('cuda') if available, otherwise the CPU.
    #   2. Set the TrOCR processor/model and TexTeller model/tokenizer to None.
    # Returns: nothing.
    # -----------------------------------------------------------------------------
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = None
        self.trocr_model = None
        self.texteller_model = None
        self.texteller_tokenizer = None

    # ---------------------------------
    # 1. Load TrOCR only when required
    # ---------------------------------
    # -----------------------------------------------------------------------------
    # load_trocr(self)
    # Summary: Loads the TrOCR processor and model the first time they are needed.
    # How it works:
    #   1. If the processor is already loaded, do nothing.
    #   2. Read the model name and pinned revision from ocr_config.json next to this file.
    #   3. Load the processor and model from Hugging Face at that revision, move the model to the device and switch it to evaluation mode.
    # Returns: True.
    # -----------------------------------------------------------------------------
    def load_trocr(self):

        if self.processor is None:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            with open(os.path.join(os.path.dirname(__file__), "ocr_config.json"), encoding="utf-8") as file:
                config = json.load(file)
            model_name = config["model_name"]
            revision = config["model_revision"]

            self.processor = TrOCRProcessor.from_pretrained(model_name, revision=revision)

            self.trocr_model = VisionEncoderDecoderModel.from_pretrained(
                model_name, revision=revision
            ).to(self.device)

            self.trocr_model.eval()

        return True

    # -----------------------------------------------------------------------------
    # load_texteller(self)
    # Summary: Loads the TexTeller maths model and tokenizer the first time they are needed.
    # How it works:
    #   1. If the model is already loaded, do nothing.
    #   2. Import texteller; if it is missing, raise ImportError telling the user to activate .venv_math.
    #   3. Load the model, move it to the device, set evaluation mode, and load the tokenizer.
    # Returns: True.
    # -----------------------------------------------------------------------------
    def load_texteller(self):

        if self.texteller_model is None:
            try:
                from texteller import load_model, load_tokenizer
            except ImportError as error:
                raise ImportError(
                    "The math path needs TexTeller, which is installed only "
                    "in the math environment. Activate .venv_math first."
                ) from error

            self.texteller_model = load_model().to(self.device)
            self.texteller_model.eval()
            self.texteller_tokenizer = load_tokenizer()

        return True

    # -----------------------------------------------------------------------------
    # _read_with_trocr(self, line)
    # Summary: Reads one line image with TrOCR and reports how confident it was.
    # How it works:
    #   1. Convert the grayscale crop to an RGB image and turn it into model input with the processor.
    #   2. Generate up to 128 tokens without gradients, keeping the per-step scores.
    #   3. Decode the tokens to text and compute the mean confidence of the chosen tokens (skipping the start token).
    # Returns: (text with outer spaces stripped, confidence float).
    # -----------------------------------------------------------------------------
    def _read_with_trocr(self, line):
        """TrOCR's reading of one line image, and its confidence."""

        pixel_values = self.processor(
            images=Image.fromarray(line).convert("RGB"),
            return_tensors="pt"
        ).pixel_values.to(self.device)

        with torch.no_grad():
            output = self.trocr_model.generate(
                pixel_values,
                max_new_tokens=128,
                output_scores=True,
                return_dict_in_generate=True
            )

        text = self.processor.batch_decode(
            output.sequences,
            skip_special_tokens=True
        )[0]

        return text.strip(), mean_confidence(output.scores, output.sequences[0, 1:])

    # -----------------------------------------------------------------------------
    # _read_with_texteller(self, line)
    # Summary: Reads one line image with TexTeller as LaTeX and reports how confident it was.
    # How it works:
    #   1. Convert the crop to RGB and apply TexTeller's own image transform.
    #   2. Generate greedily (one beam, no sampling) for up to 256 tokens, keeping the per-step scores.
    #   3. Decode the tokens, remove style commands and format the LaTeX.
    #   4. Compute the mean confidence of the chosen tokens.
    # Returns: (LaTeX string, confidence float).
    # -----------------------------------------------------------------------------
    def _read_with_texteller(self, line):
        """TexTeller's LaTeX reading of one line image, and its confidence."""

        from transformers import GenerationConfig
        from texteller.api import format_latex
        from texteller.utils import remove_style, transform

        tokenizer = self.texteller_tokenizer
        pixel_values = torch.stack(
            transform([cv2.cvtColor(line, cv2.COLOR_GRAY2RGB)])
        ).to(self.device)

        # 256 tokens is several times the longest line on the test pages,
        # and stops a model stuck in a loop from running for long.
        config = GenerationConfig(
            max_new_tokens=256,
            num_beams=1,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id
        )

        with torch.no_grad():
            output = self.texteller_model.generate(
                pixel_values,
                generation_config=config,
                output_scores=True,
                return_dict_in_generate=True
            )

        latex = tokenizer.decode(output.sequences[0], skip_special_tokens=True)
        latex = format_latex(remove_style(latex))

        return latex, mean_confidence(output.scores, output.sequences[0, 1:])

    # ---------------------------------
    # 2. Detect handwritten text lines
    # ---------------------------------

    # -----------------------------------------------------------------------------
    # segment_text_lines(self, image_path)
    # Summary: Gives just the box of each written line on the page, using _analyse_page.
    # Returns: a list of (top, bottom, left, right) boxes, top to bottom.
    # -----------------------------------------------------------------------------
    def segment_text_lines(self, image_path):
        """Return one (top, bottom, left, right) box per written line,
        top to bottom. Bottom and right are exclusive."""

        _, _, lines, _ = self._analyse_page(image_path)
        return [box for _, box in lines]

    # ---------------------------------
    # 3. Prepare the line images TrOCR reads
    # ---------------------------------

    # -----------------------------------------------------------------------------
    # prepare_line_images(self, image_path)
    # Summary: Cuts out a clean grayscale image of each written line, ready for the model to read.
    # How it works:
    #   1. Analyse the page to get the rule-free image, the paper colour, the line boxes and the owner map.
    #   2. For each line, copy its box from the clean image.
    #   3. Find ink in the box that belongs to other lines, grow it slightly (3x3 dilation) and paint it with the paper colour.
    # Returns: a list of grayscale line images, top to bottom.
    # -----------------------------------------------------------------------------
    def prepare_line_images(self, image_path):
        """Return a grayscale image of each written line, top to bottom.

        Ruled lines, margins and underlines are painted out, and so is any
        ink from the lines above and below that reaches into the box.
        """

        clean, paper, lines, owner = self._analyse_page(image_path)
        images = []

        for number, (top, bottom, left, right) in lines:

            crop = clean[top:bottom, left:right].copy()
            region = owner[top:bottom, left:right]

            others = ((region >= 0) & (region != number)).astype(np.uint8)

            if others.any():
                others = cv2.dilate(others, np.ones((3, 3), np.uint8)) > 0
                crop[others & (region != number)] = paper

            images.append(crop)

        return images

    # -----------------------------------------------------------------------------
    # _analyse_page(self, image_path)
    # Summary: Does the shared page preparation: straightens the page, removes ruled lines and finds the text lines.
    # How it works:
    #   1. Read the page as grayscale, straighten it, then binarise it into ink and paper.
    #   2. Find ruled lines and subtract them from the ink.
    #   3. If there are rules, paint over them (OpenCV inpainting) in the image the model will read.
    #   4. Work out the paper colour as the median of non-ink pixels, then run find_lines on the rule-free ink.
    # Returns: (clean image, paper colour, lines, owner map).
    # -----------------------------------------------------------------------------
    def _analyse_page(self, image_path):

        image = read_grayscale(image_path)
        image = straighten(image, binarize(image))
        binary = binarize(image)

        rules = find_rules(binary)
        ink = cv2.subtract(binary, rules)

        # Paint over the rules in the image TrOCR will read
        if rules.any():
            clean = cv2.inpaint(image, rules, 3, cv2.INPAINT_TELEA)
        else:
            clean = image

        background = image[binary == 0]
        paper = int(np.median(background)) if background.size else 255

        lines, owner = find_lines(ink)

        return clean, paper, lines, owner

    # ---------------------------------
    # 4. Recognize ordinary handwriting
    # ---------------------------------

    # -----------------------------------------------------------------------------
    # recognize_text(self, image_path)
    # Summary: Reads an ordinary handwritten page line by line with TrOCR.
    # How it works:
    #   1. Load TrOCR if needed and prepare the line images.
    #   2. Print how many lines were kept.
    #   3. Read each line with TrOCR and tidy its punctuation spacing.
    # Returns: the transcript, one line of text per detected line, joined with newlines.
    # -----------------------------------------------------------------------------
    def recognize_text(self, image_path):

        self.load_trocr()

        lines = self.prepare_line_images(image_path)

        print(f"Text lines retained: {len(lines)}")

        recognized_lines = []

        for line in lines:
            text, _ = self._read_with_trocr(line)
            recognized_lines.append(tidy_spacing(text))

        return "\n".join(recognized_lines)

    # ---------------------------------
    # 5. Recognize mathematical handwriting
    # ---------------------------------

    # -----------------------------------------------------------------------------
    # recognize_math(self, image_path)
    # Summary: Reads a maths page line by line, keeping either TexTeller's LaTeX or TrOCR's text for each line.
    # How it works:
    #   1. Raise FileNotFoundError if the image does not exist.
    #   2. Load TexTeller and TrOCR, prepare the line images and print how many lines were kept.
    #   3. Read each line with both models and keep the better reading using choose_reading.
    # Returns: the transcript, one reading per line, joined with newlines.
    # -----------------------------------------------------------------------------
    def recognize_math(self, image_path):
        """Read a page of maths line by line.

        Each line is read by both TexTeller and TrOCR, and the more
        confident reading is kept (see choose_reading): formulas come out
        as LaTeX between $ signs, sentences as plain text.
        """

        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        self.load_texteller()
        self.load_trocr()

        lines = self.prepare_line_images(image_path)

        print(f"Math page lines retained: {len(lines)}")

        recognized_lines = []

        for line in lines:
            latex, latex_confidence = self._read_with_texteller(line)
            text, text_confidence = self._read_with_trocr(line)
            recognized_lines.append(choose_reading(
                latex, latex_confidence, text, text_confidence
            ))

        return "\n".join(recognized_lines)

    # ---------------------------------
    # 6. Common recognition interface
    # ---------------------------------

    # -----------------------------------------------------------------------------
    # recognize(self, image_path, document_type="text")
    # Summary: Main entry point: reads a page as either text or maths and packages the result.
    # How it works:
    #   1. Raise FileNotFoundError if the image does not exist.
    #   2. Call recognize_text for 'text' or recognize_math for 'math'; any other value raises ValueError.
    #   3. Bundle the file name, document type, transcript and device into a dictionary.
    # Returns: a dict with keys image, document_type, transcript and device.
    # -----------------------------------------------------------------------------
    def recognize(self, image_path, document_type="text"):

        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        if document_type == "text":
            transcript = self.recognize_text(image_path)

        elif document_type == "math":
            transcript = self.recognize_math(image_path)

        else:
            raise ValueError(
                "document_type must be 'text' or 'math'"
            )

        return {
            "image": os.path.basename(image_path),
            "document_type": document_type,
            "transcript": transcript,
            "device": self.device
        }


    # ---------------------------------
    # 7. Save transcript as TXT or JSON
    # ---------------------------------
    # -----------------------------------------------------------------------------
    # save_transcript(self, result, output_path)
    # Summary: Saves a recognition result to disk as JSON (the full dictionary) or TXT (just the transcript).
    # How it works:
    #   1. Read the file extension and create the output folder if it does not exist.
    #   2. For .json, write the whole result dictionary with 4-space indentation, keeping non-English characters.
    #   3. For .txt, write only the transcript text; any other extension raises ValueError.
    # Returns: the output path.
    # -----------------------------------------------------------------------------
    def save_transcript(self, result, output_path):

        extension = os.path.splitext(output_path)[1].lower()

        os.makedirs(
            os.path.dirname(output_path) or ".",
            exist_ok=True
        )

        if extension == ".json":

            with open(output_path, "w", encoding="utf-8") as file:
                json.dump(
                    result,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

        elif extension == ".txt":

            with open(output_path, "w", encoding="utf-8") as file:
                file.write(result["transcript"])

        else:
            raise ValueError("Output must be .txt or .json")

        return output_path
