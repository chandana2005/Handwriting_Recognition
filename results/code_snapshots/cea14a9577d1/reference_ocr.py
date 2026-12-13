import os
import re
import json

from project_environment import configure_environment

configure_environment()

import cv2
import numpy as np
import torch
from PIL import Image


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


def has_repetition_loop(latex):
    """True if a piece of 6 or more characters repeats 3 or more times in a
    row, a sign that the model got stuck and wrote the same thing until it
    ran out of room."""
    return re.search(r"(.{6,}?)\1{2,}", latex, flags=re.DOTALL) is not None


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

def binarize(image):
    """Ink pixels 255, paper 0."""
    return cv2.adaptiveThreshold(
        image, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31, 15
    )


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

    def sharpness(angle):
        matrix = cv2.getRotationMatrix2D(centre, float(angle), 1.0)
        rotated = cv2.warpAffine(binary, matrix, (width, height),
                                 flags=cv2.INTER_NEAREST, borderValue=0)
        profile = rotated.sum(axis=1, dtype=np.float64)
        return float(np.sum(np.diff(profile) ** 2))

    angles = np.round(np.arange(-max_angle, max_angle + 1e-9, 0.1), 1)
    return float(max(angles, key=sharpness))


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


class HandwritingOCR:

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = None
        self.trocr_model = None
        self.texteller_model = None
        self.texteller_tokenizer = None

    # ---------------------------------
    # 1. Load TrOCR only when required
    # ---------------------------------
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

    def segment_text_lines(self, image_path):
        """Return one (top, bottom, left, right) box per written line,
        top to bottom. Bottom and right are exclusive."""

        _, _, lines, _ = self._analyse_page(image_path)
        return [box for _, box in lines]

    # ---------------------------------
    # 3. Prepare the line images TrOCR reads
    # ---------------------------------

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
