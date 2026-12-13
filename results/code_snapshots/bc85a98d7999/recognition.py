"""Phase 4 recognition helpers: batched TrOCR reading, aspect-ratio capping and
crossed-out detection.

These functions take crops produced by ``layout.analyse`` and turn them into
readings. They never tune on, or look at, the ground-truth text: the only inputs
are the pixels and generic geometry. ``raw`` readings are always preserved by the
caller; nothing here rewrites or hides a reading.
"""
import math

import cv2
import numpy as np
import torch

from reference_ocr import binarize, tidy_spacing

# A crop wider than this many times its own height is squashed badly when the
# TrOCR processor resizes it to a fixed 384x384 square. Such crops are split at
# their widest internal whitespace gaps so no single piece is over-compressed.
# Chosen from the geometry of the resize (not from any image's reading) and
# measured on DEV; see PHASE4_REPORT.md.
SPLIT_ASPECT = 8.0

# Whether read_lines splits wide crops by default: 0 means off. Splitting helped
# trocr-base (PHASE4_REPORT.md) but not trocr-large, which reads whole wide lines
# better: on DEV item accuracy tied (31.5% vs 31.7%) and character error rate fell
# from 39.5% to 35.2% with splitting off (MODEL_COMPARISON_REPORT.md). Pass
# max_aspect=SPLIT_ASPECT to read_lines to turn it back on.
MAX_ASPECT = 0

# Most TrOCR lines on this data decode in far fewer than this many tokens; the
# cap only stops a crop that confuses the model from generating forever.
MAX_NEW_TOKENS = 64

# Candidate readings kept per line during decoding. 1 is greedy decoding (one
# reading); a higher fixed count is beam search. See MODEL_COMPARISON_REPORT.md.
NUM_BEAMS = 1

# How many crops are fed to the model at once. Bounds peak memory on CPU while
# still amortising the fixed per-call cost across a page's lines.
BATCH_SIZE = 8


def split_wide(crop, max_aspect=SPLIT_ASPECT):
    """Split an over-wide crop into pieces each within ``max_aspect``.

    Cuts fall in internal whitespace (gaps between words) so letters are never
    sliced. A crop already within the cap, or too short to measure, is returned
    unchanged as a single piece.
    """
    height, width = crop.shape[:2]
    if not max_aspect or height <= 0 or width <= max_aspect * height:
        return [crop]

    ink = binarize(crop)
    column_ink = ink.sum(axis=0)
    gap = column_ink == 0

    pieces_wanted = int(math.ceil(width / (max_aspect * height)))
    # Ideal evenly spaced cut columns; each is nudged to the nearest wide gap.
    # A cut is only taken where a genuine whitespace gap exists near the ideal
    # position: a hard cut through the middle of a word would split it in two
    # and read worse than the squash we are trying to avoid.
    search = max(2, width // (pieces_wanted * 3))
    cuts = []
    previous = 0
    for index in range(1, pieces_wanted):
        ideal = round(index * width / pieces_wanted)
        lo = max(previous + 1, ideal - search)
        hi = min(width - 1, ideal + search)
        window = np.flatnonzero(gap[lo:hi])
        if window.size:
            cut = lo + int(window[len(window) // 2])
            if cut > previous:
                cuts.append(cut)
                previous = cut
    bounds = [0, *cuts, width]
    pieces = [crop[:, bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
    return [piece for piece in pieces if piece.shape[1] > 0]


def detect_strikethrough(gray_crop, char_height):
    """True if a long horizontal stroke crosses the middle of the crop.

    Works on the pre-inpaint grayscale crop so a struck-out line is still
    present. A strikethrough is a near-continuous horizontal run spanning most
    of the writing's width, sitting in the central band rather than at the
    baseline (which would be an underline). Conservative by design: it flags for
    review rather than deleting text, so a miss is safer than a false hit.
    """
    height, width = gray_crop.shape[:2]
    if height < 6 or width < 6:
        return False

    ink = binarize(gray_crop)
    # Keep only strokes longer than half the crop width: handwriting strokes are
    # much shorter, a strikethrough runs across the word.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, width // 2), 1))
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)

    band = horizontal[int(0.30 * height):int(0.70 * height)]
    if band.size == 0:
        return False
    coverage = (band > 0).sum(axis=1) / width
    thin = band.shape[0] <= max(4, int(1.2 * char_height))
    return bool(coverage.max() >= 0.55 and (thin or coverage.max() >= 0.75))


def _aggregate(pieces):
    """Join piece readings left to right and combine their confidences.

    Confidence is the token-geometric-mean probability over all pieces (0-1);
    ``min_confidence`` is the least confident piece, a sharper low-reading
    signal. Empty pieces contribute no text and no tokens.
    """
    texts = [p['text'] for p in pieces if p['text']]
    total_logp = sum(p['sum_logp'] for p in pieces)
    tokens = sum(p['tokens'] for p in pieces)
    mean_logp = total_logp / tokens if tokens else float('-inf')
    min_logp = min((p['min_logp'] for p in pieces if p['tokens']), default=float('-inf'))
    return {
        'text': tidy_spacing(' '.join(texts)),
        'confidence': math.exp(mean_logp) if tokens else 0.0,
        'min_confidence': math.exp(min_logp) if tokens else 0.0,
    }


def read_lines(model, processor, device, line_crops, max_aspect=MAX_ASPECT,
               batch_size=BATCH_SIZE, max_new_tokens=MAX_NEW_TOKENS, num_beams=NUM_BEAMS):
    """Read every line on a page with batched, aspect-capped TrOCR.

    ``line_crops`` is one grayscale crop per detected line, in reading order.
    Returns one reading dict per line: ``raw`` (the untouched join of the
    pieces), ``text`` (spacing tidied), ``confidence`` and ``min_confidence``.
    """
    # Flatten to pieces, remembering which line each piece belongs to.
    pieces = []
    owners = []
    for index, crop in enumerate(line_crops):
        for piece in (split_wide(crop, max_aspect) if max_aspect else [crop]):
            pieces.append(piece)
            owners.append(index)

    readings = [None] * len(pieces)
    pad_id = model.config.decoder.pad_token_id
    for start in range(0, len(pieces), batch_size):
        chunk = pieces[start:start + batch_size]
        images = [cv2.cvtColor(piece, cv2.COLOR_GRAY2RGB) for piece in chunk]
        pixel_values = processor(images=images, return_tensors='pt').pixel_values.to(device)
        with torch.no_grad():
            output = model.generate(
                pixel_values, max_new_tokens=max_new_tokens, num_beams=num_beams,
                do_sample=False, output_scores=True, return_dict_in_generate=True)
        texts = processor.batch_decode(output.sequences, skip_special_tokens=True)
        if num_beams == 1:
            logps = torch.stack([torch.log_softmax(step.float(), dim=-1) for step in output.scores], dim=1)
            generated = output.sequences[:, 1:1 + logps.shape[1]]
            chosen = logps.gather(2, generated.unsqueeze(-1)).squeeze(-1)
        else:
            # Beam search: each step's scores cover every beam, so the chosen
            # token's log-probability is traced back along the winning beam.
            # (transformers' compute_transition_scores needs config.vocab_size,
            # which VisionEncoderDecoder configs lack, so this is done by hand.)
            beams = output.beam_indices
            steps = min(len(output.scores), beams.shape[1], output.sequences.shape[1] - 1)
            generated = output.sequences[:, 1:1 + steps]
            chosen = torch.zeros(generated.shape, dtype=torch.float32)
            for step in range(steps):
                rows = beams[:, step].clamp(min=0)
                chosen[:, step] = output.scores[step][rows, generated[:, step]].float()
        valid = generated != pad_id
        if num_beams != 1:
            valid &= output.beam_indices[:, :generated.shape[1]] >= 0
        for row in range(len(chunk)):
            keep = chosen[row][valid[row]]
            readings[start + row] = {
                'text': texts[row].strip(),
                'sum_logp': float(keep.sum()) if keep.numel() else 0.0,
                'tokens': int(keep.numel()),
                'min_logp': float(keep.min()) if keep.numel() else float('-inf'),
            }

    lines = []
    for index in range(len(line_crops)):
        owned = [readings[position] for position, owner in enumerate(owners) if owner == index]
        raw = ' '.join(piece['text'] for piece in owned if piece['text']).strip()
        aggregated = _aggregate(owned)
        aggregated['raw'] = raw
        lines.append(aggregated)
    return lines
