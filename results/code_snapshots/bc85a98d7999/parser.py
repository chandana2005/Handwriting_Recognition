"""Phase 5 structuring: turn one reading into {name, quantity, unit}.

Handles both word orders ("Tomato - 1 kg" and "1kg tomato"), plain and mixed
fractions ("1/2", "1 1/2", "2 1/4" and the unicode forms), "x2"/"2x" multipliers,
and loose unit spellings ("kgs", "lt", "pckt", the cursive "leg"/"lkg" for kg).
Units are normalised to a closed set; names are optionally snapped to a generic
grocery lexicon only on a high-similarity match. ``raw`` is always preserved by
the caller and never overwritten.
"""
import re
import unicodedata

from rapidfuzz import fuzz, process

from grocery_lexicon import LEXICON

# The closed unit set the output uses. ``None`` means no unit (e.g. "Milk").
UNIT_SYNONYMS = {
    'kg': ('kg', 'kgs', 'kilo', 'kilos', 'kilogram', 'kilograms', 'kgg', 'kig', 'leg', 'lkg'),
    'g': ('g', 'gm', 'gms', 'gram', 'grams', 'grm', 'gr'),
    'l': ('l', 'lt', 'ltr', 'ltrs', 'litre', 'liter', 'litres', 'liters', 'lts'),
    'ml': ('ml', 'mll', 'milliliter', 'millilitre', 'milliliters', 'millilitres'),
    'pcs': ('pc', 'pcs', 'pce', 'pces', 'piece', 'pieces', 'nos', 'no'),
    'pack': ('pack', 'packs', 'packet', 'packets', 'pkt', 'pkts', 'pck', 'pckt',
             'pouch', 'box', 'boxes'),
    'bundle': ('bundle', 'bundles', 'bunch', 'bunches', 'bdl'),
    'dozen': ('dozen', 'dozens', 'doz', 'dz', 'dzn'),
    'bottle': ('bottle', 'bottles', 'btl', 'btls'),
}
_SYNONYM_TO_UNIT = {syn: unit for unit, syns in UNIT_SYNONYMS.items() for syn in syns}
_UNIT_KEYS = list(_SYNONYM_TO_UNIT)

_UNICODE_FRACTION = {'½': 0.5, '¼': 0.25, '¾': 0.75, '⅓': 1 / 3, '⅔': 2 / 3,
                     '⅕': 0.2, '⅖': 0.4, '⅗': 0.6, '⅘': 0.8, '⅙': 1 / 6, '⅛': 0.125,
                     '⅜': 0.375, '⅝': 0.625, '⅞': 0.875, '⅐': 1 / 7, '⅑': 1 / 9}
_FRAC = ''.join(_UNICODE_FRACTION)

# Quantity token, longest forms first: mixed "1 1/2", "1 ½", simple "1/2", a bare
# unicode fraction, then a plain integer or decimal.
QUANTITY = re.compile(
    rf'\d+\s+\d+\s*/\s*\d+|\d+\s*[{_FRAC}]|\d+\s*/\s*\d+|[{_FRAC}]|\d+(?:\.\d+)?')
_MULTIPLIER = re.compile(r'(?:^|\s)[x×]\s*(\d+)|(\d+)\s*[x×](?:\s|$)', re.IGNORECASE)

# Lexicon snap: only a near-identical reading is corrected; anything lower keeps
# the raw reading and is flagged. Confidence below this marks a shaky reading.
NAME_SNAP_CUTOFF = 88
CONFIDENCE_CUTOFF = 0.40


def parse_quantity(text):
    """Return the float value of a quantity token, or None."""
    text = text.strip()
    if not text:
        return None
    # Leading integer part before a unicode fraction, e.g. "1½".
    whole = 0.0
    body = text
    match = re.match(rf'(\d+)\s*([{_FRAC}])$', text)
    if match:
        return int(match.group(1)) + _UNICODE_FRACTION[match.group(2)]
    if text in _UNICODE_FRACTION:
        return _UNICODE_FRACTION[text]
    # Mixed fraction "1 1/2".
    match = re.match(r'(\d+)\s+(\d+)\s*/\s*(\d+)$', text)
    if match:
        a, b, c = (int(g) for g in match.groups())
        return a + b / c if c else None
    # Simple fraction "1/2".
    match = re.match(r'(\d+)\s*/\s*(\d+)$', text)
    if match:
        b, c = int(match.group(1)), int(match.group(2))
        return b / c if c else None
    try:
        return float(text)
    except ValueError:
        return None


def normalise_unit(token):
    """Map a unit token to the closed set, or None if it is not a unit.

    Short tokens (1-2 letters) must match a synonym exactly; a stray one-letter
    word should not be fuzzily read as a unit. Longer tokens may match a close
    spelling slip.
    """
    token = token.lower().strip(' .')
    if not token:
        return None
    if token in _SYNONYM_TO_UNIT:
        return _SYNONYM_TO_UNIT[token]
    if len(token) <= 2:
        return None
    match = process.extractOne(token, _UNIT_KEYS, scorer=fuzz.ratio, score_cutoff=80)
    return _SYNONYM_TO_UNIT[match[0]] if match else None


_EDGE_JUNK = '"\'`‘’“”•*·.,:;_-–—|~'


def _clean(text):
    # NFKC turns "¼" into "1⁄4" with a FRACTION SLASH (U+2044); make it a plain
    # "/" so the quantity pattern sees an ordinary fraction. Separate a whole
    # number from a following unicode fraction first, or "1½" would become
    # "11/2" (5.5) instead of "1 1/2" (1.5).
    text = re.sub(rf'(\d)([{_FRAC}])', r'\1 \2', text)
    text = unicodedata.normalize('NFKC', text).replace('⁄', '/')
    # Margin bullets/ticks are often read as a leading quote, "#", "&" or similar;
    # drop any leading run of such marks (but not a bracket, which may be part of
    # the name) before list numbering is looked for.
    text = re.sub(r'^[^\w(\[]+', '', text.strip())
    # List numbering: 1-2 digits, a separator (. ) - :) and then a letter, with or
    # without a space: "1. Milk", "3- Oranges", "7.Kiwi", "2 . Bananas". A
    # quantity such as "1/2 kg", "1.5 kg" or "500 g" does not match.
    text = re.sub(r'^\d{1,2}\s*[.)\-:]\s*(?=[^\W\d_])', '', text)
    text = re.sub(r'[\-–—:]+', ' ', text)      # dashes/colon -> space
    text = re.sub(r'\(\s+', '(', text)                   # "( rava )" -> "(rava)"
    text = re.sub(r'\s+\)', ')', text)
    return ' '.join(text.split())


def _strip_edges(text):
    """Remove junk marks at either end, keeping a bracket only if it is balanced.

    "( Ragi" loses its stray "(" but "semolina (rava)" keeps its closing ")".
    """
    while True:
        before = text
        text = text.strip().strip(_EDGE_JUNK).strip()
        if text.startswith(('(', '[')) and text.count('(') + text.count('[') > text.count(')') + text.count(']'):
            text = text[1:]
        if text.endswith((')', ']')) and text.count(')') + text.count(']') > text.count('(') + text.count('['):
            text = text[:-1]
        if text == before:
            return text


def _clean_name(text):
    return ' '.join(_strip_edges(text).split()).lower()


def parse_item(raw):
    """Parse a raw reading into {name, quantity, unit}. No lexicon snapping here."""
    text = _clean(raw)
    if not text:
        return {'name': '', 'quantity': None, 'unit': None}

    best = None  # (has_unit, start, end_after_unit, quantity, unit)
    for match in QUANTITY.finditer(text):
        quantity = parse_quantity(match.group())
        if quantity is None:
            continue
        unit = None
        start, end = match.start(), match.end()
        # A standalone "x"/"×" just before or after the number is a multiplier
        # ("eggs x12", "2x bread"): absorb it so it does not stay in the name.
        prefix = re.search(r'(?:^|\s)([x×])\s*$', text[:start], re.IGNORECASE)
        if prefix:
            start = prefix.start(1)
        # A stray "/" between number and unit ("3/kg") is a misread dash.
        follower = re.match(r'\s*/?\s*([a-zA-Z.]+)', text[end:])
        if follower:
            mapped = normalise_unit(follower.group(1))
            if mapped:
                unit, end = mapped, end + follower.end()
        if unit is None and not prefix:
            suffix = re.match(r'\s*[x×](?=\s|$)', text[end:], re.IGNORECASE)
            if suffix:
                end += suffix.end()
        candidate = (unit is not None, start, end, quantity, unit)
        # Prefer the first quantity that carries a unit, else the first quantity.
        if best is None or (candidate[0] and not best[0]):
            best = candidate
            if unit is not None:
                break

    if best is None:
        multiplier = _MULTIPLIER.search(text)
        if multiplier:
            value = multiplier.group(1) or multiplier.group(2)
            name = (text[:multiplier.start()] + ' ' + text[multiplier.end():])
            return {'name': _clean_name(name), 'quantity': float(value), 'unit': None}
        return {'name': _clean_name(text), 'quantity': None, 'unit': None}

    _, start, end, quantity, unit = best
    name = _clean_name(text[:start] + ' ' + text[end:])
    if unit is not None:
        # An item has one quantity. With "quantity + unit" found later in the
        # line, a bare leading number ("8 Onions - 3 kg") is a list index, and
        # so is a lone "i", "l" or "|": a margin tick or "1." misread as a letter.
        name = re.sub(r'^(?:\d{1,2}|[il|])\s+(?=[^\W\d_])', '', name)
    return {'name': name, 'quantity': quantity, 'unit': unit}


def _singular(word):
    if len(word) > 4 and word.endswith('ies'):
        return word[:-3] + 'y'
    if word.endswith('oes') or (word.endswith('es') and word[:-2].endswith(('ch', 'sh', 'x', 'ss'))):
        return word[:-2]
    if len(word) > 3 and word.endswith('s') and not word.endswith('ss'):
        return word[:-1]
    return word


def _plural_key(name):
    """The name with its last word made singular, for plural-blind comparison."""
    words = name.split()
    return ' '.join(words[:-1] + [_singular(words[-1])]) if words else name


_LEXICON_KEYS = {_plural_key(entry) for entry in LEXICON}


def snap_name(name, cutoff=NAME_SNAP_CUTOFF):
    """Snap a parsed name to the lexicon on a high-similarity match.

    Returns (name, recognised). A reading that is already a known grocery, or
    the plural/singular of one, is recognised and kept exactly as written: the
    label keeps "carrots" as "carrots", so it must not become "carrot". Otherwise
    a high-similarity lexicon match replaces the reading. Short or empty names
    are never snapped.
    """
    if not name or len(name) < 3:
        return name, False
    if _plural_key(name) in _LEXICON_KEYS:
        return name, True
    # token_sort_ratio compares whole strings (word order ignored). WRatio was
    # rejected: its substring matching snapped "semolina (rava)" down to "rava".
    match = process.extractOne(name, LEXICON, scorer=fuzz.token_sort_ratio, score_cutoff=cutoff)
    if match:
        return match[0], True
    return name, False


def structure(reading, *, snap=True, confidence_cutoff=CONFIDENCE_CUTOFF,
              snap_cutoff=NAME_SNAP_CUTOFF):
    """Build a full structured item from a reading dict.

    ``reading`` carries at least ``raw``; optionally ``confidence``, ``struck``.
    Returns the section-5 item: raw preserved, plus name/quantity/unit,
    confidence, and needs_review. An item is flagged for review when it was
    struck out, read with low confidence, has no name, or whose name could not be
    snapped to a known grocery (an uncertain reading).
    """
    raw = reading.get('raw', '') or ''
    parsed = parse_item(raw)
    name, snapped = (snap_name(parsed['name'], snap_cutoff) if snap
                     else (parsed['name'], False))
    confidence = reading.get('confidence')
    low_confidence = confidence is not None and confidence < confidence_cutoff
    # Nobody orders zero of something: a 0 quantity is a misread.
    impossible_quantity = parsed['quantity'] is not None and parsed['quantity'] <= 0
    needs_review = bool(reading.get('struck') or low_confidence or impossible_quantity
                        or not name or not snapped)
    item = {
        'raw': raw,
        'name': name,
        'quantity': parsed['quantity'],
        'unit': parsed['unit'],
        'confidence': confidence,
        'needs_review': needs_review,
    }
    for key in ('min_confidence', 'struck', 'box', 'box_normalised'):
        if key in reading:
            item[key] = reading[key]
    return item
