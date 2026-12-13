# =============================================================================
# FILE: parser.py
# PURPOSE: Turns one line of text read by the OCR model (e.g. "2. Tomato - 1 kg")
#          into a structured item: name, quantity, unit and a needs_review flag.
# WHERE IT FITS: Pipeline step after recognition.py. Used by the main pipeline
#          (structure) and by line_split.py (parse_item, normalise_unit).
# MAIN PARTS: UNIT_SYNONYMS, QUANTITY, parse_quantity, normalise_unit, _clean,
#          _strip_edges, parse_item, snap_name, structure
# =============================================================================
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
# Reverse lookup built from UNIT_SYNONYMS: each spelling points to its standard
# unit (e.g. 'kgs' -> 'kg', 'pkt' -> 'pack'). _UNIT_KEYS is the list of all
# spellings, used for fuzzy matching.
_SYNONYM_TO_UNIT = {syn: unit for unit, syns in UNIT_SYNONYMS.items() for syn in syns}
_UNIT_KEYS = list(_SYNONYM_TO_UNIT)

# Unicode fraction characters and their values (e.g. '½' -> 0.5). _FRAC is all of
# them joined into one string, for use inside regex character classes.
_UNICODE_FRACTION = {'½': 0.5, '¼': 0.25, '¾': 0.75, '⅓': 1 / 3, '⅔': 2 / 3,
                     '⅕': 0.2, '⅖': 0.4, '⅗': 0.6, '⅘': 0.8, '⅙': 1 / 6, '⅛': 0.125,
                     '⅜': 0.375, '⅝': 0.625, '⅞': 0.875, '⅐': 1 / 7, '⅑': 1 / 9}
_FRAC = ''.join(_UNICODE_FRACTION)

# Quantity token, longest forms first: mixed "1 1/2", "1 ½", simple "1/2", a bare
# unicode fraction, then a plain integer or decimal.
QUANTITY = re.compile(
    rf'\d+\s+\d+\s*/\s*\d+|\d+\s*[{_FRAC}]|\d+\s*/\s*\d+|[{_FRAC}]|\d+(?:\.\d+)?')
# Multiplier form "x2" / "× 2" or "2x" (a standalone x next to a number), used
# as a fallback quantity when no ordinary quantity was found.
_MULTIPLIER = re.compile(r'(?:^|\s)[x×]\s*(\d+)|(\d+)\s*[x×](?:\s|$)', re.IGNORECASE)

# Lexicon snap: only a near-identical reading is corrected; anything lower keeps
# the raw reading and is flagged. Confidence below this marks a shaky reading.
NAME_SNAP_CUTOFF = 88
CONFIDENCE_CUTOFF = 0.40


# -----------------------------------------------------------------------------
# parse_quantity(text)
# Summary: Converts one quantity token found by the QUANTITY regex into a number,
#          so "1½", "1 1/2", "1/2" and "2.5" all become floats.
# How it works:
#   1. Trims spaces; an empty string gives None.
#   2. A whole number followed by a unicode fraction adds them: "1½" -> 1.5.
#   3. A bare unicode fraction is looked up: "¾" -> 0.75.
#   4. A mixed fraction is whole + part: "1 1/2" -> 1.5 (None if divided by 0).
#   5. A simple fraction is divided out: "1/2" -> 0.5 (None if divided by 0).
#   6. Otherwise tries a plain number ("500" -> 500.0); anything else gives None.
# Returns: the quantity as a float, or None if the token is not a number.
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# normalise_unit(token)
# Summary: Maps a loosely spelt unit word to one standard unit from the closed
#          set (kg, g, l, ml, pcs, pack, bundle, dozen, bottle).
# How it works:
#   1. Lower-cases the token and trims spaces and full stops; empty gives None.
#   2. An exact known spelling is mapped directly: "kgs" -> "kg", "pkt" -> "pack".
#   3. A token of 1-2 letters that is not an exact match is rejected (None), so
#      a stray short word is not mistaken for a unit.
#   4. Longer tokens are fuzzy-matched (rapidfuzz ratio, score 80 or more) to
#      the known spellings, which catches slips such as "packett" -> "pack".
# Returns: the standard unit string, or None if the token is not a unit.
# -----------------------------------------------------------------------------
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


# Marks (quotes, bullets, dots, dashes, bars) that are stripped from both ends
# of a name by _strip_edges.
_EDGE_JUNK = '"\'`‘’“”•*·.,:;_-–—|~'


# -----------------------------------------------------------------------------
# _clean(text)
# Summary: Tidies a raw reading before the quantity and unit are looked for:
#          normalises fractions, drops margin ticks and list numbers, and
#          evens out spacing.
# How it works:
#   1. Puts a space between a digit and a following unicode fraction, then
#      applies NFKC normalisation and turns the fraction slash into "/":
#      "1½" -> "1 1/2".
#   2. Removes any leading run of non-letter, non-digit marks (ticks, quotes,
#      "#"), but keeps a leading bracket.
#   3. Removes list numbering of 1-2 digits plus a separator before a letter:
#      "1. Milk" -> "Milk", "7.Kiwi" -> "Kiwi" ("1/2 kg" is left alone).
#   4. Turns dashes and colons into spaces and removes spaces just inside
#      brackets: "( rava )" -> "(rava)".
#   5. Collapses repeated spaces into one.
# Returns: the cleaned text string.
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# _strip_edges(text)
# Summary: Removes stray junk marks from both ends of a name, keeping brackets
#          only when they are balanced.
# How it works:
#   1. Strips spaces and any _EDGE_JUNK characters from both ends.
#   2. If it starts with "(" or "[" and there are more opening than closing
#      brackets, drops that first character: "( Ragi" -> "Ragi".
#   3. If it ends with ")" or "]" and there are more closing than opening
#      brackets, drops that last character.
#   4. Repeats until nothing changes, so "semolina (rava)" keeps its ")".
# Returns: the trimmed text.
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# _clean_name(text)
# Summary: Final tidy of a name: strips edge junk (_strip_edges), collapses
#          spaces and lower-cases it, e.g. " Tomato. " -> "tomato".
# Returns: the cleaned, lower-case name string.
# -----------------------------------------------------------------------------
def _clean_name(text):
    return ' '.join(_strip_edges(text).split()).lower()


# -----------------------------------------------------------------------------
# parse_item(raw)
# Summary: Splits one raw reading into name, quantity and unit, in either word
#          order ("Tomato - 1 kg" or "1kg tomato"). No lexicon snapping here.
# How it works:
#   1. Cleans the text with _clean; empty text gives an empty item.
#   2. Walks every quantity match left to right. For each one it absorbs a
#      standalone "x"/"×" just before it ("eggs x12" -> 12.0), then checks the
#      word just after it (skipping a stray "/") against normalise_unit:
#      "3/kg" -> 3, kg. If no unit and no "x" before, it absorbs a trailing
#      "x" ("2x bread" -> 2.0).
#   3. Keeps the first quantity that has a unit (and stops there); if none has
#      a unit, keeps the first quantity.
#   4. If no quantity was kept, falls back to the multiplier pattern ("x2" or
#      "2x", no unit); failing that, the whole text becomes the name.
#   5. Otherwise the name is the text with the quantity/unit span removed,
#      cleaned by _clean_name. When a unit was found, a leading 1-2 digit list
#      number or a lone "i"/"l"/"|" tick is also dropped:
#      "8 Onions - 3 kg" -> "onions", 3.0, kg.
# Returns: a dict {'name': str, 'quantity': float or None, 'unit': str or None}.
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# _singular(word)
# Summary: Makes a rough singular form of an English word, so plural and
#          singular names can be compared.
# How it works:
#   1. Words longer than 4 letters ending "ies" become "y": "cherries" -> "cherry".
#   2. Words ending "oes", or "es" after ch/sh/x/ss, lose "es":
#      "tomatoes" -> "tomato", "boxes" -> "box".
#   3. Words longer than 3 letters ending in a single "s" lose it:
#      "carrots" -> "carrot" (but "glass" stays).
#   4. Anything else is returned unchanged.
# Returns: the singular form of the word.
# -----------------------------------------------------------------------------
def _singular(word):
    if len(word) > 4 and word.endswith('ies'):
        return word[:-3] + 'y'
    if word.endswith('oes') or (word.endswith('es') and word[:-2].endswith(('ch', 'sh', 'x', 'ss'))):
        return word[:-2]
    if len(word) > 3 and word.endswith('s') and not word.endswith('ss'):
        return word[:-1]
    return word


# -----------------------------------------------------------------------------
# _plural_key(name)
# Summary: Makes only the last word of a name singular, so "brown eggs" and
#          "brown egg" give the same key for comparison.
# Returns: the name with its last word singular (an empty name is returned as is).
# -----------------------------------------------------------------------------
def _plural_key(name):
    """The name with its last word made singular, for plural-blind comparison."""
    words = name.split()
    return ' '.join(words[:-1] + [_singular(words[-1])]) if words else name


# Singular keys of every lexicon entry, for a quick plural-blind "is this a
# known grocery?" check in snap_name.
_LEXICON_KEYS = {_plural_key(entry) for entry in LEXICON}


# -----------------------------------------------------------------------------
# snap_name(name, cutoff)
# Summary: Corrects a parsed name to a known grocery from grocery_lexicon.py,
#          but only when the match is very close; otherwise leaves it alone.
# How it works:
#   1. Names that are empty or shorter than 3 characters are never snapped
#      and count as not recognised.
#   2. If the singular key of the name is already in the lexicon, the name is
#      kept exactly as written and marked recognised ("carrots" stays "carrots").
#   3. Otherwise finds the best lexicon entry by rapidfuzz token_sort_ratio
#      (word order ignored); if it scores at least ``cutoff`` (default 88),
#      that entry replaces the name: e.g. "tomatto" -> "tomato".
#   4. No close match: keeps the original name, not recognised.
# Returns: a tuple (name, recognised) where recognised is True or False.
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# structure(reading, *, snap, confidence_cutoff, snap_cutoff)
# Summary: Builds the final output item for one line: the untouched raw text
#          plus name, quantity, unit, confidence and a needs_review flag.
# How it works:
#   1. Takes ``raw`` from the reading dict and parses it with parse_item.
#   2. If ``snap`` is on, snaps the name with snap_name; otherwise keeps the
#      parsed name and treats it as not recognised.
#   3. Sets needs_review when any of these is true: the line was struck out,
#      confidence is below ``confidence_cutoff`` (default 0.40), the quantity
#      is 0 or less, the name is empty, or the name was not recognised.
#   4. Assembles the item dict and copies over min_confidence, struck, box and
#      box_normalised if the reading has them.
# Returns: a dict with raw, name, quantity, unit, confidence, needs_review and
#          any of the copied optional keys.
# -----------------------------------------------------------------------------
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
