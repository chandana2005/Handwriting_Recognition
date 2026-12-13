# =============================================================================
# FILE: tests/test_parser.py
# PURPOSE: Protects parser.py, which turns one read line of text into a grocery item (name, quantity,
#          unit), snaps near-miss names to the lexicon, and decides when an item needs human review.
# HOW TO RUN: .venv/bin/python -m pytest -q tests/test_parser.py   (Windows: .venv\Scripts\python.exe -m pytest -q tests/test_parser.py)
# MAIN PARTS: parse_item cases (layouts, fractions, units, numbering and noise); parse_quantity and
#             normalise_unit checks; snap_name checks (conservative snapping, plurals); structure()
#             checks for keeping raw text and setting needs_review.
# =============================================================================
import pytest

from parser import parse_item, parse_quantity, normalise_unit, snap_name, structure


# -----------------------------------------------------------------------------
# test_parse_item
# Checks: Common ways of writing an item are split into the right name, quantity and unit:
#         name first or quantity first, glued units, fractions, unit spellings, multipliers,
#         list numbers, margin marks and brackets.
# How: For each sample line, assert parse_item() returns exactly the expected dict.
# -----------------------------------------------------------------------------
@pytest.mark.parametrize('raw,name,quantity,unit', [
    ('Tomato - 1 kg', 'tomato', 1.0, 'kg'),            # name first
    ('1kg tomato', 'tomato', 1.0, 'kg'),               # quantity first, glued unit
    ('1 lt Vanilla soy milk', 'vanilla soy milk', 1.0, 'l'),
    ('500 g ginger', 'ginger', 500.0, 'g'),
    ('Toor dal - 1 1/2 kg', 'toor dal', 1.5, 'kg'),    # mixed fraction
    ('Sugar - 1/2 kg', 'sugar', 0.5, 'kg'),            # simple fraction
    ('2 ¼ kg sugar', 'sugar', 2.25, 'kg'),             # unicode fraction
    ('Rice 1½ kg', 'rice', 1.5, 'kg'),
    ('3. Milk - 2 pkts', 'milk', 2.0, 'pack'),         # list numbering dropped
    ('Onion 2 leg', 'onion', 2.0, 'kg'),               # cursive "kg" slip
    ('Coriander - 1 bunch', 'coriander', 1.0, 'bundle'),
    ('Eggs - 1 dozen', 'eggs', 1.0, 'dozen'),
    ('eggs x12', 'eggs', 12.0, None),                  # multiplier
    ('2x bread', 'bread', 2.0, None),
    ('Milk', 'milk', None, None),                      # name only
    ('" Rice - 5 kg', 'rice', 5.0, 'kg'),              # margin mark read as a quote
    ('( Ragi - 2 kg', 'ragi', 2.0, 'kg'),              # unbalanced bracket dropped
    ('Semolina ( Rava ) - 1/2 kg', 'semolina (rava)', 0.5, 'kg'),  # balanced kept
])
def test_parse_item(raw, name, quantity, unit):
    assert parse_item(raw) == {'name': name, 'quantity': quantity, 'unit': unit}


# -----------------------------------------------------------------------------
# test_parse_quantity_forms
# Checks: Quantities written as mixed fractions, simple fractions or Unicode fractions become
#         numbers, and impossible or non-numeric text gives None instead of an error.
# How: Assert values for "2 1/4", "3/4" and "¾", and None for "1/0" and "abc".
# -----------------------------------------------------------------------------
def test_parse_quantity_forms():
    assert parse_quantity('2 1/4') == 2.25
    assert parse_quantity('3/4') == 0.75
    assert parse_quantity('¾') == 0.75
    assert parse_quantity('1/0') is None
    assert parse_quantity('abc') is None


# -----------------------------------------------------------------------------
# test_short_unit_tokens_need_an_exact_match
# Checks: Very short unit words must match exactly ("kq" is not guessed as "kg"), known
#         spellings like "kgs" map to "kg", and ordinary words are not units.
# How: Assert normalise_unit() results for "g", "kq", "kgs" and "apples".
# -----------------------------------------------------------------------------
def test_short_unit_tokens_need_an_exact_match():
    assert normalise_unit('g') == 'g'
    assert normalise_unit('kq') is None      # two letters, not a synonym
    assert normalise_unit('kgs') == 'kg'
    assert normalise_unit('apples') is None


# -----------------------------------------------------------------------------
# test_snapping_is_conservative
# Checks: Name snapping fixes small typos and word order, but never shortens a longer correct
#         name or forces an unknown word onto a lexicon entry.
# How: Assert snap_name() results for "tomatoe", "soy milk vanilla", "semolina (rava)" and
#      "crunk" (the flag says whether the name matched the lexicon).
# -----------------------------------------------------------------------------
def test_snapping_is_conservative():
    assert snap_name('tomatoe') == ('tomato', True)
    assert snap_name('soy milk vanilla') == ('vanilla soy milk', True)
    # A longer, correct name must not be shortened to a lexicon word inside it.
    assert snap_name('semolina (rava)') == ('semolina (rava)', False)
    assert snap_name('crunk') == ('crunk', False)


# -----------------------------------------------------------------------------
# test_structure_keeps_raw_and_flags_uncertainty
# Checks: structure() never overwrites the raw reading and sets needs_review for unknown
#         names, low confidence, crossed-out lines and empty text, but not for a clean item.
# How: Call structure() on several readings and assert raw and needs_review each time.
# -----------------------------------------------------------------------------
def test_structure_keeps_raw_and_flags_uncertainty():
    item = structure({'raw': 'Horlocks .', 'confidence': 0.9})
    assert item['raw'] == 'Horlocks .'                 # never overwritten
    assert item['needs_review'] is True                # not snapped to a known name
    assert structure({'raw': 'Rice - 5 kg', 'confidence': 0.9})['needs_review'] is False
    assert structure({'raw': 'Rice - 5 kg', 'confidence': 0.1})['needs_review'] is True
    assert structure({'raw': 'Rice - 5 kg', 'confidence': 0.9, 'struck': True})['needs_review'] is True
    assert structure({'raw': '', 'confidence': 0.9})['needs_review'] is True


# -----------------------------------------------------------------------------
# test_numbering_and_noise
# Checks: List numbers, stray marks and misread margin ticks ("I", "l") are removed, while
#         decimals, bare counts and real words starting with "I" are kept.
# How: For each noisy sample line, assert parse_item() returns exactly the expected dict.
# -----------------------------------------------------------------------------
@pytest.mark.parametrize('raw,name,quantity,unit', [
    ('&2 . Bananas - 2 kg.', 'bananas', 2.0, 'kg'),     # junk + spaced numbering
    ('3- Oranges - 1 kg', 'oranges', 1.0, 'kg'),        # dash numbering
    ('7.Kiwi - 1 kg', 'kiwi', 1.0, 'kg'),               # no space after "7."
    ('8 Onions - 3 kg', 'onions', 3.0, 'kg'),           # bare index before qty+unit
    ('8 . Onions- 3/kg.', 'onions', 3.0, 'kg'),         # stray slash before unit
    ('1.5 kg rice', 'rice', 1.5, 'kg'),                 # decimal is not numbering
    ('2 apples', 'apples', 2.0, None),                  # bare count is kept
    ('I Wheat - 10 kg .', 'wheat', 10.0, 'kg'),        # margin tick read as "I"
    ('l Apples - 1 kg.', 'apples', 1.0, 'kg'),          # "1." read as "l"
    ('Ice cream - 1 pack', 'ice cream', 1.0, 'pack'),   # a real word starting with I is kept
])
def test_numbering_and_noise(raw, name, quantity, unit):
    assert parse_item(raw) == {'name': name, 'quantity': quantity, 'unit': unit}


# -----------------------------------------------------------------------------
# test_plurals_are_recognised_and_kept_as_written
# Checks: Plural names count as known lexicon names but keep the spelling the writer used,
#         and a real misspelling still snaps to the right word.
# How: Assert snap_name() for "carrots", "tomatoes", "bell peppers" and "graples".
# -----------------------------------------------------------------------------
def test_plurals_are_recognised_and_kept_as_written():
    assert snap_name('carrots') == ('carrots', True)
    assert snap_name('tomatoes') == ('tomatoes', True)
    assert snap_name('bell peppers') == ('bell peppers', True)
    assert snap_name('graples') == ('grapes', True)      # a real slip still snaps


# -----------------------------------------------------------------------------
# test_zero_quantity_is_flagged
# Checks: An item with a quantity of 0 is sent for human review, since it is almost
#         certainly a misreading.
# How: Assert structure() on "0 oats" gives needs_review True.
# -----------------------------------------------------------------------------
def test_zero_quantity_is_flagged():
    assert structure({'raw': '0 oats', 'confidence': 0.9})['needs_review'] is True
