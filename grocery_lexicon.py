# =============================================================================
# FILE: grocery_lexicon.py
# PURPOSE: Holds a fixed list of common grocery and household item names, used
#          to correct small spelling slips in names read from the handwriting.
# WHERE IT FITS: Imported by parser.py, whose snap_name compares each parsed
#          name against this list. It must never contain answer-key items.
# MAIN PARTS: LEXICON
# =============================================================================
"""A generic grocery vocabulary for name snapping (Phase 5).

PROVENANCE, READ BEFORE EDITING: this list is hand-written from common Indian and
international grocery knowledge. It is deliberately NOT built from the project's
ground-truth files or the dataset. Snapping the model's reading to a lexicon that
contained the test answers would be test leakage (see docs/claudecontext.txt 6.7).
If you extend it, add generic grocery words, never a name copied from
``ground_truth/`` to make a particular page score better.

The entries are canonical lower-case names. ``name`` from the parser is compared
to these with rapidfuzz, and only a high-similarity match replaces the reading.
"""

# The vocabulary itself: lower-case names grouped by category, written as a set
# (so duplicates collapse) and turned into an alphabetically sorted list.
LEXICON = sorted({
    # Grains, flours, staples
    'rice', 'basmati rice', 'brown rice', 'wheat', 'wheat flour', 'atta', 'maida',
    'semolina', 'rava', 'sooji', 'ragi', 'bajra', 'jowar', 'oats', 'cornflour',
    'besan', 'gram flour', 'poha', 'vermicelli', 'noodles', 'pasta', 'macaroni',
    'bread', 'brown bread', 'bun', 'cereal', 'cornflakes', 'quinoa', 'barley',
    # Pulses and dals
    'toor dal', 'moong dal', 'urad dal', 'chana dal', 'masoor dal', 'rajma',
    'chickpeas', 'kabuli chana', 'black chana', 'green gram', 'black gram',
    'lentils', 'kidney beans', 'soybean', 'peas',
    # Vegetables
    'onion', 'tomato', 'potato', 'ginger', 'garlic', 'green chilli', 'chilli',
    'carrot', 'beans', 'french beans', 'cabbage', 'cauliflower', 'brinjal',
    'eggplant', 'okra', 'ladies finger', 'capsicum', 'bell pepper', 'cucumber',
    'pumpkin', 'bottle gourd', 'bitter gourd', 'ridge gourd', 'drumstick',
    'spinach', 'lettuce', 'broccoli', 'beetroot', 'radish', 'turnip', 'celery',
    'coriander', 'curry leaves', 'mint', 'spring onion', 'sweet potato', 'yam',
    'mushroom', 'sweet corn', 'corn', 'green peas', 'zucchini',
    # Fruits
    'apple', 'apples', 'banana', 'orange', 'mango', 'grapes', 'pomegranate',
    'guava', 'papaya', 'pineapple', 'watermelon', 'muskmelon', 'strawberry',
    'kiwi', 'pear', 'plum', 'peach', 'cherry', 'lemon', 'lime', 'sweet lime',
    'coconut', 'dates', 'figs', 'avocado', 'blueberry',
    # Dairy and eggs
    'milk', 'toned milk', 'soy milk', 'vanilla soy milk', 'almond milk', 'curd',
    'yoghurt', 'yogurt', 'paneer', 'cheese', 'butter', 'ghee', 'cow ghee',
    'cream', 'buttermilk', 'condensed milk', 'khoya', 'egg', 'eggs', 'white egg',
    'brown egg',
    # Oils and fats
    'cooking oil', 'sunflower oil', 'groundnut oil', 'mustard oil', 'coconut oil',
    'olive oil', 'sesame oil', 'vanaspati', 'refined oil',
    # Spices and condiments
    'salt', 'sugar', 'jaggery', 'turmeric', 'turmeric powder', 'chilli powder',
    'coriander powder', 'cumin', 'cumin seeds', 'mustard seeds', 'fenugreek',
    'black pepper', 'pepper', 'cardamom', 'cloves', 'cinnamon', 'bay leaf',
    'garam masala', 'sambar powder', 'rasam powder', 'asafoetida', 'hing',
    'tamarind', 'fennel', 'star anise', 'nutmeg', 'curry powder',
    'tomato ketchup', 'ketchup', 'soy sauce', 'chilli sauce', 'mayonnaise',
    'vinegar', 'honey', 'jam', 'peanut butter', 'pickle', 'papad',
    # Dry fruits and nuts
    'cashew', 'cashew nuts', 'almonds', 'walnuts', 'pistachios', 'raisins',
    'groundnut', 'peanuts', 'dry fruits', 'mixed nuts',
    # Beverages
    'tea', 'tea dust', 'green tea', 'coffee', 'instant coffee', 'horlicks',
    'boost', 'bournvita', 'health drink', 'juice', 'soft drink', 'soda',
    'drinking water', 'mineral water', 'coconut water',
    # Bakery, snacks, packaged
    'biscuits', 'cookies', 'rusk', 'cake', 'chocolate', 'chips', 'namkeen',
    'mixture', 'popcorn', 'sugar candy', 'maggi', 'instant noodles', 'sauce',
    # Household and personal care (lists often mix these in)
    'soap', 'bathing soap', 'detergent', 'washing powder', 'shampoo', 'toothpaste',
    'toothbrush', 'hand wash', 'dish wash', 'floor cleaner', 'toilet cleaner',
    'tissue', 'tissue paper', 'toilet paper', 'garbage bags', 'matchbox',
    'candles', 'incense sticks', 'agarbatti', 'phenyl', 'hair oil', 'face wash',
    'sanitary pads', 'shaving cream', 'razor', 'cotton', 'napkins',
})
