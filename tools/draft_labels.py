# =============================================================================
# FILE: tools/draft_labels.py
# !!! ONE-TIME SCRIPT - DO NOT RE-RUN !!!
# This already created the answer key (ground_truth/*.json), manifest.csv and
# split_lock.json. Those files are proofread and edited by hand from then on, and
# the DEV/TEST split is locked. Running this again would describe old, unreviewed
# drafts. It refuses to overwrite existing files, but do not delete them to make
# it run. Edit the reviewed JSON files directly instead. Kept only as a record.
# PURPOSE: Holds the first hand-typed transcription of every page (items, rough
#          boxes, group, layout, capture type, DEV/TEST split) and, when it was run
#          once, wrote these out as the answer key, manifest.csv and split_lock.json.
#          It never used OCR output.
# WHEN TO RUN: Never again. For the record, the original one-time command was:
#          macOS:   .venv/bin/python tools/draft_labels.py
#          Windows: .venv\Scripts\python.exe tools\draft_labels.py
#          Note: even importing this file runs the data section (it reads
#          results/review/inventory.json); only the final block writes files.
# MAIN PARTS: page, column, the label data section, the file-writing block at
#          the end (under if __name__ == '__main__')
# =============================================================================
"""One-time visual transcription of the supplied pages; never uses OCR output.

Coordinates were drafted on review previews. Do not rerun over reviewed labels.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_environment import configure_environment
ROOT = configure_environment()
inventory = json.loads((ROOT / 'results/review/inventory.json').read_text())
D = {}

# -----------------------------------------------------------------------------
# page(i, group, layout, capture, split='dev', notes='')
# Summary: Starts the draft label for page number i (its position in
#          results/review/inventory.json) with its details and an empty item list.
# How it works:
#   1. Looks up page i in the inventory (file, page number, hash, preview, size).
#   2. Stores a new label in D[i] with the given group, layout, capture type,
#      split and notes, marked unverified and with boxes in preview pixels.
# Returns: Nothing; fills in D[i].
# -----------------------------------------------------------------------------
def page(i, group, layout, capture, split='dev', notes=''):
    e = inventory[i]
    D[i] = dict(source=e['file'], page=e['page'], verified=False,
        annotation_method='independent visual transcription by assistant; not TrOCR',
        source_sha256=e['sha256'], group=group, writer='unknown', layout=layout,
        capture=capture, split=split, preview=e['preview'], image_size=e['size'],
        box_space='preview_pixels_xyxy', boxes_verified=False,
        notes=notes, items=[])

# -----------------------------------------------------------------------------
# column(i, rows, x0, x1, ys, height=65)
# Summary: Adds one column of items to page i's draft label, giving each item a
#          box from its row's centre height.
# How it works:
#   1. Splits the text block into non-empty lines; each line is
#      "raw text|name|quantity|unit". Checks there is one y position per line.
#   2. For each line, turns the quantity into a number and the unit into text;
#      a blank or "?" becomes None.
#   3. Builds the box from x0 to x1 across, and height/2 above and below the
#      row's y (kept inside the image).
#   4. Marks the item uncertain if the line contains "?" and adds a note saying
#      not to guess it from another page.
#   5. Appends the item to D[i]['items'].
# Returns: Nothing; adds items to D[i].
# -----------------------------------------------------------------------------
def column(i, rows, x0, x1, ys, height=65):
    rows = [r.strip() for r in rows.strip().splitlines() if r.strip()]
    assert len(rows)==len(ys), (i,len(rows),len(ys))
    for row, y in zip(rows,ys):
        raw,name,q,u = row.split('|')
        unknown = '?' in row
        item = dict(raw=raw, name=name, quantity=None if q in ('','?') else float(q),
            unit=None if u in ('','?') else u,
            box=[x0,max(0,round(y-height/2)),x1,min(D[i]['image_size'][1],round(y+height/2))],
            uncertain=unknown, excluded=False)
        if unknown: item['annotation_note']='Unreadable field; ? preserved in raw. Do not infer from another page.'
        D[i]['items'].append(item)

# =============================================================================
# LABEL DATA SECTION (pages 0 to 21)
# The hand-typed draft labels for every page. For each page, page(...) sets its
# group, layout, capture type and split, then one or more column(...) calls add
# its items as "raw text|name|quantity|unit" lines with left/right x positions and
# one row-centre y per line. A few lines after some pages then fix up single
# items by hand (mark uncertain or crossed out, add notes, or turn boxes for the
# sideways page 6). These are early drafts; the live answer key is in
# ground_truth/ and should be edited there, not here.
# =============================================================================
for i in (0,1,2): page(i,'fruit_variants','numbered','pdf')
column(0,'''Apples - 1 kg|apples|1|kg
Bananas - 2 kgs|bananas|2|kg
Oranges - 1 kgs|oranges|1|kg
Mangoes - 5 kgs|mangoes|5|kg
Pears - 1/2 kg|pears|0.5|kg
Melon - 1/2 kg|melon|0.5|kg
kiwi - 1 kg|kiwi|1|kg
Onions - 3 kg|onions|3|kg
carrots - 1 kg|carrots|1|kg
celery - 1/2 kg|celery|0.5|kg''',130,925,[230,350,465,580,690,810,920,1030,1140,1260],105)
column(1,'''Apples - 1 kg|apples|1|kg
Bananas - 2 kgs|bananas|2|kg
Oranges - 3 kgs|oranges|3|kg
Mangoes - 4 kgs|mangoes|4|kg
Pears - 2 kgs|pears|2|kg
Melon - 1 kgs|melon|1|kg
Kiwi - 3 kgs|kiwi|3|kg
Onion - 2 kgs|onion|2|kg
carrots - 4 kgs|carrots|4|kg
Celery - 1/2 kgs|celery|0.5|kg''',0,970,[165,295,425,555,685,820,950,1085,1220,1360],120)
D[1]['items'][4]['uncertain']=True
D[1]['items'][4]['annotation_note']='Word resembles Pars/Pears; owner should confirm spelling.'
column(2,'''Apples - 1 kg|apples|1|kg
Bananas - 2 kgs|bananas|2|kg
Oranges - 1 kg|oranges|1|kg
Mango - 5 kg|mango|5|kg
Pears - 1/2 kg|pears|0.5|kg
Melon - 1/2 kg|melon|0.5|kg
Kiwi - 1 kg|kiwi|1|kg
Onions - 3 kg|onions|3|kg
Carrots - 1 kg|carrots|1|kg
Celery - 1/2 kg|celery|0.5|kg''',65,990,[155,295,440,580,720,860,1000,1140,1280,1430],125)
page(3,'numbered_milk_quantities','two-col','photo','test')
column(3,'''Milk - 2 pkts|milk|2|pack
Tomato - 5 kg|tomato|5|kg
Potato - 10 kg|potato|10|kg
Onion - 7 kg|onion|7|kg
Carrot - 6 kg|carrot|6|kg''',32,485,[110,180,260,335,405],65)
column(3,'''lemons - 6 pcs|lemons|6|pcs
Grapes - 2 kg|grapes|2|kg
Eggs - 10|eggs|10|
Curd - 2 pkts|curd|2|pack
Bread - 1 pckt|bread|1|pack''',580,1040,[110,190,265,335,400],65)
page(4,'rice_pantry','single','pdf')
column(4,'''Rice - 3 kg|rice|3|kg
Wheat - 5 kg|wheat|5|kg
Eggs - 10|eggs|10|
Milk - 1 litre|milk|1|l
Onion - 1 kg|onion|1|kg
Tomato - 500 g|tomato|500|g
Maida - 1 kg|maida|1|kg
Curd - 2 packets|curd|2|pack
Potato - 500 g|potato|500|g
Guava - 250 g|guava|250|g
Garlic - 500 g|garlic|500|g
Groundnut oil - 5 L|groundnut oil|5|l
Chillies - 500 g|chillies|500|g
Shampoo - 250 ml|shampoo|250|ml
Dates - 500 g|dates|500|g
Coffee powder - 50 g|coffee powder|50|g
Honey - 250 ml|honey|250|ml''',195,655,[70,145,210,275,355,440,510,575,650,720,795,855,930,1000,1075,1155,1230],70)
page(5,'soy_milk_variants','single','heic',notes='box is an explicitly written package type; mapped to pack, not a new unit.')
column(5,'''1 lts Vanilla Soy Milk|vanilla soy milk|1|l
1 pac ketchup|ketchup|1|pack
1 box Strawberry|strawberry|1|pack
1 kg tomato|tomato|1|kg
1 pcs cauliflower|cauliflower|1|pcs
2 kg potatoes|potatoes|2|kg
500 g cucumbers|cucumbers|500|g
2 pcs corn|corn|2|pcs
1 pack mayo|mayo|1|pack
500 g ginger|ginger|500|g
500 g garlic|garlic|500|g''',45,800,[320,435,555,660,775,885,1015,1135,1245,1360,1470],100)
page(6,'soy_milk_variants','single','heic',notes='Text rotated 90 degrees clockwise in the EXIF-transposed preview.')
# First draft upright boxes, then map back to the displayed sideways preview.
column(6,'''1 lt Vanilla soy milk|vanilla soy milk|1|l
1 pack ketchup|ketchup|1|pack
3 pcs corn|corn|3|pcs
1 kg tomato|tomato|1|kg
2 kg Onion|onion|2|kg
500 g ginger|ginger|500|g
2 pcs Bread|bread|2|pcs
100 g cucumbers|cucumbers|100|g''',100,800,[240,325,390,460,540,615,690,775],60)
for item in D[6]['items']:
    x0,y0,x1,y1=item['box']; item['box']=[1200-y1,x0,1200-y0,x1]
D[6]['rotated']=True
page(7,'bulk_staples_variants','two-col','scan',notes='Faded quantities are unreadable on this scan; not copied from list.png.')
column(7,'''Rice - 5 kg|rice|5|kg
Wheat - 10 kg|wheat|10|kg
Ragi - 2 kg|ragi|2|kg
Semolina (rava) - 1/2 kg|semolina (rava)|0.5|kg
Maida - 10 kg|maida|10|kg
Toor dal - 1 1/2 kg|toor dal|1.5|kg
Moong dal - 2 1/4 kg|moong dal|2.25|kg
chicken - 4 kg|chicken|4|kg
Mutton - 2.5 kg|mutton|2.5|kg
Onion - 10 kg|onion|10|kg
Tomato - 5 kg|tomato|5|kg
Coconut - 10 pcs|coconut|10|pcs
Pickles - 2 bottle|pickles|2|bottle
Carrots - 2 kg|carrots|2|kg
Cabbage - 4 pc|cabbage|4|pcs
Spinach - ?|spinach|?|?
Lemons - 10 pcs|lemons|10|pcs
Paneer - 1 packet|paneer|1|pack
Butter - 1/2 kg|butter|0.5|kg''',0,535,[45,135,220,330,415,495,580,665,750,835,920,1000,1090,1175,1260,1345,1430,1505,1575],80)
column(7,'''Garlic - ?|garlic|?|?
Potato - ?|potato|?|?
Cucumber - ?|cucumber|?|?
Banana - ?|banana|?|?
Brinjal - ?|brinjal|?|?
Apple - 4 kg|apple|4|kg
Orange - 4 kg|orange|4|kg
Grapes - 4 kg|grapes|4|kg
Watermelon - 1 pcs|watermelon|1|pcs
Milk - 1/2 Ltr|milk|0.5|l
Curd - ?|curd|?|?
Cheese - ?|cheese|?|?
Eggs - ?|eggs|?|?
Fish - ?|fish|?|?
Cinnamon - ?|cinnamon|?|?
Cardamom - ?|cardamom|?|?
Black pepper - ?|black pepper|?|?
Cumin seeds - ?|cumin seeds|?|?
Jams - ?|jams|?|?''',535,1002,[80,170,265,350,435,525,620,705,780,850,935,1015,1090,1170,1250,1330,1415,1495,1575],80)
page(8,'pantry_extras_variants','two-col','scan')
column(8,'''Sunflower oil - 1 L|sunflower oil|1|l
JAGGERY POWDER - 500 g|jaggery powder|500|g
TAMARIND - 250 g|tamarind|250|g
RASAM POWDER - 100 g|rasam powder|100|g
CLOVES - 25 g|cloves|25|g
RED CHILLIES - 100 g|red chillies|100|g
GINGER - 100 g|ginger|100|g
BEANS - 250 g|beans|250|g
GUAVA - 500 g|guava|500|g
PAPAYA - 1 pc|papaya|1|pcs
RUSK - 1 pack|rusk|1|pack
DATES - 250 g|dates|250|g
PEANUTS - 500 g|peanuts|500|g
HONEY - 250 g|honey|250|g
SHAMPOO - 340 ml|shampoo|340|ml''',10,590,[95,195,290,390,510,610,720,825,920,1010,1120,1225,1315,1410,1515],85)
column(8,'''ALMONDS - 100 g|almonds|100|g
MIXTURE - 250 g|mixture|250|g
BISCUITS - 2 packs|biscuits|2|pack
RAISINS - 100 g|raisins|100|g
SEMIYA - 400 g|semiya|400|g
Oats - 500 g|oats|500|g
CASHEW NUTS - 100 g|cashew nuts|100|g
TEA DUST - 250 g|tea dust|250|g
WHITE EGGS - 12 pcs|white eggs|12|pcs
FRESH CREAM - 250 ml|fresh cream|250|ml''',530,1055,[140,220,305,395,480,560,695,790,895,990],85)
page(9,'rice_vegetables','two-col','scan')
column(9,'''Rice - 5 kg|rice|5|kg
Onion - 5 kg|onion|5|kg
Tomato - 2 kg|tomato|2|kg
Mushroom - 1 Packet|mushroom|1|pack
Paneer - 1 Packet|paneer|1|pack
Makhana - 1 kg|makhana|1|kg''',110,590,[110,220,315,405,490,590],90)
column(9,'''basmati Rice - 2 kg|basmati rice|2|kg
banana stem|banana stem||
banana leaf|banana leaf||
Potato|potato||
health mix|health mix||''',670,1200,[85,180,250,330,405],80)
page(10,'produce_names','two-col','scan',notes='Crossed-out duplicate butter and check marks omitted; active wording retained.')
column(10,'''Berries|berries||
Lettuce|lettuce||
Broccoli|broccoli||
Bell Peppers|bell peppers||
Avocados|avocados||
Tofu|tofu||
Peanut butter|peanut butter||''',95,625,[170,265,345,425,505,600,680],85)
column(10,'''eggs|eggs||
Yogurt|yogurt||
Cheese|cheese||
Pasta|pasta||
Cereal|cereal||
Oats|oats||
Soya sauce|soya sauce||''',690,1055,[135,230,305,380,460,555,650],85)
page(11,'milk_names_variants','single','scan')
column(11,'''Milk|milk||
HORLICKS|horlicks||
BOOST|boost||
ONION|onion||
TOMATO|tomato||
GROUNDNUT|groundnut||
MUSTARD OIL|mustard oil||
CARROT|carrot||
ICE CREAM|ice cream||
POTATO|potato||''',275,625,[125,207,274,339,410,480,554,643,726,792],65)
page(12,'masala_names','single','scan','test')
column(12,'''Milk|milk||
Complain|complain||
Boast|boast||
Chicken Masala|chicken masala||
Mutton Masala|mutton masala||
garlic|garlic||
ginger|ginger||
Tea powder|tea powder||
onion|onion||
Curry leaves|curry leaves||''',175,550,[185,255,328,400,470,540,610,695,755,825],70)
D[12]['notes']='Literal visible spellings Complain/Boast retained, not silently changed to brand names.'
page(13,'milk_names_variants','single','scan')
column(13,'''Milk|milk||
Horlicks|horlicks||
Boost|boost||
onion|onion||
Potato|potato||
Beans|beans||
groundnut|groundnut||
mustard oil|mustard oil||
Carrot|carrot||
Ice cream|ice cream||''',130,430,[150,215,278,340,410,480,550,625,710,795],70)
page(14,'bulk_staples_variants','two-col','photo')
column(14,'''Rice - 5 kg|rice|5|kg
Wheat - 10 kg|wheat|10|kg
Ragi - 2 kg|ragi|2|kg
Semolina - 1/2 kg|semolina|0.5|kg
Maida - 10 kg|maida|10|kg
Toor dal - 1 kg|toor dal|1|kg
chicken - 4 kg|chicken|4|kg
Onion - 10 kg|onion|10|kg
Pickles - 2 bottle|pickles|2|bottle
Carrots - 1 kg|carrots|1|kg
Apple - 1 kg|apple|1|kg
Potato - 2 kg|potato|2|kg
Banana - 1 kg|banana|1|kg''',70,735,[175,280,390,495,600,710,820,920,1020,1140,1260,1380,1490],100)
column(14,'''Cabbage - 1 pc|cabbage|1|pcs
Lemons - 10 pcs|lemons|10|pcs''',675,1100,[180,290],100)
page(15,'pantry_extras_variants','two-col','photo',notes='Reading order: upper-left, upper-right, then lower full-width block. Repeated entries are retained.')
column(15,'''CLOVES - 25 g|cloves|25|g
GINGER - 100 g|ginger|100|g
GUAVA - 500 g|guava|500|g
PAPAYA - 1 pc|papaya|1|pcs
RUSK - 1 pack|rusk|1|pack
WHITE EGG - 10|white egg|10|''',115,700,[180,280,385,480,565,640],85)
column(15,'''ALMONDS - 100 g|almonds|100|g
MIXTURE - 250 ?|mixture|250|?
RAISINS - 100 g|raisins|100|g
SEMIYA - 400 g|semiya|400|g
OATS - 500 g|oats|500|g''',800,1200,[145,245,340,435,535],85)
column(15,'''ginger - 100 g|ginger|100|g
Papaya - 1|papaya|1|
dates - 250 g|dates|250|g
sunflower oil - 1 L|sunflower oil|1|l
Tamarind - 250 g|tamarind|250|g
Jaggery powder - 500 g|jaggery powder|500|g
Cashew nuts - 100 g|cashew nuts|100|g
Tea Dust - 250 g|tea dust|250|g
white egg - 12 pc|white egg|12|pcs''',155,1090,[850,940,1030,1110,1190,1270,1350,1430,1510],85)
page(16,'pantry_pdf_pair','two-col','pdf','test')
column(16,'''Thoor dal - 500 g|thoor dal|500|g
Gram flour - 200 g|gram flour|200|g
Pepper - 50 g|pepper|50|g
Basmati rice - 2 kg|basmati rice|2|kg
vermicelli - 1|vermicelli|1|
idli batter - 2|idli batter|2|
chana dal - 1 kg|chana dal|1|kg
gingelly oil - 1 l|gingelly oil|1|l''',185,610,[60,155,240,330,410,480,560,640],75)
column(16,'''cumin seeds - 50 g|cumin seeds|50|g
cardamom - 50 g|cardamom|50|g
hing - 20 g|hing|20|g
jaggery - 500 g|jaggery|500|g
moong dal - 250 g|moong dal|250|g
tamarind - 500 g|tamarind|500|g
vinegar - 100 ml|vinegar|100|ml
Baking soda - 100 g|baking soda|100|g''',620,1150,[65,140,215,295,370,440,520,600],70)
page(17,'pantry_pdf_pair','two-col','pdf','test')
column(17,'''green gram - 500 g|green gram|500|g
Atta - 2 kg|atta|2|kg
ragi flour - 500 g|ragi flour|500|g
fenugreek - 100 g|fenugreek|100|g
Yogurt - 1|yogurt|1|
Choc?|?|?|?
Cocoa Powder - 2|cocoa powder|2|
Paneer - 2|paneer|2|''',215,675,[130,245,325,415,510,610,680,775],80)
D[17]['items'][5]['excluded']=True
D[17]['items'][5]['annotation_note']='Crossed out; preserved as an excluded annotation, not an active purchase.'
column(17,'''fresh cream - 2|fresh cream|2|
Maida - 1 kg|maida|1|kg
Sugar - 1 kg|sugar|1|kg
Cow ghee - 500 ml|cow ghee|500|ml
table Salt - 500 g|table salt|500|g
bread - 2|bread|2|
Rawa - 2|rawa|2|
walnuts - 200 g|walnuts|200|g
tea powder - 200 g|tea powder|200|g''',695,1165,[160,245,325,405,485,555,635,705,770],70)
page(18,'bulk_staples_variants','two-col','photo')
column(18,'''Rice - 5 kg|rice|5|kg
Wheat - 10 kg|wheat|10|kg
Ragi - 2 kg|ragi|2|kg
Semolina (Rava) - 1/2 kg|semolina (rava)|0.5|kg
Maida - 10 kg|maida|10|kg
Toor dal - 1 1/2 kg|toor dal|1.5|kg
Moong dal - 2 1/4 kg|moong dal|2.25|kg
chicken - 4 kg|chicken|4|kg
Mutton - 2.5 kg|mutton|2.5|kg
Onion - 10 kg|onion|10|kg
Tomato - 5 kg|tomato|5|kg
Coconut - 10 pcs|coconut|10|pcs
Pickles - 2 bottle|pickles|2|bottle
Carrots - 2 kg|carrots|2|kg
Cabbage - 4 pcs|cabbage|4|pcs
Spinach - 1 bundle|spinach|1|bundle
Lemons - 10 pcs|lemons|10|pcs
Paneer - 1 packet|paneer|1|pack
Butter - 1/2 kg|butter|0.5|kg''',30,515,[60,135,210,280,355,425,495,565,635,705,775,845,910,980,1045,1115,1190,1265,1345],65)
column(18,'''Garlic - 1 kg|garlic|1|kg
Potato - 5 kg|potato|5|kg
Cucumber - 2 kg|cucumber|2|kg
Banana - 1 dozen|banana|1|dozen
Brinjal - 2 kg|brinjal|2|kg
Apple - 4 kg|apple|4|kg
Orange - 4 kg|orange|4|kg
Grapes - 1 kg|grapes|1|kg
Watermelon - 1 pcs|watermelon|1|pcs
Milk - 1/2 litre|milk|0.5|l
Curd - 1 kg|curd|1|kg
Cheese - 250 g|cheese|250|g
Eggs - 10|eggs|10|
Fish - 1 kg|fish|1|kg
Cinnamon - 50 g|cinnamon|50|g
Cardamom - 50 g|cardamom|50|g
Black Pepper - 100 g|black pepper|100|g
Cumin seeds - 100 g|cumin seeds|100|g
Jams - 1 bottle|jams|1|bottle''',565,1010,[60,140,215,290,360,435,505,570,640,705,775,840,900,960,1025,1090,1170,1255,1345],65)
page(19,'basic_staples_variants','two-col','photo','test')
column(19,'''Rice - 5 kg|rice|5|kg
Wheat - 2 kg|wheat|2|kg
Ragi - 1 kg|ragi|1|kg
Toor dal - 1 kg|toor dal|1|kg
Moong dal - 500 g|moong dal|500|g
Urad dal - 500 g|urad dal|500|g
Chana dal - 500 g|chana dal|500|g
Maida - 500 g|maida|500|g
Semolina - 500 g|semolina|500|g
Sugar - 1 kg|sugar|1|kg
Salt - 1 kg|salt|1|kg
Oil (Sunflower) - 2 L|oil (sunflower)|2|l
Ghee - 500 g|ghee|500|g
Tea powder - 250 g|tea powder|250|g
Coffee powder - 100 g|coffee powder|100|g
Milk - 1 L|milk|1|l
Curd - 500 ml|curd|500|ml
Bread - 1 pkt|bread|1|pack
Eggs - 12 pcs|eggs|12|pcs
Paneer - 200 g|paneer|200|g
Cheese - 200 g|cheese|200|g''',160,555,[90,155,215,280,340,400,465,525,585,645,700,760,820,875,940,1000,1060,1120,1180,1240,1300],55)
column(19,'''Potato - 2 kg|potato|2|kg
Onion - 2 kg|onion|2|kg
Tomato - 1 kg|tomato|1|kg
Carrot - 500 g|carrot|500|g
Beans - 500 g|beans|500|g
Cabbage - 1 pc|cabbage|1|pcs
Cauliflower - 1 pc|cauliflower|1|pcs
Capsicum - 2 pcs|capsicum|2|pcs
Green chilli - 100 g|green chilli|100|g
Ginger - 100 g|ginger|100|g
Garlic - 100 g|garlic|100|g
Lemon - 6 pcs|lemon|6|pcs
Coriander leaves - 1 bunch|coriander leaves|1|bundle
Curry leaves - 1 bunch|curry leaves|1|bundle
Banana - 6 pcs|banana|6|pcs
Apple - 4 pcs|apple|4|pcs
Orange - 4 pcs|orange|4|pcs
Grapes - 500 g|grapes|500|g
Pomegranate - 2 pcs|pomegranate|2|pcs
Watermelon - 1 pc|watermelon|1|pcs
Mango - 2 pcs|mango|2|pcs''',655,1105,[105,165,225,285,345,405,465,525,585,640,695,750,810,870,925,980,1040,1095,1150,1210,1275],55)
page(20,'basic_staples_variants','numbered','photo','test',notes='Conservatively grouped with related staple-list variants; heading excluded from item transcript.')
column(20,'''Rice - 5 kg|rice|5|kg
Wheat flour - 2 kg|wheat flour|2|kg
Toor dal - 1 kg|toor dal|1|kg
Moong dal - 500 g|moong dal|500|g
Chana dal - 500 g|chana dal|500|g
Masoor dal - 250 g|masoor dal|250|g
Sugar - 2 kg|sugar|2|kg
Salt - 1 kg|salt|1|kg
Cooking oil - 1 Ltr|cooking oil|1|l
Onion - 2 kg|onion|2|kg
Potato - 3 kg|potato|3|kg
Tomato - 1 kg|tomato|1|kg
Green chilli - 250 g|green chilli|250|g
Ginger - 250 g|ginger|250|g
Garlic - 250 g|garlic|250|g
Milk - 2 Ltr|milk|2|l
Curd - 1 pack|curd|1|pack
Eggs - 12 pcs|eggs|12|pcs
Bread - 1 pack|bread|1|pack
Biscuits - 2 packs|biscuits|2|pack''',85,755,[150,210,270,330,390,450,510,570,630,690,750,810,870,930,990,1050,1110,1170,1230,1290],55)
page(21,'basic_staples_variants','two-col','photo','test')
column(21,'''Rice - 5 kg|rice|5|kg
Wheat - 5 kg|wheat|5|kg
Ragi - 1 kg|ragi|1|kg
Maida - 1 kg|maida|1|kg
Toor dal - 1 kg|toor dal|1|kg
Moong dal - 1/2 kg|moong dal|0.5|kg
Channa dal - 1/2 kg|channa dal|0.5|kg
Urad dal - 1/2 kg|urad dal|0.5|kg
Oil (Sunflower) - 2 L|oil (sunflower)|2|l
Ghee - 500 g|ghee|500|g
Sugar - 1 kg|sugar|1|kg
Salt - 1 kg|salt|1|kg
Tea powder - 250 g|tea powder|250|g
Coffee - 100 g|coffee|100|g
Milk - 2 L (Daily)|milk|2|l
Curd - 500 g|curd|500|g
Eggs - 12|eggs|12|
Bread - 1 pack|bread|1|pack
Butter - 200 g|butter|200|g
Cheese - 100 g|cheese|100|g''',90,485,[150,220,285,350,415,480,550,620,700,770,830,890,950,1015,1075,1145,1200,1270,1340,1420],65)
D[21]['items'][7]['excluded']=True
column(21,'''Onion - 2 kg|onion|2|kg
Tomato - 2 kg|tomato|2|kg
Potato - 3 kg|potato|3|kg
Carrot - 1 kg|carrot|1|kg
Beans - 1/2 kg|beans|0.5|kg
Cabbage - 1|cabbage|1|
Capsicum - 3|capsicum|3|
Cauliflower - 1|cauliflower|1|
Spinach - 1 bunch|spinach|1|bundle
Coriander - 1 bunch|coriander|1|bundle
Mint - 1 bunch|mint|1|bundle
Lemon - 10|lemon|10|
Banana - 1 dozen|banana|1|dozen
Apple - 1 kg|apple|1|kg
Grapes - 1 kg|grapes|1|kg
Orange - 1 kg|orange|1|kg
Pomegranate - 2|pomegranate|2|
Garlic - 250 g|garlic|250|g
Ginger - 250 g|ginger|250|g
Chillies - 100 g|chillies|100|g''',560,935,[130,205,275,340,410,480,550,620,690,755,820,875,935,990,1045,1105,1160,1230,1300,1370],65)
D[21]['items'][34]['excluded']=True

# =============================================================================
# FILE-WRITING BLOCK (ran once; do not re-run)
# Works out each page's ground_truth/<name>.json path (PDF pages get __p001 etc.),
# adds schema_version, rotated and item ids, and builds the manifest rows. It
# stops if any label file or manifest.csv already exists. Otherwise it writes the
# label JSON files, manifest.csv and split_lock.json (manifest hash, TEST groups,
# test_runs = 0), then prints page and item counts.
# =============================================================================
if __name__=='__main__':
    paths=[]; manifest=[]
    for i,d in D.items():
        stem=Path(d['source']).stem
        suffix=f"__p{d['page']:03d}" if Path(d['source']).suffix.lower()=='.pdf' else ''
        path=ROOT/'ground_truth'/f'{stem}{suffix}.json'
        paths.append(path)
        d['schema_version']=1
        d['rotated']=d.get('rotated',False)
        for n,item in enumerate(d['items'],1): item['id']=n
        manifest.append(dict(file=d['source'],page=d['page'],group=d['group'],writer='unknown',layout=d['layout'],capture=d['capture'],split=d['split'],ground_truth=str(path.relative_to(ROOT)),rotated=str(d['rotated']).lower()))
    if any(p.exists() for p in paths) or (ROOT/'manifest.csv').exists():
        raise SystemExit('Refusing to overwrite existing labels or split. Edit reviewed JSON directly.')
    for path,d in zip(paths,D.values()): path.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
    with (ROOT/'manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(manifest[0]));writer.writeheader();writer.writerows(manifest)
    lock={'manifest_sha256':hashlib.sha256((ROOT/'manifest.csv').read_bytes()).hexdigest(),
          'test_groups':sorted({r['group'] for r in manifest if r['split']=='test'}),
          'assignment':'8 of 12 list families DEV; 4 TEST. Fixed before baseline inference. Known previously inspected failure families remain DEV.',
          'grouping_note':'Conservative content-family grouping, not a claim of writer independence. Related pantry PDFs and basic staple variants kept together.',
          'test_runs':0}
    (ROOT/'split_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    print('Pages',len(D),'all annotations',sum(len(d['items']) for d in D.values()),'active',sum(not t['excluded'] for d in D.values() for t in d['items']))
