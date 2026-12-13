# =============================================================================
# FILE: tests/test_loaders_layout.py
# PURPOSE: Protects page loading (loaders.py), page layout (layout.py) and some recognition helpers
#          (recognition.py): opening files the right way up, finding columns and lines, and cutting clean crops.
# HOW TO RUN: .venv/bin/python -m pytest -q tests/test_loaders_layout.py   (Windows: .venv\Scripts\python.exe -m pytest -q tests/test_loaders_layout.py)
# MAIN PARTS: synthetic_page and _rows_with_long_tail build test images; loader tests (Unicode paths,
#             EXIF, PDF, HEIC, bad files); layout tests (columns, reading order, rotation, orientation,
#             quantity-field gutter, row ownership, crop masking); a full PDF run with a stub reader;
#             and split_wide / detect_strikethrough checks.
# =============================================================================
import hashlib
from pathlib import Path
import cv2
import numpy as np
import pytest
from PIL import Image
from loaders import iter_pages, load_page
from layout import analyse, choose_orientation, rotation_matrix


# -----------------------------------------------------------------------------
# synthetic_page
# Summary: Draws a white 800 x 480 page with "Milk 2 kg" printed 5 times down the left side
#          and, if two_columns is True, right_rows more times in a second column on the right.
# Returns: A greyscale numpy image (black text on white).
# -----------------------------------------------------------------------------
def synthetic_page(two_columns=True, right_rows=5):
    image=np.full((480,800),255,dtype=np.uint8)
    for column,n in [(35,5)]+([(430,right_rows)] if two_columns else []):
        for row in range(n):
            cv2.putText(image,'Milk 2 kg',(column,75+70*row),cv2.FONT_HERSHEY_SIMPLEX,.85,0,2,cv2.LINE_AA)
    return image


# -----------------------------------------------------------------------------
# test_unicode_path_alpha_and_downscale
# Checks: A PNG with a non-English file name and a transparent background loads correctly,
#         is shrunk to the size limit, and the original file is never changed.
# How: Save a 100 x 200 transparent PNG, load with max_side=100; assert size 50 x 100 with the
#      original size kept, transparent areas turned white, and the file hash unchanged.
# -----------------------------------------------------------------------------
def test_unicode_path_alpha_and_downscale(tmp_path):
    source=tmp_path/'買い物 list.png'
    image=Image.new('RGBA',(100,200),(0,0,0,0));image.putpixel((40,40),(0,0,0,255));image.save(source)
    before=hashlib.sha256(source.read_bytes()).hexdigest()
    page=load_page(source,max_side=100)
    assert page.size==(50,100) and page.source_size==(100,200)
    assert np.all(page.rgb[0,0]==255)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==before


# -----------------------------------------------------------------------------
# test_exif_transpose_before_coordinates
# Checks: A phone photo with an EXIF "rotate" tag is turned upright before any sizes or
#         coordinates are recorded.
# How: Save a 40 x 80 JPEG with orientation tag 6; assert both sizes come back as 80 x 40.
# -----------------------------------------------------------------------------
def test_exif_transpose_before_coordinates(tmp_path):
    source=tmp_path/'rotated.jpg'
    image=Image.new('RGB',(40,80),'white');exif=image.getexif();exif[274]=6
    image.save(source,exif=exif)
    page=load_page(source)
    assert page.source_size==(80,40) and page.size==(80,40)


# -----------------------------------------------------------------------------
# test_pdf_pages_and_requested_page
# Checks: Every PDF page is read in order at the requested resolution, one page can be asked
#         for directly, and asking for a page that does not exist gives a clear error.
# How: Make a two-page PDF of different shapes; assert page numbers and sizes at 144 dpi,
#      load page 2 directly, and expect "does not exist" for page 3.
# -----------------------------------------------------------------------------
def test_pdf_pages_and_requested_page(tmp_path):
    import pymupdf
    source=tmp_path/'two pages.pdf'
    with pymupdf.open() as doc:
        doc.new_page(width=100,height=150).insert_text((10,30),'Milk')
        doc.new_page(width=150,height=100).insert_text((10,30),'Bread')
        doc.save(source)
    pages=list(iter_pages(source,dpi=144))
    assert [p.page for p in pages]==[1,2]
    assert pages[0].size==(200,300) and pages[1].size==(300,200)
    assert load_page(source,2,dpi=144).size==(300,200)
    with pytest.raises(ValueError,match='does not exist'):load_page(source,3)


# -----------------------------------------------------------------------------
# test_heic_round_trip
# Checks: iPhone-style HEIC images can be opened with the right size and colours.
# How: Save a red 64 x 96 HEIC, load it, and assert the size and a strong red channel.
# -----------------------------------------------------------------------------
def test_heic_round_trip(tmp_path):
    import pillow_heif
    source=tmp_path/'phone.heic'
    pillow_heif.from_pillow(Image.new('RGB',(64,96),'red')).save(source)
    page=load_page(source)
    assert page.size==(64,96)
    assert page.rgb[:,:,0].mean()>200


# -----------------------------------------------------------------------------
# test_invalid_inputs_and_blank_page
# Checks: Missing or broken files give clear errors, and a blank page produces no lines and
#         no rotation instead of crashing.
# How: Expect FileNotFoundError, "Could not read" and a page-0 ValueError; then assert a white
#      image gives no boxes and orientation 0.
# -----------------------------------------------------------------------------
def test_invalid_inputs_and_blank_page(tmp_path):
    with pytest.raises(FileNotFoundError):load_page(tmp_path/'missing.png')
    source=tmp_path/'bad.png';source.write_bytes(b'not an image')
    with pytest.raises(ValueError,match='Could not read'):load_page(source)
    with pytest.raises(ValueError):load_page(source,0)
    blank=np.full((120,200),255,dtype=np.uint8)
    assert analyse(blank).boxes==[]
    assert choose_orientation(blank)[0]==0


# -----------------------------------------------------------------------------
# test_columns_and_column_first_reading_order
# Checks: A two-column list is found as two columns, and lines are read down the left column
#         first, then down the right column.
# How: analyse() the synthetic page; assert 2 columns, 10 boxes, first 5 on the left in
#      top-to-bottom order and last 5 on the right.
# -----------------------------------------------------------------------------
def test_columns_and_column_first_reading_order():
    a=analyse(synthetic_page())
    assert len(a.columns)==2
    assert len(a.boxes)==10
    assert all(b[0]<400 for b in a.boxes[:5])
    assert all(b[0]>400 for b in a.boxes[5:])
    assert [b[1] for b in a.boxes[:5]]==sorted(b[1] for b in a.boxes[:5])


# -----------------------------------------------------------------------------
# test_uneven_columns
# Checks: Two columns of different lengths (5 and 3 lines) are still found correctly.
# How: analyse() a page with 3 right-hand rows; assert 2 columns and 8 boxes.
# -----------------------------------------------------------------------------
def test_uneven_columns():
    a=analyse(synthetic_page(right_rows=3))
    assert len(a.columns)==2 and len(a.boxes)==8


# -----------------------------------------------------------------------------
# test_slanted_edge_is_not_a_text_row
# Checks: A long slanted dark line (such as a page edge or shadow) is not read as text.
# How: Draw a thick near-vertical line on the right of a one-column page; assert only the 5
#      real lines are found, all on the left.
# -----------------------------------------------------------------------------
def test_slanted_edge_is_not_a_text_row():
    image=synthetic_page(two_columns=False)
    cv2.line(image,(700,0),(735,479),0,4)
    a=analyse(image)
    assert len(a.boxes)==5
    assert all(b[2]<400 for b in a.boxes)


# -----------------------------------------------------------------------------
# test_coordinate_transforms_for_all_rotations
# Checks: For each of the four quarter-turns, the rotation matrix moves a point to the right
#         place and can be undone exactly, so boxes map back to the original photo.
# How: Check one point per rotation, check a round trip through the inverse, then assert all
#      normalised boxes from a 180-degree analysis lie between 0 and 1.
# -----------------------------------------------------------------------------
def test_coordinate_transforms_for_all_rotations():
    width,height=800,480
    expected=[(100,200),(200,700),(700,280),(280,100)]
    for k in range(4):
        matrix=rotation_matrix(width,height,k)
        assert np.allclose(matrix@np.array([100,200,1]),[*expected[k],1])
        points=np.array([[0,0,1],[width,height,1],[100,200,1]])
        restored=(points@matrix.T)@np.linalg.inv(matrix).T
        assert np.allclose(points,restored)
    a=analyse(synthetic_page(),180)
    assert all(0<=v<=1 for b in a.boxes for v in a.normalised_box(b))


# -----------------------------------------------------------------------------
# test_orientation_scores_all_four_candidates
# Checks: Automatic orientation tries all four rotations and picks the one the scorer likes,
#         so a sideways or upside-down photo is turned upright.
# How: Rotate the page, replace analyse() with a fake that records each rotation, give a
#      scorer that rewards only the expected rotation; assert all four were tried, the right
#      one was chosen, and no review flag was raised.
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("input_turn, expected", [(0,0),(1,270),(2,180),(3,90)])
def test_orientation_scores_all_four_candidates(monkeypatch,input_turn,expected):
    import layout
    from types import SimpleNamespace
    seen=[]
    # fake_analysis: records the rotation it was asked for and returns one crop
    # filled with that rotation number, so the scorer can tell candidates apart.
    def fake_analysis(gray,rotation,**kwargs):
        seen.append(rotation)
        return SimpleNamespace(crops=lambda:[np.full((5,20),rotation,dtype=float)])
    monkeypatch.setattr(layout,'analyse',fake_analysis)
    rotation,metadata=choose_orientation(np.ascontiguousarray(np.rot90(synthetic_page(),input_turn)),lambda c:1 if c[0,0]==expected else -1)
    assert set(seen)=={0,90,180,270}
    assert rotation==expected and not metadata['needs_review']


# -----------------------------------------------------------------------------
# test_aligned_quantity_field_is_not_a_second_list
# Checks: A neat column of quantities ("2 kg") on the right is not mistaken for a second list
#         of items; it is merged back into one column.
# How: Fake a two-column analysis whose right crops read "2 kg"; assert resolve_field_gutter
#      marks quantity_column_rejected and returns one column.
# -----------------------------------------------------------------------------
def test_aligned_quantity_field_is_not_a_second_list():
    from layout import resolve_field_gutter
    from types import SimpleNamespace
    gray=synthetic_page()
    fake=SimpleNamespace(columns=[(0,400),(400,800)],rotation=0,
        boxes=[(430,10,500,40),(430,80,500,110),(430,150,500,180)],
        crops=lambda:[np.zeros((30,70),dtype=np.uint8)]*3)
    analysis,metadata=resolve_field_gutter(gray,fake,lambda c:'2 kg')
    assert metadata['quantity_column_rejected']
    assert len(analysis.columns)==1


# -----------------------------------------------------------------------------
# test_real_second_column_is_retained
# Checks: A genuine second column of items is kept as it is.
# How: Right-hand crops read "Milk 2 kg"; assert the same analysis comes back, not rejected.
# -----------------------------------------------------------------------------
def test_real_second_column_is_retained():
    from layout import resolve_field_gutter
    a=analyse(synthetic_page())
    result,metadata=resolve_field_gutter(synthetic_page(),a,lambda c:'Milk 2 kg')
    assert result is a and not metadata['quantity_column_rejected']


# -----------------------------------------------------------------------------
# test_public_pdf_result_contains_every_page
# Checks: The public HandwritingOCR.recognize() call returns results for every page of a
#         PDF, each tagged with its page number and source file name.
# How: Make a two-page PDF, stub model loading and read_lines (every line reads "test raw"),
#      run recognize(); assert pages [1, 2], the source name, and the stub text on every item.
# -----------------------------------------------------------------------------
def test_public_pdf_result_contains_every_page(tmp_path,monkeypatch):
    import pymupdf
    from handwriting_ocr import HandwritingOCR
    source=tmp_path/'document.pdf'
    with pymupdf.open() as doc:
        doc.new_page(width=100,height=150).insert_text((10,30),'Milk')
        doc.new_page(width=100,height=150).insert_text((10,30),'Eggs')
        doc.save(source)
    ocr=HandwritingOCR(auto_orient=False)
    monkeypatch.setattr(ocr,'load_trocr',lambda:True)
    monkeypatch.setattr('handwriting_ocr.read_lines',
        lambda model,processor,device,crops,**kw:
            [{'raw':'test raw','text':'test raw','confidence':.6,'min_confidence':.6} for _ in crops])
    result=ocr.recognize(source)
    assert [p['page'] for p in result['pages']]==[1,2]
    for page in result['pages']:
        assert page['source']=='document.pdf'
        assert all(line['raw']=='test raw' for line in page['items'])


# -----------------------------------------------------------------------------
# test_split_wide_cuts_at_whitespace_gap
# Checks: A crop that is too wide for the reader is cut at a blank gap between words, while a
#         crop within the width limit is left whole.
# How: Build a 300 x 30 crop with two stroke blocks and a gap; assert split_wide gives 2
#      pieces no wider than the original; a 120 x 30 crop gives 1 piece.
# -----------------------------------------------------------------------------
def test_split_wide_cuts_at_whitespace_gap():
    from recognition import split_wide
    # A wide crop (aspect 10) with two ink blocks separated by a blank gutter.
    crop=np.full((30,300),255,np.uint8)
    for x in list(range(10,130,8))+list(range(170,290,8)):
        crop[6:24,x:x+2]=0            # thin vertical pen strokes
    pieces=split_wide(crop,max_aspect=8.)
    assert len(pieces)==2
    assert sum(p.shape[1] for p in pieces)<=crop.shape[1]
    # A crop already within the cap is returned whole.
    narrow=np.full((30,120),255,np.uint8);narrow[6:24,10:80:6]=0
    assert len(split_wide(narrow,max_aspect=8.))==1


# -----------------------------------------------------------------------------
# test_detect_strikethrough_flags_only_crossed_text
# Checks: Ordinary writing is not flagged as crossed out, but a horizontal line through the
#         middle of the words is.
# How: Draw pseudo-letters and assert False; add a line through the middle and assert True.
# -----------------------------------------------------------------------------
def test_detect_strikethrough_flags_only_crossed_text():
    from recognition import detect_strikethrough
    base=np.full((30,120),255,np.uint8)
    for x in range(10,110,7):base[6:24,x:x+2]=0     # pseudo letters
    assert detect_strikethrough(base,char_height=8.) is False
    struck=base.copy();struck[14:16,8:112]=0         # horizontal line through middle
    assert detect_strikethrough(struck,char_height=8.) is True


# -----------------------------------------------------------------------------
# test_split_wide_disabled_returns_whole_crop
# Checks: Setting max_aspect to 0 turns wide-crop splitting off, even for a very wide crop.
# How: Call split_wide on a 600 x 30 crop with max_aspect=0; assert one piece comes back.
# -----------------------------------------------------------------------------
def test_split_wide_disabled_returns_whole_crop():
    from recognition import split_wide
    crop=np.full((30,600),255,np.uint8);crop[6:24,10:590:8]=0
    assert len(split_wide(crop,max_aspect=0))==1


# -----------------------------------------------------------------------------
# _rows_with_long_tail
# Summary: Builds an ink mask with four rows of pseudo-letters, where row 1 ends in a "g"
#          whose long thin tail reaches down into row 2 (a common handwriting overlap).
# Returns: A 190 x 300 numpy array with ink as 255 and background as 0.
# -----------------------------------------------------------------------------
def _rows_with_long_tail():
    """Four rows of pseudo-letters; row 1 ends in a 'g' whose long tail puts
    its centre point inside row 2's band."""
    ink=np.zeros((190,300),np.uint8)
    for centre in (30,70,110,150):
        for x in range(20,180,12):ink[centre-7:centre+7,x:x+4]=255
    for x in range(20,180,24):ink[49:63,x:x+4]=255     # tall letters in row 2
    ink[24:36,226:238]=255                              # 'g' body in row 1
    ink[36:84,233:236]=255                              # thin tail into row 2
    return ink


# -----------------------------------------------------------------------------
# test_letter_tail_belongs_to_its_own_row
# Checks: A letter whose tail dips into the next row still belongs to the row holding its
#         main body, so that row's box keeps the whole letter.
# How: With ASSIGN_BY_BODY on, assert 4 rows, the "g" body owned by row 1 (index 0) and row
#      1's box reaching the "g"; with it off, show the old bug (body given to row 2). The
#      setting is restored afterwards.
# -----------------------------------------------------------------------------
def test_letter_tail_belongs_to_its_own_row():
    import layout
    ink=_rows_with_long_tail()
    old=layout.ASSIGN_BY_BODY
    try:
        layout.ASSIGN_BY_BODY=True
        boxes,owner=layout.lines_in_column(ink,14.,with_owner=True)
        assert len(boxes)==4
        assert set(np.unique(owner[24:36,226:238]))=={0}     # body -> row 1
        assert boxes[0][2]>=238                               # row 1 box keeps its 'g'
        layout.ASSIGN_BY_BODY=False                           # old rule shows the bug
        _,owner=layout.lines_in_column(ink,14.,with_owner=True)
        assert set(np.unique(owner[24:36,226:238]))=={1}
    finally:
        layout.ASSIGN_BY_BODY=old


# -----------------------------------------------------------------------------
# test_crops_paint_out_other_rows_ink
# Checks: When a line's crop is cut, ink belonging to a neighbouring row (such as the "g"
#         tail) is painted white, while the line's own ink is left untouched.
# How: Build an Analysis with the owner map, take row 2's crop; assert any row 1 pixels in it
#      are white and all row 2 pixels are still black.
# -----------------------------------------------------------------------------
def test_crops_paint_out_other_rows_ink():
    import layout
    ink=_rows_with_long_tail()
    gray=np.where(ink>0,0,255).astype(np.uint8)
    boxes,owner=layout.lines_in_column(ink,14.,with_owner=True)
    analysis=layout.Analysis(gray,gray,ink,boxes,[(0,300)],np.eye(3),(300,190),0,0.,14.,owner,255.)
    x0,y0,x1,y1=boxes[1]
    crop=analysis.crops()[1]
    tail=(owner[y0:y1,x0:x1]==0)
    if tail.any():                                            # row 1's tail inside row 2's box
        assert (crop[tail]==255).all()
    own=(owner[y0:y1,x0:x1]==1)
    assert (crop[own]==0).all()                               # row 2's own ink untouched
