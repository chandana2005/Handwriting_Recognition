# =============================================================================
# FILE: layout.py
# PURPOSE: Finds where the writing is on a page: removes ruled lines, shadows and
#   specks, straightens the page, splits it into columns and boxes each written line.
#   It also works out which way up the page is.
# WHERE IT FITS: Second pipeline step, after loaders.py. handwriting_ocr.py calls
#   analyse(), choose_orientation() and resolve_field_gutter(); the boxes then go to
#   line_split.py and recognition.py.
# MAIN PARTS: runs, foreground, remove_rules, clean_components, find_columns,
#   lines_in_column, Analysis, rotation_matrix, analyse, choose_orientation,
#   resolve_field_gutter
# =============================================================================
"""Resolution-independent rule removal, column gutters and text-line boxes."""
from dataclasses import dataclass
import cv2
import numpy as np
from reference_ocr import estimate_skew, estimate_line_pitch


# Layout options (both on by default; see docs/reports/LAYOUT_REPORT.md for the DEV evidence).
# CLIP_ROWS: a box may reach only a little beyond its own row band, so a long
#   letter tail ("g" in "kg") cannot stretch it over the next row.
# MASK_NEIGHBOURS: ink belonging to other rows is painted out of each crop
#   before reading, as the original reference code did.
# ASSIGN_BY_BODY: a blob of ink belongs to the row holding most of its body
#   (pixels near a row's centre line), not the row containing its centre point.
#   A "g" with a long tail has its centre point in the row below.
ASSIGN_BY_BODY = True
CLIP_ROWS = True
MASK_NEIGHBOURS = True
# Half-height of each row's body band, in line spacings: half the minimum gap
# between row centres (0.6), so neighbouring bands never overlap.
BODY_HALF = 0.3
# How far (in line spacings) a box may reach above / below its row band.
ROW_REACH_UP = 0.25
ROW_REACH_DOWN = 0.35


# -----------------------------------------------------------------------------
# runs(mask)
# Summary: Finds each stretch of consecutive True values in a 1-D mask.
# Returns: a list of (start, end) pairs; end is one past the last True.
# -----------------------------------------------------------------------------
def runs(mask):
    edges=np.diff(np.r_[False,np.asarray(mask,dtype=bool),False].astype(int))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))


# -----------------------------------------------------------------------------
# foreground(gray)
# Summary: Separates ink from paper while evening out shadows and uneven
#   lighting.
# How it works:
#   1. Applies a 3x3 median filter (if the image is at least 3 px each way) to
#      remove fine scan texture.
#   2. Estimates the background lighting with a strong blur (sigma 15).
#   3. Divides the image by that background so the paper is evenly bright.
#   4. If the result is almost flat (range under 3), returns an empty ink mask.
#   5. Otherwise Otsu thresholding marks the dark pixels as ink (255).
# Returns: (normalised greyscale image, ink mask).
# -----------------------------------------------------------------------------
def foreground(gray):
    # Median filtering removes small scan texture before estimating illumination.
    smooth=cv2.medianBlur(gray,3) if min(gray.shape)>=3 else gray
    background=cv2.GaussianBlur(smooth,(0,0),15)
    normalised=cv2.divide(smooth,np.maximum(background,1),scale=255)
    if np.ptp(normalised)<3: return normalised,np.zeros_like(gray)
    _,ink=cv2.threshold(normalised,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    return normalised,ink


# -----------------------------------------------------------------------------
# remove_rules(ink)
# Summary: Removes long straight lines such as notebook rules and margins,
#   leaving the handwriting.
# How it works:
#   1. A morphological opening with a long thin rectangle (40% of the page
#      width or height, at least 30 px) keeps only long horizontal and
#      vertical strokes.
#   2. Hough line detection finds long, slightly tilted lines; near-vertical
#      ones longer than 35% of the height and near-horizontal ones longer
#      than 60% of the width are drawn into the rule mask (3 px thick).
#   3. Widens the rule mask by one pixel all round.
#   4. Subtracts the rules from the ink.
# Returns: (ink without rules, rule mask).
# -----------------------------------------------------------------------------
def remove_rules(ink):
    height,width=ink.shape
    rules=np.zeros_like(ink)
    # Long strokes are document rules, not word underlines. Hough handles tilt.
    for horizontal in (True,False):
        length=max(30,round((width if horizontal else height)*.4))
        kernel=(length,1) if horizontal else (1,length)
        rules |= cv2.morphologyEx(ink,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,kernel))
    lines=cv2.HoughLinesP(ink,1,np.pi/180,threshold=max(25,min(height,width)//8),
                         minLineLength=max(30,min(height,width)*.4),maxLineGap=10)
    if lines is not None:
        for x0,y0,x1,y1 in lines.reshape(-1,4):
            dx,dy=abs(x1-x0),abs(y1-y0)
            if (dy>height*.35 and dx<=dy*.15) or (dx>width*.6 and dy<=dx*.15):
                cv2.line(rules,(x0,y0),(x1,y1),255,3)
    rules=cv2.dilate(rules,np.ones((3,3),np.uint8))
    return cv2.subtract(ink,rules),rules


# -----------------------------------------------------------------------------
# clean_components(ink)
# Summary: Drops specks, page edges and shadow strips, and estimates the
#   typical letter height.
# How it works:
#   1. Finds connected blobs of ink and their sizes.
#   2. Picks letter-like blobs (not tiny, at least 4 px tall, under 12% of the
#      page height and 35% of its width); their median height is char_height
#      (or max(8, height/80) if there are none).
#   3. Keeps blobs whose area is at least (0.12 x char_height) squared.
#   4. Removes tall thin blobs (page edges, shadows), very wide flat blobs, and
#      short blobs touching the top or bottom edge.
# Returns: (cleaned ink mask, char_height in pixels).
# -----------------------------------------------------------------------------
def clean_components(ink):
    height,width=ink.shape
    _,labels,stats,_=cv2.connectedComponentsWithStats(ink,connectivity=8)
    x,y,w,h,area=stats.T
    candidates=(area>=max(8,height*width*1e-5))&(h>=4)&(h<height*.12)&(w<width*.35)
    candidates[0]=False
    char_height=float(np.median(h[candidates])) if candidates.any() else max(8,height/80)
    keep=(area>=max(4,(char_height*.12)**2))
    # Page boundaries/shadows are long, thin components, even when not straight.
    keep &= ~((h>height*.25)&(w<max(char_height*.5,height*.035)))
    keep &= ~((w>width*.5)&(h<char_height*.2))
    keep &= ~(((y<=2)|(y+h>=height-2))&(h<char_height*.75))
    keep[0]=False
    return (keep[labels].astype(np.uint8)*255),char_height


# -----------------------------------------------------------------------------
# find_columns(ink, char_height)
# Summary: Decides whether the page has two columns of writing and, if so,
#   where to cut between them.
# How it works:
#   1. Counts ink pixels in each pixel column and smooths that profile over
#      about a quarter of char_height.
#   2. Looks for low-ink stretches (gaps) at or below a floor set from the
#      profile's lower quartile, capped at 35% of its peak.
#   3. A gap counts only if it is wide enough (at least max(8, 0.6 x
#      char_height)), sits in the middle half of the writing, has at least 6%
#      of the ink on each side, and each side has ink on enough rows.
#   4. Runs lines_in_column on both sides; both must give boxes, and the gap is
#      rejected if one side has under half as many lines and those lines are
#      short (median width under 6 x char_height).
#   5. Scores each remaining gap by its width x the square root of the smaller
#      side's ink share, and keeps the best.
# Returns: [(0, width)] for one column, or [(0, cut), (cut, width)] for two.
# -----------------------------------------------------------------------------
def find_columns(ink, char_height):
    height,width=ink.shape
    if not ink.any(): return [(0,width)]
    profile=(ink>0).sum(axis=0).astype(float)
    occupied=np.flatnonzero(profile)
    left,right=int(occupied[0]),int(occupied[-1])+1
    span=right-left
    window=max(1,round(char_height/4))
    profile=np.convolve(profile,np.ones(window)/window,mode='same')
    candidates=[]
    total=profile.sum()
    gutter_floor=max(1,min(profile.max()*.35,float(np.quantile(profile[left:right],.25))))
    for start,end in runs(profile<=gutter_floor):
        centre=(start+end)/2
        if end-start<max(8,char_height*.6): continue
        if not left+span*.25<centre<right-span*.25: continue
        left_ink,right_ink=profile[:start].sum(),profile[end:].sum()
        if min(left_ink,right_ink)<total*.06: continue
        # Both regions must have text occupying several rows, not a stray mark.
        if min(np.count_nonzero(ink[:,:start].any(axis=1)),np.count_nonzero(ink[:,end:].any(axis=1)))<char_height*1.5:continue
        cut=int(centre)
        sides=[lines_in_column(ink[:,:cut],char_height),lines_in_column(ink[:,cut:],char_height)]
        if not all(sides):continue
        smaller=min(sides,key=len);larger=max(sides,key=len)
        if len(smaller)<len(larger)*.5 and np.median([b[2]-b[0] for b in smaller])<char_height*6:continue
        score=(end-start)*np.sqrt(min(left_ink,right_ink)/total)
        candidates.append((score,int(centre)))
    if not candidates:return [(0,width)]
    _,cut=max(candidates)
    return [(0,cut),(cut,width)]


# -----------------------------------------------------------------------------
# lines_in_column(ink, char_height, offset=0, with_owner=False)
# Summary: Finds the written rows in one column and boxes each one, deciding
#   which row owns every blob of ink.
# How it works:
#   1. Counts ink per pixel row, estimates the line spacing (pitch; falls back
#      to 2 x char_height if missing or too small) and smooths the profile.
#   2. Takes local peaks above 8% of the maximum as row centres, keeping the
#      strongest ones at least 0.6 pitch apart.
#   3. Cuts at the lowest point between each pair of neighbouring peaks, giving
#      each row its own band.
#   4. Gives each connected blob to a row: by default the row whose body band
#      (0.3 pitch either side of its peak) holds most of its pixels, otherwise
#      the row holding its centre point. Blobs taller than 1.5 pitch are split
#      pixel by pixel by row band.
#   5. For each row, takes its ink, clips it to the row band plus a small reach
#      above and below (when CLIP_ROWS is on), skips rows with too little ink
#      or narrower than char_height, and pads the box slightly.
# Returns: a list of boxes (x0, y0, x1, y1), shifted right by offset; with
#   with_owner, also a map giving each pixel's owning box index (-1 for none).
# -----------------------------------------------------------------------------
def lines_in_column(ink, char_height, offset=0, with_owner=False):
    """Row boxes in one column. With with_owner, also return a map giving, for
    every ink pixel, the index (within this column's boxes) of the box that
    owns it, or -1."""
    height,width=ink.shape
    profile=(ink>0).sum(axis=1).astype(float)
    if not profile.any(): return ([],np.full(ink.shape,-1,np.int32)) if with_owner else []
    pitch=estimate_line_pitch(profile)
    if pitch is None or pitch<char_height*1.2: pitch=max(8,round(char_height*2))
    window=max(3,round(pitch/5))|1
    smooth=np.convolve(profile,np.ones(window)/window,mode='same')
    # Local peaks survive descenders which bridge the otherwise empty row gap.
    candidates=[y for y in range(height) if smooth[y]>smooth.max()*.08
        and (y==0 or smooth[y]>=smooth[y-1])
        and (y==height-1 or smooth[y]>smooth[y+1])]
    peaks=[]
    for y in sorted(candidates,key=lambda y:smooth[y],reverse=True):
        if all(abs(y-p)>=pitch*.6 for p in peaks):peaks.append(y)
    peaks.sort()
    cuts=[0]
    for upper,lower in zip(peaks,peaks[1:]):
        between=smooth[upper:lower+1]
        lowest=np.flatnonzero(between<=between.min()+1e-9)
        cuts.append(upper+int(lowest[len(lowest)//2]))
    cuts.append(height)
    _,labels,stats,centres=cv2.connectedComponentsWithStats(ink,connectivity=8)
    row_owner=np.searchsorted(cuts,np.arange(height),side='right')-1
    blob_owner=row_owner[np.clip(centres[:,1].astype(int),0,height-1)]
    if ASSIGN_BY_BODY and peaks:
        body=np.full(height,-1,np.int64);half=max(1,round(pitch*BODY_HALF))
        for number,peak in enumerate(peaks):body[max(0,peak-half):peak+half+1]=number
        ys,xs=np.nonzero(labels)
        rows=body[ys];inside=rows>=0
        counts=np.bincount(labels[ys[inside],xs[inside]]*len(peaks)+rows[inside],
                           minlength=stats.shape[0]*len(peaks)).reshape(stats.shape[0],len(peaks))
        # Blobs with no pixels in any body band keep the centre-point rule.
        blob_owner=np.where(counts.sum(axis=1)>0,counts.argmax(axis=1),blob_owner)
    tall=stats[:,cv2.CC_STAT_HEIGHT]>pitch*1.5
    owner=np.where(tall[labels],row_owner[:,None],blob_owner[labels])
    owner[labels==0]=-1
    boxes=[]
    row_box=np.full(len(peaks),-1,np.int32)
    up,down=round(pitch*ROW_REACH_UP),round(pitch*ROW_REACH_DOWN)
    for number in range(len(peaks)):
        own=(ink>0)&(owner==number)
        if CLIP_ROWS:
            top,bottom=max(0,cuts[number]-up),min(height,cuts[number+1]+down)
            band=np.zeros_like(own);band[top:bottom]=own[top:bottom];own=band
        ys,xs=np.nonzero(own)
        if len(xs)<max(8,char_height**2*.12):continue
        x0,x1=int(xs.min()),int(xs.max())+1;y0,y1=int(ys.min()),int(ys.max())+1
        # An isolated dot/letter is not a shopping-list row. Short real words
        # can be a single connected component, so do not require blob counts.
        if x1-x0<char_height:continue
        pad=max(2,round(char_height*.15))
        boxes.append((max(0,x0-pad)+offset,max(0,y0-pad),min(width,x1+pad)+offset,min(height,y1+pad)))
        row_box[number]=len(boxes)-1
    if with_owner:
        return boxes,np.where(owner>=0,row_box[np.clip(owner,0,None)],-1).astype(np.int32)
    return boxes


# -----------------------------------------------------------------------------
# Analysis
# Summary: Holds everything layout analysis found on one page, plus helpers
#   to map boxes back to the source image and to cut out line crops.
# How it works:
#   1. gray is the rotated, straightened page; clean is the shadow-free
#      greyscale with rules painted over; ink is the cleaned ink mask.
#   2. boxes and columns are in that processed frame; owner maps each ink
#      pixel to its box (None when neighbour masking is off).
#   3. to_input and input_size convert processed coordinates back to the
#      EXIF-corrected source; rotation, skew and char_height record what was
#      done; paper is the background brightness used to paint out other rows.
# Returns: an Analysis object when created.
# -----------------------------------------------------------------------------
@dataclass
class Analysis:
    gray: np.ndarray
    clean: np.ndarray
    ink: np.ndarray
    boxes: list
    columns: list
    to_input: np.ndarray
    input_size: tuple
    rotation: int
    skew: float
    char_height: float
    owner: np.ndarray = None   # box index owning each ink pixel, or -1
    paper: float = 255.

    # -----------------------------------------------------------------------------
    # normalised_box(self, box)
    # Summary: Converts a box from the processed image back to the source image,
    #   as fractions of the source width and height.
    # How it works:
    #   1. Takes the four corners of the box.
    #   2. Applies to_input, which undoes the deskew and the rotation.
    #   3. Divides by the source size and takes the enclosing rectangle, clipped
    #      to the range 0-1.
    # Returns: [left, top, right, bottom] as floats between 0 and 1.
    # -----------------------------------------------------------------------------
    def normalised_box(self, box):
        x0,y0,x1,y1=box
        corners=np.array([[x0,y0,1],[x1,y0,1],[x0,y1,1],[x1,y1,1]]) @ self.to_input.T
        points=corners[:,:2]/np.array(self.input_size)
        lo=np.clip(points.min(axis=0),0,1);hi=np.clip(points.max(axis=0),0,1)
        return [float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])]

    # -----------------------------------------------------------------------------
    # crop(self, box, number)
    # Summary: Cuts out one line's cleaned image, painting out ink that belongs
    #   to other lines.
    # How it works:
    #   1. Copies the clean image inside the box.
    #   2. If there is an owner map, finds pixels owned by other boxes.
    #   3. Widens that area by one pixel to catch soft edges, but never over this
    #      line's own ink, and fills it with the paper colour.
    # Returns: the greyscale crop as a NumPy array.
    # -----------------------------------------------------------------------------
    def crop(self, box, number):
        """Cleaned pixels inside ``box``, with ink owned by any line other than
        ``number`` painted out (when neighbour masking is on)."""
        x0,y0,x1,y1=box
        crop=self.clean[y0:y1,x0:x1].copy()
        if self.owner is not None:
            region=self.owner[y0:y1,x0:x1]
            others=((region>=0)&(region!=number)).astype(np.uint8)
            if others.any():
                # Widen by a pixel to catch anti-aliased edges, but never
                # paint over this row's own ink.
                others=cv2.dilate(others,np.ones((3,3),np.uint8))>0
                crop[others&(region!=number)]=self.paper
        return crop

    # -----------------------------------------------------------------------------
    # crops(self)
    # Summary: Cuts out every line box in order, using crop().
    # Returns: a list of greyscale NumPy arrays.
    # -----------------------------------------------------------------------------
    def crops(self):
        return [self.crop(box,number) for number,box in enumerate(self.boxes)]


# -----------------------------------------------------------------------------
# rotation_matrix(width, height, k)
# Summary: Gives the 3x3 matrix that moves a point of the original image to
#   where it lands after np.rot90 by k quarter-turns anticlockwise.
# Returns: a 3x3 NumPy array.
# -----------------------------------------------------------------------------
def rotation_matrix(width,height,k):
    return [np.eye(3),np.array([[0,1,0],[-1,0,width],[0,0,1]]),
            np.array([[-1,0,width],[0,-1,height],[0,0,1]]),
            np.array([[0,-1,height],[1,0,0],[0,0,1]])][k%4]


# -----------------------------------------------------------------------------
# analyse(gray, rotation=0, split_columns=True)
# Summary: Full layout analysis of one greyscale page at a given rotation.
# How it works:
#   1. Turns the page by rotation (in steps of 90 degrees, anticlockwise).
#   2. Separates the ink (foreground), removes rules and cleans blobs, giving
#      the ink mask and char_height.
#   3. Estimates the skew; if it is 0.5 degrees or more, levels the page and
#      repeats step 2.
#   4. Paints over the removed rules in the clean image (inpainting) so they
#      do not show in the crops.
#   5. Finds columns (unless split_columns is False), boxes each column's lines
#      with lines_in_column and merges the owner maps using page-wide box
#      numbers.
#   6. Measures the paper brightness and builds the transform back to the
#      source frame.
# Returns: an Analysis (the owner map is kept only when MASK_NEIGHBOURS is on).
# -----------------------------------------------------------------------------
def analyse(gray, rotation=0, split_columns=True):
    height,width=gray.shape
    k=(rotation//90)%4
    rotated=np.ascontiguousarray(np.rot90(gray,k))
    clean,ink=foreground(rotated)
    ink,rules=remove_rules(ink)
    ink,char_height=clean_components(ink)
    angle=estimate_skew(ink) if ink.any() else 0.
    if abs(angle)<.5:angle=0.
    h,w=rotated.shape
    affine=cv2.getRotationMatrix2D((w/2,h/2),angle,1.)
    if angle:
        rotated=cv2.warpAffine(rotated,affine,(w,h),borderValue=255)
        clean,ink=foreground(rotated)
        ink,rules=remove_rules(ink)
        ink,char_height=clean_components(ink)
    clean=cv2.inpaint(clean,rules,3,cv2.INPAINT_TELEA) if rules.any() else clean
    columns=find_columns(ink,char_height) if split_columns else [(0,w)]
    boxes=[];owner=np.full(ink.shape,-1,np.int32)
    for x0,x1 in columns:
        found,local=lines_in_column(ink[:,x0:x1],char_height,x0,with_owner=True)
        view=owner[:,x0:x1];taken=local>=0;view[taken]=local[taken]+len(boxes)
        boxes.extend(found)
    background=clean[ink==0]
    paper=float(np.median(background)) if background.size else 255.
    transform=np.eye(3);transform[:2]=affine
    transform=transform@rotation_matrix(width,height,k)
    return Analysis(rotated,clean,ink,boxes,columns,np.linalg.inv(transform),(width,height),rotation,angle,char_height,
                    owner if MASK_NEIGHBOURS else None,paper)


# -----------------------------------------------------------------------------
# choose_orientation(gray, score_crop=None)
# Summary: Works out which way up the page is. Geometry decides whether text
#   runs across or down; TrOCR scores choose between that and upside down.
# How it works:
#   1. Cleans the ink; a blank page returns 0.
#   2. Estimates a stroke size from the blobs, joins nearby letters into
#      words and measures how wide and flat the words are, both for the page
#      as it is and turned sideways (transposed).
#   3. Picks axis 0 or 90 from whichever gives flatter words. With no scorer,
#      returns that axis marked for review.
#   4. For each of 0, 90, 180 and 270, runs analyse without columns, takes up
#      to three wide crops from the middle of the page and scores them with
#      score_crop (median).
#   5. Between the axis and the axis + 180, keeps the higher score, but keeps
#      the geometric axis if the gap is under 0.15. Marks needs_review if the
#      score gap or the axis gap is under 0.15.
# Returns: (rotation in degrees, metadata dict with method, scores and margins).
# -----------------------------------------------------------------------------
def choose_orientation(gray, score_crop=None):
    """Find the text axis geometrically; optional OCR distinguishes 180 degrees.

    Scores use the same pretrained model, never labels, names or a lexicon.
    """
    _,ink=foreground(gray);ink,_=remove_rules(ink);ink,_=clean_components(ink)
    if not ink.any():return 0,{'needs_review':False,'method':'blank','scores':{}}
    # Link nearby letters into words using a rotation-invariant stroke scale.
    # Raw row-projection sharpness confuses aligned quantity fields with text.
    _,_,stats,_=cv2.connectedComponentsWithStats(ink,connectivity=8)
    useful=stats[1:]
    useful=useful[useful[:,4]>=8]
    scale=float(np.median(np.minimum(useful[:,2],useful[:,3]))) if len(useful) else 8.
    # word_shape: joins letters into words, then gives the weighted average of
    # log(1 + width/height) of the word blobs; higher means flatter words.
    def word_shape(mask):
        words=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((1,max(3,round(scale*2))),np.uint8))
        _,_,components,_=cv2.connectedComponentsWithStats(words,connectivity=8)
        components=components[1:]
        components=components[components[:,4]>=max(8,scale**2*.2)]
        if not len(components):return 0.
        ratios=components[:,2]/np.maximum(1,components[:,3])
        return float(np.average(np.log1p(ratios),weights=np.sqrt(components[:,4])))
    strengths=[word_shape(ink),word_shape(np.ascontiguousarray(ink.T))]
    axis=0 if strengths[0]>=strengths[1] else 90
    candidates=[0,90,180,270]
    if score_crop is None:
        return axis,{'needs_review':True,'method':'geometry_only','scores':{},'axis_strengths':strengths}
    scores={}
    for rotation in candidates:
        analysis=analyse(gray,rotation,split_columns=False)
        # Sample interior rows so page headers/footers cannot dominate orientation.
        crops=analysis.crops()
        eligible=[c for c in crops if c.shape[1]>c.shape[0]*1.5]
        if not eligible: scores[rotation]=-100.;continue
        indices=np.unique(np.round(np.linspace(.25,.75,min(3,len(eligible)))*(len(eligible)-1)).astype(int))
        scores[rotation]=float(np.median([score_crop(eligible[i]) for i in indices]))
    eligible=[axis,(axis+180)%360]
    best=max(eligible,key=scores.get)
    ordered=sorted([scores[k] for k in eligible],reverse=True)
    margin=ordered[0]-ordered[1]
    # If polarity evidence is weak, preserve the geometrical candidate and flag.
    axis_margin=abs(strengths[0]-strengths[1])/max(strengths)
    uncertain=margin<.15 or axis_margin<.15
    return (axis if margin<.15 else best),{'needs_review':uncertain,'method':'word_shape_and_trocr','scores':scores,'axis_strengths':strengths,'margin':margin,'axis_margin':axis_margin}


# -----------------------------------------------------------------------------
# resolve_field_gutter(gray, analysis, read_crop)
# Summary: Checks whether a two-column split is really item names plus a
#   column of quantities, and undoes the split if so.
# How it works:
#   1. Acts only when there are exactly two columns.
#   2. Reads up to three evenly spaced boxes from the right-hand column with
#      read_crop.
#   3. Counts readings that are only numbers with an optional unit (kg, g, l,
#      ml, pcs, pack, dozen and similar).
#   4. If at least two readings, and at least two-thirds of them, are numeric,
#      runs analyse again as a single column.
# Returns: (Analysis, metadata dict with checked, quantity_column_rejected and
#   readings).
# -----------------------------------------------------------------------------
def resolve_field_gutter(gray, analysis, read_crop):
    """Reject a proposed column that is actually an aligned quantity field.

    Geometry cannot distinguish two text columns from names plus quantities.
    The existing recogniser provides limited evidence; no grocery lexicon is used.
    """
    if len(analysis.columns)!=2:return analysis,{'checked':False}
    import re
    cut=analysis.columns[0][1]
    candidates=[crop for box,crop in zip(analysis.boxes,analysis.crops()) if box[0]>=cut]
    if not candidates:return analysis,{'checked':False}
    indices=np.unique(np.linspace(0,len(candidates)-1,min(3,len(candidates))).astype(int))
    raw=[read_crop(candidates[i]) for i in indices]
    pattern=r'[\d\s.,/½¼¾-]+(?:kg|kgs|k|leg|legs|g|gm|gms|l|lt|ltr|litre|ml|pcs|pc|pack|pkt|pkts|dozen)?[. ]*'
    numeric=sum(re.fullmatch(pattern,t.strip().casefold()) is not None for t in raw)
    rejected=numeric>=2 and numeric>=len(raw)*2/3
    if rejected:analysis=analyse(gray,analysis.rotation,split_columns=False)
    return analysis,{'checked':True,'quantity_column_rejected':rejected,'readings':raw}
