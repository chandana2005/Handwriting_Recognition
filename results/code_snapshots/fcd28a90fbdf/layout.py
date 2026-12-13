"""Resolution-independent rule removal, column gutters and text-line boxes."""
from dataclasses import dataclass
import cv2
import numpy as np
from reference_ocr import estimate_skew, estimate_line_pitch


# Layout options (both on by default; see LAYOUT_REPORT.md for the DEV evidence).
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


def runs(mask):
    edges=np.diff(np.r_[False,np.asarray(mask,dtype=bool),False].astype(int))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))


def foreground(gray):
    # Median filtering removes small scan texture before estimating illumination.
    smooth=cv2.medianBlur(gray,3) if min(gray.shape)>=3 else gray
    background=cv2.GaussianBlur(smooth,(0,0),15)
    normalised=cv2.divide(smooth,np.maximum(background,1),scale=255)
    if np.ptp(normalised)<3: return normalised,np.zeros_like(gray)
    _,ink=cv2.threshold(normalised,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    return normalised,ink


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

    def normalised_box(self, box):
        x0,y0,x1,y1=box
        corners=np.array([[x0,y0,1],[x1,y0,1],[x0,y1,1],[x1,y1,1]]) @ self.to_input.T
        points=corners[:,:2]/np.array(self.input_size)
        lo=np.clip(points.min(axis=0),0,1);hi=np.clip(points.max(axis=0),0,1)
        return [float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])]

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

    def crops(self):
        return [self.crop(box,number) for number,box in enumerate(self.boxes)]


def rotation_matrix(width,height,k):
    return [np.eye(3),np.array([[0,1,0],[-1,0,width],[0,0,1]]),
            np.array([[-1,0,width],[0,-1,height],[0,0,1]]),
            np.array([[0,-1,height],[1,0,0],[0,0,1]])][k%4]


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
