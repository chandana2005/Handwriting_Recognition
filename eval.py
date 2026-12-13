# =============================================================================
# FILE: eval.py
# PURPOSE: Scores an OCR pipeline (the original Baseline or the new Current pipeline) against
#   the answer key in ground_truth/, and saves each run to results/ with code hashes and a code
#   snapshot so it can be traced later and is never overwritten.
# WHERE IT FITS: Run from the command line after changing loaders.py, layout.py, line_split.py,
#   recognition.py or parser.py, to measure the effect on the DEV split. TEST is sealed: it needs
#   --final and verified labels, and runs only once (a marker file blocks repeats).
# MAIN PARTS: digest, normalise, iou, match_boxes, item_equal, score_page, aggregate,
#   read_dataset, select_split, validate_label, Baseline, Current, main
# =============================================================================
"""Group-weighted OCR evaluation with a locked, one-shot TEST gate.

Baseline inference delegates to the unchanged reference pipeline. Preview
rendering is for annotation only and does not make PDF/HEIC baseline inputs load.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import sys
import unicodedata
import csv

from project_environment import configure_environment
ROOT = configure_environment()


# -----------------------------------------------------------------------------
# digest(path)
# Summary: Gives the SHA-256 fingerprint of a file's bytes, used to spot any change to the
#   manifest, source photos, labels or code.
# Returns: the hash as a hex string.
# -----------------------------------------------------------------------------
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# -----------------------------------------------------------------------------
# normalise(text)
# Summary: Puts text into a simple comparable form: Unicode NFKC, case-folded, a leading list
#   number such as "1." or "2)" removed, and runs of spaces collapsed. No spelling correction.
# Returns: the cleaned string.
# -----------------------------------------------------------------------------
def normalise(text):
    """Case/space normalisation only; no lexicon or semantic correction."""
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.sub(r'^\s*\d+[.)]\s+', '', text)
    return ' '.join(text.split())


# -----------------------------------------------------------------------------
# iou(a, b)
# Summary: Intersection over union of two boxes given as [x0, y0, x1, y1]: how much they
#   overlap, from 0 (not at all) to 1 (identical).
# Returns: a float; 0.0 if the combined area is zero.
# -----------------------------------------------------------------------------
def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection/union if union > 0 else 0.0


# -----------------------------------------------------------------------------
# match_boxes(truth, predicted, threshold=0.5)
# Summary: Pairs answer-key boxes with predicted boxes one-to-one, getting as many pairs as
#   possible among boxes that overlap with IoU >= threshold.
# How it works:
#   1. For each truth box, list the predicted boxes with IoU at or above the threshold,
#      largest overlap first.
#   2. For each truth box in turn, try to claim a candidate; if it is already taken, try to
#      move its current owner to another free candidate (augmenting-path matching).
#   3. Read the final assignments back out.
# Returns: a sorted list of (truth_index, predicted_index) pairs.
# -----------------------------------------------------------------------------
def match_boxes(truth, predicted, threshold=0.5):
    """Maximum-cardinality one-to-one matching, prioritising larger IoU."""
    edges = {i: sorted([j for j,b in enumerate(predicted) if iou(a,b)>=threshold],
                      key=lambda j:iou(a,predicted[j]), reverse=True) for i,a in enumerate(truth)}
    assigned = {}
    # augment: tries to give truth box i a predicted box, re-routing earlier claims if needed;
    # "seen" stops the search visiting the same predicted box twice.
    def augment(i, seen):
        for j in edges[i]:
            if j in seen: continue
            seen.add(j)
            if j not in assigned or augment(assigned[j], seen):
                assigned[j] = i
                return True
        return False
    for i in range(len(truth)): augment(i,set())
    return sorted((i,j) for j,i in assigned.items())


# -----------------------------------------------------------------------------
# item_equal(reference, prediction)
# Summary: Decides whether a predicted item exactly matches an answer-key item on name,
#   quantity and unit.
# How it works:
#   1. Return False if the reference is marked uncertain or the prediction lacks name,
#      quantity or unit.
#   2. Compare names after normalise(); a missing predicted name counts as empty text.
#   3. Quantities match if both are None, or both are numbers that are equal within a tiny
#      tolerance.
#   4. Units must be exactly the same.
# Returns: True or False.
# -----------------------------------------------------------------------------
def item_equal(reference, prediction):
    if reference.get('uncertain') or any(k not in prediction for k in ('name','quantity','unit')):
        return False
    if normalise(reference['name']) != normalise(prediction['name'] or ''):
        return False
    a,b=reference['quantity'],prediction['quantity']
    quantity_equal = (a is None and b is None) or (
        isinstance(a,(int,float)) and isinstance(b,(int,float)) and math.isclose(a,b,abs_tol=1e-8))
    return quantity_equal and reference['unit']==prediction['unit']


# -----------------------------------------------------------------------------
# score_page(label, prediction)
# Summary: Works out all metrics for one page by comparing the pipeline's output with the
#   answer key.
# How it works:
#   1. Drop answer-key items marked excluded and turn their pixel boxes into 0-1 fractions
#      of the image size.
#   2. Match truth boxes to predicted box_normalised boxes (match_boxes, IoU >= 0.5) to get
#      segmentation recall and precision.
#   3. Join all normalised raw text on each side into one string and measure CER and WER
#      with jiwer, so missing lines, extra lines and order mistakes all count.
#   4. Count matched pairs whose name/quantity/unit are exactly right (item_equal); uncertain
#      reference items are left out of the denominator.
#   5. Only if every predicted item has a true/false needs_review flag, compute the review
#      rate and the accuracy of unflagged items; otherwise these stay None.
# Returns: a dict of counts and rates, including load_failed when the page could not be opened.
# -----------------------------------------------------------------------------
def score_page(label, prediction):
    import jiwer
    truth=[t for t in label['items'] if not t.get('excluded',False)]
    predicted=prediction['items']
    width,height=label['image_size']
    gt_boxes=[[t['box'][0]/width,t['box'][1]/height,t['box'][2]/width,t['box'][3]/height] for t in truth]
    pairs=match_boxes(gt_boxes,[t['box_normalised'] for t in predicted])
    reference='\n'.join(normalise(t['raw']) for t in truth)
    hypothesis='\n'.join(normalise(t['raw']) for t in predicted)
    # A single string includes missing/extra lines and reading-order mistakes.
    reference=' '.join(reference.split());hypothesis=' '.join(hypothesis.split())
    words=jiwer.process_words(reference,hypothesis)
    chars=jiwer.process_characters(reference,hypothesis)
    eligible=[i for i,t in enumerate(truth) if not t.get('uncertain')]
    correct_pairs=[(i,j) for i,j in pairs if item_equal(truth[i],predicted[j])]
    # Unknown review status must not be treated as an explicit false flag.
    review_available=bool(predicted) and all(isinstance(t.get('needs_review'),bool) for t in predicted)
    unflagged=[j for j,t in enumerate(predicted) if t.get('needs_review') is False]
    correct_unflagged=sum(j in unflagged for _,j in correct_pairs)
    return {
        'reference_items':len(truth),'predicted_items':len(predicted),
        'segmentation_matches':len(pairs),
        'segmentation_recall':len(pairs)/len(truth) if truth else 1.0,
        'segmentation_precision':len(pairs)/len(predicted) if predicted else (0.0 if truth else 1.0),
        'cer':chars.cer,'wer':words.wer,
        'character_errors':chars.substitutions+chars.deletions+chars.insertions,
        'word_errors':words.substitutions+words.deletions+words.insertions,
        'item_accuracy':len(correct_pairs)/len(eligible) if eligible else None,
        'item_accuracy_denominator':len(eligible),'correct_structured_items':len(correct_pairs),
        'needs_review_rate':sum(t['needs_review'] for t in predicted)/len(predicted) if review_available else None,
        'unflagged_item_accuracy':correct_unflagged/len(unflagged) if review_available and unflagged else None,
        'uncertain_reference_items':sum(t.get('uncertain',False) for t in truth),
        'load_failed':prediction['error'] is not None,
    }


METRICS=('cer','wer','segmentation_recall','segmentation_precision','item_accuracy','needs_review_rate','unflagged_item_accuracy')


# -----------------------------------------------------------------------------
# aggregate(records)
# Summary: Combines per-page results into overall numbers, giving every list group equal
#   weight so that groups with many pages do not dominate.
# How it works:
#   1. Sort page records into their groups.
#   2. For each group, average each metric over its pages; if any page has None for that
#      metric, the group value is None.
#   3. Average the group values equally for the overall value (None if any group is None).
#   4. Add totals: groups, pages, reference items, predicted items and load failures.
# Returns: a dict with the totals, overall metrics and per-group metrics (by_group).
# -----------------------------------------------------------------------------
def aggregate(records):
    groups=defaultdict(list)
    for r in records:groups[r['group']].append(r)
    by_group={}
    for group,rows in groups.items():
        by_group[group]={k:sum(r['metrics'][k] for r in rows)/len(rows)
                        if all(r['metrics'][k] is not None for r in rows) else None for k in METRICS}
    overall={k:sum(g[k] for g in by_group.values())/len(by_group)
             if by_group and all(g[k] is not None for g in by_group.values()) else None for k in METRICS}
    return dict(groups=len(groups),pages=len(records),
        reference_items=sum(r['metrics']['reference_items'] for r in records),
        predicted_items=sum(r['metrics']['predicted_items'] for r in records),
        load_failures=sum(r['metrics']['load_failed'] for r in records),
        metrics=overall,by_group=by_group)


# -----------------------------------------------------------------------------
# read_dataset(root=ROOT)
# Summary: Loads manifest.csv and checks it against split_lock.json, so nobody can quietly
#   change which pages are DEV and which are TEST.
# How it works:
#   1. Compare the SHA-256 of manifest.csv with the hash stored in split_lock.json; stop if
#      they differ.
#   2. Read the rows; stop on a repeated file/page pair or a split other than dev/test.
#   3. Stop if any group appears in both splits (leakage).
#   4. Stop if the set of TEST-only groups differs from the locked list.
# Returns: (rows, lock) - the manifest rows and the lock file contents.
# -----------------------------------------------------------------------------
def read_dataset(root=ROOT):
    manifest=root/'manifest.csv'; lock=json.loads((root/'split_lock.json').read_text())
    if digest(manifest)!=lock['manifest_sha256']:
        raise ValueError('manifest.csv differs from split_lock.json; refusing evaluation.')
    with manifest.open(newline='') as f:rows=list(csv.DictReader(f))
    keys=set(); groups=defaultdict(set)
    for r in rows:
        key=(r['file'],int(r['page']))
        if key in keys:raise ValueError('Duplicate file/page in manifest')
        keys.add(key);groups[r['group']].add(r['split'])
        if r['split'] not in ('dev','test'):raise ValueError('Unknown split')
    if any(len(v)>1 for v in groups.values()):raise ValueError('Group leakage across splits')
    if sorted(g for g,v in groups.items() if v=={'test'}) != lock['test_groups']:
        raise ValueError('TEST group assignment differs from lock')
    return rows,lock


# -----------------------------------------------------------------------------
# select_split(rows, split, final)
# Summary: Picks the manifest rows for the requested split and enforces the TEST seal.
# How it works:
#   1. Asking for TEST without --final is an error.
#   2. Using --final with any split other than TEST is an error.
#   3. Keep only the rows whose split matches.
# Returns: the list of selected rows.
# -----------------------------------------------------------------------------
def select_split(rows, split, final):
    if split=='test' and not final:
        raise ValueError('TEST is locked. --final is required; no TEST inference or per-file details were produced.')
    if final and split!='test':raise ValueError('--final must use the TEST split')
    return [r for r in rows if r['split']==split]


# -----------------------------------------------------------------------------
# validate_label(row, label)
# Summary: Checks that one answer-key file is well formed and still belongs to the source
#   page it describes.
# How it works:
#   1. "verified" and "boxes_verified" must be real JSON booleans (boxes_verified may be
#      missing, which counts as False).
#   2. The label's source file and page must match the manifest row.
#   3. The SHA-256 of the photo in "Handwritten Dataset" must equal source_sha256, so the
#      photo has not changed since it was labelled.
#   4. Every item box must sit inside the image with positive width and height, and every
#      item must have raw, name, quantity and unit.
# Returns: nothing; raises ValueError on the first problem found.
# -----------------------------------------------------------------------------
def validate_label(row,label):
    if type(label.get('verified')) is not bool or type(label.get('boxes_verified',False)) is not bool:
        raise ValueError('Verification flags must be JSON booleans')
    if label.get('source')!=row['file'] or label.get('page')!=int(row['page']):
        raise ValueError('Ground-truth file/page does not match manifest')
    if digest(ROOT/'Handwritten Dataset'/row['file'])!=label['source_sha256']:
        raise ValueError('Source input changed since annotation')
    width,height=label['image_size']
    for item in label['items']:
        x0,y0,x1,y1=item['box']
        if not (0<=x0<x1<=width and 0<=y0<y1<=height):raise ValueError('Invalid annotation box')
        if any(k not in item for k in ('raw','name','quantity','unit')):raise ValueError('Incomplete label')


# -----------------------------------------------------------------------------
# Baseline
# Summary: Wraps the teammate's original reference_ocr.py so it can be scored the same way
#   as the new pipeline, without adding a parser or a new loader.
# How it works:
#   1. __init__ builds the reference HandwritingOCR with a fixed random seed.
#   2. predict runs the reference line finding and TrOCR reading on one file and converts
#      the boxes to the shared 0-1 format used for scoring.
# Returns: (as a class) an object with a predict(path, page, segmentation_only) method.
# -----------------------------------------------------------------------------
class Baseline:
    """Expose reference crops and raw readings without adding a parser/loader."""
    # -----------------------------------------------------------------------------
    # __init__()
    # Summary: Prepares the reference OCR for evaluation.
    # How it works:
    #   1. Import torch and the reference HandwritingOCR.
    #   2. Set the torch random seed to 0 for repeatable runs.
    #   3. Create the reference OCR object.
    # Returns: nothing.
    # -----------------------------------------------------------------------------
    def __init__(self):
        import torch
        from reference_ocr import HandwritingOCR
        torch.manual_seed(0)
        self.ocr=HandwritingOCR()

    # -----------------------------------------------------------------------------
    # predict(path, page=1, segmentation_only=False)
    # Summary: Runs the reference pipeline on one file and returns its line readings with boxes
    #   mapped back to the original page. "page" is accepted only to match Current.predict; the
    #   reference reader opens the file as a single image.
    # How it works:
    #   1. Read the image in greyscale, estimate its skew, and get the reference line boxes and
    #      line crops. If the file cannot be read (for example PDF/HEIC), return an empty result
    #      with the error message.
    #   2. Treat skew under 0.5 degrees as zero and build the inverse rotation that undoes the
    #      deskew.
    #   3. Unless segmentation_only, load TrOCR and fix decoding to greedy (no sampling, 1 beam).
    #   4. For each line, read the text with TrOCR (left blank in segmentation-only mode) and turn
    #      its log confidence into a 0-1 value.
    #   5. Rotate the box corners back to the original image and store them as 0-1 fractions
    #      (box_normalised).
    # Returns: a dict with items, error (None), device, deskew_angle and capabilities showing
    #   that no structured items or review flags are produced.
    # -----------------------------------------------------------------------------
    def predict(self, path, page=1, segmentation_only=False):
        import cv2
        import numpy as np
        from reference_ocr import read_grayscale, binarize, estimate_skew
        # Keep unsupported input failures visible; do not use review PNGs.
        try:
            original=read_grayscale(path)
            angle=estimate_skew(binarize(original))
            boxes=self.ocr.segment_text_lines(path)
            crops=self.ocr.prepare_line_images(path)
        except (ValueError,OSError) as error:
            return {'items':[],'error':str(error),'device':self.ocr.device}
        assert len(boxes)==len(crops)
        height,width=original.shape
        angle=angle if abs(angle)>=0.5 else 0.0
        inverse=cv2.invertAffineTransform(cv2.getRotationMatrix2D((width/2,height/2),angle,1.0))
        if not segmentation_only:self.ocr.load_trocr()
        # Explicit defaults from the reference generation configuration.
        if not segmentation_only:
            self.ocr.trocr_model.generation_config.do_sample=False
            self.ocr.trocr_model.generation_config.num_beams=1
        items=[]
        for (top,bottom,left,right),crop in zip(boxes,crops):
            raw,log_confidence=('',0.) if segmentation_only else self.ocr._read_with_trocr(crop)
            corners=np.array([[left,top,1],[right,top,1],[left,bottom,1],[right,bottom,1]]) @ inverse.T
            lo=np.clip(corners.min(axis=0)/[width,height],0,1)
            hi=np.clip(corners.max(axis=0)/[width,height],0,1)
            items.append({'raw':raw,'confidence':None if segmentation_only else math.exp(log_confidence),
                'box_deskewed_yxyx':[int(v) for v in (top,bottom,left,right)],
                'box_normalised':[float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])]})
        return {'items':items,'error':None,'device':self.ocr.device,'deskew_angle':angle,
                'capabilities':{'structured_items':False,'needs_review':False}}


# -----------------------------------------------------------------------------
# Current
# Summary: Wraps the new pipeline so it can be scored either as the new input handling alone
#   ("input" mode) or as the full input plus layout pipeline ("layout" mode).
# How it works:
#   1. __init__ stores the run settings and creates the new HandwritingOCR.
#   2. predict runs loading, orientation, line finding, TrOCR reading, side-by-side splitting,
#      strike-through checks and parsing for one page.
# Returns: (as a class) an object with a predict(path, page, segmentation_only) method.
# -----------------------------------------------------------------------------
class Current:
    """Evaluate new input handling alone or the full input/layout pipeline."""
    # -----------------------------------------------------------------------------
    # __init__(mode='layout', orientation='auto', snap=True, model_name=None,
    #          model_revision=None, num_beams=None, max_aspect=None)
    # Summary: Stores the run settings and builds the new HandwritingOCR.
    # How it works:
    #   1. Use recognition.NUM_BEAMS and recognition.MAX_ASPECT unless values were given.
    #   2. Create HandwritingOCR with automatic orientation on only when orientation is "auto",
    #      optionally with another model and its pinned revision.
    #   3. Remember mode, orientation and snap (lexicon name snapping) for predict.
    # Returns: nothing.
    # -----------------------------------------------------------------------------
    def __init__(self, mode='layout', orientation='auto', snap=True, model_name=None, model_revision=None,
                 num_beams=None, max_aspect=None):
        import recognition
        self.num_beams=recognition.NUM_BEAMS if num_beams is None else num_beams
        self.max_aspect=recognition.MAX_ASPECT if max_aspect is None else max_aspect
        from handwriting_ocr import HandwritingOCR
        self.ocr=HandwritingOCR(auto_orient=orientation=='auto',model_name=model_name,model_revision=model_revision)
        self.mode=mode
        self.orientation=orientation
        self.snap=snap

    # -----------------------------------------------------------------------------
    # predict(path, page=1, segmentation_only=False)
    # Summary: Runs the new pipeline on one page and returns items with boxes and readings, plus
    #   parsed name, quantity, unit and needs_review unless segmentation_only is set.
    # How it works:
    #   1. Open the page with load_page (loaders.py); on failure return an empty result with
    #      the error message.
    #   2. Convert to greyscale and choose the rotation: none, "auto" (self.ocr.orientation_for)
    #      or "geometry" (choose_orientation).
    #   3. In "layout" mode, run layout.analyse; with auto orientation also check the column
    #      split with resolve_field_gutter using quick TrOCR probe reads. In "input" mode,
    #      rotate, deskew, remove ruled lines and find lines with the reference helpers instead,
    #      then wrap the result in a single-column Analysis object.
    #   4. Cut the line crops. If segmentation_only or no boxes were found, use empty readings;
    #      otherwise load TrOCR and read every crop with read_lines.
    #   5. When there are readings, pass them to split_fused_lines, which splits boxes holding
    #      two side-by-side items and re-reads the new pieces.
    #   6. For each line, check for strike-through (skipped in segmentation-only mode) and record
    #      raw text, confidences, boxes and split_from if present.
    #   7. Unless segmentation_only, run parser.structure on each item (with or without name
    #      snapping) to add name, quantity, unit and needs_review.
    # Returns: a dict with items, error (None), device, rotation, orientation details, deskew
    #   angle, columns, source and processing sizes, and capabilities.
    # -----------------------------------------------------------------------------
    def predict(self, path, page=1, segmentation_only=False):
        import cv2
        import numpy as np
        from loaders import load_page
        from layout import analyse, choose_orientation, Analysis, rotation_matrix, resolve_field_gutter
        from reference_ocr import binarize, find_rules, find_lines, estimate_skew
        try:
            loaded=load_page(path,page)
        except (ValueError,OSError) as error:
            return {'items':[],'error':str(error),'device':self.ocr.device}
        gray=cv2.cvtColor(loaded.rgb,cv2.COLOR_RGB2GRAY)
        if self.orientation=='none':rotation=0;orientation={'method':'disabled','needs_review':False}
        else:
            if self.orientation=='auto':rotation,orientation=self.ocr.orientation_for(gray)
            else:rotation,orientation=choose_orientation(gray)
        if self.mode=='layout':
            analysis=analyse(gray,rotation)
            if self.orientation=='auto':
                analysis,column_meta=resolve_field_gutter(gray,analysis,lambda c:self.ocr._read_probe(c)[0])
                orientation['column_validation']=column_meta
        else:
            rotated=np.ascontiguousarray(np.rot90(gray,rotation//90))
            binary=binarize(rotated);angle=estimate_skew(binary)
            if abs(angle)<.5:angle=0.
            h,w=rotated.shape
            matrix=cv2.getRotationMatrix2D((w/2,h/2),angle,1.)
            rotated=cv2.warpAffine(rotated,matrix,(w,h),borderValue=255)
            binary=binarize(rotated);rules=find_rules(binary);ink=cv2.subtract(binary,rules)
            clean=cv2.inpaint(rotated,rules,3,cv2.INPAINT_TELEA) if rules.any() else rotated
            found,owner=find_lines(ink)
            boxes=[(int(left),int(top),int(right),int(bottom)) for _,(top,bottom,left,right) in found]
            matrix3=np.eye(3);matrix3[:2]=matrix
            transform=matrix3@rotation_matrix(gray.shape[1],gray.shape[0],rotation//90)
            analysis=Analysis(rotated,clean,ink,boxes,[(0,w)],np.linalg.inv(transform),(gray.shape[1],gray.shape[0]),rotation,angle,0.)
        from recognition import read_lines, detect_strikethrough
        crops=analysis.crops()
        items=[]
        if segmentation_only or not analysis.boxes:
            readings=[{'raw':'','confidence':None,'min_confidence':None} for _ in crops]
        else:
            self.ocr.load_trocr()
            readings=read_lines(self.ocr.trocr_model,self.ocr.processor,self.ocr.device,crops,
                max_aspect=self.max_aspect,num_beams=self.num_beams)
        if segmentation_only or not analysis.boxes:
            lines=[(box,crop,reading,n) for n,(box,crop,reading) in enumerate(zip(analysis.boxes,crops,readings))]
        else:
            from line_split import split_fused_lines
            lines=split_fused_lines(analysis,crops,readings,lambda more:read_lines(self.ocr.trocr_model,
                self.ocr.processor,self.ocr.device,more,max_aspect=self.max_aspect,num_beams=self.num_beams))
        for box,_,reading,_ in lines:
            x0,y0,x1,y1=box
            struck=False if segmentation_only else detect_strikethrough(analysis.gray[y0:y1,x0:x1],analysis.char_height)
            items.append({'raw':reading['raw'],'confidence':reading.get('confidence'),
                'min_confidence':reading.get('min_confidence'),'struck':struck,
                'box_processed_xyxy':[int(v) for v in box],'box_normalised':analysis.normalised_box(box),
                **({'split_from':reading['split_from']} if 'split_from' in reading else {})})
        structured=not segmentation_only
        if structured:
            from parser import structure
            for item in items:
                parsed=structure(item,snap=self.snap)
                item.update({'name':parsed['name'],'quantity':parsed['quantity'],
                    'unit':parsed['unit'],'needs_review':parsed['needs_review']})
        return {'items':items,'error':None,'device':self.ocr.device,'rotation_ccw':rotation,
            'orientation':orientation,'deskew_angle':analysis.skew,'columns':analysis.columns,
            'source_size':list(loaded.source_size),'processing_size':list(loaded.size),
            'capabilities':{'structured_items':structured,'needs_review':structured}}


# -----------------------------------------------------------------------------
# main(argv=None)
# Summary: Command-line entry point. Checks the request, runs the chosen pipeline on every
#   page of the split, scores each page and saves a traceable result file.
# How it works:
#   1. Argument checks: parse the options; --model-name and --model-revision must be given
#      together; the split defaults to test with --final, otherwise dev.
#   2. Load and check the data: read_dataset (hash lock), select_split (TEST seal), then load
#      each ground-truth label and run validate_label on it.
#   3. Label rules: --final cannot use --segmentation-only; unverified labels or boxes are
#      refused for --final, and for DEV unless --allow-unverified is given.
#   4. Output path: defaults to results/final.json or results/<pipeline>_dev.json; it must
#      stay inside the project and must not exist yet (no overwriting). Any error so far
#      ends the run through parser.error.
#   5. TEST lock: for --final, create results/FINAL_STARTED.json only if it does not already
#      exist; if it does, stop. The marker is never removed, so TEST runs only once.
#   6. Set up: force Hugging Face offline mode, apply the layout/line_split switches from
#      the flags, set the random, numpy and torch seeds to 0, and build Baseline or Current.
#   7. Fingerprint the code: hash the listed source files, copy them into
#      results/code_snapshots/<first 12 characters of the combined hash>/ (existing copies
#      are kept), and start the result with split, provisional flag, hashes, config,
#      environment and metric notes.
#   8. Run each page: predict, score_page, blank out text and item metrics in
#      segmentation-only mode, add the page record (with label hash and full prediction),
#      and rewrite a .tmp file after every page so partial progress is kept.
#   9. Aggregate: overall group-weighted metrics, a breakdown per capture type, and an extra
#      "rotated" breakdown for pages marked as rotated.
#   10. Save and archive: add completed_at, write the .tmp file and rename it to the final
#       path, copy it to an archive file named with a timestamp and the code hash, then
#       print the summary.
# Returns: 0 on success.
# -----------------------------------------------------------------------------
def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['dev','test'])
    parser.add_argument('--final',action='store_true')
    parser.add_argument('--allow-unverified',action='store_true',help='DEV only; clearly label results provisional')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--pipeline',choices=['baseline','input','layout'],default='layout')
    parser.add_argument('--orientation',choices=['auto','geometry','none'],default='auto')
    parser.add_argument('--segmentation-only',action='store_true')
    parser.add_argument('--no-name-snap',action='store_true',help='skip lexicon name snapping, to measure its effect')
    parser.add_argument('--model-name',help='benchmark another TrOCR checkpoint (needs --model-revision)')
    parser.add_argument('--model-revision',help='pinned commit hash for --model-name')
    parser.add_argument('--num-beams',type=int,help='decoding beams (default: recognition.NUM_BEAMS)')
    parser.add_argument('--centre-owner',action='store_true',help='layout: assign ink blobs by centre point (old behaviour)')
    parser.add_argument('--no-row-clip',action='store_true',help='layout: let boxes follow every stroke (old behaviour)')
    parser.add_argument('--no-neighbour-mask',action='store_true',help='layout: do not paint other rows out of crops (old behaviour)')
    parser.add_argument('--no-fused-split',action='store_true',help='do not split lines holding two side-by-side items')
    parser.add_argument('--max-aspect',type=float,help='wide-crop split ratio, 0 disables (default: recognition.MAX_ASPECT)')
    args=parser.parse_args(argv)
    if bool(args.model_name)!=bool(args.model_revision):
        parser.error('--model-name and --model-revision must be given together (pin the revision)')
    split=args.split or ('test' if args.final else 'dev')
    try:
        rows,lock=read_dataset()
        selected=select_split(rows,split,args.final)
        labels=[]
        for row in selected:
            label=json.loads((ROOT/row['ground_truth']).read_text());validate_label(row,label);labels.append(label)
        unverified=any(not l['verified'] or not l.get('boxes_verified',False) for l in labels)
        if args.final and args.segmentation_only:raise ValueError('Final evaluation must include recognition')
        if unverified and (args.final or not args.allow_unverified):
            raise ValueError('Labels/boxes are unverified. DEV needs --allow-unverified; final evaluation requires verified labels and boxes.')
        out=args.out or ROOT/'results'/('final.json' if args.final else args.pipeline+'_dev.json')
        out=out.resolve()
        if not out.is_relative_to(ROOT):raise ValueError('Result path must remain inside project')
        if out.exists():raise ValueError('Refusing to overwrite an evaluation. Choose a new --out path.')
    except (ValueError,OSError,KeyError) as error:
        parser.error(str(error))
    if args.final:
        # This marker is never reset automatically, even if inference fails.
        marker=ROOT/'results'/'FINAL_STARTED.json'
        marker.parent.mkdir(exist_ok=True)
        try:
            with marker.open('x') as f:json.dump({'started_at':datetime.now(timezone.utc).isoformat(),'manifest_sha256':lock['manifest_sha256']},f)
        except FileExistsError:parser.error('A final run has already started; TEST will not run again.')
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    import layout
    if args.centre_owner:layout.ASSIGN_BY_BODY=False
    if args.no_row_clip:layout.CLIP_ROWS=False
    if args.no_neighbour_mask:layout.MASK_NEIGHBOURS=False
    import line_split
    if args.no_fused_split:line_split.SPLIT_FUSED=False
    random.seed(0)
    import numpy as np
    np.random.seed(0)
    import torch
    torch.manual_seed(0)
    baseline=Baseline() if args.pipeline=='baseline' else Current(args.pipeline,args.orientation,snap=not args.no_name_snap,
        model_name=args.model_name,model_revision=args.model_revision,
        num_beams=args.num_beams,max_aspect=args.max_aspect)
    source_names=['eval.py','handwriting_ocr.py','project_environment.py','ocr_config.json','requirements.lock.txt','reference_ocr.py','loaders.py','layout.py',
        'recognition.py','parser.py','grocery_lexicon.py','line_split.py']
    hashes={name:digest(ROOT/name) for name in source_names}
    snapshot=ROOT/'results'/'code_snapshots'/hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:12]
    snapshot.mkdir(parents=True,exist_ok=True)
    for name in source_names:
        if not (snapshot/name).exists():(snapshot/name).write_bytes((ROOT/name).read_bytes())
    result={'schema_version':1,'split':split,'provisional':unverified,'started_at':datetime.now(timezone.utc).isoformat(),
        'manifest_sha256':lock['manifest_sha256'],'source_hashes':hashes,
        'code_hash':hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
        'pipeline':args.pipeline,'segmentation_only':args.segmentation_only,
        'config':dict(json.loads((ROOT/'ocr_config.json').read_text()),pipeline=args.pipeline,orientation=args.orientation if args.pipeline!='baseline' else 'reference_skew_only',pdf_dpi=220 if args.pipeline!='baseline' else None,max_side=1600 if args.pipeline!='baseline' else None,seed=0,num_beams=1 if args.pipeline=='baseline' else baseline.num_beams,do_sample=False,max_new_tokens=128 if args.pipeline=='baseline' else __import__('recognition').MAX_NEW_TOKENS,
            max_aspect=None if args.pipeline=='baseline' else baseline.max_aspect,
            batch_size=None if args.pipeline=='baseline' else __import__('recognition').BATCH_SIZE,
            segmentation_iou=0.5,name_snap=not args.no_name_snap,
            assign_by_body=__import__('layout').ASSIGN_BY_BODY,clip_rows=__import__('layout').CLIP_ROWS,mask_neighbours=__import__('layout').MASK_NEIGHBOURS,
            split_fused=line_split.SPLIT_FUSED,fused_gap=line_split.GAP,fused_min_side=line_split.MIN_SIDE,
            **({'model_name':args.model_name,'model_revision':args.model_revision} if args.model_name else {})),
        'environment':{'torch_threads':__import__('torch').get_num_threads(),'python':sys.version,'platform':platform.platform(),'prefix':sys.prefix},
        'metric_notes':[
            'PROVISIONAL: visually drafted labels and approximate boxes require human verification.' if unverified else 'Verified reference labels.',
            'Mean of page rates within each group, then equal mean across groups; capture breakdown uses the same rule.',
            'CER/WER use all active raw item text, case-folded with whitespace collapsed and leading enumeration removed. ? is a literal provisional reference character; unreadable fields can distort these draft text scores.',
            'Structured accuracy counts geometrically matched exact normalised name/quantity/unit triples. Uncertain labels excluded from that denominator.',
            'Reference baseline has no structured output: item accuracy is zero delivered triples, not parser or recogniser accuracy. Missing review flags give null metrics, not invented flags.',
            'Absent written quantities/units stay null; no implicit piece count is invented.',
            'Baseline PDF/HEIC load failures count as empty predictions, including every page.',
            'Segmentation matches use maximum one-to-one IoU >= 0.5 in the original preview coordinate frame; crossed-out entries are not targets.',
        ],'pages':[]}
    out.parent.mkdir(parents=True,exist_ok=True)
    partial=out.with_suffix('.tmp')
    for row,label in zip(selected,labels):
        print(f"Evaluating {row['file']} page {row['page']}",flush=True)
        prediction=baseline.predict(ROOT/'Handwritten Dataset'/row['file'],int(row['page']),args.segmentation_only)
        metrics=score_page(label,prediction)
        if args.segmentation_only:
            for key in ('cer','wer','character_errors','word_errors','item_accuracy','correct_structured_items','needs_review_rate','unflagged_item_accuracy'):
                metrics[key]=None
        result['pages'].append(dict(row,ground_truth_sha256=digest(ROOT/row['ground_truth']),metrics=metrics,prediction=prediction))
        partial.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    result['overall']=aggregate(result['pages'])
    result['by_capture']={capture:aggregate([r for r in result['pages'] if r['capture']==capture]) for capture in sorted({r['capture'] for r in result['pages']})}
    rotated=[r for r in result['pages'] if r['rotated']=='true']
    if rotated:result['by_capture']['rotated']=aggregate(rotated)
    result['completed_at']=datetime.now(timezone.utc).isoformat()
    partial.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n');partial.replace(out)
    archive=out.parent/(out.stem+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+result['code_hash'][:12]+'.json')
    archive.write_bytes(out.read_bytes())
    print('PROVISIONAL' if unverified else 'VERIFIED')
    for capture,data in result['by_capture'].items():print(capture,json.dumps(data['metrics']))
    print('ALL',json.dumps(result['overall']['metrics']))
    print('Saved',out)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
