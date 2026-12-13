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


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalise(text):
    """Case/space normalisation only; no lexicon or semantic correction."""
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.sub(r'^\s*\d+[.)]\s+', '', text)
    return ' '.join(text.split())


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection/union if union > 0 else 0.0


def match_boxes(truth, predicted, threshold=0.5):
    """Maximum-cardinality one-to-one matching, prioritising larger IoU."""
    edges = {i: sorted([j for j,b in enumerate(predicted) if iou(a,b)>=threshold],
                      key=lambda j:iou(a,predicted[j]), reverse=True) for i,a in enumerate(truth)}
    assigned = {}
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


def item_equal(reference, prediction):
    if reference.get('uncertain') or any(k not in prediction for k in ('name','quantity','unit')):
        return False
    if normalise(reference['name']) != normalise(prediction['name'] or ''):
        return False
    a,b=reference['quantity'],prediction['quantity']
    quantity_equal = (a is None and b is None) or (
        isinstance(a,(int,float)) and isinstance(b,(int,float)) and math.isclose(a,b,abs_tol=1e-8))
    return quantity_equal and reference['unit']==prediction['unit']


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


def select_split(rows, split, final):
    if split=='test' and not final:
        raise ValueError('TEST is locked. --final is required; no TEST inference or per-file details were produced.')
    if final and split!='test':raise ValueError('--final must use the TEST split')
    return [r for r in rows if r['split']==split]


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


class Baseline:
    """Expose reference crops and raw readings without adding a parser/loader."""
    def __init__(self):
        import torch
        from reference_ocr import HandwritingOCR
        torch.manual_seed(0)
        self.ocr=HandwritingOCR()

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


class Current:
    """Evaluate new input handling alone or the full input/layout pipeline."""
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
