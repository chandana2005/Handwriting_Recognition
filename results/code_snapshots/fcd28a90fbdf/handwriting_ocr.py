"""Handwritten shopping-list OCR with page loading and column-aware layout.

The unchanged Phase 0 implementation and optional maths helpers are preserved in
reference_ocr.py. Each page returns structured items (name, quantity, unit) as in
section 5 of the project brief; the raw reading is always kept.
"""
import math
import hashlib
import json
import os
from pathlib import Path
from collections import OrderedDict
from project_environment import configure_environment
configure_environment()
import cv2
import numpy as np
import torch
from PIL import Image
from reference_ocr import (
    HandwritingOCR as ReferenceOCR, tidy_spacing, choose_reading,
    mean_confidence, binarize, estimate_skew, straighten, find_rules, find_lines,
)
from loaders import load_page, iter_pages
from layout import analyse, choose_orientation, resolve_field_gutter
from recognition import read_lines, detect_strikethrough
from parser import structure
from line_split import split_fused_lines


def read_grayscale(image_path, page=1):
    """Read one EXIF-corrected, size-limited image/PDF page as grayscale."""
    return cv2.cvtColor(load_page(image_path,page).rgb,cv2.COLOR_RGB2GRAY)


class HandwritingOCR(ReferenceOCR):
    def __init__(self, *, auto_orient=True, model_name=None, model_revision=None):
        super().__init__()
        self.auto_orient=auto_orient
        # Optional override so trocr-large can be benchmarked without editing
        # ocr_config.json. None keeps the model pinned there (trocr-large since
        # 13 December 2026; see MODEL_COMPARISON_REPORT.md).
        self.model_name=model_name
        self.model_revision=model_revision
        self._page_cache=OrderedDict()

    def load_trocr(self):
        if self.processor is None and self.model_name is not None:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            self.processor=TrOCRProcessor.from_pretrained(self.model_name,revision=self.model_revision)
            self.trocr_model=VisionEncoderDecoderModel.from_pretrained(
                self.model_name,revision=self.model_revision).to(self.device)
            self.trocr_model.eval()
        else:
            super().load_trocr()
        self.trocr_model.generation_config.num_beams=1
        self.trocr_model.generation_config.do_sample=False
        return True

    def _read_probe(self, crop):
        self.load_trocr()
        values=self.processor(images=Image.fromarray(crop).convert('RGB'),return_tensors='pt').pixel_values.to(self.device)
        with torch.no_grad():
            output=self.trocr_model.generate(values,max_new_tokens=32,num_beams=1,do_sample=False,
                output_scores=True,return_dict_in_generate=True)
        raw=self.processor.batch_decode(output.sequences,skip_special_tokens=True)[0].strip()
        return raw,mean_confidence(output.scores,output.sequences[0,1:])

    def _orientation_score(self, crop):
        raw,score=self._read_probe(crop)
        # Near-empty/noisy readings should not win merely through a confident EOS.
        if sum(c.isalpha() for c in raw)<3:score-=1.
        return score

    def orientation_for(self, gray):
        # Cache only model-derived orientation, keyed by pixels and executable
        # configuration. A code/model/resolution change invalidates the entry.
        root=Path(__file__).resolve().parent
        digest=hashlib.sha256(gray.tobytes()+str(gray.shape).encode()+self.device.encode())
        import layout
        digest.update(f'body={layout.ASSIGN_BY_BODY},{layout.BODY_HALF},clip={layout.CLIP_ROWS},mask={layout.MASK_NEIGHBOURS},'
                      f'reach={layout.ROW_REACH_UP},{layout.ROW_REACH_DOWN}'.encode())
        if self.model_name is not None:
            # A different recogniser can decide orientation differently.
            digest.update(f'{self.model_name}@{self.model_revision}'.encode())
        for name in ('handwriting_ocr.py','layout.py','ocr_config.json'):
            digest.update((root/name).read_bytes())
        cache=root/'.venv/cache/orientation'/f'{digest.hexdigest()}.json'
        if cache.exists():
            saved=json.loads(cache.read_text())
            return saved['rotation'],saved['metadata']
        rotation,metadata=choose_orientation(gray,self._orientation_score)
        cache.parent.mkdir(parents=True,exist_ok=True)
        temporary=cache.with_suffix('.tmp')
        temporary.write_text(json.dumps({'rotation':rotation,'metadata':metadata}))
        temporary.replace(cache)
        return rotation,metadata

    def _analyse_loaded(self, loaded):
        gray=cv2.cvtColor(loaded.rgb,cv2.COLOR_RGB2GRAY)
        if self.auto_orient:
            rotation,orientation=self.orientation_for(gray)
        else:
            rotation=0;orientation={'method':'disabled','needs_review':False,'scores':{}}
        analysis=analyse(gray,rotation)
        if self.auto_orient:
            analysis,column_meta=resolve_field_gutter(gray,analysis,lambda c:self._read_probe(c)[0])
            orientation['column_validation']=column_meta
        return analysis,loaded,orientation

    def analyse_page(self, image_path, page=1):
        path=Path(image_path).resolve();stat=path.stat()
        key=(str(path),stat.st_mtime_ns,stat.st_size,page,self.auto_orient)
        if key not in self._page_cache:
            self._page_cache[key]=self._analyse_loaded(load_page(path,page))
            if len(self._page_cache)>4:self._page_cache.popitem(last=False)
        self._page_cache.move_to_end(key)
        return self._page_cache[key]

    def segment_text_lines(self, image_path, page=1):
        """Boxes (top,bottom,left,right) in the rotated/deskewed processing image.

        Use analyse_page().normalised_box for the EXIF-corrected source frame.
        """
        analysis,_,_=self.analyse_page(image_path,page)
        return [(y0,y1,x0,x1) for x0,y0,x1,y1 in analysis.boxes]

    def prepare_line_images(self, image_path, page=1):
        analysis,_,_=self.analyse_page(image_path,page)
        return analysis.crops()

    def recognize_pages(self, image_path, document_type='text'):
        """Return one result per page; PDF pages are never silently dropped."""
        if document_type not in ('text','math'):
            raise ValueError("document_type must be 'text' or 'math'")
        results=[]
        for loaded in iter_pages(image_path):
            analysis,loaded,orientation=self._analyse_loaded(loaded)
            lines=[]
            w,h=loaded.source_size
            if analysis.boxes:
                self.load_trocr()
                if document_type=='math':self.load_texteller()
            crops=analysis.crops()
            if document_type=='text':
                readings=read_lines(self.trocr_model,self.processor,self.device,crops) if crops else []
            else:
                readings=[]
                for crop in crops:
                    raw,log_confidence=self._read_with_trocr(crop)
                    latex,latex_confidence=self._read_with_texteller(crop)
                    text=choose_reading(latex,latex_confidence,raw,log_confidence)
                    readings.append({'raw':raw,'text':text,
                        'confidence':math.exp(log_confidence),'min_confidence':math.exp(log_confidence)})
            pairs=list(zip(analysis.boxes,readings))
            if document_type=='text' and readings:
                # A line holding two side-by-side items becomes two items.
                pairs=[(box,reading) for box,_,reading,_ in split_fused_lines(analysis,crops,readings,
                    lambda more:read_lines(self.trocr_model,self.processor,self.device,more))]
            for box,reading in pairs:
                x0,y0,x1,y1=box
                struck=detect_strikethrough(analysis.gray[y0:y1,x0:x1],analysis.char_height)
                normalised=analysis.normalised_box(box)
                line={'raw':reading['raw'],'text':reading['text'],
                    'confidence':reading['confidence'],'min_confidence':reading['min_confidence'],
                    'struck':struck,
                    'box':[round(normalised[0]*w),round(normalised[1]*h),round(normalised[2]*w),round(normalised[3]*h)],
                    'box_normalised':normalised}
                if 'split_from' in reading:line['split_from']=reading['split_from']
                if document_type=='text':
                    item=structure(line)
                    line.update({'name':item['name'],'quantity':item['quantity'],
                        'unit':item['unit'],'needs_review':item['needs_review']})
                else:
                    line['needs_review']=bool(struck)
                lines.append(line)
            results.append({'source':Path(image_path).name,'image':Path(image_path).name,'page':loaded.page,
                'document_type':document_type,'transcript':'\n'.join(line['text'] for line in lines),
                'items':lines,'device':self.device,'source_size':list(loaded.source_size),
                'coordinate_frame':'EXIF-corrected image or PDF page rendered at 220 dpi',
                'rotation_ccw':analysis.rotation,'deskew_degrees':analysis.skew,'orientation':orientation})
        return results

    def recognize(self, image_path, document_type='text'):
        results=self.recognize_pages(image_path,document_type)
        if len(results)==1:return results[0]
        return {'source':Path(image_path).name,'image':Path(image_path).name,'document_type':document_type,
                'pages':results,'transcript':'\n\n'.join(r['transcript'] for r in results),'device':self.device}

    def recognize_text(self, image_path):
        return self.recognize(image_path,'text')['transcript']

    def recognize_math(self, image_path):
        return self.recognize(image_path,'math')['transcript']
