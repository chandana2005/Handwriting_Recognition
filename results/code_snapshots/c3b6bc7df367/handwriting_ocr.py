"""Handwritten shopping-list OCR with page loading and column-aware layout.

The unchanged Phase 0 implementation and optional maths helpers are preserved in
reference_ocr.py. Structured item parsing is a later phase.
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


def read_grayscale(image_path, page=1):
    """Read one EXIF-corrected, size-limited image/PDF page as grayscale."""
    return cv2.cvtColor(load_page(image_path,page).rgb,cv2.COLOR_RGB2GRAY)


class HandwritingOCR(ReferenceOCR):
    def __init__(self, *, auto_orient=True):
        super().__init__()
        self.auto_orient=auto_orient
        self._page_cache=OrderedDict()

    def load_trocr(self):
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
            if analysis.boxes:
                self.load_trocr()
                if document_type=='math':self.load_texteller()
            for box,crop in zip(analysis.boxes,analysis.crops()):
                raw,log_confidence=self._read_with_trocr(crop)
                text=tidy_spacing(raw)
                if document_type=='math':
                    latex,latex_confidence=self._read_with_texteller(crop)
                    text=choose_reading(latex,latex_confidence,raw,log_confidence)
                normalised=analysis.normalised_box(box)
                w,h=loaded.source_size
                lines.append({'raw':raw,'text':text,'confidence':math.exp(log_confidence),
                    'box':[round(normalised[0]*w),round(normalised[1]*h),round(normalised[2]*w),round(normalised[3]*h)],
                    'box_normalised':normalised})
            results.append({'source':Path(image_path).name,'image':Path(image_path).name,'page':loaded.page,
                'document_type':document_type,'transcript':'\n'.join(line['text'] for line in lines),
                'lines':lines,'device':self.device,'source_size':list(loaded.source_size),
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
