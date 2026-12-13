# =============================================================================
# FILE: tests/test_evaluation.py
# PURPOSE: Protects the scoring script (eval.py): how a page is scored against its answer key,
#          how pages are averaged, and the guards that keep the sealed TEST split and its labels honest.
# HOW TO RUN: .venv/bin/python -m pytest -q tests/test_evaluation.py   (Windows: .venv\Scripts\python.exe -m pytest -q tests/test_evaluation.py)
# MAIN PARTS: sample_label / sample_prediction helpers (one perfect "Milk - 2 l" item); tests for page
#             scores, box matching, group averaging, item comparison, the TEST lock, the dataset manifest
#             and labels, the reference baseline output, and the --final safety checks.
# =============================================================================
import copy
import json
from pathlib import Path
import pytest
from eval import (ROOT, aggregate, item_equal, match_boxes, normalise,
                  read_dataset, score_page, select_split, validate_label)


# -----------------------------------------------------------------------------
# sample_label
# Summary: A tiny answer key for a 100 x 100 page holding one item, "Milk - 2 l", with its box
#          in pixels, not marked uncertain and not crossed out.
# Returns: A label dict in the same shape as the ground-truth JSON files.
# -----------------------------------------------------------------------------
def sample_label():
    return {'image_size':[100,100], 'items':[
        {'raw':'Milk - 2 l','name':'milk','quantity':2,'unit':'l',
         'box':[10,10,90,30],'uncertain':False,'excluded':False}]}


# -----------------------------------------------------------------------------
# sample_prediction
# Summary: A prediction that matches sample_label exactly: same text, name, quantity and unit,
#          the same box in 0-1 page units, needs_review False and no load error.
# Returns: A prediction dict in the shape the pipeline produces for one page.
# -----------------------------------------------------------------------------
def sample_prediction():
    return {'error':None,'items':[{'raw':'Milk - 2 l','name':'milk','quantity':2,
        'unit':'l','box_normalised':[.1,.1,.9,.3],'needs_review':False}]}


# -----------------------------------------------------------------------------
# test_perfect_and_missing_predictions
# Checks: A perfect prediction gets the best possible scores, and a page that failed to load
#         gets the worst scores instead of being quietly skipped.
# How: Score the matching sample (CER/WER 0; recall, precision, item accuracy 1), then score a
#      failed load with no items (CER/WER 1, recall/precision/accuracy 0, load_failed True,
#      needs_review_rate None).
# -----------------------------------------------------------------------------
def test_perfect_and_missing_predictions():
    label=sample_label(); prediction=sample_prediction()
    score=score_page(label,prediction)
    assert score['cer']==score['wer']==0
    assert score['segmentation_recall']==score['segmentation_precision']==1
    assert score['item_accuracy']==score['unflagged_item_accuracy']==1
    failure=score_page(label,{'error':'Unsupported input','items':[]})
    assert failure['cer']==failure['wer']==1
    assert failure['segmentation_recall']==failure['segmentation_precision']==0
    assert failure['item_accuracy']==0
    assert failure['load_failed']
    assert failure['needs_review_rate'] is None


# -----------------------------------------------------------------------------
# test_reference_baseline_does_not_invent_structure_or_flags
# Checks: A prediction that has only raw text (like the plain reference OCR) is not given
#         credit for name/quantity/unit it never produced, and its missing review flag is not
#         treated as "needs_review = False".
# How: Remove name, quantity, unit and needs_review from the sample; assert CER is still 0,
#      item accuracy is 0, and both review metrics are None.
# -----------------------------------------------------------------------------
def test_reference_baseline_does_not_invent_structure_or_flags():
    prediction=sample_prediction()
    for key in ('name','quantity','unit','needs_review'):prediction['items'][0].pop(key)
    score=score_page(sample_label(),prediction)
    assert score['cer']==0
    assert score['item_accuracy']==0
    assert score['needs_review_rate'] is None
    assert score['unflagged_item_accuracy'] is None


# -----------------------------------------------------------------------------
# test_one_to_one_and_maximum_matching
# Checks: Box matching pairs each answer box with at most one predicted box, and finds the
#         largest possible set of pairs rather than a greedy first choice.
# How: Two identical answer boxes and one prediction give one match; a crossing case with two
#      answers and two predictions must give two matches at IoU 0.5.
# -----------------------------------------------------------------------------
def test_one_to_one_and_maximum_matching():
    assert len(match_boxes([[0,0,1,1]]*2,[[0,0,1,1]]))==1
    # First reference overlaps both predictions; second only the first.
    truth=[[0,0,1,1],[0,0,.6,1]]
    predictions=[[0,0,.7,1],[.3,0,1,1]]
    assert len(match_boxes(truth,predictions,.5))==2


# -----------------------------------------------------------------------------
# test_group_means_do_not_weight_duplicate_files
# Checks: The overall score is the average of group averages, so five copies of the same
#         list cannot outweigh one independent list.
# How: Five perfect pages in one group plus one failed page in another; aggregate() must
#      report CER and item accuracy of exactly 0.5.
# -----------------------------------------------------------------------------
def test_group_means_do_not_weight_duplicate_files():
    good=score_page(sample_label(),sample_prediction())
    bad=score_page(sample_label(),{'error':'load failure','items':[]})
    records=[{'group':'duplicated','metrics':good} for _ in range(5)]
    records.append({'group':'independent','metrics':bad})
    assert aggregate(records)['metrics']['cer']==.5
    assert aggregate(records)['metrics']['item_accuracy']==.5


# -----------------------------------------------------------------------------
# test_incorrect_quantity_and_extra_unflagged_item
# Checks: A wrong quantity makes the item wrong, and an extra item that was not flagged for
#         review lowers the "unflagged item accuracy" score.
# How: Change quantity to 3 and expect item accuracy 0; then add a copy of the item lower on
#      the page and expect unflagged item accuracy 0.5.
# -----------------------------------------------------------------------------
def test_incorrect_quantity_and_extra_unflagged_item():
    prediction=sample_prediction();prediction['items'][0]['quantity']=3
    assert score_page(sample_label(),prediction)['item_accuracy']==0
    prediction=sample_prediction();extra=copy.deepcopy(prediction['items'][0])
    extra['box_normalised']=[.1,.6,.9,.8];prediction['items'].append(extra)
    assert score_page(sample_label(),prediction)['unflagged_item_accuracy']==.5


# -----------------------------------------------------------------------------
# test_unknown_labels_and_crossouts
# Checks: Answer-key items marked uncertain are left out of item accuracy, and crossed-out
#         (excluded) items are not counted as items the pipeline should have found.
# How: Mark the item uncertain and expect item accuracy None; mark it excluded, score an empty
#      prediction, and expect 0 reference items and CER 0.
# -----------------------------------------------------------------------------
def test_unknown_labels_and_crossouts():
    label=sample_label();label['items'][0]['uncertain']=True
    assert score_page(label,sample_prediction())['item_accuracy'] is None
    label['items'][0]['excluded']=True
    score=score_page(label,{'items':[],'error':None})
    assert score['reference_items']==0
    assert score['cer']==0


# -----------------------------------------------------------------------------
# test_missing_quantity_is_not_assumed_to_be_one
# Checks: An answer item with no quantity does not match a prediction of "2 l" (no guessing a
#         default of 1), and normalise() only cleans case, spaces and list numbering.
# How: Set reference quantity/unit to None and assert item_equal is False; assert normalise
#      drops the "1." numbering but keeps the decimal in "1.5 kg rice".
# -----------------------------------------------------------------------------
def test_missing_quantity_is_not_assumed_to_be_one():
    reference=sample_label()['items'][0]
    reference.update(quantity=None,unit=None)
    assert not item_equal(reference,sample_prediction()['items'][0])
    assert normalise(' 1. MiLK  - 2 L ')=='milk - 2 l'
    assert normalise('1.5 kg rice')=='1.5 kg rice'


# -----------------------------------------------------------------------------
# test_test_split_requires_final_before_inference
# Checks: The sealed TEST split cannot be selected without --final, and --final cannot be
#         used with any other split.
# How: select_split raises "TEST is locked" for test without final, "must use" for dev with
#      final, and returns only the dev rows for dev without final.
# -----------------------------------------------------------------------------
def test_test_split_requires_final_before_inference():
    rows=[{'split':'dev'},{'split':'test'}]
    with pytest.raises(ValueError,match='TEST is locked'):select_split(rows,'test',False)
    with pytest.raises(ValueError,match='must use'):select_split(rows,'dev',True)
    assert select_split(rows,'dev',False)==[{'split':'dev'}]


# -----------------------------------------------------------------------------
# test_manifest_integrity_and_all_label_schemas
# Checks: The real dataset manifest has the expected 22 pages in 12 groups, every answer file
#         passes validation, and a changed manifest is refused.
# How: read_dataset() on the project, validate_label on every row, then copy the manifest
#      with one extra newline into a temp folder and expect a "differs" error.
# -----------------------------------------------------------------------------
def test_manifest_integrity_and_all_label_schemas(tmp_path):
    rows,lock=read_dataset()
    assert len(rows)==22
    assert len({r['group'] for r in rows})==12
    for row in rows:validate_label(row,json.loads((ROOT/row['ground_truth']).read_text()))
    (tmp_path/'manifest.csv').write_bytes((ROOT/'manifest.csv').read_bytes()+b'\n')
    (tmp_path/'split_lock.json').write_text(json.dumps(lock))
    with pytest.raises(ValueError,match='differs'):read_dataset(tmp_path)


# -----------------------------------------------------------------------------
# test_baseline_numpy_boxes_are_json_serialisable
# Checks: The reference baseline turns numpy number types in its boxes into plain numbers, so
#         the result can be saved as strict JSON.
# How: Stub the image helpers and the OCR object (its line box uses numpy int64), call
#      Baseline.predict, then json.dumps with allow_nan=False and check both box fields.
# -----------------------------------------------------------------------------
def test_baseline_numpy_boxes_are_json_serialisable(monkeypatch):
    import numpy as np
    import reference_ocr as module
    from types import SimpleNamespace
    from eval import Baseline
    monkeypatch.setattr(module,'read_grayscale',lambda p:np.full((100,100),255,dtype=np.uint8))
    monkeypatch.setattr(module,'binarize',lambda p:np.zeros_like(p))
    monkeypatch.setattr(module,'estimate_skew',lambda p:0.0)
    baseline=object.__new__(Baseline)
    baseline.ocr=SimpleNamespace(device='cpu',
        segment_text_lines=lambda p:[tuple(np.int64(v) for v in [10,30,10,90])],
        prepare_line_images=lambda p:[np.zeros((20,80),dtype=np.uint8)],
        load_trocr=lambda:None,
        trocr_model=SimpleNamespace(generation_config=SimpleNamespace()),
        _read_with_trocr=lambda crop:('Milk - 2 l',-0.1))
    result=baseline.predict('unused.png')
    json.dumps(result,allow_nan=False)
    assert result['items'][0]['box_deskewed_yxyx']==[10,30,10,90]
    assert result['items'][0]['box_normalised']==[.1,.1,.9,.3]


# -----------------------------------------------------------------------------
# test_final_does_not_bypass_unverified_labels
# Checks: A --final run refuses to start while labels or boxes are unverified, even with
#         --allow-unverified, so the one-time TEST run is never spent on unchecked answers.
# How: Point eval at a temp folder with one unverified TEST label, run main() and expect exit
#      code 2, the "requires verified labels and boxes" message, and no FINAL_STARTED.json.
# -----------------------------------------------------------------------------
def test_final_does_not_bypass_unverified_labels(tmp_path, monkeypatch, capsys):
    import eval as evaluation
    # Isolate this guard test: it must never trigger a real TEST run, even after
    # the project labels have been verified in a later phase.
    (tmp_path/'label.json').write_text(json.dumps({'verified':False,'boxes_verified':False}))
    monkeypatch.setattr(evaluation,'ROOT',tmp_path)
    monkeypatch.setattr(evaluation,'read_dataset',lambda:([{'split':'test','ground_truth':'label.json'}],{}))
    monkeypatch.setattr(evaluation,'validate_label',lambda row,label:None)
    with pytest.raises(SystemExit) as error:
        evaluation.main(['--final','--allow-unverified'])
    assert error.value.code==2
    assert 'requires verified labels and boxes' in capsys.readouterr().err
    assert not (tmp_path/'results/FINAL_STARTED.json').exists()


# -----------------------------------------------------------------------------
# test_verification_flags_are_booleans_not_strings
# Checks: The "verified" flag in an answer file must be a real JSON true/false; the string
#         "false" (which Python would treat as true) is rejected.
# How: Load a real label, set verified to the string 'false', expect a "JSON booleans" error.
# -----------------------------------------------------------------------------
def test_verification_flags_are_booleans_not_strings():
    rows,_=read_dataset()
    label=json.loads((ROOT/rows[0]['ground_truth']).read_text())
    label['verified']='false'
    with pytest.raises(ValueError,match='JSON booleans'):validate_label(rows[0],label)
