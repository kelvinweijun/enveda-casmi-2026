from pathlib import Path
import json
import numpy as np

from casmi.final_rules import NEURAL_TAIL_WEIGHTS, reorder_tail, majority_scores
from scripts.report_results import read_scores


def test_score_export_keeps_individual_scores_separate():
    entries = {r['ref']:r for r in read_scores()}
    assert entries['59784238']['private']=='0.378'
    assert entries['59833767']['private']=='0.376'
    assert entries['59786600']['public']=='0.533'
    manifest = json.loads((Path(__file__).resolve().parents[1]/'results/notebook_manifest.json').read_bytes())
    assert manifest['59891592']['version']==2


def test_tail_keeps_leader_and_invalid_positions():
    scores = np.array([[0,0,0,0],[-2,-2,-3,-4],[np.nan]*4,[1,1,2,2]], dtype=float)
    parent = list('abcd')
    assert reorder_tail(parent, scores, ['F']*4, NEURAL_TAIL_WEIGHTS)==list('adcb')


def test_majority_needs_both_model_groups():
    scores = np.zeros((4,12))
    scores[1,:5] = scores[1,8:11] = 1.
    scores[2,:8] = scores[3,8:] = 1.
    assert majority_scores(list('abcd'),[1.,2.,3.,4.],scores)=={'a':1.,'b':2.}
