"""Evaluate first-guess-protected isomer reordering on four frozen prediction sets."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.fingerprint_agreement import condition_predictions
from casmi.isomer_disagreement import donor_spectra,rank_tail
from casmi.scoring_identity import scored_rank

blind = import_module('103_validate_isomer_disagreement')
paired = import_module('106_validate_reference_margins').paired


def main():
    out = blind.DATA/'isomer_tail'
    out.mkdir(exist_ok=True)
    report = {}
    for name,query,anchor,_,truth,baseline in blind.panels():
        pred = condition_predictions(query,blind.DATA/'public_dec3/e112_code/model.pt')
        table = pd.DataFrame({'baseline':baseline})
        report[name] = {}
        for arm,source in [('acquired',None),('matched_substitute',donor_spectra(query))]:
            result = rank_tail(anchor,pred,source)
            changed = [m for m in result if anchor[m]!=result[m]]
            table[arm] = table.baseline.copy()
            for m in changed:
                if result[m][0]!=anchor[m][0] or sorted(result[m])!=sorted(anchor[m]):
                    raise ValueError('Candidate membership or first guess changed')
                if scored_rank(anchor[m],truth[m])!=baseline.at[m]:
                    raise ValueError('Reference ranks do not reproduce')
                table.at[m,arm] = scored_rank(result[m],truth[m])
            report[name][arm] = dict(paired(table.baseline,table[arm]),changed=len(changed))
        real,control=report[name]['acquired'],report[name]['matched_substitute']
        report[name]['observed_vs_substitute'] = paired(table.matched_substitute,table.acquired)
        print(name,'real/control MRR deltas',round(real['delta'],6),round(control['delta'],6),
              'wins/losses',real['wins'],real['losses'],flush=True)
        table.to_parquet(out/(name+'_ranks.parquet'))
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    main()
