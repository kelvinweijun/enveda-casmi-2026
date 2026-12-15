"""Validate the held-out Kaggle-trained forward spectrum coefficients against fixed candidate lists."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.forward_spectrum import score_model, train_models

bench = import_module('45_validate_analogue_neighbors')
OUT = ROOT / 'analog_research/forward'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['fit-local', 'calibrate', 'confirm'])
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--shadow', type=Path, default=bench.SHADOW)
    parser.add_argument('--name', default='shadow495')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    RDLogger.DisableLog('rdApp.*')
    mapping = bench.catalog()
    if args.action == 'fit-local':
        blocked = set(pd.read_csv(bench.OUT / 'evaluation_labels.csv').identity_group)
        receipt = train_models(bench.TRAIN, mapping, blocked, args.out)
        (args.out / 'forward_training_local.json').write_text(json.dumps(receipt, indent=2) + '\n')
        return
    candidates, query = bench.inputs(args.shadow if args.action == 'confirm' else None)
    scores = (score_model(candidates, query, args.out), dict(zip(mapping.smiles, mapping.scorer_key)))
    if args.action == 'calibrate':
        bench.calibrate(args.out, scores, bench.OUT)
    else:
        bench.confirm(args.out, args.shadow, args.name, scores, bench.OUT)


if __name__ == '__main__':
    main()
