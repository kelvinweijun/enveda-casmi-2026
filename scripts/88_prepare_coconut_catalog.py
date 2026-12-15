"""Prepare the open COCONUT structure inventory without extracting the CSV to disk."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    metadata = ['identifier', 'canonical_smiles', 'standard_inchi_key', 'exact_molecular_weight', 'annotation_level']
    with zipfile.ZipFile(args.source) as archive:
        files = [name for name in archive.namelist() if name.lower().endswith('.csv')]
        if len(files) != 1:
            raise ValueError('Expected the original COCONUT release with a single CSV')
        with archive.open(files[0]) as stream:
            records = pd.read_csv(stream, usecols=metadata, dtype={'standard_inchi_key': 'string'}, low_memory=False)
    records = records.rename(columns={'canonical_smiles': 'smiles', 'exact_molecular_weight': 'mass'})
    records['mass'] = pd.to_numeric(records.mass, errors='coerce')
    records['annotation_level'] = pd.to_numeric(records.annotation_level, errors='coerce')
    records['inchikey14'] = records.standard_inchi_key.str.slice(0, 14)
    valid = records.smiles.notna() & records.mass.gt(0) & np.isfinite(records.mass)
    catalog = records.loc[valid].sort_values(['annotation_level', 'identifier'], ascending=[False, True])
    catalog = catalog.drop_duplicates('smiles').drop(columns='standard_inchi_key')
    if len(catalog) < 500000:
        raise ValueError(f'Expected the bulk natural-product catalogue, received {len(catalog)} records')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(args.output, index=False)
    with args.source.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    report = dict(records=len(records), usable_structures=len(catalog), archive_sha256=digest,
                  release=args.source.name, citation='https://doi.org/10.1093/nar/gkae1063',
                  license='CC0', source='https://coconut.naturalproducts.net/download')
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
