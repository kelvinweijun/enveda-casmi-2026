"""Locate archived validation scans in the current official training parquet."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet'
META = ['inchikey14', 'adduct', 'instrument_type', 'precursor_mz',
        'base_peak_intensity', 'collision_energy_orig']
PEAKS = ['ms2_mzs', 'ms2_normalized_intensities']


def locate_scans(train, queries):
    table = train.read(columns=[*META, 'ingest_lib']).to_pandas()
    table.index.name = 'train_row'
    matches = queries[['spectrum_id', *META]].merge(
        table.loc[table.inchikey14.isin(queries.inchikey14)].reset_index(),
        on=META, how='inner', validate='many_to_many')
    spectra = queries.set_index('spectrum_id')[PEAKS]
    order = matches.sort_values('train_row').groupby('train_row', sort=True)
    row_groups = np.cumsum([0, *[train.metadata.row_group(i).num_rows for i in range(train.num_row_groups)]])
    row_group = -1
    verified = []
    for position, candidates in order:
        group = int(np.searchsorted(row_groups, position, side='right') - 1)
        if group != row_group:
            batch = train.read_row_group(group, columns=PEAKS)
            row_group = group
        index = position - int(row_groups[row_group])
        measured = [np.asarray(batch[column][index].as_py()) for column in PEAKS]
        for scan_id in candidates.spectrum_id:
            archived = spectra.loc[scan_id]
            if all(a.shape == b.shape and np.allclose(a, b, rtol=1e-7, atol=1e-9)
                   for a, b in zip(measured, archived)):
                verified.append((scan_id, int(position), candidates.ingest_lib.iloc[0]))
    return pd.DataFrame(verified, columns=['spectrum_id', 'train_row', 'source']).drop_duplicates('spectrum_id')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT / 'tools/_valmist')
    parser.add_argument('--train', type=Path, default=ROOT / 'tools/_compdl/train.parquet')
    parser.add_argument('--out', type=Path, default=ROOT / 'analog_research/archive_replay')
    args = parser.parse_args()
    labels = json.loads((args.archive / 'labels.json').read_text(encoding='utf-8'))
    queries = pd.read_parquet(args.archive / 'val_test.parquet')
    queries['inchikey14'] = queries.molecule_id.map(labels)
    if not queries.spectrum_id.is_unique or queries.inchikey14.isna().any():
        raise ValueError('Archived spectra need unique scan IDs and a raw label for each molecule')
    groups = pd.read_parquet(CATALOG, columns=['inchikey14', 'scorer_key', 'identity_group'])
    aliases = pd.concat([groups[['inchikey14', 'identity_group']].rename(columns={'inchikey14': 'key'}),
                         groups[['scorer_key', 'identity_group']].rename(columns={'scorer_key': 'key'})])
    aliases = aliases.loc[aliases.key.isin(labels.values())].drop_duplicates()
    if not aliases.key.is_unique or set(labels.values()) != set(aliases.key):
        raise ValueError('Archived labels must resolve to unique groups in the official catalogue')
    groups = aliases.set_index('key').identity_group
    first = pd.read_csv(ROOT / 'analog_research/neighbors/evaluation_labels.csv',
                        usecols=['molecule_id', 'identity_group'])
    first = first.loc[first.molecule_id.str.startswith('shadow_')]
    second = pd.read_csv(ROOT / 'analog_research/prospective_edits/paired_ranks.csv', usecols=['group'])
    if not groups.is_unique or set(groups) & (set(first.identity_group) | set(second.group)):
        raise ValueError('The archive contains a repeat identity from the ranker calibration panels')
    train = pq.ParquetFile(args.train)
    located = locate_scans(train, queries)
    located = located.merge(queries[['spectrum_id', 'molecule_id', 'inchikey14', 'instrument_type']],
                            on='spectrum_id', validate='one_to_one').drop_duplicates('train_row')
    located['group'] = located.inchikey14.map(groups)
    manifest = []
    for mid, scans in located.groupby('molecule_id', sort=True):
        sources = sorted(scans.source.unique())
        source = sources[0] if len(sources) == 1 else 'multiple libraries'
        manifest.append(dict(molecule_id=mid, group=int(scans.group.iloc[0]), source=source,
                             raw_key=scans.inchikey14.iloc[0], scans=sorted(scans.train_row.tolist())))
    if len(manifest) < 200:
        raise ValueError(f'Only {len(manifest)} of {len(labels)} archive identities had verified scans')
    args.out.mkdir(parents=True, exist_ok=True)
    packed = dict(train_rows=train.metadata.num_rows, queries=manifest)
    (args.out / 'manifest.json').write_text(json.dumps(packed, indent=2) + '\n', encoding='utf-8')
    summary = dict(archive_molecules=len(labels), verified_molecules=len(manifest), archive_scans=len(queries),
                   verified_scans=len(located), instruments=located.instrument_type.value_counts().to_dict(),
                   source_counts=pd.Series([row['source'] for row in manifest]).value_counts().to_dict(),
                   excluded_queries=sorted(set(labels) - set(located.molecule_id)))
    (args.out / 'manifest_report.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
