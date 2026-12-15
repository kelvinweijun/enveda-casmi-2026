"""Test reconstructed precursor masses on matched natural-product spectra and the PubChem merge."""
import json
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.chemistry import neutral_mass
from casmi.product_ion_mass import corrected_measurements

channel = import_module('130_validate_calibrated_pubchem_channel')
OUT = ROOT / 'analog_research/product_ion_mass'


def measured_centers(panel):
    columns = ['inchikey14','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities']
    q = pq.read_table(ROOT / 'tools/_compdl/train.parquet', columns=columns,
                      filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    s = pd.read_parquet(channel.PANEL / 'casmi26-identity-disjoint-validation-folds/structures.parquet',
                        columns=['inchikey14','scorer_key']).drop_duplicates('inchikey14').set_index('inchikey14').scorer_key
    q['mid'] = q.inchikey14.where(q.inchikey14.isin(panel.index), q.inchikey14.map(s))
    weights = json.loads((OUT / 'model.json').read_bytes())
    q['raw'] = neutral_mass(q.precursor_mz.to_numpy(), q.adduct.to_numpy())
    for arm, decoy in [('product',False),('decoy',True)]:
        q[arm] = corrected_measurements(q,q.raw,weights,decoy)
    by_mid = q.groupby('mid', observed=True)[['raw','product','decoy']].median().reindex(panel.index)
    if not np.allclose(by_mid.raw, panel.measured_neutral_mass, rtol=1.e-8, atol=0.):
        raise ValueError('Raw training spectra do not recreate the stored neutral masses')
    return by_mid


def main():
    panel = pd.read_parquet(channel.PANEL / 'panel.parquet').set_index('molecule')
    centers = measured_centers(panel)
    original = pd.read_parquet(channel.OUT / 'ranks.parquet').set_index(['scenario','molecule_id'])
    bases = pd.read_parquet(channel.PANEL / 'main_candidates.parquet').query('rank <= 25').sort_values('rank',kind='stable')
    inventory = {n:dict(tuple(g.groupby('molecule',observed=True))) for n,g in bases.groupby('scenario',observed=True)}
    gd = pd.read_csv(channel.PANEL / 'gate_diagnostics.csv')
    best = gd.loc[gd.weight.eq(0.) & gd['mode'].eq('fp_only')].set_index('molecule').best_pool_fz
    table = original[['fixed_mass_control']].rename(columns={'fixed_mass_control':'raw'}).copy()
    table['product'] = table.raw.copy()
    table['decoy'] = table.raw.copy()
    for mid, group in channel.windows():
        x = channel.shortlist(group, basic=False)
        if x.empty:
            continue
        for scenario, lookup in inventory.items():
            base = lookup[mid]
            removed = scenario == 'structure_removed_from_pool'
            truth = set(base.loc[base.is_truth,'candidate_key']) | set(x.loc[x.is_truth,'identity']) | {mid}
            pool = best.get(mid,np.nan)
            if not removed and (x.in_pool & x.is_truth).any():
                pool = np.nanmax([pool,x.loc[x.in_pool & x.is_truth,'fpnet_score'].max()])
            pool = float(pool) if np.isfinite(pool) else -np.inf
            for arm in centers.columns:
                candidates, raw = channel.pubchem_list(x,'fixed_mass',removed,centers.at[mid,arm],None)
                order = channel.merge(base,candidates,pool,raw,'control')
                rank = next((i for i,k in enumerate(order,1) if k in truth),0)
                if arm == 'raw' and rank != table.at[(scenario,mid),'raw']:
                    raise ValueError('The matched one-ppm search did not reproduce')
                table.at[(scenario,mid),arm] = rank
    table.to_parquet(OUT / 'pubchem_ranks.parquet')
    report = {}
    for scenario,g in table.groupby(level='scenario'):
        report[scenario] = {arm:channel.paired(g.raw,g[arm]) for arm in ('product','decoy')}
        r = report[scenario]['product']
        print(scenario, r['n'], round(r['delta'],6), r['wins'], r['losses'], flush=True)
    (OUT / 'pubchem_report.json').write_text(json.dumps(report,indent=2) + '\n',encoding='utf8')


if __name__ == '__main__':
    main()
