"""Rank analogue references using repeat acquisitions and observed conjugate losses."""

import numpy as np
import pandas as pd


def relative_fragment(masses, intensities, target, tolerance=.02):
    start = np.searchsorted(masses, target - tolerance)
    stop = np.searchsorted(masses, target + tolerance, side='right')
    if start == stop or intensities.max() <= 0:
        return 0.
    # The public cosine matcher supplies square-root intensities.
    return float((intensities[start:stop].max() / intensities.max()) ** 2)


def reference_orders(rows):
    columns = ['key', 'smiles', 'delta', 'cosine', 'repeated', 'chemical', 'shifted']
    if rows.empty:
        return pd.DataFrame(columns=columns)
    # One library structure may have many scans for the same query acquisition.
    once = (rows.sort_values('cosine', ascending=False, kind='stable')
            .drop_duplicates(['key', 'scan']))
    records = []
    for key, group in once.groupby('key', sort=False):
        first = group.iloc[0]
        second = group.cosine.iat[1] if len(group) > 1 else .50
        repeat = first.cosine + .15 * max(0., second - .50)
        # The product must be present in an acquisition that also supports this reference.
        observed = float((group.cosine - first.cosine + .10 * np.sqrt(group['product'])).max())
        shifted = float((group.cosine - first.cosine + .10 * np.sqrt(group['decoy'])).max())
        records.append((key, first.smiles, first.delta, first.cosine, repeat,
                        repeat + max(0., observed), repeat + max(0., shifted)))
    return pd.DataFrame(records, columns=columns)
