"""Read exact neutral-mass windows from the three mass-sorted PubChem arrays."""
from pathlib import Path

import numpy as np
import pandas as pd


class MountedIndex:
    def __init__(self, directory):
        path = Path(directory)
        self.mass, self.offset, self.smiles = [np.load(path/name,mmap_mode='r',allow_pickle=False)
            for name in ('pc_mass.npy','pc_off.npy','pc_smiles.npy')]
        if len(self.offset) != len(self.mass)+1 or self.offset[-1] != len(self.smiles):
            raise ValueError('PubChem offsets and structures do not agree')

    def bounds(self, lower, upper):
        return np.searchsorted(self.mass,lower), np.searchsorted(self.mass,upper,side='right')


def candidates(index, mass):
    tolerance = max(.004,15e-6*mass)
    lo,hi = index.bounds(mass-tolerance,mass+tolerance)
    if lo == hi:
        return pd.DataFrame({'smiles':pd.Series(dtype=str),'mass':pd.Series(dtype=float)})
    values = np.asarray(index.mass[lo:hi])
    offsets = np.asarray(index.offset[lo:hi+1])
    if np.any(np.diff(offsets) <= 0) or np.any(np.diff(values) < 0):
        raise ValueError('PubChem window has inconsistent structure or mass order')
    if values[0] < mass-tolerance or values[-1] > mass+tolerance:
        raise ValueError('PubChem index returned a mass outside the query window')
    raw = np.asarray(index.smiles[int(offsets[0]):int(offsets[-1])]).tobytes()
    relative = offsets - offsets[0]
    strings = [raw[start:stop].decode('ascii') for start,stop in zip(relative[:-1],relative[1:])]
    return pd.DataFrame({'smiles':strings,'mass':values})
