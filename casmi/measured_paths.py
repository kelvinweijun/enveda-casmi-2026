"""Compare measured MS3 transitions with the peaks of ordinary tandem spectra."""
from collections import defaultdict
import re

import numpy as np
import pandas as pd

from .chemistry import ADDUCTS, neutral_mass
from .reference_consensus import matched_fragments, raw_peaks
from .similarity import cosine_similarity
from .spectrum import clean


MASS_LIST = re.compile(r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?')


def mgf_records(path):
    """Yield one metadata dictionary and peak list at a time."""
    fields, peaks = None, []
    with path.open(encoding='utf-8-sig') as source:
        for line in source:
            line = line.strip()
            if line == 'BEGIN IONS':
                fields, peaks = {}, []
            elif line == 'END IONS' and fields is not None:
                if peaks:
                    yield fields, np.asarray(peaks)
                fields = None
            elif fields is not None and line:
                if '=' in line:
                    name, value = line.split('=', 1)
                    fields[name.upper()] = value.strip()
                elif line[0].isdigit():
                    mz, intensity, *_ = line.split()
                    peaks.append((float(mz), float(intensity)))


def path_bank(files):
    """Use original MS2 scans for the control, and measured MS3 edges for the new score."""
    spectra, transitions, source_masses = defaultdict(list), defaultdict(dict), defaultdict(list)
    for file in files:
        for fields, values in mgf_records(file):
            text = fields.get('SMILES') or fields.get('ISOMERIC_SMILES')
            adduct = fields.get('ADDUCT', '').replace(' ', '')
            if not text or adduct not in ADDUCTS:
                continue
            level = fields.get('MSLEVEL')
            if level not in {'2', '3'}:
                continue
            mz, intensity = raw_peaks(*values.T)
            if not len(mz):
                continue
            key = (text, adduct)
            if level == '2':
                if 'PSEUDO' in fields.get('SPECTYPE', '').upper() or 'PEPMASS' not in fields:
                    continue
                root = float(fields['PEPMASS'].split()[0])
                keep = mz < root - 1.5
                masses, weights = clean(mz[keep], intensity[keep], topk=80, power=.5, ent_weight=False)
                if len(masses) >= 3:
                    spectra[key].append((masses, weights))
                    source_masses[key].append(root)
            else:
                chain = [float(x) for x in MASS_LIST.findall(fields.get('MSN_PRECURSOR_MZS', ''))]
                if len(chain) != 2 or not 45. < chain[1] < chain[0] - 1.5:
                    continue
                parent = round(chain[1], 3)
                weight = intensity / intensity.max()
                valid = (weight >= .03) & (mz < parent - 1.5) & (mz > 35.)
                for child, value in zip(mz[valid], weight[valid]):
                    edge = (parent, round(float(child), 3))
                    transitions[key][edge] = max(transitions[key].get(edge, 0.), float(value))
    records = []
    for key, scans in spectra.items():
        smiles, adduct = key
        precursors = np.asarray(source_masses[key])
        mass = float(np.median(neutral_mass(precursors, [adduct] * len(precursors))))
        edges = sorted(transitions[key].items(), key=lambda x: (-x[1], x[0]))[:384]
        chain = np.asarray([points for points, _ in edges], dtype=np.float32).reshape(-1, 2)
        weights = np.asarray([w for _, w in edges], dtype=np.float32)
        records.append((smiles, adduct, mass, scans, chain, weights))
    return sorted(records, key=lambda x: x[2])


def observed_peaks(scans, masses):
    result = np.zeros((len(scans), len(masses)), dtype=np.float32)
    tolerance = np.maximum(.008, 15e-6 * masses)
    for pos, (mz, intensity, _) in enumerate(scans):
        indices = np.searchsorted(mz, masses)
        left = np.maximum(indices - 1, 0)
        right = np.minimum(indices, len(mz) - 1)
        hit_left = intensity[left] * (np.abs(mz[left] - masses) <= tolerance)
        hit_right = intensity[right] * (np.abs(mz[right] - masses) <= tolerance)
        result[pos] = np.maximum(hit_left, hit_right) / intensity.max()
    return result


def transitions_score(scans, chain, weights):
    if not len(chain):
        return 0., 0., 0
    parent = observed_peaks(scans, chain[:, 0])
    product = observed_peaks(scans, chain[:, 1])
    # Ramped energies may overlap. Unknown energies can still support a within-scan path.
    energy = np.asarray([interval for _, _, interval in scans])
    ordered = (energy[:, :1] <= energy[:, 1][None, :]) | np.eye(len(scans), dtype=bool)
    later = np.stack([product[compatible].max(axis=0) for compatible in ordered])
    transitions = np.sqrt((parent * later).max(axis=0))
    nodes = np.sqrt(parent.max(axis=0) * product.max(axis=0))
    normalizer = np.sqrt(np.sum(weights ** 2))
    return float(weights @ transitions / normalizer), float(weights @ nodes / normalizer), int(np.count_nonzero(transitions))


def score_paths(query, bank):
    """Compare each query with mass-compatible controls acquired using the same adduct."""
    rows = []
    masses = np.asarray([record[2] for record in bank])
    for (mid, adduct), group in query.groupby(['molecule_id', 'adduct'], sort=False):
        if adduct not in ADDUCTS:
            continue
        neutral = np.median(neutral_mass(group.precursor_mz, group.adduct))
        if not np.isfinite(neutral):
            continue
        width = max(.007, 20e-6 * neutral)
        start, stop = np.searchsorted(masses, [neutral - width, neutral + width])
        scans, cleaned = [], []
        for row in group.itertuples(index=False):
            mz, intensity = raw_peaks(row.ms2_mzs, row.ms2_normalized_intensities)
            keep = mz < row.precursor_mz - 1.5
            mz, intensity = mz[keep], intensity[keep]
            if len(mz) >= 3:
                ev = np.asarray(row.collision_energy_ev, dtype=float).reshape(-1)
                ev = ev[np.isfinite(ev) & (ev > 0) & (ev <= 200)]
                interval = (ev.min(), ev.max()) if len(ev) else (np.nan, np.nan)
                scans.append((mz, intensity, interval))
                cleaned.append(clean(mz, intensity, topk=80, power=.5, ent_weight=False))
        if not cleaned:
            continue
        for smiles, ion, _, refs, chain, weights in bank[start:stop]:
            if ion != adduct:
                continue
            similarities, counts = [], []
            for mz, intensity in cleaned:
                scores = [(cosine_similarity(mz, intensity, reference, power, .015),
                           matched_fragments(mz, reference, .015)) for reference, power in refs]
                top, shared = max(scores)
                similarities.append(top)
                counts.append(shared)
            path, unordered, found = transitions_score(scans, chain, weights)
            rows.append((mid, adduct, smiles, np.mean(similarities), max(counts), path, unordered, found, len(chain)))
    return pd.DataFrame(rows, columns=['molecule_id', 'adduct', 'smiles', 'ms2', 'matched_peaks', 'path',
                                       'unordered', 'matched_edges', 'edges_available'])
