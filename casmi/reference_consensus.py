"""Search the official MS/MS library and require independent query evidence for rank-one changes."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .chemistry import TEST_ADDUCTS, metric_key_cached
from .similarity import entropy_similarity
from .spectrum import clean_peaks, njit


def raw_peaks(mz, intensity):
    mz = np.asarray(mz, dtype=np.float32)
    intensity = np.asarray(intensity, dtype=np.float32)
    keep = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    order = np.argsort(mz[keep], kind="stable")
    return mz[keep][order], intensity[keep][order]


def signature(mz, intensity):
    """Ignore peak ordering and arbitrary overall intensity scale when excluding copied acquisitions."""
    if not len(mz):
        return b""
    data = np.column_stack([np.round(mz, 4), np.round(intensity / intensity.max(), 5)])
    return hashlib.sha256(data.astype("<f4", copy=False).tobytes()).digest()


def preprocess(mz, intensity, precursor):
    keep = mz < precursor - 1.6
    return clean_peaks(mz[keep], intensity[keep], 0.005, 100, 1.0, True)


def cosine_peaks(mz, intensity):
    if len(mz) > 60:
        sel = np.sort(np.argpartition(-intensity, 60)[:60])
        mz, intensity = mz[sel], intensity[sel]
    weights = np.sqrt(intensity)
    bins = np.clip(np.round(mz * 100).astype(np.int32), 0, 200000)
    return bins, weights, float(np.linalg.norm(weights)) + 1e-9


@njit(cache=True)
def team_cosine(qbin, qw, qnorm, rbin, rw, rnorm):
    # The original overlay accepts bins from query - 1 to query + 2 inclusive.
    i = j = count = 0
    dot = 0.0
    while i < len(qbin) and j < len(rbin):
        if rbin[j] < qbin[i] - 1:
            j += 1
        elif rbin[j] > qbin[i] + 2:
            i += 1
        else:
            dot += qw[i] * rw[j]
            count += 1
            i += 1
            j += 1
    return dot / (qnorm * rnorm), count


@njit(cache=True)
def matched_fragments(a, b, tolerance):
    i = j = count = 0
    while i < len(a) and j < len(b):
        if a[i] < b[j] - tolerance:
            i += 1
        elif b[j] < a[i] - tolerance:
            j += 1
        else:
            count += 1
            i += 1
            j += 1
    return count


def scan_library(train, query, exclude_sources=(), exclude_copies=False, source_label=None):
    """Return qualifying scan pairs. Search has no access to query labels or candidate lists."""
    prepared, signatures = [], set()
    query = query.sort_values("precursor_mz", kind="stable")
    for row in query.itertuples(index=False):
        p = float(row.precursor_mz)
        if not np.isfinite(p) or p <= 0:
            continue
        mz, intensity = raw_peaks(row.ms2_mzs, row.ms2_normalized_intensities)
        if exclude_copies:
            signatures.add(signature(mz, intensity))
        if len(mz) < 3:
            continue
        energy = row.collision_energy_ev
        ev = () if energy is None else tuple(sorted({round(float(v), 1) for v in np.atleast_1d(energy) if np.isfinite(v)}))
        group = f"{row.adduct}|{ev}"
        prepared.append((str(row.molecule_id), p, max(.002, p * 1e-5), str(row.ionization_mode),
                         str(row.adduct), group, str(row.spectrum_id), cosine_peaks(mz, intensity),
                         preprocess(mz, intensity, p)))
    masses = np.asarray([row[1] for row in prepared])
    tols = np.asarray([row[2] for row in prepared])
    lower, upper = masses - tols, masses + tols
    columns = ["precursor_mz", "ingest_lib", "instrument_type", "ionization_mode", "adduct",
               "inchikey14", "normalized_smiles", "ms2_mzs", "ms2_normalized_intensities"]
    fields = ["molecule_id", "scan", "condition", "raw_key", "smiles", "source", "same_instrument",
              "cosine", "cosine_peaks", "entropy", "fragment_peaks"]
    rows = []
    stats = dict(window_refs=0, exact_copies_removed=0, near_identical_pairs_removed=0, spectra_compared=0)
    source_set = pa.array(exclude_sources, type=pa.string())
    library = pq.ParquetFile(train)
    missing_source = "ingest_lib" not in library.schema_arrow.names
    if missing_source and source_label is None:
        raise ValueError("The reference library requires an ingest_lib column or a source label")
    fields_on_disk = [c for c in columns if c != "ingest_lib"] if missing_source else columns
    for batch in library.iter_batches(batch_size=4096, columns=fields_on_disk, use_threads=False):
        if missing_source:
            batch = batch.add_column(1, "ingest_lib", pa.repeat(pa.scalar(source_label), len(batch)))
        p_all = batch.column("precursor_mz").to_numpy(zero_copy_only=False)
        start = np.searchsorted(upper, p_all, side="left")
        end = np.searchsorted(lower, p_all, side="right")
        valid = (start < end) & np.isfinite(p_all)
        if exclude_sources:
            valid &= ~pc.is_in(batch.column("ingest_lib"), value_set=source_set).to_numpy(zero_copy_only=False)
        idx = np.flatnonzero(valid)
        if not len(idx):
            continue
        subset = batch.take(idx)
        # Avoid converting every peak into a Python float when a precursor window is crowded.
        metadata = subset.select(columns[:-2]).to_pandas()
        mzcol, icol = subset.column("ms2_mzs"), subset.column("ms2_normalized_intensities")
        for pos, ref in enumerate(metadata.itertuples(index=False)):
            if not isinstance(ref.normalized_smiles, str) or not isinstance(ref.inchikey14, str):
                continue
            array_m, array_i = mzcol[pos], icol[pos]
            if not array_m.is_valid or not array_i.is_valid:
                continue
            mz, intensity = raw_peaks(array_m.values.to_numpy(), array_i.values.to_numpy())
            if len(mz) < 3:
                continue
            stats["window_refs"] += 1
            if exclude_copies and signature(mz, intensity) in signatures:
                stats["exact_copies_removed"] += 1
                continue
            cos = cosine_peaks(mz, intensity)
            rm, ri = preprocess(mz, intensity, ref.precursor_mz)
            same = ref.ingest_lib == "enveda-180" or "timstof" in str(ref.instrument_type).lower()
            original = idx[pos]
            for mid, _, _, mode, adduct, group, scan, qcos, (qm, qi) in prepared[start[original]:end[original]]:
                if mode != ref.ionization_mode:
                    continue
                stats["spectra_compared"] += 1
                dot, count = team_cosine(*qcos, *cos)
                e = 0.0
                shared = 0
                if adduct == ref.adduct and adduct in TEST_ADDUCTS and len(qm) >= 4 and len(rm) >= 4:
                    shared = matched_fragments(qm, rm, .02)
                    if shared >= 4:
                        e = float(np.clip(entropy_similarity(qm, qi, rm, ri, .02), 0, 1))
                if exclude_copies and dot >= .9999 and e >= .9999:
                    stats["near_identical_pairs_removed"] += 1
                    continue
                if (dot >= .80 and count >= 5) or (e >= .45 and shared >= 4):
                    rows.append((mid, scan, group, ref.inchikey14, ref.normalized_smiles, ref.ingest_lib,
                                 same, dot, count, e, shared))
    pairs = pd.DataFrame.from_records(rows, columns=fields)
    pairs["key"] = pairs.smiles.map({s: metric_key_cached(s) for s in pairs.smiles.unique()})
    return pairs.dropna(subset=["key"]), stats


def choose_proposal(matches, library_max, policy):
    if matches.empty:
        return None
    if policy == "team_cosine":
        eligible = matches.loc[(matches.cosine_peaks >= 5) &
                               (matches.cosine >= np.where(matches.same_instrument, .80, .85))]
        if library_max >= .90:
            eligible = eligible.loc[eligible.cosine >= .995]
        if eligible.empty:
            return None
        hit = eligible.loc[eligible.cosine.idxmax()]
        return hit.key, hit.smiles, hit.cosine >= .995

    if policy not in {"entropy_consensus", "cross_adduct"}:
        raise ValueError(f"Unknown policy {policy}")
    candidates = matches.loc[(matches.entropy >= .45) & (matches.fragment_peaks >= 4)]
    if candidates.empty:
        return None
    # Count at most one vote at each (adduct, collision-energy setting), irrespective of library size.
    scores = candidates.groupby(["key", "condition"]).entropy.max().unstack(fill_value=0)
    best_two = np.sort(scores.to_numpy(), axis=1)[:, -2:][:, ::-1]
    best = best_two[:, 0]
    second = best_two[:, 1] if best_two.shape[1] == 2 else np.zeros(len(scores))
    aggregate = .8 * best + .2 * second
    order = np.argsort(-aggregate, kind="stable")
    top = order[0]
    key = scores.index[top]
    margin = aggregate[top] - (aggregate[order[1]] if len(order) > 1 else 0.0)
    support = candidates.loc[candidates.key.eq(key)].sort_values("entropy", ascending=False, kind="stable").iloc[0]
    replicated = best[top] >= .82 and second[top] >= .68 and margin >= .08 and support.fragment_peaks >= 6
    single = best[top] >= .96 and margin >= .12 and support.fragment_peaks >= 8
    if library_max >= .90 or not (replicated or single):
        return None
    if policy == 'cross_adduct':
        same_identity = candidates.loc[candidates.key.eq(key)]
        supporting_forms = same_identity.loc[same_identity.entropy >= .68, 'condition'].str.split('|', regex=False).str[0]
        if supporting_forms.nunique() < 2 or not replicated:
            return None
    allow_insert = best[top] >= .94 and second[top] >= .75 and margin >= .12
    return key, support.smiles, bool(allow_insert)


def apply_policy(anchor, pairs, library_max, policy, known_keys=None):
    known_keys = {} if known_keys is None else known_keys
    slot = int(policy == 'entropy_rank2')
    matcher = 'entropy_consensus' if slot else policy
    by_mid = dict(tuple(pairs.groupby("molecule_id", sort=False)))
    result = anchor.copy()
    events = []
    for i, row in anchor.iterrows():
        mid = str(row.molecule_id)
        if mid not in by_mid:
            continue
        proposal = choose_proposal(by_mid[mid], library_max.get(mid, 0.0), matcher)
        if proposal is None:
            continue
        key, ref_smiles, allow_insert = proposal
        guesses = row.smiles.split(";")
        if key in [known_keys.get(s) or metric_key_cached(s) for s in guesses[:slot + 1]]:
            continue
        identities = [known_keys.get(s) or metric_key_cached(s) for s in guesses]
        if key in identities:
            at = identities.index(key)
            guesses.insert(slot, guesses.pop(at))
        elif allow_insert:
            at = -1
            guesses.insert(slot, ref_smiles)
            guesses = guesses[:25]
        else:
            continue
        result.at[i, "smiles"] = ";".join(guesses)
        events.append(dict(molecule_id=mid, key=key, former_rank=at + 1, new_rank=slot + 1))
    return result, events
