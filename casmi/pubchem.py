"""PubChem-only channel: search ~105M PubChem structures outside the pool.

Ported from the 0.440 notebook (probe_core2 + v17 pop patch + gated merge).
Per molecule: f.z logits from FPNet, a +-10 ppm PubChem mass window, Morgan
fingerprints for every window structure, then a popularity-adjusted ranking

    sc = z(f.z) + pop_lam * (log1p(sid) + log1p(pmid))

walking down ``sc`` and keeping metric keys that are NOT in the candidate
pool.  The caller fuses the resulting list into the main list through the
library gate (lib_max >= lib_tau -> untouched) and the slot interleave
(aggressive slots when the PubChem fit beats the best pool candidate).
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_W: Dict[str, object] = {}

PC_NBITS = 2048  # Morgan r=2 fpSize matching the FPNet logit width


def _npy_header(path: str) -> tuple[int, int]:
    """(header_end, data_offset) for an uncompressed C-order .npy."""
    with open(path, "rb") as fh:
        if fh.read(6) != b"\x93NUMPY":
            raise ValueError(f"{path}: not an uncompressed .npy")
        major, _minor = fh.read(2)
        hlen = int.from_bytes(fh.read(2 if major == 1 else 4), "little")
        header = fh.read(hlen).decode("latin1")
        if "fortran_order': True" in header:
            raise ValueError(f"{path}: fortran-order array not supported")
        return hlen, 10 + hlen if major == 1 else 12 + hlen


def _open_npy(path: str, dtype):
    """mmap a .npy payload without materialising it.

    The tier is ~7.6 GB across five arrays; materialising it (np.fromfile) pushes
    an 8 GB box into swap and wedges the kernel with no logs.  Kaggle mounts the
    dataset read-only over FUSE, which is fine for a *sequential* read but stalls
    on the random page faults a searchsorted/window walk produces.  So the kernel
    driver copies the tier to local scratch first (see kaggle_kernel_submit/
    main.py) and points pc_dir/pop_dir at the local copy; locally the files are
    already on disk.  Either way the arrays stay page-cache resident and are
    opened once, in-process (probe_many runs inline -- see the note there).
    """
    _off = _npy_header(path)[1]
    return np.memmap(path, dtype=dtype, mode="r", offset=_off)


def _pc_init(pc_dir: str, pop_dir: str, pool_keys_path: str, nbits: int,
             ppm: float, pop_lam: float, k: int, max_window: int) -> None:
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    _W["mass"] = _open_npy(os.path.join(pc_dir, "pc_mass.npy"), np.float64)
    _W["off"] = _open_npy(os.path.join(pc_dir, "pc_off.npy"), np.int64)
    _W["buf"] = _open_npy(os.path.join(pc_dir, "pc_smiles.npy"), np.uint8)
    if pop_dir:
        _W["ls"] = _open_npy(os.path.join(pop_dir, "pc_lsid.npy"), np.float16)
        _W["lp"] = _open_npy(os.path.join(pop_dir, "pc_lpmid.npy"), np.float16)
    _W["pool_keys"] = set(np.load(pool_keys_path).tolist())
    _W["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=nbits)
    _W["nbits"] = nbits
    _W["ppm"] = ppm
    _W["pop_lam"] = pop_lam
    _W["k"] = k
    _W["max_window"] = max_window


def _window(target: float) -> Tuple[int, List[str]]:
    ppm = _W["ppm"]
    mass = _W["mass"]
    off = _W["off"]
    buf = _W["buf"]
    tol = float(target) * float(ppm) * 1e-6
    a = int(np.searchsorted(mass, float(target) - tol, "left"))
    b = int(np.searchsorted(mass, float(target) + tol, "right"))
    if b <= a:
        return a, []
    max_window = int(_W["max_window"])
    if b - a > max_window:
        mid = (a + b) // 2
        half = max_window // 2
        a, b = max(a, mid - half), min(b, mid - half + max_window)
    off_a = int(off[a])
    off_b = int(off[b])
    raw = bytes(buf[off_a:off_b])
    out: List[str] = []
    prev = 0
    for i in range(b - a):
        cur = int(off[a + i + 1]) - off_a
        out.append(raw[prev:cur].decode("ascii"))
        prev = cur
    return a, out


def _probe_one(task) -> Tuple[str, dict]:
    """task = (molecule_id, target_mass, z (nbits,) float32)."""
    from .chemistry import metric_key_cached

    mid, target, z = task
    t0 = time.time()
    z = np.asarray(z, np.float32)
    nbits = int(_W["nbits"])
    gen = _W["gen"]
    from rdkit import Chem

    a0, smis = _window(float(target))
    n = len(smis)
    diag = dict(n_window=n, n_keyed=0, n_in_pool=0, n_listed=0)
    empty = dict(pc=[], pc_keys=[], pc_fz=[], fz_top=None, S=0.0, top_pop=0.0, diag=diag)
    if n == 0:
        diag["secs"] = time.time() - t0
        return mid, empty
    if "ls" in _W and float(_W["pop_lam"]) > 0:
        pop = (np.asarray(_W["ls"][a0:a0 + n], np.float32)
               + np.asarray(_W["lp"][a0:a0 + n], np.float32))
    else:
        pop = np.zeros(n, np.float32)
    E = np.zeros((n, nbits), np.float32)
    ok = np.zeros(n, bool)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        E[i] = gen.GetFingerprintAsNumPy(m)
        ok[i] = True
    n_ok = int(ok.sum())
    diag["n_pass2"] = n_ok
    if n_ok == 0:
        diag["secs"] = time.time() - t0
        return mid, empty
    fz = E @ z
    fz[~ok] = -np.inf
    pool_keys = _W["pool_keys"]
    k_out = int(_W["k"])
    keyc: Dict[int, Optional[str]] = {}

    def key(j: int) -> Optional[str]:
        if j not in keyc:
            keyc[j] = metric_key_cached(smis[j])
            diag["n_keyed"] += 1
        return keyc[j]

    order_raw = np.argsort(-fz, kind="stable")
    fz_top = None
    for j in order_raw:
        if not ok[j]:
            break
        kk = key(j)
        if kk is not None and kk not in pool_keys:
            fz_top = float(fz[j])
            break
    fzv = fz[ok]
    zf = np.zeros(n, np.float32)
    zf[ok] = (fzv - fzv.mean()) / (fzv.std() + 1e-9)
    sc = zf + float(_W["pop_lam"]) * pop
    order = np.argsort(-sc, kind="stable")
    out: List[str] = []
    out_k: List[str] = []
    out_sc: List[float] = []
    out_p: List[float] = []
    seen = set()
    for j in order:
        if not ok[j]:
            continue
        kk = key(j)
        if kk is None or kk in seen:
            continue
        seen.add(kk)
        if kk in pool_keys:
            diag["n_in_pool"] += 1
            continue
        out.append(smis[j])
        out_k.append(kk)
        out_sc.append(float(sc[j]))
        out_p.append(float(pop[j]))
        if len(out) >= k_out:
            break
    diag["n_listed"] = len(out)
    diag["secs"] = time.time() - t0
    return mid, dict(pc=out, pc_keys=out_k, pc_fz=out_sc, fz_top=fz_top,
                     S=float(out_sc[0]) if out_sc else 0.0,
                     top_pop=float(out_p[0]) if out_p else 0.0, diag=diag)


class PubChemChannel:
    """Batch probe over the PubChem tier.

    ``workers`` is accepted for compatibility with the config surface but is no
    longer used: probing runs inline in the calling process (see probe_many).
    """

    def __init__(self, pc_dir: str, pop_dir: str, pool_keys: Sequence[str],
                 nbits: int = PC_NBITS, workers: int = 2, ppm: float = 10.0,
                 pop_lam: float = 0.25, k: int = 25, max_window: int = 6000,
                 cache_dir: str = ""):
        if not os.path.exists(os.path.join(pc_dir, "pc_mass.npy")):
            raise FileNotFoundError(os.path.join(pc_dir, "pc_mass.npy"))
        if pop_dir and not os.path.exists(os.path.join(pop_dir, "pc_lsid.npy")):
            raise FileNotFoundError(os.path.join(pop_dir, "pc_lsid.npy"))
        self.pc_dir = pc_dir
        self.pop_dir = pop_dir or ""
        self.workers = max(1, int(workers))
        keys_path = os.path.join(cache_dir or pc_dir, "pc_pool_keys.npy")
        arr = np.asarray([k or "" for k in pool_keys], dtype="U14")
        if not (os.path.exists(keys_path) and arr.size
                and np.load(keys_path).size == arr.size):
            np.save(keys_path, arr)
        self.initargs = (pc_dir, self.pop_dir, keys_path, int(nbits),
                         float(ppm), float(pop_lam), int(k), int(max_window))

    def probe_many(self, tasks: List[Tuple[str, float, np.ndarray]]) -> Dict[str, dict]:
        """Probe every task in this process.

        A worker pool buys nothing here: the heavy per-molecule cost is RDKit
        fingerprinting, which the GIL already serialises, and each forked worker
        would re-open (and page-fault) the 5.5 GB tier independently because
        ``_W`` is a per-process global.  Running inline keeps a single set of
        mappings and, on the submission kernel, a single set of page-cache pages
        against the local scratch copy.
        """
        if not tasks:
            return {}
        _pc_init(*self.initargs)
        out = [_probe_one(t) for t in tasks]
        return dict(out)


# ---------------------------------------------------------------- logits
def molecule_logits(runner, group, cfg) -> Optional[np.ndarray]:
    """z = 0.5 * (mean per-spectrum logits + mean per-polarity merged logits)."""
    if runner is None or not getattr(runner, "available", False):
        return None
    rows = [r._asdict() for r in group.itertuples()]
    zs = runner.logits(rows)
    if zs is None:
        return None
    from .spectrum import merge_spectra

    merged_rows = []
    for flag in (1.0, -1.0):
        want = "positive" if flag > 0 else "negative"
        grp = [r for r in rows if r.get("ionization_mode") == want]
        if not grp:
            continue
        mm, ii = merge_spectra([(r["ms2_mzs"], r["ms2_normalized_intensities"]) for r in grp],
                               mz_tol=cfg.library.mz_tol)
        if mm.size == 0:
            continue
        ces: List[float] = []
        for r in grp:
            try:
                arr = np.atleast_1d(np.asarray(r.get("collision_energy_ev"), dtype=np.float64))
                arr = arr[np.isfinite(arr)]
                if arr.size:
                    ces.append(float(np.mean(arr)))
            except Exception:
                pass
        adducts = [r.get("adduct") for r in grp if r.get("adduct")]
        row = dict(grp[0])
        row.update({
            "ms2_mzs": mm,
            "ms2_normalized_intensities": ii,
            "precursor_mz": float(np.median([r["precursor_mz"] for r in grp])),
            "adduct": max(adducts, key=adducts.count) if adducts else grp[0].get("adduct"),
            "ionization_mode": want,
            "collision_energy_ev": float(np.mean(ces)) if ces else None,
        })
        merged_rows.append(row)
    zm = runner.logits(merged_rows) if merged_rows else None
    if zm is None:
        return np.asarray(zs, np.float32)
    return (0.5 * (np.asarray(zs, np.float32) + np.asarray(zm, np.float32))).astype(np.float32)


# ------------------------------------------------------------ gated merge
def merge(base: Sequence[str], base_keys: Sequence[str], pc: Sequence[str],
          pc_keys: Sequence[str], slots: Sequence[int], n: int = 25) -> List[str]:
    bk = set(base_keys)
    pcs = [s for s, k in zip(pc, pc_keys) if k not in bk]
    out: List[str] = []
    bi = pj = 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj])
            pj += 1
        elif bi < len(base):
            out.append(base[bi])
            bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj])
            pj += 1
    return out


def promote(base: Sequence[str], base_keys: Sequence[str], pc: Sequence[str],
            pc_keys: Sequence[str], slots: Sequence[int], n: int = 25) -> List[str]:
    usual = merge(base, base_keys, pc, pc_keys, slots, n=n)
    if not pc:
        return usual
    top = pc[0]
    return ([top] + [x for x in usual if x != top])[:n]


SLOTS_AGG = (1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24)
SLOTS_GENTLE = (3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25)


def finalize_list(base_smiles: Sequence[str], base_keys: Sequence[str],
                  lib_max: float, pc: Optional[dict], pcfg, n: int = 25
                  ) -> Tuple[List[str], dict]:
    """Library gate + slot interleave (+ confident promotion) for one molecule."""
    if not pc or not pc.get("pc"):
        return list(base_smiles)[:n] or ["CCO"], {"tag": "no_pc"}
    if lib_max >= float(pcfg.lib_tau):
        return list(base_smiles)[:n] or ["CCO"], {"tag": "untouched"}
    best = pc.get("best_pool_fz")
    top_fz = pc["fz_top"] if pc.get("fz_top") is not None else (pc["pc_fz"][0] if pc.get("pc_fz") else None)
    if top_fz is None or best is None or not np.isfinite(best):
        rel = 1e9
    else:
        rel = float(top_fz) - float(best)
    slots = SLOTS_AGG if rel > pcfg.rel_th else SLOTS_GENTLE
    S = pc.get("S")
    pop_top = float(pc.get("top_pop") or 0.0)
    if (S is not None and float(S) > pcfg.s_tau and pop_top >= pcfg.pop_tau) or (rel > pcfg.promote_rel):
        final = promote(base_smiles, base_keys, pc["pc"], pc["pc_keys"], slots, n=n)
        tag = "promoted"
    else:
        final = merge(base_smiles, base_keys, pc["pc"], pc["pc_keys"], slots, n=n)
        tag = "merged"
    if not final:
        final = ["CCO"]
    return final[:n], {"tag": tag, "rel": rel, "n_pc": len(pc["pc"])}
