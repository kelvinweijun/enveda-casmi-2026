"""Channel 4: spectrum -> molecular fingerprint network (FPNet).

The network emits one logit per fingerprint bit.  Ranking a candidate is the
exact Bayes score ``f . z`` (bit pattern times log-odds), which is a far better
behaved ranking signal for a closed candidate pool than generating SMILES.

Training is self-supervised: the label is the candidate structure's own Morgan
fingerprint, so any labelled spectrum in train.parquet works, and the split must
be *identity disjoint* or the network simply memorises structures it has seen
(a point the discussion threads make repeatedly - a hold-out drawn naively from
train is recognised and gives meaningless local numbers).
"""
from __future__ import annotations

import math
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import Config
from .spectrum import peaks_for_model

ADDUCT_LIST = [
    "[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-", "[M+Cl]-", "[M]-",
    "[M+2H]2+", "[M-2H]-", "[2M+H]+", "[2M+Na]+", "[2M+NH4]+", "[2M-H]-", "[2M+K]+",
    "[2M+CH2O2-H]-", "[2M+C2H4O2-H]-", "[2M+Na-2H]-", "[M+Na-2H]-", "[M-H2O]+", "<unk>",
]
ADDUCT_IX = {a: i for i, a in enumerate(ADDUCT_LIST)}
INSTR_LIST = ["timsTOF", "Orbitrap", "QTOF", "IT", "other"]
INSTR_IX = {a: i for i, a in enumerate(INSTR_LIST)}


def instr_family(value) -> int:
    if value is None:
        return 4
    text = str(value).lower()
    if "timstof" in text:
        return 0
    if "orbitrap" in text or "qft" in text or "ftms" in text or "exactive" in text:
        return 1
    if "tof" in text:
        return 2
    if "trap" in text or "qq" in text:
        return 3
    return 4


def _ce(value) -> float:
    try:
        arr = np.atleast_1d(np.asarray(value, dtype=np.float64))
        arr = arr[np.isfinite(arr)]
        return float(np.mean(np.abs(arr))) if arr.size else 25.0
    except Exception:
        return 25.0


# --------------------------------------------------------------------- model
def build_model(cfg: Config):
    import torch
    import torch.nn as nn

    f = cfg.fpnet
    dim = f.d_model

    class SinEmb(nn.Module):
        def __init__(self, d, lo=-2.0, hi=3.2, power=1.0):
            super().__init__()
            n = d // 2
            wav = torch.pow(10.0, (hi - lo) * torch.pow(torch.linspace(0, 1, n), power) + lo)
            self.register_buffer("inv", (2 * math.pi) / wav)

        def forward(self, x):
            a = x.unsqueeze(-1) * self.inv
            return torch.cat([torch.sin(a), torch.cos(a)], -1)

    class Block(nn.Module):
        def __init__(self, d, h, drop):
            super().__init__()
            self.h = h
            self.n1 = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.o = nn.Linear(d, d)
            self.n2 = nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
            self.drop = nn.Dropout(drop)

        def forward(self, x, pad):
            B, N, D = x.shape
            y = self.n1(x)
            q, k, v = self.qkv(y).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
            mask = (~pad)[:, None, None, :]
            attn = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + self.drop(self.o(attn.transpose(1, 2).reshape(B, N, D)))
            return x + self.drop(self.ff(self.n2(x)))

    class FPNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.mz_emb = SinEmb(dim)
            self.nl_emb = SinEmb(dim)
            self.pk = nn.Linear(2 * dim + 1, dim)
            self.prec_emb = SinEmb(dim)
            self.ad = nn.Embedding(len(ADDUCT_LIST), dim)
            self.ins = nn.Embedding(len(INSTR_LIST), dim)
            self.gl = nn.Linear(dim + 3, dim)
            self.blocks = nn.ModuleList([Block(dim, f.heads, f.dropout) for _ in range(f.layers)])
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Sequential(nn.Linear(2 * dim, 2048), nn.GELU(), nn.Dropout(f.dropout),
                                      nn.Linear(2048, f.nbits))

        def encode(self, mz, inten, pad, prec, adduct, instr, ce, mode):
            B, N = mz.shape
            neutral_loss = (prec[:, None] - mz).clamp(min=0)
            peak = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(neutral_loss), inten.unsqueeze(-1)], -1))
            global_vec = self.gl(torch.cat([self.prec_emb(prec),
                                            (ce / 100.0).unsqueeze(-1),
                                            mode.unsqueeze(-1),
                                            torch.log1p(prec).unsqueeze(-1) / 10.0], -1)) \
                + self.ad(adduct) + self.ins(instr)
            x = torch.cat([global_vec.unsqueeze(1), peak], 1)
            pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], 1)
            for block in self.blocks:
                x = block(x, pad)
            x = self.norm(x)
            cls = x[:, 0]
            mask = (~pad[:, 1:]).float().unsqueeze(-1)
            mean = (x[:, 1:] * mask).sum(1) / mask.sum(1).clamp(min=1)
            return torch.cat([cls, mean], -1)

        def forward(self, mz, inten, pad, prec, adduct, instr, ce, mode):
            return self.head(self.encode(mz, inten, pad, prec, adduct, instr, ce, mode))

    return FPNet()


# ------------------------------------------------------------------- dataset
_FPDB: Dict[str, object] = {}
_FP_PACK_CACHE: Dict[Tuple[int, str], np.ndarray] = {}


def _fp_init(nbits: int) -> None:
    """Per-process RDKit generator - no closures cross the process boundary."""
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    _FPDB["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=nbits)
    _FPDB["nbits"] = nbits


def _fp_pack_one(smi):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None:
        return None
    bits = _FPDB["gen"].GetFingerprintAsNumPy(mol).astype(np.uint8)
    return np.packbits(bits)


def fingerprint_packed(smiles: Sequence[str], nbits: int, workers: int = 0) -> List[Optional[np.ndarray]]:
    """Packed uint8 rows (nbits/8 bytes each) - one Morgan r=2 fingerprint per SMILES."""
    from multiprocessing import Pool

    from .config import resolve_workers

    workers = resolve_workers(workers) if not workers or workers <= 0 else workers
    # Validate the native RDKit dependency in the parent before creating a
    # Pool. If an initializer raises in a child, multiprocessing may respawn
    # workers indefinitely and make a missing wheel look like a hung job.
    _fp_init(nbits)
    if workers > 1 and len(smiles) > 1000:
        with Pool(workers, initializer=_fp_init, initargs=(nbits,)) as pool:
            return pool.map(_fp_pack_one, list(smiles), chunksize=250)
    _fp_init(nbits)
    return [_fp_pack_one(s) for s in smiles]


def fingerprint_targets(smiles: Sequence[str], nbits: int) -> np.ndarray:
    """Unpacked float32 rows (None for unparseable SMILES)."""
    packed = fingerprint_packed(smiles, nbits)
    return [None if p is None else np.unpackbits(p, count=nbits).astype(np.float32)
            for p in packed]


def _collate(rows, nbits_targets: Optional[np.ndarray], cfg: Config):
    import torch

    max_peaks = cfg.fpnet.max_peaks
    B = len(rows)
    mz = np.zeros((B, max_peaks), np.float32)
    inten = np.zeros((B, max_peaks), np.float32)
    pad = np.ones((B, max_peaks), dtype=bool)
    prec = np.zeros(B, np.float32)
    adduct = np.zeros(B, np.int64)
    instr = np.zeros(B, np.int64)
    ce = np.zeros(B, np.float32)
    mode = np.zeros(B, np.float32)
    for i, row in enumerate(rows):
        a, b = peaks_for_model(row["ms2_mzs"], row["ms2_normalized_intensities"],
                               float(row["precursor_mz"]), max_peaks=max_peaks)
        n = min(len(a), max_peaks)
        if n:
            mz[i, :n] = a[:n]
            inten[i, :n] = b[:n]
            pad[i, :n] = False
        prec[i] = float(row["precursor_mz"])
        adduct[i] = ADDUCT_IX.get(row.get("adduct"), ADDUCT_IX["<unk>"])
        instr[i] = instr_family(row.get("instrument_type"))
        ce[i] = _ce(row.get("collision_energy_ev"))
        mode[i] = 1.0 if row.get("ionization_mode") == "positive" else -1.0
    batch = dict(mz=torch.as_tensor(mz), inten=torch.as_tensor(inten), pad=torch.as_tensor(pad),
                 prec=torch.as_tensor(prec), adduct=torch.as_tensor(adduct),
                 instr=torch.as_tensor(instr), ce=torch.as_tensor(ce), mode=torch.as_tensor(mode))
    if nbits_targets is not None:
        batch["target"] = torch.as_tensor(nbits_targets)
    return batch


def train_fpnet(cfg: Config, structures, train_parquet: Optional[str] = None,
                holdout_keys: Optional[set] = None, out_path: Optional[str] = None,
                source_holdout: Optional[str] = None, pairwise_weight: float = 0.0,
                pairwise_k: int = 4, pairwise_margin: float = 0.5,
                pairwise_hard_pool: int = 0,
                pairwise_hard_fraction: float = 0.75,
                pairwise_loss: str = "hinge",
                pairwise_temperature: float = 1.0,
                group_batch_size: int = 0, max_spectra_per_group: int = 8,
                max_val_spectra_per_key: int = 4) -> str:
    """Train FPNet on labelled spectra with optional source and formula holdouts.

    ``pairwise_weight`` adds a candidate-aware loss: the true structure's
    Morgan fingerprint must score above fingerprints for structures with the
    exact same molecular formula. These negatives are deliberately harder
    than random structures because precursor mass cannot distinguish them.
    When ``pairwise_hard_pool`` is positive, draw a pool of same-formula
    negatives and select its highest-scoring members under the current model
    for part of the pairwise loss. The remainder stays random to keep the
    training signal diverse. ``pairwise_loss='listwise'`` treats the true
    structure and sampled decoys as a single softmax choice set; ``'hinge'``
    retains the original independent margin loss.
    ``source_holdout`` evaluates on spectra from one ingest library while
    purging every spectrum for those identities from training.
    """
    import torch
    import torch.nn.functional as F

    fcfg = cfg.fpnet
    if pairwise_hard_pool < 0:
        raise ValueError("pairwise_hard_pool must be >= 0")
    if not 0.0 <= pairwise_hard_fraction <= 1.0:
        raise ValueError("pairwise_hard_fraction must be in [0, 1]")
    if pairwise_loss not in {"hinge", "listwise"}:
        raise ValueError("pairwise_loss must be 'hinge' or 'listwise'")
    if pairwise_temperature <= 0:
        raise ValueError("pairwise_temperature must be positive")
    if group_batch_size < 0 or max_spectra_per_group < 1:
        raise ValueError("group_batch_size must be >= 0 and max_spectra_per_group >= 1")
    train_parquet = train_parquet or cfg.paths.train
    from .library import structure_table

    if structures is None:
        structures = structure_table(train_parquet,
                                     cache=os.path.join(cfg.paths.artifacts, "structures.parquet"),
                                     workers=cfg.num_threads)

    import pyarrow.parquet as pq

    # -- pass A: metadata only, choose the training rows --------------------
    meta_columns = [
        "inchikey14", "precursor_mz", "adduct", "instrument_type",
        "ionization_mode", "collision_energy_ev",
    ]
    if source_holdout:
        meta_columns.append("ingest_lib")
    meta = pq.read_table(train_parquet, columns=meta_columns).to_pandas()
    meta["row_pos"] = np.arange(len(meta), dtype=np.int64)
    meta = meta.dropna(subset=["inchikey14"])
    key_by_ik = dict(zip(structures.inchikey14, structures.key))
    meta["key"] = meta.inchikey14.map(key_by_ik)
    meta = meta.dropna(subset=["key"])
    meta = meta.drop(columns=["inchikey14"])

    keys = np.array(sorted(meta.key.unique()), dtype=object)
    rng = np.random.RandomState(cfg.seed)
    rng.shuffle(keys)
    if holdout_keys:
        val_keys = np.array([k for k in keys if k in holdout_keys], dtype=object)
        train_keys = np.array([k for k in keys if k not in holdout_keys], dtype=object)
    elif source_holdout:
        val_keys = np.asarray(sorted(meta.loc[meta.ingest_lib == source_holdout, "key"].unique()), dtype=object)
        if val_keys.size == 0:
            raise ValueError(f"no structures found in source_holdout={source_holdout!r}")
        train_keys = np.asarray([k for k in keys if k not in set(val_keys.tolist())], dtype=object)
    else:
        n_val = max(1, int(len(keys) * fcfg.val_fraction))
        val_keys, train_keys = keys[:n_val], keys[n_val:]

    train_rows = meta[meta.key.isin(set(train_keys.tolist()))]
    if len(train_rows) > fcfg.max_train_spectra:
        train_rows = train_rows.sample(n=fcfg.max_train_spectra, random_state=cfg.seed)
    if source_holdout and not holdout_keys:
        val_rows = (meta[(meta.key.isin(set(val_keys.tolist()))) &
                         (meta.ingest_lib == source_holdout)]
                    .groupby("key", sort=False, group_keys=False)
                    .head(max(1, int(max_val_spectra_per_key))))
    else:
        val_rows = (meta[meta.key.isin(set(val_keys.tolist()))]
                    .drop_duplicates("key").head(2000))
    print(f"[fpnet] train {len(train_rows):,} spectra / {len(train_keys):,} structures, "
          f"val {len(val_rows):,}", flush=True)

    # -- pass B: stream ms2, keep only the selected rows --------------------
    selected = set(train_rows.row_pos.tolist()) | set(val_rows.row_pos.tolist())
    peaks: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    pf = pq.ParquetFile(train_parquet)
    start = 0
    stream_batch_size = max(256, int(os.environ.get("CASMI_FP_STREAM_BATCH", "32768")))
    for batch in pf.iter_batches(columns=["ms2_mzs", "ms2_normalized_intensities"],
                                 batch_size=stream_batch_size):
        view = batch.to_pandas()
        mzs = view.ms2_mzs.to_numpy()
        ints = view.ms2_normalized_intensities.to_numpy()
        for i in range(len(view)):
            pos = start + i
            if pos in selected:
                peaks[pos] = (mzs[i], ints[i])
        start += len(view)
        del view, mzs, ints

    def to_records(rows) -> List[dict]:
        recs = rows.to_dict("records")
        return [{**r, "ms2_mzs": peaks[r["row_pos"]][0],
                 "ms2_normalized_intensities": peaks[r["row_pos"]][1]} for r in recs]

    train_records = to_records(train_rows)
    val_records = to_records(val_rows)
    del meta, train_rows, val_rows, peaks

    smiles_by_key = dict(zip(structures.key, structures.normalized_smiles))
    formula_by_key = dict(zip(structures.key, structures.molecular_formula))
    formula_group_sets: Dict[str, set] = {}
    for key, formula in formula_by_key.items():
        if key and formula and smiles_by_key.get(key):
            formula_group_sets.setdefault(str(formula), set()).add(key)
    formula_groups: Dict[str, List[str]] = {
        formula: sorted(keys) for formula, keys in formula_group_sets.items()
    }

    # Keep same-formula decoys and the validation panels in the fingerprint cache.
    train_key_set = {r["key"] for r in train_records}
    val_key_set = {r["key"] for r in val_records}
    needed_key_set = train_key_set | val_key_set
    if pairwise_weight > 0 or source_holdout:
        panel_keys = set()
        if pairwise_weight > 0:
            panel_keys.update(train_key_set)
        if source_holdout:
            panel_keys.update(val_key_set)
        for key in panel_keys:
            formula = formula_by_key.get(key)
            if formula:
                needed_key_set.update(formula_groups.get(str(formula), ()))
    needed_keys = sorted(needed_key_set)
    cache_keys = [(fcfg.nbits, k) for k in needed_keys]
    missing = [k for k, ck in zip(needed_keys, cache_keys) if ck not in _FP_PACK_CACHE]
    if missing:
        new_packed = fingerprint_packed([smiles_by_key.get(k, "") or "" for k in missing],
                                        fcfg.nbits, workers=cfg.num_threads)
        _FP_PACK_CACHE.update({(fcfg.nbits, k): p for k, p in zip(missing, new_packed)
                               if p is not None})
    fp_cache: Dict[str, np.ndarray] = {
        k: _FP_PACK_CACHE[(fcfg.nbits, k)] for k in needed_keys
        if (fcfg.nbits, k) in _FP_PACK_CACHE
    }
    print(f"[fpnet] fingerprint cache: {len(fp_cache):,}/{len(needed_keys):,} structures", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=fcfg.lr)
    if group_batch_size > 0:
        steps_per_epoch = max(1, math.ceil(len({r["key"] for r in train_records}) / group_batch_size))
    else:
        steps_per_epoch = max(1, len(train_records) // fcfg.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, fcfg.epochs * steps_per_epoch))

    nbits = fcfg.nbits

    def batch_targets(recs: List[dict]):
        out, keep = [], []
        for i, r in enumerate(recs):
            p = fp_cache.get(r["key"])
            if p is None:
                continue
            keep.append(i)
            out.append(np.unpackbits(p, count=nbits).astype(np.float32))
        if not keep:
            return [], None
        return [recs[i] for i in keep], np.stack(out)

    def iterate(recs: List[dict], shuffle: bool):
        """Yield collated batches, optionally keeping each molecule's spectra together."""
        if group_batch_size > 0:
            by_key: Dict[str, List[dict]] = {}
            for row in recs:
                by_key.setdefault(row["key"], []).append(row)
            order = list(by_key)
            if shuffle:
                rng.shuffle(order)
            for start in range(0, len(order), group_batch_size):
                chunk = []
                for key in order[start:start + group_batch_size]:
                    rows_for_key = by_key[key]
                    if len(rows_for_key) > max_spectra_per_group:
                        selected_ix = rng.choice(len(rows_for_key), size=max_spectra_per_group,
                                                 replace=False)
                        chunk.extend(rows_for_key[int(i)] for i in selected_ix)
                    else:
                        chunk.extend(rows_for_key)
                keep_recs, targets = batch_targets(chunk)
                if targets is None:
                    continue
                batch = _collate(keep_recs, targets, cfg)
                batch["keys"] = [r["key"] for r in keep_recs]
                yield batch
            return

        order = np.arange(len(recs))
        if shuffle:
            rng.shuffle(order)
        for start in range(0, len(order), fcfg.batch_size):
            chunk = [recs[i] for i in order[start:start + fcfg.batch_size]]
            keep_recs, targets = batch_targets(chunk)
            if targets is None:
                continue
            batch = _collate(keep_recs, targets, cfg)
            batch["keys"] = [r["key"] for r in keep_recs]
            yield batch

    step = 0
    for epoch in range(fcfg.epochs):
        model.train()
        losses = []
        for batch in iterate(train_records, True):
            pred = model(batch["mz"].to(device), batch["inten"].to(device), batch["pad"].to(device),
                         batch["prec"].to(device), batch["adduct"].to(device),
                         batch["instr"].to(device), batch["ce"].to(device), batch["mode"].to(device))
            targets = batch["target"].to(device)
            loss = F.binary_cross_entropy_with_logits(pred, targets)
            if pairwise_weight > 0 and pairwise_k > 0:
                if group_batch_size > 0:
                    query_keys = list(dict.fromkeys(batch["keys"]))
                    query_rows = [[i for i, key in enumerate(batch["keys"]) if key == qkey]
                                  for qkey in query_keys]
                    query_pred = torch.stack([pred[ix].mean(0) for ix in query_rows])
                    query_targets = torch.stack([targets[ix[0]] for ix in query_rows])
                else:
                    query_keys = batch["keys"]
                    query_pred = pred
                    query_targets = targets
                pair_rows, neg_packed = [], []
                pred_for_mining = (query_pred.detach().float().cpu().numpy()
                                   if pairwise_hard_pool > 0 else None)
                hard_k = min(pairwise_k, max(0, int(round(pairwise_k * pairwise_hard_fraction))))
                for row_ix, key in enumerate(query_keys):
                    formula = formula_by_key.get(key)
                    group = formula_groups.get(str(formula), ()) if formula else ()
                    # A source-held-out identity may exist in the global
                    # formula lookup for validation, but it must never become
                    # a training negative. This keeps the fold identity-pure.
                    choices = [neg for neg in group if neg != key and neg not in val_key_set
                               and neg in fp_cache]
                    if not choices:
                        continue
                    if pairwise_hard_pool > 0 and hard_k > 0:
                        pool_n = min(len(choices), max(pairwise_k, pairwise_hard_pool))
                        pool_ix = rng.choice(len(choices), size=pool_n, replace=False)
                        pool_keys = [choices[int(i)] for i in pool_ix]
                        pool_packed = np.stack([fp_cache[k] for k in pool_keys])
                        pool_bits = np.unpackbits(pool_packed, axis=1, count=nbits).astype(np.float32)
                        pool_scores = pool_bits @ pred_for_mining[row_ix]
                        take_hard = min(hard_k, pool_n)
                        hard_ix = np.argpartition(pool_scores, pool_n - take_hard)[-take_hard:]
                        remaining_ix = np.setdiff1d(np.arange(pool_n), hard_ix, assume_unique=False)
                        random_k = pairwise_k - len(hard_ix)
                        if random_k > 0:
                            random_pool = remaining_ix if len(remaining_ix) else np.arange(pool_n)
                            random_ix = rng.choice(random_pool, size=random_k,
                                                   replace=len(random_pool) < random_k)
                            selected_ix = np.concatenate([hard_ix, random_ix])
                        else:
                            selected_ix = hard_ix
                        selected_neg = [pool_keys[int(i)] for i in selected_ix]
                    else:
                        replace = len(choices) < pairwise_k
                        selected_neg = rng.choice(choices, size=pairwise_k, replace=replace)
                    pair_rows.append(row_ix)
                    neg_packed.append(np.stack([fp_cache[str(k)] for k in selected_neg]))
                if pair_rows:
                    neg_bits = np.unpackbits(np.stack(neg_packed), axis=2,
                                             count=nbits).astype(np.float32)
                    neg_bits_t = torch.as_tensor(neg_bits, device=device)
                    rows_t = torch.as_tensor(pair_rows, dtype=torch.long, device=device)
                    delta = query_targets[rows_t, None, :] - neg_bits_t
                    denom = delta.abs().sum(-1).sqrt().clamp(min=1.0)
                    pair_scores = (query_pred[rows_t, None, :] * delta).sum(-1) / denom
                    if pairwise_loss == "listwise":
                        # Treat the true structure and sampled same-formula
                        # decoys as a single choice set. The log-sum-exp loss
                        # emphasizes the most plausible wrong isomers.
                        negative_logits = (float(pairwise_margin) - pair_scores) / float(pairwise_temperature)
                        true_logits = torch.zeros((len(pair_rows), 1), device=device,
                                                  dtype=negative_logits.dtype)
                        pair_loss = torch.logsumexp(
                            torch.cat((true_logits, negative_logits), dim=1), dim=1).mean()
                    else:
                        pair_loss = F.softplus(float(pairwise_margin) - pair_scores).mean()
                    loss = loss + float(pairwise_weight) * pair_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
            step += 1
        print(f"[fpnet] epoch {epoch + 1}/{fcfg.epochs} loss {np.mean(losses):.4f}", flush=True)

    val_hits = _validate(model, val_records, fp_cache, cfg, device)
    print(f"[fpnet] val bitwise hit-rate {val_hits:.4f}", flush=True)
    formula_report = None
    if source_holdout and not holdout_keys:
        formula_report = _validate_formula_mrr(model, val_records, fp_cache,
                                               formula_by_key, formula_groups, cfg, device)
        print("[fpnet] source-held-out formula panel: " +
              json.dumps(formula_report, sort_keys=True), flush=True)

    out_path = out_path or os.path.join(cfg.paths.artifacts, "fpnet.pt")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save({"model": model.state_dict(), "nbits": fcfg.nbits, "d": fcfg.d_model,
                "layers": fcfg.layers, "heads": fcfg.heads, "dropout": fcfg.dropout,
                "step": step, "val_hit": val_hits, "pairwise_weight": float(pairwise_weight),
                "pairwise_k": int(pairwise_k), "pairwise_margin": float(pairwise_margin),
                "pairwise_hard_pool": int(pairwise_hard_pool),
                "pairwise_hard_fraction": float(pairwise_hard_fraction),
                "pairwise_loss": pairwise_loss,
                "pairwise_temperature": float(pairwise_temperature),
                "group_batch_size": int(group_batch_size),
                "max_spectra_per_group": int(max_spectra_per_group),
                "source_holdout": source_holdout, "formula_report": formula_report}, out_path)
    print(f"[fpnet] saved {out_path}", flush=True)
    return out_path


def _validate(model, val_records: List[dict], fp_cache: Dict[str, np.ndarray],
              cfg: Config, device) -> float:
    import torch

    if len(val_records) == 0:
        return float("nan")
    model.eval()
    hits, total = 0.0, 0.0
    nbits = cfg.fpnet.nbits
    with torch.no_grad():
        for start in range(0, len(val_records), 256):
            rows = val_records[start:start + 256]
            packed = [fp_cache.get(r["key"]) for r in rows]
            keep = [i for i, p in enumerate(packed) if p is not None]
            if not keep:
                continue
            rows = [rows[i] for i in keep]
            targets = np.stack([np.unpackbits(packed[i], count=nbits).astype(np.float32)
                                for i in keep])
            batch = _collate(rows, targets, cfg)
            pred = model(batch["mz"].to(device), batch["inten"].to(device), batch["pad"].to(device),
                         batch["prec"].to(device), batch["adduct"].to(device), batch["instr"].to(device),
                         batch["ce"].to(device), batch["mode"].to(device)).cpu()
            prob = torch.sigmoid(pred).numpy()
            hits += float(((prob > 0.5) == targets).mean())
            total += 1
    return hits / max(total, 1)


def _validate_formula_mrr(model, val_records: List[dict], fp_cache: Dict[str, np.ndarray],
                          formula_by_key: Dict[str, str],
                          formula_groups: Dict[str, List[str]],
                          cfg: Config, device) -> dict:
    """Rank source-held-out truths only against exact-formula structures.

    This panel metric isolates connectivity discrimination from precursor-mass
    filtering. All spectra for a molecule are combined by averaging the
    predicted bit logits before candidate scoring.
    """
    import torch

    if not val_records:
        return {"molecules": 0, "formula_mrr": float("nan"), "top1": float("nan"),
                "hit25": float("nan")}
    model.eval()
    logits_by_key: Dict[str, List[np.ndarray]] = {}
    nbits = cfg.fpnet.nbits
    with torch.no_grad():
        for start in range(0, len(val_records), 128):
            rows = val_records[start:start + 128]
            batch = _collate(rows, None, cfg)
            pred = model(batch["mz"].to(device), batch["inten"].to(device),
                         batch["pad"].to(device), batch["prec"].to(device),
                         batch["adduct"].to(device), batch["instr"].to(device),
                         batch["ce"].to(device), batch["mode"].to(device)).cpu().numpy()
            for row, scores in zip(rows, pred):
                logits_by_key.setdefault(row["key"], []).append(scores.astype(np.float32))

    ranks = []
    ranks_by_key = {}
    for key, score_list in logits_by_key.items():
        formula = formula_by_key.get(key)
        candidates = sorted(k for k in formula_groups.get(str(formula), ()) if k in fp_cache)
        if key not in candidates or len(candidates) < 2:
            continue
        packed = np.stack([fp_cache[k] for k in candidates])
        bits = np.unpackbits(packed, axis=1, count=nbits).astype(np.float32)
        query = np.mean(np.stack(score_list), axis=0)
        candidate_scores = bits @ query
        true_index = candidates.index(key)
        truth_score = candidate_scores[true_index]
        # Stable tie handling by sorted key makes exact fingerprint collisions
        # reproducible across machines.
        rank = 1 + int(np.sum(candidate_scores > truth_score + 1e-9))
        rank += int(np.sum(np.isclose(candidate_scores[:true_index], truth_score,
                                      rtol=0.0, atol=1e-9)))
        ranks.append(rank)
        ranks_by_key[key] = rank

    if not ranks:
        return {"molecules": 0, "formula_mrr": float("nan"), "top1": float("nan"),
                "hit25": float("nan")}
    rank_array = np.asarray(ranks, dtype=np.int32)
    return {"molecules": int(len(rank_array)),
            "formula_mrr": float(np.mean(1.0 / rank_array)),
            "top1": float(np.mean(rank_array == 1)),
            "hit25": float(np.mean(rank_array <= 25)),
            "median_rank": float(np.median(rank_array)),
            "ranks_by_key": ranks_by_key}


# ----------------------------------------------------------------- inference
def torch_no_grad():
    """Decorator that only touches torch when the wrapped method actually runs.

    Deferring the import matters on Windows: spawned worker processes unpickle
    functions from this module, and importing torch during worker bootstrap
    fails with WinError 1114 (shm.dll) once the parent already loaded it.
    """
    from functools import wraps

    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            import torch

            with torch.no_grad():
                return fn(*args, **kwargs)
        return wrapper

    return deco


class FPNetRunner:
    """Loads one or more checkpoints and returns per-molecule fingerprint logits."""

    def __init__(self, cfg: Config, checkpoints: Optional[Sequence[str]] = None):
        import torch

        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        checkpoints = list(checkpoints or self._discover(cfg.fpnet.checkpoint,
                                                         cfg.paths.artifacts))
        self.models = []
        for path in checkpoints:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            local = Config()
            local.fpnet.nbits = ck["nbits"]
            local.fpnet.d_model = ck["d"]
            local.fpnet.layers = ck["layers"]
            local.fpnet.heads = ck.get("heads", cfg.fpnet.heads)
            local.fpnet.dropout = ck.get("dropout", cfg.fpnet.dropout)
            model = build_model(local)
            model.load_state_dict(ck["model"])
            model.to(self.device).eval()
            self.models.append(model)
        self.nbits = checkpoints and ck["nbits"] or cfg.fpnet.nbits

    @staticmethod
    def _discover(pattern: Optional[str], artifacts_dir: str = "") -> List[str]:
        import glob

        if pattern:
            if os.path.exists(pattern):
                return [pattern]
            return sorted(glob.glob(pattern, recursive=True))
        if artifacts_dir:
            return sorted(glob.glob(os.path.join(artifacts_dir, "fpnet*.pt")))
        return []

    @property
    def available(self) -> bool:
        return bool(self.models)

    @torch_no_grad()
    def logits(self, rows: List[dict]) -> Optional[np.ndarray]:
        if not self.models or not rows:
            return None
        import torch

        batch = _collate(rows, None, self.cfg)
        outs = []
        for model in self.models:
            pred = model(batch["mz"].to(self.device), batch["inten"].to(self.device),
                         batch["pad"].to(self.device), batch["prec"].to(self.device),
                         batch["adduct"].to(self.device), batch["instr"].to(self.device),
                         batch["ce"].to(self.device), batch["mode"].to(self.device))
            outs.append(pred.float().mean(0).detach().cpu().numpy())
        return np.mean(outs, axis=0)
