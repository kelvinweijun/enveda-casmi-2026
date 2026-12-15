"""Direct spectrum-to-molecular-graph contrastive ranker.

Unlike fingerprint decoding, this model embeds the candidate's atom/bond graph
and learns a spectrum--structure compatibility score with same-formula hard
negatives. Fingerprint BCE remains as an auxiliary spectral objective.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


ATOM_TYPES = (6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 0)
HYBRID_TYPES = ("SP", "SP2", "SP3", "SP3D", "SP3D2", "UNSPECIFIED")
BOND_TYPES = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
NODE_FEATURES = len(ATOM_TYPES) + 7 + 5 + len(HYBRID_TYPES) + 5 + 2


def graph_from_smiles(smiles: str):
    """Return compact atom features, directed edges, and bond-type ids."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    node = np.zeros((mol.GetNumAtoms(), NODE_FEATURES), dtype=np.float32)
    off = 0
    for atom in mol.GetAtoms():
        z = int(atom.GetAtomicNum())
        node[atom.GetIdx(), off + (ATOM_TYPES.index(z) if z in ATOM_TYPES else len(ATOM_TYPES) - 1)] = 1
        off1 = off + len(ATOM_TYPES)
        node[atom.GetIdx(), off1 + min(atom.GetDegree(), 6)] = 1
        off2 = off1 + 7
        node[atom.GetIdx(), off2 + max(0, min(4, int(atom.GetFormalCharge()) + 2))] = 1
        off3 = off2 + 5
        hyb = str(atom.GetHybridization())
        node[atom.GetIdx(), off3 + (HYBRID_TYPES.index(hyb) if hyb in HYBRID_TYPES else 5)] = 1
        off4 = off3 + len(HYBRID_TYPES)
        node[atom.GetIdx(), off4 + min(int(atom.GetTotalNumHs()), 4)] = 1
        off5 = off4 + 5
        node[atom.GetIdx(), off5] = float(atom.GetIsAromatic())
        node[atom.GetIdx(), off5 + 1] = float(atom.IsInRing())
    edges, bond_ids = [], []
    for bond in mol.GetBonds():
        a, b = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
        bt = str(bond.GetBondType())
        bid = BOND_TYPES.index(bt) if bt in BOND_TYPES else 0
        edges.extend(((a, b), (b, a)))
        bond_ids.extend((bid, bid))
    edge_index = np.asarray(edges, dtype=np.int64).T if edges else np.zeros((2, 0), np.int64)
    return node, edge_index, np.asarray(bond_ids, dtype=np.int64)


def get_graph(key: str, smiles_by_key: Dict[str, str], cache: Dict[str, object]):
    if key not in cache:
        cache[key] = graph_from_smiles(smiles_by_key.get(key, ""))
    return cache[key]


def collate_graphs(keys: Sequence[str], smiles_by_key: Dict[str, str], cache: Dict[str, object], device):
    import torch

    unique = list(dict.fromkeys(keys))
    nodes, edges, bonds, batch_ids, kept = [], [], [], [], []
    offset = 0
    for key in unique:
        graph = get_graph(key, smiles_by_key, cache)
        if graph is None:
            continue
        x, e, b = graph
        nodes.append(x)
        bonds.append(b)
        edges.append(e + offset if e.size else e)
        batch_ids.append(np.full(len(x), len(kept), dtype=np.int64))
        offset += len(x)
        kept.append(key)
    if not kept:
        return [], None
    x = torch.as_tensor(np.concatenate(nodes), device=device, dtype=torch.float32)
    edge_index = torch.as_tensor(np.concatenate(edges, axis=1), device=device, dtype=torch.long)
    edge_type = torch.as_tensor(np.concatenate(bonds), device=device, dtype=torch.long)
    batch_index = torch.as_tensor(np.concatenate(batch_ids), device=device, dtype=torch.long)
    return kept, (x, edge_index, edge_type, batch_index, len(kept))


def build_graph_encoder(hidden: int = 128, layers: int = 3, dropout: float = 0.1):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class GraphEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.atom = nn.Linear(NODE_FEATURES, hidden)
            self.bond = nn.Embedding(len(BOND_TYPES), hidden)
            self.self_layers = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
            self.msg_layers = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
            self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
            self.dropout = nn.Dropout(dropout)
            self.proj = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden))

        def forward(self, x, edge_index, edge_type, batch_index, n_graphs):
            h = F.gelu(self.atom(x))
            if edge_index.numel():
                src, dst = edge_index
                for ws, wm, norm in zip(self.self_layers, self.msg_layers, self.norms):
                    msg = h[src] + self.bond(edge_type)
                    agg = torch.zeros_like(h).index_add_(0, dst, msg)
                    h = norm(h + self.dropout(F.gelu(ws(h) + wm(agg))))
            pooled = torch.zeros((n_graphs, h.shape[-1]), device=h.device, dtype=h.dtype)
            pooled.index_add_(0, batch_index, h)
            counts = torch.bincount(batch_index, minlength=n_graphs).to(h.dtype).clamp(min=1)
            return F.normalize(self.proj(pooled / counts[:, None]), dim=-1)

    return GraphEncoder()


def make_pair_model(cfg, hidden: int = 128, graph_layers: int = 3):
    import torch.nn as nn
    import torch.nn.functional as F

    from .fpnet import build_model

    class SpectrumGraphRanker(nn.Module):
        def __init__(self):
            super().__init__()
            self.spectrum = build_model(cfg)
            self.sproj = nn.Sequential(nn.Linear(2 * cfg.fpnet.d_model, hidden),
                                       nn.GELU(), nn.LayerNorm(hidden))
            self.graph = build_graph_encoder(hidden=hidden, layers=graph_layers,
                                             dropout=cfg.fpnet.dropout)

        def embed_spectrum(self, batch):
            f = self.spectrum.encode(batch["mz"], batch["inten"], batch["pad"],
                                     batch["prec"], batch["adduct"], batch["instr"],
                                     batch["ce"], batch["mode"])
            return F.normalize(self.sproj(f), dim=-1)

        def fingerprint_logits(self, batch):
            f = self.spectrum.encode(batch["mz"], batch["inten"], batch["pad"],
                                     batch["prec"], batch["adduct"], batch["instr"],
                                     batch["ce"], batch["mode"])
            return self.spectrum.head(f)

    return SpectrumGraphRanker()
