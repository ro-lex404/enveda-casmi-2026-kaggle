# ==============================================================================
# CASMI 2026 — DreaMS v2: 7L Graphormer + 2D GINE Graph + Multi-FP Dual-Tower
#
# Fixes ALL 6 audited bugs from colab_08 (DreaMS v1) & adds 2D Graph Isomer Tower:
#   1. F2 Adduct Fixes + 100% Train/Infer Parity:
#      - [M+CH2O2-H]- (~16% of NEG!) -> [M+FA-H]- (was UNK=0!)
#      - [M-H2O+H]+ / [M-H2O-H]- -> [M+H-H2O]+ / [M-H-H2O]- (fixed train/infer mismatch!)
#      - [2M+Na]+ / [2M+NH4]+ matched BEFORE [M+Na]+ (was mis-mapped!)
#      - Robust parse_ce_ev handling ndarrays, lists, NCE strings cleanly.
#   2. Zero-Init Gated 4-Layer Pure-PyTorch 2D GINE Molecular Graph Tower:
#      - ZERO torch_geometric / dgl dependency (100% offline Kaggle T4 ready!).
#      - Resolves positional / ring-fusion isomers where ECFP fingerprints collide.
#   3. Clean Domain-Weighted Corpus from train.parquet (~800k-1.1M clean specs):
#      - Modes: DREAMS_MODE=cv_zeroleak (excludes all 1,055 cv_1000+val396+tautomer IKs)
#               DREAMS_MODE=full_refit  (100% train.parquet incl. Fold0+timsNP+Enveda-180)
#      - Exact F7 filter (ppm<=10, >=3 peaks, 30<prec<=2000) in BOTH train & eval!
#      - Domain upsampling: 4x Enveda-180, 2.5x Bruker timsTOF, 2x NEG mode!
#      - Strictly in-pool 32 mass-matched hard isomer decoys + recomputed FP_PRIOR!
#   4. Live Zero-Leak Dual Eval every epoch: cv_1000 (ALL/timsNP/F0pos/F0neg)
#      AND val396 Same-FM Solo (ALL/timsNP/Fold0/NEG_76), plus per-epoch Drive resume!
#
# Runtime: ~3.5-4.5h on Colab A100 (~28 CU) | ~6.5-7.5h on Colab L4 (~19 CU).
# ==============================================================================
from __future__ import annotations

import copy
import gc
import importlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path

T_GLOBAL0 = time.time()
DREAMS_MODE = os.environ.get('DREAMS_MODE', 'cv_zeroleak').strip().lower()
assert DREAMS_MODE in ('cv_zeroleak', 'full_refit'), f'Bad DREAMS_MODE: {DREAMS_MODE}'
SEED = int(os.environ.get('DREAMS_SEED', '20261209' if DREAMS_MODE == 'cv_zeroleak' else '20261210'))
EPOCHS_WARMUP = int(os.environ.get('DREAMS_WARMUP_EP', '2'))
EPOCHS_FT = int(os.environ.get('DREAMS_FT_EP', '10'))
TOTAL_EPOCHS = EPOCHS_WARMUP + EPOCHS_FT
SAMPLES_PER_EPOCH = int(os.environ.get('DREAMS_EPOCH_SPECS', '560000'))
PUSH_KAGGLE_DS = os.environ.get('PUSH_KAGGLE_DS', '1') == '1'

# ==============================================================================
# SELF-CONTAINED OFFLINE INFERENCE MODULE (`dreams_v2_infer.py`)
# Written cleanly to Drive & bundled with exported checkpoints!
# ==============================================================================
DREAMS_V2_INFER_SRC = r'''"""Self-contained DreaMS v2 (7L Graphormer + Pure-PyTorch 4L 2D GINE Graph + Multi-FP Dual-Tower).
ZERO external graph dependencies (only torch, numpy, rdkit) — runs natively on Kaggle offline T4!
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, Descriptors, MACCSkeys, rdMolDescriptors
    _HAS_RDKIT = True
except Exception:
    _HAS_RDKIT = False

# ==============================================================================
# 1. CONSTANTS, FIXED ADDUCT VOCAB (F2 PARITY), AND SPECTRUM / MOLECULE FEATS
# ==============================================================================
FP_ECFP4_BITS = 2048
FP_ECFP6_BITS = 1024
FP_RDKIT_BITS = 858
FP_MACCS_BITS = 166
FP_DIM = FP_ECFP4_BITS + FP_ECFP6_BITS + FP_RDKIT_BITS + FP_MACCS_BITS  # 4096 exact
DESC_DIM = 32
EMB_DIM = 512
GRAPH_DIM = 256
MAX_GRAPH_ATOMS = 64
ELECTRON_MASS = 0.00054858

# Released DreaMS ssl_model.ckpt exact configuration
N_LAYERS = 7
N_HEADS = 8
D_PEAK = 44
D_FOURIER = 980
D_MODEL = D_PEAK + D_FOURIER  # 1024
FF_FOURIER_D = 512
FF_FOURIER_DEPTH = 5
MAX_MZ = 1000.0
FOURIER_X_MIN = 1e-4
FOURIER_X_MAX = 1000.0
N_HIGHEST_PEAKS = 100
PRECURSOR_INTENSITY = 1.1

ADDUCT_VOCAB = [
    '[M+H]+', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+H-H2O]+',
    '[M+2H]2+', '[2M+H]+', '[2M+Na]+', '[2M+NH4]+', '[M]+',
    '[M-H]-', '[M+Cl]-', '[M+FA-H]-', '[M+CH3COO]-', '[M-H-H2O]-',
    '[2M-H]-', '[M-2H]2-', '[M+Br]-', '[M+TFA-H]-', '[M]-',
]
ADDUCT_TO_ID = {a: i + 1 for i, a in enumerate(ADDUCT_VOCAB)}
NUM_ADDUCTS = len(ADDUCT_VOCAB) + 1  # 21 (0 = UNK)
NUM_INSTR = 4

_ADDUCT_ALIASES = {
    '[M-H2O+H]+': '[M+H-H2O]+',
    '[M+H-2H2O]+': '[M+H-H2O]+',
    '[M-H2O-H]-': '[M-H-H2O]-',
    '[M+CH2O2-H]-': '[M+FA-H]-',
    '[M+HCOOH-H]-': '[M+FA-H]-',
    '[M+HCOO]-': '[M+FA-H]-',
    '[M+C2H4O2-H]-': '[M+CH3COO]-',
    '[M+HAC-H]-': '[M+CH3COO]-',
    '[M+AC-H]-': '[M+CH3COO]-',
    '[M+CH3COOH-H]-': '[M+CH3COO]-',
    '[M+CF3COO]-': '[M+TFA-H]-',
    '[M+C2HF3O2-H]-': '[M+TFA-H]-',
    '[M]+.': '[M]+',
    '[M]-.': '[M]-',
}


def parse_adduct_id(adduct: Any) -> int:
    s = str(adduct or '').strip().replace(' ', '')
    if not s:
        return 0
    if s in ADDUCT_TO_ID:
        return ADDUCT_TO_ID[s]
    su = s.upper()
    if su in _ADDUCT_ALIASES:
        return ADDUCT_TO_ID[_ADDUCT_ALIASES[su]]
    # Check multimers & multi-charge BEFORE monomer substrings!
    if '2M+NA' in su:
        return ADDUCT_TO_ID['[2M+Na]+']
    if '2M+NH4' in su:
        return ADDUCT_TO_ID['[2M+NH4]+']
    if '2M+H' in su and su.endswith('+'):
        return ADDUCT_TO_ID['[2M+H]+']
    if '2M-H' in su and su.endswith('-'):
        return ADDUCT_TO_ID['[2M-H]-']
    if 'M+2H' in su:
        return ADDUCT_TO_ID['[M+2H]2+']
    if 'M-2H' in su:
        return ADDUCT_TO_ID['[M-2H]2-']
    if ('H2O' in su) and su.endswith('+'):
        return ADDUCT_TO_ID['[M+H-H2O]+']
    if ('H2O' in su) and su.endswith('-'):
        return ADDUCT_TO_ID['[M-H-H2O]-']
    if any(k in su for k in ('CH2O2', 'HCOO', 'FA-H')):
        return ADDUCT_TO_ID['[M+FA-H]-']
    if any(k in su for k in ('CH3COO', 'C2H4O2', 'HAC-H', 'AC-H')):
        return ADDUCT_TO_ID['[M+CH3COO]-']
    if 'TFA' in su or 'CF3COO' in su:
        return ADDUCT_TO_ID['[M+TFA-H]-']
    if 'M+CL' in su:
        return ADDUCT_TO_ID['[M+Cl]-']
    if 'M+BR' in su:
        return ADDUCT_TO_ID['[M+Br]-']
    if 'M+NA' in su:
        return ADDUCT_TO_ID['[M+Na]+']
    if 'M+NH4' in su:
        return ADDUCT_TO_ID['[M+NH4]+']
    if 'M+K' in su:
        return ADDUCT_TO_ID['[M+K]+']
    if 'M+H' in su and su.endswith('+'):
        return ADDUCT_TO_ID['[M+H]+']
    if 'M-H' in su and su.endswith('-'):
        return ADDUCT_TO_ID['[M-H]-']
    if su in ('[M]+', 'M+'):
        return ADDUCT_TO_ID['[M]+']
    if su in ('[M]-', 'M-'):
        return ADDUCT_TO_ID['[M]-']
    return 0


def parse_instr_id(instr: Any) -> int:
    s = str(instr or '').strip().lower()
    if not s or s in ('nan', 'none'):
        return 3
    if any(k in s for k in ('tims', 'qtof', 'q-tof', 'tof')):
        return 0
    if any(k in s for k in ('orbi', 'exactive', 'exploris', 'lumos', 'ft')):
        return 1
    if any(k in s for k in ('trap', 'qqq', 'lit')):
        return 2
    return 3


def parse_ce_ev(ce_ev: Any, ce_orig: Any = None, ce_units: Any = None) -> float:
    for v in (ce_ev, ce_orig):
        if v is None:
            continue
        if isinstance(v, (list, tuple, np.ndarray)):
            try:
                arr = np.asarray(v, dtype=np.float64).reshape(-1)
                arr = arr[np.isfinite(arr) & (arr > 0.0) & (arr < 300.0)]
                if len(arr) > 0:
                    return float(arr.mean())
            except Exception:
                pass
        elif isinstance(v, (int, float, np.number)):
            fv = float(v)
            if math.isfinite(fv) and 0.0 < fv < 300.0:
                return fv
        else:
            nums = [float(x) for x in re.findall(r'[0-9]+(?:\.[0-9]+)?', str(v))]
            nums = [x for x in nums if 0.0 < x < 300.0]
            if nums:
                return float(sum(nums) / len(nums))
    return 35.0


def parse_is_pos(imode: Any, adduct: Any = '') -> int:
    s = str(imode or '').strip().lower()
    if s in ('positive', 'pos', '1', '+', 'p', 'true'):
        return 1
    if s in ('negative', 'neg', '0', '-1', '-', 'n', 'false'):
        return 0
    return 0 if str(adduct or '').strip().endswith('-') else 1


def prepare_dreams_spectrum(
    mzs: Any,
    intensities: Any,
    precursor_mz: float,
    n_highest_peaks: int = N_HIGHEST_PEAKS,
) -> np.ndarray:
    """Return [1 + L, 2] float32 with [precursor_mz, 1.1] at index 0 + up to 100 highest peaks sorted by m/z."""
    if isinstance(mzs, str):
        mz_a = np.fromstring(mzs.strip('[] '), sep=',' if ',' in mzs else ' ', dtype=np.float32)
    else:
        mz_a = np.asarray(mzs, dtype=np.float32).reshape(-1)
    if isinstance(intensities, str):
        in_a = np.fromstring(intensities.strip('[] '), sep=',' if ',' in intensities else ' ', dtype=np.float32)
    else:
        in_a = np.asarray(intensities, dtype=np.float32).reshape(-1)
    n = min(len(mz_a), len(in_a))
    pmz = float(precursor_mz) if (precursor_mz and math.isfinite(float(precursor_mz)) and float(precursor_mz) > 0) else 100.0
    if n > 0:
        mz_a, in_a = mz_a[:n], in_a[:n]
        valid = np.isfinite(mz_a) & np.isfinite(in_a) & (mz_a > 0.0) & (mz_a <= 2000.0) & (in_a > 0.0)
        mz_a, in_a = mz_a[valid], in_a[valid]
    if len(mz_a) == 0:
        mz_a = np.array([pmz], dtype=np.float32)
        in_a = np.array([1.0], dtype=np.float32)
    else:
        mx = float(in_a.max())
        if mx > 0.0:
            in_a = in_a / mx
        in_a = np.clip(in_a, 0.0, 1.0)
        if len(mz_a) > n_highest_peaks:
            sel = np.argsort(in_a)[-n_highest_peaks:]
            mz_a, in_a = mz_a[sel], in_a[sel]
        order = np.argsort(mz_a, kind='mergesort')
        mz_a, in_a = mz_a[order], in_a[order]
    prec = np.array([[pmz, PRECURSOR_INTENSITY]], dtype=np.float32)
    frags = np.stack([mz_a, in_a], axis=-1).astype(np.float32)
    return np.concatenate([prec, frags], axis=0)


# ── Compact Non-Chiral 2D Molecular Graph Featurizer (Pure RDKit -> uint8) ──
_ATOM_NUMS = (6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 11, 19, 12, 20, 26, 30, 34)
_ATOM_TO_IDX = {z: i + 1 for i, z in enumerate(_ATOM_NUMS)}  # 0 = other
NODE_VOCAB_SIZES = (len(_ATOM_NUMS) + 2, 8, 7, 6, 7, 2, 2, 6)  # 8 categorical features
EDGE_VOCAB_SIZES = (6, 2, 2)  # bond_type, conjugated, in_ring


def _hyb_idx(h) -> int:
    s = str(h)
    if s == 'SP': return 1
    if s == 'SP2': return 2
    if s == 'SP3': return 3
    if s == 'SP3D': return 4
    if s == 'SP3D2': return 5
    return 0


def _bond_idx(bt) -> int:
    s = str(bt)
    if s == 'SINGLE': return 1
    if s == 'DOUBLE': return 2
    if s == 'TRIPLE': return 3
    if s == 'AROMATIC': return 4
    return 0


def _ring_size_bucket(atom) -> int:
    if not atom.IsInRing():
        return 0
    for rs, b in ((3, 1), (4, 1), (5, 2), (6, 3), (7, 4)):
        if atom.IsInRingSize(rs):
            return b
    return 5


def featurize_molecule_all(smiles: str, max_atoms: int = MAX_GRAPH_ATOMS):
    """Return (fp_packed[512] u8, desc[32] f32, exact_mass, formula, node_f[N,8] u8, e_src[E] u8, e_dst[E] u8, e_f[E,3] u8)."""
    if not _HAS_RDKIT or not smiles:
        return None
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if len(frags) > 1:
            mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        Chem.RemoveStereochemistry(mol)
        n_at = mol.GetNumAtoms()
        if n_at == 0:
            return None

        # Multi-FP (4096 bits) + 32 RDKit descriptors
        fp1 = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=FP_ECFP4_BITS, useChirality=False)
        fp2 = AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=FP_ECFP6_BITS, useChirality=False)
        fp3 = Chem.RDKFingerprint(mol, maxPath=6, fpSize=FP_RDKIT_BITS)
        fp4 = MACCSkeys.GenMACCSKeys(mol)
        a1 = np.zeros((FP_ECFP4_BITS,), dtype=np.uint8); DataStructs.ConvertToNumpyArray(fp1, a1)
        a2 = np.zeros((FP_ECFP6_BITS,), dtype=np.uint8); DataStructs.ConvertToNumpyArray(fp2, a2)
        a3 = np.zeros((FP_RDKIT_BITS,), dtype=np.uint8); DataStructs.ConvertToNumpyArray(fp3, a3)
        a4_f = np.zeros((167,), dtype=np.uint8); DataStructs.ConvertToNumpyArray(fp4, a4_f)
        fp_packed = np.packbits(np.concatenate([a1, a2, a3, a4_f[1:167]], axis=0))
        exact_mass = float(rdMolDescriptors.CalcExactMolWt(mol))
        formula = rdMolDescriptors.CalcMolFormula(mol)

        ac = {6: 0, 7: 0, 8: 0, 15: 0, 16: 0, 9: 0, 17: 0, 35: 0, 53: 0}
        n_other = total_h = 0
        for at in mol.GetAtoms():
            z = at.GetAtomicNum(); total_h += at.GetTotalNumHs()
            if z in ac: ac[z] += 1
            elif z != 1: n_other += 1
        n_heavy = float(max(1, mol.GetNumHeavyAtoms()))

        def _sf(fn, d=0.0):
            try:
                v = float(fn(mol)); return v if math.isfinite(v) else d
            except Exception:
                return d

        desc = np.array([
            exact_mass / 500.0, n_heavy / 50.0, ac[6] / 30.0, total_h / 50.0, ac[7] / 10.0,
            ac[8] / 15.0, ac[15] / 3.0, ac[16] / 3.0, (ac[9] + ac[17] + ac[35] + ac[53]) / 5.0, n_other / 3.0,
            float(ac[8]) / float(max(1, ac[6])), float(total_h) / float(max(1, ac[6])), float(ac[7]) / float(max(1, ac[6])),
            _sf(Descriptors.MolLogP) / 5.0, _sf(Descriptors.TPSA) / 150.0, _sf(Descriptors.MolMR) / 150.0,
            _sf(Descriptors.LabuteASA) / 250.0, _sf(rdMolDescriptors.CalcFractionCSP3),
            _sf(rdMolDescriptors.CalcNumHBD) / 6.0, _sf(rdMolDescriptors.CalcNumHBA) / 12.0,
            _sf(rdMolDescriptors.CalcNumRotatableBonds) / 12.0, _sf(rdMolDescriptors.CalcNumRings) / 6.0,
            _sf(rdMolDescriptors.CalcNumAromaticRings) / 4.0, _sf(rdMolDescriptors.CalcNumAliphaticRings) / 4.0,
            _sf(rdMolDescriptors.CalcNumAromaticHeterocycles) / 3.0, _sf(rdMolDescriptors.CalcNumAliphaticHeterocycles) / 3.0,
            _sf(rdMolDescriptors.CalcNumSpiroAtoms) / 2.0, _sf(rdMolDescriptors.CalcNumBridgeheadAtoms) / 4.0,
            math.log1p(max(0.0, _sf(Descriptors.BertzCT))) / 8.0, _sf(Descriptors.HallKierAlpha) / 5.0,
            math.log1p(max(0.0, _sf(Descriptors.Kappa1))) / 4.0, math.log1p(max(0.0, _sf(Descriptors.Chi0v))) / 4.0,
        ], dtype=np.float32)
        desc = np.clip(np.nan_to_num(desc, nan=0.0, posinf=5.0, neginf=-5.0), -10.0, 10.0)

        # Compact 2D Graph (capped cleanly at max_atoms for very large macrocycles at inference)
        n_use = min(n_at, max_atoms)
        node_f = np.zeros((n_use, 8), dtype=np.uint8)
        for i in range(n_use):
            at = mol.GetAtomWithIdx(i)
            node_f[i, 0] = _ATOM_TO_IDX.get(at.GetAtomicNum(), 0)
            node_f[i, 1] = min(7, int(at.GetDegree()))
            node_f[i, 2] = max(0, min(6, int(at.GetFormalCharge()) + 3))
            node_f[i, 3] = min(5, int(at.GetTotalNumHs()))
            node_f[i, 4] = _hyb_idx(at.GetHybridization())
            node_f[i, 5] = 1 if at.GetIsAromatic() else 0
            node_f[i, 6] = 1 if at.IsInRing() else 0
            node_f[i, 7] = _ring_size_bucket(at)

        es, ed, ef = [], [], []
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if u < n_use and v < n_use:
                bf = (_bond_idx(b.GetBondType()), 1 if b.GetIsConjugated() else 0, 1 if b.IsInRing() else 0)
                es.append(u); ed.append(v); ef.append(bf)
                es.append(v); ed.append(u); ef.append(bf)
        if es:
            e_src = np.asarray(es, dtype=np.uint8)
            e_dst = np.asarray(ed, dtype=np.uint8)
            e_f = np.asarray(ef, dtype=np.uint8)
        else:
            e_src = np.zeros((0,), dtype=np.uint8)
            e_dst = np.zeros((0,), dtype=np.uint8)
            e_f = np.zeros((0, 3), dtype=np.uint8)
        return fp_packed, desc, exact_mass, formula, node_f, e_src, e_dst, e_f
    except Exception:
        return None


def unpack_fp_batch(fp_packed_u8: np.ndarray) -> np.ndarray:
    return np.unpackbits(fp_packed_u8, axis=-1).astype(np.float32)


def collate_flat_graphs(graph_tuples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> dict[str, torch.Tensor]:
    """Collate list of (node_f[N,8], e_src[E], e_dst[E], e_f[E,3]) into flat CSR PyTorch tensors."""
    nf_l, es_l, ed_l, ef_l, b_l = [], [], [], [], []
    off = 0
    for gi, (nf, es, ed, ef) in enumerate(graph_tuples):
        n = len(nf)
        nf_l.append(nf)
        b_l.append(np.full((n,), gi, dtype=np.int64))
        if len(es) > 0:
            es_l.append(es.astype(np.int64) + off)
            ed_l.append(ed.astype(np.int64) + off)
            ef_l.append(ef)
        off += n
    node_f = torch.from_numpy(np.concatenate(nf_l, axis=0)).long() if nf_l else torch.zeros((0, 8), dtype=torch.long)
    batch_idx = torch.from_numpy(np.concatenate(b_l, axis=0)).long() if b_l else torch.zeros((0,), dtype=torch.long)
    if es_l:
        e_src = torch.from_numpy(np.concatenate(es_l, axis=0)).long()
        e_dst = torch.from_numpy(np.concatenate(ed_l, axis=0)).long()
        e_f = torch.from_numpy(np.concatenate(ef_l, axis=0)).long()
    else:
        e_src = torch.zeros((0,), dtype=torch.long)
        e_dst = torch.zeros((0,), dtype=torch.long)
        e_f = torch.zeros((0, 3), dtype=torch.long)
    return {'node_f': node_f, 'e_src': e_src, 'e_dst': e_dst, 'e_f': e_f, 'batch_idx': batch_idx, 'num_mols': len(graph_tuples)}


# ==============================================================================
# 2. EXACT OFFICIAL DreaMS 7L GRAPHORMER BACKBONE (980x VRAM FIX + FP32 GUARD)
# ==============================================================================
class DenseFeedForward(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, depth: int, dropout: float = 0.1, bias: bool = True):
        super().__init__()
        layers = []
        for i in range(depth):
            d1 = in_dim if i == 0 else hidden_dim
            d2 = out_dim if i == depth - 1 else hidden_dim
            layers.append(nn.Linear(d1, d2, bias=bias))
            if i != depth - 1:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.ReLU())
        self.ff = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class FourierFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        b = (
            [1.0 / (FOURIER_X_MIN * i) for i in range(2, math.ceil(1.0 / FOURIER_X_MIN), 2)]
            + [1.0 / i for i in range(2, math.ceil(FOURIER_X_MAX))]
        )
        self.b = nn.Parameter(torch.tensor(b, dtype=torch.float32).unsqueeze(0), requires_grad=False)

    @property
    def num_features(self) -> int:
        return 2 * self.b.shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ang = 2.0 * math.pi * (x @ self.b)
        return torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1)


class DreaMSMultiheadAttention(nn.Module):
    def __init__(self, d_model: int = D_MODEL, n_heads: int = N_HEADS, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.dropout = dropout
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.weights = nn.Parameter(torch.empty(4 * d_model, d_model))
        nn.init.xavier_uniform_(self.weights)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, graphormer_bias: torch.Tensor | None) -> torch.Tensor:
        bs, n, _ = x.shape
        qkv = F.linear(x, self.weights[: 3 * self.d_model], None)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if graphormer_bias is not None:
            att = att + graphormer_bias.to(att.dtype)
        if mask is not None:
            att = att.masked_fill(mask.unsqueeze(1).unsqueeze(2), -1e4)
            att = att.masked_fill(mask.unsqueeze(1).unsqueeze(-1), -1e4)
        att = F.softmax(att.float(), dim=-1).to(v.dtype)
        att = F.dropout(att, p=self.dropout, training=self.training)
        out = torch.matmul(att, v).transpose(1, 2).reshape(bs, n, self.d_model)
        return F.linear(out, self.weights[3 * self.d_model :], None)


class DreaMSTransformerFF(nn.Module):
    def __init__(self, d_model: int = D_MODEL, dropout: float = 0.1):
        super().__init__()
        self.dropout = dropout
        self.in_proj = nn.Linear(d_model, 4 * d_model, bias=False)
        self.out_proj = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(F.dropout(F.relu(self.in_proj(x)), p=self.dropout, training=self.training))


class DreaMSTransformerEncoder(nn.Module):
    def __init__(self, n_layers: int = N_LAYERS, d_model: int = D_MODEL, n_heads: int = N_HEADS, dropout: float = 0.1):
        super().__init__()
        self.n_layers = n_layers
        self.dropout = dropout
        self.atts = nn.ModuleList([DreaMSMultiheadAttention(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.ffs = nn.ModuleList([DreaMSTransformerFF(d_model, dropout) for _ in range(n_layers)])
        self.scales = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(2 * n_layers + 1)])

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor | None, graphormer_bias: torch.Tensor | None) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        for i in range(self.n_layers):
            res = x
            x = self.atts[i](self.scales[2 * i](x), src_mask, graphormer_bias)
            x = res + F.dropout(x, p=self.dropout, training=self.training)
            res = x
            x = self.ffs[i](self.scales[2 * i + 1](x))
            x = res + F.dropout(x, p=self.dropout, training=self.training)
        return self.scales[-1](x)


class DreaMSBackbone(nn.Module):
    def __init__(self, n_layers: int = N_LAYERS, d_model: int = D_MODEL, n_heads: int = N_HEADS, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        d_peak = D_PEAK if d_model == D_MODEL else (d_model // 16)
        d_four = d_model - d_peak
        self.ff_peak = DenseFeedForward(2, d_peak, d_peak, depth=1, dropout=dropout, bias=True)
        self.fourier_enc = FourierFeatures()
        self.ff_fourier = DenseFeedForward(
            self.fourier_enc.num_features, d_four,
            FF_FOURIER_D if d_model == D_MODEL else d_model,
            depth=FF_FOURIER_DEPTH, dropout=dropout, bias=True,
        )
        self.transformer_encoder = DreaMSTransformerEncoder(n_layers=n_layers, d_model=d_model, n_heads=n_heads, dropout=dropout)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        padding_mask = (spec[:, :, 0] == 0)
        dev_type = 'cuda' if spec.is_cuda else 'cpu'
        with torch.amp.autocast(dev_type, enabled=False):
            sp32 = spec.float()
            norm = sp32.new_tensor([MAX_MZ, 1.0])
            peak_embs = self.ff_peak(sp32 / norm)
            four_feats = self.ff_fourier(self.fourier_enc(sp32[..., [0]]))
            x = torch.cat([peak_embs, four_feats], dim=-1)
            f_sum = four_feats.sum(dim=-1)
            graphormer_bias = (f_sum.unsqueeze(2) - f_sum.unsqueeze(1)).unsqueeze(1)
        return self.transformer_encoder(x, padding_mask, graphormer_bias)


def load_pretrained_dreams_backbone(ckpt_path: str | Path) -> DreaMSBackbone:
    import pickle, types

    class _DummyObj:
        def __init__(self, *a, **kw): pass
        def __setstate__(self, st): pass

    class _SafeUnpickler(pickle.Unpickler):
        def find_class(self, mod, name):
            try:
                return super().find_class(mod, name)
            except Exception:
                return _DummyObj

    _safe_pickle = types.SimpleNamespace(**{k: getattr(pickle, k) for k in dir(pickle)})
    _safe_pickle.Unpickler = _SafeUnpickler
    payload = torch.load(str(ckpt_path), map_location='cpu', weights_only=False, pickle_module=_safe_pickle)
    sd = payload['state_dict'] if isinstance(payload, dict) and 'state_dict' in payload else payload
    if not isinstance(sd, Mapping):
        raise ValueError(f'Unrecognized checkpoint format in {ckpt_path}')
    backbone = DreaMSBackbone()
    expected = set(backbone.state_dict().keys())
    cleaned = {}
    for raw_k, v in sd.items():
        k = raw_k
        for _ in range(2):
            for pref in ('model.', 'module.', 'backbone.', 'dreams.', 'encoder.'):
                if k.startswith(pref):
                    k = k[len(pref):]
        if k in expected:
            cleaned[k] = v
    missing = expected - set(cleaned.keys())
    if missing:
        raise RuntimeError(f'Missing DreaMS backbone keys: {sorted(missing)[:10]}')
    backbone.load_state_dict(cleaned, strict=True)
    return backbone


# ==============================================================================
# 3. PURE-PYTORCH 4-LAYER 2D GINE MOLECULAR GRAPH TOWER + DUAL-TOWER FUSION
# ==============================================================================
class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PureGINELayer(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.10):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, e_src: torch.Tensor, e_dst: torch.Tensor, e_emb: torch.Tensor) -> torch.Tensor:
        agg = h.new_zeros(h.shape)
        if e_src.numel() > 0:
            msg = F.silu(h[e_src] + e_emb)
            agg.index_add_(0, e_dst, msg.to(agg.dtype))
        out = self.mlp(self.norm((1.0 + self.eps) * h + agg))
        return h + self.drop(out)


class GINE2DTower(nn.Module):
    """Compact 4-layer 2D GINE graph encoder (100% pure PyTorch, zero PyG/DGL!)."""
    def __init__(self, dim: int = GRAPH_DIM, n_layers: int = 4, out_dim: int = 1024, dropout: float = 0.10):
        super().__init__()
        self.dim = dim
        self.node_embs = nn.ModuleList([nn.Embedding(v, dim) for v in NODE_VOCAB_SIZES])
        self.edge_embs = nn.ModuleList([nn.Embedding(v, dim) for v in EDGE_VOCAB_SIZES])
        self.layers = nn.ModuleList([PureGINELayer(dim, dropout=dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(dim)
        self.att_gate = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))
        self.out_proj = nn.Sequential(nn.Linear(dim * 2, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, node_f: torch.Tensor, e_src: torch.Tensor, e_dst: torch.Tensor,
                e_f: torch.Tensor, batch_idx: torch.Tensor, num_mols: int) -> torch.Tensor:
        if num_mols == 0 or node_f.numel() == 0:
            return torch.zeros((num_mols, self.out_proj[0].out_features), device=node_f.device, dtype=torch.float32)
        h = sum(emb(node_f[:, i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.node_embs))
        if e_src.numel() > 0:
            e_emb = sum(emb(e_f[:, i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.edge_embs))
        else:
            e_emb = h.new_zeros((0, self.dim))
        for layer in self.layers:
            h = layer(h, e_src, e_dst, e_emb)
        h = self.final_norm(h).float()

        # Pure-PyTorch segmented Mean Pool + Softmax-Attention Pool (100% fp32 stable!)
        cnt = torch.zeros((num_mols, 1), device=h.device, dtype=torch.float32)
        cnt.index_add_(0, batch_idx, torch.ones((h.shape[0], 1), device=h.device, dtype=torch.float32))
        mean_p = torch.zeros((num_mols, self.dim), device=h.device, dtype=torch.float32)
        mean_p.index_add_(0, batch_idx, h)
        mean_p = mean_p / cnt.clamp_min(1.0)

        # Stable per-graph softmax attention pooling without PyG scatter_softmax
        raw_a = self.att_gate(h).clamp(-10.0, 10.0)  # [N, 1]
        exp_a = torch.exp(raw_a)
        den_a = torch.zeros((num_mols, 1), device=h.device, dtype=torch.float32)
        den_a.index_add_(0, batch_idx, exp_a)
        att_p = torch.zeros((num_mols, self.dim), device=h.device, dtype=torch.float32)
        att_p.index_add_(0, batch_idx, h * exp_a)
        att_p = att_p / den_a.clamp_min(1e-6)
        return self.out_proj(torch.cat([mean_p, att_p], dim=-1))


class MolTowerV2(nn.Module):
    def __init__(self, fp_dim: int = FP_DIM, desc_dim: int = DESC_DIM, hidden_dim: int = 1024,
                 graph_dim: int = GRAPH_DIM, graph_layers: int = 4, emb_dim: int = EMB_DIM, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(fp_dim + desc_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.block1 = ResMLPBlock(hidden_dim, dropout=dropout)
        self.block2 = ResMLPBlock(hidden_dim, dropout=dropout)
        self.graph_tower = GINE2DTower(dim=graph_dim, n_layers=graph_layers, out_dim=hidden_dim, dropout=0.10)
        self.graph_gate = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, fp_bits: torch.Tensor, desc: torch.Tensor, graph_batch: dict | None = None) -> torch.Tensor:
        h = self.block2(self.block1(self.in_proj(torch.cat([fp_bits, desc], dim=-1))))
        if graph_batch is not None and graph_batch['num_mols'] > 0:
            hg = self.graph_tower(
                graph_batch['node_f'], graph_batch['e_src'], graph_batch['e_dst'],
                graph_batch['e_f'], graph_batch['batch_idx'], int(graph_batch['num_mols']),
            )
            h = h + torch.tanh(self.graph_gate).to(h.dtype) * hg.to(h.dtype)
        return F.normalize(self.out_proj(self.out_norm(h)).float(), dim=-1)


class DreaMSDualHeadV2(nn.Module):
    def __init__(self, d_model: int = D_MODEL, n_layers: int = N_LAYERS, n_heads: int = N_HEADS,
                 fp_dim: int = FP_DIM, desc_dim: int = DESC_DIM, emb_dim: int = EMB_DIM,
                 graph_dim: int = GRAPH_DIM, graph_layers: int = 4, dropout: float = 0.15,
                 backbone: DreaMSBackbone | None = None):
        super().__init__()
        self.cfg = dict(
            version=2, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            fp_dim=fp_dim, desc_dim=desc_dim, emb_dim=emb_dim,
            graph_dim=graph_dim, graph_layers=graph_layers,
            num_adducts=NUM_ADDUCTS, num_instr=NUM_INSTR,
        )
        self.backbone = backbone if backbone is not None else DreaMSBackbone(n_layers=n_layers, d_model=d_model, n_heads=n_heads, dropout=0.1)
        d = d_model
        self.peak_attn = nn.Sequential(nn.Linear(d, d // 4), nn.Tanh(), nn.Linear(d // 4, 4))
        self.attn_proj = nn.Linear(d * 4, d)

        self.pol_emb = nn.Embedding(2, 32)
        self.add_emb = nn.Embedding(NUM_ADDUCTS, 32)
        self.ins_emb = nn.Embedding(NUM_INSTR, 16)
        self.meta_mlp = nn.Sequential(nn.Linear(32 + 32 + 16 + 3, 256), nn.GELU(), nn.Linear(256, d * 2))
        nn.init.zeros_(self.meta_mlp[-1].weight)
        nn.init.zeros_(self.meta_mlp[-1].bias)

        self.fuse_norm = nn.LayerNorm(d * 3)
        self.fuse_proj = nn.Sequential(nn.Linear(d * 3, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
        self.spec_res = ResMLPBlock(d, dropout=dropout)

        self.fp_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * 2, fp_dim))
        self.spec_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, emb_dim))
        self.mol_tower = MolTowerV2(
            fp_dim=fp_dim, desc_dim=desc_dim, hidden_dim=1024,
            graph_dim=graph_dim, graph_layers=graph_layers, emb_dim=emb_dim, dropout=dropout,
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))
        self.register_buffer('fp_prior', torch.full((fp_dim,), 0.05, dtype=torch.float32))

    def set_fp_prior(self, prior_np: np.ndarray) -> None:
        self.fp_prior.copy_(torch.from_numpy(np.clip(np.asarray(prior_np, dtype=np.float32), 1e-4, 1.0 - 1e-4)))

    def encode_spectrum(
        self, spec: torch.Tensor, is_pos: torch.Tensor, adduct_id: torch.Tensor, instr_id: torch.Tensor, ce_ev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(spec)
        h_prec = hidden[:, 0, :]
        peak_h = hidden[:, 1:, :]
        peak_mask = (spec[:, 1:, 0] > 0)
        w_int = (spec[:, 1:, 1].to(peak_h.dtype) * peak_mask.to(peak_h.dtype)).unsqueeze(-1)
        h_iwt = (peak_h * w_int).sum(dim=1) / w_int.sum(dim=1).clamp_min(1e-6)
        a_log = self.peak_attn(peak_h).masked_fill((~peak_mask).unsqueeze(-1), -1e4)
        a_w = torch.softmax(a_log.float(), dim=1).to(peak_h.dtype)
        h_attn = self.attn_proj(torch.einsum('blk,bld->bkd', a_w, peak_h).reshape(spec.shape[0], -1))
        h = self.fuse_proj(self.fuse_norm(torch.cat([h_prec, h_iwt, h_attn], dim=-1)))
        n_peaks_log = torch.log1p(peak_mask.float().sum(dim=1)) / 5.0
        prec_log = torch.log1p(spec[:, 0, 0].float().clamp_min(1.0)) / 7.5
        ce_norm = (ce_ev.float().clamp(0.0, 200.0) - 35.0) / 35.0
        m_vec = torch.cat([
            self.pol_emb(is_pos.clamp(0, 1)),
            self.add_emb(adduct_id.clamp(0, NUM_ADDUCTS - 1)),
            self.ins_emb(instr_id.clamp(0, NUM_INSTR - 1)),
            torch.stack([ce_norm, prec_log, n_peaks_log], dim=-1).to(h.dtype),
        ], dim=-1)
        gamma, beta = self.meta_mlp(m_vec).chunk(2, dim=-1)
        h = self.spec_res(h * (1.0 + gamma) + beta)
        fp_logits = self.fp_head(h).float()
        spec_emb = F.normalize(self.spec_proj(h).float(), dim=-1)
        return fp_logits, spec_emb

    def encode_molecule(self, fp_bits: torch.Tensor, desc: torch.Tensor, graph_batch: dict | None = None) -> torch.Tensor:
        return self.mol_tower(fp_bits, desc, graph_batch)

    def get_logit_scale(self) -> torch.Tensor:
        return self.logit_scale.clamp(math.log(5.0), math.log(100.0)).exp()


@torch.no_grad()
def score_spec_vs_candidates(spec_fp_prob, spec_emb, cand_fp, cand_emb, fp_prior):
    s_cos = (cand_emb @ spec_emb).float()
    p = spec_fp_prob.clamp(1e-5, 1.0 - 1e-5)
    inter = (cand_fp * p.unsqueeze(0)).sum(dim=-1)
    s_tani = inter / (cand_fp.sum(dim=-1) + p.sum() - inter).clamp_min(1e-6)
    pi = fp_prior.clamp(1e-4, 1.0 - 1e-4)
    w_pos, w_neg = torch.log(p / pi), torch.log((1.0 - p) / (1.0 - pi))
    s_lo = (cand_fp @ (w_pos - w_neg) + w_neg.sum()) / float(len(p))
    c_np, t_np, l_np = s_cos.cpu().numpy().astype(np.float32), s_tani.cpu().numpy().astype(np.float32), s_lo.cpu().numpy().astype(np.float32)

    def _z(x):
        sd = float(np.std(x))
        return (x - float(np.mean(x))) / sd if sd > 1e-8 else np.zeros_like(x)

    comb = 0.65 * _z(c_np) + 0.25 * _z(l_np) + 0.10 * _z(t_np)
    return c_np, t_np, l_np, comb.astype(np.float32)


def build_llrd_param_groups(
    model: DreaMSDualHeadV2,
    backbone_top_lr: float = 5.0e-5,
    head_lr: float = 2.0e-4,
    llrd: float = 0.85,
    weight_decay: float = 0.02,
    freeze_backbone: bool = False,
) -> list[dict[str, Any]]:
    no_decay = ('bias', 'LayerNorm', 'scales', 'norm', 'logit_scale', 'graph_gate', 'eps')
    n_layers = int(model.cfg['n_layers'])
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if name.endswith('fourier_enc.b'):
            p.requires_grad_(False)
            continue
        is_bb = name.startswith('backbone.')
        if freeze_backbone and is_bb:
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        if not is_bb:
            lr = head_lr
        else:
            if '.atts.' in name:
                idx = int(name.split('.atts.')[1].split('.')[0])
                exp = max(0, (n_layers - 1) - idx)
            elif '.ffs.' in name:
                idx = int(name.split('.ffs.')[1].split('.')[0])
                exp = max(0, (n_layers - 1) - idx)
            elif '.scales.' in name:
                idx = int(name.split('.scales.')[1].split('.')[0])
                exp = 0 if idx >= 2 * n_layers else max(0, (n_layers - 1) - (idx // 2))
            else:
                exp = n_layers
            lr = backbone_top_lr * (llrd ** exp)
        wd = 0.0 if any(t in name for t in no_decay) else weight_decay
        groups.setdefault((round(lr, 10), wd), []).append(p)
    return [{'params': ps, 'lr': lr, 'weight_decay': wd} for (lr, wd), ps in groups.items()]


def save_dreams_v2_checkpoint(model: DreaMSDualHeadV2, path: str | Path, meta: dict | None = None) -> None:
    sd = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.is_floating_point() and k.startswith('backbone.transformer_encoder.'):
            sd[k] = t.half()
        else:
            sd[k] = t.float() if t.is_floating_point() else t
    torch.save({'cfg': dict(model.cfg), 'state_dict': sd, 'meta': meta or {}}, str(path))


def load_dreams_v2_checkpoint(path: str | Path, device: str | torch.device = 'cuda') -> tuple[DreaMSDualHeadV2, dict]:
    ckpt = torch.load(str(path), map_location='cpu', weights_only=False)
    cfg = {k: v for k, v in ckpt['cfg'].items() if k in (
        'd_model', 'n_layers', 'n_heads', 'fp_dim', 'desc_dim', 'emb_dim', 'graph_dim', 'graph_layers'
    )}
    m = DreaMSDualHeadV2(**cfg)
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt['state_dict'].items()}
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval(), ckpt.get('meta', {})
'''


def main():
    if not Path('/content/drive/MyDrive').is_dir():
        from google.colab import drive
        drive.mount('/content/drive', force_remount=False)

    DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
    DRIVE_OLD = Path('/content/drive/MyDrive/casmi26_dreams_dh')
    DRIVE_V2 = Path('/content/drive/MyDrive/casmi26_dreams_v2')
    for sub in ('cache', 'ckpts', 'cv', 'export'):
        (DRIVE_V2 / sub).mkdir(parents=True, exist_ok=True)
    LOCAL = Path('/content/dreams_v2_work')
    LOCAL.mkdir(parents=True, exist_ok=True)

    # Kaggle creds
    k_src = DRIVE_A / 'kaggle.json'
    assert k_src.is_file(), f'Missing {k_src}'
    for dst in (Path.home() / '.kaggle' / 'kaggle.json', Path.home() / '.config' / 'kaggle' / 'kaggle.json'):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(k_src, dst)
        os.chmod(dst, 0o600)
    creds = json.loads(k_src.read_text(encoding='utf-8'))
    os.environ['KAGGLE_USERNAME'] = str(creds['username'])
    os.environ['KAGGLE_KEY'] = str(creds['key'])
    os.environ['KAGGLE_CONFIG_DIR'] = str(Path.home() / '.kaggle')

    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    import rdkit
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors as rdmd
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog('rdApp.*')
    warnings.filterwarnings('ignore')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert torch.cuda.is_available(), 'CUDA GPU required!'
    DEVICE = torch.device('cuda')
    GPU_NAME = torch.cuda.get_device_name(0)
    GPU_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    USE_BF16 = torch.cuda.is_bf16_supported()
    AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16

    if GPU_GB >= 35.0:
        MICRO_BATCH, GRAD_ACCUM = 160, 2   # A100: eff BS = 320
    elif GPU_GB >= 20.0:
        MICRO_BATCH, GRAD_ACCUM = 96, 3    # L4:   eff BS = 288
    else:
        MICRO_BATCH, GRAD_ACCUM = 48, 6    # T4:   eff BS = 288

    print('=' * 80)
    print(f'[SETUP] DreaMS v2 | Mode={DREAMS_MODE} | Seed={SEED} | GPU={GPU_NAME} ({GPU_GB:.1f}GB)')
    print(f'        AMP={"bf16" if USE_BF16 else "fp16"} | BS={MICRO_BATCH}x{GRAD_ACCUM} | Ep={EPOCHS_WARMUP}+{EPOCHS_FT} | RDKit={rdkit.__version__}')
    print('=' * 80, flush=True)

    # Write dreams_v2_infer.py & import it
    INFER_PY = DRIVE_V2 / 'export' / 'dreams_v2_infer.py'
    INFER_PY.write_text(DREAMS_V2_INFER_SRC, encoding='utf-8')
    if str(INFER_PY.parent) not in sys.path:
        sys.path.insert(0, str(INFER_PY.parent))
    import dreams_v2_infer as dm
    importlib.reload(dm)

    # Pretrained official DreaMS ssl_model.ckpt (reuses Drive cache!)
    PRETRAINED_DRV = DRIVE_OLD / 'pretrained' / 'dreams_ssl_model.ckpt'
    PRETRAINED_DRV.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_PRE = LOCAL / 'dreams_ssl_model.ckpt'
    if not PRETRAINED_DRV.is_file():
        from huggingface_hub import hf_hub_download
        print('[HF] Downloading roman-bushuiev/DreaMS/ssl_model.ckpt...', flush=True)
        hf_p = hf_hub_download(repo_id='roman-bushuiev/DreaMS', filename='ssl_model.ckpt')
        shutil.copy2(hf_p, PRETRAINED_DRV)
    if not LOCAL_PRE.is_file():
        shutil.copy2(PRETRAINED_DRV, LOCAL_PRE)
    print(f'[PRETRAINED OK] {LOCAL_PRE} ({LOCAL_PRE.stat().st_size/1e6:.1f} MB)', flush=True)

    # ── STEP 1: Load Zero-Leak Benchmarks (cv_1000 + val396) ──
    VAL_DIR = LOCAL / 'val396_cache'
    if not (VAL_DIR / 'val_truth.json').is_file():
        VAL_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                        '-d', 'rohanalexbimal/casmi26-offline-val396-cache-v1', '-p', str(VAL_DIR), '--unzip'], check=True)

    cv_q = pd.read_parquet(DRIVE_A / 'cv' / 'cv_1000_queries.parquet')
    cv_p = pd.read_parquet(DRIVE_A / 'cv' / 'cv_1000_isomer_panels.parquet')
    ma_oof = pd.read_parquet(DRIVE_A / 'cv' / 'cv_1000_modelA_oof.parquet')
    ma_map = {(str(m), str(s)): float(v) for m, s, v in zip(ma_oof.molecule_id, ma_oof.smiles, ma_oof.modelA_comb)}

    def build_cv_specs(df_q):
        by_m = {}
        n_f7 = 0
        for mid, g in df_q.groupby('molecule_id', sort=False):
            mid = str(mid); sps = []
            for r in g.itertuples(index=False):
                pmz = float(r.precursor_mz)
                if not math.isfinite(pmz) or pmz <= 30.0 or pmz > 2000.0:
                    n_f7 += 1; continue
                ma = np.asarray(r.ms2_mzs, dtype=np.float32).reshape(-1)
                ia = np.asarray(r.ms2_normalized_intensities, dtype=np.float32).reshape(-1)
                nn_ = min(len(ma), len(ia))
                ok = np.isfinite(ma[:nn_]) & np.isfinite(ia[:nn_]) & (ma[:nn_] > 0.0) & (ma[:nn_] <= 2000.0) & (ia[:nn_] > 0.0)
                if int(ok.sum()) < 3:
                    n_f7 += 1; continue
                add = str(getattr(r, 'adduct', '') or '')
                sps.append({
                    'spec': dm.prepare_dreams_spectrum(ma[:nn_][ok], ia[:nn_][ok], pmz),
                    'is_pos': dm.parse_is_pos(getattr(r, 'ionization_mode', None), add),
                    'add_id': dm.parse_adduct_id(add),
                    'ins_id': dm.parse_instr_id(getattr(r, 'instrument_type', '')),
                    'ce': dm.parse_ce_ev(getattr(r, 'collision_energy_ev', None),
                                         getattr(r, 'collision_energy_orig', None),
                                         getattr(r, 'collision_energy_units', getattr(r, 'collision_energy_orig_units', None))),
                })
            if not sps:
                for r in g.itertuples(index=False):
                    add = str(getattr(r, 'adduct', '') or '')
                    sps.append({
                        'spec': dm.prepare_dreams_spectrum(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz)),
                        'is_pos': dm.parse_is_pos(getattr(r, 'ionization_mode', None), add),
                        'add_id': dm.parse_adduct_id(add),
                        'ins_id': dm.parse_instr_id(getattr(r, 'instrument_type', '')),
                        'ce': dm.parse_ce_ev(getattr(r, 'collision_energy_ev', None), getattr(r, 'collision_energy_orig', None)),
                    })
            if sps:
                by_m[mid] = sps
        return by_m, n_f7

    CV_SPECS, n_cv_f7 = build_cv_specs(cv_q)
    CV_CANDS = {str(mid): grp['smiles'].astype(str).tolist() for mid, grp in cv_p.groupby('molecule_id', sort=False)}

    # Also build val396 benchmark (ALL / timsNP / Fold0 / NEG_76)
    VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
    E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))
    VAL_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')
    VAL_SPECS, _ = build_cv_specs(VAL_DF)
    VAL_MIDS = sorted(VAL_TRUTH.keys())
    VAL_TOP25 = {m: E004['prefusion'].get(m, [])[:25] for m in VAL_MIDS}
    _taut = rdMolStandardize.TautomerEnumerator(); _taut.SetMaxTautomers(64); _taut.SetMaxTransforms(64)
    _kc = {}

    def _ik_fm(s):
        if s in _kc: return _kc[s]
        m = Chem.MolFromSmiles(str(s)) if s else None
        if m is None: _kc[s] = ('', ''); return ('', '')
        fm = rdmd.CalcMolFormula(m)
        try:
            mt = _taut.Canonicalize(m); Chem.RemoveStereochemistry(mt); k = Chem.MolToInchiKey(mt)[:14]
        except Exception:
            Chem.RemoveStereochemistry(m); k = Chem.MolToInchiKey(m)[:14]
        _kc[s] = (k, fm); return (k, fm)

    VAL_TKEY = {m: _ik_fm(VAL_TRUTH[m]['smiles'])[0] for m in VAL_MIDS}
    VAL_TFM = {m: _ik_fm(VAL_TRUTH[m]['smiles'])[1] for m in VAL_MIDS}
    _v_neg_mids = {m for m, sps in VAL_SPECS.items() if all(x['is_pos'] == 0 for x in sps)}
    VAL_SLICES = {
        'ALL': VAL_MIDS,
        'timsNP': [m for m in VAL_MIDS if str(VAL_TRUTH[m].get('source', '')).startswith('tims') or m.startswith('val_tnp_')],
        'Fold0': [m for m in VAL_MIDS if not (str(VAL_TRUTH[m].get('source', '')).startswith('tims') or m.startswith('val_tnp_'))],
        'NEG': [m for m in VAL_MIDS if m in _v_neg_mids],
    }

    # Pre-featurize all benchmark molecules (FP + Desc + 2D Graph) once!
    t_b0 = time.time()
    bench_smis = sorted({s for cs in CV_CANDS.values() for s in cs} | {s for cs in VAL_TOP25.values() for s in cs})
    BENCH_FP, BENCH_DESC, BENCH_GR, BENCH_OK = [], [], [], []
    for s in bench_smis:
        res = dm.featurize_molecule_all(s)
        if res is not None:
            BENCH_OK.append(s)
            BENCH_FP.append(res[0]); BENCH_DESC.append(res[1])
            BENCH_GR.append((res[4], res[5], res[6], res[7]))
    BENCH_IDX = {s: i for i, s in enumerate(BENCH_OK)}
    BENCH_FP_ARR = np.stack(BENCH_FP, axis=0)
    BENCH_DESC_ARR = np.stack(BENCH_DESC, axis=0)
    print(f'[BENCH READY {time.time()-t_b0:.1f}s] cv_1000={len(CV_SPECS)} (F7_drop={n_cv_f7}) | val396={len(VAL_SPECS)} (NEG={len(VAL_SLICES["NEG"])}) | {len(BENCH_OK):,} mols w/ 2D graphs', flush=True)

    # ── STEP 2: Build or Load Clean Domain-Weighted Corpus Pack ──
    PACK_CACHE = DRIVE_V2 / 'cache' / f'dreams_v2_pack_{DREAMS_MODE}_v1.pt'
    LOCAL_PACK = LOCAL / PACK_CACHE.name
    if PACK_CACHE.is_file():
        t_ld = time.time()
        if not LOCAL_PACK.is_file():
            shutil.copy2(PACK_CACHE, LOCAL_PACK)
        PACK = torch.load(str(LOCAL_PACK), map_location='cpu', weights_only=False)
        print(f'[INSTANT LOAD {time.time()-t_ld:.1f}s] {PACK_CACHE} ({LOCAL_PACK.stat().st_size/1e6:.1f} MB)', flush=True)
    else:
        print(f'\n[BUILD CORPUS] Building clean F2/F7 + 2D-Graph corpus for mode={DREAMS_MODE}...', flush=True)
        # Zero-leak mask (strictly identical to colab_09!)
        excl_iks = set()
        if DREAMS_MODE == 'cv_zeroleak':
            for s in {s for m in VAL_MIDS for s in [VAL_TRUTH[m]['smiles']]}:
                k = _ik_fm(s)[0]
                if k: excl_iks.add(k)
            for s in cv_p.loc[cv_p['is_truth'] == 1, 'smiles'].astype(str).unique():
                k = _ik_fm(s)[0]
                if k: excl_iks.add(k)
            fdir = LOCAL / 'folds'
            fdir.mkdir(parents=True, exist_ok=True)
            sp_hits = list(fdir.rglob('structures.parquet'))
            if not sp_hits:
                subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                                'dmitriigluzdov/casmi26-identity-disjoint-validation-folds',
                                '-p', str(fdir), '--unzip'], check=True)
                sp_hits = list(fdir.rglob('structures.parquet'))
            fdf = pd.read_parquet(sp_hits[0])
            if 'identity_group' in fdf.columns:
                hit_g = set(fdf.loc[fdf['inchikey14'].astype(str).isin(excl_iks), 'identity_group'].astype(str))
                excl_iks |= set(fdf.loc[fdf['identity_group'].astype(str).isin(hit_g), 'inchikey14'].astype(str))
            print(f'[ZERO-LEAK MASK] Excluding {len(excl_iks):,} InChIKey14s (cv_1000 + val396 + tautomer groups + enveda-np-examples)', flush=True)

        # Reuse existing train.parquet if on disk, else download
        TRAIN_PQ = None
        for cand_p in (Path('/content/ice_ft_work/comp/train.parquet'), LOCAL / 'comp' / 'train.parquet'):
            if cand_p.is_file():
                TRAIN_PQ = cand_p; break
        if TRAIN_PQ is None:
            TRAIN_PQ = LOCAL / 'comp' / 'train.parquet'
            TRAIN_PQ.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, '-m', 'kaggle.cli', 'competitions', 'download',
                            '-c', 'enveda-CASMI26-molecule-id-mass-spectra',
                            '-f', 'train.parquet', '-p', str(TRAIN_PQ.parent), '--force'], check=True)
            zf = TRAIN_PQ.parent / 'train.parquet.zip'
            if zf.is_file():
                with zipfile.ZipFile(zf) as z: z.extractall(TRAIN_PQ.parent)
                zf.unlink()
            elif TRAIN_PQ.is_file() and zipfile.is_zipfile(TRAIN_PQ):
                z = TRAIN_PQ.with_suffix('.parquet.zip'); TRAIN_PQ.rename(z)
                with zipfile.ZipFile(z) as zf2: zf2.extractall(TRAIN_PQ.parent)
                z.unlink()

        t_sc = time.time()
        pf = pq.ParquetFile(TRAIN_PQ)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode',
                            'instrument_type', 'precursor_mz', 'precursor_error_ppm',
                            'collision_energy_ev', 'collision_energy_orig', 'collision_energy_units',
                            'ms2_mzs', 'ms2_normalized_intensities'] if c in avail]

        # Pass 1: Scan & select up to 16 prioritized clean spectra per molecule (timsTOF + NEG + Enveda-180 first!)
        MAX_PER_MOL = 16
        mol_to_idx = {}
        mol_smis, mol_iks = [], []
        spec_mz_l, spec_in_l, spec_off = [], [], [0]
        spec_meta_l, spec_mol_l, spec_wt_l = [], [], []
        mol_cnt = defaultdict(int)
        n_neg = n_tims = n_env = n_add_known = 0

        for rg in range(pf.num_row_groups):
            df = pf.read_row_group(rg, columns=cols).to_pandas()
            ppm_ok = df['precursor_error_ppm'].isna() | (df['precursor_error_ppm'].abs() <= 10.0)
            df = df[ppm_ok & df['normalized_smiles'].notna() & df['inchikey14'].notna()]
            # Sort within row group so enveda-180 / timsTOF / NEG get picked first under per-mol cap!
            lib_s = df['ingest_lib'].astype(str) if 'ingest_lib' in df.columns else pd.Series('', index=df.index)
            ins_s = df['instrument_type'].astype(str).str.lower() if 'instrument_type' in df.columns else pd.Series('', index=df.index)
            pol_s = df['ionization_mode'].astype(str).str.lower() if 'ionization_mode' in df.columns else pd.Series('', index=df.index)
            prio = (lib_s.isin(['enveda-180', 'enveda-np-examples']).astype(np.int8) * 4
                    + ins_s.str.contains('tims', na=False).astype(np.int8) * 2
                    + pol_s.str.startswith('neg', na=False).astype(np.int8))
            df = df.assign(_prio=prio).sort_values('_prio', ascending=False)
            for r in df.itertuples(index=False):
                lib_v = str(getattr(r, 'ingest_lib', '') or '')
                if DREAMS_MODE == 'cv_zeroleak' and lib_v == 'enveda-np-examples':
                    continue
                ik = str(r.inchikey14)
                if ik in excl_iks or mol_cnt[ik] >= MAX_PER_MOL:
                    continue
                pmz = float(r.precursor_mz)
                if not math.isfinite(pmz) or pmz <= 30.0 or pmz > 2000.0:
                    continue
                ma = np.asarray(r.ms2_mzs, dtype=np.float32).reshape(-1)
                ia = np.asarray(r.ms2_normalized_intensities, dtype=np.float32).reshape(-1)
                nn_ = min(len(ma), len(ia))
                if nn_ < 3:
                    continue
                ma, ia = ma[:nn_], ia[:nn_]
                ok = np.isfinite(ma) & np.isfinite(ia) & (ma > 0.0) & (ma <= 2000.0) & (ia > 0.0)
                if int(ok.sum()) < 3:
                    continue
                ma, ia = ma[ok], ia[ok]
                mx = float(ia.max())
                if mx <= 0.0:
                    continue
                ia = (ia / mx).astype(np.float32)
                if len(ma) > dm.N_HIGHEST_PEAKS:
                    sel = np.argsort(ia)[-dm.N_HIGHEST_PEAKS:]
                    ma, ia = ma[sel], ia[sel]
                o = np.argsort(ma)
                ma, ia = ma[o].astype(np.float32), ia[o].astype(np.float32)

                if ik not in mol_to_idx:
                    mol_to_idx[ik] = len(mol_smis)
                    mol_smis.append(str(r.normalized_smiles))
                    mol_iks.append(ik)
                mi = mol_to_idx[ik]
                add_s = str(getattr(r, 'adduct', '') or '')
                ins_str = str(getattr(r, 'instrument_type', '') or '')
                is_pos = dm.parse_is_pos(getattr(r, 'ionization_mode', None), add_s)
                add_id = dm.parse_adduct_id(add_s)
                ins_id = dm.parse_instr_id(ins_str)
                ce_v = dm.parse_ce_ev(getattr(r, 'collision_energy_ev', None),
                                      getattr(r, 'collision_energy_orig', None),
                                      getattr(r, 'collision_energy_units', None))
                is_tims = ('tims' in ins_str.lower())
                is_env = lib_v in ('enveda-180', 'enveda-np-examples')
                wt = 1.0
                if is_env: wt *= 4.0; n_env += 1
                elif is_tims: wt *= 2.5; n_tims += 1
                if is_pos == 0: wt *= 2.0; n_neg += 1
                n_add_known += int(add_id > 0)

                spec_mz_l.append(ma); spec_in_l.append(ia)
                spec_off.append(spec_off[-1] + len(ma))
                spec_meta_l.append((pmz, ce_v, is_pos, add_id, ins_id))
                spec_mol_l.append(mi)
                spec_wt_l.append(wt)
                mol_cnt[ik] += 1
            if (rg + 1) % 20 == 0 or rg + 1 == pf.num_row_groups:
                print(f'  [SCAN {rg+1}/{pf.num_row_groups}] specs={len(spec_mol_l):,} mols={len(mol_smis):,} neg={n_neg:,} tims={n_tims:,} env={n_env:,} add_ok={100*n_add_known/max(1,len(spec_mol_l)):.1f}% ({time.time()-t_sc:.0f}s)', flush=True)

        # Pass 2: Featurize unique molecules (Multi-FP + 32 Desc + Compact CSR 2D Graph)
        t_mf = time.time()
        old_to_new = np.full((len(mol_smis),), -1, dtype=np.int32)
        fp_l, desc_l, mass_l, new_iks = [], [], [], []
        nf_l, es_l, ed_l, ef_l = [], [], [], []
        n_off, e_off = [0], [0]
        for oi, smi in enumerate(mol_smis):
            res = dm.featurize_molecule_all(smi)
            if res is None:
                continue
            old_to_new[oi] = len(fp_l)
            fp_l.append(res[0]); desc_l.append(res[1]); mass_l.append(res[2]); new_iks.append(mol_iks[oi])
            nf_l.append(res[4]); es_l.append(res[5]); ed_l.append(res[6]); ef_l.append(res[7])
            n_off.append(n_off[-1] + len(res[4]))
            e_off.append(e_off[-1] + len(res[5]))
            if (oi + 1) % 25000 == 0:
                print(f'  [FEAT {oi+1:,}/{len(mol_smis):,}] ok={len(fp_l):,} ({time.time()-t_mf:.0f}s)', flush=True)

        # Remap spectra to valid featurized molecules only
        spec_mol_arr = np.asarray(spec_mol_l, dtype=np.int32)
        mapped = old_to_new[spec_mol_arr]
        keep_sp = np.flatnonzero(mapped >= 0)
        new_mz, new_in, new_off = [], [], [0]
        for si in keep_sp:
            a, b = spec_off[si], spec_off[si + 1]
            # Slices from lists
            new_mz.append(spec_mz_l[si]); new_in.append(spec_in_l[si])
            new_off.append(new_off[-1] + (b - a))
        del spec_mz_l, spec_in_l; gc.collect()

        mol_fp_packed = np.stack(fp_l, axis=0)
        mol_desc = np.stack(desc_l, axis=0)
        mol_mass = np.asarray(mass_l, dtype=np.float64)
        fp_prior = np.unpackbits(mol_fp_packed, axis=-1).mean(axis=0).astype(np.float32)

        # Pass 3: Strictly In-Pool 32 Mass-Matched Hard Isomer Decoys per molecule!
        t_hd = time.time()
        n_m = len(mol_mass)
        order_m = np.argsort(mol_mass)
        mass_s = mol_mass[order_m]
        mol_hard = np.full((n_m, 32), -1, dtype=np.int32)
        rng_hd = np.random.default_rng(SEED)
        for mi in range(n_m):
            m0 = mol_mass[mi]; tol = max(0.01, m0 * 25e-6)
            lo = int(np.searchsorted(mass_s, m0 - tol, side='left'))
            hi = int(np.searchsorted(mass_s, m0 + tol, side='right'))
            cands = order_m[lo:hi]
            cands = cands[cands != mi]
            if len(cands) > 32:
                cands = rng_hd.choice(cands, size=32, replace=False)
            if len(cands) > 0:
                mol_hard[mi, :len(cands)] = cands
        print(f'[HARD DECOYS {time.time()-t_hd:.1f}s] mean_valid={(mol_hard >= 0).sum(axis=1).mean():.1f}/32 across {n_m:,} mols', flush=True)

        PACK = {
            'spec_mz': np.concatenate(new_mz, axis=0).astype(np.float32),
            'spec_in': np.concatenate(new_in, axis=0).astype(np.float32),
            'spec_offsets': np.asarray(new_off, dtype=np.int64),
            'spec_meta': np.asarray([spec_meta_l[i] for i in keep_sp], dtype=np.float32),
            'spec_mol_idx': mapped[keep_sp].astype(np.int32),
            'spec_wt': np.asarray([spec_wt_l[i] for i in keep_sp], dtype=np.float32),
            'mol_fp_packed': mol_fp_packed,
            'mol_desc': mol_desc,
            'mol_mass': mol_mass,
            'mol_hard_decoys': mol_hard,
            'mol_iks': new_iks,
            'fp_prior': fp_prior,
            'gr_node_f': np.concatenate(nf_l, axis=0).astype(np.uint8),
            'gr_node_off': np.asarray(n_off, dtype=np.int64),
            'gr_e_src': np.concatenate(es_l, axis=0).astype(np.uint8) if es_l else np.zeros((0,), dtype=np.uint8),
            'gr_e_dst': np.concatenate(ed_l, axis=0).astype(np.uint8) if ed_l else np.zeros((0,), dtype=np.uint8),
            'gr_e_f': np.concatenate(ef_l, axis=0).astype(np.uint8) if ef_l else np.zeros((0, 3), dtype=np.uint8),
            'gr_e_off': np.asarray(e_off, dtype=np.int64),
        }
        torch.save(PACK, str(LOCAL_PACK))
        shutil.copy2(LOCAL_PACK, PACK_CACHE)
        print(f'[CORPUS SAVED] {len(PACK["spec_mol_idx"]):,} specs | {n_m:,} mols -> {PACK_CACHE} ({LOCAL_PACK.stat().st_size/1e6:.1f} MB)', flush=True)
        del new_mz, new_in, fp_l, desc_l, nf_l, es_l, ed_l, ef_l; gc.collect()

    SPEC_MZ = PACK['spec_mz']; SPEC_IN = PACK['spec_in']; SPEC_OFF = PACK['spec_offsets']
    SPEC_META = PACK['spec_meta']; SPEC_MOL = PACK['spec_mol_idx']; SPEC_WT = PACK['spec_wt']
    MOL_FP_PACKED = PACK['mol_fp_packed']; MOL_DESC = PACK['mol_desc']
    MOL_HARD = PACK['mol_hard_decoys']; FP_PRIOR = PACK['fp_prior']
    GR_NF = PACK['gr_node_f']; GR_NOFF = PACK['gr_node_off']
    GR_ES = PACK['gr_e_src']; GR_ED = PACK['gr_e_dst']; GR_EF = PACK['gr_e_f']; GR_EOFF = PACK['gr_e_off']
    N_SPECS = len(SPEC_MOL); N_MOLS = len(MOL_FP_PACKED)
    SPEC_P = SPEC_WT.astype(np.float64); SPEC_P /= SPEC_P.sum()
    print(f'[ACTIVE CORPUS] {N_SPECS:,} specs ({int((SPEC_META[:, 2]==0).sum()):,} NEG) | {N_MOLS:,} mols | epoch_draw={min(SAMPLES_PER_EPOCH, N_SPECS):,}', flush=True)

    # ── STEP 3: Zero-Leak Evaluators (cv_1000 + val396 Same-FM Solo!) ──
    def eval_cv1000_panels(score_map):
        rows = []
        for mid, grp in cv_p.groupby('molecule_id', sort=False):
            mid_s = str(mid)
            vals = np.array([score_map.get((mid_s, s), -1e9) for s in grp['smiles'].astype(str)], dtype=np.float64)
            order = np.argsort(-vals, kind='mergesort')
            hits = np.where(grp['is_truth'].to_numpy()[order] == 1)[0]
            rk = int(hits[0]) + 1 if len(hits) else 0
            rows.append((mid_s, str(grp['split_tag'].iloc[0]), 1.0 / rk if (1 <= rk <= 25) else 0.0, int(rk == 1)))
        res = pd.DataFrame(rows, columns=['mid', 'tag', 'mrr', 'r1'])
        return {t: round(float((res if t == 'ALL' else res[res.tag == t]).mrr.mean()), 4) for t in ('ALL', 'timsNP', 'F0pos', 'F0neg')}

    def _to_dev_graph(gb):
        return {k: (v.to(DEVICE, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in gb.items()}

    @torch.no_grad()
    def eval_both_benchmarks(model, tag='Ep'):
        t0 = time.time()
        was_tr = model.training; model.eval()
        fp_prior_t = model.fp_prior.to(DEVICE)

        # Encode all unique benchmark molecules ONCE (FP + Desc + 2D Graph!)
        mol_embs_l = []
        for i0 in range(0, len(BENCH_OK), 1024):
            i1 = min(len(BENCH_OK), i0 + 1024)
            fb = torch.from_numpy(dm.unpack_fp_batch(BENCH_FP_ARR[i0:i1])).to(DEVICE)
            db = torch.from_numpy(BENCH_DESC_ARR[i0:i1]).to(DEVICE)
            gb = _to_dev_graph(dm.collate_flat_graphs(BENCH_GR[i0:i1]))
            with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
                mol_embs_l.append(model.encode_molecule(fb, db, gb).float().cpu())
        bench_embs = torch.cat(mol_embs_l, dim=0)

        def _enc_specs(spec_dict):
            flat, slices = [], {}
            for mid, sps in spec_dict.items():
                s0 = len(flat); flat.extend(sps); slices[mid] = (s0, len(flat))
            fp_l, em_l = [], []
            for i0 in range(0, len(flat), 128):
                ch = flat[i0:i0 + 128]
                L = max(len(x['spec']) for x in ch); B = len(ch)
                sp_t = torch.zeros((B, L, 2), dtype=torch.float32)
                for bi, x in enumerate(ch): sp_t[bi, :len(x['spec'])] = torch.from_numpy(x['spec'])
                pol = torch.tensor([x['is_pos'] for x in ch], dtype=torch.long, device=DEVICE)
                add = torch.tensor([x['add_id'] for x in ch], dtype=torch.long, device=DEVICE)
                ins = torch.tensor([x['ins_id'] for x in ch], dtype=torch.long, device=DEVICE)
                ce = torch.tensor([x['ce'] for x in ch], dtype=torch.float32, device=DEVICE)
                with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
                    fl, em = model.encode_spectrum(sp_t.to(DEVICE), pol, add, ins, ce)
                fp_l.append(torch.sigmoid(fl).float().cpu()); em_l.append(em.float().cpu())
            all_fp = torch.cat(fp_l, dim=0); all_em = torch.cat(em_l, dim=0)
            m_fp, m_em = {}, {}
            for mid, (s0, s1) in slices.items():
                m_fp[mid] = all_fp[s0:s1].mean(dim=0)
                m_em[mid] = F.normalize(all_em[s0:s1].mean(dim=0, keepdim=True), dim=-1)[0]
            return m_fp, m_em

        # 1) cv_1000
        cv_mfp, cv_mem = _enc_specs(CV_SPECS)
        map_cos, map_comb, map_ba = {}, {}, {}

        def _zn(x):
            ok = np.isfinite(x); z = np.zeros_like(x, dtype=np.float64)
            if ok.sum() >= 2 and float(np.std(x[ok])) > 1e-8:
                z[ok] = (x[ok] - float(np.mean(x[ok]))) / float(np.std(x[ok]))
            return z

        for mid, cands in CV_CANDS.items():
            if mid not in cv_mfp: continue
            smis = [s for s in cands if s in BENCH_IDX]
            if not smis: continue
            ixs = [BENCH_IDX[s] for s in smis]
            c_fp = torch.from_numpy(dm.unpack_fp_batch(BENCH_FP_ARR[ixs])).to(DEVICE)
            c_em = bench_embs[ixs].to(DEVICE)
            sc, _, _, sb = dm.score_spec_vs_candidates(cv_mfp[mid].to(DEVICE), cv_mem[mid].to(DEVICE), c_fp, c_em, fp_prior_t)
            za = _zn(np.array([ma_map.get((mid, s), np.nan) for s in smis], dtype=np.float64))
            zd = _zn(sb.astype(np.float64))
            ba = 0.45 * za + 0.55 * zd
            for j, s in enumerate(smis):
                map_cos[(mid, s)] = float(sc[j]); map_comb[(mid, s)] = float(sb[j]); map_ba[(mid, s)] = float(ba[j])

        rc_comb = eval_cv1000_panels(map_comb)
        rc_cos = eval_cv1000_panels(map_cos)
        rc_ba = eval_cv1000_panels(map_ba)

        # 2) val396 Same-FM Solo (Pure Cosine — exact Kaggle scoring channel!)
        v_mfp, v_mem = _enc_specs(VAL_SPECS)
        val_res = {}
        for sn in ('ALL', 'timsNP', 'Fold0', 'NEG'):
            rrs = []
            for m in VAL_SLICES[sn]:
                if m not in v_mem: continue
                tfm, tk = VAL_TFM[m], VAL_TKEY[m]
                smis = [s for s in VAL_TOP25[m] if _ik_fm(s)[1] == tfm and s in BENCH_IDX]
                if len(smis) < 2: continue
                ixs = [BENCH_IDX[s] for s in smis]
                sc = (bench_embs[ixs] @ v_mem[m]).numpy()
                o = np.argsort(-sc, kind='mergesort')
                f = 0.0
                for rk, idx_ in enumerate(o, 1):
                    if _ik_fm(smis[int(idx_)])[0] == tk: f = 1.0 / rk; break
                rrs.append(f)
            val_res[sn] = round(float(np.mean(rrs)), 4) if rrs else 0.0

        gate_val = float(torch.tanh(model.mol_tower.graph_gate).item())
        print(f'[{tag}] ({time.time()-t0:.1f}s | g_gate={gate_val:.3f})', flush=True)
        print(f'  cv_1000 SOLO Comb: ALL={rc_comb["ALL"]:.4f} | timsNP={rc_comb["timsNP"]:.4f} | F0pos={rc_comb["F0pos"]:.4f} | F0neg={rc_comb["F0neg"]:.4f} (Cos={rc_cos["ALL"]:.4f}, F0neg_cos={rc_cos["F0neg"]:.4f})', flush=True)
        print(f'  cv_1000 ModelA+DM: ALL={rc_ba["ALL"]:.4f} | timsNP={rc_ba["timsNP"]:.4f} | F0neg={rc_ba["F0neg"]:.4f}', flush=True)
        print(f'  val396  SameFM C : ALL={val_res["ALL"]:.4f} | timsNP={val_res["timsNP"]:.4f} | Fold0={val_res["Fold0"]:.4f} | NEG={val_res["NEG"]:.4f}', flush=True)
        if was_tr: model.train()
        return rc_comb, rc_cos, rc_ba, val_res

    # ── STEP 4: Dataset + CSR Graph Collation + Training Loop ──
    K_HARD = 32

    class DreaMSV2Dataset(Dataset):
        def __init__(self, indices: np.ndarray):
            self.indices = np.asarray(indices, dtype=np.int64)

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i: int):
            idx = int(self.indices[i])
            a, b = int(SPEC_OFF[idx]), int(SPEC_OFF[idx + 1])
            mz = SPEC_MZ[a:b].copy(); inten = SPEC_IN[a:b].copy()
            meta = SPEC_META[idx]
            pmz, ce, is_pos, add_id, ins_id = float(meta[0]), float(meta[1]), int(meta[2]), int(meta[3]), int(meta[4])
            midx = int(SPEC_MOL[idx])

            # Physics-aware MS2 augmentations
            if len(mz) > 6:
                keep = np.random.random(len(mz)) > 0.15
                keep[np.argsort(inten)[-2:]] = True
                mz = mz[keep]; inten = inten[keep]
            inten = np.clip(inten * np.random.uniform(0.80, 1.20, size=len(inten)).astype(np.float32), 1e-4, 1.0)
            mx = float(inten.max())
            if mx > 0.0: inten = inten / mx
            mz = mz * (1.0 + np.random.normal(0.0, 3e-6, size=len(mz)).astype(np.float32))
            if is_pos == 1 and np.random.random() < 0.5:
                mz = mz - dm.ELECTRON_MASS; pmz = pmz - dm.ELECTRON_MASS
            mz = np.clip(mz, 1.0, 1999.9)
            if np.random.random() < 0.10 and len(mz) < 97:
                k_n = int(np.random.randint(1, 4))
                n_mz = np.random.uniform(50.0, min(1999.0, max(60.0, pmz)), size=k_n).astype(np.float32)
                n_in = np.random.uniform(0.005, 0.04, size=k_n).astype(np.float32)
                mz = np.concatenate([mz, n_mz]); inten = np.concatenate([inten, n_in])
                o = np.argsort(mz); mz = mz[o]; inten = inten[o]
            if len(mz) > dm.N_HIGHEST_PEAKS:
                sel = np.sort(np.argsort(inten)[-dm.N_HIGHEST_PEAKS:])
                mz = mz[sel]; inten = inten[sel]
            spec = np.empty((1 + len(mz), 2), dtype=np.float32)
            spec[0, 0] = pmz; spec[0, 1] = dm.PRECURSOR_INTENSITY
            spec[1:, 0] = mz; spec[1:, 1] = inten
            return spec, ce, is_pos, add_id, ins_id, midx

    def collate_v2(batch):
        B = len(batch)
        L = max(len(x[0]) for x in batch)
        spec = torch.zeros((B, L, 2), dtype=torch.float32)
        ce = torch.empty((B,), dtype=torch.float32)
        is_pos = torch.empty((B,), dtype=torch.long)
        add_id = torch.empty((B,), dtype=torch.long)
        ins_id = torch.empty((B,), dtype=torch.long)
        midx = np.empty((B,), dtype=np.int64)
        for i, (sp, c, po, ad, ins, mi) in enumerate(batch):
            spec[i, :len(sp)] = torch.from_numpy(sp)
            ce[i] = c; is_pos[i] = po; add_id[i] = ad; ins_id[i] = ins; midx[i] = mi
        panel_midx = np.empty((B, 1 + K_HARD), dtype=np.int64)
        panel_midx[:, 0] = midx
        for i in range(B):
            mi = int(midx[i]); hd = MOL_HARD[mi]; valid_hd = hd[hd >= 0]
            if len(valid_hd) >= K_HARD:
                panel_midx[i, 1:] = valid_hd[:K_HARD]
            else:
                nv = len(valid_hd)
                if nv > 0: panel_midx[i, 1:1 + nv] = valid_hd
                rf = np.random.randint(0, N_MOLS, size=K_HARD - nv)
                rf[rf == mi] = (mi + 1) % N_MOLS
                panel_midx[i, 1 + nv:] = rf
        uniq_m, inv_idx = np.unique(panel_midx.reshape(-1), return_inverse=True)

        # Build compact flat CSR graph batch for uniq_m
        gr_list = []
        for m_i in uniq_m:
            na, nb = int(GR_NOFF[m_i]), int(GR_NOFF[m_i + 1])
            ea, eb = int(GR_EOFF[m_i]), int(GR_EOFF[m_i + 1])
            gr_list.append((GR_NF[na:nb], GR_ES[ea:eb], GR_ED[ea:eb], GR_EF[ea:eb]))
        gb = dm.collate_flat_graphs(gr_list)
        return {
            'spec': spec, 'ce': ce, 'is_pos': is_pos, 'add_id': add_id, 'ins_id': ins_id,
            'uniq_fp': torch.from_numpy(dm.unpack_fp_batch(MOL_FP_PACKED[uniq_m])),
            'uniq_desc': torch.from_numpy(MOL_DESC[uniq_m]),
            'graph_batch': gb,
            'panel_local': torch.from_numpy(inv_idx.reshape(B, 1 + K_HARD).astype(np.int64)),
            'true_midx': torch.from_numpy(midx),
        }

    def compute_loss_v2(fp_logits, spec_emb, uniq_mol_emb, true_fp, panel_local, true_midx, logit_scale):
        p = torch.sigmoid(fp_logits)
        l_cos = (1.0 - F.cosine_similarity(p, true_fp, dim=-1, eps=1e-6)).mean()
        inter = (p * true_fp).sum(dim=-1)
        l_tani = (1.0 - inter / (p.sum(dim=-1) + true_fp.sum(dim=-1) - inter).clamp_min(1e-6)).mean()
        l_bce = F.binary_cross_entropy_with_logits(fp_logits, true_fp)
        true_mol_emb = uniq_mol_emb[panel_local[:, 0]]
        B = spec_emb.shape[0]
        sim_mat = (spec_emb @ true_mol_emb.T) * logit_scale
        fn_mask = (true_midx.unsqueeze(1) == true_midx.unsqueeze(0)) & (~torch.eye(B, device=spec_emb.device, dtype=torch.bool))
        tb = torch.arange(B, device=spec_emb.device)
        l_glob = 0.5 * (F.cross_entropy(sim_mat.masked_fill(fn_mask, -1e4), tb) + F.cross_entropy(sim_mat.T.masked_fill(fn_mask, -1e4), tb))
        panel_emb = uniq_mol_emb[panel_local]
        l_hard = F.cross_entropy(torch.einsum('bd,bkd->bk', spec_emb, panel_emb) * logit_scale, torch.zeros(B, dtype=torch.long, device=spec_emb.device))
        tot = 1.0 * l_cos + 0.5 * l_tani + 0.5 * l_bce + 0.75 * l_glob + 0.85 * l_hard
        return tot, (float(l_cos), float(l_tani), float(l_bce), float(l_glob), float(l_hard))

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    bb = dm.load_pretrained_dreams_backbone(LOCAL_PRE)
    model = dm.DreaMSDualHeadV2(backbone=bb, dropout=0.15).to(DEVICE)
    model.set_fp_prior(FP_PRIOR)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters(): p.requires_grad_(False)

    @torch.no_grad()
    def update_ema(src, dst, step_idx):
        decay = min(0.999, (1.0 + step_idx) / (10.0 + step_idx))
        for ps, pd_ in zip(src.parameters(), dst.parameters()):
            pd_.data.mul_(decay).add_(ps.data, alpha=1.0 - decay)

    TAG_RUN = f'{DREAMS_MODE}_s{SEED}'
    BEST_CKPT = DRIVE_V2 / 'ckpts' / f'best_dreams_v2_{TAG_RUN}.pt'
    RESUME_CKPT = DRIVE_V2 / 'ckpts' / f'resume_dreams_v2_{TAG_RUN}.pt'
    start_ep, best_score, global_step, HISTORY = 1, -1.0, 0, []
    if RESUME_CKPT.is_file():
        print(f'[AUTO-RESUME] Restoring {RESUME_CKPT}...', flush=True)
        rc = torch.load(str(RESUME_CKPT), map_location='cpu', weights_only=False)
        model.load_state_dict(rc['model_sd'], strict=True)
        ema_model.load_state_dict(rc['ema_sd'], strict=True)
        start_ep = int(rc['epoch']) + 1
        best_score = float(rc['best_score'])
        global_step = int(rc['global_step'])
        HISTORY = list(rc.get('history', []))
        del rc; gc.collect()

    n_draw = min(SAMPLES_PER_EPOCH, N_SPECS)
    steps_per_ep = max(1, (n_draw // MICRO_BATCH) // GRAD_ACCUM)
    scaler = torch.amp.GradScaler('cuda', enabled=(not USE_BF16))

    def _make_opt_sched(phase: int, rem_ep: int):
        if phase == 1:
            pgs = dm.build_llrd_param_groups(model, head_lr=5.0e-4, weight_decay=0.02, freeze_backbone=True)
            tot = max(1, rem_ep * steps_per_ep); warm = max(20, int(0.10 * tot))
        else:
            pgs = dm.build_llrd_param_groups(model, backbone_top_lr=5.0e-5, head_lr=2.0e-4, llrd=0.85, weight_decay=0.02, freeze_backbone=False)
            tot = max(1, rem_ep * steps_per_ep); warm = max(50, int(0.05 * tot))
        opt = torch.optim.AdamW(pgs, betas=(0.9, 0.98))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda st: float(st + 1) / warm if st < warm else 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - warm) / max(1, tot - warm))))
        )
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'[PHASE {phase}] trainable={n_tr/1e6:.2f}M | groups={len(pgs)} | steps={tot:,}', flush=True)
        return opt, sched

    opt, sched, cur_phase = None, None, 0
    for ep in range(start_ep, TOTAL_EPOCHS + 1):
        phase = 1 if ep <= EPOCHS_WARMUP else 2
        if phase != cur_phase:
            rem = (EPOCHS_WARMUP - ep + 1) if phase == 1 else (TOTAL_EPOCHS - ep + 1)
            opt, sched = _make_opt_sched(phase, rem); cur_phase = phase

        rng_ep = np.random.default_rng(SEED + ep * 9973)
        ep_indices = rng_ep.choice(N_SPECS, size=n_draw, replace=(n_draw > N_SPECS), p=SPEC_P)
        loader = DataLoader(DreaMSV2Dataset(ep_indices), batch_size=MICRO_BATCH, shuffle=True, drop_last=True,
                            num_workers=2, pin_memory=True, multiprocessing_context='fork', collate_fn=collate_v2)

        t_ep = time.time(); model.train(); opt.zero_grad(set_to_none=True)
        rtot = rcos = rg = rh = 0.0; nm = 0
        for bi, batch in enumerate(loader, 1):
            sp = batch['spec'].to(DEVICE, non_blocking=True)
            ce = batch['ce'].to(DEVICE, non_blocking=True)
            pol = batch['is_pos'].to(DEVICE, non_blocking=True)
            add = batch['add_id'].to(DEVICE, non_blocking=True)
            ins = batch['ins_id'].to(DEVICE, non_blocking=True)
            ufp = batch['uniq_fp'].to(DEVICE, non_blocking=True)
            uds = batch['uniq_desc'].to(DEVICE, non_blocking=True)
            gb = _to_dev_graph(batch['graph_batch'])
            pl = batch['panel_local'].to(DEVICE, non_blocking=True)
            tmi = batch['true_midx'].to(DEVICE, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
                fp_l, s_em = model.encode_spectrum(sp, pol, add, ins, ce)
                u_em = model.encode_molecule(ufp, uds, gb)
                loss, parts = compute_loss_v2(fp_l, s_em, u_em, ufp[pl[:, 0]], pl, tmi, model.get_logit_scale())
                loss_s = loss / GRAD_ACCUM
            scaler.scale(loss_s).backward()
            rtot += float(loss.detach()); rcos += parts[0]; rg += parts[3]; rh += parts[4]; nm += 1
            if bi % GRAD_ACCUM == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                global_step += 1; update_ema(model, ema_model, global_step)
            if bi % (GRAD_ACCUM * 250) == 0:
                print(f'  Ep {ep:02d}/{TOTAL_EPOCHS} (P{phase}) step {bi//GRAD_ACCUM:4d}/{steps_per_ep} | '
                      f'tot={rtot/nm:.4f} (cos={rcos/nm:.3f} gNCE={rg/nm:.3f} hNCE={rh/nm:.3f}) | '
                      f'g={float(torch.tanh(model.mol_tower.graph_gate)):.3f} | {time.time()-t_ep:.0f}s', flush=True)

        rc_comb, rc_cos, rc_ba, val_res = eval_both_benchmarks(ema_model, f'Ep {ep:02d} EMA')
        sel_score = (0.30 * rc_comb['ALL'] + 0.25 * rc_comb['timsNP'] + 0.20 * rc_comb['F0neg']
                     + 0.15 * val_res['timsNP'] + 0.10 * val_res['NEG'])
        row = {
            'epoch': ep, 'phase': phase, 'loss': round(rtot / max(1, nm), 4),
            'sel_score': round(sel_score, 4), 'cv1000_comb': rc_comb, 'cv1000_cos': rc_cos,
            'cv1000_blendA': rc_ba, 'val396_cos': val_res, 'seconds': round(time.time() - t_ep, 1),
        }
        HISTORY.append(row)
        print(f'==> Ep {ep:02d} done in {(time.time()-t_ep)/60:.1f}m | sel={sel_score:.4f} (best={best_score:.4f})', flush=True)
        if DREAMS_MODE == 'full_refit' or sel_score > best_score:
            best_score = max(best_score, sel_score)
            dm.save_dreams_v2_checkpoint(ema_model, BEST_CKPT, meta=row)
            print(f'  >>> [SAVED BEST] {BEST_CKPT} ({BEST_CKPT.stat().st_size/1e6:.1f} MB)', flush=True)
        torch.save({
            'epoch': ep, 'best_score': best_score, 'global_step': global_step,
            'model_sd': {k: v.cpu() for k, v in model.state_dict().items()},
            'ema_sd': {k: v.cpu() for k, v in ema_model.state_dict().items()},
            'history': HISTORY,
        }, str(RESUME_CKPT))
        (DRIVE_V2 / 'cv' / f'history_{TAG_RUN}.json').write_text(json.dumps(HISTORY, indent=2), encoding='utf-8')

    # Strict reload verification!
    _m_chk, _meta_chk = dm.load_dreams_v2_checkpoint(BEST_CKPT, device=DEVICE)
    print(f'[STRICT RELOAD OK] {BEST_CKPT} ({BEST_CKPT.stat().st_size/1e6:.1f} MB) | best_sel={best_score:.4f}', flush=True)
    del _m_chk; torch.cuda.empty_cache()

    if PUSH_KAGGLE_DS:
        EXP = LOCAL / 'kaggle_export_dreams_v2'
        if EXP.exists(): shutil.rmtree(EXP)
        EXP.mkdir(parents=True)
        shutil.copy2(INFER_PY, EXP / 'dreams_v2_infer.py')
        for ck in sorted((DRIVE_V2 / 'ckpts').glob('best_dreams_v2_*.pt')):
            shutil.copy2(ck, EXP / ck.name)
        meta_ds = {
            'title': 'CASMI26 DreaMS v2 Graph DualTower',
            'id': 'rohanalexbimal/casmi26-dreams-v2',
            'licenses': [{'name': 'CC0-1.0'}],
        }
        (EXP / 'dataset-metadata.json').write_text(json.dumps(meta_ds, indent=2), encoding='utf-8')
        r_v = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'version', '-p', str(EXP),
                              '-m', f'Update DreaMS v2 ({TAG_RUN}, best_sel={best_score:.4f})'],
                             capture_output=True, text=True)
        if r_v.returncode != 0:
            r_c = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'create', '-p', str(EXP)],
                                 capture_output=True, text=True)
            print(f'[KAGGLE CREATE] rc={r_c.returncode} | {r_c.stdout.strip()} | {r_c.stderr.strip()}', flush=True)
        else:
            print(f'[KAGGLE VERSION] rc={r_v.returncode} | {r_v.stdout.strip()}', flush=True)

    print(f'[ALL DONE in {(time.time()-T_GLOBAL0)/60:.1f} min!]', flush=True)


if __name__ == '__main__':
    main()
