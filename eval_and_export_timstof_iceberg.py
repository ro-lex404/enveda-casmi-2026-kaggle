# ==============================================================================
# CASMI 2026 — 3-HEAD timsTOF-ICEBERG ZERO-LEAK VAL396 GATE
#              + FAST 2-EP FULL REFIT (~25m) + AUTO KAGGLE DATASET EXPORT
#
# Runs in ONE pass on Colab L4:
#   Part A (~3 min): Evaluates MultiIntenJoint (gen.pt ONCE + msg_all +
#     timstof_cv + puretims_cv) across ALL 302 POS mols in val396 -> exact
#     zero-leak Same-FM Solo MRR, gl_fuse Step-6 POS (2,000-boot P>0), Arm 'b'
#     7/7, and gentle MIST additive check! Saves timstof_iceberg_val396_v1.pt.
#   Part B (~25 min if RUN_FULL_REFIT=1): 2-epoch pure-timsTOF full_refit
#     (fresh seed 20261209, LR=2e-5, L2_SP=1e-3, BS=24, 100% timsTOF spectra)
#     -> saves best_puretims_inten_full_refit.pt (strict reload verified).
#   Part C (~10s): Auto-creates/updates private Kaggle dataset
#     `rohanalexbimal/casmi26-timstof-iceberg-inten-v1` with all checkpoints +
#     `ice_runner_multi.py` so V19-A can attach it immediately tonight!
# ==============================================================================
import copy
import gc
import importlib
import importlib.machinery
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path

T_START = time.time()
RUN_FULL_REFIT = os.environ.get('RUN_FULL_REFIT', '1') == '1'
PUSH_KAGGLE_DS = os.environ.get('PUSH_KAGGLE_DS', '1') == '1'
SEED_FULL = 20261209
ELECTRON_MASS_DA = 0.00054858

if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
DRIVE_I = Path('/content/drive/MyDrive/casmi26_iceberg_tims')
CKPT_DIR = DRIVE_I / 'ckpts'
LOCAL = Path('/content/ice_ft_work')
LOCAL.mkdir(parents=True, exist_ok=True)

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
import torch.nn as nn
from numba import njit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rdmd
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore', category=SyntaxWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
assert torch.cuda.is_available(), 'CUDA required!'
DEVICE = torch.device('cuda')
print(f'[SETUP] GPU={torch.cuda.get_device_name(0)} | RUN_FULL_REFIT={RUN_FULL_REFIT} | PUSH_KAGGLE_DS={PUSH_KAGGLE_DS}', flush=True)


def dl_ds(slug: str, name: str) -> Path:
    dst = LOCAL / name
    if dst.exists() and any(dst.rglob('*')):
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                    '-d', slug, '-p', str(dst), '--unzip'], check=True)
    return dst


ICE_PKG = dl_ds('ahmedberatozer/casmi26-iceberg', 'casmi26_iceberg')
VAL_DIR = dl_ds('rohanalexbimal/casmi26-offline-val396-cache-v1', 'val396_cache')
if not (VAL_DIR / 'ice_runner_multi.py').is_file():
    subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                    'rohanalexbimal/casmi26-offline-val396-cache-v1',
                    '-f', 'ice_runner_multi.py', '-p', str(VAL_DIR), '--force'], check=True)
if str(VAL_DIR) not in sys.path:
    sys.path.insert(0, str(VAL_DIR))
import gl_fuse


# ── Wire ICEBERG Shim & Load Multi-Head Models ──
class _Anything:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return _Anything()
    def __getattr__(self, k):
        if k.startswith('__'): raise AttributeError(k)
        return _Anything()
    def __getitem__(self, k): return _Anything()
    def __setitem__(self, k, v): pass
    def __iter__(self): return iter(())
    def __bool__(self): return False


class _StubModule(types.ModuleType):
    def __getattr__(self, k):
        if k.startswith('__'): raise AttributeError(k)
        v = type(k, (_Anything,), {}) if k[:1].isupper() else _Anything()
        setattr(self, k, v)
        return v


class _StubFinder:
    def __init__(self, roots): self.roots = set(roots)
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] not in self.roots: return None
        return importlib.machinery.ModuleSpec(name, self, is_package=True)
    def create_module(self, spec):
        m = _StubModule(spec.name); m.__path__ = []; return m
    def exec_module(self, module): pass


if 'pytorch_lightning' not in sys.modules:
    try:
        importlib.import_module('pytorch_lightning')
    except Exception:
        pl_mod = _StubModule('pytorch_lightning'); pl_mod.__path__ = []

        class _LM(nn.Module):
            def __init__(self, *a, **k): super().__init__()
            def save_hyperparameters(self, *a, **k): pass
            def freeze(self):
                for p in self.parameters(): p.requires_grad = False
                self.eval()
            def log(self, *a, **k): pass

        pl_mod.LightningModule = _LM
        sys.modules['pytorch_lightning'] = pl_mod
        sys.meta_path.insert(0, _StubFinder(['pytorch_lightning']))

for p_str in (str(ICE_PKG / 'src'), str(ICE_PKG / 'shim')):
    while p_str in sys.path:
        sys.path.remove(p_str)
    sys.path.insert(0, p_str)
for k in [k for k in sys.modules if k.split('.')[0] in ('dgl', 'torch_scatter', 'ms_pred')]:
    del sys.modules[k]
importlib.invalidate_caches()
for pname in ('ms_pred.common.plot_utils', 'ms_pred.nn_utils.tune_utils', 'ms_pred.nn_utils.base_hyperopt'):
    mod = types.ModuleType(pname); sys.modules[pname] = mod
for fn in ('plot_mol_as_vector', 'plot_compare_ms', 'plot_ms'):
    setattr(sys.modules['ms_pred.common.plot_utils'], fn, lambda *x, **k: None)
_miss = [m for m in ('pygmtools', 'h5py', 'multiprocess', 'platformdirs', 'yaml', 'torchmetrics', 'tqdm') if importlib.util.find_spec(m) is None]
if _miss:
    sys.meta_path.insert(0, _StubFinder(_miss))

import ms_pred.common as mcommon
import ms_pred.common.chem_utils as mcu
import ms_pred.nn_utils as mnnu
import ms_pred.nn_utils.nn_utils as mnnu_mod
import ms_pred.nn_utils.dgl_modules as mdglm
from ms_pred.iceberg import gen_model, inten_model
from ms_pred.magma.fragmentation import FRAGMENT_ENGINE_PARAMS

mcu.user_cache_dir = lambda name, *x, **k: os.path.join(tempfile.gettempdir(), 'ice_ms_pred_cache', name)
MAX_BROKEN_BONDS = FRAGMENT_ENGINE_PARAMS['max_broken_bonds']


def _apply_speed_patches():
    def _pack_padded_tensor(inp, lengths):
        lengths = torch.as_tensor(lengths, device=inp.device).long()
        mask = torch.arange(inp.shape[1], device=inp.device)[None, :] < lengths[:, None]
        return inp[mask]

    def _ggc_forward(self, graph, feat, etypes=None):
        zero_pad = feat.new_zeros((feat.shape[0], self._out_feats - feat.shape[1]))
        feat = torch.cat([feat, zero_pad], -1)
        src, dst = graph.edges()
        src = src.long(); dst = dst.long()
        groups = [(i, torch.nonzero(etypes == i, as_tuple=True)[0]) for i in range(self._n_etypes)]
        groups = [(i, e) for i, e in groups if e.numel() > 0]
        for _ in range(self._n_steps):
            m = feat.new_zeros((src.numel(), self._out_feats))
            for i, e in groups:
                m[e] = self.linears[i](feat[src[e]])
            a = feat.new_zeros((feat.shape[0], self._out_feats)).index_add_(0, dst, m)
            feat = self.gru(a, feat)
        return feat

    mnnu.pack_padded_tensor = _pack_padded_tensor
    mnnu_mod.pack_padded_tensor = _pack_padded_tensor
    mdglm.GatedGraphConv.forward = _ggc_forward


_apply_speed_patches()


# ── Numba exact ice_runner.py kernels ──
COV_ADDUCTS = ('[M+H]+', '[M+Na]+')
SUM_CE = (20.0, 40.0, 60.0)
LOG4 = np.log(4.0)
SIM_EPS = 1e-9
VALID_ELS = set(mcommon.VALID_ELEMENTS)


@njit(cache=False)
def clean_peaks(mz, it, prec_mz, floor, topk, max_over_prec):
    n = len(mz)
    if n == 0: return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] > mx: mx = it[i]
    if mx <= 0: return np.empty(0, np.float32), np.empty(0, np.float32)
    thr = floor * mx; c = 0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] >= thr and mz[i] > 0: c += 1
    idx = np.empty(c, np.int64); j = 0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] >= thr and mz[i] > 0:
            idx[j] = i; j += 1
    if c > topk:
        v = np.empty(c, np.float64)
        for i in range(c): v[i] = it[idx[i]]
        o = np.argsort(v)[c - topk:]
        k2 = np.empty(topk, np.int64)
        for i in range(topk): k2[i] = idx[o[i]]
        idx = k2; c = topk
    om = np.empty(c, np.float64); oi = np.empty(c, np.float32)
    for i in range(c): om[i] = mz[idx[i]]; oi[i] = it[idx[i]] / mx
    o = np.argsort(om)
    om2 = np.empty(c, np.float32); oi2 = np.empty(c, np.float32)
    for i in range(c): om2[i] = om[o[i]]; oi2[i] = oi[o[i]]
    return om2, oi2


@njit(cache=False, fastmath=True)
def _weights(it, power=1.0, ent_weight=True):
    n = len(it); p = np.empty(n, np.float64); s = 0.0
    for i in range(n): v = it[i] ** power; p[i] = v; s += v
    if s <= 0: return p
    for i in range(n): p[i] /= s
    if ent_weight:
        S = 0.0
        for i in range(n):
            if p[i] > 0: S -= p[i] * np.log(p[i])
        if S < 3.0:
            w = 0.25 + 0.25 * S; s2 = 0.0
            for i in range(n): p[i] = p[i] ** w; s2 += p[i]
            if s2 > 0:
                for i in range(n): p[i] /= s2
    return p


@njit(cache=False, fastmath=True)
def prep_query(mz, it, floor=0.002, topk=256):
    n = len(mz); mx = 0.0
    for i in range(n):
        if it[i] > mx: mx = it[i]
    if mx <= 0: return np.empty(0, np.float64), np.empty(0, np.float64)
    thr = floor * mx; c = 0
    for i in range(n):
        if it[i] >= thr: c += 1
    idx = np.empty(c, np.int64); j = 0
    for i in range(n):
        if it[i] >= thr: idx[j] = i; j += 1
    if c > topk:
        v = np.empty(c, np.float64)
        for i in range(c): v[i] = it[idx[i]]
        o = np.argsort(v)[c - topk:]
        k2 = np.empty(topk, np.int64)
        for i in range(topk): k2[i] = idx[o[i]]
        k2.sort(); idx = k2; c = topk
    om = np.empty(c, np.float64); oi = np.empty(c, np.float64)
    for i in range(c): om[i] = mz[idx[i]]; oi[i] = it[idx[i]]
    return om, _weights(oi, 1.0, True)


@njit(cache=False, fastmath=True)
def entropy_sim(qmz, qp, cmz, cp, tol=0.01, ppm_tol=20.0):
    n = len(qmz); m = len(cmz)
    if n == 0 or m == 0: return 0.0
    SA = 0.0
    for x in range(n):
        if qp[x] > 0: SA -= qp[x] * np.log(qp[x])
    SB = 0.0
    for x in range(m):
        if cp[x] > 0: SB -= cp[x] * np.log(cp[x])
    SAB = 0.0; i = 0; j = 0
    while i < n and j < m:
        t = tol; pt = qmz[i] * ppm_tol * 1e-6
        if pt > t: t = pt
        d = qmz[i] - cmz[j]
        if d < -t: v = qp[i] * 0.5; i += 1
        elif d > t: v = cp[j] * 0.5; j += 1
        else: v = (qp[i] + cp[j]) * 0.5; i += 1; j += 1
        if v > 0: SAB -= v * np.log(v)
    while i < n:
        v = qp[i] * 0.5
        if v > 0: SAB -= v * np.log(v)
        i += 1
    while j < m:
        v = cp[j] * 0.5
        if v > 0: SAB -= v * np.log(v)
        j += 1
    s = 1.0 - (2.0 * SAB - SA - SB) / LOG4
    if s < SIM_EPS: return 0.0
    if s > 1.0: return 1.0
    return s


def instr_token(s):
    if s is None or (isinstance(s, float) and np.isnan(s)): return 'QTOF'
    t = str(s).lower()
    if any(k in t for k in ('orbitrap', 'qft', 'ftms', 'hybrid ft', 'itft', 'exactive', 'ft-icr', 'fticr')):
        return 'Orbitrap'
    return 'QTOF'


def ce_bucket_from_row(r):
    units = str(getattr(r, 'collision_energy_units', getattr(r, 'collision_energy_orig_units', '')) or '')
    ce_ev = getattr(r, 'collision_energy_ev', None)
    ce_orig = getattr(r, 'collision_energy_orig', None)
    ce = np.nan
    if units == 'NCE' and ce_orig is not None:
        vs = [float(x) for x in re.findall(r'[0-9]+\.?[0-9]*', str(ce_orig))]
        if vs: ce = float(np.mean(vs))
    if not np.isfinite(ce) and ce_ev is not None:
        try:
            arr = np.asarray(ce_ev, dtype=np.float64).reshape(-1)
            arr = arr[np.isfinite(arr) & (arr > 0)]
            if len(arr): ce = float(arr.mean())
        except Exception:
            pass
    if not np.isfinite(ce) and ce_orig is not None:
        vs = [float(x) for x in re.findall(r'[0-9]+\.?[0-9]*', str(ce_orig)) if 0 < float(x) < 300]
        if vs: ce = float(np.mean(vs))
    if not np.isfinite(ce): return np.nan
    return max(5.0, min(150.0, float(np.round(ce / 5.0) * 5.0)))


def post_spec(sp_np, k=100):
    sp_np = sp_np[sp_np[:, 1] > 0]
    if len(sp_np) == 0: return np.zeros(0, np.float32), np.zeros(0, np.float32)
    key = np.round(sp_np[:, 0].astype(np.float64), 4)
    u, inv = np.unique(key, return_inverse=True)
    it = np.bincount(inv, weights=sp_np[:, 1].astype(np.float64))
    if len(u) > k:
        o = np.argsort(-it)[:k]; u, it = u[o], it[o]
    o = np.argsort(u); u, it = u[o], it[o]
    return u.astype(np.float32), (it / max(float(it.max()), 1e-12)).astype(np.float32)


def merge_specs(specs):
    mz = np.concatenate([s[0] for s in specs])
    it = np.concatenate([s[1] / max(float(s[1].max()), 1e-12) for s in specs])
    k = np.round(mz, 4); u, inv = np.unique(k, return_inverse=True)
    w = np.bincount(inv, weights=it)
    return u, w / max(float(w.max()), 1e-12)


_ICE_CANON_CACHE = {}


def ice_canon(smi, max_atoms=96):
    if smi in _ICE_CANON_CACHE: return _ICE_CANON_CACHE[smi]
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None or m.GetNumAtoms() == 0 or m.GetNumAtoms() > max_atoms or len(Chem.GetMolFrags(m)) != 1:
            _ICE_CANON_CACHE[smi] = None; return None
        if not ({a.GetSymbol() for a in m.GetAtoms()} <= VALID_ELS):
            _ICE_CANON_CACHE[smi] = None; return None
        r = mcommon.smiles_from_inchi(mcommon.inchi_from_smiles(mcommon.rm_stereo(str(smi))))
        if not r or Chem.MolFromSmiles(r) is None:
            _ICE_CANON_CACHE[smi] = None; return None
        _ICE_CANON_CACHE[smi] = r; return r
    except Exception:
        _ICE_CANON_CACHE[smi] = None; return None


# ── Load gen.pt (FROZEN) + 3 inten.pt heads ──
gen_ck = torch.load(str(ICE_PKG / 'ckpt' / 'gen.pt'), map_location='cpu', weights_only=True)
gen_net = gen_model.FragGNN(**gen_ck['hyper_parameters']).to(DEVICE).eval()
gen_net.load_state_dict(gen_ck['state_dict'], strict=True)
for p in gen_net.parameters(): p.requires_grad = False

base_ck = torch.load(str(ICE_PKG / 'ckpt' / 'inten.pt'), map_location='cpu', weights_only=True)
ORIG_INTEN_HP = dict(base_ck['hyper_parameters'])
ORIG_INTEN_SD = {k: v.clone() for k, v in base_ck['state_dict'].items()}

CK_TIMS = CKPT_DIR / 'best_timstof_inten_cv_zeroleak.pt'
CK_PURE = CKPT_DIR / 'best_puretims_inten_cv_zeroleak.pt'
assert CK_TIMS.is_file() and CK_PURE.is_file(), f'Need both checkpoints: {CK_TIMS}, {CK_PURE}'


def _load_inten(p):
    ck = torch.load(str(p), map_location='cpu', weights_only=True)
    m = inten_model.IntenGNN(**ck['hyper_parameters']).to(DEVICE).eval()
    m.load_state_dict(ck['state_dict'], strict=True)
    for pr in m.parameters(): pr.requires_grad = False
    return m


HEAD_NAMES = ['msg_all', 'tims_cv', 'pure_cv']
HEAD_MODELS = [_load_inten(ICE_PKG / 'ckpt' / 'inten.pt'), _load_inten(CK_TIMS), _load_inten(CK_PURE)]
print(f'[LOADED] gen.pt (FROZEN) + 3 inten heads: {HEAD_NAMES}', flush=True)


def run_frozen_gen_and_build_inten_inputs(smis, adducts, instruments, ces, precs):
    B = len(smis)
    with torch.no_grad():
        frag_preds, root_reprs = gen_net.predict_mol(
            root_smi=smis, collision_eng=ces, precursor_mz=precs,
            instrument=instruments if gen_net.embed_instrument else None,
            adduct=adducts, threshold=0.0, device=DEVICE, max_nodes=100, canonical_root_smi=True,
        )
        num_frags = frag_preds['nfrags']
        max_nfrags = torch.max(num_frags)
        ind_maps = torch.arange(B, device=DEVICE).repeat_interleave(num_frags)
        rep_roots, _, _ = mnnu.slice_batched_graph(root_reprs, ind_maps)
        frag_mask = mnnu.pack_padded_tensor(frag_preds['frags'], num_frags)
        frag_graphs = mnnu.batched_mask_subgraph(
            rep_roots,
            mnnu.pack_padded_tensor(frag_mask, frag_preds['natoms'].repeat_interleave(num_frags)),
            frag_mask.sum(dim=-1),
        )
        broken_bonds = frag_preds['brokens']
        nhs = frag_preds['frag_form_vecs'][:, :, mcommon.element_to_ind['H']]
        max_add_hs = broken_bonds[:, :max_nfrags]
        max_remove_hs = torch.min(broken_bonds, nhs)[:, :max_nfrags]
        mass_offset = torch.tensor(
            [(mcommon.ion2mass[add], -mcommon.ELECTRON_MASS) if mcommon.is_positive_adduct(add[-1]) else
             (mcommon.ion2mass[add], mcommon.ELECTRON_MASS) for add in adducts], device=DEVICE)[:, :, None] + (
            (torch.arange(MAX_BROKEN_BONDS * 2 + 1, device=DEVICE)[None, None, :] - MAX_BROKEN_BONDS)
            * mcommon.CHEM_MASSES[mcommon.element_to_ind['H']].item()
        )
        masses = frag_preds['masses_no_adduct'][:, :max_nfrags, None, None] + mass_offset[:, None, :, :]
        adducts_t = torch.tensor([mcommon.ion2onehot_pos[a] for a in adducts], device=DEVICE, dtype=torch.float)
        ces_t = torch.tensor(ces, device=DEVICE, dtype=torch.float)
        precs_t = torch.tensor(precs, device=DEVICE, dtype=torch.float)
        inst_t = (torch.tensor([mcommon.instrument2onehot_pos[i] for i in instruments], device=DEVICE, dtype=torch.float)
                  if HEAD_MODELS[0].embed_instrument else None)
        root_forms = frag_preds['root_form_vec']
        frag_forms = frag_preds['frag_form_vecs'][:, :max_nfrags]
    return dict(
        graphs=frag_graphs, root_repr=root_reprs, ind_maps=ind_maps, num_frags=num_frags,
        broken=broken_bonds, collision_engs=ces_t, precursor_mzs=precs_t, adducts=adducts_t,
        instruments=inst_t, max_add_hs=max_add_hs, max_remove_hs=max_remove_hs,
        masses=masses, root_forms=root_forms, frag_forms=frag_forms,
    )


# ==============================================================================
# PART A (~3 min): SINGLE-PASS 3-HEAD EVALUATION ON ALL 396 VAL396 MOLECULES!
# ==============================================================================
print('\n' + '=' * 80)
print('PART A: 3-HEAD timsTOF-ICEBERG ZERO-LEAK END-TO-END VAL396 GATE')
print('=' * 80, flush=True)

VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))
ICE_OUT_ORIG = json.loads((VAL_DIR / 'ice_out.json').read_text(encoding='utf-8'))
GL_OUT = json.loads((VAL_DIR / 'gl_out.json').read_text(encoding='utf-8'))
VAL_TEST_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')
ALL_MIDS = sorted(VAL_TRUTH.keys())
BASE_TOP25 = {m: E004['prefusion'].get(m, [])[:25] for m in ALL_MIDS}

_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(64); _TAUT.SetMaxTransforms(64)
_KEY_CACHE = {}


def metric_key_and_fm(smi):
    if smi in _KEY_CACHE: return _KEY_CACHE[smi]
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    if m is None: _KEY_CACHE[smi] = ('', ''); return ('', '')
    fm = rdmd.CalcMolFormula(m)
    try:
        mt = _TAUT.Canonicalize(m); Chem.RemoveStereochemistry(mt)
        k = Chem.MolToInchiKey(mt)[:14]
    except Exception:
        Chem.RemoveStereochemistry(m); k = Chem.MolToInchiKey(m)[:14]
    _KEY_CACHE[smi] = (k, fm); return (k, fm)


TRUTH_KEYS = {m: metric_key_and_fm(VAL_TRUTH[m]['smiles'])[0] for m in ALL_MIDS}
TRUTH_FMS = {m: metric_key_and_fm(VAL_TRUTH[m]['smiles'])[1] for m in ALL_MIDS}
TOP25_FMS = {m: [metric_key_and_fm(s)[1] or f'__UNK_{i}' for i, s in enumerate(BASE_TOP25[m])] for m in ALL_MIDS}
SLICES = {
    'ALL_396': ALL_MIDS,
    'timsNP': [m for m in ALL_MIDS if str(VAL_TRUTH[m].get('source', '')).startswith('tims') or m.startswith('val_tnp_')],
    'Fold0': [m for m in ALL_MIDS if not (str(VAL_TRUTH[m].get('source', '')).startswith('tims') or m.startswith('val_tnp_'))],
}

# Load cached zero-leak jnliang + 2-Fold DreaMS + MIST
_jnl = torch.load(str(DRIVE_V / 'jnliang_val396_scores_ZEROLK_v2.pt'), map_location='cpu', weights_only=False)
V10_CV, V9_CV, CP_CV, V11_CV = _jnl['v10'], _jnl['v9'], _jnl['cp'], _jnl['v11']
DM2_COS = torch.load(str(DRIVE_V / 'dreams_2fold_phase2_v1.pt'), map_location='cpu', weights_only=False)['dm2_cos']
MIST_COS = torch.load(str(DRIVE_V / 'mist_val396_scores_v1.pt'), map_location='cpu', weights_only=False)['cos']

ICE3_CACHE_P = DRIVE_V / 'timstof_iceberg_val396_v1.pt'
if ICE3_CACHE_P.is_file():
    ICE_HEAD_SCORES = torch.load(str(ICE3_CACHE_P), map_location='cpu', weights_only=False)
    print(f'[INSTANT LOAD] 3-Head ICEBERG val396 scores from {ICE3_CACHE_P}', flush=True)
else:
    t0 = time.time()
    by_mid = {str(m): g for m, g in VAL_TEST_DF.groupby('molecule_id', sort=False)}
    plans, cands_by_mid = {}, {}
    for m in ALL_MIDS:
        g = by_mid.get(m)
        if g is None: continue
        # Score exact same multi-isomer candidates that ICEBERG scores in pipeline
        fm_cnt = defaultdict(int)
        for f in TOP25_FMS[m]: fm_cnt[f] += 1
        cs = [s for s, f in zip(BASE_TOP25[m], TOP25_FMS[m]) if fm_cnt[f] >= 2 and ice_canon(s) is not None]
        if len(cs) < 2: continue
        pl = []
        for r in g.itertuples(index=False):
            ad = str(getattr(r, 'adduct', '') or '')
            md = str(getattr(r, 'ionization_mode', '') or '').lower()
            if ad not in COV_ADDUCTS or not md.startswith('pos'): continue
            prec = float(r.precursor_mz)
            mz = np.asarray(r.ms2_mzs, np.float64); it = np.asarray(r.ms2_normalized_intensities, np.float64)
            m1, i1 = clean_peaks(mz, it, prec, 0.001, 512, 2.0)
            cm, ci = clean_peaks(m1.astype(np.float64), i1.astype(np.float64), prec, 0.001, 512, 2.0)
            qm, qp = prep_query(cm.astype(np.float64), ci.astype(np.float64))
            if len(qm) < 2: continue
            pl.append((qm, qp, ad, instr_token(getattr(r, 'instrument_type', '')), ce_bucket_from_row(r)))
        if pl:
            plans[m] = pl; cands_by_mid[m] = cs

    jobs = set()
    for m, pl in plans.items():
        for _, _, ad, ins, ceb in pl:
            ces = (ceb,) if np.isfinite(ceb) else SUM_CE
            for s in cands_by_mid[m]:
                cs = ice_canon(s)
                if cs is not None:
                    for ce in ces: jobs.add((cs, ad, ins, float(ce)))
    conds = defaultdict(list)
    for cs, ad, ins, ce in sorted(jobs):
        conds[(ad, ins, ce)].append(cs)
    print(f'[3-HEAD PASS] Scoring {len(plans)} POS mols ({len(jobs):,} unique jobs, gen.pt ONCE + 3 inten heads)...', flush=True)

    pred_cache = {}
    t_gen = 0.0; t_int = 0.0; n_err = 0
    with torch.no_grad():
        for (ad, ins, ce), smis in conds.items():
            smis = sorted(smis, key=lambda x: (len(x), x))
            i = 0
            while i < len(smis):
                L = len(smis[min(i + 64, len(smis)) - 1])
                bs = 64 if L <= 60 else (32 if L <= 90 else 16)
                sub = smis[i:i + bs]; i += len(sub)
                try:
                    tg0 = time.time()
                    inp = run_frozen_gen_and_build_inten_inputs(sub, [ad] * len(sub), [ins] * len(sub), [ce] * len(sub), [0.0] * len(sub))
                    t_gen += time.time() - tg0
                    ti0 = time.time()
                    per_mol = [[] for _ in range(len(sub))]
                    for hm in HEAD_MODELS:
                        ip = hm.predict(
                            graphs=inp['graphs'], root_reprs=inp['root_repr'], ind_maps=inp['ind_maps'],
                            num_frags=inp['num_frags'], max_breaks=inp['broken'], max_add_hs=inp['max_add_hs'],
                            max_remove_hs=inp['max_remove_hs'], masses=inp['masses'], root_forms=inp['root_forms'],
                            frag_forms=inp['frag_forms'], adducts=inp['adducts'], collision_engs=inp['collision_engs'],
                            instruments=inp['instruments'], precursor_mzs=inp['precursor_mzs'],
                        )
                        mu = inp['masses'] if hm.include_unshifted_mz else inp['masses'][:, :, :1, :].contiguous()
                        for bi, (inten_p, ms, nf) in enumerate(zip(ip['spec'], mu, inp['num_frags'])):
                            sp = torch.stack((ms[:nf].reshape(-1), inten_p.reshape(-1)), dim=1)
                            pm, pi = post_spec(sp.float().cpu().numpy())
                            per_mol[bi].append((pm.astype(np.float64), pi.astype(np.float64)))
                    t_int += time.time() - ti0
                    for s, hl in zip(sub, per_mol):
                        pred_cache[(s, ad, ins, ce)] = hl
                except Exception as ex:
                    n_err += 1
                    if n_err <= 3:
                        print(f'  [WARN 3-HEAD BATCH ERR #{n_err}] ({ad},{ins},{ce}) n={len(sub)}: {repr(ex)[:180]}', flush=True)
                    torch.cuda.empty_cache()
                    for s in sub:
                        pred_cache[(s, ad, ins, ce)] = None
    print(f'[TIMING PROOF] gen.pt={t_gen:.1f}s | ALL 3 inten.pt heads={t_int:.1f}s ({t_int/3:.1f}s/head!) | total={time.time()-t0:.1f}s', flush=True)

    ICE_HEAD_SCORES = {nm: {} for nm in HEAD_NAMES}
    for m, pl in plans.items():
        for hi, nm in enumerate(HEAD_NAMES):
            d = {}; sum_c = {}
            for s in cands_by_mid[m]:
                cs = ice_canon(s)
                if cs is None: continue
                sims = []
                for qm, qp, ad, ins, ceb in pl:
                    if np.isfinite(ceb):
                        hl = pred_cache.get((cs, ad, ins, float(ceb)))
                        pr = hl[hi] if (hl is not None and len(hl[hi][0]) > 0) else None
                    else:
                        sk = (cs, ad, ins)
                        if sk not in sum_c:
                            pts = [pred_cache.get((cs, ad, ins, float(c0))) for c0 in SUM_CE]
                            hpts = [p[hi] for p in pts if p is not None and len(p[hi][0]) > 0]
                            sum_c[sk] = merge_specs(hpts) if len(hpts) == len(SUM_CE) else None
                        pr = sum_c[sk]
                    if pr is None: continue
                    pm, pp = prep_query(pr[0], pr[1])
                    sv = entropy_sim(qm, qp, pm, pp)
                    if np.isfinite(sv): sims.append(sv)
                if sims: d[s] = float(np.mean(sims))
            ICE_HEAD_SCORES[nm][m] = d
    torch.save(ICE_HEAD_SCORES, str(ICE3_CACHE_P))
    print(f'[SAVED] {ICE3_CACHE_P}', flush=True)


def blend_ice_heads(w_msg, w_tims, w_pure):
    out = {}
    for m in ALL_MIDS:
        d0 = ICE_HEAD_SCORES['msg_all'].get(m, {})
        d1 = ICE_HEAD_SCORES['tims_cv'].get(m, {})
        d2 = ICE_HEAD_SCORES['pure_cv'].get(m, {})
        smis = set(d0) | set(d1) | set(d2)
        if not smis: continue
        dm = {}
        for s in smis:
            num = 0.0; den = 0.0
            if s in d0 and w_msg > 0: num += w_msg * d0[s]; den += w_msg
            if s in d1 and w_tims > 0: num += w_tims * d1[s]; den += w_tims
            if s in d2 and w_pure > 0: num += w_pure * d2[s]; den += w_pure
            if den > 0: dm[s] = num / den
        if dm: out[m] = dm
    return out


def solo_samefm(lbl, sd_map):
    parts = []
    for sn in ('ALL_396', 'timsNP', 'Fold0'):
        rrs = []
        for m in SLICES[sn]:
            sd = sd_map.get(m, {})
            tfm = TRUTH_FMS[m]; tk = TRUTH_KEYS[m]
            v = [(s, sd[s]) for s in BASE_TOP25[m] if metric_key_and_fm(s)[1] == tfm and s in sd and sd[s] is not None]
            if len(v) < 2: continue
            v.sort(key=lambda x: -x[1])
            f = 0.0
            for rk, (s, _) in enumerate(v, 1):
                if metric_key_and_fm(s)[0] == tk: f = 1.0 / rk; break
            rrs.append(f)
        parts.append(f'{sn}={np.mean(rrs):.4f}({len(rrs)})')
    print(f'  [SAME-FM SOLO] {lbl:32s} | ' + ' | '.join(parts), flush=True)


RNG = np.random.default_rng(20261208)


def eval_lists(lists_by_mid):
    rr, r1 = {}, {}
    for m in ALL_MIDS:
        tk = TRUTH_KEYS[m]
        f = 0.0
        for idx, s in enumerate(lists_by_mid.get(m, BASE_TOP25[m])[:25], 1):
            if metric_key_and_fm(s)[0] == tk: f = 1.0 / idx; break
        rr[m] = f; r1[m] = 1 if f == 1.0 else 0
    return rr, r1


def report_arm(name, lists_by_mid, ref_rr, ref_r1):
    rr, r1 = eval_lists(lists_by_mid)
    parts = []
    for sn in ('ALL_396', 'timsNP', 'Fold0'):
        mids = SLICES[sn]
        a = np.array([rr[m] for m in mids]); b = np.array([ref_rr[m] for m in mids]); d = a - b
        w = int((d > 1e-12).sum()); l = int((d < -1e-12).sum())
        idx = RNG.integers(0, len(d), size=(2000, len(d)))
        p_gt0 = float((d[idx].mean(axis=1) > 0).mean())
        parts.append(f'{sn}={a.mean():.5f} ({d.mean():+.5f}, P={p_gt0:.2f}, {w}W/{l}L)')
    print(f'  {name:42s} | ' + ' | '.join(parts), flush=True)
    return rr, r1


def run_step6_with_ice(ice_dict, mist_w_pos=0.0):
    out = {}
    for m in ALL_MIDS:
        cs = BASE_TOP25[m]; fms = TOP25_FMS[m]
        if len(cs) <= 2: out[m] = list(cs); continue
        di, dg = ice_dict.get(m, {}), GL_OUT.get(m, {})
        d10, d9, dcp, d11, ddm = V10_CV.get(m, {}), V9_CV.get(m, {}), CP_CV.get(m, {}), V11_CV.get(m, {}), DM2_COS.get(m, {})
        dmist = MIST_COS.get(m, {}) if mist_w_pos > 0 else {}
        hi = any(v is not None for v in di.values()); hg = any(v is not None for v in dg.values())
        hm = (mist_w_pos > 0) and any(v is not None for v in dmist.values())
        if hi and hg:
            sdicts, lams = [di, dg, d10, d9, dcp, d11], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
            if hm: sdicts.append(dmist); lams = [x * (1.0 - mist_w_pos) for x in lams] + [mist_w_pos]
        elif hi or hg:
            sdicts, lams = [di if hi else dg, d10, d9, dcp, d11], [0.40, 0.26, 0.12, 0.12, 0.10]
            if hm: sdicts.append(dmist); lams = [x * (1.0 - mist_w_pos) for x in lams] + [mist_w_pos]
        else:
            sdicts, lams = [ddm, d10, d9, dcp, d11], [0.28, 0.34, 0.15, 0.13, 0.10]
        rest = cs[1:]
        ord_r = gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], fms[1:], sdicts, lams, top_n=len(rest), min_covered=2)
        out[m] = [cs[0]] + [rest[i] for i in ord_r]
    return out


print('\n--- [1] SAME-FORMULA SOLO MRR@25 (ALL 302 POS MOLS IN VAL396!) ---')
ICE_VAN = blend_ice_heads(1.0, 0.0, 0.0)
ICE_2H_T = blend_ice_heads(0.5, 0.5, 0.0)
ICE_2H_P = blend_ice_heads(0.5, 0.0, 0.5)
ICE_3H_A = blend_ice_heads(0.40, 0.30, 0.30)
ICE_3H_B = blend_ice_heads(0.50, 0.25, 0.25)
ICE_3H_C = blend_ice_heads(0.34, 0.33, 0.33)
for lbl, dct in [
    ('Vanilla msg_all (1-Head)', ICE_VAN),
    ('2-Head: 0.50 msg + 0.50 tims_cv', ICE_2H_T),
    ('2-Head: 0.50 msg + 0.50 pure_cv', ICE_2H_P),
    ('3-Head A: 0.40 msg+0.30 tims+0.30 pure', ICE_3H_A),
    ('3-Head B: 0.50 msg+0.25 tims+0.25 pure', ICE_3H_B),
    ('3-Head C: 0.34 msg+0.33 tims+0.33 pure', ICE_3H_C),
]:
    solo_samefm(lbl, dct)

print('\n--- [2] ZERO-LEAK END-TO-END STEP-6 POS (`gl_fuse`, KEEP1=True, vs Vanilla msg_all!) ---')
l_van = run_step6_with_ice(ICE_VAN, mist_w_pos=0.0)
rr_van, r1_van = eval_lists(l_van)
for lbl, dct, mw in [
    ('2H (0.50 msg + 0.50 tims_cv)', ICE_2H_T, 0.0),
    ('2H (0.50 msg + 0.50 pure_cv)', ICE_2H_P, 0.0),
    ('3H A (0.40 msg + 0.30 tims + 0.30 pure)', ICE_3H_A, 0.0),
    ('3H B (0.50 msg + 0.25 tims + 0.25 pure)', ICE_3H_B, 0.0),
    ('3H A + gentle MIST wPos=0.08', ICE_3H_A, 0.08),
    ('3H A + gentle MIST wPos=0.12', ICE_3H_A, 0.12),
    ('3H A + gentle MIST wPos=0.18', ICE_3H_A, 0.18),
]:
    report_arm(lbl, run_step6_with_ice(dct, mist_w_pos=mw), rr_van, r1_van)


# ==============================================================================
# PART B (~25 min): FAST 2-EPOCH PURE-timsTOF FULL REFIT (100% timsTOF, SEED 2)
# ==============================================================================
CK_FULL = CKPT_DIR / 'best_puretims_inten_full_refit.pt'
if RUN_FULL_REFIT and not CK_FULL.is_file():
    print('\n' + '=' * 80)
    print('PART B: FAST 2-EPOCH PURE-timsTOF FULL REFIT (Seed 20261209, ~25m on L4)')
    print('=' * 80, flush=True)
    # Build 100% pure-timsTOF dataset (reusing cached train.parquet on /content/ice_ft_work/comp!)
    FULL_DATA_CACHE = DRIVE_I / 'cache' / 'ice_puretims_pos_full_refit_v1.pt'
    if FULL_DATA_CACHE.is_file():
        FULL_RECS = torch.load(str(FULL_DATA_CACHE), map_location='cpu', weights_only=False)
        print(f'[INSTANT LOAD] {len(FULL_RECS):,} full-refit timsTOF spectra', flush=True)
    else:
        TRAIN_PQ = LOCAL / 'comp' / 'train.parquet'
        if not TRAIN_PQ.is_file():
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
        pf = pq.ParquetFile(TRAIN_PQ)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'instrument_type',
                            'precursor_mz', 'precursor_error_ppm', 'collision_energy_ev',
                            'collision_energy_orig', 'collision_energy_units',
                            'ms2_mzs', 'ms2_normalized_intensities'] if c in avail]
        qrows = []; ik_cnt = defaultdict(int); t0 = time.time()
        for rg in range(pf.num_row_groups):
            df = pf.read_row_group(rg, columns=cols).to_pandas()
            ppm_ok = df['precursor_error_ppm'].isna() | (df['precursor_error_ppm'].abs() <= 10.0)
            df = df[df['adduct'].astype(str).isin(COV_ADDUCTS) & ppm_ok & df['normalized_smiles'].notna()]
            for r in df.itertuples(index=False):
                is_tims = ('timstof' in str(r.instrument_type or '').lower()) or (str(r.ingest_lib) in ('enveda-180', 'enveda-np-examples'))
                if not is_tims: continue
                ik = str(r.inchikey14)
                if ik_cnt[ik] >= 12: continue
                csmi = ice_canon(str(r.normalized_smiles), max_atoms=64)
                if csmi is None: continue
                prec = float(r.precursor_mz)
                if not np.isfinite(prec) or prec <= 30.0 or prec > 1500.0: continue
                mz = np.asarray(r.ms2_mzs, np.float64); it = np.asarray(r.ms2_normalized_intensities, np.float64)
                cm, ci = clean_peaks(mz, it, prec, 0.002, 128, 2.0)
                if len(cm) < 3: continue
                ceb = ce_bucket_from_row(r)
                if not np.isfinite(ceb): ceb = 35.0
                ik_cnt[ik] += 1
                wt = 3.0 if str(r.ingest_lib) in ('enveda-180', 'enveda-np-examples') else 1.5
                qrows.append((csmi, str(r.adduct), 'QTOF', float(ceb), cm.astype(np.float32), ci.astype(np.float32), wt, ik))
        rng = np.random.default_rng(SEED_FULL)
        qw = np.array([r[6] for r in qrows], np.float64); qw /= qw.sum()
        idx_s = rng.choice(len(qrows), size=min(36000, len(qrows)), replace=False, p=qw)
        FULL_RECS = [qrows[i] for i in idx_s]
        rng.shuffle(FULL_RECS)
        torch.save(FULL_RECS, str(FULL_DATA_CACHE))
        print(f'[FULL SCAN {time.time()-t0:.1f}s] Selected {len(FULL_RECS):,}/{len(qrows):,} pure timsTOF spectra -> {FULL_DATA_CACHE}', flush=True)
        del qrows; gc.collect()

    # Train 2 clean epochs (exact Ep2 optimal recipe from zero-leak puretims!)
    random.seed(SEED_FULL); np.random.seed(SEED_FULL); torch.manual_seed(SEED_FULL)
    net_full = inten_model.IntenGNN(**ORIG_INTEN_HP).to(DEVICE)
    net_full.load_state_dict(ORIG_INTEN_SD, strict=True)
    ema_full = copy.deepcopy(net_full).to(DEVICE).eval()
    for p in ema_full.parameters(): p.requires_grad = False
    THETA0 = {k: v.to(DEVICE).detach() for k, v in ORIG_INTEN_SD.items()}

    BS_F, GA_F, EP_F = 24, 2, 2
    opt = torch.optim.AdamW([p for p in net_full.parameters() if p.requires_grad], lr=2.0e-5, weight_decay=1e-4)
    tot_st = max(1, (len(FULL_RECS) // (BS_F * GA_F)) * EP_F)
    w_st = max(10, int(0.15 * tot_st))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / w_st if s < w_st else max(0.20, 0.5 * (1.0 + math.cos(math.pi * (s - w_st) / max(1, tot_st - w_st)))))

    def _diff_loss(masses, pred_out, num_frags, obs_mzs_l, obs_its_l):
        eps = 1e-8; l4 = math.log(4.0)
        um = masses if net_full.include_unshifted_mz else masses[:, :, :1, :]
        le_l, lc_l = [], []
        for i in range(len(obs_mzs_l)):
            nf = int(num_frags[i].item())
            if nf <= 0: continue
            pm = um[i, :nf].reshape(-1); pi = pred_out[i, :nf, 0, :].reshape(-1).clamp_min(0.0)
            ps = pi.sum()
            if float(ps.detach().item()) <= 1e-9: continue
            om = torch.as_tensor(obs_mzs_l[i], device=DEVICE, dtype=torch.float32)
            oi = torch.as_tensor(obs_its_l[i], device=DEVICE, dtype=torch.float32)
            if len(om) == 0: continue
            P = oi / oi.sum().clamp_min(eps)
            So = -(P * torch.log(P.clamp_min(eps))).sum()
            if float(So.item()) < 3.0:
                P = P.pow(0.25 + 0.25 * So); P = P / P.sum().clamp_min(eps)
            Qr = pi / (ps + eps)
            tol = torch.clamp(om * 20e-6, min=0.01)
            M = ((pm[:, None] - om[None, :]).abs() <= tol[None, :]).float()
            rc = M.sum(dim=1, keepdim=True)
            Qo = (Qr[:, None] * (M / rc.clamp_min(1.0))).sum(dim=0)
            Qu = Qr * (rc[:, 0] == 0.0).float()
            HP = -(P * torch.log(P.clamp_min(eps))).sum()
            HQ = -(Qo * torch.log(Qo.clamp_min(eps))).sum() - (Qu * torch.log(Qu.clamp_min(eps))).sum()
            HM = -(0.5 * (P + Qo) * torch.log((0.5 * (P + Qo)).clamp_min(eps))).sum() - (0.5 * Qu * torch.log((0.5 * Qu).clamp_min(eps))).sum()
            se = (1.0 - (2.0 * HM - HP - HQ) / l4).clamp(0.0, 1.0)
            sc = (torch.sqrt(P.clamp_min(eps)) * torch.sqrt(Qo.clamp_min(eps))).sum().clamp(0.0, 1.0)
            le_l.append(1.0 - se); lc_l.append(1.0 - sc)
        if not le_l: return None, 0.0, 0.0
        le = torch.stack(le_l).mean(); lc = torch.stack(lc_l).mean()
        return 0.60 * le + 0.40 * lc, float(1.0 - le.detach().item()), float(1.0 - lc.detach().item())

    for ep in range(1, EP_F + 1):
        t_ep = time.time(); net_full.train()
        rng_e = np.random.default_rng(SEED_FULL + ep * 1009)
        buckets = defaultdict(list)
        for idx in rng_e.permutation(len(FULL_RECS)):
            r = FULL_RECS[int(idx)]; buckets[(r[1], r[2])].append(r)
        batches = [lst[i0:i0 + BS_F] for lst in buckets.values() for i0 in range(0, len(lst), BS_F) if len(lst[i0:i0 + BS_F]) >= 4]
        rng_e.shuffle(batches)
        opt.zero_grad(set_to_none=True); tl = te = tc = 0.0; nok = nsk = 0
        for bi, ch in enumerate(batches, 1):
            try:
                inp = run_frozen_gen_and_build_inten_inputs([r[0] for r in ch], [r[1] for r in ch], [r[2] for r in ch], [r[3] for r in ch], [0.0] * len(ch))
                out = net_full.forward(**inp)
                ls, se, sc = _diff_loss(inp['masses'], out['output'], inp['num_frags'],
                                        [r[4] - (ELECTRON_MASS_DA if rng_e.random() < 0.5 else 0.0) for r in ch], [r[5] for r in ch])
                if ls is None or not torch.isfinite(ls): nsk += 1; continue
                l2 = sum(((p - THETA0[nm]).pow(2).mean() for nm, p in net_full.named_parameters() if p.requires_grad and nm in THETA0))
                ((ls + 1e-3 * l2) / GA_F).backward()
                tl += float(ls.detach().item()); te += se; tc += sc; nok += 1
            except Exception:
                torch.cuda.empty_cache(); nsk += 1; continue
            if (nok % GA_F == 0) or (bi == len(batches)):
                torch.nn.utils.clip_grad_norm_(net_full.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, pm in zip(ema_full.parameters(), net_full.parameters()):
                        pe.data.mul_(0.995).add_(pm.data, alpha=0.005)
            if bi % 300 == 0 or bi == len(batches):
                print(f'  [FullRefit Ep {ep}/{EP_F} | {bi:4d}/{len(batches)}] loss={tl/max(nok,1):.4f} ent={te/max(nok,1):.4f} cos={tc/max(nok,1):.4f} skip={nsk} ({time.time()-t_ep:.0f}s)', flush=True)

    clean_sd = {k: v.detach().cpu() for k, v in ema_full.state_dict().items()}
    torch.save({'hyper_parameters': ORIG_INTEN_HP, 'state_dict': clean_sd}, str(CK_FULL))
    # Strict reload verification!
    _chk = torch.load(str(CK_FULL), map_location='cpu', weights_only=True)
    _mv = inten_model.IntenGNN(**_chk['hyper_parameters']).to(DEVICE)
    _mv.load_state_dict(_chk['state_dict'], strict=True)
    print(f'[FULL REFIT STRICT RELOAD OK] {CK_FULL} ({CK_FULL.stat().st_size/1e6:.2f} MB)', flush=True)
    del net_full, ema_full, _mv; torch.cuda.empty_cache()


# ==============================================================================
# PART C (~10s): AUTO-EXPORT PRIVATE KAGGLE DATASET `casmi26-timstof-iceberg-inten-v1`
# ==============================================================================
if PUSH_KAGGLE_DS:
    print('\n' + '=' * 80)
    print('PART C: EXPORT PRIVATE KAGGLE DATASET `rohanalexbimal/casmi26-timstof-iceberg-inten-v1`')
    print('=' * 80, flush=True)
    EXP = LOCAL / 'kaggle_export_tims_ice'
    if EXP.exists(): shutil.rmtree(EXP)
    EXP.mkdir(parents=True)
    shutil.copy2(CK_TIMS, EXP / 'best_timstof_inten_cv_zeroleak.pt')
    shutil.copy2(CK_PURE, EXP / 'best_puretims_inten_cv_zeroleak.pt')
    if CK_FULL.is_file():
        shutil.copy2(CK_FULL, EXP / 'best_puretims_inten_full_refit.pt')
    shutil.copy2(VAL_DIR / 'ice_runner_multi.py', EXP / 'ice_runner_multi.py')
    meta_ds = {
        'title': 'CASMI26 timsTOF ICEBERG Inten Heads v1',
        'id': 'rohanalexbimal/casmi26-timstof-iceberg-inten-v1',
        'licenses': [{'name': 'CC0-1.0'}],
    }
    (EXP / 'dataset-metadata.json').write_text(json.dumps(meta_ds, indent=2), encoding='utf-8')
    # Try version first (if dataset already exists), else create!
    r_v = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'version', '-p', str(EXP),
                          '-m', 'Update timsTOF-ICEBERG multi-head checkpoints + ice_runner_multi.py'],
                         capture_output=True, text=True)
    if r_v.returncode != 0:
        r_c = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'create', '-p', str(EXP)],
                             capture_output=True, text=True)
        print(f'[KAGGLE CREATE] RC={r_c.returncode} | {r_c.stdout.strip()} | {r_c.stderr.strip()}', flush=True)
        assert r_c.returncode == 0, f'Kaggle dataset create failed: {r_c.stdout} {r_c.stderr}'
    else:
        print(f'[KAGGLE VERSION] RC={r_v.returncode} | {r_v.stdout.strip()}', flush=True)

print(f'\n[ALL DONE in {(time.time()-T_START)/60:.1f} min!]', flush=True)
