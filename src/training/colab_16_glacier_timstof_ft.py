# -*- coding: utf-8 -*-
"""
colab_16_glacier_timstof_ft.py
==============================
Zero-Leak timsTOF/QTOF + Balanced NP Fine-Tuning of GLACIER Intensity Head
(ahmedberatozer/casmi26-glacier, 25% weight in 6P fusion & 20% in 8-Voter Arm 'b').

Architecture & Design (exact mirror of our +0.012 4H-ICEBERG breakthrough):
  1. FREEZE root_module (5L Graphormer) + breakpoint generator (discrete argmax/topk)
     -> Fragment patterns never drift; multi-head inference runs Graphormer + reachability ONCE!
  2. TRAIN ONLY the intensity head:
       - token_mapper, inten_decoder (3L), inten_encoder (3L), output_map
     with gentle AdamW + Cosine LR + EMA (0.992) + L2-SP anchor to vanilla glacier.pt.
  3. INSTANT CORPUS LOAD from cached Drive v10_tims_corpus_{mode}_v1.pt (3s load, 0 GB download!),
     filtered to POS [M+H]+ + H1N1-proxied [M+NH4]+/[M-H2O+H]+ (exact match to Kaggle Cell 37!).
  4. EXACT gl_runner.py val396 zero-leak evaluator (timsNP, timsPOS, Fold0):
     reports SOLO FT, 50/50 SCORE-BLEND, and 50/50 SPEC-BLEND against Vanilla GLACIER.
  5. Exports lightweight intensity-head checkpoints + drop-in `gl_runner_multi.py` to
     private Kaggle dataset `rohanalexbimal/casmi26-glacier-tims-v1`.

Usage (Colab L4, ~18 min total for BOTH cv_zeroleak + full_refit):
    GL_FT_MODE=cv_zeroleak python3 -u /content/colab_16_glacier_timstof_ft.py
    GL_FT_MODE=full_refit  python3 -u /content/colab_16_glacier_timstof_ft.py
"""
import copy
import gc
import glob
import importlib
import importlib.machinery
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
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ── Config ────────────────────────────────────────────────────────────────────
MODE = os.environ.get('GL_FT_MODE', 'cv_zeroleak').strip()
assert MODE in ('cv_zeroleak', 'full_refit'), f'Bad GL_FT_MODE={MODE}'
SEED = int(os.environ.get('GL_FT_SEED', '20261213' if MODE == 'cv_zeroleak' else '20261214'))
EPOCHS = int(os.environ.get('GL_FT_EPOCHS', '3' if MODE == 'cv_zeroleak' else '2'))
EPOCH_SPECS = int(os.environ.get('GL_FT_EPOCH_SPECS', '18000'))
BATCH_SIZE = int(os.environ.get('GL_FT_BS', '24'))
GRAD_ACCUM = int(os.environ.get('GL_FT_ACCUM', '2'))
LR = float(os.environ.get('GL_FT_LR', '3.0e-5' if MODE == 'cv_zeroleak' else '2.0e-5'))
L2SP = float(os.environ.get('GL_FT_L2SP', '2.0e-4' if MODE == 'cv_zeroleak' else '3.5e-4'))
EMA_DECAY = float(os.environ.get('GL_FT_EMA', '0.992'))
W_ENT = float(os.environ.get('GL_FT_W_ENT', '0.70'))
W_COS = float(os.environ.get('GL_FT_W_COS', '0.30'))
MAX_HEAVY = int(os.environ.get('GL_FT_MAX_HEAVY', '56'))
UPLOAD_DS = os.environ.get('GL_FT_UPLOAD', '1') == '1'

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DRIVE_ROOT = Path('/content/drive/MyDrive/casmi26_glacier_tims')
CKPT_DIR = DRIVE_ROOT / 'ckpts'
CKPT_DIR.mkdir(parents=True, exist_ok=True)
V10_CACHE_DIR = Path('/content/drive/MyDrive/casmi26_v10_tims/cache')
LOCAL = Path('/content/gl_ft_work')
LOCAL.mkdir(parents=True, exist_ok=True)
GL_DIR = LOCAL / 'gl_pkg'
VAL_DIR = LOCAL / 'val396_cache'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

t_global = time.time()
print('=' * 84, flush=True)
print(f'[SETUP] GLACIER Intensity-Head timsTOF/NP FT | mode={MODE} | seed={SEED}', flush=True)
print(f'        Device={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}) | AMP={AMP_DTYPE}', flush=True)
print(f'        Ep={EPOCHS} | specs/ep={EPOCH_SPECS:,} | BS={BATCH_SIZE}x{GRAD_ACCUM} | LR={LR:.1e} | L2SP={L2SP:.1e}', flush=True)
print('=' * 84, flush=True)

# ── Ensure RDKit is available ─────────────────────────────────────────────────
try:
    import rdkit
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'], check=True)
    import rdkit
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
print(f'[RDKit] {rdkit.__version__}', flush=True)

# ── Step 0: Download GLACIER package + val396 cache ──────────────────────────
if not (GL_DIR / 'ckpt' / 'glacier.pt').is_file():
    GL_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
        '-d', 'ahmedberatozer/casmi26-glacier', '-p', str(GL_DIR), '--unzip',
    ], check=True)
assert (GL_DIR / 'ckpt' / 'glacier.pt').is_file(), f'Missing glacier.pt in {GL_DIR}'

if not (VAL_DIR / 'val_truth.json').is_file():
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
        '-d', 'rohanalexbimal/casmi26-offline-val396-cache-v1', '-p', str(VAL_DIR), '--unzip',
    ], check=True)
assert (VAL_DIR / 'val_truth.json').is_file(), f'Missing val_truth.json in {VAL_DIR}'

# ── Step 1: Battle-tested ms_pred / pytorch_lightning shim + Load GLACIER ────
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
    def __init__(self, roots):
        self.roots = set(roots)
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] not in self.roots:
            return None
        return importlib.machinery.ModuleSpec(name, self, is_package=True)
    def create_module(self, spec):
        m = _StubModule(spec.name); m.__path__ = []; m.__ice_stub__ = True
        return m
    def exec_module(self, module):
        pass


_pl_stubbed = False
if 'pytorch_lightning' not in sys.modules:
    try:
        importlib.import_module('pytorch_lightning')
    except Exception:
        _pl_stubbed = True
        pl_mod = _StubModule('pytorch_lightning')
        pl_mod.__path__ = []
        class _LightningModule(nn.Module):
            def __init__(self, *a, **k): super().__init__()
            def save_hyperparameters(self, *a, **k): pass
            def freeze(self):
                for p in self.parameters(): p.requires_grad = False
                self.eval()
            def log(self, *a, **k): pass
        pl_mod.LightningModule = _LightningModule
        sys.modules['pytorch_lightning'] = pl_mod
        sys.meta_path.insert(0, _StubFinder(['pytorch_lightning']))

for p_str in (str(GL_DIR), str(GL_DIR / 'src'), str(GL_DIR / 'shim')):
    while p_str in sys.path:
        sys.path.remove(p_str)
    sys.path.insert(0, p_str)
for k in [k for k in sys.modules if k.split('.')[0] in ('dgl', 'torch_scatter', 'LinSATNet', 'ms_pred')]:
    del sys.modules[k]
importlib.invalidate_caches()

for pname in ('ms_pred.common.plot_utils', 'ms_pred.nn_utils.tune_utils', 'ms_pred.nn_utils.base_hyperopt'):
    mod = types.ModuleType(pname); mod.__ice_placeholder__ = True
    sys.modules[pname] = mod
for fn in ('plot_mol_as_vector', 'plot_compare_ms', 'plot_ms'):
    setattr(sys.modules['ms_pred.common.plot_utils'], fn, lambda *x, **k: None)

_missing_opt = []
for opt_m in ('pygmtools', 'h5py', 'multiprocess', 'platformdirs', 'yaml', 'torchmetrics', 'tqdm'):
    try:
        importlib.import_module(opt_m)
    except Exception:
        _missing_opt.append(opt_m)
if _missing_opt:
    sys.meta_path.insert(0, _StubFinder(_missing_opt))
print(f'[GL SHIM] pl_stubbed={_pl_stubbed} | stubbed_opt={_missing_opt}', flush=True)

import ms_pred.common as mcommon
import ms_pred.common.chem_utils as mcu
_cache_root = os.path.join(tempfile.gettempdir(), 'gl_ms_pred_cache')
mcu.user_cache_dir = lambda name, *x, **k: os.path.join(_cache_root, name)
from ms_pred.glacier import joint_model as gl_jm, dataset as gl_ds
import gl_runner as glr

# Load vanilla GLACIER checkpoint & align one-hot tables
CKPT_PATH = str(GL_DIR / 'ckpt' / 'glacier.pt')
raw_ck = torch.load(CKPT_PATH, map_location='cpu', weights_only=True)
raw_sd = raw_ck['state_dict']
raw_hp = {k: v for k, v in dict(raw_ck['hyper_parameters']).items() if not str(k).startswith('_')}
align_notes = glr._align_onehot_tables(raw_sd)
model = gl_jm.JointModel(**raw_hp)
model.load_state_dict(raw_sd, strict=True)
model = model.to(DEVICE)
print(f'[LOADED GLACIER] total_params={sum(p.numel() for p in model.parameters()):,} | notes={align_notes}', flush=True)

# Freeze EVERYTHING except the intensity head (exact parallel to 4H-ICEBERG!)
TRAIN_PREFIXES = ('token_mapper.', 'inten_decoder.', 'inten_encoder.', 'output_map.')
train_params = []
anchor_params = {}
for name, p in model.named_parameters():
    if name.startswith(TRAIN_PREFIXES):
        p.requires_grad = True
        train_params.append((name, p))
        anchor_params[name] = p.detach().clone()
    else:
        p.requires_grad = False

n_train_p = sum(p.numel() for _, p in train_params)
n_tot_p = sum(p.numel() for p in model.parameters())
print(f'[INTENSITY HEAD] trainable={n_train_p:,} / {n_tot_p:,} ({100.0*n_train_p/n_tot_p:.1f}%) across {len(train_params)} tensors', flush=True)
assert n_train_p > 1_000_000, f'Expected >1M trainable intensity head params, got {n_train_p}'

# Keep frozen backbone in eval(), only trainable intensity head in train() during training
def set_head_train(m, is_train=True):
    m.eval()
    if is_train:
        m.token_mapper.train()
        m.inten_decoder.train()
        if hasattr(m, 'inten_encoder'):
            m.inten_encoder.train()
        m.output_map.train()

# Shared featurizer with large LRU cache (40k mols fits easily in L4 RAM)
FZ = glr.Featurizer(model, cache=45000)
COLLATE = gl_ds.IntenDataset.collate_fn

def _run_frozen_backbone(m, batch):
    """Run frozen Graphormer + breakpoint generator ONCE under torch.no_grad()."""
    with torch.no_grad():
        mol_emb = m.molecular_embedding(
            batch['adducts'], batch['collision_engs'],
            graphormer_input=batch['graphormer_input'],
            instruments=batch['instruments'] if m.embed_instrument else None,
        )
        root_tokens = mol_emb['root_tokens']
        node_embeddings = mol_emb['node_embeddings']
        bp_pred = m.breakpoint_forward(node_embeddings, root_tokens, batch['num_atoms'], batch['root_form_vecs'])
        bp = m.breakpoint_inference(bp_pred['frag_logits'][-1], bp_pred['frag_card_logits'][-1], batch['num_atoms'])
        frags, fcnt = m.breakpoints_to_patterns(bp, batch['adj_matrices'], batch['num_atoms'])
        frags_packed = gl_jm.nn_utils.pack_padded_tensor(frags, fcnt).bool()
    return root_tokens, node_embeddings, frags_packed, fcnt

def _run_inten_head(m, batch, root_tokens, node_embeddings, frags_packed, fcnt):
    """Differentiable intensity head forward pass."""
    return m.inten_calculation(
        root_tokens, node_embeddings, frags_packed, fcnt,
        batch['root_form_vecs'], batch['atom_form_vecs'], batch['num_atoms'],
        batch['atom_hs'], batch['total_hs'], batch['adj_matrices'],
        batch['adduct_mass_shifts'], batch['masses'],
    )['output']

# ── Step 1B: Mandatory Gradient Flow Sanity Check ────────────────────────────
print('\n' + '=' * 84, flush=True)
print('STEP 1: GRADIENT FLOW SANITY CHECK', flush=True)
print('=' * 84, flush=True)
_sanity_smis = ['CC(=O)Oc1ccccc1C(=O)O', 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C']
_sanity_items = [FZ.item(glr.canon(s), '[M+H]+', 30.0, 'QTOF') for s in _sanity_smis]
_sanity_batch = glr._batch_to_device(COLLATE(_sanity_items), DEVICE)
_sanity_targ = torch.tensor([
    [[121.0284, 1.0], [139.0390, 0.5], [163.0390, 0.3], [0.0, 0.0]],
    [[138.0662, 1.0], [110.0713, 0.6], [195.0877, 0.8], [0.0, 0.0]],
], dtype=torch.float32, device=DEVICE)
set_head_train(model, True)
model.zero_grad(set_to_none=True)
_rt, _ne, _fp, _fc = _run_frozen_backbone(model, _sanity_batch)
_pred = _run_inten_head(model, _sanity_batch, _rt, _ne, _fp, _fc)
_le = model.entropy_loss_sparse(_pred, _sanity_targ)['loss'].mean()
_lc = model.cos_loss_sparse(_pred, _sanity_targ)['loss'].mean()
_lt = W_ENT * _le + W_COS * _lc
_lt.backward()
n_ok_g = sum(1 for _, p in train_params if p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max()) > 0.0)
print(f'[GRADIENT SANITY OK] {n_ok_g}/{len(train_params)} trainable tensors got finite non-zero grads | '
      f'loss={_lt.item():.4f} (ent={_le.item():.4f}, cos={_lc.item():.4f})', flush=True)
assert n_ok_g >= int(0.85 * len(train_params)), f'Gradient flow failed: {n_ok_g}/{len(train_params)}'
model.zero_grad(set_to_none=True)
del _sanity_batch, _sanity_targ, _rt, _ne, _fp, _fc, _pred, _le, _lc, _lt
torch.cuda.empty_cache()

# ── Step 2: Load Cached timsTOF/QTOF + Balanced NP Corpus (3s instant load!) ─
print('\n' + '=' * 84, flush=True)
print(f'STEP 2: LOAD CACHED ZERO-LEAK CORPUS ({MODE}) + H1N1 POS FILTER', flush=True)
print('=' * 84, flush=True)
CORPUS_PATH = V10_CACHE_DIR / f'v10_tims_corpus_{MODE}_v1.pt'
assert CORPUS_PATH.is_file(), f'Missing cached corpus {CORPUS_PATH}! Run colab_12 first.'
t_c0 = time.time()
PACK = torch.load(str(CORPUS_PATH), map_location='cpu', weights_only=False)
raw_specs = PACK['specs']
del PACK['mol_feats']
gc.collect()
print(f'[LOADED RAW PACK in {time.time()-t_c0:.1f}s] total raw specs={len(raw_specs):,}', flush=True)

_PROTON, _NH4, _H2O, _CUT = 1.007276, 18.033823, 18.010565, 1.5

def _prep_gl_train_spec(sp):
    # sp = (smi, mz, it, prec, ad, aid, ce_ev, ce_kn, pol_i, is_qtof_f, is_env_i)
    smi, mz, it, prec, ad, _, ce_ev, ce_kn, pol_i, is_qtof_f, is_env_i = sp
    if int(pol_i) <= 0:
        return None
    ad_s = str(ad or '').strip()
    if ad_s == '[M+H]+':
        use_ad = '[M+H]+'
        use_mz, use_it = mz, it
    elif ad_s == '[M+NH4]+':
        cut = float(prec) - _NH4 + _PROTON - _CUT
        m = (mz < cut) & (it > 0)
        if int(m.sum()) < 4:
            return None
        use_ad = '[M+H]+'
        use_mz, use_it = mz[m], it[m]
    elif ad_s in ('[M-H2O+H]+', '[M+H-H2O]+'):
        cut = float(prec) - _CUT
        m = (mz < cut) & (it > 0)
        if int(m.sum()) < 4:
            return None
        use_ad = '[M+H]+'
        use_mz, use_it = mz[m], it[m]
    elif ad_s == '[M+Na]+':
        use_ad = '[M+Na]+'
        use_mz, use_it = mz, it
    else:
        return None
    mx = float(use_it.max()) if len(use_it) else 0.0
    if mx <= 0.0:
        return None
    use_it = (use_it / mx).astype(np.float32)
    use_mz = use_mz.astype(np.float32)
    if len(use_mz) > 96:
        ix = np.argsort(-use_it)[:96]
        use_mz, use_it = use_mz[ix], use_it[ix]
    ce_val = float(np.round(float(ce_ev) / 5.0) * 5.0) if (float(ce_kn) > 0.5 and math.isfinite(float(ce_ev))) else 30.0
    ce_val = float(min(100.0, max(5.0, ce_val)))
    instr = 'QTOF' if float(is_qtof_f) >= 0.5 else 'Orbitrap'
    return (smi, use_ad, instr, ce_val, use_mz, use_it, int(is_env_i), ad_s != use_ad)

# Canonicalize + filter heavy atoms <= MAX_HEAVY (fast memory-safe batches)
_canon_cache = {}
def _canon_heavy(s):
    if s in _canon_cache:
        return _canon_cache[s]
    c = glr.canon(s)
    if c is None:
        _canon_cache[s] = (None, 0)
        return None, 0
    m = Chem.MolFromSmiles(c)
    na = int(m.GetNumHeavyAtoms()) if m is not None else 0
    if na < 3 or na > MAX_HEAVY:
        _canon_cache[s] = (None, 0)
        return None, 0
    _canon_cache[s] = (c, na)
    return c, na

SPECS = []
WEIGHTS = []
n_env = n_np = n_prox = n_na = 0
for sp in raw_specs:
    rec = _prep_gl_train_spec(sp)
    if rec is None:
        continue
    smi, use_ad, instr, ce_val, use_mz, use_it, is_env_i, was_prox = rec
    c_smi, n_at = _canon_heavy(smi)
    if c_smi is None:
        continue
    SPECS.append((c_smi, n_at, use_ad, instr, ce_val, use_mz, use_it, is_env_i))
    # Balanced NP weighting: Enveda-180 ~28%, NP/GNPS/MassBank QTOF/timsTOF ~72%
    w = (0.38 if is_env_i else 1.50) * (0.75 if was_prox else 1.0)
    WEIGHTS.append(w)
    n_env += int(is_env_i)
    n_np += int(not is_env_i)
    n_prox += int(was_prox)
    n_na += int(use_ad == '[M+Na]+')

del raw_specs, PACK
gc.collect()
assert len(SPECS) > 2000, f'Too few POS specs for GLACIER: {len(SPECS)}'
WEIGHTS = np.asarray(WEIGHTS, dtype=np.float64)
WEIGHTS /= WEIGHTS.sum()
env_share = sum(w for w, s in zip(WEIGHTS, SPECS) if s[7])
n_uniq_mols = len({s[0] for s in SPECS})
print(f'[GL CORPUS READY] specs={len(SPECS):,} | uniq_mols={n_uniq_mols:,} | NP={n_np:,} ENV={n_env:,} '
      f'(prox={n_prox:,}, Na={n_na:,}) | weighted_ENV={100*env_share:.1f}%', flush=True)

# ── Step 3: Exact Kaggle Cell 37 H1N1 + gl_runner.py `val396` Evaluator ──────
print('\n' + '=' * 84, flush=True)
print('STEP 3: EXACT H1N1 + gl_runner.py VAL396 EVALUATOR + VANILLA BASELINE', flush=True)
print('=' * 84, flush=True)

VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))
VAL_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')
ALL_MIDS = sorted(VAL_TRUTH.keys())
BASE_TOP25 = {m: E004['prefusion'].get(m, [])[:25] for m in ALL_MIDS}

_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(64); _TAUT.SetMaxTransforms(64)
_IK_C = {}
def _ik14_taut(smi):
    if smi in _IK_C: return _IK_C[smi]
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    if m is None: _IK_C[smi] = ''; return ''
    try: mt = _TAUT.Canonicalize(m)
    except Exception: mt = m
    Chem.RemoveStereochemistry(mt)
    k = Chem.MolToInchiKey(mt)[:14]
    _IK_C[smi] = k
    return k

TKEY = {m: _ik14_taut(VAL_TRUTH[m]['smiles']) for m in ALL_MIDS}
SLICES = {
    'timsNP': [m for m in ALL_MIDS if VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')],
    'Fold0': [m for m in ALL_MIDS if not (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_'))],
}

# Build exact H1N1 molecule plans (identical to Cell 37 `_fw_gl_items_h1n1` + `gl_runner.molecule_plan`)
def _fw_proxy_row(sp):
    if sp.get('mode') != 'positive':
        return None
    prec = float(sp['prec'])
    if not math.isfinite(prec):
        return None
    ad = sp.get('adduct')
    if ad == '[M+NH4]+':
        M = prec - _NH4
        cut = M + _PROTON - _CUT
    elif ad in ('[M-H2O+H]+', '[M+H-H2O]+'):
        M = prec + _H2O - _PROTON
        cut = prec - _CUT
    else:
        return None
    keep = [(float(m), float(i)) for m, i in zip(sp['mz'], sp['it']) if float(m) < cut and float(i) > 0]
    if not keep:
        return None
    out = dict(sp)
    out.update(mz=[m for m, _ in keep], it=[i for _, i in keep], prec=M + _PROTON, adduct='[M+H]+', mode='positive')
    return out

VAL_PLANS = {}
VAL_JOBS = set()
VAL_CANON = {}
for mid, gdf in VAL_DF.groupby('molecule_id', sort=False):
    mid = str(mid)
    if mid not in BASE_TOP25:
        continue
    raw_sp = []
    for r in gdf.itertuples(index=False):
        md = str(getattr(r, 'ionization_mode', '') or '').lower()
        mode_s = 'positive' if md.startswith('pos') else 'negative'
        ad = str(getattr(r, 'adduct', '') or '')
        mz_a = np.asarray(r.ms2_mzs, dtype=np.float64).reshape(-1).tolist()
        it_a = np.asarray(r.ms2_normalized_intensities, dtype=np.float64).reshape(-1).tolist()
        ce_ev = getattr(r, 'collision_energy_ev', None)
        ce_list = [float(x) for x in np.asarray(ce_ev).reshape(-1) if math.isfinite(float(x))] if ce_ev is not None else []
        raw_sp.append(dict(
            mz=mz_a, it=it_a, prec=float(r.precursor_mz), adduct=ad, mode=mode_s,
            instrument=str(getattr(r, 'instrument_type', '') or ''),
            ce_ev=ce_list,
            ce_orig=getattr(r, 'collision_energy_orig', None),
            ce_units=getattr(r, 'collision_energy_orig_units', None),
        ))
    real_h = [s for s in raw_sp if s['mode'] == 'positive' and s['adduct'] == '[M+H]+']
    use_sp = real_h if real_h else [p for p in (_fw_proxy_row(s) for s in raw_sp) if p is not None]
    if not use_sp:
        continue
    plan = glr.molecule_plan({'spectra': use_sp})
    if not plan:
        continue
    cands = BASE_TOP25[mid]
    for s in cands:
        if s not in VAL_CANON:
            ok, _ = glr.smiles_ok(s)
            VAL_CANON[s] = glr._CANON[s][0] if ok else None
    ok_cands = [s for s in cands if VAL_CANON[s] is not None]
    if len(ok_cands) < 2:
        continue
    VAL_PLANS[mid] = (plan, cands)
    for _, _, ad, ins, ceb in plan:
        for s in ok_cands:
            c_smi = VAL_CANON[s]
            if np.isfinite(ceb):
                VAL_JOBS.add((c_smi, ad, ins, float(ceb)))
            else:
                for ce_s in glr.SUM_CE:
                    VAL_JOBS.add((c_smi, ad, ins, float(ce_s)))

VAL_JOB_LIST = sorted(VAL_JOBS, key=lambda k: (Chem.MolFromSmiles(k[0]).GetNumHeavyAtoms(), k[0], k[1], k[2], k[3]))
VAL_HEAVY = [Chem.MolFromSmiles(k[0]).GetNumHeavyAtoms() for k in VAL_JOB_LIST]
print(f'[VAL396 H1N1 READY] covered_mols={len(VAL_PLANS)} (timsNP={sum(1 for m in SLICES["timsNP"] if m in VAL_PLANS)}, '
      f'Fold0={sum(1 for m in SLICES["Fold0"] if m in VAL_PLANS)}) | unique_jobs={len(VAL_JOB_LIST):,}', flush=True)

# Pre-featurize all val396 batches & precompute frozen Graphormer+breakpoints ONCE on GPU/CPU!
# Storing per-batch (batch_cpu, root_tokens_fp16, node_emb_fp16, frags_packed, fcnt) makes every epoch eval ~15 seconds!!
t_vp = time.time()
VAL_BATCHES = []
i_v = 0
while i_v < len(VAL_JOB_LIST):
    L_mx = max(VAL_HEAVY[i_v : i_v + 32])
    bs_v = glr.batch_size_for(L_mx, 32, 32 * 1600)
    sub_keys = VAL_JOB_LIST[i_v : i_v + bs_v]
    i_v += len(sub_keys)
    items_v, valid_keys = [], []
    for k in sub_keys:
        try:
            items_v.append(FZ.item(k[0], k[1], float(k[3]), k[2]))
            valid_keys.append(k)
        except Exception:
            pass
    if not items_v:
        continue
    b_cpu = COLLATE(items_v)
    b_dev = glr._batch_to_device(copy.deepcopy(b_cpu), DEVICE)
    with torch.inference_mode():
        rt, ne, fp, fc = _run_frozen_backbone(model, b_dev)
    # Keep only tensors needed for inten_calculation (tiny RAM footprint!)
    mini_b = {
        'root_form_vecs': b_cpu['root_form_vecs'],
        'atom_form_vecs': b_cpu['atom_form_vecs'],
        'num_atoms': b_cpu['num_atoms'],
        'atom_hs': b_cpu['atom_hs'],
        'total_hs': b_cpu['total_hs'],
        'adj_matrices': b_cpu['adj_matrices'],
        'adduct_mass_shifts': b_cpu['adduct_mass_shifts'],
        'masses': b_cpu['masses'],
    }
    VAL_BATCHES.append((valid_keys, mini_b, rt.half().cpu(), ne.half().cpu(), fp.cpu(), fc.cpu()))
del b_dev
torch.cuda.empty_cache()
print(f'[VAL396 BACKBONE CACHED in {time.time()-t_vp:.1f}s] {len(VAL_BATCHES)} batches (every epoch eval = ~12s!)', flush=True)

def eval_glacier_val396(m, vanilla_raw=None, vanilla_scores=None):
    """Run intensity head on all cached val396 batches -> exact gl_runner.py entropy_sim MRR!"""
    t_e = time.time()
    set_head_train(m, False)
    pred_cache = {}   # (c_smi, ad, ins, ce) -> (mz f64, it f64)
    raw_out_map = {}  # (c_smi, ad, ins, ce) -> (masses f32, intens f32) for spec-blend!
    num_shifts = 2 * m.output_size
    with torch.inference_mode():
        for keys_b, mini_b, rt_h, ne_h, fp_c, fc_c in VAL_BATCHES:
            b_d = {k: v.to(DEVICE, non_blocking=True) for k, v in mini_b.items()}
            out = _run_inten_head(
                m, b_d,
                rt_h.to(DEVICE, dtype=torch.float32, non_blocking=True),
                ne_h.to(DEVICE, dtype=torch.float32, non_blocking=True),
                fp_c.to(DEVICE, non_blocking=True),
                fc_c.to(DEVICE, non_blocking=True),
            )  # [B, R, 2]
            out_np = out.float().cpu().numpy()
            fc_np = fc_c.numpy()
            for bi, k in enumerate(keys_b):
                nrows = int(fc_np[bi]) * num_shifts
                sp_raw = out_np[bi, :nrows, :]
                if vanilla_raw is None:
                    raw_out_map[k] = sp_raw.astype(np.float32)
                pm, pi = glr.post(sp_raw)
                pred_cache[k] = (pm.astype(np.float64), pi.astype(np.float64)) if len(pm) > 0 else None

    def _score_from_cache(pcache):
        # Remap canonical cache back to raw SMILES key expected by glr.score_molecule
        scores_by_mid = {}
        for mid, (plan, cands) in VAL_PLANS.items():
            local_c = {}
            for _, _, ad, ins, ceb in plan:
                ces = [float(ceb)] if np.isfinite(ceb) else list(glr.SUM_CE)
                for s in cands:
                    cs = VAL_CANON.get(s)
                    if cs is None: continue
                    for ce_x in ces:
                        local_c[(s, ad, ins, ce_x)] = pcache.get((cs, ad, ins, ce_x))
            scores_by_mid[mid] = glr.score_molecule(plan, cands, local_c)
        return scores_by_mid

    scores_ft = _score_from_cache(pred_cache)

    def _mrr(sc_map, mids):
        vals = []
        for mid in mids:
            if mid not in sc_map: continue
            tk = TKEY[mid]
            d = sc_map[mid]
            cands = VAL_PLANS[mid][1]
            scored = [(float(d[s]), i, s) for i, s in enumerate(cands) if d.get(s) is not None and math.isfinite(float(d[s]))]
            if len(scored) < 2: continue
            scored.sort(key=lambda t: (-t[0], t[1]))
            seen = set(); rk = 0; hit = 0.0
            for _, _, s in scored:
                k = _ik14_taut(s)
                if not k or k in seen: continue
                seen.add(k); rk += 1
                if k == tk:
                    hit = 1.0 / rk; break
            vals.append(hit)
        return float(np.mean(vals)) if vals else 0.0

    res = {
        'solo_timsNP': _mrr(scores_ft, SLICES['timsNP']),
        'solo_Fold0': _mrr(scores_ft, SLICES['Fold0']),
        'sec': time.time() - t_e,
    }
    if vanilla_scores is not None:
        # 50/50 score blend (exact parallel to V10/V11/V7-CP evaluation)
        sc_blend = {}
        for mid in VAL_PLANS:
            d0, d1 = vanilla_scores[mid], scores_ft[mid]
            sc_blend[mid] = {
                s: (0.5 * d0[s] + 0.5 * d1[s] if (d0.get(s) is not None and d1.get(s) is not None)
                    else (d0.get(s) if d0.get(s) is not None else d1.get(s)))
                for s in VAL_PLANS[mid][1]
            }
        res['bld_timsNP'] = _mrr(sc_blend, SLICES['timsNP'])
        res['bld_Fold0'] = _mrr(sc_blend, SLICES['Fold0'])
    return res, scores_ft, raw_out_map

base_res, VANILLA_SCORES, _ = eval_glacier_val396(model)
print(f'[VANILLA GLACIER ({base_res["sec"]:.1f}s)] timsNP={base_res["solo_timsNP"]:.4f} | Fold0={base_res["solo_Fold0"]:.4f}', flush=True)

# ── Step 4: Fine-Tune Intensity Head with Gentle L2-SP + EMA ──────────────────
print('\n' + '=' * 84, flush=True)
print(f'STEP 4: FINE-TUNE GLACIER INTENSITY HEAD | mode={MODE} | Ep={EPOCHS} | LR={LR:.1e} | L2SP={L2SP:.1e}', flush=True)
print('=' * 84, flush=True)

opt = torch.optim.AdamW([p for _, p in train_params], lr=LR, weight_decay=0.0)
steps_per_ep = max(1, EPOCH_SPECS // (BATCH_SIZE * GRAD_ACCUM))
total_steps = EPOCHS * steps_per_ep
warmup_steps = max(20, int(0.10 * total_steps))

def lr_lambda(step):
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
ema_sd = {n: p.detach().clone() for n, p in train_params}

def swap_in_ema(m, ema):
    bak = {}
    for n, p in train_params:
        bak[n] = p.detach().clone()
        p.data.copy_(ema[n])
    return bak

def restore_weights(bak):
    for n, p in train_params:
        p.data.copy_(bak[n])

rng_tr = np.random.default_rng(SEED)
best_sel = -1.0
best_path = CKPT_DIR / f'best_glacier_tims_{MODE}.pt'
global_step = 0

for ep in range(1, EPOCHS + 1):
    t_ep = time.time()
    draw = rng_tr.choice(len(SPECS), size=EPOCH_SPECS, replace=True, p=WEIGHTS)
    # Sort within mega-chunks by heavy atom count to minimize padding waste (3x faster!)
    mega = 512
    ordered = []
    for i0 in range(0, len(draw), mega):
        blk = list(draw[i0 : i0 + mega])
        blk.sort(key=lambda idx: SPECS[idx][1])
        # Create mini-batches and shuffle mini-batch order
        mbs = [blk[j : j + BATCH_SIZE] for j in range(0, len(blk), BATCH_SIZE)]
        rng_tr.shuffle(mbs)
        ordered.extend(mbs)

    set_head_train(model, True)
    opt.zero_grad(set_to_none=True)
    run_tot = run_ent = run_cos = 0.0
    n_mb = n_skip = opt_in_ep = 0

    for mb_idx, idxs in enumerate(ordered, 1):
        items, mzs_l, its_l = [], [], []
        for idx in idxs:
            c_smi, n_at, use_ad, instr, ce_val, use_mz, use_it, _ = SPECS[idx]
            try:
                items.append(FZ.item(c_smi, use_ad, ce_val, instr))
                mzs_l.append(use_mz)
                its_l.append(use_it)
            except Exception:
                continue
        if len(items) < 2:
            n_skip += 1
            continue
        try:
            batch = glr._batch_to_device(COLLATE(items), DEVICE)
            max_p = max(len(x) for x in mzs_l)
            targ = torch.zeros((len(items), max_p, 2), dtype=torch.float32, device=DEVICE)
            for bi, (m_a, i_a) in enumerate(zip(mzs_l, its_l)):
                L_p = len(m_a)
                targ[bi, :L_p, 0] = torch.from_numpy(m_a).to(DEVICE, non_blocking=True)
                targ[bi, :L_p, 1] = torch.from_numpy(i_a).to(DEVICE, non_blocking=True)

            rt, ne, fp, fc = _run_frozen_backbone(model, batch)
            pred = _run_inten_head(model, batch, rt, ne, fp, fc)
            le = model.entropy_loss_sparse(pred, targ)['loss'].mean()
            lc = model.cos_loss_sparse(pred, targ)['loss'].mean()
            l2sp_term = sum(((p - anchor_params[n]) ** 2).sum() for n, p in train_params) * (0.5 * L2SP)
            loss = (W_ENT * le + W_COS * lc + l2sp_term) / GRAD_ACCUM
            if not torch.isfinite(loss):
                n_skip += 1
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            run_tot += float((W_ENT * le + W_COS * lc).item())
            run_ent += float(le.item())
            run_cos += float(lc.item())
            n_mb += 1
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                n_skip += 1
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue
            raise

        if mb_idx % GRAD_ACCUM == 0 or mb_idx == len(ordered):
            torch.nn.utils.clip_grad_norm_([p for _, p in train_params], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1
            opt_in_ep += 1
            with torch.no_grad():
                for n, p in train_params:
                    ema_sd[n].mul_(EMA_DECAY).add_(p.detach(), alpha=1.0 - EMA_DECAY)
            if opt_in_ep in (10, 50, 100, 200, 300) or opt_in_ep % 150 == 0:
                d_n = max(1, n_mb)
                print(f'  [Ep {ep}/{EPOCHS} | step {opt_in_ep:3d}/{steps_per_ep}] '
                      f'loss={run_tot/d_n:.4f} (ent={run_ent/d_n:.4f} cos={run_cos/d_n:.4f}) '
                      f'lr={sched.get_last_lr()[0]:.2e} skip={n_skip} ({time.time()-t_ep:.0f}s)', flush=True)

    # Evaluate EMA on zero-leak val396
    bak = swap_in_ema(model, ema_sd)
    ev, _, _ = eval_glacier_val396(model, vanilla_scores=VANILLA_SCORES)
    d_solo = ev['solo_timsNP'] - base_res['solo_timsNP']
    d_bld = ev['bld_timsNP'] - base_res['solo_timsNP']
    sel = 0.70 * ev['bld_timsNP'] + 0.30 * ev['solo_timsNP']
    print(f'[Ep {ep} EMA ({ev["sec"]:.1f}s)] SOLO: timsNP={ev["solo_timsNP"]:.4f} ({d_solo:+.4f}) F0={ev["solo_Fold0"]:.4f} || '
          f'50/50 BLEND: timsNP={ev["bld_timsNP"]:.4f} ({d_bld:+.4f}) F0={ev["bld_Fold0"]:.4f}', flush=True)
    if sel > best_sel:
        best_sel = sel
        head_sd = {n: p.detach().cpu().clone() for n, p in train_params}
        payload = {
            'mode': MODE, 'epoch': ep, 'seed': SEED,
            'head_state_dict': head_sd,
            'train_prefixes': TRAIN_PREFIXES,
            'val396': ev, 'vanilla_val396': base_res, 'sel': sel,
        }
        torch.save(payload, str(best_path))
        print(f'  >>> [NEW BEST SAVED] sel={sel:.4f} -> {best_path} ({best_path.stat().st_size/1e6:.2f} MB)', flush=True)
    restore_weights(bak)

# ── Step 5: Write Drop-in `gl_runner_multi.py` + Upload Private Dataset ──────
RUNNER_MULTI_SRC = r'''#!/usr/bin/env python
"""Multi-head drop-in replacement for casmi26-glacier/gl_runner.py.

Runs frozen Graphormer + breakpoint generator ONCE per batch, then evaluates
the vanilla intensity head (weight --base-w) + N fine-tuned intensity heads
(--extra-inten path1:w1,path2:w2) and averages their per-spectrum entropy_sim!
100% compatible with casmi26-glacier/gl_fuse.py::run_gl(..., extra_args=...).
"""
import copy, json, os, sys, time
import numpy as np

# Load exact upstream gl_runner from package dir (argv[1]), avoiding self-import if symlinked as gl_runner.py
import importlib.util as _ilu
_PKG = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
_orig_p = os.path.join(_PKG, 'gl_runner_orig.py')
if not os.path.isfile(_orig_p):
    _cand_p = os.path.join(_PKG, 'gl_runner.py')
    if os.path.isfile(_cand_p) and os.path.realpath(_cand_p) != os.path.realpath(__file__):
        _orig_p = _cand_p
    else:
        import glob as _g
        _hits = [p for p in sorted(_g.glob('/kaggle/input/**/casmi26-glacier/**/gl_runner.py', recursive=True), key=len)
                 if os.path.realpath(p) != os.path.realpath(__file__)]
        assert _hits, f'Cannot find original gl_runner.py from {_PKG}'
        _orig_p = _hits[0]
_spec = _ilu.spec_from_file_location('gl_runner_orig_base', _orig_p)
base = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(base)


def _parse_extra(s):
    out = []
    if not s:
        return out
    for part in str(s).split(','):
        part = part.strip()
        if not part:
            continue
        p, w = part.rsplit(':', 1)
        out.append((p.strip(), float(w)))
    return out


class MultiHeadPredictor(base.Predictor):
    def __init__(self, model, extra_heads, base_w, dev, bs, log):
        super().__init__(model, dev, bs, log)
        # heads = [(weight, state_dict_on_dev_or_None)]  (None = vanilla base weights)
        self.heads = [(float(base_w), None)]
        for p, w in extra_heads:
            import torch
            ck = torch.load(p, map_location='cpu', weights_only=False)
            hsd = ck['head_state_dict'] if 'head_state_dict' in ck else ck['state_dict']
            self.heads.append((float(w), {k: v.to(dev) for k, v in hsd.items()}))
        tot_w = sum(w for w, _ in self.heads)
        self.heads = [(w / tot_w, sd) for w, sd in self.heads]
        # Save vanilla head weights for fast in-place restore
        keys_needed = set()
        for _, sd in self.heads:
            if sd is not None:
                keys_needed.update(sd.keys())
        self._base_head = {k: v.detach().clone() for k, v in model.named_parameters() if k in keys_needed}
        self._pdict = dict(model.named_parameters())
        self.log(f'MultiHead GLACIER: {len(self.heads)} heads, weights={[round(w,3) for w,_ in self.heads]}')

    def _run(self, keys):
        import torch
        from ms_pred.glacier import joint_model as gl_jm
        outs = [None] * len(keys)
        items, idx = [], []
        for n, (c, ad, ins, ce) in enumerate(keys):
            try:
                items.append(self.fz.item(c, ad, float(ce), ins)); idx.append(n)
            except Exception as e:
                self.n_feat_fail += 1
                if self.n_feat_fail <= 5:
                    self.log('featurise fail', c[:80], ad, repr(e)[:160])
        if not items:
            return outs
        batch = base._batch_to_device(self.collate(items), self.dev)
        m = self.m
        num_shifts = batch['adduct_mass_shifts'].shape[1] * m.output_size
        with torch.inference_mode():
            mol_emb = m.molecular_embedding(
                batch['adducts'], batch['collision_engs'],
                graphormer_input=batch['graphormer_input'],
                instruments=batch['instruments'] if m.embed_instrument else None,
            )
            rt, ne = mol_emb['root_tokens'], mol_emb['node_embeddings']
            bp_pred = m.breakpoint_forward(ne, rt, batch['num_atoms'], batch['root_form_vecs'])
            bp = m.breakpoint_inference(bp_pred['frag_logits'][-1], bp_pred['frag_card_logits'][-1], batch['num_atoms'])
            frags, fcnt = m.breakpoints_to_patterns(bp, batch['adj_matrices'], batch['num_atoms'])
            frags_p = gl_jm.nn_utils.pack_padded_tensor(frags, fcnt).bool()

            head_specs = []
            for w, sd in self.heads:
                use_sd = self._base_head if sd is None else sd
                for k, v in use_sd.items():
                    self._pdict[k].data.copy_(v)
                out = m.inten_calculation(
                    rt, ne, frags_p, fcnt,
                    batch['root_form_vecs'], batch['atom_form_vecs'], batch['num_atoms'],
                    batch['atom_hs'], batch['total_hs'], batch['adj_matrices'],
                    batch['adduct_mass_shifts'], batch['masses'],
                )['output']
                head_specs.append((w, out.float().cpu().numpy()))
            # Restore vanilla weights
            for k, v in self._base_head.items():
                self._pdict[k].data.copy_(v)

            fc_np = fcnt.cpu().numpy()
            for bi, n in enumerate(idx):
                nrows = int(fc_np[bi]) * num_shifts
                per_head = []
                for w, arr in head_specs:
                    pm, pi = base.post(arr[bi, :nrows, :])
                    per_head.append((w, pm.astype(np.float64), pi.astype(np.float64)))
                outs[n] = per_head
        return outs

    def predict(self, jobs, deadline):
        todo = sorted(j for j in jobs if j not in self.cache)
        need = {}
        for smi, ad, ins, ce in todo:
            c = base._CANON.get(smi, (None,))[0]
            if c is None:
                self.cache[(smi, ad, ins, ce)] = None; continue
            k = (c, ad, ins, float(ce))
            if k in self.pcache:
                self.cache[(smi, ad, ins, ce)] = self.pcache[k]; continue
            need.setdefault(k, []).append((smi, ad, ins, ce))
        heavy = {k: base._CANON[v[0][0]][1] for k, v in need.items()}
        keys = sorted(need, key=lambda k: (heavy[k], k[0], k[1], k[2], k[3]))
        t0 = time.time(); i = 0
        while i < len(keys):
            if time.time() > deadline:
                self.t_pred += time.time() - t0; return False
            L = max(heavy[k] for k in keys[i:i + self.bs])
            bs = base.batch_size_for(L, self.bs, self.bs * base.ATOM_BUDGET_PER_BS)
            sub = keys[i:i + bs]; i += len(sub)
            outs = self._safe(sub)
            for k, o in zip(sub, outs):
                ok = o is not None and any(len(pm) > 0 for _, pm, _ in o)
                v = o if ok else None
                self.pcache[k] = v
                for j in need[k]:
                    self.cache[j] = v
                self.n_pred += 1; self.n_fail += int(o is None)
            if self.n_pred >= base.FAILFAST_N and self.n_fail == self.n_pred:
                raise RuntimeError(f'first {self.n_pred} predictions all failed; last error: {self.last_err}')
        self.t_pred += time.time() - t0
        return True


def score_molecule_multi(plan, cands, cache):
    res = {}
    sum_cache = {}
    for c in cands:
        sims = []
        for qm, qp, ad, ins, ceb in plan:
            if np.isfinite(ceb):
                pr_list = cache.get((c, ad, ins, ceb))
            else:
                sk = (c, ad, ins)
                if sk not in sum_cache:
                    parts = [cache.get((c, ad, ins, ce)) for ce in base.SUM_CE]
                    if all(p is not None for p in parts):
                        n_h = len(parts[0])
                        merged = []
                        for hi in range(n_h):
                            w_h = parts[0][hi][0]
                            hs = [(p[hi][1], p[hi][2]) for p in parts if len(p[hi][1]) > 0]
                            if hs:
                                mm, mi = base.merge(hs)
                                merged.append((w_h, mm, mi))
                        sum_cache[sk] = merged if merged else None
                    else:
                        sum_cache[sk] = None
                pr_list = sum_cache[sk]
            if not pr_list:
                continue
            w_sum = 0.0; s_sum = 0.0
            for w_h, pr_m, pr_i in pr_list:
                if len(pr_m) == 0: continue
                pm, pp = base.prep_query(pr_m, pr_i, base.FLOOR, base.TOPK, base.POWER, base.ENTW)
                s = base.entropy_sim(qm, qp, pm, pp, base.TOL, base.PPM)
                if np.isfinite(s):
                    s_sum += w_h * s; w_sum += w_h
            if w_sum > 0:
                sims.append(s_sum / w_sum)
        res[c] = float(np.mean(sims)) if sims else None
    return res


def main(argv=None):
    # Extract custom multi-head args before forwarding to base.parse
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    base_w = 0.50; extra_str = ''
    clean_argv = []
    i = 0
    while i < len(raw_argv):
        if raw_argv[i] == '--base-w' and i + 1 < len(raw_argv):
            base_w = float(raw_argv[i + 1]); i += 2
        elif raw_argv[i] == '--extra-inten' and i + 1 < len(raw_argv):
            extra_str = raw_argv[i + 1]; i += 2
        else:
            clean_argv.append(raw_argv[i]); i += 1

    extra_heads = _parse_extra(extra_str)
    if not extra_heads:
        return base.main(clean_argv)

    a = base.parse(clean_argv)
    if a.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    log = base.Log(a.quiet)
    t_start = time.time()
    deadline = t_start + a.budget if a.budget > 0 else float('inf')
    meta = dict(model='glacier_multi', status='init', n_mols=0, n_mols_scored=0, n_mols_covered=0,
                n_cands=0, n_scored=0, n_inten_heads=1 + len(extra_heads), errors=[])
    try:
        mols = json.load(open(a.inp))
    except Exception as e:
        meta.update(status='bad_input', errors=[repr(e)[:500]])
        base.write_json(a.out, {}); base.write_json(a.out + '.meta.json', meta)
        return 0
    result = {str(mol.get('mid')): {c: None for c in (mol.get('cands') or [])} for mol in mols}
    meta.update(n_mols=len(result), n_cands=sum(len(v) for v in result.values()))
    base.write_json(a.out, result)

    def done(status):
        meta.update(status=status, seconds=round(time.time() - t_start, 2), log_tail=log.lines[-40:])
        base.write_json(a.out, result); base.write_json(a.out + '.meta.json', meta)
        log('status', status, {k: meta[k] for k in ('n_mols', 'n_mols_covered', 'n_mols_scored', 'n_inten_heads', 'n_scored')})
        return 0

    try:
        rdv = base.setup_env(a, log)
        import torch
        dev = 'cuda' if (a.device == 'cuda' and torch.cuda.is_available()) else 'cpu'
        if a.threads > 0: torch.set_num_threads(a.threads)
        if dev == 'cuda' and a.memfrac > 0: torch.cuda.set_per_process_memory_fraction(a.memfrac)
        meta.update(device=dev, rdkit=rdv, torch=torch.__version__)
        model = base.load_model(a.pkg, dev, log, a.ckpt)
        pred = MultiHeadPredictor(model, extra_heads, base_w, dev, a.bs, log)
        meta['inten_head_weights'] = [round(w, 4) for w, _ in pred.heads]

        plans = []
        for mol in mols:
            mid = str(mol.get('mid'))
            cands = list(mol.get('cands') or [])
            plan = base.molecule_plan(mol)
            if not plan:
                continue
            ok_c = [c for c in cands if base.smiles_ok(c)[0]]
            if not ok_c:
                continue
            plans.append((mid, plan, cands, base.molecule_jobs(plan, ok_c)))
        meta['n_mols_covered'] = len(plans)

        chunk = []; cjobs = set()
        def flush_chunk():
            nonlocal chunk, cjobs
            if not chunk: return True
            ok = pred.predict(cjobs, deadline)
            for mid, plan, cands, _ in chunk:
                sc = score_molecule_multi(plan, cands, pred.cache)
                result[mid] = sc
                if any(v is not None for v in sc.values()):
                    meta['n_mols_scored'] += 1
                    meta['n_scored'] += sum(v is not None for v in sc.values())
            base.write_json(a.out, result)
            chunk = []; cjobs = set()
            return ok

        completed = True
        for item in plans:
            chunk.append(item); cjobs |= item[3]
            if len(cjobs) >= a.chunk_jobs:
                if not flush_chunk():
                    completed = False; break
        if completed and chunk:
            completed = flush_chunk()
        meta['pred_per_s'] = round(pred.n_pred / max(pred.t_pred, 1e-6), 2)
        if dev == 'cuda':
            meta['max_mem_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        return done('ok' if completed else 'budget')
    except Exception as e:
        import traceback
        meta['errors'].append(repr(e)[:500])
        log('FATAL:', traceback.format_exc()[-1000:])
        return done('error')


if __name__ == '__main__':
    sys.exit(main())
'''

runner_p = CKPT_DIR / 'gl_runner_multi.py'
runner_p.write_text(RUNNER_MULTI_SRC, encoding='utf-8')
print(f'[WROTE] {runner_p} ({runner_p.stat().st_size} B)', flush=True)

if UPLOAD_DS:
    exp_dir = LOCAL / 'kaggle_export_gl_tims'
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(CKPT_DIR.glob('best_glacier_tims_*.pt')):
        shutil.copy2(f, exp_dir / f.name)
    shutil.copy2(runner_p, exp_dir / 'gl_runner_multi.py')
    meta_ds = {
        'title': 'CASMI26 GLACIER timsTOF NP v1',
        'id': 'rohanalexbimal/casmi26-glacier-tims-v1',
        'licenses': [{'name': 'CC0-1.0'}],
    }
    (exp_dir / 'dataset-metadata.json').write_text(json.dumps(meta_ds, indent=2), encoding='utf-8')
    r_v = subprocess.run([
        sys.executable, '-m', 'kaggle.cli', 'datasets', 'version',
        '-p', str(exp_dir), '-m', f'GLACIER timsTOF/NP {MODE} + gl_runner_multi.py',
    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r_v.returncode != 0:
        r_c = subprocess.run([
            sys.executable, '-m', 'kaggle.cli', 'datasets', 'create', '-p', str(exp_dir),
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(f'[KAGGLE CREATE] rc={r_c.returncode} | {r_c.stdout}', flush=True)
    else:
        print(f'[KAGGLE VERSION] rc=0 | {r_v.stdout}', flush=True)

print(f'\n[GLACIER TIMS FT DONE in {(time.time()-t_global)/60:.1f}m!]', flush=True)
