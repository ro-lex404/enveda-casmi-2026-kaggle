# ==============================================================================
# CASMI 2026 — COLAB 09: ZERO-LEAK timsTOF-ICEBERG `inten.pt` FINE-TUNER
#                        (+ 45s ZERO-LEAK MIST CHECK ON cv_1000)
#
# Architecture:
#   - Uses `ahmedberatozer/casmi26-iceberg` pure-PyTorch DGL + torch_scatter
#     shims and `_speed_patches()` (ZERO DGL install issues on Colab!).
#   - `gen.pt` (fragment DAG generator) is 100% FROZEN -> zero risk of breaking
#     fragmentation trees (eliminates the `colab_05` GLACIER failure mode!).
#   - Fine-tunes ONLY `inten.pt` (13.8 MB) on competition timsTOF/QTOF +
#     Enveda-180 Pos spectra using exact differentiable Spectral Entropy +
#     Sqrt-Cosine loss at `max(0.01 Da, 20 ppm)` + L2-SP anchor regularization
#     + EMA (0.995) + per-epoch Drive checkpointing & auto-resume.
#   - Saves exact drop-in `inten.pt` (`weights_only=True`, `strict=True`) so
#     Kaggle T4 runs BOTH `msg_all/inten.pt` + `timsTOF/inten.pt` on the EXACT
#     same frozen `gen.pt` DAGs for only +2-4 min!
#
# Modes (env var `ICE_FT_MODE`):
#   - `cv_zeroleak` (default, Seed 1): strictly excludes ALL cv_1000 + tautomer
#     groups + enveda-np-examples + val396 truth keys. (~1-1.5h on L4, ~3-4 CU!)
#   - `full_refit`  (Seed 2, run ONLY after Seed 1 passes gate): fresh seed on
#     100% of competition train.parquet timsTOF/QTOF + Enveda-180 Pos spectra.
# ==============================================================================
import copy
import gc
import hashlib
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
MODE = os.environ.get('ICE_FT_MODE', 'cv_zeroleak').strip().lower()
assert MODE in ('cv_zeroleak', 'full_refit'), f'Bad ICE_FT_MODE={MODE}'
SEED = 20261208 if MODE == 'cv_zeroleak' else 20261209
EPOCHS = int(os.environ.get('ICE_FT_EPOCHS', '8'))
LR = float(os.environ.get('ICE_FT_LR', '6e-5'))
L2_SP_LAMBDA = float(os.environ.get('ICE_FT_L2SP', '5e-4'))
EMA_DECAY = 0.995
BATCH_SIZE = int(os.environ.get('ICE_FT_BS', '32'))
GRAD_ACCUM = 2
TARGET_N_SPECS = int(os.environ.get('ICE_FT_NSPECS', '36000'))
ELECTRON_MASS_DA = 0.00054858
SKIP_MIST_CV1000 = os.environ.get('SKIP_MIST_CV1000', '0') == '1'
PURE_TIMS = os.environ.get('ICE_FT_PURE_TIMS', '0') == '1'
TAG_PREFIX = 'puretims' if PURE_TIMS else 'timstof'

# ── 0. Drive Mount, Kaggle Creds & Packages ──
if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
DRIVE_I = Path('/content/drive/MyDrive/casmi26_iceberg_tims')
for sub in ('cache', 'ckpts', 'cv', 'export'):
    (DRIVE_I / sub).mkdir(parents=True, exist_ok=True)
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

try:
    for _m in ('rdkit', 'scipy', 'pyarrow', 'numba', 'einops'):
        importlib.import_module(_m)
except Exception:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    'rdkit==2026.03.3', 'pyarrow', 'kaggle', 'scipy', 'numba', 'einops'], check=True)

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

assert torch.cuda.is_available(), 'CUDA GPU required for ICEBERG fine-tuning!'
DEVICE = torch.device('cuda')
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
print(f'[SETUP] Mode={MODE} | PureTims={PURE_TIMS} | Seed={SEED} | GPU={torch.cuda.get_device_name(0)} | '
      f'PyTorch={torch.__version__} | RDKit={Chem.rdBase.rdkitVersion}', flush=True)


def dl_ds(slug: str, name: str) -> Path:
    dst = LOCAL / name
    if dst.exists() and any(dst.rglob('*')):
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                    '-d', slug, '-p', str(dst), '--unzip'], check=True)
    print(f'  [DL] {slug} -> {dst} ({time.time()-t0:.1f}s)', flush=True)
    return dst


ICE_PKG = dl_ds('ahmedberatozer/casmi26-iceberg', 'casmi26_iceberg')
VAL_DIR = dl_ds('rohanalexbimal/casmi26-offline-val396-cache-v1', 'val396_cache')
FOLDS_DIR = dl_ds('dmitriigluzdov/casmi26-identity-disjoint-validation-folds', 'folds')

# ── Load Zero-Leak Benchmarks (cv_1000 + val396) ──
cv_q = pd.read_parquet(DRIVE_A / 'cv' / 'cv_1000_queries.parquet')
cv_p = pd.read_parquet(DRIVE_A / 'cv' / 'cv_1000_isomer_panels.parquet')
val_meta = json.loads((DRIVE_A / 'cv' / 'cv_1000_val_keys.json').read_text(encoding='utf-8'))
VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))
ICE_VAN_CACHE = json.loads((VAL_DIR / 'ice_out.json').read_text(encoding='utf-8'))
VAL_TEST_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')


# ==============================================================================
# STEP 0 (~45s): ZERO-LEAK MIST UNSEEN-MOLECULE CHECK ON cv_1000 (F0pos vs timsNP)
# ==============================================================================
MIST_CV1000_P = DRIVE_V / 'cv1000_mist_oof.parquet'
if not SKIP_MIST_CV1000 and not MIST_CV1000_P.is_file():
    print('\n' + '=' * 80)
    print('STEP 0: ZERO-LEAK MIST CHECK ON cv_1000 (219 timsNP + 329 F0pos, ~45s)')
    print('=' * 80, flush=True)
    try:
        mist_pkg = dl_ds('ahmedberatozer/casmi26-mist-msg-v1', 'mist_msg_v1')
        mist_ckpt = list(mist_pkg.rglob('mist_fp.ckpt'))[0]
        src_root = list(mist_pkg.rglob('models/mist_model.py'))[0].parent.parent

        def _mpkg(name, parent=None):
            mod = types.ModuleType(name); mod.__path__ = []
            sys.modules[name] = mod
            if parent is not None:
                setattr(sys.modules[parent], name.rsplit('.', 1)[-1], mod)
            return mod

        def _mld(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            setattr(sys.modules[name.rsplit('.', 1)[0]], name.rsplit('.', 1)[-1], mod)
            spec.loader.exec_module(mod)
            return mod

        if 'mist' not in sys.modules:
            _mpkg('mist'); u = _mpkg('mist.utils', 'mist')
            _mpkg('mist.data', 'mist'); _mpkg('mist.models', 'mist')
            for lf in ('chem_utils', 'spectra_utils'):
                m = _mld(f'mist.utils.{lf}', src_root / 'utils' / f'{lf}.py')
                for k, v in vars(m).items():
                    if not k.startswith('_'):
                        setattr(u, k, v)
            _mld('mist.data.data', src_root / 'data' / 'data.py')
            _mld('mist.data.featurizers', src_root / 'data' / 'featurizers.py')
            base = types.ModuleType('mist.models.base')

            class _MBase(nn.Module):
                def __init__(self, **kw):
                    super().__init__()

                def save_hyperparameters(self, *a, **kw):
                    return None

            base.TorchModel = _MBase
            base.register_model = lambda cls: cls
            sys.modules['mist.models.base'] = base
            sys.modules['mist.models'].base = base
            for lf in ('transformer_layer', 'form_embedders', 'modules', 'mist_model'):
                _mld(f'mist.models.{lf}', src_root / 'models' / f'{lf}.py')

        m_utils = sys.modules['mist.utils']
        m_data = sys.modules['mist.data.data']
        m_feats = sys.modules['mist.data.featurizers']
        MistNet = sys.modules['mist.models.mist_model'].MistNet

        ck = torch.load(str(mist_ckpt), map_location='cpu', weights_only=True)
        hp = dict(ck['hyper_parameters'])
        mnet = MistNet(**hp)
        mnet.load_state_dict(ck['state_dict'], strict=True)
        mnet.eval().to(DEVICE)
        mwork = LOCAL / 'mist_cv1000_work'; mwork.mkdir(parents=True, exist_ok=True)
        fhp = dict(hp)
        fhp.update(subform_folder=str(mwork), cache_featurizers=False, augment_data=False,
                   forward_labels=None, forward_aug_folder=None, magma_folder=None)
        sfeat = m_feats.PeakFormulaTest(**fhp)
        fpfeat = m_feats.FingerprintFeaturizer(fp_names=hp['fp_names'])

        t0 = time.time()
        by_mid_q = {str(m): g for m, g in cv_q.groupby('molecule_id', sort=False)}
        fp_cache = {}
        oof_rows = []
        for mid, grp in cv_p.groupby('molecule_id', sort=False):
            mid = str(mid)
            qsub = by_mid_q.get(mid)
            if qsub is None:
                continue
            smis = grp['smiles'].astype(str).tolist()
            grouped = {}
            for smi in smis:
                if smi not in fp_cache:
                    try:
                        mol = Chem.MolFromSmiles(smi)
                        if mol is None or mol.GetNumAtoms() == 0 or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
                            fp_cache[smi] = None
                        else:
                            obj = m_data.Mol(mol=mol, smiles=smi)
                            fm = obj.get_molform()
                            if not fm or not m_utils.has_valid_els(fm):
                                fp_cache[smi] = None
                            else:
                                dense = m_utils.formula_to_dense(fm)
                                prod = math.prod(int(x) + 1 for x in dense if x > 0)
                                if (dense < 0).any() or (dense >= 255).any() or prod > 250000:
                                    fp_cache[smi] = None
                                else:
                                    fp_cache[smi] = (fm, fpfeat.featurize(obj).astype(np.float32), prod)
                    except Exception:
                        fp_cache[smi] = None
                ent = fp_cache[smi]
                if ent is not None:
                    grouped.setdefault(ent[0], []).append((smi, ent[1], ent[2]))
            for fm, members in grouped.items():
                prod = members[0][2]
                feats = []
                for ri, row in enumerate(qsub.to_dict('records')):
                    ad = str(row.get('adduct', ''))
                    if ad not in ('[M+H]+', '[M+Na]+'):
                        continue
                    try:
                        prec = float(row['precursor_mz'])
                        mz = np.asarray(row['ms2_mzs'], dtype=float)
                        it = np.asarray(row['ms2_normalized_intensities'], dtype=float)
                        kp = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
                        mz, it = mz[kp], it[kp]
                        if not len(mz):
                            continue
                        spec = m_utils.process_spec_file({'parentmass': prec}, [('r', np.column_stack((mz, it)))])
                        if spec is None or len(spec) == 0 or len(spec) * prod * 8 > 160000000:
                            continue
                        nm = hashlib.sha256(f'{mid}|{fm}|{ri}'.encode()).hexdigest()[:24]
                        tree = m_utils.get_output_dict(spec_name=nm, spec=spec, form=fm, mass_diff_type='ppm', mass_diff_thresh=20, ion_type=ad)
                        if tree['output_tbl'] is None or not tree['output_tbl']['formula']:
                            continue
                        pj = mwork / f'{nm}.json'
                        pj.write_text(json.dumps(tree), encoding='utf-8')
                        sfeat.spec_name_to_subform_file[nm] = pj
                        so = m_data.Spectra(spectra_name=nm, spectra_formula=fm, instrument=str(row.get('instrument_type', '')))
                        feats.append(sfeat.featurize(so))
                    except Exception:
                        continue
                if not feats:
                    continue
                batch = sfeat.collate_fn(feats)
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        batch[k] = v.to(DEVICE)
                with torch.inference_mode():
                    pred, _ = mnet.encode_spectra(batch)
                pnp = pred.float().cpu().numpy()
                fps = np.stack([x[1] for x in members], axis=0)
                den = np.linalg.norm(pnp, axis=1, keepdims=True) * np.linalg.norm(fps, axis=1)[None, :]
                sc = np.clip((pnp @ fps.T) / np.maximum(den, 1e-8), 0.0, 1.0).mean(axis=0)
                for (smi, _, _), val in zip(members, sc):
                    oof_rows.append((mid, smi, float(val)))
        mdf = pd.DataFrame(oof_rows, columns=['molecule_id', 'smiles', 'mist_cos'])
        mdf.to_parquet(MIST_CV1000_P, index=False)
        mmap = {(str(m), str(s)): float(v) for m, s, v in zip(mdf.molecule_id, mdf.smiles, mdf.mist_cos)}
        cov_mids = set(mdf['molecule_id'].astype(str))
        # Eval MIST strictly on covered cv_1000 panels
        m_eval = []
        for mid, grp in cv_p.groupby('molecule_id', sort=False):
            mid = str(mid)
            if mid not in cov_mids:
                continue
            vals = np.array([mmap.get((mid, s), -1e9) for s in grp['smiles'].astype(str)], dtype=np.float64)
            order = np.argsort(-vals, kind='mergesort')
            hits = np.where(grp['is_truth'].to_numpy()[order] == 1)[0]
            rk = int(hits[0]) + 1 if len(hits) else 0
            m_eval.append((str(grp['split_tag'].iloc[0]), 1.0 / rk if 1 <= rk <= 25 else 0.0, int(rk == 1)))
        ed = pd.DataFrame(m_eval, columns=['tag', 'mrr', 'r1'])
        parts = []
        for tg in ('ALL', 'timsNP', 'F0pos'):
            sub = ed if tg == 'ALL' else ed[ed.tag == tg]
            if len(sub):
                parts.append(f'{tg}: MRR={sub.mrr.mean():.4f} R@1={100*sub.r1.mean():.1f}% (n={len(sub)})')
        print(f'[MIST cv_1000 ZERO-LEAK ({time.time()-t0:.1f}s)] ' + ' | '.join(parts), flush=True)
        del mnet, ck
        torch.cuda.empty_cache()
    except Exception as e:
        print(f'[MIST cv_1000 check skipped due to error: {e}]', flush=True)
elif MIST_CV1000_P.is_file():
    print(f'[INSTANT] MIST cv_1000 OOF already cached at {MIST_CV1000_P}', flush=True)
    mdf = pd.read_parquet(MIST_CV1000_P)
    mmap = {(str(m), str(s)): float(v) for m, s, v in zip(mdf.molecule_id, mdf.smiles, mdf.mist_cos)}
    cov_mids = set(mdf['molecule_id'].astype(str))
    m_eval = []
    for mid, grp in cv_p.groupby('molecule_id', sort=False):
        mid = str(mid)
        if mid not in cov_mids:
            continue
        vals = np.array([mmap.get((mid, s), -1e9) for s in grp['smiles'].astype(str)], dtype=np.float64)
        order = np.argsort(-vals, kind='mergesort')
        hits = np.where(grp['is_truth'].to_numpy()[order] == 1)[0]
        rk = int(hits[0]) + 1 if len(hits) else 0
        m_eval.append((str(grp['split_tag'].iloc[0]), 1.0 / rk if 1 <= rk <= 25 else 0.0, int(rk == 1)))
    ed = pd.DataFrame(m_eval, columns=['tag', 'mrr', 'r1'])
    parts = []
    for tg in ('ALL', 'timsNP', 'F0pos'):
        sub = ed if tg == 'ALL' else ed[ed.tag == tg]
        if len(sub):
            parts.append(f'{tg}: MRR={sub.mrr.mean():.4f} R@1={100*sub.r1.mean():.1f}% (n={len(sub)})')
    print('[MIST cv_1000 ZERO-LEAK (cached)] ' + ' | '.join(parts), flush=True)


# ==============================================================================
# STEP 1: WIRE ICEBERG SHIM + LOAD gen.pt (FROZEN) & inten.pt (TRAINABLE)
# ==============================================================================
print('\n' + '=' * 80)
print('STEP 1: SETUP ICEBERG ENGINE + GRADIENT FLOW SANITY CHECK')
print('=' * 80, flush=True)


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


# Lightweight PyTorch Lightning package stub if not installed (supports submodules like pytorch_lightning.loggers.logger!)
_pl_stubbed = False
if 'pytorch_lightning' not in sys.modules:
    try:
        importlib.import_module('pytorch_lightning')
    except Exception:
        _pl_stubbed = True
        pl_mod = _StubModule('pytorch_lightning')
        pl_mod.__path__ = []

        class _LightningModule(nn.Module):
            def __init__(self, *a, **k):
                super().__init__()

            def save_hyperparameters(self, *a, **k):
                pass

            def freeze(self):
                for p in self.parameters():
                    p.requires_grad = False
                self.eval()

            def log(self, *a, **k):
                pass

        pl_mod.LightningModule = _LightningModule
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
print(f'[ICE SHIM] pl_stubbed={_pl_stubbed} | stubbed_opt={_missing_opt}', flush=True)

import ms_pred.common as mcommon
import ms_pred.common.chem_utils as mcu
import ms_pred.nn_utils as mnnu
import ms_pred.nn_utils.nn_utils as mnnu_mod
import ms_pred.nn_utils.dgl_modules as mdglm
from ms_pred.iceberg import gen_model, inten_model, joint_model
from ms_pred.magma.fragmentation import FRAGMENT_ENGINE_PARAMS

_ice_cache_root = os.path.join(tempfile.gettempdir(), 'ice_ms_pred_cache')
mcu.user_cache_dir = lambda name, *x, **k: os.path.join(_ice_cache_root, name)
MAX_BROKEN_BONDS = FRAGMENT_ENGINE_PARAMS['max_broken_bonds']


def _apply_ice_speed_patches():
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


_apply_ice_speed_patches()

GEN_CKPT_P = ICE_PKG / 'ckpt' / 'gen.pt'
INTEN_CKPT_P = ICE_PKG / 'ckpt' / 'inten.pt'
gen_ck = torch.load(str(GEN_CKPT_P), map_location='cpu', weights_only=True)
inten_ck = torch.load(str(INTEN_CKPT_P), map_location='cpu', weights_only=True)
ORIG_INTEN_HP = dict(inten_ck['hyper_parameters'])
ORIG_INTEN_SD = {k: v.clone() for k, v in inten_ck['state_dict'].items()}

gen_net = gen_model.FragGNN(**gen_ck['hyper_parameters']).to(DEVICE)
gen_net.load_state_dict(gen_ck['state_dict'], strict=True)
gen_net.eval()
for p in gen_net.parameters():
    p.requires_grad = False

inten_net = inten_model.IntenGNN(**ORIG_INTEN_HP).to(DEVICE)
inten_net.load_state_dict(ORIG_INTEN_SD, strict=True)
n_inten_params = sum(p.numel() for p in inten_net.parameters() if p.requires_grad)
print(f'[LOADED] gen.pt (FROZEN) + inten.pt ({n_inten_params:,} trainable params | '
      f'embed_inst={inten_net.embed_instrument} | include_unshifted={inten_net.include_unshifted_mz})', flush=True)


def run_frozen_gen_and_build_inten_inputs(smis, adducts, instruments, ces, precs):
    """Exact verbatim DAG-building path from joint_model.py (runs under torch.no_grad())."""
    B = len(smis)
    with torch.no_grad():
        frag_preds, root_reprs = gen_net.predict_mol(
            root_smi=smis,
            collision_eng=ces,
            precursor_mz=precs,
            instrument=instruments if gen_net.embed_instrument else None,
            adduct=adducts,
            threshold=0.0,
            device=DEVICE,
            max_nodes=100,
            canonical_root_smi=True,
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
             (mcommon.ion2mass[add], mcommon.ELECTRON_MASS)
             for add in adducts], device=DEVICE)[:, :, None] + (
            (torch.arange(MAX_BROKEN_BONDS * 2 + 1, device=DEVICE)[None, None, :] - MAX_BROKEN_BONDS)
            * mcommon.CHEM_MASSES[mcommon.element_to_ind['H']].item()
        )
        masses = frag_preds['masses_no_adduct'][:, :max_nfrags, None, None] + mass_offset[:, None, :, :]
        adducts_t = torch.tensor([mcommon.ion2onehot_pos[a] for a in adducts], device=DEVICE, dtype=torch.float)
        ces_t = torch.tensor(ces, device=DEVICE, dtype=torch.float)
        precs_t = torch.tensor(precs, device=DEVICE, dtype=torch.float)
        inst_t = (torch.tensor([mcommon.instrument2onehot_pos[i] for i in instruments], device=DEVICE, dtype=torch.float)
                  if inten_net.embed_instrument else None)
        root_forms = frag_preds['root_form_vec']
        frag_forms = frag_preds['frag_form_vecs'][:, :max_nfrags]
    return dict(
        graphs=frag_graphs, root_repr=root_reprs, ind_maps=ind_maps, num_frags=num_frags,
        broken=broken_bonds, collision_engs=ces_t, precursor_mzs=precs_t, adducts=adducts_t,
        instruments=inst_t, max_add_hs=max_add_hs, max_remove_hs=max_remove_hs,
        masses=masses, root_forms=root_forms, frag_forms=frag_forms,
    )


def differentiable_spec_loss(masses, pred_out, num_frags, obs_mzs_list, obs_its_list):
    """Exact differentiable Spectral Entropy (0.60) + Sqrt-Cosine (0.40) loss at max(0.01 Da, 20 ppm)."""
    eps = 1e-8
    log4 = math.log(4.0)
    use_m = masses if inten_net.include_unshifted_mz else masses[:, :, :1, :]
    losses_ent, losses_cos = [], []
    for i in range(len(obs_mzs_list)):
        nf = int(num_frags[i].item())
        if nf <= 0:
            continue
        pm = use_m[i, :nf].reshape(-1)
        pi = pred_out[i, :nf, 0, :].reshape(-1).clamp_min(0.0)
        assert pm.shape == pi.shape, f'Mass/intensity shape mismatch: {pm.shape} vs {pi.shape}'
        p_sum = pi.sum()
        if float(p_sum.detach().item()) <= 1e-9:
            losses_ent.append(pi.sum() * 0.0 + 1.0)
            losses_cos.append(pi.sum() * 0.0 + 1.0)
            continue

        om = torch.as_tensor(obs_mzs_list[i], device=DEVICE, dtype=torch.float32)
        oi = torch.as_tensor(obs_its_list[i], device=DEVICE, dtype=torch.float32)
        if len(om) == 0:
            continue
        # Entropy weighting on observed spectrum (exact ice_runner.py `_weights`!)
        P = oi / oi.sum().clamp_min(eps)
        S_obs = -(P * torch.log(P.clamp_min(eps))).sum()
        if float(S_obs.item()) < 3.0:
            w = 0.25 + 0.25 * S_obs
            P = P.pow(w)
            P = P / P.sum().clamp_min(eps)

        # Normalize predicted peaks to probability distribution Q
        Q_raw = pi / (p_sum + eps)
        # Match predicted fragment m/z to observed peaks within max(0.01 Da, 20 ppm)
        tol = torch.clamp(om * 20e-6, min=0.01)                           # [n_obs]
        diff = (pm[:, None] - om[None, :]).abs()                          # [n_pred, n_obs]
        M = (diff <= tol[None, :]).float()                                # [n_pred, n_obs]
        # Split predicted peaks that match >1 observed peak evenly to preserve total prob mass = 1.0
        row_cnt = M.sum(dim=1, keepdim=True)                              # [n_pred, 1]
        M_norm = M / row_cnt.clamp_min(1.0)
        Q_on_obs = (Q_raw[:, None] * M_norm).sum(dim=0)                   # [n_obs]
        unm_mask = (row_cnt[:, 0] == 0.0).float()
        Q_unm = (Q_raw * unm_mask)                                        # [n_pred]

        # 1) Exact Spectral Entropy Similarity S_ent in [0, 1]
        H_P = -(P * torch.log(P.clamp_min(eps))).sum()
        H_Q = -(Q_on_obs * torch.log(Q_on_obs.clamp_min(eps))).sum() - (Q_unm * torch.log(Q_unm.clamp_min(eps))).sum()
        M_on = 0.5 * (P + Q_on_obs)
        M_un = 0.5 * Q_unm
        H_M = -(M_on * torch.log(M_on.clamp_min(eps))).sum() - (M_un * torch.log(M_un.clamp_min(eps))).sum()
        s_ent = (1.0 - (2.0 * H_M - H_P - H_Q) / log4).clamp(0.0, 1.0)

        # 2) Sqrt-Cosine Similarity (smooth gradient on weak peaks!)
        s_cos = (torch.sqrt(P.clamp_min(eps)) * torch.sqrt(Q_on_obs.clamp_min(eps))).sum().clamp(0.0, 1.0)

        losses_ent.append(1.0 - s_ent)
        losses_cos.append(1.0 - s_cos)
    if not losses_ent:
        return None, 0.0, 0.0
    le = torch.stack(losses_ent).mean()
    lc = torch.stack(losses_cos).mean()
    return 0.60 * le + 0.40 * lc, float(1.0 - le.detach().item()), float(1.0 - lc.detach().item())


# Mandatory 2-Second Gradient Flow Sanity Check (Anti-Bug Gate!)
inten_net.train()
_sm_inp = run_frozen_gen_and_build_inten_inputs(
    ['O=c1cc(-c2ccccc2)oc2cc(O)cc(O)c12', 'COc1ccc2c(c1)c(=O)cc(c1ccccc1)o2'],
    ['[M+H]+', '[M+H]+'], ['QTOF', 'QTOF'], [35.0, 35.0], [0.0, 0.0]
)
_sm_out = inten_net.forward(**_sm_inp)
_sm_loss, _sm_ent, _sm_cos = differentiable_spec_loss(
    _sm_inp['masses'], _sm_out['output'], _sm_inp['num_frags'],
    [np.array([153.018, 255.065], np.float32), np.array([167.034, 253.086], np.float32)],
    [np.array([0.8, 1.0], np.float32), np.array([0.7, 1.0], np.float32)],
)
assert _sm_loss is not None and torch.isfinite(_sm_loss), 'Sanity loss is None/NaN!'
_sm_loss.backward()
_n_tot_p = sum(1 for p in inten_net.parameters() if p.requires_grad)
_n_grad_p = sum(1 for p in inten_net.parameters() if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0)
inten_net.zero_grad(set_to_none=True)
print(f'[GRADIENT SANITY OK] {_n_grad_p}/{_n_tot_p} trainable tensors received finite non-zero grads | '
      f'loss={_sm_loss.item():.4f} (ent={_sm_ent:.3f}, cos={_sm_cos:.3f})', flush=True)
assert _n_grad_p >= int(0.85 * _n_tot_p), f'Broken gradient flow: only {_n_grad_p}/{_n_tot_p} params got grads!'


# ==============================================================================
# STEP 2: EXACT ice_runner.py NUMBA EVALUATOR + PRE-CACHED ZERO-LEAK BENCHMARKS
# ==============================================================================
print('\n' + '=' * 80)
print('STEP 2: EXACT ice_runner.py EVALUATOR + VANILLA ICEBERG BASELINE')
print('=' * 80, flush=True)

COV_ADDUCTS = ('[M+H]+', '[M+Na]+')
SUM_CE = (20.0, 40.0, 60.0)
LOG4 = np.log(4.0)
SIM_EPS = 1e-9
VALID_ELS = set(mcommon.VALID_ELEMENTS)


@njit(cache=False)
def clean_peaks(mz, it, prec_mz, floor, topk, max_over_prec):
    n = len(mz)
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] > mx:
            mx = it[i]
    if mx <= 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    thr = floor * mx
    c = 0
    for i in range(n):
        if mz[i] <= prec_mz + max_over_prec and it[i] >= thr and mz[i] > 0:
            c += 1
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
    for i in range(c):
        om[i] = mz[idx[i]]; oi[i] = it[idx[i]] / mx
    o = np.argsort(om)
    om2 = np.empty(c, np.float32); oi2 = np.empty(c, np.float32)
    for i in range(c):
        om2[i] = om[o[i]]; oi2[i] = oi[o[i]]
    return om2, oi2


@njit(cache=False, fastmath=True)
def _weights(it, power, ent_weight):
    n = len(it); p = np.empty(n, np.float64); s = 0.0
    for i in range(n):
        v = it[i] ** power; p[i] = v; s += v
    if s <= 0:
        return p
    for i in range(n):
        p[i] /= s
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
def prep_query(mz, it, floor=0.002, topk=256, power=1.0, ent_weight=True):
    n = len(mz); mx = 0.0
    for i in range(n):
        if it[i] > mx: mx = it[i]
    if mx <= 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)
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
    for i in range(c):
        om[i] = mz[idx[i]]; oi[i] = it[idx[i]]
    return om, _weights(oi, power, ent_weight)


@njit(cache=False, fastmath=True)
def entropy_sim(qmz, qp, cmz, cp, tol=0.01, ppm_tol=20.0):
    n = len(qmz); m = len(cmz)
    if n == 0 or m == 0:
        return 0.0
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
        if d < -t:
            v = qp[i] * 0.5; i += 1
        elif d > t:
            v = cp[j] * 0.5; j += 1
        else:
            v = (qp[i] + cp[j]) * 0.5; i += 1; j += 1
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
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return 'QTOF'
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
        if vs:
            ce = float(np.mean(vs))
    if not np.isfinite(ce) and ce_ev is not None:
        try:
            arr = np.asarray(ce_ev, dtype=np.float64).reshape(-1)
            arr = arr[np.isfinite(arr) & (arr > 0)]
            if len(arr):
                ce = float(arr.mean())
        except Exception:
            pass
    if not np.isfinite(ce) and ce_orig is not None:
        vs = [float(x) for x in re.findall(r'[0-9]+\.?[0-9]*', str(ce_orig)) if 0 < float(x) < 300]
        if vs:
            ce = float(np.mean(vs))
    if not np.isfinite(ce):
        return np.nan
    ceb = float(np.round(ce / 5.0) * 5.0)
    return max(5.0, min(150.0, ceb))


def post_spec(sp_np, k=100):
    sp_np = sp_np[sp_np[:, 1] > 0]
    if len(sp_np) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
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
    k = np.round(mz, 4)
    u, inv = np.unique(k, return_inverse=True)
    w = np.bincount(inv, weights=it)
    return u, w / max(float(w.max()), 1e-12)


_ICE_CANON_CACHE = {}


def ice_canon(smi, max_atoms=64):
    if smi in _ICE_CANON_CACHE:
        return _ICE_CANON_CACHE[smi]
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None or m.GetNumAtoms() == 0 or m.GetNumAtoms() > max_atoms or len(Chem.GetMolFrags(m)) != 1:
            _ICE_CANON_CACHE[smi] = None
            return None
        if not ({a.GetSymbol() for a in m.GetAtoms()} <= VALID_ELS):
            _ICE_CANON_CACHE[smi] = None
            return None
        r = mcommon.smiles_from_inchi(mcommon.inchi_from_smiles(mcommon.rm_stereo(str(smi))))
        if not r or Chem.MolFromSmiles(r) is None:
            _ICE_CANON_CACHE[smi] = None
            return None
        _ICE_CANON_CACHE[smi] = r
        return r
    except Exception:
        _ICE_CANON_CACHE[smi] = None
        return None


_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(64); _TAUT.SetMaxTransforms(64)
_MK_CACHE = {}


def metric_key_and_fm(smi):
    if smi in _MK_CACHE:
        return _MK_CACHE[smi]
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    if m is None:
        _MK_CACHE[smi] = ('', ''); return ('', '')
    fm = rdmd.CalcMolFormula(m)
    try:
        mt = _TAUT.Canonicalize(m); Chem.RemoveStereochemistry(mt)
        k = Chem.MolToInchiKey(mt)[:14]
    except Exception:
        Chem.RemoveStereochemistry(m); k = Chem.MolToInchiKey(m)[:14]
    _MK_CACHE[smi] = (k, fm)
    return (k, fm)


# Build compact validation plans for BOTH:
#   (A) val396 timsNP_POS (same-formula isomers, exact match to ice_out.json!)
#   (B) cv_1000 POS (219 timsNP + 329 F0pos, top-20 isomers per mol!)
def build_val_bench():
    # A) val396 timsNP_POS
    v396_plans = {}
    v396_cands = {}
    v396_tkey = {}
    by_mid_v = {str(m): g for m, g in VAL_TEST_DF.groupby('molecule_id', sort=False)}
    for m in sorted(VAL_TRUTH.keys()):
        if not (str(VAL_TRUTH[m].get('source', '')).startswith('tims') or m.startswith('val_tnp_')):
            continue
        g = by_mid_v.get(m)
        if g is None:
            continue
        tk, tfm = metric_key_and_fm(VAL_TRUTH[m]['smiles'])
        cands = [s for s in E004['prefusion'].get(m, [])[:25] if metric_key_and_fm(s)[1] == tfm and ice_canon(s, max_atoms=96) is not None]
        if len(cands) < 2:
            continue
        plan = []
        for r in g.itertuples(index=False):
            ad = str(getattr(r, 'adduct', '') or '')
            md = str(getattr(r, 'ionization_mode', '') or '').lower()
            if ad not in COV_ADDUCTS or not md.startswith('pos'):
                continue
            prec = float(r.precursor_mz)
            mz = np.asarray(r.ms2_mzs, np.float64); it = np.asarray(r.ms2_normalized_intensities, np.float64)
            m1, i1 = clean_peaks(mz, it, prec, 0.001, 512, 2.0)
            cm, ci = clean_peaks(m1.astype(np.float64), i1.astype(np.float64), prec, 0.001, 512, 2.0)
            qm, qp = prep_query(cm.astype(np.float64), ci.astype(np.float64))
            if len(qm) < 2:
                continue
            plan.append((qm, qp, ad, instr_token(getattr(r, 'instrument_type', '')), ce_bucket_from_row(r)))
        if plan:
            v396_plans[m] = plan
            v396_cands[m] = cands
            v396_tkey[m] = tk

    # B) cv_1000 POS (timsNP + F0pos)
    cv_plans, cv_cands, cv_truth_set, cv_tag = {}, {}, {}, {}
    by_mid_c = {str(m): g for m, g in cv_q.groupby('molecule_id', sort=False)}
    for mid, grp in cv_p.groupby('molecule_id', sort=False):
        mid = str(mid)
        tg = str(grp['split_tag'].iloc[0])
        if tg not in ('timsNP', 'F0pos'):
            continue
        g = by_mid_c.get(mid)
        if g is None:
            continue
        cands_all = grp['smiles'].astype(str).tolist()
        is_tr = grp['is_truth'].to_numpy()
        # Cap to 25 isomers (always keeping truth!) for fast 10s/epoch eval
        tr_smis = [s for s, t in zip(cands_all, is_tr) if t == 1]
        oth_smis = [s for s, t in zip(cands_all, is_tr) if t == 0][:24]
        cands = [s for s in dict.fromkeys(tr_smis + oth_smis) if ice_canon(s, max_atoms=96) is not None]
        if len(cands) < 2 or not any(s in tr_smis for s in cands):
            continue
        plan = []
        for r in g.itertuples(index=False):
            ad = str(getattr(r, 'adduct', '') or '')
            if ad not in COV_ADDUCTS:
                continue
            prec = float(r.precursor_mz)
            mz = np.asarray(r.ms2_mzs, np.float64); it = np.asarray(r.ms2_normalized_intensities, np.float64)
            m1, i1 = clean_peaks(mz, it, prec, 0.001, 512, 2.0)
            cm, ci = clean_peaks(m1.astype(np.float64), i1.astype(np.float64), prec, 0.001, 512, 2.0)
            qm, qp = prep_query(cm.astype(np.float64), ci.astype(np.float64))
            if len(qm) < 2:
                continue
            plan.append((qm, qp, ad, instr_token(getattr(r, 'instrument_type', '')), ce_bucket_from_row(r)))
        if plan:
            cv_plans[mid] = plan
            cv_cands[mid] = cands
            cv_truth_set[mid] = set(tr_smis)
            cv_tag[mid] = tg

    return (v396_plans, v396_cands, v396_tkey), (cv_plans, cv_cands, cv_truth_set, cv_tag)


(V396_PLANS, V396_CANDS, V396_TKEY), (CV_PLANS, CV_CANDS, CV_TRUTH, CV_TAG) = build_val_bench()
print(f'[VAL BENCH] val396 timsNP_POS={len(V396_PLANS)} mols | cv_1000 POS={len(CV_PLANS)} mols '
      f'(timsNP={sum(1 for t in CV_TAG.values() if t=="timsNP")}, F0pos={sum(1 for t in CV_TAG.values() if t=="F0pos")})', flush=True)


def collect_unique_jobs(plans, cands):
    jobs = set()
    for m, pl in plans.items():
        for _, _, ad, ins, ceb in pl:
            ces = (ceb,) if np.isfinite(ceb) else SUM_CE
            for s in cands[m]:
                cs = ice_canon(s, max_atoms=96)
                if cs is not None:
                    for ce in ces:
                        jobs.add((cs, ad, ins, float(ce)))
    return sorted(jobs)


ALL_VAL_JOBS = sorted(set(collect_unique_jobs(V396_PLANS, V396_CANDS)) | set(collect_unique_jobs(CV_PLANS, CV_CANDS)))
print(f'[VAL JOBS] Total unique (mol, adduct, instr, ce) jobs across BOTH val sets: {len(ALL_VAL_JOBS):,}', flush=True)


def evaluate_inten_model(model_inten, tag: str, vanilla_scores=None):
    """Run exact ice_runner.py entropy_sim across val396 timsNP_POS & cv_1000 POS."""
    t0 = time.time()
    jm = joint_model.JointModel(gen_net, model_inten).to(DEVICE)
    jm.eval()
    conds = defaultdict(list)
    for cs, ad, ins, ce in ALL_VAL_JOBS:
        conds[(ad, ins, ce)].append(cs)
    pred_cache = {}
    with torch.no_grad():
        for (ad, ins, ce), smis in conds.items():
            smis = sorted(smis, key=lambda x: (len(x), x))
            i = 0
            while i < len(smis):
                L = len(smis[min(i + 64, len(smis)) - 1])
                bs = 64 if L <= 60 else (32 if L <= 90 else 16)
                sub = smis[i:i + bs]; i += len(sub)
                try:
                    r = jm.predict_mol(sub, collision_eng=[ce] * len(sub), precursor_mz=[0.0] * len(sub),
                                       adduct=[ad] * len(sub), threshold=0.0, device=DEVICE, max_nodes=100,
                                       instrument=[ins] * len(sub), canonical_root_smi=True)
                    for s, sp in zip(sub, r['spec']):
                        pm, pi = post_spec(sp.float().cpu().numpy())
                        pred_cache[(s, ad, ins, ce)] = (pm.astype(np.float64), pi.astype(np.float64)) if len(pm) > 0 else None
                except Exception:
                    torch.cuda.empty_cache()
                    for s in sub:
                        try:
                            r1 = jm.predict_mol([s], collision_eng=[ce], precursor_mz=[0.0], adduct=[ad],
                                                threshold=0.0, device=DEVICE, max_nodes=100, instrument=[ins],
                                                canonical_root_smi=True)
                            pm, pi = post_spec(r1['spec'][0].float().cpu().numpy())
                            pred_cache[(s, ad, ins, ce)] = (pm.astype(np.float64), pi.astype(np.float64)) if len(pm) > 0 else None
                        except Exception:
                            pred_cache[(s, ad, ins, ce)] = None

    def _score_set(plans, cands):
        out = {}
        for m, pl in plans.items():
            d = {}
            sum_c = {}
            for s in cands[m]:
                cs = ice_canon(s, max_atoms=96)
                if cs is None:
                    continue
                sims = []
                for qm, qp, ad, ins, ceb in pl:
                    if np.isfinite(ceb):
                        pr = pred_cache.get((cs, ad, ins, float(ceb)))
                    else:
                        sk = (cs, ad, ins)
                        if sk not in sum_c:
                            pts = [pred_cache.get((cs, ad, ins, float(c0))) for c0 in SUM_CE]
                            pts = [p for p in pts if p is not None]
                            sum_c[sk] = merge_specs(pts) if len(pts) == len(SUM_CE) else None
                        pr = sum_c[sk]
                    if pr is None:
                        continue
                    pm, pp = prep_query(pr[0], pr[1])
                    sv = entropy_sim(qm, qp, pm, pp)
                    if np.isfinite(sv):
                        sims.append(sv)
                if sims:
                    d[s] = float(np.mean(sims))
            out[m] = d
        return out

    sc_v396 = _score_set(V396_PLANS, V396_CANDS)
    sc_cv = _score_set(CV_PLANS, CV_CANDS)

    def _mrr_v396(sd_map):
        rrs = []
        for m, cands in V396_CANDS.items():
            sd = sd_map.get(m, {})
            valid = [(s, sd[s]) for s in cands if s in sd]
            if len(valid) < 2:
                continue
            valid.sort(key=lambda x: -x[1])
            tk = V396_TKEY[m]
            f = 0.0
            for rk, (s, _) in enumerate(valid, 1):
                if metric_key_and_fm(s)[0] == tk:
                    f = 1.0 / rk; break
            rrs.append(f)
        return float(np.mean(rrs)) if rrs else 0.0, len(rrs)

    def _mrr_cv(sd_map):
        res = {'timsNP': [], 'F0pos': []}
        for m, cands in CV_CANDS.items():
            sd = sd_map.get(m, {})
            valid = [(s, sd[s]) for s in cands if s in sd]
            if len(valid) < 2:
                continue
            valid.sort(key=lambda x: -x[1])
            tset = CV_TRUTH[m]
            f = 0.0
            for rk, (s, _) in enumerate(valid, 1):
                if s in tset:
                    f = 1.0 / rk; break
            res[CV_TAG[m]].append(f)
        return (float(np.mean(res['timsNP'])) if res['timsNP'] else 0.0,
                float(np.mean(res['F0pos'])) if res['F0pos'] else 0.0,
                len(res['timsNP']), len(res['F0pos']))

    v_mrr, v_n = _mrr_v396(sc_v396)
    c_tnp, c_f0, n_tnp, n_f0 = _mrr_cv(sc_cv)
    msg = (f'[{tag:18s}] val396_timsNP={v_mrr:.4f} (n={v_n}) | '
           f'cv1000_timsNP={c_tnp:.4f} (n={n_tnp}) | cv1000_F0pos={c_f0:.4f} (n={n_f0}) | {time.time()-t0:.1f}s')

    bld_v, bld_tnp, bld_f0 = v_mrr, c_tnp, c_f0
    if vanilla_scores is not None:
        van_v, van_c = vanilla_scores
        best_bw = (0.5, v_mrr, c_tnp, c_f0)
        for bw in (0.25, 0.35, 0.50, 0.65):
            sc_v_b = {m: {s: bw * sc_v396.get(m, {}).get(s, 0.0) + (1.0 - bw) * van_v.get(m, {}).get(s, 0.0)
                          for s in sc_v396.get(m, {}) if s in van_v.get(m, {})} for m in V396_CANDS}
            sc_c_b = {m: {s: bw * sc_cv.get(m, {}).get(s, 0.0) + (1.0 - bw) * van_c.get(m, {}).get(s, 0.0)
                          for s in sc_cv.get(m, {}) if s in van_c.get(m, {})} for m in CV_CANDS}
            bv, _ = _mrr_v396(sc_v_b)
            btnp, bf0, _, _ = _mrr_cv(sc_c_b)
            if bw == 0.50:
                bld_v, bld_tnp, bld_f0 = bv, btnp, bf0
            if (0.5 * bv + 0.5 * btnp) > (0.5 * best_bw[1] + 0.5 * best_bw[2]):
                best_bw = (bw, bv, btnp, bf0)
        msg += (f' || 50/50: val396={bld_v:.4f} cv_timsNP={bld_tnp:.4f} cv_F0pos={bld_f0:.4f}'
                f' | BEST(w={best_bw[0]:.2f}): val396={best_bw[1]:.4f} cv_timsNP={best_bw[2]:.4f} cv_F0pos={best_bw[3]:.4f}')
    print(msg, flush=True)
    return dict(v396=v_mrr, cv_timsNP=c_tnp, cv_F0pos=c_f0, bld_v396=bld_v, bld_timsNP=bld_tnp, bld_F0pos=bld_f0,
                sc_v396=sc_v396, sc_cv=sc_cv)


# Evaluate Vanilla msg_all/inten.pt BEFORE training on a frozen copy (cached permanently on Drive!)
ema_net = copy.deepcopy(inten_net).to(DEVICE)
ema_net.eval()
for p in ema_net.parameters():
    p.requires_grad = False

VAN_CACHE_P = DRIVE_I / 'cache' / 'vanilla_val_scores_v1.pt'
if VAN_CACHE_P.is_file():
    VAN_RES = torch.load(str(VAN_CACHE_P), map_location='cpu', weights_only=False)
    print(f'[INSTANT VANILLA CACHE] val396_timsNP={VAN_RES["v396"]:.4f} | '
          f'cv1000_timsNP={VAN_RES["cv_timsNP"]:.4f} | cv1000_F0pos={VAN_RES["cv_F0pos"]:.4f}', flush=True)
else:
    VAN_RES = evaluate_inten_model(ema_net, 'Vanilla msg_all')
    torch.save(VAN_RES, str(VAN_CACHE_P))
VAN_SCORES = (VAN_RES['sc_v396'], VAN_RES['sc_cv'])


# ==============================================================================
# STEP 3: BUILD ZERO-LEAK COMPETITION timsTOF / QTOF TRAINING SET
# ==============================================================================
print('\n' + '=' * 80)
print(f'STEP 3: BUILD {MODE.upper()} timsTOF/QTOF + Enveda-180 POS DATASET')
print('=' * 80, flush=True)

DATA_CACHE = DRIVE_I / 'cache' / f'ice_{TAG_PREFIX}_pos_{MODE}_v1.pt'
if DATA_CACHE.is_file():
    TRAIN_RECS = torch.load(str(DATA_CACHE), map_location='cpu', weights_only=False)
    print(f'[INSTANT CACHE LOAD] {len(TRAIN_RECS):,} spectra from {DATA_CACHE}', flush=True)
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

    drop_iks = set()
    if MODE == 'cv_zeroleak':
        f_df = pd.read_parquet(next(FOLDS_DIR.rglob('structures.parquet')))
        ik_to_grp = dict(zip(f_df['inchikey14'].astype(str), f_df['identity_group'].astype(str))) if 'identity_group' in f_df.columns else {}
        val_iks = set(val_meta['val_iks']) | set(V396_TKEY.values()) | {metric_key_and_fm(v['smiles'])[0] for v in VAL_TRUTH.values()}
        val_grps = set(val_meta['val_groups'])
        drop_iks = val_iks | {ik for ik, g in ik_to_grp.items() if g in val_grps}
        print(f'[ZERO-LEAK MASK] Excluding {len(drop_iks):,} InChIKey14s (cv_1000 + tautomer groups + enveda-np-examples + val396)', flush=True)

    t0 = time.time()
    pf = pq.ParquetFile(TRAIN_PQ)
    avail = set(pf.schema_arrow.names)
    cols = [c for c in ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'instrument_type',
                        'precursor_mz', 'precursor_error_ppm', 'collision_energy_ev',
                        'collision_energy_orig', 'collision_energy_units',
                        'ms2_mzs', 'ms2_normalized_intensities'] if c in avail]
    qtof_rows, orbi_rows = [], []
    ik_cnt = defaultdict(int)
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        ppm_ok = df['precursor_error_ppm'].isna() | (df['precursor_error_ppm'].abs() <= 10.0)
        mask = df['adduct'].astype(str).isin(COV_ADDUCTS) & ppm_ok & df['normalized_smiles'].notna()
        if MODE == 'cv_zeroleak':
            mask &= (df['ingest_lib'].astype(str) != 'enveda-np-examples') & (~df['inchikey14'].astype(str).isin(drop_iks))
        df = df[mask]
        for r in df.itertuples(index=False):
            ik = str(r.inchikey14)
            is_real_tims = ('timstof' in str(r.instrument_type or '').lower()) or (str(r.ingest_lib) == 'enveda-180')
            if PURE_TIMS and not is_real_tims:
                continue
            if ik_cnt[ik] >= (12 if PURE_TIMS else 6):
                continue
            csmi = ice_canon(str(r.normalized_smiles), max_atoms=64)
            if csmi is None:
                continue
            ins = instr_token(r.instrument_type)
            if not PURE_TIMS and ins == 'Orbitrap' and len(orbi_rows) >= 25000:
                continue
            ceb = ce_bucket_from_row(r)
            if not np.isfinite(ceb):
                ceb = 35.0
            prec = float(r.precursor_mz)
            if not np.isfinite(prec) or prec <= 30.0 or prec > 1500.0:
                continue
            mz = np.asarray(r.ms2_mzs, np.float64); it = np.asarray(r.ms2_normalized_intensities, np.float64)
            cm, ci = clean_peaks(mz, it, prec, 0.002, 128, 2.0)
            if len(cm) < 3:
                continue
            ik_cnt[ik] += 1
            wt = 1.0
            if str(r.ingest_lib) == 'enveda-180':
                wt = 3.0
            elif 'timstof' in str(r.instrument_type or '').lower():
                wt = 3.0
            elif ins == 'QTOF':
                wt = 1.5
            rec = (csmi, str(r.adduct), ins, float(ceb), cm.astype(np.float32), ci.astype(np.float32), float(wt), ik)
            if ins == 'QTOF':
                qtof_rows.append(rec)
            else:
                orbi_rows.append(rec)

    # Also pull clean extra Enveda-180 timsTOF spectra if available (strictly zero-leak filtered!)
    n_e180_ext = 0
    try:
        e180_dir = dl_ds('aryanawasthiteykik/casmi26-e180-not-in-train', 'e180_not_in_train')
        for pq_f in sorted(e180_dir.rglob('*.parquet')):
            edf = pd.read_parquet(pq_f)
            scol = 'normalized_smiles' if 'normalized_smiles' in edf.columns else ('smiles' if 'smiles' in edf.columns else None)
            if scol is None or 'ms2_mzs' not in edf.columns:
                continue
            for r in edf.itertuples(index=False):
                ad = str(getattr(r, 'adduct', '') or '')
                if ad not in COV_ADDUCTS:
                    continue
                smi_raw = str(getattr(r, scol, '') or '')
                ik = str(getattr(r, 'inchikey14', '') or '') or metric_key_and_fm(smi_raw)[0]
                if MODE == 'cv_zeroleak' and (not ik or ik in drop_iks):
                    continue
                csmi = ice_canon(smi_raw, max_atoms=64)
                if csmi is None:
                    continue
                prec = float(getattr(r, 'precursor_mz', 0.0) or 0.0)
                if not np.isfinite(prec) or prec <= 30.0 or prec > 1500.0:
                    continue
                mz = np.asarray(r.ms2_mzs, np.float64)
                it = np.asarray(getattr(r, 'ms2_normalized_intensities', getattr(r, 'ms2_intensities', [])), np.float64)
                cm, ci = clean_peaks(mz, it, prec, 0.002, 128, 2.0)
                if len(cm) < 3:
                    continue
                ceb = ce_bucket_from_row(r)
                if not np.isfinite(ceb):
                    ceb = 35.0
                qtof_rows.append((csmi, ad, 'QTOF', float(ceb), cm.astype(np.float32), ci.astype(np.float32), 3.0, ik))
                n_e180_ext += 1
    except Exception as e:
        print(f'[NOTE] Extra e180-not-in-train skipped: {e}', flush=True)

    print(f'[SCAN DONE {time.time()-t0:.1f}s] QTOF/timsTOF={len(qtof_rows):,} (incl. e180_ext={n_e180_ext:,}) | Orbitrap={len(orbi_rows):,}', flush=True)
    rng = np.random.default_rng(SEED)
    if PURE_TIMS:
        # Use 100% pure Bruker timsTOF + Enveda-180 + e180-not-in-train (zero generic QTOF/Orbitrap dilution!)
        if len(qtof_rows) > TARGET_N_SPECS:
            qw = np.array([r[6] for r in qtof_rows], np.float64); qw /= qw.sum()
            q_idx = rng.choice(len(qtof_rows), size=TARGET_N_SPECS, replace=False, p=qw)
            TRAIN_RECS = [qtof_rows[i] for i in q_idx]
        else:
            TRAIN_RECS = list(qtof_rows)
        n_q_target, n_o_target = len(TRAIN_RECS), 0
    else:
        n_q_target = min(len(qtof_rows), int(TARGET_N_SPECS * 0.85))
        n_o_target = min(len(orbi_rows), TARGET_N_SPECS - n_q_target)
        qw = np.array([r[6] for r in qtof_rows], np.float64); qw /= qw.sum()
        q_idx = rng.choice(len(qtof_rows), size=n_q_target, replace=False, p=qw)
        o_idx = rng.choice(len(orbi_rows), size=n_o_target, replace=False) if n_o_target > 0 else []
        TRAIN_RECS = [qtof_rows[i] for i in q_idx] + [orbi_rows[i] for i in o_idx]
    rng.shuffle(TRAIN_RECS)
    torch.save(TRAIN_RECS, str(DATA_CACHE))
    del qtof_rows, orbi_rows
    gc.collect()
    print(f'[SAVED] {len(TRAIN_RECS):,} train spectra ({n_q_target:,} QTOF/timsTOF + {n_o_target:,} Orbitrap) -> {DATA_CACHE}', flush=True)


# ==============================================================================
# STEP 4: FINE-TUNE `inten.pt` (EMA + L2-SP + PER-EPOCH CHECKPOINTING)
# ==============================================================================
print('\n' + '=' * 80)
print(f'STEP 4: FINE-TUNE ICEBERG inten.pt ({EPOCHS} ep | LR={LR} | L2_SP={L2_SP_LAMBDA} | BS={BATCH_SIZE}x{GRAD_ACCUM})')
print('=' * 80, flush=True)

THETA0 = {k: v.to(DEVICE).detach() for k, v in ORIG_INTEN_SD.items()}
assert sum(1 for p in inten_net.parameters() if p.requires_grad) > 0, 'inten_net params were unexpectedly frozen!'


def update_ema():
    with torch.no_grad():
        for p_e, p_m in zip(ema_net.parameters(), inten_net.parameters()):
            p_e.data.mul_(EMA_DECAY).add_(p_m.data, alpha=1.0 - EMA_DECAY)


CKPT_DIR = DRIVE_I / 'ckpts'
RESUME_P = CKPT_DIR / f'resume_{TAG_PREFIX}_inten_{MODE}.pt'
BEST_P = CKPT_DIR / f'best_{TAG_PREFIX}_inten_{MODE}.pt'
HIST_P = DRIVE_I / 'cv' / f'history_{TAG_PREFIX}_{MODE}.json'

# Pre-build total steps for cosine scheduler
steps_per_ep = max(1, (len(TRAIN_RECS) // (BATCH_SIZE * GRAD_ACCUM)))
total_opt_steps = steps_per_ep * EPOCHS
warmup_steps = max(10, int(0.10 * total_opt_steps))

opt = torch.optim.AdamW([p for p in inten_net.parameters() if p.requires_grad], lr=LR, weight_decay=1e-4)


def lr_lambda(step):
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
start_ep = 1
best_sel = 0.5 * VAN_RES['v396'] + 0.5 * VAN_RES['cv_timsNP']
best_bld = best_sel
history = [{'epoch': 0, 'tag': 'vanilla_msg_all',
            'val396': VAN_RES['v396'], 'cv_timsNP': VAN_RES['cv_timsNP'], 'cv_F0pos': VAN_RES['cv_F0pos']}]

if RESUME_P.is_file():
    rc = torch.load(str(RESUME_P), map_location='cpu', weights_only=False)
    inten_net.load_state_dict(rc['model_sd'], strict=True)
    ema_net.load_state_dict(rc['ema_sd'], strict=True)
    opt.load_state_dict(rc['opt_sd'])
    sched.load_state_dict(rc['sched_sd'])
    start_ep = int(rc['epoch']) + 1
    best_sel = float(rc['best_sel'])
    history = rc.get('history', history)
    print(f'[AUTO-RESUMED] From epoch {rc["epoch"]} | best_sel={best_sel:.4f}', flush=True)

for ep in range(start_ep, EPOCHS + 1):
    t_ep = time.time()
    inten_net.train()
    # Group shuffled records by (adduct, instr) for fast batched gen.pt DAG generation!
    rng_ep = np.random.default_rng(SEED + ep * 1009)
    perm = rng_ep.permutation(len(TRAIN_RECS))
    buckets = defaultdict(list)
    for idx in perm:
        r = TRAIN_RECS[int(idx)]
        buckets[(r[1], r[2])].append(r)

    batches = []
    for key, lst in buckets.items():
        for i0 in range(0, len(lst), BATCH_SIZE):
            ch = lst[i0:i0 + BATCH_SIZE]
            if len(ch) >= 4:
                batches.append(ch)
    rng_ep.shuffle(batches)

    opt.zero_grad(set_to_none=True)
    tot_loss = tot_ent = tot_cos = 0.0
    n_ok = n_skip = 0

    for bi, ch in enumerate(batches, 1):
        smis = [r[0] for r in ch]
        adds = [r[1] for r in ch]
        inss = [r[2] for r in ch]
        ces = [r[3] for r in ch]
        precs = [0.0] * len(ch)
        obs_mzs = [r[4] - (ELECTRON_MASS_DA if rng_ep.random() < 0.5 else 0.0) for r in ch]
        obs_its = [r[5] for r in ch]

        try:
            inp = run_frozen_gen_and_build_inten_inputs(smis, adds, inss, ces, precs)
            out = inten_net.forward(**inp)
            loss_spec, s_ent, s_cos = differentiable_spec_loss(inp['masses'], out['output'], inp['num_frags'], obs_mzs, obs_its)
            if loss_spec is None or not torch.isfinite(loss_spec):
                n_skip += 1
                continue
            # L2-SP anchor regularization against pretrained msg_all inten.pt
            l2_sp = sum(((p - THETA0[nm]).pow(2).mean() for nm, p in inten_net.named_parameters() if p.requires_grad and nm in THETA0))
            loss = (loss_spec + L2_SP_LAMBDA * l2_sp) / GRAD_ACCUM
            loss.backward()
            tot_loss += float(loss_spec.detach().item())
            tot_ent += s_ent
            tot_cos += s_cos
            n_ok += 1
        except Exception:
            torch.cuda.empty_cache()
            n_skip += 1
            continue

        if (n_ok % GRAD_ACCUM == 0) or (bi == len(batches)):
            torch.nn.utils.clip_grad_norm_(inten_net.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            update_ema()

        if bi % 200 == 0 or bi == len(batches):
            print(f'  [Ep {ep}/{EPOCHS} | {bi:4d}/{len(batches)}] '
                  f'loss={tot_loss/max(n_ok,1):.4f} ent={tot_ent/max(n_ok,1):.4f} cos={tot_cos/max(n_ok,1):.4f} '
                  f'lr={sched.get_last_lr()[0]:.2e} skip={n_skip} ({time.time()-t_ep:.0f}s)', flush=True)

    # Zero-Leak Validation on EMA model (SOLO + 50/50 Blend with Vanilla msg_all!)
    val_r = evaluate_inten_model(ema_net, f'Ep{ep}_EMA', vanilla_scores=VAN_SCORES)
    sel = 0.5 * val_r['v396'] + 0.5 * val_r['cv_timsNP']
    bld_sel = 0.5 * val_r['bld_v396'] + 0.5 * val_r['bld_timsNP']
    rec_h = dict(
        epoch=ep, train_loss=round(tot_loss / max(n_ok, 1), 4),
        train_ent=round(tot_ent / max(n_ok, 1), 4), train_cos=round(tot_cos / max(n_ok, 1), 4),
        val396=round(val_r['v396'], 4), cv_timsNP=round(val_r['cv_timsNP'], 4), cv_F0pos=round(val_r['cv_F0pos'], 4),
        bld_val396=round(val_r['bld_v396'], 4), bld_timsNP=round(val_r['bld_timsNP'], 4), bld_F0pos=round(val_r['bld_F0pos'], 4),
        sel=round(sel, 4), bld_sel=round(bld_sel, 4), seconds=round(time.time() - t_ep, 1),
    )
    history.append(rec_h)
    HIST_P.write_text(json.dumps(history, indent=2), encoding='utf-8')

    if sel > best_sel or bld_sel > best_bld or (MODE == 'full_refit' and ep == EPOCHS):
        if sel > best_sel:
            best_sel = sel
        if bld_sel > best_bld:
            best_bld = bld_sel
        # Save EXACT drop-in `ahmedberatozer/casmi26-iceberg/ckpt/inten.pt` format!
        clean_sd = {k: v.detach().cpu() for k, v in ema_net.state_dict().items()}
        torch.save({'hyper_parameters': ORIG_INTEN_HP, 'state_dict': clean_sd}, str(BEST_P))
        print(f'  >>> [NEW BEST SAVED] solo_sel={sel:.4f} (best={best_sel:.4f}) | bld_sel={bld_sel:.4f} (best={best_bld:.4f}) -> {BEST_P}', flush=True)

    # Save resume checkpoint every epoch (safe against Colab disconnect!)
    torch.save({
        'epoch': ep, 'best_sel': best_sel, 'history': history,
        'model_sd': {k: v.detach().cpu() for k, v in inten_net.state_dict().items()},
        'ema_sd': {k: v.detach().cpu() for k, v in ema_net.state_dict().items()},
        'opt_sd': opt.state_dict(), 'sched_sd': sched.state_dict(),
    }, str(RESUME_P))

# Final Strict Reload Parity Check (100% Drop-In Guarantee for ice_runner.py!)
print('\n' + '=' * 80)
print('FINAL SUMMARY & STRICT DROP-IN RELOAD CHECK')
print('=' * 80, flush=True)
print(f'Vanilla msg_all : val396_timsNP={VAN_RES["v396"]:.4f} | cv1000_timsNP={VAN_RES["cv_timsNP"]:.4f} | cv1000_F0pos={VAN_RES["cv_F0pos"]:.4f}')
if BEST_P.is_file():
    ck_verify = torch.load(str(BEST_P), map_location='cpu', weights_only=True)
    m_verify = inten_model.IntenGNN(**ck_verify['hyper_parameters']).to(DEVICE)
    m_verify.load_state_dict(ck_verify['state_dict'], strict=True)
    m_verify.eval()
    print(f'[STRICT RELOAD OK] {BEST_P} ({BEST_P.stat().st_size/1e6:.2f} MB, weights_only=True, strict=True)!')
    evaluate_inten_model(m_verify, 'BEST_RELOAD', vanilla_scores=VAN_SCORES)
else:
    print('[NOTE] No epoch beat vanilla msg_all — check history JSON before deploying!')
print(f'[COLAB 09 COMPLETE in {(time.time()-T_START)/60:.1f} min!]', flush=True)
