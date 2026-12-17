# ==============================================================================
# CASMI 2026 — OFFLINE GOLD LAB v3: NEON17 8-ARCH + OUR 8-MOD = 16-ARCH SUPER-META
#
# Runs in ~3 minutes on Colab L4/T4 (100% zero-leak val396 timsNP):
#   1. Downloads CC0 `cosmorin/casmi26-neon-3neural-scorers` (8 self-trained archs)
#      + 3 tiny files (`fp_bits.npy`, `chem.py`, `fpnet6.py`) from v4g assets.
#   2. Scores ALL 8 orthogonal Neon17 models on val396 via exact `neon17_e160_12arch_fdb_fusion.py`
#      and caches `neon17_8arch_val396_v1.pt` to Drive.
#   3. Audits standalone MRR + orthogonality + zero-leak status on timsNP / timsPOS / timsNEG / Fold0.
#   4. Strict 5-Fold OOF Stage-2 Prior-Free Meta-Ranker sweep vs `stage2_meta_pl_v1.pt` (0.88835):
#      - 9-Block (43d): Our 8 + NEON17_FUSED
#      - 10-Block (47d): Our 8 + NEON17_SPEC + NEON17_GRAPH_XATTN
#      - 16-Model (71d): All 8 ours + all 8 Neon17 individual
#      - Cascade: 8-Model Meta-Ranker + Neon17 KEEP1 Ranks 2-25
#   5. Auto-exports winning `stage2_meta_pl_v2_neon17.pt` to `rohanalexbimal/casmi26-dreams-v2` (v3)!
# ==============================================================================
from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

T0 = time.time()
PUSH_META = os.environ.get('PUSH_META', '1') == '1'

if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
DRIVE_V2 = Path('/content/drive/MyDrive/casmi26_dreams_v2')
LOCAL = Path('/content/gold_lab_v3')
LOCAL.mkdir(parents=True, exist_ok=True)

k_src = DRIVE_A / 'kaggle.json'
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rdmd
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'[SETUP] Device={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"})', flush=True)

VAL_DIR = LOCAL / 'val396_cache'
if not (VAL_DIR / 'val_truth.json').is_file():
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                    '-d', 'rohanalexbimal/casmi26-offline-val396-cache-v1', '-p', str(VAL_DIR), '--unzip'], check=True)
if str(VAL_DIR) not in sys.path:
    sys.path.insert(0, str(VAL_DIR))

VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))
GL_OUT = json.loads((VAL_DIR / 'gl_out.json').read_text(encoding='utf-8'))
ALL_MIDS = sorted(VAL_TRUTH.keys())
BASE_TOP25 = {m: E004['prefusion'].get(m, [])[:25] for m in ALL_MIDS}

_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(64); _TAUT.SetMaxTransforms(64)
_KC = {}


def ik_fm(smi):
    if smi in _KC: return _KC[smi]
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    if m is None: _KC[smi] = ('', ''); return ('', '')
    fm = rdmd.CalcMolFormula(m)
    try: mt = _TAUT.Canonicalize(m)
    except Exception: mt = m
    Chem.RemoveStereochemistry(mt)
    k = Chem.MolToInchiKey(mt)[:14]
    _KC[smi] = (k, fm)
    return (k, fm)


TKEY = {m: ik_fm(VAL_TRUTH[m]['smiles'])[0] for m in ALL_MIDS}
TOP25_KEYS = {m: [ik_fm(s)[0] for s in BASE_TOP25[m]] for m in ALL_MIDS}
TOP25_FMS = {m: [ik_fm(s)[1] or f'__U{i}' for i, s in enumerate(BASE_TOP25[m])] for m in ALL_MIDS}
SLICES = {
    'ALL': ALL_MIDS,
    'timsNP': [m for m in ALL_MIDS if VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')],
    'timsPOS': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and VAL_TRUTH[m].get('has_pos')],
    'timsNEG': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and not VAL_TRUTH[m].get('has_pos')],
    'Fold0': [m for m in ALL_MIDS if not (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_'))],
}
print(f'[SLICES] timsNP={len(SLICES["timsNP"])} (POS={len(SLICES["timsPOS"])}, NEG={len(SLICES["timsNEG"])}) | Fold0={len(SLICES["Fold0"])}', flush=True)

# Load all 8 existing zero-leak val396 score caches
JN = torch.load(str(DRIVE_V / 'jnliang_val396_scores_ZEROLK_v2.pt'), map_location='cpu', weights_only=False)
V10, V9, CP, V11 = JN['v10'], JN['v9'], JN['cp'], JN['v11']
ICE_PK = torch.load(str(DRIVE_V / 'timstof_iceberg_val396_v1.pt'), map_location='cpu', weights_only=False)
DM1 = torch.load(str(DRIVE_V / 'dreams_2fold_phase2_v1.pt'), map_location='cpu', weights_only=False)['dm2_cos']
_dm2_raw = torch.load(str(DRIVE_V / 'dreams_v2_balnp_val396_v1.pt'), map_location='cpu', weights_only=False)
DM2 = _dm2_raw['scores'] if isinstance(_dm2_raw, dict) and 'scores' in _dm2_raw else _dm2_raw

ICE_3H = {}
for m in ALL_MIDS:
    d0, d1, d2 = ICE_PK['msg_all'].get(m, {}), ICE_PK['tims_cv'].get(m, {}), ICE_PK['pure_cv'].get(m, {})
    smis = set(d0) | set(d1) | set(d2)
    if not smis: continue
    dm = {}
    for s in smis:
        num = den = 0.0
        if s in d0: num += 0.50 * d0[s]; den += 0.50
        if s in d1: num += 0.25 * d1[s]; den += 0.25
        if s in d2: num += 0.25 * d2[s]; den += 0.25
        if den > 0: dm[s] = num / den
    if dm: ICE_3H[m] = dm

# ==============================================================================
# STEP 1: SCORE ALL 8 ORTHOGONAL NEON17 ARCHITECTURES ON val396 (OR LOAD CACHE)
# ==============================================================================
NEON_CACHE = DRIVE_V / 'neon17_8arch_val396_v1.pt'
NEON_NAMES = [
    'em_fpformer', 'specconv', 'cross_attn', 'isoset_crossattn',
    'molgraph_2d', 'atompeak_bridge', 'fragdiff_emformer', 'fragdiff_bridge',
]
NEON_WEIGHTS = {
    'em_fpformer': 0.19, 'specconv': 0.15, 'cross_attn': 0.10, 'isoset_crossattn': 0.07,
    'molgraph_2d': 0.07, 'atompeak_bridge': 0.11, 'fragdiff_emformer': 0.21, 'fragdiff_bridge': 0.10,
}

if NEON_CACHE.is_file():
    NEON_PK = torch.load(NEON_CACHE, map_location='cpu', weights_only=False)
    print(f'[CACHED] Loaded {NEON_CACHE.name} (models={list(NEON_PK["models"].keys())})', flush=True)
else:
    t1 = time.time()
    NEON_DIR = LOCAL / 'neon_models'
    if not (NEON_DIR / 'neon17_e160_12arch_fdb_fusion.py').is_file():
        NEON_DIR.mkdir(parents=True, exist_ok=True)
        print('[DOWNLOAD] Downloading cosmorin/casmi26-neon-3neural-scorers (~1.2 GB)...', flush=True)
        subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                        '-d', 'cosmorin/casmi26-neon-3neural-scorers', '-p', str(NEON_DIR), '--unzip'], check=True)

    # Download ONLY the 3 tiny support files (~60 KB) from v4g assets!
    V4G_DIR = LOCAL / 'v4g_mini'
    CASMI_PKG = V4G_DIR / 'code' / 'casmi'
    CASMI_PKG.mkdir(parents=True, exist_ok=True)
    (CASMI_PKG / '__init__.py').write_text('', encoding='utf-8')
    V2_DIR = V4G_DIR / 'v2_pool'
    V2_DIR.mkdir(parents=True, exist_ok=True)

    for remote_f, dst_f in [
        ('casmi26-v2-pool/fp_bits.npy', V2_DIR / 'fp_bits.npy'),
        ('casmi26-v3-models/code/casmi/chem.py', CASMI_PKG / 'chem.py'),
        ('casmi26-v4b-models/code/casmi/fpnet6.py', CASMI_PKG / 'fpnet6.py'),
    ]:
        if not dst_f.is_file():
            tmp_dl = LOCAL / 'tmp_dl'
            if tmp_dl.exists(): shutil.rmtree(tmp_dl)
            tmp_dl.mkdir(parents=True)
            subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                            'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets',
                            '-f', remote_f, '-p', str(tmp_dl), '--force'], check=True)
            hits = [p for p in tmp_dl.rglob('*') if p.is_file()]
            assert hits, f'Download failed for {remote_f}'
            if hits[0].suffix == '.zip':
                shutil.unpack_archive(str(hits[0]), str(tmp_dl))
                hits = [p for p in tmp_dl.rglob(dst_f.name) if p.is_file()]
            shutil.copy2(hits[0], dst_f)

    # Build val396 submission.csv from BASE_TOP25 and inject 4-line score capture hook into local copy!
    WORK_N = LOCAL / 'neon_work'
    WORK_N.mkdir(parents=True, exist_ok=True)
    sub_p = WORK_N / 'submission.csv'
    pd.DataFrame([{'molecule_id': m, 'smiles': ';'.join(BASE_TOP25[m])} for m in ALL_MIDS]).to_csv(sub_p, index=False)

    src_py = (NEON_DIR / 'neon17_e160_12arch_fdb_fusion.py').read_text(encoding='utf-8')
    anchor = '    audit["all_eight_self_ok"] = (len(used_weights) == 8)'
    assert anchor in src_py, 'Anchor not found in neon17_e160_12arch_fdb_fusion.py!'
    hook = (
        anchor + '\n'
        '    audit["_raw_model_scores"] = {\n'
        '        nm: {mid: {s: float(v) for s, v in zip(all_cands_by_mid[mid][:25], arr)} for mid, arr in sc_d.items()}\n'
        '        for nm, sc_d in model_scores.items()\n'
        '    }\n'
    )
    hooked_py = WORK_N / 'neon17_hooked.py'
    hooked_py.write_text(src_py.replace(anchor, hook, 1), encoding='utf-8')

    spec = importlib.util.spec_from_file_location('neon17_hooked', str(hooked_py))
    n17 = importlib.util.module_from_spec(spec)
    sys.modules['neon17_hooked'] = n17
    spec.loader.exec_module(n17)

    aud = n17.run_neon17_e160_12arch_fdb_fusion(
        work_dir=WORK_N,
        sub_path=sub_p,
        jn4_cache={'v10': V10, 'v9': V9, 'cp': CP, 'v11': V11},
        test_parquet=VAL_DIR / 'val_test.parquet',
        assets_root=NEON_DIR,
        lib_shield_tau=999.0,
        lib_shield_override={},
        models_dir_override=NEON_DIR,
        fp_bits_override=V2_DIR / 'fp_bits.npy',
        v2_pool_override=V2_DIR,
        casmi_code_override=V4G_DIR / 'code',
        device=DEVICE,
    )
    raw_scores = aud.pop('_raw_model_scores', {})
    print(f'[NEON17 AUDIT] all_eight={aud.get("all_eight_self_ok")} | seconds={aud.get("seconds")} | timings={aud.get("model_seconds")}', flush=True)
    assert len(raw_scores) == 8, f'Expected 8 Neon17 models, got {list(raw_scores.keys())}'
    NEON_PK = {'models': raw_scores, 'audit': aud}
    torch.save(NEON_PK, NEON_CACHE)
    print(f'[SAVED] {NEON_CACHE} in {time.time() - t1:.1f}s', flush=True)
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

NEON_MODS = NEON_PK['models']

# Build fused Neon17 signals (all8, spec4, graph4)
def _z_dict(L, d):
    arr = np.array([float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in L], dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() < 2 or np.std(arr[ok]) < 1e-9: return {s: np.nan for s in L}
    mu, sd = float(np.mean(arr[ok])), float(np.std(arr[ok]))
    return {s: ((float(v) - mu) / sd if o else np.nan) for s, v, o in zip(L, arr, ok)}


def _blend_models(names_w):
    out = {}
    for m in ALL_MIDS:
        L = BASE_TOP25[m]
        zs = [(_z_dict(L, NEON_MODS[nm].get(m, {})), w) for nm, w in names_w if nm in NEON_MODS]
        dm = {}
        for s in L:
            num, den = 0.0, 0.0
            for z, w in zs:
                v = z.get(s, np.nan)
                if math.isfinite(v):
                    num += w * v; den += w
            if den > 0.0:
                dm[s] = num / den
        if dm: out[m] = dm
    return out


NEON_ALL8 = _blend_models([(nm, NEON_WEIGHTS[nm]) for nm in NEON_NAMES])
NEON_SPEC4 = _blend_models([('em_fpformer', 0.29), ('specconv', 0.23), ('fragdiff_emformer', 0.32), ('fragdiff_bridge', 0.16)])
NEON_GRAPH4 = _blend_models([('cross_attn', 0.29), ('isoset_crossattn', 0.20), ('molgraph_2d', 0.20), ('atompeak_bridge', 0.31)])

# ==============================================================================
# STEP 2: STANDALONE MRR & ORTHOGONALITY AUDIT ON timsNP vs Fold0
# ==============================================================================
print('\n' + '=' * 80)
print('STEP 2: STANDALONE MRR + LEAKAGE/ORTHOGONALITY AUDIT (val396)')
print('=' * 80, flush=True)


def solo_mrr(sc_dict, mids):
    vals = []
    for m in mids:
        L = BASE_TOP25[m]; d = sc_dict.get(m, {})
        if not d: vals.append(0.0); continue
        ord_L = sorted(L, key=lambda s: float(d.get(s, -1e9)), reverse=True)
        tk = TKEY[m]; rr = 0.0
        for idx, s in enumerate(ord_L[:25], 1):
            if ik_fm(s)[0] == tk: rr = 1.0 / idx; break
        vals.append(rr)
    return float(np.mean(vals))


for lbl, d in [
    ('OUR 4H-ICEBERG (POS)', ICE_3H),
    ('OUR V10-FwdFrag', V10),
    ('OUR DreaMS v2 BalNP', DM2),
    ('NEON17 FUSED (8-arch)', NEON_ALL8),
    ('  - em_fpformer', NEON_MODS['em_fpformer']),
    ('  - specconv', NEON_MODS['specconv']),
    ('  - cross_attn v3', NEON_MODS['cross_attn']),
    ('  - isoset_crossattn v2', NEON_MODS['isoset_crossattn']),
    ('  - molgraph_2d v2', NEON_MODS['molgraph_2d']),
    ('  - atompeak_bridge v1', NEON_MODS['atompeak_bridge']),
    ('  - fragdiff_emformer v2', NEON_MODS['fragdiff_emformer']),
    ('  - fragdiff_bridge v1', NEON_MODS['fragdiff_bridge']),
]:
    print(f'  {lbl:26s} | timsNP={solo_mrr(d, SLICES["timsNP"]):.4f} | '
          f'timsPOS={solo_mrr(d, SLICES["timsPOS"]):.4f} | timsNEG={solo_mrr(d, SLICES["timsNEG"]):.4f} | '
          f'Fold0={solo_mrr(d, SLICES["Fold0"]):.4f}', flush=True)

# Correlation of NEON_ALL8 vs our models on timsNP
def corr_pair(d1, d2, mids):
    xs, ys = [], []
    for m in mids:
        L = BASE_TOP25[m]; z1, z2 = _z_dict(L, d1.get(m, {})), _z_dict(L, d2.get(m, {}))
        for s in L:
            v1, v2 = z1.get(s, np.nan), z2.get(s, np.nan)
            if math.isfinite(v1) and math.isfinite(v2): xs.append(v1); ys.append(v2)
    return float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 10 else 0.0

print('\n  [ORTHOGONALITY on timsNP] Corr(NEON17_8arch, ...): '
      f'ICE={corr_pair(NEON_ALL8, ICE_3H, SLICES["timsNP"]):.3f} | '
      f'GL={corr_pair(NEON_ALL8, GL_OUT, SLICES["timsNP"]):.3f} | '
      f'V10={corr_pair(NEON_ALL8, V10, SLICES["timsNP"]):.3f} | '
      f'DM1={corr_pair(NEON_ALL8, DM1, SLICES["timsNP"]):.3f} | '
      f'DM2={corr_pair(NEON_ALL8, DM2, SLICES["timsNP"]):.3f}', flush=True)

# ==============================================================================
# STEP 3: STRICT 5-FOLD OOF STAGE-2 META-RANKER SWEEP (8-MOD vs 9/10/16-MOD!)
# ==============================================================================
RNG = np.random.default_rng(20261210)


def eval_lists(lists_by_mid):
    rr, r1 = {}, {}
    for m in ALL_MIDS:
        tk = TKEY[m]; f = 0.0
        for idx, s in enumerate(lists_by_mid.get(m, BASE_TOP25[m])[:25], 1):
            if ik_fm(s)[0] == tk: f = 1.0 / idx; break
        rr[m] = f; r1[m] = 1 if f == 1.0 else 0
    return rr, r1


def report_vs(lbl, lists_by_mid, ref_rr, ref_r1, slices=('timsNP', 'timsPOS', 'timsNEG')):
    rr, r1 = eval_lists(lists_by_mid)
    parts = []
    for sn in slices:
        mids = SLICES[sn]
        a = np.array([rr[m] for m in mids]); b = np.array([ref_rr[m] for m in mids]); d = a - b
        r1w = sum(1 for m in mids if r1[m] > ref_r1[m]); r1l = sum(1 for m in mids if r1[m] < ref_r1[m])
        w = int((d > 1e-12).sum()); l = int((d < -1e-12).sum())
        idx = RNG.integers(0, len(d), size=(2000, len(d)))
        p_gt0 = float((d[idx].mean(axis=1) > 0).mean())
        parts.append(f'{sn}={a.mean():.5f}({d.mean():+.5f},P={p_gt0:.2f},{w}W/{l}L,R1:{r1w}W/{r1l}L)')
    print(f'  {lbl:42s} | ' + ' | '.join(parts), flush=True)
    return float(np.mean([rr[m] for m in SLICES['timsNP']])), rr, r1


def build_meta_features(m, model_dicts):
    L = BASE_TOP25[m]; fms = TOP25_FMS[m]; N = len(L); n_mod = len(model_dicts)
    rk = np.arange(N, dtype=np.float32)
    feats = [
        -np.log1p(rk), 1.0 / (rk + 1.0), (rk == 0).astype(np.float32),
        np.array([1.0 if fms[i] == fms[0] else 0.0 for i in range(N)], dtype=np.float32),
    ]
    z_mat = np.zeros((N, n_mod), dtype=np.float32)
    ok_mat = np.zeros((N, n_mod), dtype=np.float32)
    for mi, d_all in enumerate(model_dicts):
        d = d_all.get(m, {})
        raw = np.array([float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in L], dtype=np.float64)
        ok = np.isfinite(raw); ok_mat[:, mi] = ok.astype(np.float32)
        zg = np.zeros(N, dtype=np.float32)
        if ok.sum() >= 2 and np.std(raw[ok]) > 1e-8:
            zg[ok] = ((raw[ok] - np.mean(raw[ok])) / np.std(raw[ok])).astype(np.float32)
        z_mat[:, mi] = zg
        zf = np.zeros(N, dtype=np.float32)
        for fm in set(fms):
            ix = [i for i in range(N) if fms[i] == fm and ok[i]]
            if len(ix) >= 2 and np.std(raw[ix]) > 1e-8:
                zf[ix] = ((raw[ix] - np.mean(raw[ix])) / np.std(raw[ix])).astype(np.float32)
        gap = np.zeros(N, dtype=np.float32)
        if ok.sum() >= 2: gap[ok] = zg[ok] - float(np.max(zg[ok]))
        feats.extend([zg, zf, gap, ok.astype(np.float32)])
    n_beat = np.zeros(N, dtype=np.float32); min_dz = np.zeros(N, dtype=np.float32); mean_dz = np.zeros(N, dtype=np.float32)
    for i in range(N):
        dzs = [float(z_mat[i, j] - z_mat[0, j]) for j in range(n_mod) if ok_mat[i, j] > 0.5 and ok_mat[0, j] > 0.5]
        if dzs:
            n_beat[i] = sum(1 for x in dzs if x > 0.0) / len(dzs)
            min_dz[i] = float(min(dzs)); mean_dz[i] = float(np.mean(dzs))
    feats.extend([n_beat, min_dz, mean_dz])
    return np.stack(feats, axis=1).astype(np.float32)


TIMS_MIDS = list(SLICES['timsNP'])
Y_M = {m: next((i for i, k in enumerate(TOP25_KEYS[m]) if k == TKEY[m]), -1) for m in ALL_MIDS}
rng_f = np.random.default_rng(20261210)
shuf = list(TIMS_MIDS); rng_f.shuffle(shuf)
FOLDS = [shuf[k::5] for k in range(5)]


def run_cv_meta(model_dicts, wd_lin=0.20, wd_mlp=0.15, hid=32):
    X_M = {m: build_meta_features(m, model_dicts) for m in ALL_MIDS}
    f_dim = next(iter(X_M.values())).shape[1]
    oof_lin, oof_mlp, oof_ens = {}, {}, {}
    lin_sds, mlp_sds = [], []
    for fk in range(5):
        val_m = set(FOLDS[fk])
        tr_m = [m for m in TIMS_MIDS if m not in val_m and Y_M[m] >= 0]
        torch.manual_seed(3000 + fk)
        m_lin = nn.Linear(f_dim, 1, bias=False)
        opt_l = torch.optim.AdamW(m_lin.parameters(), lr=0.03, weight_decay=wd_lin)
        for _ in range(200):
            opt_l.zero_grad()
            ls = sum(F.cross_entropy(m_lin(torch.from_numpy(X_M[m])).squeeze(-1).unsqueeze(0), torch.tensor([Y_M[m]])) for m in tr_m) / len(tr_m)
            ls.backward(); opt_l.step()
        m_lin.eval(); lin_sds.append({k: v.detach().cpu() for k, v in m_lin.state_dict().items()})

        torch.manual_seed(4000 + fk)
        m_mlp = nn.Sequential(nn.Linear(f_dim, hid), nn.GELU(), nn.Dropout(0.30), nn.Linear(hid, 1))
        opt_m = torch.optim.AdamW(m_mlp.parameters(), lr=0.005, weight_decay=wd_mlp)
        for _ in range(140):
            opt_m.zero_grad()
            ls = sum(F.cross_entropy(m_mlp(torch.from_numpy(X_M[m])).squeeze(-1).unsqueeze(0), torch.tensor([Y_M[m]])) for m in tr_m) / len(tr_m)
            ls.backward(); opt_m.step()
        m_mlp.eval(); mlp_sds.append({k: v.detach().cpu() for k, v in m_mlp.state_dict().items()})

        with torch.no_grad():
            for m in val_m:
                xt = torch.from_numpy(X_M[m])
                sl = m_lin(xt).squeeze(-1).numpy()
                sm = m_mlp(xt).squeeze(-1).numpy()
                se = 0.40 * sl + 0.60 * sm
                L = BASE_TOP25[m]
                oof_lin[m] = [L[i] for i in np.argsort(-sl, kind='mergesort')]
                oof_mlp[m] = [L[i] for i in np.argsort(-sm, kind='mergesort')]
                oof_ens[m] = [L[i] for i in np.argsort(-se, kind='mergesort')]
    for d_o in (oof_lin, oof_mlp, oof_ens):
        for m in ALL_MIDS:
            if m not in d_o: d_o[m] = BASE_TOP25[m]
    return dict(f_dim=f_dim, hid=hid, lin_sds=lin_sds, mlp_sds=mlp_sds, oof_lin=oof_lin, oof_mlp=oof_mlp, oof_ens=oof_ens)


OUR8 = [ICE_3H, GL_OUT, V10, V9, CP, V11, DM1, DM2]
OUR8_NAMES = ['ICE', 'GL', 'V10', 'V9', 'CP', 'V11', 'DM1', 'DM2']

print('\n' + '=' * 80)
print('STEP 3: STRICT 5-FOLD OOF STAGE-2 META-RANKER COMPARISON (vs 8-Mod v1 = 0.88835!)')
print('=' * 80, flush=True)

res_8 = run_cv_meta(OUR8, wd_lin=0.20, wd_mlp=0.15)
rr_8, r1_8 = eval_lists(res_8['oof_ens'])
mrr_8 = float(np.mean([rr_8[m] for m in SLICES['timsNP']]))
print(f'  {"BASELINE: 8-Mod Meta v1 (0.4Lin+0.6MLP)":42s} | timsNP={mrr_8:.5f} | '
      f'timsPOS={np.mean([rr_8[m] for m in SLICES["timsPOS"]]):.5f} | timsNEG={np.mean([rr_8[m] for m in SLICES["timsNEG"]]):.5f}', flush=True)

configs = [
    ('9-Block (Our8 + NEON17_ALL8)', OUR8 + [NEON_ALL8], OUR8_NAMES + ['NEON_ALL8'], 0.22, 0.18),
    ('10-Block (Our8 + NEON_SPEC + NEON_GR)', OUR8 + [NEON_SPEC4, NEON_GRAPH4], OUR8_NAMES + ['NEON_SPEC4', 'NEON_GRAPH4'], 0.25, 0.20),
    ('16-Model (Our8 + all 8 Neon17, wd0.30)', OUR8 + [NEON_MODS[nm] for nm in NEON_NAMES], OUR8_NAMES + NEON_NAMES, 0.30, 0.25),
    ('16-Model (Our8 + all 8 Neon17, wd0.50)', OUR8 + [NEON_MODS[nm] for nm in NEON_NAMES], OUR8_NAMES + NEON_NAMES, 0.50, 0.40),
]

best_cfg = ('8-Mod v1', mrr_8, res_8, OUR8_NAMES)
for lbl, mdicts, mnames, wdl, wdm in configs:
    res = run_cv_meta(mdicts, wd_lin=wdl, wd_mlp=wdm)
    mrr_lin, _, _ = report_vs(lbl + ' [Lin]', res['oof_lin'], rr_8, r1_8)
    mrr_ens, _, _ = report_vs(lbl + ' [Ens]', res['oof_ens'], rr_8, r1_8)
    if mrr_ens > best_cfg[1]:
        best_cfg = (lbl, mrr_ens, res, mnames)

# Also test Cascade: 8-Mod Meta v1 followed by Neon17 KEEP1 Ranks 2-25 (w_log=0.31)
oof_casc = {}
for m in ALL_MIDS:
    L = list(res_8['oof_ens'][m])
    if len(L) <= 2 or m not in NEON_ALL8:
        oof_casc[m] = L; continue
    zn = _z_dict(L, NEON_ALL8[m])
    sc = np.array([-math.log1p(i) + 0.31 * (zn[s] if math.isfinite(zn.get(s, np.nan)) else 0.0) for i, s in enumerate(L)])
    ord_r = [0] + [1 + int(i) for i in np.argsort(-sc[1:], kind='mergesort')]
    oof_casc[m] = [L[i] for i in ord_r]
report_vs('Cascade: 8-Mod Meta v1 + Neon17 KEEP1', oof_casc, rr_8, r1_8)

print(f'\n[WINNER] {best_cfg[0]} | timsNP={best_cfg[1]:.5f} (delta vs 8-Mod v1: {best_cfg[1] - mrr_8:+.5f})', flush=True)

# Export winning Neon17 meta-ranker if it beats 8-Mod v1!
if best_cfg[1] > mrr_8 + 1e-4:
    META2_OUT = DRIVE_V2 / 'ckpts' / 'stage2_meta_pl_v2_neon17.pt'
    res_w = best_cfg[2]
    torch.save({
        'version': 2, 'config_name': best_cfg[0], 'f_dim': res_w['f_dim'], 'hidden': res_w['hid'],
        'w_lin': 0.40, 'w_mlp': 0.60, 'model_order': best_cfg[3],
        'neon_weights': NEON_WEIGHTS, 'timsnp_oof_mrr': best_cfg[1],
        'lin_sds': res_w['lin_sds'], 'mlp_sds': res_w['mlp_sds'],
    }, str(META2_OUT))
    print(f'[SAVED] {META2_OUT} ({META2_OUT.stat().st_size/1e3:.1f} KB | model_order={best_cfg[3]})', flush=True)

    if PUSH_META:
        EXP = LOCAL / 'kaggle_export_dreams_v2'
        if EXP.exists(): shutil.rmtree(EXP)
        EXP.mkdir(parents=True)
        shutil.copy2(DRIVE_V2 / 'export' / 'dreams_v2_infer.py', EXP / 'dreams_v2_infer.py')
        shutil.copy2(DRIVE_V2 / 'ckpts' / 'best_dreams_v2_balanced_np_cv.pt', EXP / 'best_dreams_v2_balanced_np_cv.pt')
        shutil.copy2(DRIVE_V2 / 'ckpts' / 'stage2_meta_pl_v1.pt', EXP / 'stage2_meta_pl_v1.pt')
        shutil.copy2(META2_OUT, EXP / META2_OUT.name)
        meta_ds = {'title': 'CASMI26 DreaMS v2 Graph DualTower', 'id': 'rohanalexbimal/casmi26-dreams-v2', 'licenses': [{'name': 'CC0-1.0'}]}
        (EXP / 'dataset-metadata.json').write_text(json.dumps(meta_ds, indent=2), encoding='utf-8')
        r_v = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'version', '-p', str(EXP),
                              '-m', f'v3: Add 16-Arch Neon17 Stage-2 Meta-Ranker ({best_cfg[0]}, timsNP={best_cfg[1]:.5f})'],
                             capture_output=True, text=True)
        print(f'[KAGGLE VERSION v3] rc={r_v.returncode} | {r_v.stdout.strip()}', flush=True)
else:
    print('[NOTE] Neon17 did not beat 8-Mod v1 on timsNP OOF; skipping v3 push.', flush=True)

print(f'[GOLD LAB v3 DONE in {time.time()-T0:.1f}s!]', flush=True)
