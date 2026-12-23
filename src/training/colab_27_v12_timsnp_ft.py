# -*- coding: utf-8 -*-
"""
colab_27_v12_timsnp_ft.py
=========================
Our Highest-Leverage Training Run (~20-30 min on L4 / ~10-15 min on A100):
Fine-tunes `GenFwdDAG-V12` (CC0 40-channel Bidirectional Combinatorial Fragmentation DAG —
which ALREADY hits `0.4830 timsNP` zero-leak out-of-the-box, beating our fine-tuned V10 2-Way
`0.4814` and adding `+0.00645 timsNP (65W/26L)` on top of V24-B!) on our zero-leak Enveda
timsTOF + Balanced NP corpus (`v10_tims_corpus_{MODE}_v1.pt` already cached on Drive!).

Key design choices (learned directly from all prior FT experiments):
  1. Reuses exact cached `SPECS` from `/content/drive/MyDrive/casmi26_v10_tims/cache/v10_tims_corpus_{MODE}_v1.pt`.
  2. Builds combinatorial DAGs (`cgkit.prepare_comb_dag_mol`, max_atoms=96, max_frags=192)
     BEFORE CUDA init across 8 CPU workers and caches to Drive (`v12_dag_cache_{MODE}_v1.pt`)
     so Seed 2 (`v12b_ep14_best.pt`) or `full_refit` loads in seconds!
  3. Exact 4-bucket stratified timsTOF + Balanced NP sampling:
       25% ENV_POS + 35% NP_POS (=60% POS) + 10% ENV_NEG + 30% NP_NEG (=40% NEG).
  4. Metric-aligned loss: `v12m.coalesced_spectral_loss_v12 + 0.25 * (1 - c75_full)` + L2-SP
     anchor (`2.0e-4`) to pretrained `v12` + EMA (`0.995`) + gentle cosine LR (`2.0e-5`).
  5. Evaluates EVERY half-epoch (375 opt steps) zero-leak on `val396` (`timsNP`, `timsPOS`,
     `timsNEG`, `Fold0`, `NEG_ALL`) AND checks 3-Way blend `(v12a + v12b + V12-timsFT)` vs
     Vanilla `V12 2-Seed` (`0.4830`)!
  6. Saves cleanly to `/content/drive/MyDrive/casmi26_v12_tims/ckpts/best_v12_{TAG}_{MODE}.pt`
     and caches `val396` scores to `/content/drive/MyDrive/casmi26_offline_val/`.
"""
from __future__ import annotations

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

T0 = time.time()
MODE = os.environ.get('V12_MODE', 'cv_zeroleak').strip().lower()          # 'cv_zeroleak' | 'full_refit'
INIT_CKPT = os.environ.get('V12_INIT', 'v12_ep18_best.pt').strip()        # 'v12_ep18_best.pt' | 'v12b_ep14_best.pt'
TAG = os.environ.get('V12_TAG', 'v12a_tims' if 'v12b' not in INIT_CKPT else 'v12b_tims').strip()
SEED = int(os.environ.get('V12_SEED', '20261214'))
EPOCHS = int(os.environ.get('V12_EPOCHS', '3'))
EPOCH_SPECS = int(os.environ.get('V12_EPOCH_SPECS', '36000'))
BS = int(os.environ.get('V12_BS', '24'))
ACCUM = int(os.environ.get('V12_ACCUM', '2'))
LR = float(os.environ.get('V12_LR', '2.0e-5'))
L2_SP = float(os.environ.get('V12_L2SP', '2.0e-4'))
W_C75 = float(os.environ.get('V12_WC75', '0.25'))
EMA_DECAY = float(os.environ.get('V12_EMA', '0.995'))
EVAL_EVERY = int(os.environ.get('V12_EVAL_EVERY', '375'))
PUSH_DS = os.environ.get('V12_PUSH', '0') == '1'

if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
DRIVE_V10 = Path('/content/drive/MyDrive/casmi26_v10_tims')
DRIVE_OUT = Path('/content/drive/MyDrive/casmi26_v12_tims')
(DRIVE_OUT / 'ckpts').mkdir(parents=True, exist_ok=True)
(DRIVE_OUT / 'cache').mkdir(parents=True, exist_ok=True)
LOCAL = Path('/content/v12_tims_work')
LOCAL.mkdir(parents=True, exist_ok=True)

k_src = DRIVE_A / 'kaggle.json'
if k_src.is_file():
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

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'], check=True)
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

V10_DIR = LOCAL / 'v10_kit'
V12_DIR = LOCAL / 'v12_rrkm'
VAL_DIR = LOCAL / 'val396'

for d, slug in [
    (VAL_DIR, 'rohanalexbimal/casmi26-offline-val396-cache-v1'),
    (V10_DIR, 'jnliang/casmi26-scorer-v10-fwdfrag'),
    (V12_DIR, 'raykkretzschmar/casmi26-gen-v12-rrkm'),
]:
    if not d.exists() or not any(d.iterdir()):
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                        '-d', slug, '-p', str(d), '--unzip'], check=True)

for p in (str(V10_DIR), str(V12_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import comb_frag_gnn_kit as cgkit
import ms_gen_fwd_dag_v12 as v12m
import v6_phys_kit as kit6
import v10_fwdfrag_kit as kit10

# ── Step 1 (BEFORE CUDA init): Load cached corpus SMILES + build/load combinatorial DAG caches ──
CORPUS_CACHE = DRIVE_V10 / 'cache' / f'v10_tims_corpus_{MODE}_v1.pt'
assert CORPUS_CACHE.is_file(), f'Missing cached corpus pack: {CORPUS_CACHE}'
LOCAL_CORPUS = LOCAL / CORPUS_CACHE.name
if not LOCAL_CORPUS.is_file():
    shutil.copy2(CORPUS_CACHE, LOCAL_CORPUS)

# Load pickle via torch (CPU single-thread only — do NOT init CUDA/OpenMP before ProcessPoolExecutor!)
import torch
torch.set_num_threads(1)

PACK = torch.load(str(LOCAL_CORPUS), map_location='cpu', weights_only=False)
SPECS = PACK['specs']
CORPUS_SMIS = sorted({sp[0] for sp in SPECS})

VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))['prefusion']
VAL_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')
ALL_MIDS = sorted(VAL_TRUTH.keys())
BASE_TOP25 = {m: list(dict.fromkeys(E004.get(m, [])[:25])) for m in ALL_MIDS}
VAL_SMIS = sorted({s for cs in BASE_TOP25.values() for s in cs})


def _build_one_dag(s: str):
    RDLogger.DisableLog('rdApp.*')
    try:
        return s, cgkit.prepare_comb_dag_mol(s, max_atoms=96, max_frags=192)
    except Exception:
        return s, None


def get_or_build_dag_cache(smis, cache_path: Path, label: str):
    if cache_path.is_file():
        t1 = time.time()
        d = torch.load(str(cache_path), map_location='cpu', weights_only=False)
        print(f'[DAG LOAD {label}] {len(d):,} mols in {time.time()-t1:.1f}s ({cache_path.name})', flush=True)
        return d
    t1 = time.time()
    n_w = min(8, os.cpu_count() or 4)
    print(f'[DAG BUILD {label}] {len(smis):,} SMILES ({n_w} CPU workers)...', flush=True)
    out = {}
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        for i, (s, res) in enumerate(ex.map(_build_one_dag, smis, chunksize=64), 1):
            if res is not None:
                out[s] = res
            if i % 5000 == 0 or i == len(smis):
                print(f'  [{label}] {i:,}/{len(smis):,} ok={len(out):,} ({time.time()-t1:.1f}s)', flush=True)
    torch.save(out, str(cache_path))
    print(f'[DAG SAVED {label}] {cache_path} ({cache_path.stat().st_size/1e6:.1f} MB)', flush=True)
    return out


DAG_TRAIN = get_or_build_dag_cache(CORPUS_SMIS, DRIVE_OUT / 'cache' / f'v12_dag_train_{MODE}_v1.pt', f'train_{MODE}')
DAG_VAL = get_or_build_dag_cache(VAL_SMIS, DRIVE_OUT / 'cache' / 'v12_dag_val396_v1.pt', 'val396')
torch.set_num_threads(4)

# Filter SPECS to those with valid DAGs and compute exact 4-bucket weights
SPECS = [sp for sp in SPECS if sp[0] in DAG_TRAIN]
bucket_ids = np.zeros(len(SPECS), dtype=np.int32)
for i, sp in enumerate(SPECS):
    is_neg = int(sp[8] < 0)
    is_env = int(bool(sp[10]))
    bucket_ids[i] = (0 if is_env else 1) + (2 if is_neg else 0)

target_p = {0: 0.25, 1: 0.35, 2: 0.10, 3: 0.30}
counts = {b: int((bucket_ids == b).sum()) for b in range(4)}
eff_p = {b: (target_p[b] if counts[b] > 0 else 0.0) for b in range(4)}
s_p = sum(eff_p.values())
eff_p = {b: v / s_p for b, v in eff_p.items()}
WEIGHTS = np.array([eff_p[b] / max(1, counts[b]) for b in bucket_ids], dtype=np.float64)
WEIGHTS /= WEIGHTS.sum()

# ── NOW Initialize CUDA cleanly ──
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP_DTYPE = torch.bfloat16 if (DEVICE.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
print('=' * 90)
print(f'[SETUP] GenFwdDAG-V12 timsTOF/NP FT | Mode={MODE} | Init={INIT_CKPT} | Tag={TAG}')
print(f'        Device={DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"}) | '
      f'AMP={AMP_DTYPE} | BS={BS}x{ACCUM} | LR={LR:.1e} | L2SP={L2_SP:.1e} | Ep={EPOCHS}')
print(f'        Corpus: mols={len(DAG_TRAIN):,} | specs={len(SPECS):,} | counts={counts}')
print('=' * 90, flush=True)

# ── Step 2: Exact val396 Zero-Leak Evaluator ──
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(64)
_TAUT.SetMaxTransforms(64)
_IK_C = {}


def _ik14_taut(s: str) -> str:
    if s in _IK_C:
        return _IK_C[s]
    m = Chem.MolFromSmiles(str(s)) if s else None
    if m is None:
        _IK_C[s] = ''
        return ''
    try:
        m = _TAUT.Canonicalize(m)
    except Exception:
        pass
    Chem.RemoveStereochemistry(m)
    k = Chem.MolToInchiKey(m)[:14]
    _IK_C[s] = k
    return k


TKEY = {m: _ik14_taut(VAL_TRUTH[m]['smiles']) for m in ALL_MIDS}
SLICES = {
    'timsNP':  [m for m in ALL_MIDS if VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')],
    'timsPOS': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and VAL_TRUTH[m].get('has_pos')],
    'timsNEG': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and not VAL_TRUTH[m].get('has_pos')],
    'Fold0':   [m for m in ALL_MIDS if not (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_'))],
    'NEG_ALL': [m for m in ALL_MIDS if not VAL_TRUTH[m].get('has_pos')],
}

DUMMY_DAG = cgkit.prepare_comb_dag_mol('CC', max_atoms=96, max_frags=192)
VAL_ROWS = {str(m): list(g.itertuples(index=False)) for m, g in VAL_DF.groupby('molecule_id', sort=False)}


def parse_ce_full(ce_val):
    if ce_val is None:
        return 30.0, 0.0, 0.0, 0.0
    if isinstance(ce_val, (list, tuple, np.ndarray)):
        arr = np.asarray(ce_val, dtype=np.float64).reshape(-1)
        arr = arr[np.isfinite(arr) & (arr > 0.0) & (arr < 300.0)]
        if len(arr) >= 2:
            return float(arr.mean()), 1.0, 1.0, float(arr.max() - arr.min())
        if len(arr) == 1:
            return float(arr[0]), 1.0, 0.0, 0.0
        return 30.0, 0.0, 0.0, 0.0
    cev, cek = kit6.parse_ce(ce_val)
    return float(cev), float(cek), 0.0, 0.0


def collate_dag_eval(cs):
    dags = [DAG_VAL[s] if s in DAG_VAL else DUMMY_DAG for s in cs]
    vg = [s in DAG_VAL for s in cs]
    K = len(cs)
    gb = kit6.collate_graphs([d['g'] for d in dags], DEVICE)
    Ag = int(gb['max_a'])
    max_f = max(max(int(d['F']) for d in dags), 1)
    mret = torch.zeros((K, max_f, Ag), dtype=torch.float32, device=DEVICE)
    ff13 = torch.zeros((K, max_f, 13), dtype=torch.float32, device=DEVICE)
    fval = torch.zeros((K, max_f), dtype=torch.bool, device=DEVICE)
    db_l, ds_l, dd_l = [], [], []
    mr_l, el_l, fm_l, fn_l = [], [], [], []
    for ci, d in enumerate(dags):
        fn = int(d['F'])
        mr_np = cgkit.unpack_mret(d, Ag)
        mr_l.append(mr_np); el_l.append(d['el']); fm_l.append(d['mass']); fn_l.append(fn)
        if fn > 0:
            mret[ci, :fn, :Ag] = torch.from_numpy(mr_np).to(DEVICE)
            ff13[ci, :fn] = torch.from_numpy(d['ff13'].astype(np.float32)).to(DEVICE)
            fval[ci, :fn] = True
            e_src, e_dst = d['dag_src'], d['dag_dst']
            if len(e_src) > 0:
                db_l.append(np.full(len(e_src), ci, dtype=np.int64))
                ds_l.append(e_src.astype(np.int64))
                dd_l.append(e_dst.astype(np.int64))
    if db_l:
        dag_b = torch.from_numpy(np.concatenate(db_l)).to(DEVICE)
        dag_src = torch.from_numpy(np.concatenate(ds_l)).to(DEVICE)
        dag_dst = torch.from_numpy(np.concatenate(dd_l)).to(DEVICE)
    else:
        dag_b = torch.zeros((0,), dtype=torch.long, device=DEVICE)
        dag_src = torch.zeros((0,), dtype=torch.long, device=DEVICE)
        dag_dst = torch.zeros((0,), dtype=torch.long, device=DEVICE)
    return gb, mret, ff13, fval, dag_b, dag_src, dag_dst, vg, mr_l, el_l, fm_l, fn_l


@torch.inference_mode()
def score_val396(eval_net):
    eval_net.eval()
    out = {}
    for mid in ALL_MIDS:
        cs = BASE_TOP25[mid]
        rows = VAL_ROWS.get(mid, [])[:32]
        if not rows or len(cs) < 2:
            continue
        gb, mret, ff13, fval, dag_b, dag_src, dag_dst, vg, mr_l, el_l, fm_l, fn_l = collate_dag_eval(cs)
        if sum(vg) < 2:
            continue
        K = len(cs)
        with torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=(DEVICE.type == 'cuda')):
            H, av, gm, adj, ae = eval_net.encode_graphs(gb, edge_drop=0.0)
        cgroups = defaultdict(list)
        for r in rows:
            try:
                prec = float(r.precursor_mz)
                if not math.isfinite(prec) or prec <= 0:
                    continue
                mz = kit6.array_value(r.ms2_mzs).astype(np.float64)
                it = kit6.array_value(r.ms2_normalized_intensities).astype(np.float64)
                if len(mz) != len(it) or len(mz) < 2:
                    continue
                ad = str(getattr(r, 'adduct', '') or '')
                aid = kit6.adduct_to_index(ad)
                pol_i = 1 if kit6.parse_pol(getattr(r, 'ionization_mode', ''), ad) >= 0.0 else -1
                cev, cek, cest, cesp = parse_ce_full(getattr(r, 'collision_energy_ev', None))
                inst_s = str(getattr(r, 'instrument_type', '') or '').lower()
                is_t = 1.0 if any(x in inst_s for x in ('tims', 'tof', 'qtof', 'q-tof', 'enveda')) else 0.0
                cgroups[(ad, aid, round(cev / 5.0) * 5.0, int(cek > 0.5), int(cest > 0.5), round(cesp / 5.0) * 5.0, pol_i, int(is_t > 0.5), round(prec, 1))].append((mz, it, prec))
            except Exception:
                continue
        if not cgroups:
            continue
        sc_tot = np.zeros(K, dtype=np.float64)
        nsp = 0
        for (ad, aid, cer, cki, csi, csp, pol_i, iti, prr), spl in cgroups.items():
            _, ch_act = v12m.get_ion_channel_offsets_v12(ad, pol_i)
            with torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=(DEVICE.type == 'cuda')):
                cond = eval_net.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=DEVICE),
                    torch.full((K,), float(cer), dtype=torch.float32, device=DEVICE),
                    torch.full((K,), float(cki), dtype=torch.float32, device=DEVICE),
                    torch.full((K,), float(csi), dtype=torch.float32, device=DEVICE),
                    torch.full((K,), float(csp), dtype=torch.float32, device=DEVICE),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=DEVICE),
                    torch.full((K,), float(iti), dtype=torch.float32, device=DEVICE),
                    torch.full((K,), float(prr), dtype=torch.float32, device=DEVICE),
                )
                p = eval_net.predict_from_graph_tokens(
                    H, av, gm, adj, ae, mret, ff13, fval, dag_b, dag_src, dag_dst, cond,
                    torch.from_numpy(ch_act).to(DEVICE).unsqueeze(0).expand(K, -1),
                )
            p_np = p.float().cpu().numpy()
            fg_l = [v12m.compute_frag_channel_gate_v12(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
            for mz, it, prec in spl:
                for ci in range(K):
                    if fn_l[ci] == 0:
                        continue
                    _, c75, _, _ = v12m.score_forward_v12_multi_metric(
                        mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p_np[ci, :fn_l[ci], :]
                    )
                    sc_tot[ci] += c75
                nsp += 1
        if nsp > 0:
            out[mid] = {cs[i]: float(sc_tot[i] / nsp) for i in range(K) if vg[i]}
    return out


def eval_mrr(sc_dict, mids):
    vals = []
    for m in mids:
        L = BASE_TOP25[m]; d = sc_dict.get(m, {})
        if not d:
            vals.append(0.0); continue
        ord_L = sorted(L, key=lambda s: (-1e9 if d.get(s) is None else float(d.get(s))), reverse=True)
        tk = TKEY[m]
        vals.append(next((1.0 / i for i, s in enumerate(ord_L[:25], 1) if _ik14_taut(s) == tk), 0.0))
    return float(np.mean(vals))


def blend_raw(w_dicts):
    out = {}
    for m in ALL_MIDS:
        L = BASE_TOP25[m]; dm = {}
        for s in L:
            num = den = 0.0
            for d, w in w_dicts:
                v = d.get(m, {}).get(s)
                if v is not None and math.isfinite(float(v)):
                    num += w * float(v); den += w
            if den > 0.0:
                dm[s] = num / den
        if dm:
            out[m] = dm
    return out


# ── Step 3: Load Pretrained GenFwdDAG-V12 & Anchor Weights ──
ck_path = V12_DIR / INIT_CKPT
ck = torch.load(str(ck_path), map_location='cpu', weights_only=False)
cfg = ck.get('cfg') or ck.get('model_cfg')
net = v12m.GenFwdDAGV12(cfg).to(DEVICE) if cfg is not None else v12m.GenFwdDAGV12().to(DEVICE)
sd = None
for k in ('ema_state_dict', 'model_state_dict', 'state_dict', 'model', 'model_state'):
    if isinstance(ck, dict) and k in ck and isinstance(ck[k], dict):
        sd = ck[k]; break
sd = sd or ck
sd = {k.replace('_orig_mod.', ''): v for k, v in sd.items()}
net.load_state_dict(sd, strict=True)
ema_net = copy.deepcopy(net).eval()
for p in ema_net.parameters():
    p.requires_grad_(False)
init_params = {n: p.detach().clone() for n, p in net.named_parameters() if p.requires_grad}

# Load cached vanilla V12a + V12b scores from colab_26 if present
NEW_CACHE_P = DRIVE_V / 'new_paradigms_v12_rrkm_v14_val396_v1.pt'
VAN_V12A, VAN_V12B = None, None
if NEW_CACHE_P.is_file():
    _nc = torch.load(str(NEW_CACHE_P), map_location='cpu', weights_only=False)
    VAN_V12A = _nc.get('v12a_c75')
    VAN_V12B = _nc.get('v12b_c75')

t_ev = time.time()
BASE_SC = score_val396(net)
print(f'[VANILLA {INIT_CKPT} ({time.time()-t_ev:.1f}s)] '
      f'timsNP={eval_mrr(BASE_SC, SLICES["timsNP"]):.4f} | POS={eval_mrr(BASE_SC, SLICES["timsPOS"]):.4f} | '
      f'NEG={eval_mrr(BASE_SC, SLICES["timsNEG"]):.4f} | NEG_ALL={eval_mrr(BASE_SC, SLICES["NEG_ALL"]):.4f}', flush=True)
if VAN_V12A is not None and VAN_V12B is not None:
    b2_van = blend_raw([(VAN_V12A, 0.50), (VAN_V12B, 0.50)])
    print(f'[VANILLA V12 2-SEED (v12a+v12b)] '
          f'timsNP={eval_mrr(b2_van, SLICES["timsNP"]):.4f} | POS={eval_mrr(b2_van, SLICES["timsPOS"]):.4f} | '
          f'NEG={eval_mrr(b2_van, SLICES["timsNEG"]):.4f} | NEG_ALL={eval_mrr(b2_van, SLICES["NEG_ALL"]):.4f}', flush=True)


def compute_obs_norm75(mz_arr: np.ndarray, it_arr: np.ndarray, prec: float) -> float:
    keep = (mz_arr >= 40.0) & (mz_arr < prec - 1.5) & (it_arr > 0.0)
    if not np.any(keep):
        return 1.0
    pm = mz_arr[keep].astype(np.float64); pi = it_arr[keep].astype(np.float64)
    mx = float(pi.max())
    if mx > 0.0:
        km = pi >= mx * 0.002
        if np.any(km):
            pm = pm[km]; pi = pi[km]
    tot = float(pi.sum())
    if tot <= 1e-12:
        return 1.0
    v = np.sqrt(pi / tot) * np.power(np.maximum(pm, 40.0) / 100.0, 0.375)
    return float(np.sqrt(np.sum(v * v)))


def differentiable_c75_full(pred_sqrt, sir, s2b, tgt_full, bmz, bval, obs_norm75):
    B, U_max = tgt_full.shape
    pred_int_slot = (pred_sqrt * pred_sqrt) * sir.float()
    pred_phys = pred_int_slot.new_zeros((B, U_max))
    pred_phys.scatter_add_(1, s2b.reshape(B, -1), pred_int_slot.reshape(B, -1))
    bm = bval.float()
    pred_phys = pred_phys * bm
    p_dist = pred_phys / pred_phys.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    p_sq = torch.sqrt(p_dist + 1e-10) * bm
    y_sq = torch.sqrt(tgt_full.clamp_min(0.0) + 1e-12) * (tgt_full > 0).float() * bm
    w75 = torch.pow(bmz.clamp_min(40.0) / 100.0, 0.375) * bm
    pw = p_sq * w75; yw = y_sq * w75
    return (pw * yw).sum(dim=-1) / (pw.norm(dim=-1).clamp_min(1e-6) * obs_norm75.clamp_min(1e-6))


def make_batch(idxs):
    dags = []
    aids, ces, ceks, pols, tims_l, precs, ch_acts = [], [], [], [], [], [], []
    s2b_l, sir_l, tgt_l, bmz_l, u_l, on_l = [], [], [], [], [], []
    for idx in idxs:
        smi, mz, it, prec, ad, aid, ce_ev, ce_kn, pol_i, is_t, _ = SPECS[idx]
        d = DAG_TRAIN.get(smi)
        if d is None or int(d['F']) <= 0:
            continue
        fn = int(d['F'])
        na = int(d['g'][0].shape[0])
        mr_np = cgkit.unpack_mret(d, na)
        _, ca = v12m.get_ion_channel_offsets_v12(ad, pol_i)
        fg_np, _ = v12m.compute_frag_channel_gate_v12(mr_np, d['el'], ca)
        sb, sr, bmz, U = v12m.build_coalesced_bins_v12(d['mass'], fg_np, ad, pol_i, prec)
        if U <= 0:
            continue
        mz64 = mz.astype(np.float64); it64 = it.astype(np.float64)
        tgt, cov = kit10.match_spectrum_to_coalesced_bins(mz64, it64, prec, bmz)
        if cov < 0.05:
            continue
        dags.append(d)
        aids.append(aid); ces.append(ce_ev); ceks.append(ce_kn); pols.append(float(pol_i))
        tims_l.append(float(is_t)); precs.append(prec); ch_acts.append(ca)
        s2b_l.append(sb); sir_l.append(sr); tgt_l.append(tgt); bmz_l.append(bmz); u_l.append(U)
        on_l.append(compute_obs_norm75(mz64, it64, prec))
    if len(dags) < 2:
        return None
    B = len(dags)
    gb = kit6.collate_graphs([d['g'] for d in dags], DEVICE)
    Ag = int(gb['max_a'])
    max_f = max(int(d['F']) for d in dags)
    U_max = max(u_l)
    m_ret = torch.zeros((B, max_f, Ag), dtype=torch.float32)
    ff13 = torch.zeros((B, max_f, 13), dtype=torch.float32)
    fval = torch.zeros((B, max_f), dtype=torch.bool)
    s2b = torch.zeros((B, max_f, v12m.N_ION_CH), dtype=torch.long)
    sir = torch.zeros((B, max_f, v12m.N_ION_CH), dtype=torch.bool)
    tgt_t = torch.zeros((B, U_max), dtype=torch.float32)
    bmz_t = torch.full((B, U_max), 100.0, dtype=torch.float32)
    bval_t = torch.zeros((B, U_max), dtype=torch.bool)
    db_l, ds_l, dd_l = [], [], []
    for i, d in enumerate(dags):
        fn = int(d['F']); U = u_l[i]
        m_ret[i, :fn, :Ag] = torch.from_numpy(cgkit.unpack_mret(d, Ag))
        ff13[i, :fn] = torch.from_numpy(d['ff13'].astype(np.float32))
        fval[i, :fn] = True
        s2b[i, :fn] = torch.from_numpy(s2b_l[i].astype(np.int64))
        sir[i, :fn] = torch.from_numpy(sir_l[i])
        tgt_t[i, :U] = torch.from_numpy(tgt_l[i])
        bmz_t[i, :U] = torch.from_numpy(bmz_l[i].astype(np.float32))
        bval_t[i, :U] = True
        es, ed = d['dag_src'], d['dag_dst']
        if len(es) > 0:
            db_l.append(np.full(len(es), i, dtype=np.int64))
            ds_l.append(es.astype(np.int64))
            dd_l.append(ed.astype(np.int64))
    if db_l:
        dag_b = torch.from_numpy(np.concatenate(db_l)).to(DEVICE, non_blocking=True)
        dag_src = torch.from_numpy(np.concatenate(ds_l)).to(DEVICE, non_blocking=True)
        dag_dst = torch.from_numpy(np.concatenate(dd_l)).to(DEVICE, non_blocking=True)
    else:
        dag_b = torch.zeros((0,), dtype=torch.long, device=DEVICE)
        dag_src = torch.zeros((0,), dtype=torch.long, device=DEVICE)
        dag_dst = torch.zeros((0,), dtype=torch.long, device=DEVICE)
    zeros_b = torch.zeros((B,), dtype=torch.float32, device=DEVICE)
    return (
        gb, m_ret.to(DEVICE, non_blocking=True), ff13.to(DEVICE, non_blocking=True), fval.to(DEVICE, non_blocking=True),
        dag_b, dag_src, dag_dst,
        torch.tensor(aids, dtype=torch.long, device=DEVICE),
        torch.tensor(ces, dtype=torch.float32, device=DEVICE),
        torch.tensor(ceks, dtype=torch.float32, device=DEVICE),
        zeros_b, zeros_b,
        torch.tensor(pols, dtype=torch.float32, device=DEVICE),
        torch.tensor(tims_l, dtype=torch.float32, device=DEVICE),
        torch.tensor(precs, dtype=torch.float32, device=DEVICE),
        torch.from_numpy(np.stack(ch_acts, axis=0)).to(DEVICE, non_blocking=True),
        sir.to(DEVICE, non_blocking=True), s2b.to(DEVICE, non_blocking=True),
        tgt_t.to(DEVICE, non_blocking=True), bmz_t.to(DEVICE, non_blocking=True), bval_t.to(DEVICE, non_blocking=True),
        torch.tensor(on_l, dtype=torch.float32, device=DEVICE),
    )


opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0)
steps_per_ep = max(1, (EPOCH_SPECS // BS) // ACCUM)
tot_steps = EPOCHS * steps_per_ep
warmup_steps = max(20, int(0.08 * tot_steps))


def get_lr(step):
    if step < warmup_steps:
        return LR * (step + 1) / warmup_steps
    prog = (step - warmup_steps) / max(1, tot_steps - warmup_steps)
    return LR * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


rng_tr = np.random.default_rng(SEED)
BEST_PATH = DRIVE_OUT / 'ckpts' / f'best_v12_{TAG}_{MODE}.pt'
SCORE_OUT = DRIVE_V / f'v12_timsnp_ft_{TAG}_{MODE}_val396_v1.pt'
best_sel = -1.0
g_step = 0


def run_eval(tag_str: str):
    global best_sel
    t_e = time.time()
    sc = score_val396(ema_net)
    tnp = eval_mrr(sc, SLICES['timsNP'])
    tpos = eval_mrr(sc, SLICES['timsPOS'])
    tneg = eval_mrr(sc, SLICES['timsNEG'])
    nall = eval_mrr(sc, SLICES['NEG_ALL'])
    f0 = eval_mrr(sc, SLICES['Fold0'])
    b_self = blend_raw([(BASE_SC, 0.50), (sc, 0.50)])
    msg = (f'  [EVAL {tag_str} ({time.time()-t_e:.1f}s)] SOLO: timsNP={tnp:.4f} (POS={tpos:.4f} NEG={tneg:.4f}) '
           f'NEG_ALL={nall:.4f} Fold0={f0:.4f} | 50/50_self={eval_mrr(b_self, SLICES["timsNP"]):.4f}')
    if VAN_V12A is not None and VAN_V12B is not None:
        b3 = blend_raw([(VAN_V12A, 0.30), (VAN_V12B, 0.30), (sc, 0.40)])
        b3_tnp = eval_mrr(b3, SLICES['timsNP'])
        b3_neg = eval_mrr(b3, SLICES['timsNEG'])
        b3_nall = eval_mrr(b3, SLICES['NEG_ALL'])
        msg += f' | 3Way(30/30/40) timsNP={b3_tnp:.4f} NEG={b3_neg:.4f} NEG_ALL={b3_nall:.4f}'
    print(msg, flush=True)
    sel = (0.60 * tnp + 0.25 * nall + 0.15 * eval_mrr(b_self, SLICES['timsNP'])) if MODE == 'cv_zeroleak' else float(g_step)
    if sel > best_sel:
        best_sel = sel
        torch.save({
            'model_state_dict': {k: v.detach().cpu().half() for k, v in ema_net.state_dict().items()},
            'cfg': cfg,
            'mode': MODE,
            'tag': TAG,
            'init_ckpt': INIT_CKPT,
            'step': g_step,
            'val_timsNP': tnp,
            'val_timsNEG': tneg,
            'val_NEG_ALL': nall,
        }, str(BEST_PATH))
        if MODE == 'cv_zeroleak':
            torch.save(sc, str(SCORE_OUT))
        print(f'    >>> [SAVED BEST] {BEST_PATH.name} (sel={sel:.4f})', flush=True)


for ep in range(1, EPOCHS + 1):
    t_ep = time.time()
    net.train()
    draw = rng_tr.choice(len(SPECS), size=EPOCH_SPECS, replace=True, p=WEIGHTS)
    opt.zero_grad(set_to_none=True)
    acc = 0
    r_tot = r_sp = r_c75 = 0.0
    n_ok = 0
    for b0 in range(0, len(draw) - BS + 1, BS):
        batch = make_batch(draw[b0:b0 + BS])
        if batch is None:
            continue
        (gb, m_ret, ff13, fval, dag_b, dag_src, dag_dst,
         aid, ce_ev, ce_kn, ce_st, ce_sp, pol, is_t, prec, ch_act,
         sir, s2b, tgt_t, bmz_t, bval_t, on75) = batch
        with torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=(DEVICE.type == 'cuda')):
            pred = net(gb, m_ret, ff13, fval, dag_b, dag_src, dag_dst,
                       aid, ce_ev, ce_kn, ce_st, ce_sp, pol, is_t, prec, ch_act, edge_drop=0.05)
            l_spec, _, _, _, _ = v12m.coalesced_spectral_loss_v12(pred.float(), sir, s2b, tgt_t, bmz_t, bval_t)
            c75_full = differentiable_c75_full(pred.float(), sir, s2b, tgt_t, bmz_t, bval_t, on75)
            l_c75 = (1.0 - c75_full).mean()
            loss_data = l_spec + W_C75 * l_c75
            if L2_SP > 0.0:
                l2_term = sum(((p - init_params[n]) ** 2).mean() for n, p in net.named_parameters() if p.requires_grad)
                loss = (loss_data + L2_SP * l2_term) / ACCUM
            else:
                loss = loss_data / ACCUM
        loss.backward()
        acc += 1
        r_tot += float(loss_data.item()); r_sp += float(l_spec.item()); r_c75 += float(c75_full.mean().item())
        n_ok += 1
        if acc >= ACCUM:
            g_step += 1
            cur_lr = get_lr(g_step)
            for pg in opt.param_groups:
                pg['lr'] = cur_lr
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            acc = 0
            with torch.no_grad():
                for pe, p in zip(ema_net.parameters(), net.parameters()):
                    pe.mul_(EMA_DECAY).add_(p, alpha=1.0 - EMA_DECAY)
            if g_step % 125 == 0:
                print(f'  [Ep {ep}/{EPOCHS} | step {g_step:4d}/{tot_steps}] lr={cur_lr:.2e} '
                      f'tot={r_tot/max(1,n_ok):.4f} spec={r_sp/max(1,n_ok):.4f} c75={r_c75/max(1,n_ok):.4f} '
                      f'({time.time()-t_ep:.0f}s)', flush=True)
                r_tot = r_sp = r_c75 = 0.0; n_ok = 0
            if EVAL_EVERY > 0 and g_step % EVAL_EVERY == 0:
                run_eval(f'ep{ep}_s{g_step}')
                net.train()
    if EVAL_EVERY <= 0 or g_step % EVAL_EVERY != 0:
        run_eval(f'ep{ep}_end')

if PUSH_DS:
    DS_SLUG = 'rohanalexbimal/casmi26-v12-timsnp-v1'
    DS_DIR = LOCAL / 'kaggle_ds_v12_timsnp'
    DS_DIR.mkdir(parents=True, exist_ok=True)
    for p in (DRIVE_OUT / 'ckpts').glob('best_v12_*.pt'):
        shutil.copy2(p, DS_DIR / p.name)
    meta = {'title': 'CASMI26 V12 GenFwdDAG timsNP FT v1', 'id': DS_SLUG, 'licenses': [{'name': 'CC0-1.0'}]}
    (DS_DIR / 'dataset-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    res = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'version', '-p', str(DS_DIR),
                          '-m', f'Update {TAG} {MODE}', '-r', 'skip'])
    if res.returncode != 0:
        subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'create', '-p', str(DS_DIR), '-r', 'skip'], check=True)
    print(f'[PUSHED] {DS_SLUG}', flush=True)

print(f'\n[ALL DONE in {(time.time()-T0)/60:.1f}m] Best -> {BEST_PATH}', flush=True)
