# -*- coding: utf-8 -*-
"""
colab_24_v10_isomerrank_timstof_ft.py
=====================================
High-ROI (~25-30 min on Colab L4/A100) Hard-Isomer Margin Ranking Fine-Tune of
`V10TimsFwdFragGPS` (`V10-IsomerRank`) on our already-cached 45k-mol timsTOF/QTOF + NP corpus!

Why this is a genuinely orthogonal upgrade over `V24-B` (0.541):
  - ALL existing V10 checkpoints were trained ONLY with pointwise spectral reconstruction loss.
  - Here we pair every training spectrum `(spec_i, true_mol_i)` with a SAME-FORMULA hard isomer
    decoy `decoy_mol_i` from the cached 45k corpus and optimize:
      `L = L_spec(true) + 0.50 * SoftplusMargin(c75_full(true), c75_full(decoy), margin=0.08) + L2_SP`
    where `c75_full` is the exact differentiable mirror of `score_forward_v10_multi_metric`'s `c75`
    normalized against the FULL observed spectrum norm `obs_norm75`.
  - Evaluates EVERY epoch zero-leak on `val396` against BOTH Vanilla V10 AND our existing
    `V24-B` 2-way `Vanilla + V10-timsNP` ensemble, printing the exact 3-way ensemble lift!
  - Saves ONLY to `best_v10_isomerrank_{MODE}.pt` (never overwrites production `casmi26-v10-tims-v1`!).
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
from pathlib import Path

T0 = time.time()
MODE = os.environ.get('V10_IR_MODE', 'cv_zeroleak').strip().lower()   # 'cv_zeroleak' | 'full_refit'
SEED = int(os.environ.get('V10_IR_SEED', '20261214'))
EPOCHS = int(os.environ.get('V10_IR_EPOCHS', '4'))
EPOCH_SPECS = int(os.environ.get('V10_IR_EPOCH_SPECS', '28000'))
BS = int(os.environ.get('V10_IR_BS', '16'))          # 16 pairs = 32 graphs per micro-batch
ACCUM = int(os.environ.get('V10_IR_ACCUM', '3'))     # eff BS = 48 pairs
LR = float(os.environ.get('V10_IR_LR', '3.5e-5'))
L2_SP = float(os.environ.get('V10_IR_L2SP', '1.5e-4'))
W_RANK = float(os.environ.get('V10_IR_WRANK', '0.50'))
MARGIN = float(os.environ.get('V10_IR_MARGIN', '0.08'))
EMA_DECAY = float(os.environ.get('V10_IR_EMA', '0.995'))
PUSH_NEW_DS = os.environ.get('V10_IR_PUSH', '0') == '1'

if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
DRIVE_OUT = Path('/content/drive/MyDrive/casmi26_v10_tims')
(DRIVE_OUT / 'ckpts').mkdir(parents=True, exist_ok=True)
LOCAL = Path('/content/v10_ir_work')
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
import torch
import torch.nn.functional as F

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors as rdmd
    from rdkit.Chem.MolStandardize import rdMolStandardize
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'], check=True)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors as rdmd
    from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP_DTYPE = torch.bfloat16 if (DEVICE.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
print(f'[SETUP] V10-IsomerRank | Mode={MODE} | Seed={SEED} | Ep={EPOCHS} | BS={BS}x{ACCUM} | '
      f'w_rank={W_RANK} m={MARGIN} | Device={DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"})', flush=True)

V10_DIR = LOCAL / 'v10_kit'
if not (V10_DIR / 'best_validation_v10_fwdfrag.pt').is_file():
    V10_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                    '-d', 'jnliang/casmi26-scorer-v10-fwdfrag', '-p', str(V10_DIR), '--unzip'], check=True)
if str(V10_DIR) not in sys.path:
    sys.path.insert(0, str(V10_DIR))

VAL_DIR = LOCAL / 'val396_cache'
if not (VAL_DIR / 'val_truth.json').is_file():
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                    '-d', 'rohanalexbimal/casmi26-offline-val396-cache-v1', '-p', str(VAL_DIR), '--unzip'], check=True)

import magma_v2_kit as mk
import v6_phys_kit as kit6
import v10_fwdfrag_kit as kit10

# ── Step 1: Load Cached 45k timsTOF/QTOF + Balanced NP Corpus ──
CORPUS_CACHE = DRIVE_OUT / 'cache' / f'v10_tims_corpus_{MODE}_v1.pt'
assert CORPUS_CACHE.is_file(), f'Missing cached corpus pack: {CORPUS_CACHE} (run colab_12 first!)'
LOCAL_CACHE = LOCAL / CORPUS_CACHE.name
if not LOCAL_CACHE.is_file():
    t_cp = time.time()
    shutil.copy2(CORPUS_CACHE, LOCAL_CACHE)
    print(f'[COPIED CORPUS in {time.time()-t_cp:.1f}s] {LOCAL_CACHE}', flush=True)
PACK = torch.load(str(LOCAL_CACHE), map_location='cpu', weights_only=False)
MOL_FEATS = PACK['mol_feats']
SPECS = PACK['specs']
WEIGHTS = np.asarray(PACK['weights'], dtype=np.float64)
WEIGHTS = WEIGHTS / WEIGHTS.sum()
print(f'[CORPUS LOADED] mols={len(MOL_FEATS):,} | specs={len(SPECS):,}', flush=True)

# ── Step 2: Build Same-Formula (and Near-Mass Fallback) Hard Isomer Decoy Map ──
t_iso = time.time()
fm_buckets = defaultdict(list)
mass_entries = []
smi_meta = {}  # smi -> (fm, ik14, mass)
for smi in MOL_FEATS.keys():
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    fm = rdmd.CalcMolFormula(m)
    mass = float(Descriptors.ExactMolWt(m))
    Chem.RemoveStereochemistry(m)
    try:
        ik = Chem.MolToInchiKey(m)[:14]
    except Exception:
        ik = ''
    smi_meta[smi] = (fm, ik, mass)
    fm_buckets[fm].append((smi, ik))
    mass_entries.append((mass, smi, ik))

mass_entries.sort(key=lambda x: x[0])
mass_arr = np.array([x[0] for x in mass_entries], dtype=np.float64)
mass_smis = [x[1] for x in mass_entries]
mass_iks = [x[2] for x in mass_entries]

HARD_DECOYS = {}
n_exact_fm = 0
for smi, (fm, ik, mass) in smi_meta.items():
    same_fm = [s2 for s2, k2 in fm_buckets[fm] if s2 != smi and (not ik or k2 != ik)]
    if same_fm:
        HARD_DECOYS[smi] = same_fm
        n_exact_fm += 1
    else:
        lo = int(np.searchsorted(mass_arr, mass - 0.15, 'left'))
        hi = int(np.searchsorted(mass_arr, mass + 0.15, 'right'))
        near = [mass_smis[j] for j in range(lo, hi) if mass_smis[j] != smi and (not ik or mass_iks[j] != ik)]
        if near:
            HARD_DECOYS[smi] = near[:24]

print(f'[HARD ISOMERS READY in {time.time()-t_iso:.1f}s] exact_same_FM={n_exact_fm:,}/{len(MOL_FEATS):,} '
      f'({100*n_exact_fm/max(1,len(MOL_FEATS)):.1f}%) | total_with_decoy={len(HARD_DECOYS):,}', flush=True)

# ── Step 3: Exact val396 Zero-Leak Evaluator ──
VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))['prefusion']
VAL_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')
ALL_MIDS = sorted(VAL_TRUTH.keys())
BASE_TOP25 = {m: E004.get(m, [])[:25] for m in ALL_MIDS}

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
}

t_v0 = time.time()
val_smis = sorted({s for cs in BASE_TOP25.values() for s in cs})
VAL_G, VAL_EL, VAL_F = {}, {}, {}
DUMMY_G = kit6.smiles_to_graph('C', max_atoms=96)
for s in val_smis:
    g = kit6.smiles_to_graph(s, max_atoms=96)
    VAL_G[s] = g
    if g is not None:
        VAL_EL[s] = g[0][:, 0].astype(np.int64)
        fi = mk.enumerate_cleavage_v2(s, max_frags_out=255, return_masks=True)
        VAL_F[s] = kit10.build_frag_tensors_v10(fi, max_atoms=g[0].shape[0], max_frags=256)
    else:
        VAL_EL[s] = np.zeros(1, dtype=np.int64)
        VAL_F[s] = kit10.build_frag_tensors_v10(None, max_atoms=1, max_frags=256)
VAL_ROWS = {str(m): list(g.itertuples(index=False)) for m, g in VAL_DF.groupby('molecule_id', sort=False)}
print(f'[VAL396 READY in {time.time()-t_v0:.1f}s] {len(val_smis):,} unique cands', flush=True)


@torch.inference_mode()
def score_val396(eval_net):
    eval_net.eval()
    out = {}
    for mid in ALL_MIDS:
        cs = BASE_TOP25[mid]
        rows = VAL_ROWS.get(mid, [])[:32]
        if not rows or len(cs) < 2:
            continue
        gs = [VAL_G[s] if VAL_G[s] is not None else DUMMY_G for s in cs]
        vg = [VAL_G[s] is not None for s in cs]
        if sum(vg) < 2:
            continue
        K = len(cs)
        gb = kit6.collate_graphs(gs, DEVICE)
        with torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=(DEVICE.type == 'cuda')):
            H10, av10, gm10, adj10, ae10 = eval_net.encode_graphs(gb, edge_drop=0.0)
        Ag = H10.shape[1]
        mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
        for s in cs:
            mr, ff, fm, fn = VAL_F[s]
            mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(VAL_EL[s]); fn_l.append(fn)
        max_k = max(max(fn_l), 1)
        mret_t = torch.zeros((K, max_k, Ag), dtype=torch.float32, device=DEVICE)
        fft_t = torch.zeros((K, max_k, 11), dtype=torch.float32, device=DEVICE)
        fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=DEVICE)
        for ci in range(K):
            fn = fn_l[ci]
            if fn > 0:
                aa = min(Ag, mr_l[ci].shape[1])
                mret_t[ci, :fn, :aa] = torch.from_numpy(mr_l[ci][:, :aa]).to(DEVICE)
                fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(DEVICE)
                fvt_t[ci, :fn] = True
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
                cev, cek = kit6.parse_ce(getattr(r, 'collision_energy_ev', None))
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            except Exception:
                continue
        if not cgroups:
            continue
        sc_tot = np.zeros(K, dtype=np.float64)
        nsp = 0
        for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
            _, ch_act = kit10.get_ion_channel_offsets_v10(ad, pol_i)
            with torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=(DEVICE.type == 'cuda')):
                c10 = eval_net.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=DEVICE),
                    torch.full((K,), float(cer), dtype=torch.float32, device=DEVICE),
                    torch.full((K,), float(cki), dtype=torch.float32, device=DEVICE),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=DEVICE),
                    torch.ones((K,), dtype=torch.float32, device=DEVICE),
                    torch.full((K,), float(prr), dtype=torch.float32, device=DEVICE),
                )
                p10 = eval_net.predict_from_graph_tokens(
                    H10, av10, gm10, adj10, ae10, mret_t, fft_t, fvt_t, c10,
                    torch.from_numpy(ch_act).to(DEVICE).unsqueeze(0).expand(K, -1),
                )
            p10_np = p10.float().cpu().numpy()
            fg_l = [kit10.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
            for mz, it, prec in spl:
                for ci in range(K):
                    if fn_l[ci] == 0:
                        continue
                    _, c75, _, _ = kit10.score_forward_v10_multi_metric(
                        mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10_np[ci, :fn_l[ci], :],
                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                    )
                    sc_tot[ci] += c75
                nsp += 1
        if nsp > 0:
            out[mid] = {cs[i]: float(sc_tot[i] / nsp) for i in range(K) if vg[i]}
    return out


def eval_scores_mrr(sc_dict, mids):
    vals = []
    for m in mids:
        L = BASE_TOP25[m]
        d = sc_dict.get(m, {})
        if not d:
            vals.append(0.0); continue
        ord_L = sorted(L, key=lambda s: float(d.get(s, -1e9)), reverse=True)
        tk = TKEY[m]
        rr = 0.0
        for idx, s in enumerate(ord_L[:25], 1):
            if _ik14_taut(s) == tk:
                rr = 1.0 / idx; break
        vals.append(rr)
    return float(np.mean(vals))


def blend_dicts(w_dicts):
    out = {}
    for m in ALL_MIDS:
        L = BASE_TOP25[m]
        dm = {}
        for s in L:
            num = den = 0.0
            for d, w in w_dicts:
                v = d.get(m, {}).get(s)
                if v is not None:
                    num += w * float(v); den += w
            if den > 0.0:
                dm[s] = num / den
        if dm:
            out[m] = dm
    return out


# ── Step 4: Load Init Checkpoint + Reference Baselines ──
INIT_NAME = os.environ.get('V10_IR_INIT', 'best_validation_v10_fwdfrag.pt' if MODE == 'cv_zeroleak' else 'final_v10_fwdfrag.pt').strip()
CKPT_INIT = V10_DIR / INIT_NAME
assert CKPT_INIT.is_file(), f'Missing init ckpt: {CKPT_INIT}'
print(f'[INIT CKPT] {CKPT_INIT.name}', flush=True)
ck0 = torch.load(str(CKPT_INIT), map_location='cpu', weights_only=False)
CFG = dict(ck0['cfg'])
net = kit10.V10TimsFwdFragGPS(CFG).to(DEVICE)
net.load_state_dict(ck0['state_dict'], strict=True)
ema_net = copy.deepcopy(net).eval()
for p in ema_net.parameters():
    p.requires_grad_(False)
anchor_params = {n: p.detach().clone().to(DEVICE) for n, p in net.named_parameters() if p.requires_grad}

BASE_SC = score_val396(net)
base_tnp = eval_scores_mrr(BASE_SC, SLICES['timsNP'])
base_pos = eval_scores_mrr(BASE_SC, SLICES['timsPOS'])
base_neg = eval_scores_mrr(BASE_SC, SLICES['timsNEG'])
base_f0 = eval_scores_mrr(BASE_SC, SLICES['Fold0'])
print(f'[VANILLA V10] timsNP={base_tnp:.4f} | POS={base_pos:.4f} | NEG={base_neg:.4f} | Fold0={base_f0:.4f}', flush=True)

PREV_TIMS_SC = None
prev_p = DRIVE_V / 'v10_tims_cv_zeroleak_val396_v1.pt'
if prev_p.is_file():
    PREV_TIMS_SC = torch.load(str(prev_p), map_location='cpu', weights_only=False)
    b2 = blend_dicts([(BASE_SC, 0.50), (PREV_TIMS_SC, 0.50)])
    print(f'[CURRENT V24-B 2-WAY (Van+timsCV)] timsNP={eval_scores_mrr(b2, SLICES["timsNP"]):.4f} | '
          f'POS={eval_scores_mrr(b2, SLICES["timsPOS"]):.4f} | NEG={eval_scores_mrr(b2, SLICES["timsNEG"]):.4f} | '
          f'Fold0={eval_scores_mrr(b2, SLICES["Fold0"]):.4f}', flush=True)


# ── Step 5: Differentiable Full-Spectrum c75 + Pairwise Hard-Isomer Margin Loss ──
def compute_obs_norm75(mz_arr: np.ndarray, it_arr: np.ndarray, prec: float) -> float:
    keep = (mz_arr >= 40.0) & (mz_arr < prec - 1.5) & (it_arr > 0.0)
    if not np.any(keep):
        return 1.0
    pm = mz_arr[keep].astype(np.float64)
    pi = it_arr[keep].astype(np.float64)
    mx = float(pi.max())
    if mx > 0.0:
        km = pi >= mx * 0.002
        if np.any(km):
            pm = pm[km]; pi = pi[km]
    tot = float(pi.sum())
    if tot <= 1e-12:
        return 1.0
    o_norm = pi / tot
    w75 = np.power(np.maximum(pm, 40.0) / 100.0, 0.375)
    v = np.sqrt(o_norm) * w75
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
    pw = p_sq * w75
    yw = y_sq * w75
    return (pw * yw).sum(dim=-1) / (pw.norm(dim=-1).clamp_min(1e-6) * obs_norm75.clamp_min(1e-6))


rng_tr = np.random.default_rng(SEED)


def make_pair_batch(idxs):
    gs, mr_l, ff_l, fn_l = [], [], [], []
    aids, ces, ceks, pols, tims_l, precs, ch_acts = [], [], [], [], [], [], []
    s2b_l, sir_l, tgt_l, bmz_l, u_l, onorm_l = [], [], [], [], [], []
    n_pairs = 0
    for idx in idxs:
        smi, mz, it, prec, ad, aid, ce_ev, ce_kn, pol_i, is_t, _ = SPECS[idx]
        decoys = HARD_DECOYS.get(smi)
        if not decoys:
            continue
        dec_smi = decoys[int(rng_tr.integers(0, len(decoys)))]
        mz64 = mz.astype(np.float64); it64 = it.astype(np.float64)

        g1, mr1, ff1, fm1, fn1 = MOL_FEATS[smi]
        _, ca = kit10.get_ion_channel_offsets_v10(ad, pol_i)
        fg1, _ = kit10.compute_frag_channel_gate(mr1, g1[0][:, 0].astype(np.int64), ca)
        sb1, sr1, bmz1, U1 = kit10.build_coalesced_bins_v10(fm1, fg1, ad, pol_i, prec)
        if U1 <= 0:
            continue
        tgt1, cov1 = kit10.match_spectrum_to_coalesced_bins(mz64, it64, prec, bmz1)
        if cov1 < 0.05:
            continue

        g2, mr2, ff2, fm2, fn2 = MOL_FEATS[dec_smi]
        fg2, _ = kit10.compute_frag_channel_gate(mr2, g2[0][:, 0].astype(np.int64), ca)
        sb2, sr2, bmz2, U2 = kit10.build_coalesced_bins_v10(fm2, fg2, ad, pol_i, prec)
        if U2 <= 0:
            continue
        tgt2, _ = kit10.match_spectrum_to_coalesced_bins(mz64, it64, prec, bmz2)

        on75 = compute_obs_norm75(mz64, it64, prec)
        # Interleave [true_0, decoy_0, true_1, decoy_1, ...]
        for g_, mr_, ff_, fn_, sb_, sr_, tgt_, bmz_, U_ in (
            (g1, mr1, ff1, fn1, sb1, sr1, tgt1, bmz1, U1),
            (g2, mr2, ff2, fn2, sb2, sr2, tgt2, bmz2, U2),
        ):
            gs.append(g_); mr_l.append(mr_); ff_l.append(ff_); fn_l.append(fn_)
            aids.append(aid); ces.append(ce_ev); ceks.append(ce_kn); pols.append(float(pol_i))
            tims_l.append(float(is_t)); precs.append(prec); ch_acts.append(ca)
            s2b_l.append(sb_); sir_l.append(sr_); tgt_l.append(tgt_); bmz_l.append(bmz_); u_l.append(U_); onorm_l.append(on75)
        n_pairs += 1
    if n_pairs < 2:
        return None
    B2 = len(gs)
    gb = kit6.collate_graphs(gs, DEVICE)
    Ag = int(gb['max_a'])
    max_k = max(fn_l)
    U_max = max(u_l)
    m_ret = torch.zeros((B2, max_k, Ag), dtype=torch.float32)
    ff = torch.zeros((B2, max_k, 11), dtype=torch.float32)
    fv = torch.zeros((B2, max_k), dtype=torch.bool)
    s2b = torch.zeros((B2, max_k, kit10.N_ION_CH), dtype=torch.long)
    sir = torch.zeros((B2, max_k, kit10.N_ION_CH), dtype=torch.bool)
    tgt_t = torch.zeros((B2, U_max), dtype=torch.float32)
    bmz_t = torch.full((B2, U_max), 100.0, dtype=torch.float32)
    bval_t = torch.zeros((B2, U_max), dtype=torch.bool)
    for i in range(B2):
        fn = fn_l[i]; aa = min(Ag, mr_l[i].shape[1]); U = u_l[i]
        m_ret[i, :fn, :aa] = torch.from_numpy(mr_l[i][:, :aa].astype(np.float32))
        ff[i, :fn] = torch.from_numpy(ff_l[i].astype(np.float32))
        fv[i, :fn] = True
        s2b[i, :fn] = torch.from_numpy(s2b_l[i].astype(np.int64))
        sir[i, :fn] = torch.from_numpy(sir_l[i])
        tgt_t[i, :U] = torch.from_numpy(tgt_l[i])
        bmz_t[i, :U] = torch.from_numpy(bmz_l[i].astype(np.float32))
        bval_t[i, :U] = True
    return (
        gb, m_ret.to(DEVICE, non_blocking=True), ff.to(DEVICE, non_blocking=True), fv.to(DEVICE, non_blocking=True),
        torch.tensor(aids, dtype=torch.long, device=DEVICE),
        torch.tensor(ces, dtype=torch.float32, device=DEVICE),
        torch.tensor(ceks, dtype=torch.float32, device=DEVICE),
        torch.tensor(pols, dtype=torch.float32, device=DEVICE),
        torch.tensor(tims_l, dtype=torch.float32, device=DEVICE),
        torch.tensor(precs, dtype=torch.float32, device=DEVICE),
        torch.from_numpy(np.stack(ch_acts, axis=0)).to(DEVICE, non_blocking=True),
        sir.to(DEVICE, non_blocking=True), s2b.to(DEVICE, non_blocking=True),
        tgt_t.to(DEVICE, non_blocking=True), bmz_t.to(DEVICE, non_blocking=True), bval_t.to(DEVICE, non_blocking=True),
        torch.tensor(onorm_l, dtype=torch.float32, device=DEVICE),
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


BEST_PATH = DRIVE_OUT / 'ckpts' / f'best_v10_isomerrank_{MODE}.pt'
best_sel = -1.0
g_step = 0

print('\n' + '=' * 88)
print(f'TRAINING V10-IsomerRank | mode={MODE} | Ep={EPOCHS} | specs/ep={EPOCH_SPECS:,} | BS={BS}x{ACCUM} | w_rank={W_RANK}')
print('=' * 88, flush=True)

for ep in range(1, EPOCHS + 1):
    t_ep = time.time()
    net.train()
    draw = rng_tr.choice(len(SPECS), size=EPOCH_SPECS, replace=True, p=WEIGHTS)
    opt.zero_grad(set_to_none=True)
    a_spec = a_rank = a_gap = a_win = 0.0
    n_micro = n_opt = n_skip = 0

    for b_start in range(0, len(draw), BS):
        batch = make_pair_batch(draw[b_start : b_start + BS])
        if batch is None:
            n_skip += 1
            continue
        gb, m_ret, ff, fv, aid, ce, cek, pol, is_t, prec, ch_act, sir, s2b, tgt_t, bmz_t, bval_t, on75 = batch
        with torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=(DEVICE.type == 'cuda')):
            pred = net(gb, m_ret, ff, fv, aid, ce, cek, pol, is_t, prec, ch_act, edge_drop=0.05)
        pred_f = pred.float()
        # Even indices = true isomers, odd indices = hard same-formula decoys
        loss_spec, _, _, _ = kit10.coalesced_spectral_loss_v10(
            pred_f[0::2], sir[0::2], s2b[0::2], tgt_t[0::2], bmz_t[0::2], bval_t[0::2]
        )
        c75_all = differentiable_c75_full(pred_f, sir, s2b, tgt_t, bmz_t, bval_t, on75)
        c75_pos, c75_neg = c75_all[0::2], c75_all[1::2]
        loss_rank = F.softplus((c75_neg - c75_pos + MARGIN) * 12.0).mean() / 12.0
        l2_sp_term = sum(((p - anchor_params[n]) ** 2).sum() for n, p in net.named_parameters() if n in anchor_params)
        loss = (loss_spec + W_RANK * loss_rank + 0.5 * L2_SP * l2_sp_term) / ACCUM
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True); n_skip += 1; continue
        loss.backward()
        a_spec += float(loss_spec.item())
        a_rank += float(loss_rank.item())
        a_gap += float((c75_pos - c75_neg).mean().item())
        a_win += float((c75_pos > c75_neg).float().mean().item())
        n_micro += 1
        if n_micro % ACCUM == 0:
            lr_now = get_lr(g_step)
            for pg in opt.param_groups:
                pg['lr'] = lr_now
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            g_step += 1; n_opt += 1
            with torch.no_grad():
                for pe, p in zip(ema_net.parameters(), net.parameters()):
                    pe.mul_(EMA_DECAY).add_(p, alpha=1.0 - EMA_DECAY)
            if n_opt in (10, 100) or (n_opt % 150 == 0):
                print(f'  [Ep {ep}/{EPOCHS} | step {n_opt:4d}/{steps_per_ep}] spec={a_spec/n_micro:.4f} '
                      f'rank={a_rank/n_micro:.4f} c75_gap={a_gap/n_micro:+.4f} win={100*a_win/n_micro:.1f}% '
                      f'lr={lr_now:.2e} ({time.time()-t_ep:.0f}s)', flush=True)

    # Zero-leak val396 evaluation!
    t_ev = time.time()
    ft_sc = score_val396(ema_net)
    s_tnp = eval_scores_mrr(ft_sc, SLICES['timsNP'])
    s_pos = eval_scores_mrr(ft_sc, SLICES['timsPOS'])
    s_neg = eval_scores_mrr(ft_sc, SLICES['timsNEG'])
    s_f0 = eval_scores_mrr(ft_sc, SLICES['Fold0'])

    b2_ir = blend_dicts([(BASE_SC, 0.50), (ft_sc, 0.50)])
    b2_tnp = eval_scores_mrr(b2_ir, SLICES['timsNP'])
    b2_pos = eval_scores_mrr(b2_ir, SLICES['timsPOS'])
    b2_neg = eval_scores_mrr(b2_ir, SLICES['timsNEG'])

    msg3 = ''
    sel_ref = b2_tnp
    if PREV_TIMS_SC is not None:
        b3 = blend_dicts([(BASE_SC, 0.40), (PREV_TIMS_SC, 0.30), (ft_sc, 0.30)])
        b3_tnp = eval_scores_mrr(b3, SLICES['timsNP'])
        b3_pos = eval_scores_mrr(b3, SLICES['timsPOS'])
        b3_neg = eval_scores_mrr(b3, SLICES['timsNEG'])
        msg3 = f' || 3-WAY (40/30/30): timsNP={b3_tnp:.4f} (POS={b3_pos:.4f}, NEG={b3_neg:.4f})'
        sel_ref = b3_tnp

    print(f'[Ep {ep} EMA ({time.time()-t_ev:.1f}s)] SOLO: timsNP={s_tnp:.4f} (POS={s_pos:.4f}, NEG={s_neg:.4f}, F0={s_f0:.4f}) || '
          f'2-WAY: timsNP={b2_tnp:.4f} (POS={b2_pos:.4f}, NEG={b2_neg:.4f}){msg3}', flush=True)

    sel = 0.65 * sel_ref + 0.35 * s_tnp
    if sel > best_sel:
        best_sel = sel
        torch.save({
            'cfg': CFG,
            'state_dict': {k: v.detach().cpu() for k, v in ema_net.state_dict().items()},
            'mode': MODE, 'epoch': ep, 'timsNP_solo': s_tnp, 'timsNP_2way': b2_tnp, 'sel': sel,
        }, str(BEST_PATH))
        torch.save(ft_sc, str(DRIVE_V / f'v10_isomerrank_{MODE}_val396_v1.pt'))
        print(f'  >>> [NEW BEST SAVED] sel={sel:.4f} -> {BEST_PATH} ({BEST_PATH.stat().st_size/1e6:.1f} MB)', flush=True)

if PUSH_NEW_DS and BEST_PATH.is_file():
    EXP = LOCAL / 'kaggle_export_v10_ir'
    if EXP.exists():
        shutil.rmtree(EXP)
    EXP.mkdir(parents=True)
    for ck_p in sorted((DRIVE_OUT / 'ckpts').glob('best_v10_isomerrank_*.pt')):
        shutil.copy2(ck_p, EXP / ck_p.name)
    meta_ds = {
        'title': 'CASMI26 V10 IsomerRank timsNP v1',
        'id': 'rohanalexbimal/casmi26-v10-isomerrank-v1',
        'licenses': [{'name': 'CC0-1.0'}],
    }
    (EXP / 'dataset-metadata.json').write_text(json.dumps(meta_ds, indent=2), encoding='utf-8')
    r_v = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'version', '-p', str(EXP),
                          '-m', f'V10 IsomerRank ({MODE}, sel={best_sel:.4f})'], capture_output=True, text=True)
    if r_v.returncode != 0:
        r_c = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'create', '-p', str(EXP)],
                             capture_output=True, text=True)
        print(f'[KAGGLE CREATE] rc={r_c.returncode} | {r_c.stdout.strip()} {r_c.stderr.strip()}', flush=True)
    else:
        print(f'[KAGGLE VERSION] rc={r_v.returncode} | {r_v.stdout.strip()}', flush=True)

print(f'\n[V10-ISOMERRANK DONE in {(time.time()-T0)/60:.1f}m!]', flush=True)
