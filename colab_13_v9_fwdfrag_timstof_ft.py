# ==============================================================================
# CASMI 2026 — V9-TIMS-FwdFrag-Coalesced (Pure GINE) timsTOF/QTOF + NP FINE-TUNING
#
# Reuses our ALREADY-CACHED 774 MB `v10_tims_corpus_{MODE}_v1.pt` in 5 seconds!
#   - Zero corpus rebuild, zero re-download!
#   - Pure GINE architecture (orthogonal to V10's GPS Graph Transformer, only 23 MB!).
#   - Bit-exact V10->V9 fragment tensor slicing (drops slot 0 intact precursor & col 6).
#   - Low-LR L2-SP anchor (LR=2.5e-5, L2SP=2e-4, Ep=2) + EMA (0.995) + bf16 AMP.
#   - Exact Kaggle Cell 37 `val396` evaluator after EVERY epoch (Solo & 50/50 Blend)
#     + auto-exports to `rohanalexbimal/casmi26-v9-tims-v1` (~12-15 min on T4)!
# ==============================================================================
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
MODE = os.environ.get('V9_FT_MODE', 'cv_zeroleak').strip().lower()
INIT_NAME = os.environ.get('V9_INIT_CKPT', 'best_validation_v9_fwdfrag.pt').strip()
SEED = int(os.environ.get('V9_FT_SEED', '20261211'))
EPOCHS = int(os.environ.get('V9_FT_EPOCHS', '2'))
EPOCH_SPECS = int(os.environ.get('V9_FT_EPOCH_SPECS', '36000'))
BS = int(os.environ.get('V9_FT_BS', '24'))
ACCUM = int(os.environ.get('V9_FT_ACCUM', '2'))
LR = float(os.environ.get('V9_FT_LR', '2.5e-5'))
L2_SP = float(os.environ.get('V9_FT_L2SP', '2e-4'))
EMA_DECAY = float(os.environ.get('V9_FT_EMA', '0.995'))
PUSH_DS = os.environ.get('V9_FT_PUSH', '1') == '1'

if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
DRIVE_V10 = Path('/content/drive/MyDrive/casmi26_v10_tims')
DRIVE_OUT = Path('/content/drive/MyDrive/casmi26_v9_tims')
(DRIVE_OUT / 'ckpts').mkdir(parents=True, exist_ok=True)

LOCAL = Path('/content/v9_ft_work')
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
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
print(f'[SETUP] V9-FwdFrag FT | mode={MODE} | init={INIT_NAME} | Device={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"})', flush=True)

V9_DIR = LOCAL / 'v9_kit'
if not (V9_DIR / 'best_validation_v9_fwdfrag.pt').is_file():
    V9_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                    '-d', 'jnliang/casmi26-scorer-v9-fwdfrag', '-p', str(V9_DIR), '--unzip'], check=True)
if str(V9_DIR) not in sys.path:
    sys.path.insert(0, str(V9_DIR))

VAL_DIR = LOCAL / 'val396_cache'
if not (VAL_DIR / 'val_truth.json').is_file():
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                    '-d', 'rohanalexbimal/casmi26-offline-val396-cache-v1', '-p', str(VAL_DIR), '--unzip'], check=True)

import magma_v2_kit as mk
import v6_phys_kit as kit6
import v9_fwdfrag_kit as kit9

# ── Load ALREADY-CACHED corpus pack in 5 seconds! ──
CORPUS_CACHE = DRIVE_V10 / 'cache' / f'v10_tims_corpus_{MODE}_v1.pt'
assert CORPUS_CACHE.is_file(), f'Missing cached corpus: {CORPUS_CACHE}'
LOCAL_CACHE = LOCAL / CORPUS_CACHE.name
if not LOCAL_CACHE.is_file():
    shutil.copy2(CORPUS_CACHE, LOCAL_CACHE)
PACK = torch.load(str(LOCAL_CACHE), map_location='cpu', weights_only=False)
MOL_FEATS = PACK['mol_feats']
SPECS = PACK['specs']
WEIGHTS = PACK['weights']
print(f'[INSTANT CORPUS LOAD] mols={len(MOL_FEATS):,} | specs={len(SPECS):,}', flush=True)

# ── Build Exact Kaggle Cell 37 `val396` Evaluator for V9 ──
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
    'timsPOS': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and VAL_TRUTH[m].get('has_pos')],
    'timsNEG': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and not VAL_TRUTH[m].get('has_pos')],
    'Fold0': [m for m in ALL_MIDS if not (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_'))],
}

t_vf = time.time()
val_smis = sorted({s for m in ALL_MIDS for s in BASE_TOP25[m]})
VAL_G, VAL_F = {}, {}
_dummy_g = kit6.smiles_to_graph('CC')
for s in val_smis:
    g = kit6.smiles_to_graph(s, max_atoms=96)
    VAL_G[s] = g
    if g is not None:
        fi = mk.enumerate_cleavage_v2(s, max_frags_out=256, return_masks=True)
        VAL_F[s] = kit9.build_frag_tensors_from_finfo(fi, max_atoms=g[0].shape[0], max_frags=256)
    else:
        VAL_F[s] = kit9.build_frag_tensors_from_finfo(None, max_atoms=1, max_frags=256)

VAL_QROWS = {str(m): list(g.itertuples(index=False)) for m, g in VAL_DF.groupby('molecule_id', sort=False)}
print(f'[VAL396 READY in {time.time()-t_vf:.1f}s] {len(val_smis):,} unique cands', flush=True)


@torch.inference_mode()
def score_val396(net: nn.Module) -> dict:
    net.eval()
    out = {}
    for mid in ALL_MIDS:
        cs = BASE_TOP25[mid]
        rows = VAL_QROWS.get(mid, [])[:32]
        if not rows or len(cs) < 2: continue
        gs, vg = [], []
        for s in cs:
            g = VAL_G.get(s)
            if g is None: gs.append(_dummy_g); vg.append(False)
            else: gs.append(g); vg.append(True)
        if sum(vg) < 2: continue
        K = len(cs)
        gb = kit6.collate_graphs(gs, DEVICE)
        with torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
            H9, av9, gm9, adj9 = net.encode_graphs(gb, edge_drop=0.0)
        Ag = H9.shape[1]
        mr_l, ff_l, fm_l, fn_l = [], [], [], []
        for s in cs:
            mr, ff, fm, fn = VAL_F[s]
            mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
        max_k = max(max(fn_l), 1)
        mret_t = torch.zeros((K, max_k, Ag), dtype=torch.float32, device=DEVICE)
        fft_t = torch.zeros((K, max_k, 10), dtype=torch.float32, device=DEVICE)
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
                if not math.isfinite(prec) or prec <= 0: continue
                mz = kit6.array_value(r.ms2_mzs).astype(np.float64)
                it = kit6.array_value(r.ms2_normalized_intensities).astype(np.float64)
                if len(mz) != len(it) or len(mz) < 2: continue
                ad = str(getattr(r, 'adduct', '') or '')
                aid = kit6.adduct_to_index(ad)
                pol_i = 1 if kit6.parse_pol(getattr(r, 'ionization_mode', ''), ad) >= 0.0 else -1
                cev, cek = kit6.parse_ce(getattr(r, 'collision_energy_ev', None))
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            except Exception:
                continue
        if not cgroups: continue
        sc_tot = np.zeros(K, dtype=np.float64); nsp = 0
        for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
            _, ch_act = kit9.get_ion_channel_offsets(ad, pol_i)
            with torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
                c9 = net.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=DEVICE),
                    torch.full((K,), float(cer), dtype=torch.float32, device=DEVICE),
                    torch.full((K,), float(cki), dtype=torch.float32, device=DEVICE),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=DEVICE),
                    torch.ones((K,), dtype=torch.float32, device=DEVICE),
                    torch.full((K,), float(prr), dtype=torch.float32, device=DEVICE),
                )
                p9 = net.predict_from_graph_tokens(
                    H9, av9, gm9, adj9, mret_t, fft_t, fvt_t, c9,
                    torch.from_numpy(ch_act).to(DEVICE).unsqueeze(0).expand(K, -1))
            p9_np = p9.float().cpu().numpy()
            for mz, it, prec in spl:
                for ci in range(K):
                    if fn_l[ci] == 0: continue
                    _, c75, _, _ = kit9.score_forward_multi_metric(
                        mz, it, prec, pol_i, ad, fm_l[ci], p9_np[ci, :fn_l[ci], :],
                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                    sc_tot[ci] += c75
                nsp += 1
        if nsp > 0:
            out[mid] = {cs[i]: float(sc_tot[i] / nsp) for i in range(K) if vg[i]}
    return out


def eval_scores_mrr(sc_dict, mids):
    vals = []
    for m in mids:
        L = BASE_TOP25[m]; d = sc_dict.get(m, {})
        if not d: vals.append(0.0); continue
        ord_L = sorted(L, key=lambda s: float(d.get(s, -1e9)), reverse=True)
        tk = TKEY[m]; rr = 0.0
        for idx, s in enumerate(ord_L[:25], 1):
            if _ik14_taut(s) == tk: rr = 1.0 / idx; break
        vals.append(rr)
    return float(np.mean(vals))


def blend_50_50(d_base, d_ft):
    out = {}
    for m in ALL_MIDS:
        L = BASE_TOP25[m]; b, f = d_base.get(m, {}), d_ft.get(m, {})
        if not b and not f: continue
        out[m] = {s: 0.5 * float(b.get(s, 0.0)) + 0.5 * float(f.get(s, 0.0)) for s in L if s in b or s in f}
    return out


CKPT_INIT = V9_DIR / INIT_NAME
assert CKPT_INIT.is_file(), f'Missing init ckpt: {CKPT_INIT}'
ck0 = torch.load(str(CKPT_INIT), map_location='cpu', weights_only=False)
CFG = dict(ck0['cfg'])
net = kit9.V9TimsFwdFrag(CFG).to(DEVICE)
net.load_state_dict(ck0['state_dict'], strict=True)
ema_net = copy.deepcopy(net).eval()
for p in ema_net.parameters():
    p.requires_grad_(False)
anchor_params = {n: p.detach().clone().to(DEVICE) for n, p in net.named_parameters() if p.requires_grad}

t_b = time.time()
BASE_SC = score_val396(net)
base_tnp = eval_scores_mrr(BASE_SC, SLICES['timsNP'])
base_pos = eval_scores_mrr(BASE_SC, SLICES['timsPOS'])
base_neg = eval_scores_mrr(BASE_SC, SLICES['timsNEG'])
base_f0 = eval_scores_mrr(BASE_SC, SLICES['Fold0'])
print(f'\n[VANILLA V9 BASELINE ({time.time()-t_b:.1f}s)] timsNP={base_tnp:.4f} | timsPOS={base_pos:.4f} | '
      f'timsNEG={base_neg:.4f} | Fold0={base_f0:.4f}', flush=True)


def make_batch(idxs):
    gs, mr_l, ff_l, fn_l = [], [], [], []
    aids, ces, ceks, pols, tims_l, precs, ch_acts = [], [], [], [], [], [], []
    s2b_l, sir_l, tgt_l, bmz_l, u_l = [], [], [], [], []
    for idx in idxs:
        smi, mz, it, prec, ad, aid, ce_ev, ce_kn, pol_i, is_t, _ = SPECS[idx]
        g, mr_u8, ff16, fm64, fn = MOL_FEATS[smi]
        if fn < 2:
            continue
        # Bit-exact V10->V9 slice: drop slot 0 (intact precursor) & col 6 (depth==0 flag)!
        mr_v9 = mr_u8[1:]
        ff_v9 = np.concatenate([ff16[1:, :6], ff16[1:, 7:11]], axis=1)
        fm_v9 = fm64[1:]
        fn_v9 = fn - 1
        _, ca = kit9.get_ion_channel_offsets(ad, pol_i)
        sb, sr, bmz, U = kit9.build_coalesced_bins(fm_v9, ad, pol_i, prec)
        if U <= 0:
            continue
        tgt, cov = kit9.match_spectrum_to_coalesced_bins(mz.astype(np.float64), it.astype(np.float64), prec, bmz)
        if cov < 0.05:
            continue
        gs.append(g); mr_l.append(mr_v9); ff_l.append(ff_v9); fn_l.append(fn_v9)
        aids.append(aid); ces.append(ce_ev); ceks.append(ce_kn); pols.append(float(pol_i))
        tims_l.append(float(is_t)); precs.append(prec); ch_acts.append(ca)
        s2b_l.append(sb); sir_l.append(sr); tgt_l.append(tgt); bmz_l.append(bmz); u_l.append(U)
    if len(gs) < 2:
        return None
    B = len(gs)
    gb = kit6.collate_graphs(gs, DEVICE)
    Ag = int(gb['max_a'])
    max_k = max(fn_l)
    U_max = max(u_l)
    m_ret = torch.zeros((B, max_k, Ag), dtype=torch.float32)
    ff = torch.zeros((B, max_k, 10), dtype=torch.float32)
    fv = torch.zeros((B, max_k), dtype=torch.bool)
    s2b = torch.zeros((B, max_k, kit9.N_ION_CH), dtype=torch.long)
    sir = torch.zeros((B, max_k, kit9.N_ION_CH), dtype=torch.bool)
    tgt_t = torch.zeros((B, U_max), dtype=torch.float32)
    bmz_t = torch.full((B, U_max), 100.0, dtype=torch.float32)
    bval_t = torch.zeros((B, U_max), dtype=torch.bool)
    for i in range(B):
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
best_sel = -1.0
BEST_PATH = DRIVE_OUT / 'ckpts' / f'best_v9_tims_{MODE}.pt'
g_step = 0

print('\n' + '=' * 80)
print(f'TRAINING V9-FwdFrag timsTOF/NP FT | mode={MODE} | Ep={EPOCHS} | BS={BS}x{ACCUM} | LR={LR:.1e} | L2SP={L2_SP:.1e}')
print('=' * 80, flush=True)

for ep in range(1, EPOCHS + 1):
    t_ep = time.time()
    net.train()
    draw = rng_tr.choice(len(SPECS), size=EPOCH_SPECS, replace=True, p=WEIGHTS)
    opt.zero_grad(set_to_none=True)
    acc_loss = acc_c10 = acc_ent = 0.0
    n_micro = n_opt = n_skip = 0

    for b_start in range(0, len(draw), BS):
        batch = make_batch(draw[b_start : b_start + BS])
        if batch is None:
            n_skip += 1
            continue
        gb, m_ret, ff, fv, aid, ce, cek, pol, is_t, prec, ch_act, sir, s2b, tgt_t, bmz_t, bval_t = batch
        with torch.autocast(device_type='cuda', dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
            pred = net(gb, m_ret, ff, fv, aid, ce, cek, pol, is_t, prec, ch_act, edge_drop=0.05)
        loss_spec, lc05, lc10, le = kit9.coalesced_spectral_loss(pred, sir, s2b, tgt_t, bmz_t, bval_t)
        l2_sp_term = sum(((p - anchor_params[n]) ** 2).sum() for n, p in net.named_parameters() if n in anchor_params)
        loss = (loss_spec + 0.5 * L2_SP * l2_sp_term) / ACCUM
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True); n_skip += 1; continue
        loss.backward()
        acc_loss += float(loss_spec.item()); acc_c10 += float(1.0 - lc10.item()); acc_ent += float(1.0 - le.item())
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
            if n_opt in (10, 100) or (n_opt % 200 == 0):
                print(f'  [Ep {ep}/{EPOCHS} | step {n_opt:4d}/{steps_per_ep}] loss={acc_loss/n_micro:.4f} '
                      f'cos10={acc_c10/n_micro:.4f} ent={acc_ent/n_micro:.4f} lr={lr_now:.2e} skip={n_skip} ({time.time()-t_ep:.0f}s)', flush=True)

    t_ev = time.time()
    ft_sc = score_val396(ema_net)
    bld_sc = blend_50_50(BASE_SC, ft_sc)
    s_tnp = eval_scores_mrr(ft_sc, SLICES['timsNP'])
    s_pos = eval_scores_mrr(ft_sc, SLICES['timsPOS'])
    s_neg = eval_scores_mrr(ft_sc, SLICES['timsNEG'])
    s_f0 = eval_scores_mrr(ft_sc, SLICES['Fold0'])
    b_tnp = eval_scores_mrr(bld_sc, SLICES['timsNP'])
    b_pos = eval_scores_mrr(bld_sc, SLICES['timsPOS'])
    b_neg = eval_scores_mrr(bld_sc, SLICES['timsNEG'])
    b_f0 = eval_scores_mrr(bld_sc, SLICES['Fold0'])

    sel = 0.65 * b_tnp + 0.35 * s_tnp
    print(f'[Ep {ep} EMA ({time.time()-t_ev:.1f}s)] SOLO: timsNP={s_tnp:.4f} (POS={s_pos:.4f}, NEG={s_neg:.4f}, F0={s_f0:.4f}) || '
          f'50/50 BLEND: timsNP={b_tnp:.4f} ({b_tnp-base_tnp:+.4f} | POS={b_pos:.4f} [{b_pos-base_pos:+.4f}], NEG={b_neg:.4f} [{b_neg-base_neg:+.4f}], F0={b_f0:.4f})', flush=True)

    if sel > best_sel:
        best_sel = sel
        torch.save({
            'cfg': CFG,
            'state_dict': {k: v.detach().cpu() for k, v in ema_net.state_dict().items()},
            'mode': MODE, 'epoch': ep, 'timsNP_solo': s_tnp, 'timsNP_blend': b_tnp,
            'timsPOS_blend': b_pos, 'timsNEG_blend': b_neg, 'base_timsNP': base_tnp,
        }, str(BEST_PATH))
        torch.save(ft_sc, str(DRIVE_V / f'v9_tims_{MODE}_val396_v1.pt'))
        print(f'  >>> [NEW BEST SAVED] sel={sel:.4f} -> {BEST_PATH} ({BEST_PATH.stat().st_size/1e6:.1f} MB)', flush=True)

if PUSH_DS and BEST_PATH.is_file():
    EXP = LOCAL / 'kaggle_export_v9_tims'
    if EXP.exists(): shutil.rmtree(EXP)
    EXP.mkdir(parents=True)
    for ck_p in sorted((DRIVE_OUT / 'ckpts').glob('best_v9_tims_*.pt')):
        shutil.copy2(ck_p, EXP / ck_p.name)
    meta_ds = {
        'title': 'CASMI26 V9 FwdFrag timsTOF NP v1',
        'id': 'rohanalexbimal/casmi26-v9-tims-v1',
        'licenses': [{'name': 'CC0-1.0'}],
    }
    (EXP / 'dataset-metadata.json').write_text(json.dumps(meta_ds, indent=2), encoding='utf-8')
    r_v = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'version', '-p', str(EXP),
                          '-m', f'Bundle V9 timsTOF NP ckpts (+{BEST_PATH.name}, sel={best_sel:.4f})'], capture_output=True, text=True)
    if r_v.returncode != 0:
        r_c = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'create', '-p', str(EXP)],
                             capture_output=True, text=True)
        print(f'[KAGGLE CREATE] rc={r_c.returncode} | {r_c.stdout.strip()} {r_c.stderr.strip()}', flush=True)
    else:
        print(f'[KAGGLE VERSION] rc={r_v.returncode} | {r_v.stdout.strip()}', flush=True)

print(f'\n[V9 TIMS FT DONE in {(time.time()-T0)/60:.1f}m!]', flush=True)
