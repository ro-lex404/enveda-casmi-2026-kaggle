# -*- coding: utf-8 -*-
"""
colab_23_v24b_final5_ablation.py
================================
Ultra-fast (~1 min on Colab CPU/GPU) 100% Zero-Leak Ablation directly on top of
EXACT `V24-B` (`0.541` PB) using ALL 16 already-cached models on Google Drive
(`/content/drive/MyDrive/casmi26_offline_val/`):
  - `4H-ICEBERG` (zero-leak 3H: msg + tims_cv + pure_cv)
  - `GLACIER`
  - `V10-FwdFrag` (zero-leak CV + optional tims_cv if cached/GPU available)
  - `V9`, `V7-CP`, `V11` (zero-leak CV)
  - `DreaMS v1` (2-Fold), `DreaMS v2` (Balanced NP CV)
  - `Neon17` (8 orthogonal self-trained architectures)

Tests pure 1-variable upgrades directly on top of Exact `V24-B` (`0.541`) to pick
the 5 highest-ROI, highest-precision final Kaggle submissions for Dec 14:
  Group A: Add `Neon17` as 9th voter (and 10-voter SPEC4+GRAPH4) in `Arm 'b'` + Neon17-First `L[1:5]`
  Group B: Pure 1-var `Arm 'b'` threshold / rank-window (`rk<=5/7/8`, `vfrac`, `tau`) sweeps
  Group C: Pure 1-var `Arm 'bw'` high-margin weak-group R1 unlock (8-voter vs 9-voter)
  Group D: Pure 1-var `Arm 'a'` NEG/ICE-blind upgrade adding `DM2` + `Neon17` (Same-FM guarded)
  Group E: Pure 1-var `KEEP1=True` 16-Architecture Ranks 2-25 Super-Fusion (ZERO Rank-1 moves!)
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

t0 = time.time()
if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
LOCAL = Path('/content/holdout_250_lab')
VAL_DIR = LOCAL / 'val396'
if not (VAL_DIR / 'val_truth.json').is_file():
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
         '-d', 'rohanalexbimal/casmi26-offline-val396-cache-v1', '-p', str(VAL_DIR), '--unzip'],
        check=True,
    )

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors as rdmd
    from rdkit.Chem.MolStandardize import rdMolStandardize
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'], check=True)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors as rdmd
    from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')

VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))
GL_OUT = json.loads((VAL_DIR / 'gl_out.json').read_text(encoding='utf-8'))
ALL_MIDS = sorted(VAL_TRUTH.keys())
BASE_TOP25 = {m: list(dict.fromkeys(E004['prefusion'].get(m, [])[:25])) for m in ALL_MIDS}

_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(64)
_TAUT.SetMaxTransforms(64)
_KC = {}


def ik_fm(smi):
    if smi in _KC:
        return _KC[smi]
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    if m is None:
        _KC[smi] = ('', '')
        return ('', '')
    fm = rdmd.CalcMolFormula(m)
    try:
        mt = _TAUT.Canonicalize(m)
    except Exception:
        mt = m
    Chem.RemoveStereochemistry(mt)
    k = Chem.MolToInchiKey(mt)[:14]
    _KC[smi] = (k, fm)
    return (k, fm)


TKEY = {m: ik_fm(VAL_TRUTH[m]['smiles'])[0] for m in ALL_MIDS}
SLICES = {
    'ALL':     ALL_MIDS,
    'timsNP':  [m for m in ALL_MIDS if VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')],
    'timsPOS': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and VAL_TRUTH[m].get('has_pos')],
    'timsNEG': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and not VAL_TRUTH[m].get('has_pos')],
    'Fold0':   [m for m in ALL_MIDS if not (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_'))],
    'NEG_ALL': [m for m in ALL_MIDS if not VAL_TRUTH[m].get('has_pos')],
}

# Load all 16 cached zero-leak models from Drive!
JN = torch.load(str(DRIVE_V / 'jnliang_val396_scores_ZEROLK_v2.pt'), map_location='cpu', weights_only=False)
V10, V9, CP, V11 = JN['v10'], JN['v9'], JN['cp'], JN['v11']
ICE_PK = torch.load(str(DRIVE_V / 'timstof_iceberg_val396_v1.pt'), map_location='cpu', weights_only=False)
DM1 = torch.load(str(DRIVE_V / 'dreams_2fold_phase2_v1.pt'), map_location='cpu', weights_only=False)['dm2_cos']
_dm2_raw = torch.load(str(DRIVE_V / 'dreams_v2_balnp_val396_v1.pt'), map_location='cpu', weights_only=False)
DM2 = _dm2_raw['scores'] if isinstance(_dm2_raw, dict) and 'scores' in _dm2_raw else _dm2_raw
NEON_PK = torch.load(str(DRIVE_V / 'neon17_8arch_val396_v1.pt'), map_location='cpu', weights_only=False)
NEON_MODS = NEON_PK['models']

# Optional: blend in zero-leak V10-timsNP CV if cached on Drive
_v10t_p = DRIVE_V / 'v10_tims_cv_val396_v1.pt'
if _v10t_p.is_file():
    _v10t = torch.load(str(_v10t_p), map_location='cpu', weights_only=False)
    _v10t_d = _v10t['scores'] if isinstance(_v10t, dict) and 'scores' in _v10t else _v10t
    V10_BL = {}
    for m in ALL_MIDS:
        d0, d1 = V10.get(m, {}), _v10t_d.get(m, {})
        smis = set(d0) | set(d1)
        if smis:
            V10_BL[m] = {s: (0.5 * d0[s] + 0.5 * d1[s] if (s in d0 and s in d1) else d0.get(s, d1.get(s))) for s in smis}
    V10 = V10_BL
    print('[LOADED] V10 = 50/50 V10_CV + V10_tims_cv', flush=True)

ICE_3H = {}
for m in ALL_MIDS:
    d0, d1, d2 = ICE_PK['msg_all'].get(m, {}), ICE_PK['tims_cv'].get(m, {}), ICE_PK['pure_cv'].get(m, {})
    smis = set(d0) | set(d1) | set(d2)
    if not smis:
        continue
    dm = {}
    for s in smis:
        num = den = 0.0
        if s in d0: num += 0.50 * d0[s]; den += 0.50
        if s in d1: num += 0.25 * d1[s]; den += 0.25
        if s in d2: num += 0.25 * d2[s]; den += 0.25
        if den > 0:
            dm[s] = num / den
    if dm:
        ICE_3H[m] = dm


def _z(L, d):
    arr = np.array([float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in L], dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() < 2 or float(np.std(arr[ok])) < 1e-9:
        return {}
    mu, sd = float(np.mean(arr[ok])), float(np.std(arr[ok]))
    return {s: (float(v) - mu) / sd for s, v, o in zip(L, arr, ok) if o}


def _blend_dicts(weights_dicts):
    out = {}
    for m in ALL_MIDS:
        L = BASE_TOP25[m]
        zs = [(_z(L, d.get(m, {})), w) for d, w in weights_dicts]
        dm = {}
        for s in L:
            num = den = 0.0
            for zm, w in zs:
                if s in zm:
                    num += w * zm[s]; den += w
            if den > 0:
                dm[s] = num / den
        if dm:
            out[m] = dm
    return out


NEON_WEIGHTS = {
    'em_fpformer': 0.19, 'specconv': 0.15, 'cross_attn': 0.10, 'isoset_crossattn': 0.07,
    'molgraph_2d': 0.07, 'atompeak_bridge': 0.11, 'fragdiff_emformer': 0.21, 'fragdiff_bridge': 0.10,
}
NEON_ALL8 = _blend_dicts([(NEON_MODS[nm], w) for nm, w in NEON_WEIGHTS.items() if nm in NEON_MODS])
NEON_SPEC4 = _blend_dicts([(NEON_MODS[nm], w) for nm, w in [('em_fpformer', 0.29), ('specconv', 0.23), ('fragdiff_emformer', 0.32), ('fragdiff_bridge', 0.16)] if nm in NEON_MODS])
NEON_GRAPH4 = _blend_dicts([(NEON_MODS[nm], w) for nm, w in [('cross_attn', 0.29), ('isoset_crossattn', 0.20), ('molgraph_2d', 0.20), ('atompeak_bridge', 0.31)] if nm in NEON_MODS])
DM_BLEND = _blend_dicts([(DM1, 0.50), (DM2, 0.50)])

print(f'[ALL 16 MODELS LOADED in {time.time()-t0:.1f}s] timsNP={len(SLICES["timsNP"])} (POS={len(SLICES["timsPOS"])}, NEG={len(SLICES["timsNEG"])}) | Fold0={len(SLICES["Fold0"])}', flush=True)


# ── Exact Neon17 KEEP1=True Ranks 2-25 Overlay (matching V24-B Cell 41) ──
def apply_keep1_ranks2to25(lists_in, mode='neon17_v24b', alpha_jn=0.45, w_all16=0.0):
    out = {}
    for m in ALL_MIDS:
        L = list(lists_in[m])
        if len(L) < 3:
            out[m] = L; continue
        # Compute fused score for L[1:] matching Neon17's z(neon) + alpha_jn*z(jn4) + RRF prior!
        zn = _z(L, NEON_ALL8.get(m, {}))
        zv10 = _z(L, V10.get(m, {})); zv9 = _z(L, V9.get(m, {}))
        zcp = _z(L, CP.get(m, {})); zv11 = _z(L, V11.get(m, {}))
        zice = _z(L, ICE_3H.get(m, {})); zgl = _z(L, GL_OUT.get(m, {}))
        zdm1 = _z(L, DM1.get(m, {})); zdm2 = _z(L, DM2.get(m, {}))

        rest = L[1:]
        scored = []
        for r_idx, s in enumerate(rest, 2):
            # JN4 weighted average
            jn_n = jn_d = 0.0
            for zm, w in ((zv10, 0.42), (zv9, 0.22), (zcp, 0.18), (zv11, 0.18)):
                if s in zm: jn_n += w * zm[s]; jn_d += w
            jn_v = (jn_n / jn_d) if jn_d > 0 else 0.0
            n_v = zn.get(s, 0.0)
            base_f = (1.0 - alpha_jn) * n_v + alpha_jn * jn_v

            if mode == 'all16_super':
                # Add orthogonal 4H-ICE + GL + DM1 + DM2 into Ranks 2-25!
                ex_n = ex_d = 0.0
                for zm, w in ((zice, 0.36), (zgl, 0.26), (zdm1, 0.18), (zdm2, 0.20)):
                    if s in zm: ex_n += w * zm[s]; ex_d += w
                ex_v = (ex_n / ex_d) if ex_d > 0 else base_f
                comb_f = (1.0 - w_all16) * base_f + w_all16 * ex_v
            else:
                comb_f = base_f

            # Preserve mild rank prior (matching rrf_alpha=0.25)
            prior = 1.0 / (r_idx + 12.0)
            scored.append((comb_f + 4.0 * prior, -r_idx, s))
        scored.sort(reverse=True)
        out[m] = [L[0]] + [x[2] for x in scored]
    return out


# ── Exact V24-B Arm 'a' + Arm 'b' Simulator ──
def run_v24b_variant(
    voters_b,              # list of (dict, weight)
    vfrac_b=0.80,
    tau_sf=0.85,
    tau_cf=1.00,
    max_rk=5,
    cap_b=25,
    min_voters=4,
    arma_mode='v24b_5v',   # 'v24b_5v' | '6v_neon_unanim' | '6v_neon_5of6' | '7v_split_unanim'
    neon_first=False,
    keep1_mode='neon17_v24b',
    alpha_jn=0.45,
    w_all16=0.0,
):
    cur = {m: list(BASE_TOP25[m]) for m in ALL_MIDS}
    if neon_first:
        cur = apply_keep1_ranks2to25(cur, mode=keep1_mode, alpha_jn=alpha_jn, w_all16=w_all16)

    # 1) Arm 'a' (ICE-blind / NEG lists)
    arma_picks = []
    for m in ALL_MIDS:
        L = cur[m]
        if len(L) < 2:
            continue
        di, dg = ICE_3H.get(m) or {}, GL_OUT.get(m) or {}
        if any(v is not None for v in di.values()) or any(v is not None for v in dg.values()):
            continue
        lead = L[0]; kl, fl = ik_fm(lead)
        if not kl:
            continue
        if arma_mode == 'v24b_5v':
            mods_a = [(V10, 0.34), (V9, 0.15), (CP, 0.13), (V11, 0.10), (DM_BLEND, 0.28)]
            min_vf_a, tau_a = 1.0, 0.0
        elif arma_mode == '6v_neon_unanim':
            mods_a = [(V10, 0.28), (V9, 0.12), (CP, 0.10), (V11, 0.08), (DM_BLEND, 0.22), (NEON_ALL8, 0.20)]
            min_vf_a, tau_a = 1.0, 0.0
        elif arma_mode == '6v_neon_5of6':
            mods_a = [(V10, 0.28), (V9, 0.12), (CP, 0.10), (V11, 0.08), (DM_BLEND, 0.22), (NEON_ALL8, 0.20)]
            min_vf_a, tau_a = 0.83, 0.90
        else:  # '7v_split_unanim'
            mods_a = [(V10, 0.26), (V9, 0.11), (CP, 0.10), (V11, 0.08), (DM1, 0.12), (DM2, 0.13), (NEON_ALL8, 0.20)]
            min_vf_a, tau_a = 0.85, 0.70

        Z_a = [(_z(L, d.get(m, {})), w) for d, w in mods_a]
        cands = []
        for c in L[1:min(len(L), 10)]:
            kc, fc = ik_fm(c)
            if not kc or kc == kl or not (fl and fc and fc == fl):
                continue
            dzs, ws = [], []
            for zm, w in Z_a:
                if c in zm and lead in zm:
                    dzs.append(zm[c] - zm[lead]); ws.append(w)
            if len(dzs) < 4:
                continue
            vf = sum(1 for x in dzs if x > 0.0) / len(dzs)
            fus = sum(w * dz for w, dz in zip(ws, dzs)) / sum(ws)
            if vf >= min_vf_a and fus >= tau_a:
                cands.append((fus, vf, c))
        if cands:
            cands.sort(reverse=True)
            arma_picks.append((cands[0][0], m, cands[0][2]))
    arma_picks.sort(reverse=True)
    swapped = set()
    for _, m, chal in arma_picks[:15]:
        L = cur[m]
        cur[m] = [chal] + [s for s in L if s != chal]
        swapped.add(m)

    # 2) Arm 'b' (ICE/GL covered lists)
    armb_picks = []
    for m in ALL_MIDS:
        if m in swapped:
            continue
        L = cur[m]
        if len(L) < 2:
            continue
        di, dg = ICE_3H.get(m) or {}, GL_OUT.get(m) or {}
        if not (any(v is not None for v in di.values()) or any(v is not None for v in dg.values())):
            continue
        lead = L[0]; kl, fl = ik_fm(lead)
        if not kl:
            continue
        Z_b = [(_z(L, d.get(m, {})), w) for d, w in voters_b]
        cands = []
        for c in L[1:min(len(L), max_rk)]:
            kc, fc = ik_fm(c)
            if not kc or kc == kl:
                continue
            is_sf = bool(fl and fc and fc == fl)
            dzs, ws = [], []
            for zm, w in Z_b:
                if c in zm and lead in zm:
                    dzs.append(zm[c] - zm[lead]); ws.append(w)
            if len(dzs) < min_voters:
                continue
            vf = sum(1 for x in dzs if x > 0.0) / len(dzs)
            fus = sum(w * dz for w, dz in zip(ws, dzs)) / sum(ws)
            req = tau_sf if is_sf else tau_cf
            if vf >= vfrac_b and fus >= req:
                cands.append((fus, vf, c))
        if cands:
            cands.sort(reverse=True)
            armb_picks.append((cands[0][0], cands[0][1], m, cands[0][2]))
    armb_picks.sort(reverse=True)
    for _, _, m, chal in armb_picks[:cap_b]:
        L = cur[m]
        cur[m] = [chal] + [s for s in L if s != chal]

    if not neon_first:
        cur = apply_keep1_ranks2to25(cur, mode=keep1_mode, alpha_jn=alpha_jn, w_all16=w_all16)
    return cur, len(arma_picks[:15]), len(armb_picks[:cap_b])


def score_lists(lists_by_mid):
    rr, r1 = {}, {}
    for m in ALL_MIDS:
        tk = TKEY[m]; seen = set(); pos = 0; hit = 0.0; is_r1 = 0
        for s in lists_by_mid[m][:25]:
            k = ik_fm(s)[0]
            if not k or k in seen: continue
            seen.add(k); pos += 1
            if k == tk:
                hit = 1.0 / pos; is_r1 = int(pos == 1); break
        rr[m] = hit; r1[m] = is_r1
    return rr, r1


RNG = np.random.default_rng(20261214)


def compare(name, lists_cand, rr_base, r1_base, n_a, n_b):
    rr, r1 = score_lists(lists_cand)
    parts = []
    for sn in ('timsNP', 'ALL', 'Fold0', 'NEG_ALL'):
        ms = SLICES[sn]
        d = np.array([rr[m] - rr_base[m] for m in ms])
        w = int((d > 1e-9).sum()); l = int((d < -1e-9).sum())
        r1w = sum(1 for m in ms if r1[m] == 1 and r1_base[m] == 0)
        r1l = sum(1 for m in ms if r1[m] == 0 and r1_base[m] == 1)
        if sn == 'timsNP':
            bs = d[RNG.integers(0, len(d), size=(4000, len(d)))].mean(axis=1)
            p_pos = float((bs > 0).mean())
            parts.append(f'timsNP={np.mean([rr[m] for m in ms]):.5f}({d.mean():+.5f},P={p_pos:.2f},R1:{r1w}W/{r1l}L)')
        elif sn == 'ALL':
            parts.append(f'ALL={np.mean([rr[m] for m in ms]):.5f}({d.mean():+.5f},W/L={w}/{l})')
        else:
            parts.append(f'{sn}={d.mean():+.5f}({r1w}W/{r1l}L)')
    print(f'{name:40s} [a={n_a:2d},b={n_b:2d}] | ' + ' | '.join(parts), flush=True)


V8 = [(ICE_3H, 0.24), (GL_OUT, 0.20), (V10, 0.17), (V9, 0.08), (CP, 0.08), (V11, 0.07), (DM1, 0.07), (DM2, 0.09)]
V9_N17 = [(ICE_3H, 0.20), (GL_OUT, 0.16), (V10, 0.15), (V9, 0.07), (CP, 0.07), (V11, 0.06), (DM1, 0.06), (DM2, 0.07), (NEON_ALL8, 0.16)]
V10_N17 = [(ICE_3H, 0.19), (GL_OUT, 0.15), (V10, 0.14), (V9, 0.07), (CP, 0.06), (V11, 0.06), (DM1, 0.06), (DM2, 0.07), (NEON_SPEC4, 0.10), (NEON_GRAPH4, 0.10)]

base_l, ba, bb = run_v24b_variant(V8, vfrac_b=0.80, tau_sf=0.85, tau_cf=1.00, max_rk=5, cap_b=25)
rr_b, r1_b = score_lists(base_l)
rr_raw, _ = score_lists(BASE_TOP25)
print('\n' + '=' * 128)
print(f'[RAW E004    ] ALL={np.mean([rr_raw[m] for m in SLICES["ALL"]]):.5f} | timsNP={np.mean([rr_raw[m] for m in SLICES["timsNP"]]):.5f} | Fold0={np.mean([rr_raw[m] for m in SLICES["Fold0"]]):.5f} | NEG={np.mean([rr_raw[m] for m in SLICES["NEG_ALL"]]):.5f}')
print(f'[EXACT V24-B ] ALL={np.mean([rr_b[m] for m in SLICES["ALL"]]):.5f} | timsNP={np.mean([rr_b[m] for m in SLICES["timsNP"]]):.5f} | Fold0={np.mean([rr_b[m] for m in SLICES["Fold0"]]):.5f} | NEG={np.mean([rr_b[m] for m in SLICES["NEG_ALL"]]):.5f} (a={ba}, b={bb})')
print('=' * 128, flush=True)

EXPS = [
    # Group A: Neon17 in Arm 'b' (9-voter / 10-voter / Neon17-First!)
    ('A1: 9V+Neon17 (8/9 vf>=0.80 rk<=5)',       dict(voters_b=V9_N17, vfrac_b=0.80, tau_sf=0.85, tau_cf=1.00, max_rk=5, cap_b=25)),
    ('A2: 9V+Neon17 (7/9 vf>=0.77 rk<=5)',       dict(voters_b=V9_N17, vfrac_b=0.77, tau_sf=0.85, tau_cf=1.00, max_rk=5, cap_b=25)),
    ('A3: 9V+Neon17 (7/9 vf>=0.77 tau=.95/1.1)', dict(voters_b=V9_N17, vfrac_b=0.77, tau_sf=0.95, tau_cf=1.10, max_rk=5, cap_b=35)),
    ('A4: 9V+Neon17 (7/9 vf>=0.77 rk<=8 cap40)', dict(voters_b=V9_N17, vfrac_b=0.77, tau_sf=0.90, tau_cf=1.05, max_rk=8, cap_b=40)),
    ('A5: Neon17-First + 9V (8/9 vf>=0.80)',     dict(voters_b=V9_N17, vfrac_b=0.80, tau_sf=0.85, tau_cf=1.00, max_rk=5, cap_b=25, neon_first=True)),
    ('A6: Neon17-First + 9V (7/9 vf>=0.77)',     dict(voters_b=V9_N17, vfrac_b=0.77, tau_sf=0.85, tau_cf=1.00, max_rk=5, cap_b=30, neon_first=True)),
    ('A7: 10V+NeonSplit (8/10 vf>=0.80 rk<=5)',  dict(voters_b=V10_N17, vfrac_b=0.80, tau_sf=0.85, tau_cf=1.00, max_rk=5, cap_b=30)),
    ('A8: 10V+NeonSplit (8/10 vf>=0.80 rk<=8)',  dict(voters_b=V10_N17, vfrac_b=0.80, tau_sf=0.90, tau_cf=1.05, max_rk=8, cap_b=35)),

    # Group B: Pure 1-Var 8-Voter Arm 'b' Threshold / Window Tuning on V24-B
    ('B1: 8V rk<=8 (same vf=0.80 tau=.85/1.0)',  dict(voters_b=V8, vfrac_b=0.80, tau_sf=0.85, tau_cf=1.00, max_rk=8, cap_b=35)),
    ('B2: 8V 6/8 (vf=0.75 tau=0.95/1.10 rk<=5)', dict(voters_b=V8, vfrac_b=0.75, tau_sf=0.95, tau_cf=1.10, max_rk=5, cap_b=35)),
    ('B3: 8V 6/8 (vf=0.75 tau=1.05/1.20 rk<=5)', dict(voters_b=V8, vfrac_b=0.75, tau_sf=1.05, tau_cf=1.20, max_rk=5, cap_b=35)),
    ('B4: 8V 7/8 (vf=0.80 tau=0.75/0.90 rk<=5)', dict(voters_b=V8, vfrac_b=0.80, tau_sf=0.75, tau_cf=0.90, max_rk=5, cap_b=35)),
    ('B5: 8V 7/8 (vf=0.80 tau=0.75/0.90 rk<=8)', dict(voters_b=V8, vfrac_b=0.80, tau_sf=0.75, tau_cf=0.90, max_rk=8, cap_b=40)),
    ('B6: 8V 7/8 (vf=0.80 tau=0.85/1.00 cap40)', dict(voters_b=V8, vfrac_b=0.80, tau_sf=0.85, tau_cf=1.00, max_rk=5, cap_b=40)),

    # Group C: High-Margin Weak-Group Proxy (`tau=1.20-1.45` precision audit on ALL timsNP!)
    ('C1: 8V ultra-high (vf=0.80 tau=1.35)',     dict(voters_b=V8, vfrac_b=0.80, tau_sf=1.35, tau_cf=1.35, max_rk=5, cap_b=25)),
    ('C2: 9V+Neon17 ultra-high (8/9 tau=1.20)',  dict(voters_b=V9_N17, vfrac_b=0.85, tau_sf=1.20, tau_cf=1.20, max_rk=5, cap_b=25)),
    ('C3: 9V+Neon17 ultra-high (7/9 tau=1.35)',  dict(voters_b=V9_N17, vfrac_b=0.77, tau_sf=1.35, tau_cf=1.35, max_rk=5, cap_b=25)),

    # Group D: Arm 'a' NEG/ICE-blind upgrades (Same-FM ONLY!)
    ('D1: ArmA 6V+Neon17 Unanimous (SameFM)',    dict(voters_b=V8, arma_mode='6v_neon_unanim')),
    ('D2: ArmA 6V+Neon17 5/6 tau=0.90 (SameFM)', dict(voters_b=V8, arma_mode='6v_neon_5of6')),
    ('D3: ArmA 7V+DMsplit+Neon17 6/7 tau=0.70',  dict(voters_b=V8, arma_mode='7v_split_unanim')),

    # Group E: 16-Architecture KEEP1=True Ranks 2-25 Super-Fusion (ZERO Rank-1 moves!)
    ('E1: KEEP1 All-16 Ranks 2-25 (w_ex=0.25)',  dict(voters_b=V8, keep1_mode='all16_super', w_all16=0.25)),
    ('E2: KEEP1 All-16 Ranks 2-25 (w_ex=0.35)',  dict(voters_b=V8, keep1_mode='all16_super', w_all16=0.35)),
    ('E3: KEEP1 All-16 Ranks 2-25 (w_ex=0.45)',  dict(voters_b=V8, keep1_mode='all16_super', w_all16=0.45)),
    ('E4: KEEP1 Neon17 alpha_jn=0.55',           dict(voters_b=V8, alpha_jn=0.55)),
    ('E5: KEEP1 Neon17 alpha_jn=0.35',           dict(voters_b=V8, alpha_jn=0.35)),
    ('E6: Neon17-First + All16 KEEP1 + 9V 8/9',  dict(voters_b=V9_N17, vfrac_b=0.80, tau_sf=0.85, tau_cf=1.00, max_rk=5, cap_b=25, neon_first=True, keep1_mode='all16_super', w_all16=0.35)),
]

for lbl, kw in EXPS:
    lc, na, nb = run_v24b_variant(**kw)
    compare(lbl, lc, rr_b, r1_b, na, nb)

print(f'\n[ALL DONE in {time.time()-t0:.1f}s]', flush=True)
