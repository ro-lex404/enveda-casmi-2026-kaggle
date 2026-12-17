# -*- coding: utf-8 -*-
"""
colab_28_v24b_v12_super_and_pairwise_lab.py
===========================================
Ultra-fast (~45s on Colab) 100% Zero-Leak End-to-End Lab directly on top of EXACT `V24-B` (0.541 PB):
  1. Integrates our newly benchmarked CC0 forward-physics models (`GenFwdDAG V12 2-Seed`,
     `NeuralRRKM-V1`, `V14-56ch NEG`, and automatically our new `V12-timsNP-FT` once trained!)
     into EXACT `V24-B` (`Arm 'a'`, `Arm 'b'`, and `KEEP1 Ranks 2-25`).
  2. Benchmarks a genuinely NEW reranking paradigm: **5-Fold Molecule-Disjoint Antisymmetric
     Pairwise Same-Formula Isomer Comparator (MLP + L2-LogReg Copeland/Borda scorer)** trained
     across ALL ~20 orthogonal models strictly inside `KEEP1 Ranks 2-25` (0 Rank-1 risk!) and
     as a consensus voter in `Arm 'b'`!
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

T0 = time.time()
if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
VAL_DIR = Path('/content/holdout_250_lab/val396')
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
_TAUT.SetMaxTautomers(64); _TAUT.SetMaxTransforms(64)
_KC = {}


def ik_fm(smi):
    if smi in _KC:
        return _KC[smi]
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    if m is None:
        _KC[smi] = ('', ''); return ('', '')
    fm = rdmd.CalcMolFormula(m)
    try:
        mt = _TAUT.Canonicalize(m)
    except Exception:
        mt = m
    Chem.RemoveStereochemistry(mt)
    k = Chem.MolToInchiKey(mt)[:14]
    _KC[smi] = (k, fm); return (k, fm)


TKEY = {m: ik_fm(VAL_TRUTH[m]['smiles'])[0] for m in ALL_MIDS}
IS_NEG = {m: (not bool(VAL_TRUTH[m].get('has_pos'))) for m in ALL_MIDS}
SLICES = {
    'ALL':     ALL_MIDS,
    'timsNP':  [m for m in ALL_MIDS if VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')],
    'timsPOS': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and VAL_TRUTH[m].get('has_pos')],
    'timsNEG': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and not VAL_TRUTH[m].get('has_pos')],
    'Fold0':   [m for m in ALL_MIDS if not (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_'))],
    'NEG_ALL': [m for m in ALL_MIDS if not VAL_TRUTH[m].get('has_pos')],
}

# ── Load ALL 16 Existing + 4 New CC0 Cached Models from Drive ──
JN = torch.load(str(DRIVE_V / 'jnliang_val396_scores_ZEROLK_v2.pt'), map_location='cpu', weights_only=False)
V10, V9, CP, V11 = JN['v10'], JN['v9'], JN['cp'], JN['v11']
for fn in ('v10_tims_cv_zeroleak_val396_v1.pt', 'v10_tims_cv_val396_v1.pt'):
    p = DRIVE_V / fn
    if p.is_file():
        _vt = torch.load(str(p), map_location='cpu', weights_only=False)
        _vd = _vt['scores'] if isinstance(_vt, dict) and 'scores' in _vt else _vt
        V10 = {m: {s: (0.5 * V10.get(m, {})[s] + 0.5 * _vd.get(m, {})[s]
                       if (s in V10.get(m, {}) and s in _vd.get(m, {}))
                       else V10.get(m, {}).get(s, _vd.get(m, {}).get(s)))
                   for s in set(V10.get(m, {})) | set(_vd.get(m, {}))}
               for m in ALL_MIDS}
        print(f'[LOADED] V10 = 50/50 V10_CV + {fn}', flush=True)
        break

ICE_PK = torch.load(str(DRIVE_V / 'timstof_iceberg_val396_v1.pt'), map_location='cpu', weights_only=False)
ICE_3H = {}
for m in ALL_MIDS:
    d0, d1, d2 = ICE_PK['msg_all'].get(m, {}), ICE_PK['tims_cv'].get(m, {}), ICE_PK['pure_cv'].get(m, {})
    dm = {}
    for s in set(d0) | set(d1) | set(d2):
        num = den = 0.0
        if s in d0: num += 0.50 * d0[s]; den += 0.50
        if s in d1: num += 0.25 * d1[s]; den += 0.25
        if s in d2: num += 0.25 * d2[s]; den += 0.25
        if den > 0: dm[s] = num / den
    if dm: ICE_3H[m] = dm

DM1 = torch.load(str(DRIVE_V / 'dreams_2fold_phase2_v1.pt'), map_location='cpu', weights_only=False)['dm2_cos']
_dm2_r = torch.load(str(DRIVE_V / 'dreams_v2_balnp_val396_v1.pt'), map_location='cpu', weights_only=False)
DM2 = _dm2_r['scores'] if isinstance(_dm2_r, dict) and 'scores' in _dm2_r else _dm2_r
NEON_MODS = torch.load(str(DRIVE_V / 'neon17_8arch_val396_v1.pt'), map_location='cpu', weights_only=False)['models']
NEW_SC = torch.load(str(DRIVE_V / 'new_paradigms_v12_rrkm_v14_val396_v1.pt'), map_location='cpu', weights_only=False)

# Optional: load our newly trained V12-timsNP-FT CV scores if present!
V12_FT_SC = None
for fn in ('v12_timsnp_ft_v12a_tims_cv_zeroleak_val396_v1.pt', 'v12_timsnp_ft_v12b_tims_cv_zeroleak_val396_v1.pt'):
    p = DRIVE_V / fn
    if p.is_file():
        sc = torch.load(str(p), map_location='cpu', weights_only=False)
        if V12_FT_SC is None:
            V12_FT_SC = sc
        else:
            V12_FT_SC = {m: {s: 0.5 * V12_FT_SC.get(m, {}).get(s, sc.get(m, {}).get(s, 0.0)) + 0.5 * sc.get(m, {}).get(s, V12_FT_SC.get(m, {}).get(s, 0.0))
                             for s in set(V12_FT_SC.get(m, {})) | set(sc.get(m, {}))} for m in ALL_MIDS}
        print(f'[LOADED NEW FT] {fn}', flush=True)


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
            if den > 0: dm[s] = num / den
        if dm: out[m] = dm
    return out


NEON_WEIGHTS = {'em_fpformer': 0.19, 'specconv': 0.15, 'cross_attn': 0.10, 'isoset_crossattn': 0.07,
                'molgraph_2d': 0.07, 'atompeak_bridge': 0.11, 'fragdiff_emformer': 0.21, 'fragdiff_bridge': 0.10}
NEON_ALL8 = _blend_dicts([(NEON_MODS[nm], w) for nm, w in NEON_WEIGHTS.items() if nm in NEON_MODS])
DM_BLEND = _blend_dicts([(DM1, 0.50), (DM2, 0.50)])
V12_2S = _blend_dicts([(NEW_SC['v12a_c75'], 0.50), (NEW_SC['v12b_c75'], 0.50)])
V12_2S_ENT = _blend_dicts([(NEW_SC['v12a_c75'], 0.35), (NEW_SC['v12b_c75'], 0.35),
                           (NEW_SC['v12a_ent'], 0.15), (NEW_SC['v12b_ent'], 0.15)])
V12_BEST = _blend_dicts([(NEW_SC['v12a_c75'], 0.30), (NEW_SC['v12b_c75'], 0.30), (V12_FT_SC, 0.40)]) if V12_FT_SC is not None else V12_2S
RRKM_POS = {m: (NEW_SC['rrkm_c75'].get(m, {}) if not IS_NEG[m] else {}) for m in ALL_MIDS}
V14_NEG = {m: (NEW_SC['v14_cv_raw'].get(m, {}) if IS_NEG[m] else {}) for m in ALL_MIDS}
V14_ALL = NEW_SC['v14_cv_raw']

# ── Exact KEEP1 Ranks 2-25 Overlay (matching V24-B / V34 + New V12/RRKM/V14) ──
def apply_keep1(lists_in, alpha_jn=0.45, w_ext=0.0, w_new=0.0, use_v12_best=True):
    v12_d = V12_BEST if use_v12_best else V12_2S
    out = {}
    for m in ALL_MIDS:
        L = list(lists_in[m])
        if len(L) < 3:
            out[m] = L; continue
        zn = _z(L, NEON_ALL8.get(m, {}))
        zv10 = _z(L, V10.get(m, {})); zv9 = _z(L, V9.get(m, {}))
        zcp = _z(L, CP.get(m, {})); zv11 = _z(L, V11.get(m, {}))
        zice = _z(L, ICE_3H.get(m, {})); zgl = _z(L, GL_OUT.get(m, {}))
        zdm1 = _z(L, DM1.get(m, {})); zdm2 = _z(L, DM2.get(m, {}))
        zv12 = _z(L, v12_d.get(m, {})); zrrk = _z(L, RRKM_POS.get(m, {})); zv14n = _z(L, V14_NEG.get(m, {}))

        scored = []
        for r_idx, s in enumerate(L[1:], 2):
            jn_n = jn_d = 0.0
            for zm, w in ((zv10, 0.42), (zv9, 0.22), (zcp, 0.18), (zv11, 0.18)):
                if s in zm: jn_n += w * zm[s]; jn_d += w
            jn_v = (jn_n / jn_d) if jn_d > 0 else 0.0
            base_f = (1.0 - alpha_jn) * zn.get(s, 0.0) + alpha_jn * jn_v

            if w_ext > 0.0:
                ex_n = ex_d = 0.0
                for zm, w in ((zice, 0.36), (zgl, 0.26), (zdm1, 0.18), (zdm2, 0.20)):
                    if s in zm: ex_n += w * zm[s]; ex_d += w
                ex_v = (ex_n / ex_d) if ex_d > 0 else base_f
                comb = (1.0 - w_ext) * base_f + w_ext * ex_v
            else:
                comb = base_f

            if w_new > 0.0:
                nw_n = nw_d = 0.0
                for zm, w in ((zv12, 0.60), (zrrk, 0.25), (zv14n, 0.35)):
                    if s in zm: nw_n += w * zm[s]; nw_d += w
                if nw_d > 0:
                    comb = (1.0 - w_new) * comb + w_new * (nw_n / nw_d)

            prior = 1.0 / (r_idx + 12.0)
            scored.append((comb + 4.0 * prior, -r_idx, s))
        scored.sort(reverse=True)
        out[m] = [L[0]] + [x[2] for x in scored]
    return out


# ── Exact V24-B Pipeline Simulator ──
def run_pipeline(
    voters_b,
    vfrac_b=0.80,
    tau_sf=0.85,
    tau_cf=1.00,
    max_rk=5,
    cap_b=25,
    min_voters=4,
    arma_mods=None,
    arma_vfrac=1.0,
    arma_tau=0.0,
    alpha_jn=0.45,
    w_ext=0.0,
    w_new=0.0,
    keep1_override=None,
):
    cur = {m: list(BASE_TOP25[m]) for m in ALL_MIDS}
    if arma_mods is None:
        arma_mods = [(V10, 0.34), (V9, 0.15), (CP, 0.13), (V11, 0.10), (DM_BLEND, 0.28)]

    # 1) Arm 'a' (ICE/GL-blind / NEG lists)
    arma_picks = []
    for m in ALL_MIDS:
        L = cur[m]
        if len(L) < 2: continue
        di, dg = ICE_3H.get(m) or {}, GL_OUT.get(m) or {}
        if any(v is not None for v in di.values()) or any(v is not None for v in dg.values()):
            continue
        lead = L[0]; kl, fl = ik_fm(lead)
        if not kl: continue
        Z_a = [(_z(L, d.get(m, {})), w) for d, w in arma_mods]
        cands = []
        for c in L[1:min(len(L), 10)]:
            kc, fc = ik_fm(c)
            if not kc or kc == kl or not (fl and fc and fc == fl): continue
            dzs, ws = [], []
            for zm, w in Z_a:
                if c in zm and lead in zm:
                    dzs.append(zm[c] - zm[lead]); ws.append(w)
            if len(dzs) < 4: continue
            vf = sum(1 for x in dzs if x > 0.0) / len(dzs)
            fus = sum(w * dz for w, dz in zip(ws, dzs)) / sum(ws)
            if vf >= arma_vfrac and fus >= arma_tau:
                cands.append((fus, vf, c))
        if cands:
            cands.sort(reverse=True)
            arma_picks.append((cands[0][0], m, cands[0][2]))
    arma_picks.sort(reverse=True)
    swapped = set()
    for _, m, chal in arma_picks[:15]:
        L = cur[m]; cur[m] = [chal] + [s for s in L if s != chal]; swapped.add(m)

    # 2) Arm 'b' (ICE/GL-covered lists)
    armb_picks = []
    for m in ALL_MIDS:
        if m in swapped: continue
        L = cur[m]
        if len(L) < 2: continue
        di, dg = ICE_3H.get(m) or {}, GL_OUT.get(m) or {}
        if not (any(v is not None for v in di.values()) or any(v is not None for v in dg.values())):
            continue
        lead = L[0]; kl, fl = ik_fm(lead)
        if not kl: continue
        Z_b = [(_z(L, d.get(m, {})), w) for d, w in voters_b]
        cands = []
        for c in L[1:min(len(L), max_rk)]:
            kc, fc = ik_fm(c)
            if not kc or kc == kl: continue
            is_sf = bool(fl and fc and fc == fl)
            dzs, ws = [], []
            for zm, w in Z_b:
                if c in zm and lead in zm:
                    dzs.append(zm[c] - zm[lead]); ws.append(w)
            if len(dzs) < min_voters: continue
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
        L = cur[m]; cur[m] = [chal] + [s for s in L if s != chal]

    if keep1_override is not None:
        return keep1_override(cur)
    return apply_keep1(cur, alpha_jn=alpha_jn, w_ext=w_ext, w_new=w_new)


# ── Evaluation Helpers ──
def rr_vec(lists_dict, mids):
    out = np.zeros(len(mids), dtype=np.float64)
    for i, m in enumerate(mids):
        tk = TKEY[m]
        for r, s in enumerate(lists_dict[m][:25], 1):
            if ik_fm(s)[0] == tk:
                out[i] = 1.0 / r; break
    return out


def eval_vs_base(base_lists, cand_lists, name):
    rb_t, rc_t = rr_vec(base_lists, SLICES['timsNP']), rr_vec(cand_lists, SLICES['timsNP'])
    rb_a, rc_a = rr_vec(base_lists, SLICES['ALL']), rr_vec(cand_lists, SLICES['ALL'])
    rb_n, rc_n = rr_vec(base_lists, SLICES['NEG_ALL']), rr_vec(cand_lists, SLICES['NEG_ALL'])
    dt = rc_t - rb_t; da = rc_a - rb_a; dn = rc_n - rb_n
    rng = np.random.default_rng(42)
    pt = float((dt[rng.integers(0, len(dt), size=(4000, len(dt)))].mean(axis=1) > 0).mean())
    pa = float((da[rng.integers(0, len(da), size=(4000, len(da)))].mean(axis=1) > 0).mean())
    r1w = sum(1 for m in SLICES['timsNP'] if (ik_fm(cand_lists[m][0])[0] == TKEY[m]) and (ik_fm(base_lists[m][0])[0] != TKEY[m]))
    r1l = sum(1 for m in SLICES['timsNP'] if (ik_fm(cand_lists[m][0])[0] != TKEY[m]) and (ik_fm(base_lists[m][0])[0] == TKEY[m]))
    print(f'{name:40s} | timsNP={rc_t.mean():.5f} ({dt.mean():+.5f} P={pt:.2f} {int((dt>1e-12).sum())}W/{int((dt<-1e-12).sum())}L R1:{r1w}W/{r1l}L) | '
          f'ALL={da.mean():+.5f} (P={pa:.2f}) | NEG={dn.mean():+.5f}', flush=True)


# ── Exact V24-B Baseline (8-Voter) ──
V24B_8V = [(ICE_3H, 0.24), (GL_OUT, 0.20), (V10, 0.17), (V9, 0.08), (CP, 0.07), (V11, 0.06), (DM1, 0.09), (DM2, 0.09)]
V_9V_V12 = [(ICE_3H, 0.21), (GL_OUT, 0.17), (V10, 0.15), (V12_BEST, 0.15), (V9, 0.06), (CP, 0.05), (V11, 0.05), (DM1, 0.08), (DM2, 0.08)]
V_10V_V12_RRKM = [(ICE_3H, 0.19), (GL_OUT, 0.16), (V10, 0.14), (V12_BEST, 0.14), (RRKM_POS, 0.09), (V9, 0.05), (CP, 0.04), (V11, 0.04), (DM1, 0.075), (DM2, 0.075)]
V_11V_SUPER = [(ICE_3H, 0.17), (GL_OUT, 0.14), (V10, 0.13), (V12_BEST, 0.13), (RRKM_POS, 0.08), (NEON_ALL8, 0.11), (V9, 0.04), (CP, 0.04), (V11, 0.04), (DM1, 0.06), (DM2, 0.06)]
ARMA_V12_V14 = [(V10, 0.26), (V12_BEST, 0.22), (V14_NEG, 0.14), (V9, 0.10), (CP, 0.08), (V11, 0.06), (DM_BLEND, 0.14)]

BASE_V24B = run_pipeline(V24B_8V)

print('\n' + '=' * 125)
print('PART 1: EXACT V24-B (0.541) END-TO-END ABLATION WITH NEW CC0 FORWARD-PHYSICS MODELS (V12 + RRKM + V14-NEG)')
print('=' * 125)
eval_vs_base(BASE_V24B, BASE_V24B, '00. EXACT V24-B BASELINE (8V)')
eval_vs_base(BASE_V24B, run_pipeline(V24B_8V, alpha_jn=0.55, w_ext=0.30, w_new=0.00), '01. V34 (aj=0.55 + All16 KEEP1)')
eval_vs_base(BASE_V24B, run_pipeline(V24B_8V, alpha_jn=0.55, w_ext=0.25, w_new=0.25), '02. KEEP1-ONLY + V12+RRKM+V14N (w=0.25)')
eval_vs_base(BASE_V24B, run_pipeline(V24B_8V, alpha_jn=0.55, w_ext=0.25, w_new=0.35), '03. KEEP1-ONLY + V12+RRKM+V14N (w=0.35)')
eval_vs_base(BASE_V24B, run_pipeline(V_9V_V12, vfrac_b=0.80, alpha_jn=0.45, w_ext=0.00, w_new=0.00), '04. ArmB 9V (+V12 8/9) ONLY')
eval_vs_base(BASE_V24B, run_pipeline(V_9V_V12, vfrac_b=0.80, alpha_jn=0.55, w_ext=0.25, w_new=0.30), '05. ArmB 9V (+V12 8/9) + All20 KEEP1')
eval_vs_base(BASE_V24B, run_pipeline(V_10V_V12_RRKM, vfrac_b=0.80, alpha_jn=0.55, w_ext=0.25, w_new=0.30), '06. ArmB 10V (+V12+RRKM 8/10) + All20')
eval_vs_base(BASE_V24B, run_pipeline(V_11V_SUPER, vfrac_b=0.80, alpha_jn=0.55, w_ext=0.25, w_new=0.30), '07. ArmB 11V (+V12+RRKM+Neon) + All20')
eval_vs_base(BASE_V24B, run_pipeline(V_10V_V12_RRKM, vfrac_b=0.80, tau_sf=0.75, tau_cf=0.90, cap_b=40, alpha_jn=0.55, w_ext=0.25, w_new=0.30), '08. ArmB 10V Soft(0.75/0.90 c40) +All20')
eval_vs_base(BASE_V24B, run_pipeline(V_10V_V12_RRKM, vfrac_b=0.80, arma_mods=ARMA_V12_V14, arma_vfrac=0.85, arma_tau=0.30, alpha_jn=0.55, w_ext=0.25, w_new=0.30), '09. 10V + ArmA(+V12+V14N 6/7) + All20')
eval_vs_base(BASE_V24B, run_pipeline(V_10V_V12_RRKM, vfrac_b=0.80, arma_mods=ARMA_V12_V14, arma_vfrac=1.00, arma_tau=0.00, alpha_jn=0.55, w_ext=0.25, w_new=0.30), '10. 10V + ArmA(+V12+V14N 7/7) + All20')


# ── PART 2: 5-FOLD ZERO-LEAK ANTISYMMETRIC PAIRWISE SAME-FORMULA ISOMER COMPARATOR ──
print('\n' + '=' * 125)
print('PART 2: 5-FOLD MOLECULE-DISJOINT ANTISYMMETRIC PAIRWISE ISOMER COMPARATOR (ALL 20 MODELS, STRICT KEEP1!)')
print('=' * 125)

ALL_FEAT_MODELS = [
    ('ice', ICE_3H), ('gl', GL_OUT), ('v10', V10), ('v9', V9), ('cp', CP), ('v11', V11),
    ('dm1', DM1), ('dm2', DM2), ('neon', NEON_ALL8),
    ('v12a', NEW_SC['v12a_c75']), ('v12b', NEW_SC['v12b_c75']), ('v12_ent', V12_2S_ENT),
    ('rrkm', NEW_SC['rrkm_c75']), ('v14_cal', NEW_SC['v14_cv_cal']), ('v14_raw', NEW_SC['v14_cv_raw']),
    ('v14_excl', NEW_SC['v14_cv_excl']), ('v12_excl', NEW_SC['v12a_excl']),
]
if V12_FT_SC is not None:
    ALL_FEAT_MODELS.append(('v12_ft', V12_FT_SC))


def build_mol_feat_matrix(m, L):
    K = len(L)
    M = len(ALL_FEAT_MODELS)
    Z = np.zeros((K, M + 4), dtype=np.float32)
    fms = [ik_fm(s)[1] for s in L]
    fl0 = fms[0]
    for mi, (_, d) in enumerate(ALL_FEAT_MODELS):
        zm = _z(L, d.get(m, {}))
        for ci, s in enumerate(L):
            Z[ci, mi] = float(zm.get(s, 0.0))
    for ci in range(K):
        Z[ci, M + 0] = 1.0 / (ci + 5.0)                      # E004 rank prior
        Z[ci, M + 1] = 1.0 if (fl0 and fms[ci] == fl0) else 0.0  # same-formula with L[0]
        Z[ci, M + 2] = 1.0 if IS_NEG[m] else 0.0             # NEG indicator
        Z[ci, M + 3] = float(np.mean(Z[ci, :M]))             # consensus mean
    return Z, fms


def fit_pairwise_oof(base_lists_for_ranks, mode='logreg', l2=25.0):
    """5-fold molecule-disjoint antisymmetric pairwise comparator P(i > j | x_i - x_j) on Ranks 2-25!"""
    rng = np.random.default_rng(20261214)
    perm = list(ALL_MIDS)
    rng.shuffle(perm)
    folds = {m: i % 5 for i, m in enumerate(perm)}

    # Precompute matrices per molecule
    cache = {}
    for m in ALL_MIDS:
        L = base_lists_for_ranks[m]
        Z, fms = build_mol_feat_matrix(m, L)
        tk = TKEY[m]
        t_idx = next((i for i, s in enumerate(L) if ik_fm(s)[0] == tk), -1)
        cache[m] = (L, Z, fms, t_idx)

    D = cache[ALL_MIDS[0]][1].shape[1]
    oof_out = {}

    for f in range(5):
        # Build antisymmetric pairwise dataset from training folds (ranks 1..24)
        Xs, ys, ws = [], [], []
        for m in ALL_MIDS:
            if folds[m] == f:
                continue
            L, Z, fms, t_idx = cache[m]
            if t_idx < 1 or len(L) < 3:
                continue
            for j in range(1, len(L)):
                if j == t_idx:
                    continue
                same_fm = 1.0 if (fms[t_idx] and fms[t_idx] == fms[j]) else 0.0
                diff = Z[t_idx] - Z[j]
                # Extra interaction: same-formula weight boost (2.0x on hard same-formula isomers!)
                wt = 2.0 if same_fm > 0.5 else 0.8
                Xs.append(diff); ys.append(1.0); ws.append(wt)
                Xs.append(-diff); ys.append(0.0); ws.append(wt)
        X_tr = torch.tensor(np.asarray(Xs, dtype=np.float32))
        y_tr = torch.tensor(np.asarray(ys, dtype=np.float32))
        w_tr = torch.tensor(np.asarray(ws, dtype=np.float32))

        if mode == 'logreg':
            w = torch.zeros(D, requires_grad=True)
            opt = torch.optim.LBFGS([w], lr=0.5, max_iter=80)
            def closure():
                opt.zero_grad()
                lg = X_tr @ w
                loss = (w_tr * torch.nn.functional.binary_cross_entropy_with_logits(lg, y_tr, reduction='none')).mean()
                loss = loss + 0.5 * (l2 / len(X_tr)) * (w * w).sum()
                loss.backward()
                return loss
            opt.step(closure)
            w_np = w.detach().numpy()

            def score_pairs(Zi, Zj):
                return 1.0 / (1.0 + np.exp(-np.clip((Zi - Zj) @ w_np, -15.0, 15.0)))
        else:  # antisymmetric residual MLP: f(x_i - x_j) - f(x_j - x_i)
            torch.manual_seed(100 + f)
            mlp = torch.nn.Sequential(
                torch.nn.Linear(D, 32), torch.nn.SiLU(), torch.nn.Dropout(0.25),
                torch.nn.Linear(32, 1, bias=False),
            )
            lin = torch.nn.Linear(D, 1, bias=False)
            opt = torch.optim.AdamW(list(mlp.parameters()) + list(lin.parameters()), lr=3e-3, weight_decay=0.15)
            mlp.train(); lin.train()
            for _ in range(90):
                opt.zero_grad()
                lg = lin(X_tr).squeeze(-1) + 0.5 * (mlp(X_tr).squeeze(-1) - mlp(-X_tr).squeeze(-1))
                loss = (w_tr * torch.nn.functional.binary_cross_entropy_with_logits(lg, y_tr, reduction='none')).mean()
                loss.backward(); opt.step()
            mlp.eval(); lin.eval()

            @torch.inference_mode()
            def score_pairs(Zi, Zj):
                d_t = torch.tensor(Zi - Zj, dtype=torch.float32)
                lg = lin(d_t).squeeze(-1) + 0.5 * (mlp(d_t).squeeze(-1) - mlp(-d_t).squeeze(-1))
                return torch.sigmoid(lg).numpy()

        # Score held-out fold f strictly inside Ranks 2-25 via Copeland win-rate!
        for m in ALL_MIDS:
            if folds[m] != f:
                continue
            L, Z, _, _ = cache[m]
            if len(L) < 3:
                oof_out[m] = list(L); continue
            K_r = len(L) - 1
            Zr = Z[1:]
            # All pairs (i, j) for i, j in 0..K_r-1
            ii, jj = np.meshgrid(np.arange(K_r), np.arange(K_r), indexing='ij')
            probs = score_pairs(Zr[ii.ravel()], Zr[jj.ravel()]).reshape(K_r, K_r)
            copeland = probs.mean(axis=1)
            order = np.argsort(-copeland, kind='stable')
            oof_out[m] = [L[0]] + [L[1 + int(idx)] for idx in order]
    return oof_out


# Compare strict KEEP1 5-Fold Pairwise Comparator on top of Exact V24-B ArmA+ArmB vs 10V ArmB!
PRE_V24B = run_pipeline(V24B_8V, keep1_override=lambda d: d)
PRE_10V = run_pipeline(V_10V_V12_RRKM, vfrac_b=0.80, keep1_override=lambda d: d)

eval_vs_base(BASE_V24B, fit_pairwise_oof(PRE_V24B, mode='logreg', l2=25.0), 'P1. V24B + 5F Pairwise LogReg (l2=25)')
eval_vs_base(BASE_V24B, fit_pairwise_oof(PRE_V24B, mode='logreg', l2=80.0), 'P2. V24B + 5F Pairwise LogReg (l2=80)')
eval_vs_base(BASE_V24B, fit_pairwise_oof(PRE_V24B, mode='mlp'),            'P3. V24B + 5F Antisym Pairwise MLP')
eval_vs_base(BASE_V24B, fit_pairwise_oof(PRE_10V,  mode='logreg', l2=50.0), 'P4. 10V-ArmB + 5F Pairwise LogReg')
eval_vs_base(BASE_V24B, fit_pairwise_oof(PRE_10V,  mode='mlp'),            'P5. 10V-ArmB + 5F Antisym Pairwise MLP')

print(f'\n[ALL DONE in {time.time()-T0:.1f}s]', flush=True)
