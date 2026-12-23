# ==============================================================================
# CASMI 2026 — PHASE 3 ZERO-LEAK OFFLINE VERIFIER (396 REAL V66AG MOLECULES)
# Runs in ~12-20 min on Colab L4 (~1 CU, 0 Kaggle LB slots!) and permanently
# caches ALL zero-leak scores to Google Drive (/MyDrive/casmi26_offline_val/).
#
# WHAT THIS PROVES (100% ZERO-LEAK, ZERO GUESSWORK):
#   1. ZERO-LEAK jnliang REBUILD: Scores ALL 396 mols with Murcko-disjoint
#      `best_validation_*.pt` (V10, V9, V7-CP on v7_g_xinst_best, V11) — killing
#      the in-sample `final_*.pt` leakage discovered in our Dec 8 audit!
#   2. IN-SAMPLE vs ZERO-LEAK REALITY CHECK: Exact solo MRR@25 for every model
#      (ICE, GL, DreaMS_2F, V10/V9/CP/V11 FINAL vs CV, MIST) + zero-leak re-audit
#      of V18-A, V18-B, V18-C (Arm 'b' 7/7) & Synthetic `_weak_group` Stress Test!
#   3. OFFICIAL ZERO-LEAK MIST BENCHMARK (`ahmedberatozer/casmi26-mist-msg-v1`
#      `mist_fp.ckpt` + optional `mist_msg_aug.ckpt`): exact POS coverage,
#      speed/mol, Raw Cosine & OOF CSI:FingerID Modified Platt, Step-6 POS,
#      8th voter in Arm 'b', and COCONUT rescue co-scorer!
#   4. MULTI-PARADIGM `V18-E` COCONUT 477k RESCUE PROOF (100% Zero-Leak):
#      Scores Top-20 DreaMS-prefiltered COCONUT candidates on all 246 timsNP
#      (stratified by Dense >=100 cands vs Sparse <100 cands!) using
#      V10_CV + V9_CV + CP_CV + V11_CV + 2-Fold DreaMS (+ MIST), proving exact
#      Outside-Check MRR@10, Rank-Shifted EV (lock=2 vs lock=3), and In-Pool
#      Distractor Tax!
# ==============================================================================
import collections
import glob
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import types
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

T_START = time.time()

# ── 0. Drive Mount, Kaggle Creds & Exact RDKit 2026.03.3 ──
if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
DRIVE_D = Path('/content/drive/MyDrive/casmi26_dreams_dh')
DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
DRIVE_V.mkdir(parents=True, exist_ok=True)
LOCAL = Path('/content/val396_p3')
LOCAL.mkdir(parents=True, exist_ok=True)

k_src = DRIVE_A / 'kaggle.json'
assert k_src.is_file(), f'Expected Kaggle creds at {k_src}'
for dst in (Path.home() / '.kaggle' / 'kaggle.json', Path.home() / '.config' / 'kaggle' / 'kaggle.json'):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(k_src, dst)
    os.chmod(dst, 0o600)
creds = json.loads(k_src.read_text(encoding='utf-8'))
os.environ['KAGGLE_USERNAME'] = str(creds['username'])
os.environ['KAGGLE_KEY'] = str(creds['key'])
os.environ['KAGGLE_CONFIG_DIR'] = str(Path.home() / '.kaggle')

try:
    import importlib
    for _pkg_name in ('rdkit', 'scipy', 'pyarrow'):
        importlib.import_module(_pkg_name)
except Exception:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit==2026.03.3', 'pyarrow', 'kaggle', 'scipy'], check=True)

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rdmd
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP_DTYPE = torch.bfloat16 if (DEVICE.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
print(f'[SETUP] Device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"} | RDKit={Chem.rdBase.rdkitVersion}', flush=True)


def dl_ds(slug: str, name: str, force: bool = False) -> Path:
    dst = LOCAL / name
    if not force and dst.exists() and any(dst.rglob('*')):
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download', slug, '-p', str(dst), '--unzip'],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'Download failed for {slug}: {r.stdout} {r.stderr}')
    print(f'  [DL] {slug} -> {dst} ({time.time()-t0:.1f}s)', flush=True)
    return dst


VAL_DIR = dl_ds('rohanalexbimal/casmi26-offline-val396-cache-v1', 'val396_cache')
VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))
ICE_OUT = json.loads((VAL_DIR / 'ice_out.json').read_text(encoding='utf-8'))
GL_OUT = json.loads((VAL_DIR / 'gl_out.json').read_text(encoding='utf-8'))
VAL_TEST_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')
ALL_MIDS = sorted(VAL_TRUTH.keys())
BASE_TOP25 = {m: E004['prefusion'].get(m, [])[:25] for m in ALL_MIDS}

if str(VAL_DIR) not in sys.path:
    sys.path.insert(0, str(VAL_DIR))
import gl_fuse

# Exact tautomer-canonical InChIKey-14 & formula (capped maxTautomers=64 for speed & safety)
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(64)
_TAUT.SetMaxTransforms(64)
_KEY_CACHE = {}


def metric_key_and_fm(smi: str):
    if smi in _KEY_CACHE:
        return _KEY_CACHE[smi]
    if not smi or not isinstance(smi, str):
        _KEY_CACHE[smi] = ('', '')
        return ('', '')
    m = Chem.MolFromSmiles(smi)
    if m is None:
        _KEY_CACHE[smi] = ('', '')
        return ('', '')
    fm = rdmd.CalcMolFormula(m)
    try:
        mt = _TAUT.Canonicalize(m)
        Chem.RemoveStereochemistry(mt)
        k = Chem.MolToInchiKey(mt)[:14]
    except Exception:
        Chem.RemoveStereochemistry(m)
        k = Chem.MolToInchiKey(m)[:14]
    _KEY_CACHE[smi] = (k, fm)
    return (k, fm)


def formula_fn(s: str):
    fm = metric_key_and_fm(s)[1]
    return fm if fm else None


TRUTH_KEYS = {m: metric_key_and_fm(VAL_TRUTH[m]['smiles'])[0] for m in ALL_MIDS}
IS_POS_MID = {}
for mid, g in VAL_TEST_DF.groupby('molecule_id', sort=False):
    IS_POS_MID[str(mid)] = any(str(x).lower().startswith('pos') for x in g['ionization_mode'])

SLICES = {
    'ALL_396': ALL_MIDS,
    'timsNP': [m for m in ALL_MIDS if str(VAL_TRUTH[m].get('source', '')).startswith('tims') or m.startswith('val_tnp_')],
    'Fold0': [m for m in ALL_MIDS if not (str(VAL_TRUTH[m].get('source', '')).startswith('tims') or m.startswith('val_tnp_'))],
    'ICE_BLIND': [m for m in ALL_MIDS if not (any(v is not None for v in ICE_OUT.get(m, {}).values()) or any(v is not None for v in GL_OUT.get(m, {}).values()))],
    'NEG_31': [m for m in ALL_MIDS if not IS_POS_MID.get(m, True)],
    'POS_365': [m for m in ALL_MIDS if IS_POS_MID.get(m, True)],
    'timsNP_POS': [m for m in ALL_MIDS if (str(VAL_TRUTH[m].get('source', '')).startswith('tims') or m.startswith('val_tnp_')) and IS_POS_MID.get(m, True)],
    'timsNP_NEG': [m for m in ALL_MIDS if (str(VAL_TRUTH[m].get('source', '')).startswith('tims') or m.startswith('val_tnp_')) and not IS_POS_MID.get(m, True)],
}
TRUTH_FMS = {m: metric_key_and_fm(VAL_TRUTH[m]['smiles'])[1] for m in ALL_MIDS}
TOP25_FMS = {m: [metric_key_and_fm(s)[1] or f'__UNK_{i}' for i, s in enumerate(BASE_TOP25[m])] for m in ALL_MIDS}
print('[SLICES] ' + ' | '.join(f'{k}={len(v)}' for k, v in SLICES.items()), flush=True)

RNG = np.random.default_rng(20261208)


def eval_lists(lists_by_mid):
    rr, r1 = {}, {}
    for m in ALL_MIDS:
        tk = TRUTH_KEYS[m]
        L = lists_by_mid.get(m, BASE_TOP25[m])[:25]
        found = 0.0
        for idx, s in enumerate(L, 1):
            if metric_key_and_fm(s)[0] == tk:
                found = 1.0 / idx
                break
        rr[m] = found
        r1[m] = 1 if found == 1.0 else 0
    return rr, r1


def report_arm(name, lists_by_mid, ref_rr, ref_r1, show_slices=('ALL_396', 'timsNP', 'Fold0', 'ICE_BLIND')):
    rr, r1 = eval_lists(lists_by_mid)
    out = {'name': name}
    parts = []
    for sname in show_slices:
        mids = SLICES[sname]
        a = np.array([rr[m] for m in mids], dtype=np.float64)
        b = np.array([ref_rr[m] for m in mids], dtype=np.float64)
        d = a - b
        delta = float(d.mean())
        w = int((d > 1e-12).sum())
        l = int((d < -1e-12).sum())
        idx = RNG.integers(0, len(d), size=(2000, len(d)))
        p_gt0 = float((d[idx].mean(axis=1) > 0).mean())
        r1_w = sum(1 for m in mids if r1[m] == 1 and ref_r1[m] == 0)
        r1_l = sum(1 for m in mids if r1[m] == 0 and ref_r1[m] == 1)
        out[sname] = dict(mrr=round(float(a.mean()), 5), delta=round(delta, 5), p_gt0=round(p_gt0, 3),
                          w=w, l=l, r1_w=r1_w, r1_l=r1_l)
        parts.append(f'{sname}={a.mean():.5f} ({delta:+.5f}, P={p_gt0:.2f}, {w}W/{l}L, R1:{r1_w}W/{r1_l}L)')
    print(f'  {name:40s} | ' + ' | '.join(parts), flush=True)
    return rr, r1, out


def solo_mrr_report(label, score_dict, same_fm_only: bool = False):
    """Pure solo MRR@25 ranking BASE_TOP25 (or true-formula isomers only if same_fm_only=True) strictly by score_dict."""
    res = {}
    for sname in ('ALL_396', 'timsNP', 'Fold0', 'ICE_BLIND', 'POS_365'):
        mids = SLICES[sname]
        rrs, cov = [], 0
        for m in mids:
            sd = score_dict.get(m, {})
            tfm = TRUTH_FMS[m]
            cands = [s for s in BASE_TOP25[m] if (not same_fm_only or metric_key_and_fm(s)[1] == tfm)]
            valid = [(s, float(sd[s])) for s in cands if s in sd and sd[s] is not None and math.isfinite(float(sd[s]))]
            if len(valid) < 2:
                continue
            cov += 1
            valid.sort(key=lambda t: -t[1])
            tk = TRUTH_KEYS[m]
            found = 0.0
            for rk, (s, _) in enumerate(valid, 1):
                if metric_key_and_fm(s)[0] == tk:
                    found = 1.0 / rk
                    break
            rrs.append(found)
        mrr = float(np.mean(rrs)) if rrs else float('nan')
        res[sname] = (mrr, cov, len(mids))
    tag = 'SAME-FM SOLO' if same_fm_only else 'ALL-25  SOLO'
    line = ' | '.join(f'{k}={v[0]:.4f}({v[1]}/{v[2]})' for k, v in res.items())
    print(f'  [{tag}] {label:28s} | {line}', flush=True)
    return res


# ── Load Cached 2-Fold DreaMS & Old In-Sample jnliang ──
DM_P2_CACHE = DRIVE_V / 'dreams_2fold_phase2_v1.pt'
assert DM_P2_CACHE.is_file(), f'Missing {DM_P2_CACHE} — run offline_verifier_phase2.py first!'
_dc = torch.load(str(DM_P2_CACHE), map_location='cpu', weights_only=False)
DM2_COS = _dc['dm2_cos']
SPEC_EMB_F0 = _dc['spec_emb_f0']
SPEC_EMB_F1 = _dc['spec_emb_f1']
SPEC_FP_AVG = _dc['spec_fp_avg']
FP_PRIOR_AVG = _dc['fp_prior_avg']
print(f'[INSTANT LOAD] 2-Fold DreaMS cache ({len(DM2_COS)} mols)', flush=True)

JNL_OLD_P = DRIVE_V / 'jnliang_val396_scores_v1.pt'
JNL_OLD = torch.load(str(JNL_OLD_P), map_location='cpu', weights_only=False) if JNL_OLD_P.is_file() else None
if JNL_OLD is not None:
    print('[INSTANT LOAD] Old IN-SAMPLE jnliang cache loaded for comparison', flush=True)


# ==============================================================================
# PART 1: ZERO-LEAK jnliang SCORER REBUILD (`best_validation_*.pt` ONLY!)
# ==============================================================================
print('\n' + '=' * 80)
print('PART 1: ZERO-LEAK jnliang SCORER CACHE (Murcko-Disjoint best_validation_*.pt)')
print('=' * 80, flush=True)


@lru_cache(maxsize=None)
def _identify(smi):
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    if m is None:
        return '', ''
    return Chem.MolToInchiKey(m)[:14], rdmd.CalcMolFormula(m)


def ensure_jnliang_downloads():
    dl_ds('jnliang/casmi26-scorer-v10-fwdfrag', 'jnl_v10')
    dl_ds('jnliang/casmi26-scorer-v9-fwdfrag', 'jnl_v9')
    dl_ds('jnliang/casmi26-scorer-v7-crossphys', 'jnl_cp')
    dl_ds('jnliang/casmi26-scorer-v7-xinst', 'jnl_v7x')
    dl_ds('jnliang/casmi26-scorer-v11-isomercross', 'jnl_v11')
    v10_cv = sorted(glob.glob(str(LOCAL / 'jnl_v10/**/best_validation_v10_fwdfrag.pt'), recursive=True))
    v9_cv = sorted(glob.glob(str(LOCAL / 'jnl_v9/**/best_validation_v9_fwdfrag.pt'), recursive=True))
    cp_cv = sorted(glob.glob(str(LOCAL / 'jnl_cp/**/best_validation_crossphys.pt'), recursive=True))
    v7g_cv = sorted(glob.glob(str(LOCAL / 'jnl_v7x/**/v7_g_xinst_best/final_model.pt'), recursive=True))
    v11_cv = sorted(glob.glob(str(LOCAL / 'jnl_v11/**/best_validation_v11_isomercross.pt'), recursive=True))
    assert v10_cv and v9_cv and cp_cv and v7g_cv and v11_cv, (
        f'Missing best_validation ckpts: v10={v10_cv} v9={v9_cv} cp={cp_cv} v7g={v7g_cv} v11={v11_cv}'
    )
    for p in (
        str(Path(v11_cv[0]).parent),
        str(Path(v10_cv[0]).parent),
        str(Path(v9_cv[0]).parent),
        str(Path(cp_cv[0]).parent),
        str(Path(v7g_cv[0]).parent.parent),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)
    return dict(v10=v10_cv[0], v9=v9_cv[0], cp=cp_cv[0], v7g=v7g_cv[0], v11=v11_cv[0])


def score_pools_jnliang_zeroleak(pools_by_mid: dict, qrows: dict, ckpts: dict, tag: str = 'val396'):
    """Score arbitrary `{mid: [smiles...]}` candidate pools using STRICTLY zero-leak `best_validation_*.pt`."""
    t0 = time.time()
    import magma_v2_kit as _mk
    import v6_phys_kit as _v6k
    import v7_xinst_kit as _v7k
    import v7_crossphys_kit as _v7c
    import v9_fwdfrag_kit as _v9k
    import v10_fwdfrag_kit as _v10k
    import v11_isomer_crossphys_kit as _v11k

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = (dev == 'cuda')
    dt = torch.bfloat16 if (amp and torch.cuda.is_bf16_supported()) else torch.float16
    dummy_g = _v6k.smiles_to_graph('C', max_atoms=96)

    gcache, fcache, fcache255, fcache256, fcache191, elcache, ftcache = {}, {}, {}, {}, {}, {}, {}
    uniq_smis = sorted({s for cs in pools_by_mid.values() for s in cs})
    print(f'[{tag}] Featurizing {len(uniq_smis)} unique SMILES (graphs + MAGMA cleavage)...', flush=True)
    for s in uniq_smis:
        fi = _mk.enumerate_cleavage_v2(str(s), return_masks=True)
        fcache[s] = fi
        mol = Chem.MolFromSmiles(str(s))
        if fi is not None and mol is not None:
            elcache[s] = np.array([_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][:int(fi['n_atoms'])], dtype=np.uint8)
        else:
            elcache[s] = np.zeros(1, dtype=np.uint8)
        gcache[s] = _v6k.smiles_to_graph(str(s), max_atoms=96)
    print(f'[{tag}] Featurized {len(uniq_smis)} SMILES in {time.time()-t0:.1f}s', flush=True)

    # 1) V10 CV
    t1 = time.time()
    v10_out = {}
    ck10 = torch.load(ckpts['v10'], map_location=dev, weights_only=False)
    net10 = _v10k.V10TimsFwdFragGPS(ck10['cfg']).to(dev)
    net10.load_state_dict(ck10['state_dict'], strict=True)
    net10.eval()
    with torch.inference_mode():
        for mid, cs in pools_by_mid.items():
            rows = qrows.get(mid, [])[:32]
            if not rows or len(cs) < 2:
                continue
            gs, vg = [], []
            for s in cs:
                g = gcache.get(s)
                if g is None:
                    gs.append(dummy_g); vg.append(False)
                else:
                    gs.append(g); vg.append(True)
            if sum(vg) < 2:
                continue
            K = len(cs)
            gb = _v6k.collate_graphs(gs, torch.device(dev))
            with torch.autocast(device_type='cuda', dtype=dt, enabled=amp):
                H10, av10, gm10, adj10, ae10 = net10.encode_graphs(gb, edge_drop=0.0)
            Ag10 = H10.shape[1]
            mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
            for s in cs:
                fi10 = fcache.get(s)
                if fi10 is not None and len(fi10['mass']) > 255:
                    if s not in fcache255:
                        fcache255[s] = _mk.enumerate_cleavage_v2(str(s), max_frags_out=255, return_masks=True)
                    fi10 = fcache255[s]
                mr, ff, fm, fn = _v10k.build_frag_tensors_v10(fi10, max_atoms=Ag10, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(elcache[s]); fn_l.append(fn)
            max_k = max(max(fn_l), 1)
            mret_t = torch.zeros((K, max_k, Ag10), dtype=torch.float32, device=dev)
            fft_t = torch.zeros((K, max_k, 11), dtype=torch.float32, device=dev)
            fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=dev)
            for ci in range(K):
                fn = fn_l[ci]
                if fn > 0:
                    mret_t[ci, :fn, :Ag10] = torch.from_numpy(mr_l[ci][:, :Ag10]).to(dev)
                    fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(dev)
                    fvt_t[ci, :fn] = True
            cgroups = defaultdict(list)
            for r in rows:
                try:
                    prec = float(r.precursor_mz)
                    if not np.isfinite(prec) or prec <= 0:
                        continue
                    mz = _v6k.array_value(r.ms2_mzs).astype(np.float64)
                    it = _v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                    if len(mz) != len(it) or len(mz) < 2:
                        continue
                    ad = str(getattr(r, 'adduct', '') or '')
                    aid = _v6k.adduct_to_index(ad)
                    pol_i = 1 if _v6k.parse_pol(getattr(r, 'ionization_mode', ''), ad) >= 0.0 else -1
                    cev, cek = _v6k.parse_ce(getattr(r, 'collision_energy_ev', None))
                    cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
                except Exception:
                    continue
            if not cgroups:
                continue
            sc_tot = np.zeros(K, dtype=np.float64); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = _v10k.get_ion_channel_offsets_v10(ad, pol_i)
                with torch.autocast(device_type='cuda', dtype=dt, enabled=amp):
                    c10 = net10.encode_condition(
                        torch.full((K,), aid, dtype=torch.long, device=dev),
                        torch.full((K,), float(cer), dtype=torch.float32, device=dev),
                        torch.full((K,), float(cki), dtype=torch.float32, device=dev),
                        torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                        torch.ones((K,), dtype=torch.float32, device=dev),
                        torch.full((K,), float(prr), dtype=torch.float32, device=dev),
                    )
                    p10 = net10.predict_from_graph_tokens(
                        H10, av10, gm10, adj10, ae10, mret_t, fft_t, fvt_t, c10,
                        torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1))
                p10_np = p10.float().cpu().numpy()
                fg_l = [_v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0:
                            continue
                        _, c75, _, _ = _v10k.score_forward_v10_multi_metric(
                            mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10_np[ci, :fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                        sc_tot[ci] += c75
                    nsp += 1
            if nsp > 0:
                v10_out[mid] = {s: (float(sc_tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
    del net10, ck10
    if dev == 'cuda':
        torch.cuda.empty_cache()
    print(f'[{tag}] V10_CV scored {len(v10_out)} mols in {time.time()-t1:.1f}s', flush=True)

    # 2) V9 CV
    t1 = time.time()
    v9_out = {}
    ck9 = torch.load(ckpts['v9'], map_location=dev, weights_only=False)
    net9 = _v9k.V9TimsFwdFrag(ck9['cfg']).to(dev)
    net9.load_state_dict(ck9['state_dict'], strict=True)
    net9.eval()
    with torch.inference_mode():
        for mid, cs in pools_by_mid.items():
            rows = qrows.get(mid, [])[:32]
            if not rows or len(cs) < 2:
                continue
            gs, vg = [], []
            for s in cs:
                g = gcache.get(s)
                if g is None:
                    gs.append(dummy_g); vg.append(False)
                else:
                    gs.append(g); vg.append(True)
            if sum(vg) < 2:
                continue
            K = len(cs)
            gb = _v6k.collate_graphs(gs, torch.device(dev))
            with torch.autocast(device_type='cuda', dtype=dt, enabled=amp):
                H9, av9, gm9, adj9 = net9.encode_graphs(gb, edge_drop=0.0)
            Ag9 = H9.shape[1]
            mr_l, ff_l, fm_l, fn_l = [], [], [], []
            for s in cs:
                fi9 = fcache.get(s)
                if fi9 is not None and len(fi9['mass']) > 256:
                    if s not in fcache256:
                        fcache256[s] = _mk.enumerate_cleavage_v2(str(s), max_frags_out=256, return_masks=True)
                    fi9 = fcache256[s]
                mr, ff, fm, fn = _v9k.build_frag_tensors_from_finfo(fi9, max_atoms=Ag9, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
            max_k = max(max(fn_l), 1)
            mret_t = torch.zeros((K, max_k, Ag9), dtype=torch.float32, device=dev)
            fft_t = torch.zeros((K, max_k, 10), dtype=torch.float32, device=dev)
            fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=dev)
            for ci in range(K):
                fn = fn_l[ci]
                if fn > 0:
                    mret_t[ci, :fn, :Ag9] = torch.from_numpy(mr_l[ci][:, :Ag9]).to(dev)
                    fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(dev)
                    fvt_t[ci, :fn] = True
            cgroups = defaultdict(list)
            for r in rows:
                try:
                    prec = float(r.precursor_mz)
                    if not np.isfinite(prec) or prec <= 0:
                        continue
                    mz = _v6k.array_value(r.ms2_mzs).astype(np.float64)
                    it = _v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                    if len(mz) != len(it) or len(mz) < 2:
                        continue
                    ad = str(getattr(r, 'adduct', '') or '')
                    aid = _v6k.adduct_to_index(ad)
                    pol_i = 1 if _v6k.parse_pol(getattr(r, 'ionization_mode', ''), ad) >= 0.0 else -1
                    cev, cek = _v6k.parse_ce(getattr(r, 'collision_energy_ev', None))
                    cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
                except Exception:
                    continue
            if not cgroups:
                continue
            sc_tot = np.zeros(K, dtype=np.float64); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = _v9k.get_ion_channel_offsets(ad, pol_i)
                with torch.autocast(device_type='cuda', dtype=dt, enabled=amp):
                    c9 = net9.encode_condition(
                        torch.full((K,), aid, dtype=torch.long, device=dev),
                        torch.full((K,), float(cer), dtype=torch.float32, device=dev),
                        torch.full((K,), float(cki), dtype=torch.float32, device=dev),
                        torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                        torch.ones((K,), dtype=torch.float32, device=dev),
                        torch.full((K,), float(prr), dtype=torch.float32, device=dev),
                    )
                    p9 = net9.predict_from_graph_tokens(
                        H9, av9, gm9, adj9, mret_t, fft_t, fvt_t, c9,
                        torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1))
                p9_np = p9.float().cpu().numpy()
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0:
                            continue
                        c75, _, _ = _v9k.score_forward_merged_stein_scott(
                            mz, it, prec, pol_i, ad, fm_l[ci], p9_np[ci, :fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75)
                        sc_tot[ci] += c75
                    nsp += 1
            if nsp > 0:
                v9_out[mid] = {s: (float(sc_tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
    del net9, ck9
    if dev == 'cuda':
        torch.cuda.empty_cache()
    print(f'[{tag}] V9_CV  scored {len(v9_out)} mols in {time.time()-t1:.1f}s', flush=True)

    # 3) V7-CrossPhys CV (using v7_g_xinst_best/final_model.pt + best_validation_crossphys.pt)
    t1 = time.time()
    cp_out = {}
    gck = torch.load(ckpts['v7g'], map_location=dev, weights_only=True)
    gnet = _v7k.V7GraphXInst(gck['cfg']).to(dev)
    gnet.load_state_dict(gck['state_dict'], strict=True)
    gnet.eval()
    cpck = torch.load(ckpts['cp'], map_location=dev, weights_only=False)
    cphead = _v7c.V7CrossPhysHead(**cpck['cfg']).to(dev)
    cphead.load_state_dict(cpck['state_dict'], strict=True)
    cphead.eval()
    P_CP = 48
    with torch.inference_mode():
        for mid, cs in pools_by_mid.items():
            rows = qrows.get(mid, [])[:32]
            if not rows or len(cs) < 2:
                continue
            vrecs48 = []
            for r in rows:
                try:
                    prec = float(r.precursor_mz)
                    if not np.isfinite(prec) or prec <= 0:
                        continue
                    mz = _v6k.array_value(r.ms2_mzs).astype(np.float64)
                    it = _v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                    if len(mz) != len(it) or len(mz) < 3:
                        continue
                    add = str(getattr(r, 'adduct', '') or '')
                    pol_f = _v6k.parse_pol(getattr(r, 'ionization_mode', ''), add)
                    pol_i = 1 if pol_f >= 0.0 else -1
                    cev, cek = _v6k.parse_ce(getattr(r, 'collision_energy_ev', None))
                    meta4 = _v6k.build_meta_v4(prec, cev, cek, pol_f)
                    aid = _v6k.adduct_to_index(add)
                    m48, i48 = mz, it
                    if len(m48) > P_CP:
                        top = np.argsort(-i48)[:P_CP]; top.sort()
                        m48, i48 = m48[top], i48[top]
                    L48 = len(m48); pk48 = np.zeros((P_CP, 4), dtype=np.float32)
                    if L48 > 0:
                        pk48[:L48, 0] = (m48 / 1000.0).astype(np.float32)
                        pk48[:L48, 1] = np.sqrt(np.clip(i48, 0.0, 1.0)).astype(np.float32)
                        pk48[:L48, 2] = (np.log1p(100.0 * np.clip(i48, 0.0, 1.0)) / math.log1p(100.0)).astype(np.float32)
                        pk48[:L48, 3] = (np.maximum(0.0, prec - m48) / 1000.0).astype(np.float32)
                    vrecs48.append((pk48, L48, meta4, aid, m48, i48, prec, pol_i, add))
                    if len(vrecs48) >= 16:
                        break
                except Exception:
                    continue
            if not vrecs48:
                continue
            gs, vg = [], []
            for s in cs:
                g = gcache.get(s)
                if g is None:
                    gs.append(dummy_g); vg.append(False)
                else:
                    gs.append(g); vg.append(True)
            if sum(vg) < 2:
                continue
            gb = _v6k.collate_graphs(gs, torch.device(dev))
            with torch.autocast(device_type='cuda', dtype=dt, enabled=amp):
                ha, av, _, _, _ = _v7c.extract_v7g_graph_tokens(gnet, gb)
            ha_f = ha.float(); K = len(cs); Ag = ha_f.shape[1]
            unseen_f = [s for s in cs if s not in ftcache]
            if unseen_f:
                ft_arr, _ = _v6k.parse_formula_targets([_identify(s)[1] for s in unseen_f])
                for si, ss in enumerate(unseen_f):
                    ftcache[ss] = ft_arr[si]
            ft_c = torch.from_numpy(np.stack([ftcache[s] for s in cs], axis=0)).to(dev, dtype=torch.float32)
            x4 = torch.from_numpy(np.stack([v[0] for v in vrecs48])).to(dev)
            l4 = torch.tensor([v[1] for v in vrecs48], device=dev, dtype=torch.long)
            m4 = torch.from_numpy(np.stack([v[2] for v in vrecs48])).to(dev)
            a4 = torch.tensor([v[3] for v in vrecs48], device=dev, dtype=torch.long)
            with torch.autocast(device_type='cuda', dtype=dt, enabled=amp):
                hp_b, pv_b, _, _, _, fp_b, ql_b = _v7c.extract_v7g_tokens(gnet, x4, l4, m4, a4)
            wq4 = torch.softmax(ql_b.float(), dim=0).cpu().numpy()
            sccp = np.zeros(K, dtype=np.float64)
            for bi, (pk48, L48, meta4, aid, m48, i48, prec, pol_i, add) in enumerate(vrecs48):
                fl1 = (fp_b[bi:bi+1].float() - ft_c).abs().mean(dim=-1)
                pf_np = np.zeros((K, P_CP, Ag, 6), dtype=np.float32)
                pp_np = np.zeros((K, P_CP, 4), dtype=np.float32)
                ms_np = np.zeros((K, 4), dtype=np.float32)
                cm_np = np.zeros((K, 3), dtype=np.float32)
                for ci, s in enumerate(cs):
                    fi = fcache.get(s)
                    na = min(Ag, int(fi['n_atoms'])) if fi is not None else 0
                    cal, raw_m, cov1, fexp = _mk.score_spectrum_magma_v2(m48, i48, prec, pol_i, add, fi, ppm_sigma=7.0)
                    ms_np[ci] = [cal, raw_m, cov1, fexp]
                    nf = float(len(fi['mass'])) if fi is not None else 0.0
                    nr = float(fi['n_rings']) if fi is not None else 0.0
                    cm_np[ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5, math.log1p(nf / max(prec - 55.0, 100.0))]
                    if L48 > 0 and na > 0:
                        pf, pp = _mk.build_peak_atom_cleavage_features(m48, prec, pol_i, add, fi, int(fi['n_atoms']), ppm_sigma=7.0)
                        pf_np[ci, :L48, :na, :] = pf[:, :na, :]; pp_np[ci, :L48, :] = pp
                ms_t = torch.from_numpy(ms_np).to(dev); cm_t = torch.from_numpy(cm_np).to(dev)
                cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), cm_t], dim=-1)
                hp_r = hp_b[bi:bi+1].float().expand(K, P_CP, -1); pv_r = pv_b[bi:bi+1].expand(K, P_CP)
                with torch.autocast(device_type='cuda', dtype=dt, enabled=amp):
                    scc, _ = cphead(hp_r, pv_r, ha_f, av, torch.from_numpy(pf_np).to(dev), torch.from_numpy(pp_np).to(dev), cphys, ms_t[:, 0])
                sccp += float(wq4[bi]) * scc.float().cpu().numpy()
            cp_out[mid] = {s: (float(sccp[i]) if vg[i] else None) for i, s in enumerate(cs)}
    del gnet, gck, cphead, cpck
    if dev == 'cuda':
        torch.cuda.empty_cache()
    print(f'[{tag}] CP_CV  scored {len(cp_out)} mols in {time.time()-t1:.1f}s', flush=True)

    # 4) V11 CV
    t1 = time.time()
    v11_out = {}
    ck11 = torch.load(ckpts['v11'], map_location=dev, weights_only=False)
    net11 = _v11k.V11MultiSpecIsomerCrossPhys(ck11['cfg']).to(dev)
    net11.load_state_dict(ck11['state_dict'], strict=True)
    net11.eval()
    with torch.inference_mode():
        for mid, cs in pools_by_mid.items():
            rows = qrows.get(mid, [])[:32]
            if not rows or len(cs) < 2:
                continue
            aids, pols, ces, ceks, precs, mzs, its = [], [], [], [], [], [], []
            for r in rows:
                try:
                    prec = float(r.precursor_mz)
                    if not np.isfinite(prec) or prec <= 0:
                        continue
                    mz = _v6k.array_value(r.ms2_mzs).astype(np.float64)
                    it = _v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                    if len(mz) != len(it) or len(mz) < 2:
                        continue
                    ad = str(getattr(r, 'adduct', '') or '')
                    aid = _v6k.adduct_to_index(ad)
                    pol_i = 1 if _v6k.parse_pol(getattr(r, 'ionization_mode', ''), ad) >= 0.0 else -1
                    cev, cek = _v6k.parse_ce(getattr(r, 'collision_energy_ev', None))
                    aids.append(aid); pols.append(pol_i); ces.append(cev); ceks.append(cek)
                    precs.append(prec); mzs.append(mz); its.append(it)
                except Exception:
                    continue
            if not aids:
                continue
            gs, vg = [], []
            for s in cs:
                g = gcache.get(s)
                if g is None:
                    gs.append(dummy_g); vg.append(False)
                else:
                    gs.append(g); vg.append(True)
            if sum(vg) < 2:
                continue
            K = len(cs)
            sel = _v11k.select_diverse_spectra_indices(aids, pols, ces, [1] * len(aids), max_specs=4, rng=None)
            sps = [(mzs[i], its[i], precs[i], aids[i], pols[i], ces[i], ceks[i], 1.0) for i in sel]
            pk = _v11k.pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
            mpl = max(int(pk['pk_valid'].sum()), 1)
            sb = {k: torch.from_numpy(v[:mpl]).unsqueeze(0).to(dev) for k, v in pk.items()}
            gb = _v6k.collate_graphs(gs, torch.device(dev))
            frags = []
            for s in cs:
                fi11 = fcache.get(s)
                if fi11 is not None and len(fi11['mass']) > 191:
                    if s not in fcache191:
                        fcache191[s] = _mk.enumerate_cleavage_v2(str(s), max_frags_out=191, return_masks=True)
                    fi11 = fcache191[s]
                frags.append(_v11k.build_v11_frag_arrays(fi11, max_atoms=96, max_frags=192))
            mf = max(max(f[4] for f in frags), 1)
            mr = torch.zeros((K, mf, 96), dtype=torch.float32, device=dev)
            fm = torch.zeros((K, mf), dtype=torch.float32, device=dev)
            fc = torch.zeros((K, mf), dtype=torch.float32, device=dev)
            fd = torch.zeros((K, mf), dtype=torch.uint8, device=dev)
            fv = torch.zeros((K, mf), dtype=torch.bool, device=dev)
            for ci, (a, b, c, d, fn) in enumerate(frags):
                if fn > 0:
                    mr[ci, :fn] = torch.from_numpy(a).to(dev)
                    fm[ci, :fn] = torch.from_numpy(b).to(dev)
                    fc[ci, :fn] = torch.from_numpy(c).to(dev)
                    fd[ci, :fn] = torch.from_numpy(d).to(dev)
                    fv[ci, :fn] = True
            with torch.autocast(device_type='cuda', dtype=dt, enabled=amp):
                lg11, _, _ = net11.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
            sc11 = lg11[0].float().cpu().numpy()
            v11_out[mid] = {s: (float(sc11[i]) if (vg[i] and math.isfinite(float(sc11[i]))) else None) for i, s in enumerate(cs)}
    del net11, ck11
    if dev == 'cuda':
        torch.cuda.empty_cache()
    print(f'[{tag}] V11_CV scored {len(v11_out)} mols in {time.time()-t1:.1f}s (total {time.time()-t0:.1f}s)', flush=True)
    return dict(v10=v10_out, v9=v9_out, cp=cp_out, v11=v11_out)


QROWS = {}
for _r in VAL_TEST_DF.itertuples(index=False):
    QROWS.setdefault(str(_r.molecule_id), []).append(_r)

JNL_CKPTS = ensure_jnliang_downloads()
JNL_ZERO_P = DRIVE_V / 'jnliang_val396_scores_ZEROLK_v2.pt'
if JNL_ZERO_P.is_file():
    JNL_ZERO = torch.load(str(JNL_ZERO_P), map_location='cpu', weights_only=False)
    print(f'[INSTANT LOAD] Zero-Leak jnliang cache from {JNL_ZERO_P}', flush=True)
else:
    pools_t25 = {m: BASE_TOP25[m] for m in ALL_MIDS if len(BASE_TOP25[m]) >= 2 and m in QROWS}
    JNL_ZERO = score_pools_jnliang_zeroleak(pools_t25, QROWS, JNL_CKPTS, tag='val396_ZEROLEAK')
    torch.save(JNL_ZERO, str(JNL_ZERO_P))
    print(f'[SAVED] {JNL_ZERO_P}', flush=True)

V10_CV, V9_CV, CP_CV, V11_CV = JNL_ZERO['v10'], JNL_ZERO['v9'], JNL_ZERO['cp'], JNL_ZERO['v11']


# ==============================================================================
# PART 2: OFFICIAL ZERO-LEAK MIST BENCHMARK (`mist_fp.ckpt` + OOF Modified Platt)
# ==============================================================================
print('\n' + '=' * 80)
print('PART 2: OFFICIAL ZERO-LEAK MIST BENCHMARK (ahmedberatozer/casmi26-mist-msg-v1)')
print('=' * 80, flush=True)


def load_mist_source_colab(pkg_dir: Path):
    """Exact loader mirrored from ahmedberatozer/casmi26-mist-msg-v1/scorer/mist_adapter.py (Colab-enabled)."""
    candidates = list(pkg_dir.rglob('models/mist_model.py'))
    assert len(candidates) == 1, f'Ambiguous/missing mist source: {candidates}'
    source = candidates[0].parent.parent

    if 'mist' not in sys.modules:
        def _pkg(name, parent=None):
            mod = types.ModuleType(name)
            mod.__path__ = []
            sys.modules[name] = mod
            if parent is not None:
                setattr(sys.modules[parent], name.rsplit('.', 1)[-1], mod)
            return mod

        def _ld(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            setattr(sys.modules[name.rsplit('.', 1)[0]], name.rsplit('.', 1)[-1], mod)
            spec.loader.exec_module(mod)
            return mod

        _pkg('mist')
        utils = _pkg('mist.utils', 'mist')
        _pkg('mist.data', 'mist')
        _pkg('mist.models', 'mist')
        for leaf in ('chem_utils', 'spectra_utils'):
            m = _ld(f'mist.utils.{leaf}', source / 'utils' / f'{leaf}.py')
            for k, v in vars(m).items():
                if not k.startswith('_'):
                    setattr(utils, k, v)
        _ld('mist.data.data', source / 'data' / 'data.py')
        _ld('mist.data.featurizers', source / 'data' / 'featurizers.py')
        base = types.ModuleType('mist.models.base')

        class TorchModel(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()

            def save_hyperparameters(self, *args, **kwargs):
                return None

        base.TorchModel = TorchModel
        base.register_model = lambda cls: cls
        sys.modules['mist.models.base'] = base
        sys.modules['mist.models'].base = base
        for leaf in ('transformer_layer', 'form_embedders', 'modules', 'mist_model'):
            _ld(f'mist.models.{leaf}', source / 'models' / f'{leaf}.py')

    return types.SimpleNamespace(
        utils=sys.modules['mist.utils'],
        data=sys.modules['mist.data.data'],
        feats=sys.modules['mist.data.featurizers'],
        MistNet=sys.modules['mist.models.mist_model'].MistNet,
    )


def score_pools_mist(pkg_dir: Path, ckpt_path: Path, pools_by_mid: dict, df_test: pd.DataFrame,
                     workdir: Path, per_mol_cap_s: float = 12.0, tag: str = 'MIST'):
    """Score pools with official MassSpecGym MIST; returns raw cosine + raw predicted/target FPs for OOF Platt."""
    t0 = time.time()
    api = load_mist_source_colab(pkg_dir)
    ck = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
    hp = dict(ck['hyper_parameters'])
    model = api.MistNet(**hp)
    model.load_state_dict(ck['state_dict'], strict=True)
    model.eval().to(DEVICE)
    workdir.mkdir(parents=True, exist_ok=True)
    feat_hp = dict(hp)
    feat_hp.update(subform_folder=str(workdir), cache_featurizers=False,
                   augment_data=False, forward_labels=None,
                   forward_aug_folder=None, magma_folder=None)
    spec_feat = api.feats.PeakFormulaTest(**feat_hp)
    fp_feat = api.feats.FingerprintFeaturizer(fp_names=hp['fp_names'])

    supported_adds = ('[M+H]+', '[M+Na]+')
    max_subform_prod = 250000
    max_enum_bytes = 160000000

    by_mid = {str(mid): sub for mid, sub in df_test.groupby('molecule_id', sort=False)}
    scores_cos = {}
    pred_fp_by_mid_fm = {}   # (mid, fm) -> float32 (4096,)
    cand_fp_cache = {}       # smi -> (fm, float32(4096), prod)
    fails = collections.Counter()
    n_scored_mols = 0

    for mid, smis in pools_by_mid.items():
        sub = by_mid.get(mid)
        if sub is None:
            fails['missing_query'] += 1
            continue
        t_m0 = time.time()
        grouped = {}
        for smi in smis:
            if smi not in cand_fp_cache:
                try:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is None or mol.GetNumAtoms() == 0 or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
                        cand_fp_cache[smi] = None
                    else:
                        obj = api.data.Mol(mol=mol, smiles=smi)
                        fm = obj.get_molform()
                        if not fm or not api.utils.has_valid_els(fm):
                            cand_fp_cache[smi] = None
                        else:
                            dense = api.utils.formula_to_dense(fm)
                            prod = math.prod(int(x) + 1 for x in dense if x > 0)
                            if (dense < 0).any() or (dense >= 255).any() or prod > max_subform_prod:
                                cand_fp_cache[smi] = None
                            else:
                                fp = fp_feat.featurize(obj).astype(np.float32)
                                cand_fp_cache[smi] = (fm, fp, prod)
                except Exception:
                    cand_fp_cache[smi] = None
            entry = cand_fp_cache[smi]
            if entry is not None:
                grouped.setdefault(entry[0], []).append((smi, entry[1], entry[2]))

        # Score formulas (prioritize leader's formula first so timeout never drops the main isomer group!)
        lead_fm = cand_fp_cache.get(smis[0])[0] if (smis and cand_fp_cache.get(smis[0]) is not None) else None
        fm_order = sorted(grouped.keys(), key=lambda f: (0 if f == lead_fm else 1, -len(grouped[f])))
        mol_sc = {}
        for fm in fm_order:
            if time.time() - t_m0 > per_mol_cap_s:
                fails['per_mol_timeout'] += 1
                break
            members = grouped[fm]
            prod = members[0][2]
            feats = []
            for ri, row in enumerate(sub.to_dict('records')):
                if time.time() - t_m0 > per_mol_cap_s:
                    break
                ad = str(row.get('adduct', ''))
                mode = str(row.get('ionization_mode', 'positive')).lower()
                if ad not in supported_adds or mode not in ('positive', '+', 'pos'):
                    continue
                try:
                    prec = float(row['precursor_mz'])
                    mz = np.asarray(row['ms2_mzs'], dtype=float)
                    it = np.asarray(row['ms2_normalized_intensities'], dtype=float)
                    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
                    mz, it = mz[keep], it[keep]
                    if not len(mz):
                        continue
                    spec = api.utils.process_spec_file({'parentmass': prec}, [('measured_row', np.column_stack((mz, it)))])
                    if spec is None or len(spec) == 0 or len(spec) * prod * 8 > max_enum_bytes:
                        continue
                    nm = hashlib.sha256(f'{mid}|{fm}|{ri}'.encode()).hexdigest()[:24]
                    tree = api.utils.get_output_dict(spec_name=nm, spec=spec, form=fm, mass_diff_type='ppm', mass_diff_thresh=20, ion_type=ad)
                    if tree['output_tbl'] is None or not tree['output_tbl']['formula']:
                        continue
                    p_json = workdir / f'{nm}.json'
                    p_json.write_text(json.dumps(tree), encoding='utf-8')
                    spec_feat.spec_name_to_subform_file[nm] = p_json
                    spec_obj = api.data.Spectra(spectra_name=nm, spectra_formula=fm, instrument=str(row.get('instrument_type', '')))
                    feats.append(spec_feat.featurize(spec_obj))
                except Exception:
                    fails['feat_err'] += 1
            if not feats:
                continue
            batch = spec_feat.collate_fn(feats)
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(DEVICE)
            with torch.inference_mode():
                pred, _ = model.encode_spectra(batch)
            pred_np = pred.float().cpu().numpy()   # [n_spec, 4096]
            pred_mean = pred_np.mean(axis=0)
            pred_fp_by_mid_fm[(mid, fm)] = pred_mean.astype(np.float16)
            fps = np.stack([x[1] for x in members], axis=0)
            denom = np.linalg.norm(pred_np, axis=1, keepdims=True) * np.linalg.norm(fps, axis=1)[None, :]
            cos_mat = np.clip((pred_np @ fps.T) / np.maximum(denom, 1e-8), 0.0, 1.0)
            vals = cos_mat.mean(axis=0)
            for (smi, _, _), val in zip(members, vals):
                mol_sc[smi] = float(val)
        if mol_sc:
            scores_cos[mid] = mol_sc
            n_scored_mols += 1
    del model, ck
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elapsed = time.time() - t0
    print(f'[{tag}] Scored {n_scored_mols}/{len(pools_by_mid)} mols in {elapsed:.1f}s ({elapsed/max(n_scored_mols,1):.2f}s/mol) | fails={dict(fails)}', flush=True)
    return dict(cos=scores_cos, pred_fp=pred_fp_by_mid_fm, cand_fp={k: v[1].astype(np.uint8) for k, v in cand_fp_cache.items() if v is not None},
                cand_fm={k: v[0] for k, v in cand_fp_cache.items() if v is not None}, seconds=elapsed, fails=dict(fails))


MIST_CACHE_P = DRIVE_V / 'mist_val396_scores_v1.pt'
MIST_PKG = dl_ds('ahmedberatozer/casmi26-mist-msg-v1', 'mist_msg_v1')
MIST_CKPT = list(MIST_PKG.rglob('mist_fp.ckpt'))[0]

if MIST_CACHE_P.is_file():
    MIST_RES = torch.load(str(MIST_CACHE_P), map_location='cpu', weights_only=False)
    print(f'[INSTANT LOAD] MIST cache ({len(MIST_RES["cos"])} mols) from {MIST_CACHE_P}', flush=True)
else:
    pos_pools = {m: BASE_TOP25[m] for m in SLICES['POS_365'] if len(BASE_TOP25[m]) >= 2}
    MIST_RES = score_pools_mist(MIST_PKG, MIST_CKPT, pos_pools, VAL_TEST_DF, LOCAL / 'mist_work', per_mol_cap_s=12.0, tag='MIST_MSG_FP')
    torch.save(MIST_RES, str(MIST_CACHE_P))
    print(f'[SAVED] {MIST_CACHE_P}', flush=True)

MIST_COS = MIST_RES['cos']

# Compute strictly 5-fold OOF CSI:FingerID Modified Platt log-odds for MIST!
MIST_PLATT = {}
try:
    m_with_fp = sorted([m for m in MIST_COS if m in TRUTH_KEYS])
    # Collect (mid, pred_fp, true_fp) on the true molecule's formula
    valid_pairs = []
    for m in m_with_fp:
        tk = TRUTH_KEYS[m]
        true_smi = next((s for s in BASE_TOP25[m] if metric_key_and_fm(s)[0] == tk and s in MIST_RES['cand_fp']), None)
        if true_smi is None:
            continue
        fm = MIST_RES['cand_fm'][true_smi]
        if (m, fm) in MIST_RES['pred_fp']:
            valid_pairs.append((m, MIST_RES['pred_fp'][(m, fm)].astype(np.float32), MIST_RES['cand_fp'][true_smi].astype(np.float32)))
    if len(valid_pairs) >= 50:
        P_all = np.stack([x[1] for x in valid_pairs], axis=0)   # [N, 4096]
        Y_all = np.stack([x[2] for x in valid_pairs], axis=0)   # [N, 4096]
        fold_ids = np.arange(len(valid_pairs)) % 5
        mid_to_fold = {valid_pairs[i][0]: int(fold_ids[i]) for i in range(len(valid_pairs))}
        # Compute per-fold bit sensitivity/specificity (CSI:FingerID Bayesian log-odds!)
        eps = 1e-3
        fold_stats = {}
        for f in range(5):
            tr = (fold_ids != f)
            yt = Y_all[tr]; pt = P_all[tr]
            # Per-bit smoothed prior & calibrated sensitivity/specificity
            pos_n = yt.sum(axis=0) + 1.0
            neg_n = (1.0 - yt).sum(axis=0) + 1.0
            sens = np.clip(((pt >= 0.5) & (yt > 0.5)).sum(axis=0) / pos_n, 0.05, 0.995)
            spec = np.clip(((pt < 0.5) & (yt < 0.5)).sum(axis=0) / neg_n, 0.05, 0.995)
            # Soft CSI:FingerID expected log-likelihood using continuous predicted p_j and bit reliability (sens, spec)
            rel = np.clip(sens + spec - 1.0, 0.05, 0.99)   # Youden J bit reliability
            fold_stats[f] = (rel.astype(np.float32), (pos_n / (pos_n + neg_n)).astype(np.float32))
        for m in MIST_COS:
            f = mid_to_fold.get(m, 0)
            rel, prior = fold_stats[f]
            d_pl = {}
            for smi in MIST_COS[m]:
                fm = MIST_RES['cand_fm'].get(smi)
                if fm is None or (m, fm) not in MIST_RES['pred_fp'] or smi not in MIST_RES['cand_fp']:
                    continue
                p = np.clip(MIST_RES['pred_fp'][(m, fm)].astype(np.float32), eps, 1.0 - eps)
                y = MIST_RES['cand_fp'][smi].astype(np.float32)
                # Reliability-weighted log-likelihood ratio against bit prior (rare-bit upweighting!)
                ll = y * np.log(p / np.clip(prior, eps, 1.0 - eps)) + (1.0 - y) * np.log((1.0 - p) / np.clip(1.0 - prior, eps, 1.0 - eps))
                d_pl[smi] = float((rel * ll).sum())
            if d_pl:
                MIST_PLATT[m] = d_pl
        print(f'[MIST OOF Modified Platt] Computed strictly 5-fold OOF Bayesian LLR for {len(MIST_PLATT)} mols', flush=True)
except Exception as e:
    print(f'[MIST Platt warning] {e}', flush=True)


# ==============================================================================
# PART 3: IN-SAMPLE vs ZERO-LEAK REALITY CHECK + V18-A/B/C + WEAK STRESS TEST
# ==============================================================================
print('\n' + '=' * 80)
print('PART 3: TRUE APPLES-TO-APPLES SAME-FORMULA SOLO MRR@25 (IN-SAMPLE vs ZERO-LEAK)')
print('=' * 80, flush=True)

for _sfm in (True, False):
    print(f'\n--- {"SAME-FORMULA ISOMERS ONLY (Apples-to-Apples!)" if _sfm else "ALL TOP-25 MULTI-FORMULA"} ---')
    solo_mrr_report('ICEBERG (Zero-Leak)', ICE_OUT, same_fm_only=_sfm)
    solo_mrr_report('GLACIER H1N1 (Zero-Leak)', GL_OUT, same_fm_only=_sfm)
    solo_mrr_report('DreaMS 2-Fold Cos (Zero-Leak)', DM2_COS, same_fm_only=_sfm)
    solo_mrr_report('MIST MSG Cos (Zero-Leak)', MIST_COS, same_fm_only=_sfm)
    if MIST_PLATT:
        solo_mrr_report('MIST MSG Platt (Zero-Leak)', MIST_PLATT, same_fm_only=_sfm)
    print('  ' + '-' * 105)
    if JNL_OLD is not None:
        solo_mrr_report('V10 [OLD IN-SAMPLE final+cv]', JNL_OLD['v10'], same_fm_only=_sfm)
    solo_mrr_report('V10 [ZERO-LEAK best_val]', V10_CV, same_fm_only=_sfm)
    if JNL_OLD is not None:
        solo_mrr_report('V9  [OLD IN-SAMPLE final]', JNL_OLD['v9'], same_fm_only=_sfm)
    solo_mrr_report('V9  [ZERO-LEAK best_val]', V9_CV, same_fm_only=_sfm)
    if JNL_OLD is not None:
        solo_mrr_report('CP  [OLD IN-SAMPLE final]', JNL_OLD['cp'], same_fm_only=_sfm)
    solo_mrr_report('CP  [ZERO-LEAK best_val]', CP_CV, same_fm_only=_sfm)
    if JNL_OLD is not None:
        solo_mrr_report('V11 [OLD IN-SAMPLE 0.6/0.4]', JNL_OLD['v11'], same_fm_only=_sfm)
    solo_mrr_report('V11 [ZERO-LEAK best_val]', V11_CV, same_fm_only=_sfm)


def run_step6(v10, v9, cp, v11, dm_w_neg=0.28, dm_w_pos=0.0, mist_dict=None, mist_w_pos=0.0):
    out = {}
    for m in ALL_MIDS:
        cs = BASE_TOP25[m]
        fms = TOP25_FMS[m]
        if len(cs) <= 2:
            out[m] = list(cs)
            continue
        di, dg = ICE_OUT.get(m, {}), GL_OUT.get(m, {})
        d10, d9, dcp, d11 = v10.get(m, {}), v9.get(m, {}), cp.get(m, {}), v11.get(m, {})
        ddm = DM2_COS.get(m, {})
        dmist = mist_dict.get(m, {}) if mist_dict is not None else {}
        hi = any(v is not None for v in di.values())
        hg = any(v is not None for v in dg.values())
        hm = (mist_w_pos > 0.0) and any(v is not None for v in dmist.values())
        if hi and hg:
            sdicts = [di, dg, d10, d9, dcp, d11]
            lams = [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
            if dm_w_pos > 0.0:
                scale = 1.0 - dm_w_pos
                sdicts.append(ddm); lams = [x * scale for x in lams] + [dm_w_pos]
            if hm:
                scale = 1.0 - mist_w_pos
                sdicts.append(dmist); lams = [x * scale for x in lams] + [mist_w_pos]
        elif hi or hg:
            sdicts = [di if hi else dg, d10, d9, dcp, d11]
            lams = [0.40, 0.26, 0.12, 0.12, 0.10]
            if dm_w_pos > 0.0:
                scale = 1.0 - dm_w_pos
                sdicts.append(ddm); lams = [x * scale for x in lams] + [dm_w_pos]
            if hm:
                scale = 1.0 - mist_w_pos
                sdicts.append(dmist); lams = [x * scale for x in lams] + [mist_w_pos]
        else:
            if dm_w_neg > 0.0:
                sdicts = [ddm, d10, d9, dcp, d11]
                base_neg = [0.48, 0.22, 0.16, 0.14]
                scale = 1.0 - dm_w_neg
                lams = [dm_w_neg] + [x * scale for x in base_neg]
            else:
                sdicts = [d10, d9, dcp, d11]
                lams = [0.48, 0.22, 0.16, 0.14]
        rest = cs[1:]
        ord_r = gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], fms[1:], sdicts, lams, top_n=len(rest), min_covered=2)
        out[m] = [cs[0]] + [rest[i] for i in ord_r]
    return out


print('\n' + '=' * 80)
print('PART 3B: ZERO-LEAK STEP-6 WEIGHTS & MIST ABLATION (best_validation_*.pt ONLY!)')
print('=' * 80, flush=True)

base_rr, base_r1 = eval_lists(BASE_TOP25)
l_0526_cv = run_step6(V10_CV, V9_CV, CP_CV, V11_CV, dm_w_neg=0.0, dm_w_pos=0.0)
rr_0526_cv, r1_0526_cv, _ = report_arm('00_ZeroLeak_0526_KEEP1 (vs Base)', l_0526_cv, base_rr, base_r1)

for w_neg in (0.20, 0.28, 0.35, 0.45):
    l_a = run_step6(V10_CV, V9_CV, CP_CV, V11_CV, dm_w_neg=w_neg, dm_w_pos=0.0)
    report_arm(f'V18-A_ZeroLeak_wNeg={w_neg:.2f} (vs 0526)', l_a, rr_0526_cv, r1_0526_cv)

l_v18a_cv = run_step6(V10_CV, V9_CV, CP_CV, V11_CV, dm_w_neg=0.28, dm_w_pos=0.0)
rr_v18a_cv, r1_v18a_cv = eval_lists(l_v18a_cv)

for w_pos in (0.08, 0.12, 0.16):
    l_dp = run_step6(V10_CV, V9_CV, CP_CV, V11_CV, dm_w_neg=0.28, dm_w_pos=w_pos)
    report_arm(f'+DreaMS_Pos w={w_pos:.2f} (vs V18-A_ZL)', l_dp, rr_v18a_cv, r1_v18a_cv)

for m_lbl, m_dict in [('MIST_Cos', MIST_COS)] + ([('MIST_Platt', MIST_PLATT)] if MIST_PLATT else []):
    for wm in (0.08, 0.12, 0.18, 0.25):
        l_m = run_step6(V10_CV, V9_CV, CP_CV, V11_CV, dm_w_neg=0.28, dm_w_pos=0.0, mist_dict=m_dict, mist_w_pos=wm)
        report_arm(f'+{m_lbl} wPos={wm:.2f} (vs V18-A_ZL)', l_m, rr_v18a_cv, r1_v18a_cv)


# ── Part 3C: Zero-Leak Arm 'b' (6v vs 7v vs 8v+MIST) + Synthetic `_weak_group` Stress Test ──
print('\n' + '=' * 80)
print('PART 3C: ZERO-LEAK ARM b (6v vs 7v vs 8v+MIST) & SYNTHETIC _WEAK_GROUP STRESS TEST')
print('=' * 80, flush=True)


def z_within(L, d):
    vals = [(s, float(d[s])) for s in L if s in d and d[s] is not None and math.isfinite(float(d[s]))]
    if len(vals) < 2:
        return {}
    arr = np.array([v for _, v in vals], dtype=np.float64)
    sd = float(arr.std())
    if sd <= 1e-12:
        return {s: 0.0 for s, _ in vals}
    mu = float(arr.mean())
    return {s: (v - mu) / sd for s, v in vals}


def eval_arm_b(lists_in, v10, v9, cp, v11, use_dm=True, mist_dict=None, max_rk=3, min_z=0.02, cap=12, within_fm_z=False):
    cand_swaps = []
    for m in ALL_MIDS:
        L = lists_in[m]
        if len(L) < 2:
            continue
        di, dg = ICE_OUT.get(m, {}), GL_OUT.get(m, {})
        hi = any(v is not None for v in di.values())
        hg = any(v is not None for v in dg.values())
        if not (hi or hg):
            continue
        lead = L[0]
        lfm = metric_key_and_fm(lead)[1]
        if not lfm:
            continue
        same = [s for s in L[1:] if metric_key_and_fm(s)[1] == lfm]
        if not same:
            continue
        z_scope = ([lead] + same) if within_fm_z else L
        voters = []
        if hi:
            voters.append(('ICE', di, 0.25))
        if hg:
            voters.append(('GL', dg, 0.25))
        voters += [('V10', v10.get(m, {}), 0.22), ('V9', v9.get(m, {}), 0.10), ('CP', cp.get(m, {}), 0.10), ('V11', v11.get(m, {}), 0.08)]
        if use_dm:
            voters.append(('DM', DM2_COS.get(m, {}), 0.10))
        if mist_dict is not None and any(v is not None for v in mist_dict.get(m, {}).values()):
            voters.append(('MIST', mist_dict.get(m, {}), 0.10))
        Z = [(nm, z_within(z_scope, d), w) for nm, d, w in voters]
        if any(lead not in z for _, z, _ in Z):
            continue
        best = None
        for idx_c, c in enumerate(L[1:], 2):
            if idx_c > max_rk or metric_key_and_fm(c)[1] != lfm:
                continue
            if any(c not in z for _, z, _ in Z):
                continue
            dzs = [z[c] - z[lead] for _, z, _ in Z]
            mn = min(dzs)
            if mn < min_z:
                continue
            wsum = sum(w for _, _, w in Z)
            fused = sum(w * dz for (_, _, w), dz in zip(Z, dzs)) / wsum
            if fused <= 0.0:
                continue
            cand = (fused, mn, idx_c, c)
            if best is None or cand[0] > best[0]:
                best = cand
        if best is not None:
            cand_swaps.append((best[0], best[1], best[2], m, best[3]))
    cand_swaps.sort(key=lambda t: -t[0])
    chosen = cand_swaps[:cap]
    out = dict(lists_in)
    for _, _, _, m, chal in chosen:
        L = lists_in[m]
        out[m] = [chal, L[0]] + [s for s in L[1:] if s != chal]
    return out, chosen


for lbl, use_dm, mdict, wf in [
    ('ArmB_6v_ZL (c<=3, z>=0.02)', False, None, False),
    ('ArmB_7v_ZL_V18C (c<=3, z>=0.02)', True, None, False),
    ('ArmB_7v_ZL_WithinFM_Z (c<=3, z>=0.02)', True, None, True),
    ('ArmB_8v_ZL_+MIST_Cos (c<=3, z>=0.02)', True, MIST_COS, False),
    ('ArmB_8v_ZL_+MIST_Platt (c<=3, z>=0.02)', True, MIST_PLATT if MIST_PLATT else None, False),
]:
    if 'MIST_Platt' in lbl and not MIST_PLATT:
        continue
    out_b, ch_b = eval_arm_b(l_v18a_cv, V10_CV, V9_CV, CP_CV, V11_CV, use_dm=use_dm, mist_dict=mdict, max_rk=3, min_z=0.02, cap=12, within_fm_z=wf)
    report_arm(f'{lbl} (n={len(ch_b)})', out_b, rr_v18a_cv, r1_v18a_cv)

# Synthetic `_weak_group` Stress Test:
# Simulate 200 timsNP POS lists where true answer is at R1 (40% of mols) or MISSING from R2-25 (60% of mols) —
# matching ishankarnick's real hidden-test `_weak_group` distribution!
tnp_pos_r1_true = [m for m in SLICES['timsNP_POS'] if r1_v18a_cv[m] == 1]
fake_weak = {}
for m in SLICES['timsNP_POS']:
    tk = TRUTH_KEYS[m]
    L = list(l_v18a_cv[m])
    # Delete truth from R2-25 so R2-25 holds ZERO true answers (exact _weak_group stress test!)
    L_weak = [L[0]] + [s for s in L[1:] if metric_key_and_fm(s)[0] != tk]
    fake_weak[m] = L_weak
_, ch_weak = eval_arm_b(fake_weak, V10_CV, V9_CV, CP_CV, V11_CV, use_dm=True, mist_dict=None, max_rk=3, min_z=0.02, cap=99)
r1_killed = sum(1 for _, _, _, m, _ in ch_weak if metric_key_and_fm(fake_weak[m][0])[0] == TRUTH_KEYS[m])
print(f'  [SYNTHETIC _WEAK_GROUP STRESS TEST on {len(SLICES["timsNP_POS"])} timsNP_POS (R2-25 truth deleted)]: '
      f'Arm b 7v FIRED {len(ch_weak)} times | 0 WINS | DESTROYED {r1_killed} true R1s (MRR tax = {-0.5*r1_killed/len(SLICES["timsNP_POS"]):+.5f})!', flush=True)


# ==============================================================================
# PART 4: MULTI-PARADIGM `V18-E` COCONUT 477k RESCUE PROOF (100% ZERO-LEAK!)
# ==============================================================================
print('\n' + '=' * 80)
print('PART 4: MULTI-PARADIGM V18-E COCONUT 477k OUTSIDE CHECK (ZERO-LEAK V10..V11 + DreaMS + MIST)')
print('=' * 80, flush=True)

COCO_DIR = dl_ds('coltondowning/natural-product-structure-library-full', 'coconut477k')
coco_df = pd.read_parquet(COCO_DIR / 'structures.parquet', columns=['smiles', 'inchikey14', 'exact_mass'])
coco_morg = np.load(COCO_DIR / 'morgan_2048_r2.npy', mmap_mode='r')
coco_macc = np.load(COCO_DIR / 'maccs_166.npy', mmap_mode='r')
coco_mass = coco_df['exact_mass'].to_numpy(dtype=np.float64)
coco_smis = coco_df['smiles'].to_numpy()
order_m = np.argsort(coco_mass)
coco_mass_s = coco_mass[order_m]

ADDUCT_DELTA = {
    '[M+H]+': (-1.007276, 1.0), '[M-H]-': (+1.007276, 1.0), '[M+Na]+': (-22.989218, 1.0),
    '[M+NH4]+': (-18.033823, 1.0), '[M+K]+': (-38.963158, 1.0), '[M+H-H2O]+': (+17.003289, 1.0),
    '[M-H2O+H]+': (+17.003289, 1.0), '[M+CH2O2-H]-': (-44.998201, 1.0), '[M+FA-H]-': (-44.998201, 1.0),
    '[M+Cl]-': (-34.969402, 1.0), '[M-H2O-H]-': (+19.017841, 1.0), '[M-H-H2O]-': (+19.017841, 1.0),
    '[2M+H]+': (-1.007276, 2.0), '[2M-H]-': (+1.007276, 2.0), '[2M+Na]+': (-22.989218, 2.0),
}


def query_coco_ppm(neutral_mass: float, ppm: float = 5.0):
    tol = max(0.002, neutral_mass * ppm * 1e-6)
    lo = int(np.searchsorted(coco_mass_s, neutral_mass - tol, side='left'))
    hi = int(np.searchsorted(coco_mass_s, neutral_mass + tol, side='right'))
    return order_m[lo:hi]


# Load DreaMS inference helper for Stage-2 512-d cosine scoring on COCONUT pools
for d_code in (DRIVE_D / 'export' / 'kaggle_pkg', DRIVE_D / 'code'):
    if d_code.is_dir() and str(d_code) not in sys.path:
        sys.path.insert(0, str(d_code))
import dreams_infer as dm

COCO_MULTI_CACHE = DRIVE_V / 'coconut_top20_multimodel_ZEROLK_v1.pt'
if COCO_MULTI_CACHE.is_file():
    CM = torch.load(str(COCO_MULTI_CACHE), map_location='cpu', weights_only=False)
    print(f'[INSTANT LOAD] Multi-model COCONUT cache ({len(CM["pools"])} mols) from {COCO_MULTI_CACHE}', flush=True)
else:
    t0 = time.time()
    # Stage-1 Head-1 prefilter (exact LogOdds + Soft-Tanimoto, 100% recall @ Top-60) -> Stage-2 2-Fold DreaMS (Top-20) on ALL 246 timsNP!
    coco_ik14 = coco_df['inchikey14'].astype(str).to_numpy()
    prior_2214 = torch.cat([FP_PRIOR_AVG[:2048], FP_PRIOR_AVG[3930:4096]], dim=0).clamp(1e-4, 1.0 - 1e-4).numpy()
    prefilt60 = {}
    pool_sizes = {}
    for m in SLICES['timsNP']:
        rows = QROWS.get(m, [])
        nms = []
        for r in rows:
            ad = str(getattr(r, 'adduct', '') or '').strip().replace(' ', '')
            if ad in ADDUCT_DELTA:
                delta, mult = ADDUCT_DELTA[ad]
                pmz = float(r.precursor_mz)
                if math.isfinite(pmz) and pmz > 30.0:
                    nms.append((pmz + delta) / mult)
        if not nms or m not in SPEC_FP_AVG:
            continue
        nm = float(np.median(nms))
        ix = query_coco_ppm(nm, 5.0)
        if len(ix) == 0:
            ix = query_coco_ppm(nm, 10.0)
        if len(ix) > 1:
            _, u_pos = np.unique(coco_ik14[ix], return_index=True)
            ix = ix[np.sort(u_pos)]
        pool_sizes[m] = len(ix)
        if len(ix) == 0:
            continue
        # Head-1 Morgan2048 + MACCS166 exact bit-aligned LogOdds + Soft-Tanimoto prefilter
        qfp = SPEC_FP_AVG[m].numpy().astype(np.float32)
        p_cat = np.concatenate([np.clip(qfp[:2048], 1e-5, 1.0 - 1e-5), np.clip(qfp[3930:4096], 1e-5, 1.0 - 1e-5)], axis=0)
        w_pos = np.log(p_cat / prior_2214)
        w_neg = np.log((1.0 - p_cat) / (1.0 - prior_2214))
        dw = (w_pos - w_neg).astype(np.float32)
        bm = np.unpackbits(coco_morg[ix], axis=1, bitorder='big')[:, :2048].astype(np.float32)
        ba = np.unpackbits(coco_macc[ix], axis=1, bitorder='big')[:, 1:167].astype(np.float32)
        assert bm.shape[1] == 2048 and ba.shape[1] == 166
        xcat = np.concatenate([bm, ba], axis=1)
        lo = (xcat @ dw) + float(w_neg.sum())
        inter = xcat @ p_cat.astype(np.float32)
        tani = inter / np.maximum(xcat.sum(axis=1) + float(p_cat.sum()) - inter, 1e-6)
        if len(ix) >= 2:
            sd_lo, sd_ta = float(np.std(lo)), float(np.std(tani))
            z_lo = (lo - float(np.mean(lo))) / sd_lo if sd_lo > 1e-8 else np.zeros_like(lo)
            z_ta = (tani - float(np.mean(tani))) / sd_ta if sd_ta > 1e-8 else np.zeros_like(tani)
            h1_sc = 0.65 * z_lo + 0.35 * z_ta
        else:
            h1_sc = lo
        top_o = np.argsort(-h1_sc)[:60]
        prefilt60[m] = [(str(coco_smis[ix[j]]), float(h1_sc[j])) for j in top_o]

    # Stage-2A: 2-Fold DreaMS 512-d Cosine on all Stage-1 candidates -> take Top-20 per mol!
    uniq_c60 = sorted({s for lst in prefilt60.values() for s, _ in lst})
    c_smis, c_fps, c_dss = [], [], []
    for s in uniq_c60:
        rf = dm.featurize_molecule_fp_desc(s)
        if rf is not None:
            c_smis.append(s); c_fps.append(rf[0]); c_dss.append(rf[1])
    c_idx = {s: i for i, s in enumerate(c_smis)}
    fp_arr = np.stack(c_fps, axis=0); ds_arr = np.stack(c_dss, axis=0)

    fold_embs = []
    for ck_p in (DRIVE_D / 'ckpts' / 'best_dreams_fold0.pt', DRIVE_D / 'ckpts' / 'best_dreams_fold1.pt'):
        mod, _ = dm.load_dreams_checkpoint(ck_p, device=DEVICE)
        em_l = []
        with torch.no_grad():
            for i0 in range(0, len(c_smis), 1024):
                fb = torch.from_numpy(dm.unpack_fp_batch(fp_arr[i0:i0+1024])).to(DEVICE)
                db = torch.from_numpy(ds_arr[i0:i0+1024]).to(DEVICE)
                with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda'), dtype=AMP_DTYPE):
                    em_l.append(mod.encode_molecule(fb, db).float().cpu())
        fold_embs.append(torch.cat(em_l, dim=0).numpy())
        del mod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    top20_pools = {}
    dm_scores_coco = {}
    for m, lst in prefilt60.items():
        if m not in SPEC_EMB_F0 or m not in SPEC_EMB_F1:
            continue
        q0 = SPEC_EMB_F0[m].numpy(); q1 = SPEC_EMB_F1[m].numpy()
        sc_l = []
        seen_k = set()
        for s, h1s in lst:
            ci = c_idx.get(s)
            if ci is None:
                continue
            sc = 0.5 * (float(fold_embs[0][ci] @ q0) + float(fold_embs[1][ci] @ q1))
            sc_l.append((sc, h1s, s))
        sc_l.sort(key=lambda t: (-t[0], -t[1]))
        dedup = []
        d_dm = {}
        for sc, _, s in sc_l:
            k = metric_key_and_fm(s)[0]
            if not k or k in seen_k:
                continue
            seen_k.add(k)
            dedup.append(s)
            d_dm[s] = sc
            if len(dedup) >= 20:
                break
        if len(dedup) >= 2:
            top20_pools[m] = dedup
            dm_scores_coco[m] = d_dm
    print(f'[COCONUT Stage-2A DreaMS] Built {len(top20_pools)} deduped Top-20 pools in {time.time()-t0:.1f}s', flush=True)

    # Stage-2B: Score ALL Top-20 COCONUT pools with ZERO-LEAK jnliang V10_CV, V9_CV, CP_CV, V11_CV + MIST!
    jnl_coco = score_pools_jnliang_zeroleak(top20_pools, QROWS, JNL_CKPTS, tag='COCONUT_Top20_ZEROLEAK')
    mist_coco = score_pools_mist(MIST_PKG, MIST_CKPT, top20_pools, VAL_TEST_DF, LOCAL / 'mist_coco_work', per_mol_cap_s=8.0, tag='COCONUT_Top20_MIST')

    CM = dict(pools=top20_pools, pool_sizes=pool_sizes, dm=dm_scores_coco, mist=mist_coco['cos'],
              v10=jnl_coco['v10'], v9=jnl_coco['v9'], cp=jnl_coco['cp'], v11=jnl_coco['v11'])
    torch.save(CM, str(COCO_MULTI_CACHE))
    print(f'[SAVED] {COCO_MULTI_CACHE}', flush=True)


def eval_coco_ranking(label, weights: dict, subset_mids=None):
    """Evaluate blind Outside Check on COCONUT Top-20 pools using z-scored weighted ensemble."""
    mids = subset_mids if subset_mids is not None else sorted(CM['pools'].keys())
    mrr_raw, ev_lock2, ev_lock3 = [], [], []
    r1 = r3 = r5 = r8 = 0
    for m in mids:
        tk = TRUTH_KEYS[m]
        cs = CM['pools'][m]
        # Z-score each active channel across the Top-20 COCONUT pool
        z_by_ch = {}
        for ch, w in weights.items():
            if w <= 0:
                continue
            d = CM[ch].get(m, {})
            z_by_ch[ch] = z_within(cs, d)
        scored = []
        for idx0, s in enumerate(cs):
            num = 0.0; den = 0.0
            for ch, w in weights.items():
                if w > 0 and s in z_by_ch.get(ch, {}):
                    num += w * z_by_ch[ch][s]; den += w
            sc = (num / den) if den > 0 else -1e9
            scored.append((sc, -idx0, s))
        scored.sort(key=lambda t: (-t[0], t[1]))
        rk = 999
        for i, (_, _, s) in enumerate(scored, 1):
            if metric_key_and_fm(s)[0] == tk:
                rk = i; break
        mrr_raw.append(1.0 / rk if rk <= 20 else 0.0)
        ev_lock2.append(1.0 / (2 + rk) if rk <= 10 else 0.0)   # R3-R12
        ev_lock3.append(1.0 / (3 + rk) if rk <= 8 else 0.0)    # R4-R11 (V18-D)
        if rk == 1: r1 += 1
        if rk <= 3: r3 += 1
        if rk <= 5: r5 += 1
        if rk <= 8: r8 += 1
    n = max(len(mids), 1)
    print(f'  {label:42s} (n={n:3d}) | MRR={np.mean(mrr_raw):.4f} | '
          f'R@1={100*r1/n:4.1f}% R@3={100*r3/n:4.1f}% R@5={100*r5/n:4.1f}% R@8={100*r8/n:4.1f}% | '
          f'EV(R4-11)={np.mean(ev_lock3):.4f} EV(R3-12)={np.mean(ev_lock2):.4f}', flush=True)


all_coco_mids = sorted(CM['pools'].keys())
dense_coco_mids = [m for m in all_coco_mids if CM['pool_sizes'].get(m, 0) >= 100]
sparse_coco_mids = [m for m in all_coco_mids if CM['pool_sizes'].get(m, 0) < 100]
print(f'[COCONUT POOL STRATIFICATION] ALL={len(all_coco_mids)} | DENSE(>=100 cands)={len(dense_coco_mids)} | SPARSE(<100 cands)={len(sparse_coco_mids)}', flush=True)

CONFIGS_COCO = [
    ('V18-D Baseline: DreaMS_2F SOLO',          dict(dm=1.0)),
    ('V10_CV SOLO',                              dict(v10=1.0)),
    ('MIST_MSG SOLO (POS-only)',                 dict(mist=1.0)),
    ('4-Model jnliang_CV (V10+V9+CP+V11)',       dict(v10=0.45, v9=0.20, cp=0.20, v11=0.15)),
    ('V18-E Blend A: 0.35 DM + 0.65 JNL_CV',     dict(dm=0.35, v10=0.30, v9=0.13, cp=0.12, v11=0.10)),
    ('V18-E Blend B: 0.25 DM + 0.75 JNL_CV',     dict(dm=0.25, v10=0.35, v9=0.15, cp=0.13, v11=0.12)),
    ('V18-E +MIST A: 0.25 DM+0.25 MIST+0.50 JNL', dict(dm=0.25, mist=0.25, v10=0.23, v9=0.10, cp=0.09, v11=0.08)),
    ('V18-E +MIST B: 0.20 DM+0.35 MIST+0.45 JNL', dict(dm=0.20, mist=0.35, v10=0.21, v9=0.09, cp=0.08, v11=0.07)),
]

print('\n--- [ALL 246 timsNP Blind Outside Check] ---')
for lbl, wts in CONFIGS_COCO:
    eval_coco_ranking(lbl, wts, all_coco_mids)

if dense_coco_mids:
    print(f'\n--- [HARD DENSE POOLS >=100 cands @ 5ppm (n={len(dense_coco_mids)})] ---')
    for lbl, wts in CONFIGS_COCO:
        eval_coco_ranking(lbl, wts, dense_coco_mids)

# Check In-Pool Distractor Tax when unconditionally vs confidence-gated injecting Top-8 into R4-11 on V18-A!
print('\n--- [IN-POOL DISTRACTOR TAX ON val396 timsNP (Worst-Case if V66AG already had truth!)] ---')
for lock_top, top_k, min_dm_cos, lbl in [
    (3, 8, -9.0, 'Unconditional R4-11 (V18-D exact)'),
    (2, 8, -9.0, 'Unconditional R3-10 (lock R1-2)'),
    (3, 8, 0.55, 'Conf-Gated R4-11 (coco_dm>=0.55)'),
    (3, 8, 0.65, 'Conf-Gated R4-11 (coco_dm>=0.65)'),
    (2, 8, 0.65, 'Conf-Gated R3-10 (coco_dm>=0.65)'),
]:
    wts = dict(dm=0.35, v10=0.30, v9=0.13, cp=0.12, v11=0.10)
    inj_lists = dict(l_v18a_cv)
    n_fired = 0
    for m in all_coco_mids:
        cs = CM['pools'][m]
        z_by_ch = {ch: z_within(cs, CM[ch].get(m, {})) for ch in wts}
        scored = []
        for idx0, s in enumerate(cs):
            num = sum(w * z_by_ch[ch][s] for ch, w in wts.items() if s in z_by_ch[ch])
            den = sum(w for ch, w in wts.items() if s in z_by_ch[ch])
            scored.append((num / den if den > 0 else -1e9, CM['dm'][m].get(s, -9.0), s))
        scored.sort(key=lambda t: -t[0])
        if scored[0][1] < min_dm_cos:
            continue
        L = l_v18a_cv[m]
        head = L[:lock_top]
        seen_k = {metric_key_and_fm(s)[0] for s in head}
        inj = []
        for _, dm_c, s in scored:
            if dm_c < min_dm_cos:
                continue
            k = metric_key_and_fm(s)[0]
            if k and k not in seen_k:
                seen_k.add(k); inj.append(s)
                if len(inj) >= top_k:
                    break
        if not inj:
            continue
        n_fired += 1
        tail = [s for s in L[lock_top:] if metric_key_and_fm(s)[0] not in seen_k]
        inj_lists[m] = (head + inj + tail)[:25]
    report_arm(f'{lbl} (fired={n_fired})', inj_lists, rr_v18a_cv, r1_v18a_cv, show_slices=('timsNP',))

print(f'\n[PHASE 3 ZERO-LEAK VERIFIER COMPLETE in {time.time()-T_START:.1f}s!]', flush=True)
