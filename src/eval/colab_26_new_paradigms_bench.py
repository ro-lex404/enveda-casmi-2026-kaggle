# -*- coding: utf-8 -*-
"""
colab_26_new_paradigms_bench.py
===============================
Fast (~6-8 min on Colab L4) Zero-Leak Multi-Paradigm Benchmark of 3 Brand-New CC0
Forward-Physics Architectures + Diagnostic-Peak Exclusivity (E_excl) on `val396`:
  1. `TimsNP-EdgeAttnDAG-V14` (CC0, `zjzdgrzh/casmi26-physbreak-isomer-v1`, 56-ch,
     `best_cv_v14_timsnp_dag.pt` strictly Murcko-disjoint zero-leak CV!)
     + `V14_E_excl` (IDF Diagnostic-Peak Exclusivity across K=25 isomers!)
  2. `GenFwdDAG-V12` (CC0, `raykkretzschmar/casmi26-gen-v12-rrkm`, 40-ch,
     2-seed `v12_ep18_best.pt` + `v12b_ep14_best.pt`)
  3. `NeuralRRKM-V1` (CC0, `raykkretzschmar/casmi26-gen-v12-rrkm`, 40-ch neural
     unimolecular fragmentation kinetics, `rrkm_v1_ep20_best.pt`)

Caches ALL new zero-leak `val396` score dicts permanently to:
  `/content/drive/MyDrive/casmi26_offline_val/new_paradigms_v12_rrkm_v14_val396_v1.pt`
so Step 2 (training our Antisymmetric Pairwise Same-Formula Comparator / Set-Transformer)
loads ALL 20+ orthogonal models instantly!
"""
from __future__ import annotations

import gc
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
if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
DRIVE_V.mkdir(parents=True, exist_ok=True)
LOCAL = Path('/content/new_paradigms_bench')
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
    from rdkit.Chem import rdMolDescriptors as rdmd
    from rdkit.Chem.MolStandardize import rdMolStandardize
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'], check=True)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors as rdmd
    from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

# ── Step 0: Download CC0 Datasets BEFORE CUDA init (so ProcessPoolExecutor forks cleanly!) ──
V10_DIR = LOCAL / 'v10_kit'
V12_DIR = LOCAL / 'v12_rrkm'
V14_DIR = LOCAL / 'v14_physbreak'
VAL_DIR = LOCAL / 'val396'

for d, slug in [
    (VAL_DIR, 'rohanalexbimal/casmi26-offline-val396-cache-v1'),
    (V10_DIR, 'jnliang/casmi26-scorer-v10-fwdfrag'),
    (V12_DIR, 'raykkretzschmar/casmi26-gen-v12-rrkm'),
    (V14_DIR, 'zjzdgrzh/casmi26-physbreak-isomer-v1'),
]:
    if not d.exists() or not any(d.iterdir()):
        d.mkdir(parents=True, exist_ok=True)
        print(f'[DL] {slug} -> {d}', flush=True)
        subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download', '-d', slug, '-p', str(d), '--unzip'], check=True)

for p in (str(V10_DIR), str(V12_DIR), str(V14_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import comb_frag_gnn_kit as cgkit
import ms_edge_attn_dag_v14 as v14m
import ms_gen_fwd_dag_v12 as v12m
import ms_neural_rrkm_v1 as rrkmm
import v6_phys_kit as kit6

VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))['prefusion']
VAL_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')
ALL_MIDS = sorted(VAL_TRUTH.keys())
BASE_TOP25 = {m: list(dict.fromkeys(E004.get(m, [])[:25])) for m in ALL_MIDS}
val_smis = sorted({s for cs in BASE_TOP25.values() for s in cs})


def _build_one_dag(s: str):
    RDLogger.DisableLog('rdApp.*')
    try:
        return s, cgkit.prepare_comb_dag_mol(s, max_atoms=96, max_frags=192)
    except Exception:
        return s, None


# ── Step 1: Build Shared Combinatorial DAG Cache ONLY if cache does not exist ──
CACHE_OUT = DRIVE_V / 'new_paradigms_v12_rrkm_v14_val396_v1.pt'
DAG_CACHE = {}
if not CACHE_OUT.is_file():
    t_dag = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    print(f'[DAG] Building shared combinatorial DAG cache for {len(val_smis):,} val396 SMILES ({n_workers} workers)...', flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, (s, res) in enumerate(ex.map(_build_one_dag, val_smis, chunksize=64), 1):
            DAG_CACHE[s] = res
            if i % 3000 == 0 or i == len(val_smis):
                n_ok = sum(1 for v in DAG_CACHE.values() if v is not None)
                print(f'  [DAG] {i:,}/{len(val_smis):,} ok={n_ok:,} ({time.time()-t_dag:.1f}s)', flush=True)
else:
    print(f'[DAG SKIP] Cache already exists at {CACHE_OUT}!', flush=True)

# ── NOW Initialize CUDA cleanly ──
import torch

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP = torch.bfloat16 if (DEV.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
print(f'\n[CUDA READY] Device={DEV} ({torch.cuda.get_device_name(0) if DEV.type == "cuda" else "CPU"}) | AMP={AMP}', flush=True)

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


def collate_dag_batch(cs):
    dags = [DAG_CACHE[s] if DAG_CACHE.get(s) is not None else DUMMY_DAG for s in cs]
    vg = [DAG_CACHE.get(s) is not None for s in cs]
    K = len(cs)
    gb = kit6.collate_graphs([d['g'] for d in dags], DEV)
    Ag = int(gb['max_a'])
    max_f = max(max(int(d['F']) for d in dags), 1)
    mret = torch.zeros((K, max_f, Ag), dtype=torch.float32, device=DEV)
    ff13 = torch.zeros((K, max_f, 13), dtype=torch.float32, device=DEV)
    fval = torch.zeros((K, max_f), dtype=torch.bool, device=DEV)
    db_l, ds_l, dd_l = [], [], []
    mr_np_l, el_l, fm_l, fn_l = [], [], [], []
    for ci, d in enumerate(dags):
        fn = int(d['F'])
        mr_np = cgkit.unpack_mret(d, Ag)
        mr_np_l.append(mr_np); el_l.append(d['el']); fm_l.append(d['mass']); fn_l.append(fn)
        if fn > 0:
            mret[ci, :fn, :Ag] = torch.from_numpy(mr_np).to(DEV)
            ff13[ci, :fn] = torch.from_numpy(d['ff13'].astype(np.float32)).to(DEV)
            fval[ci, :fn] = True
            e_src = d['dag_src']; e_dst = d['dag_dst']
            if len(e_src) > 0:
                db_l.append(np.full(len(e_src), ci, dtype=np.int64))
                ds_l.append(e_src.astype(np.int64))
                dd_l.append(e_dst.astype(np.int64))
    if db_l:
        dag_b = torch.from_numpy(np.concatenate(db_l)).to(DEV)
        dag_src = torch.from_numpy(np.concatenate(ds_l)).to(DEV)
        dag_dst = torch.from_numpy(np.concatenate(dd_l)).to(DEV)
    else:
        dag_b = torch.zeros((0,), dtype=torch.long, device=DEV)
        dag_src = torch.zeros((0,), dtype=torch.long, device=DEV)
        dag_dst = torch.zeros((0,), dtype=torch.long, device=DEV)
    return gb, mret, ff13, fval, dag_b, dag_src, dag_dst, vg, mr_np_l, el_l, fm_l, fn_l


def compute_e_excl_for_spectrum(mz_obs, it_obs, prec, ad, pol_i, fm_l, fg_l, p_np, fn_l, build_bins_fn, ppm_tol=15.0):
    """IDF Diagnostic-Peak Exclusivity E_excl across K candidates for one spectrum!"""
    K = len(fn_l)
    keep = (mz_obs >= 40.0) & (mz_obs < prec - 1.5) & (it_obs > 0.0)
    if not np.any(keep):
        return np.zeros(K, dtype=np.float64)
    pm = mz_obs[keep].astype(np.float64)
    pi = it_obs[keep].astype(np.float64)
    mx = float(pi.max())
    if mx > 0.0:
        km = pi >= mx * 0.002
        if np.any(km):
            pm, pi = pm[km], pi[km]
    tot = float(pi.sum())
    if tot <= 1e-12:
        return np.zeros(K, dtype=np.float64)
    o_sq = np.sqrt(pi / tot)
    M_pk = len(pm)
    hit_mat = np.zeros((K, M_pk), dtype=np.float64)
    for ci in range(K):
        fn = fn_l[ci]
        if fn <= 0 or fg_l[ci] is None:
            continue
        s2b, sir, bmz, U = build_bins_fn(fm_l[ci], fg_l[ci], ad, pol_i, prec, merge_da=0.003)
        if U <= 0:
            continue
        psq = np.maximum(p_np[ci, :fn, :].astype(np.float64), 0.0)
        p_int = np.bincount(s2b.ravel(), weights=((psq * psq) * sir).ravel(), minlength=U)
        ps = float(p_int.sum())
        if ps <= 1e-12:
            continue
        p_norm = p_int / ps
        idx = np.searchsorted(bmz, pm)
        tol = np.maximum(0.002, pm * ppm_tol * 1e-6)
        for k_i in range(M_pk):
            best_p = 0.0
            j = int(idx[k_i])
            if j < U and abs(bmz[j] - pm[k_i]) <= tol[k_i]:
                best_p = max(best_p, float(p_norm[j]))
            if j > 0 and abs(bmz[j - 1] - pm[k_i]) <= tol[k_i]:
                best_p = max(best_p, float(p_norm[j - 1]))
            hit_mat[ci, k_i] = best_p
    df = (hit_mat > 0.005).sum(axis=0).astype(np.float64)
    idf = np.log((K + 1.0) / (1.0 + df))
    return (np.sqrt(hit_mat) * (o_sq * idf)[None, :]).sum(axis=1)


def load_model_ckpt(cls, path: Path):
    ck = torch.load(str(path), map_location='cpu', weights_only=False)
    cfg = ck.get('cfg') or ck.get('model_cfg') or ck.get('config') if isinstance(ck, dict) else None
    net = cls(cfg).to(DEV) if cfg is not None else cls().to(DEV)
    sd = None
    if isinstance(ck, dict):
        for k in ('ema_state_dict', 'model_state_dict', 'state_dict', 'model', 'model_state'):
            if k in ck and isinstance(ck[k], dict):
                sd = ck[k]
                break
    if sd is None:
        sd = ck
    sd = {k.replace('_orig_mod.', ''): v for k, v in sd.items()}
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


@torch.inference_mode()
def score_model_val396(net, kind: str, with_excl: bool = False):
    """kind in ('v14', 'v12', 'rrkm')"""
    out_main, out_aux, out_excl = {}, {}, {}
    for mid in ALL_MIDS:
        cs = BASE_TOP25[mid]
        rows = VAL_ROWS.get(mid, [])[:32]
        if not rows or len(cs) < 2:
            continue
        gb, mret, ff13, fval, dag_b, dag_src, dag_dst, vg, mr_l, el_l, fm_l, fn_l = collate_dag_batch(cs)
        if sum(vg) < 2:
            continue
        K = len(cs)
        with torch.autocast(device_type='cuda', dtype=AMP, enabled=(DEV.type == 'cuda')):
            H, av, gm, adj, ae = net.encode_graphs(gb, edge_drop=0.0)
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
                key_c = (ad, aid, round(cev / 5.0) * 5.0, int(cek > 0.5), int(cest > 0.5), round(cesp / 5.0) * 5.0, pol_i, int(is_t > 0.5), round(prec, 1))
                cgroups[key_c].append((mz, it, prec))
            except Exception:
                continue
        if not cgroups:
            continue
        sc1 = np.zeros(K, dtype=np.float64)
        sc2 = np.zeros(K, dtype=np.float64)
        sce = np.zeros(K, dtype=np.float64)
        nsp = 0
        for (ad, aid, cer, cki, csi, csp, pol_i, iti, prr), spl in cgroups.items():
            t_aid = torch.full((K,), aid, dtype=torch.long, device=DEV)
            t_ce = torch.full((K,), float(cer), dtype=torch.float32, device=DEV)
            t_ck = torch.full((K,), float(cki), dtype=torch.float32, device=DEV)
            t_cs = torch.full((K,), float(csi), dtype=torch.float32, device=DEV)
            t_sp = torch.full((K,), float(csp), dtype=torch.float32, device=DEV)
            t_po = torch.full((K,), float(pol_i), dtype=torch.float32, device=DEV)
            t_it = torch.full((K,), float(iti), dtype=torch.float32, device=DEV)
            t_pr = torch.full((K,), float(prr), dtype=torch.float32, device=DEV)
            if kind == 'v14':
                _, ch_act = v14m.get_ion_channel_offsets_v14(ad, pol_i)
                with torch.autocast(device_type='cuda', dtype=AMP, enabled=(DEV.type == 'cuda')):
                    cond = net.encode_condition(t_aid, t_ce, t_ck, t_cs, t_sp, t_po, t_it, t_pr)
                    p = net.predict_from_graph_tokens(H, av, gm, adj, ae, mret, ff13, fval, dag_b, dag_src, dag_dst, cond,
                                                      torch.from_numpy(ch_act).to(DEV).unsqueeze(0).expand(K, -1))
                p_np = p.float().cpu().numpy()
                fg_l = [v14m.compute_frag_channel_gate_v14(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0: continue
                        cal_s, raw_c75, _, _ = v14m.score_forward_v14_tims_cal(
                            mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p_np[ci, :fn_l[ci], :]
                        )
                        sc1[ci] += cal_s; sc2[ci] += raw_c75
                    if with_excl:
                        sce += compute_e_excl_for_spectrum(mz, it, prec, ad, pol_i, fm_l, fg_l, p_np, fn_l, v14m.build_coalesced_bins_v14)
                    nsp += 1
            elif kind == 'v12':
                _, ch_act = v12m.get_ion_channel_offsets_v12(ad, pol_i)
                with torch.autocast(device_type='cuda', dtype=AMP, enabled=(DEV.type == 'cuda')):
                    cond = net.encode_condition(t_aid, t_ce, t_ck, t_cs, t_sp, t_po, t_it, t_pr)
                    p = net.predict_from_graph_tokens(H, av, gm, adj, ae, mret, ff13, fval, dag_b, dag_src, dag_dst, cond,
                                                      torch.from_numpy(ch_act).to(DEV).unsqueeze(0).expand(K, -1))
                p_np = p.float().cpu().numpy()
                fg_l = [v12m.compute_frag_channel_gate_v12(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0: continue
                        _, c75, _, es = v12m.score_forward_v12_multi_metric(
                            mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p_np[ci, :fn_l[ci], :]
                        )
                        sc1[ci] += c75; sc2[ci] += es
                    if with_excl:
                        sce += compute_e_excl_for_spectrum(mz, it, prec, ad, pol_i, fm_l, fg_l, p_np, fn_l, v12m.build_coalesced_bins_v12)
                    nsp += 1
            else:  # 'rrkm'
                _, ch_act = v12m.get_ion_channel_offsets_v12(ad, pol_i)
                with torch.autocast(device_type='cuda', dtype=AMP, enabled=(DEV.type == 'cuda')):
                    cchem = net.encode_chem_condition(t_aid, t_po, t_it, t_pr)
                    cfull = net.encode_full_condition(t_aid, t_ce, t_ck, t_cs, t_sp, t_po, t_it, t_pr)
                    p = net.predict_from_graph_tokens(H, av, gm, adj, ae, mret, ff13, fval, dag_b, dag_src, dag_dst,
                                                      cchem, cfull, t_ce, t_cs, t_sp,
                                                      torch.from_numpy(ch_act).to(DEV).unsqueeze(0).expand(K, -1))
                p_np = p.float().cpu().numpy()
                fg_l = [v12m.compute_frag_channel_gate_v12(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0: continue
                        _, c75, _, es = v12m.score_forward_v12_multi_metric(
                            mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p_np[ci, :fn_l[ci], :]
                        )
                        sc1[ci] += c75; sc2[ci] += es
                    nsp += 1
        if nsp > 0:
            out_main[mid] = {cs[i]: float(sc1[i] / nsp) for i in range(K) if vg[i]}
            out_aux[mid] = {cs[i]: float(sc2[i] / nsp) for i in range(K) if vg[i]}
            if with_excl:
                out_excl[mid] = {cs[i]: float(sce[i] / nsp) for i in range(K) if vg[i]}
    return out_main, out_aux, out_excl


# ── Step 2: Score ALL 4 New CC0 Checkpoints + E_excl & Cache to Drive! ──
if CACHE_OUT.is_file():
    NEW_SC = torch.load(str(CACHE_OUT), map_location='cpu', weights_only=False)
    print(f'[INSTANT CACHE LOAD] {CACHE_OUT} keys={list(NEW_SC.keys())}', flush=True)
else:
    NEW_SC = {}
    t1 = time.time()
    print('[SCORE 1/4] TimsNP-EdgeAttnDAG-V14 (56-ch, best_cv_v14_timsnp_dag.pt) + E_excl...', flush=True)
    m_v14 = load_model_ckpt(v14m.TimsNPEdgeAttnDAGV14, V14_DIR / 'best_cv_v14_timsnp_dag.pt')
    NEW_SC['v14_cv_cal'], NEW_SC['v14_cv_raw'], NEW_SC['v14_cv_excl'] = score_model_val396(m_v14, 'v14', with_excl=True)
    del m_v14; torch.cuda.empty_cache()
    print(f'  -> V14_cv done in {time.time()-t1:.1f}s ({len(NEW_SC["v14_cv_cal"])} mols)', flush=True)

    t1 = time.time()
    print('[SCORE 2/4] GenFwdDAG-V12a (v12_ep18_best.pt) + E_excl...', flush=True)
    m_v12a = load_model_ckpt(v12m.GenFwdDAGV12, V12_DIR / 'v12_ep18_best.pt')
    NEW_SC['v12a_c75'], NEW_SC['v12a_ent'], NEW_SC['v12a_excl'] = score_model_val396(m_v12a, 'v12', with_excl=True)
    del m_v12a; torch.cuda.empty_cache()
    print(f'  -> V12a done in {time.time()-t1:.1f}s', flush=True)

    t1 = time.time()
    print('[SCORE 3/4] GenFwdDAG-V12b (v12b_ep14_best.pt)...', flush=True)
    m_v12b = load_model_ckpt(v12m.GenFwdDAGV12, V12_DIR / 'v12b_ep14_best.pt')
    NEW_SC['v12b_c75'], NEW_SC['v12b_ent'], _ = score_model_val396(m_v12b, 'v12', with_excl=False)
    del m_v12b; torch.cuda.empty_cache()
    print(f'  -> V12b done in {time.time()-t1:.1f}s', flush=True)

    t1 = time.time()
    print('[SCORE 4/4] NeuralRRKM-V1 (rrkm_v1_ep20_best.pt)...', flush=True)
    m_rrkm = load_model_ckpt(rrkmm.NeuralRRKMV1, V12_DIR / 'rrkm_v1_ep20_best.pt')
    NEW_SC['rrkm_c75'], NEW_SC['rrkm_ent'], _ = score_model_val396(m_rrkm, 'rrkm', with_excl=False)
    del m_rrkm; torch.cuda.empty_cache(); gc.collect()
    print(f'  -> NeuralRRKM done in {time.time()-t1:.1f}s', flush=True)

    torch.save(NEW_SC, str(CACHE_OUT))
    print(f'[SAVED CACHE] {CACHE_OUT}', flush=True)

# ── Step 3: Full Standalone + Orthogonality + End-to-End Audit vs Our 16 Models! ──
_TAUT = rdMolStandardize.TautomerEnumerator(); _TAUT.SetMaxTautomers(64); _TAUT.SetMaxTransforms(64)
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
    _KC[smi] = (k, fm); return (k, fm)

TKEY = {m: ik_fm(VAL_TRUTH[m]['smiles'])[0] for m in ALL_MIDS}
SLICES = {
    'timsNP':  [m for m in ALL_MIDS if VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')],
    'timsPOS': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and VAL_TRUTH[m].get('has_pos')],
    'timsNEG': [m for m in ALL_MIDS if (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')) and not VAL_TRUTH[m].get('has_pos')],
    'Fold0':   [m for m in ALL_MIDS if not (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_'))],
    'NEG_ALL': [m for m in ALL_MIDS if not VAL_TRUTH[m].get('has_pos')],
}

# Load existing cached models for direct comparison
JN = torch.load(str(DRIVE_V / 'jnliang_val396_scores_ZEROLK_v2.pt'), map_location='cpu', weights_only=False)
V10, V9, CP, V11 = JN['v10'], JN['v9'], JN['cp'], JN['v11']
_v10t = torch.load(str(DRIVE_V / 'v10_tims_cv_zeroleak_val396_v1.pt'), map_location='cpu', weights_only=False)
V10_2W = {m: {s: 0.5 * V10.get(m, {}).get(s, 0.0) + 0.5 * _v10t.get(m, {}).get(s, 0.0) for s in BASE_TOP25[m]} for m in ALL_MIDS}
ICE_PK = torch.load(str(DRIVE_V / 'timstof_iceberg_val396_v1.pt'), map_location='cpu', weights_only=False)
ICE_3H = {m: {s: 0.50*ICE_PK['msg_all'].get(m,{}).get(s,0.0)+0.25*ICE_PK['tims_cv'].get(m,{}).get(s,0.0)+0.25*ICE_PK['pure_cv'].get(m,{}).get(s,0.0)
              for s in set(ICE_PK['msg_all'].get(m,{}))|set(ICE_PK['tims_cv'].get(m,{}))} for m in ALL_MIDS}
GL_OUT = json.loads((VAL_DIR / 'gl_out.json').read_text(encoding='utf-8'))
DM2_R = torch.load(str(DRIVE_V / 'dreams_v2_balnp_val396_v1.pt'), map_location='cpu', weights_only=False)
DM2 = DM2_R['scores'] if isinstance(DM2_R, dict) and 'scores' in DM2_R else DM2_R
NEON_M = torch.load(str(DRIVE_V / 'neon17_8arch_val396_v1.pt'), map_location='cpu', weights_only=False)['models']


def _z(L, d):
    arr = np.array([float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in L], dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() < 2 or float(np.std(arr[ok])) < 1e-9: return {}
    mu, sd = float(np.mean(arr[ok])), float(np.std(arr[ok]))
    return {s: (float(v) - mu) / sd for s, v, o in zip(L, arr, ok) if o}


def blend_z(w_dicts):
    out = {}
    for m in ALL_MIDS:
        L = BASE_TOP25[m]
        zs = [(_z(L, d.get(m, {})), w) for d, w in w_dicts]
        dm = {}
        for s in L:
            num = den = 0.0
            for zm, w in zs:
                if s in zm: num += w * zm[s]; den += w
            if den > 0: dm[s] = num / den
        if dm: out[m] = dm
    return out


NW = {'em_fpformer': 0.19, 'specconv': 0.15, 'cross_attn': 0.10, 'isoset_crossattn': 0.07,
      'molgraph_2d': 0.07, 'atompeak_bridge': 0.11, 'fragdiff_emformer': 0.21, 'fragdiff_bridge': 0.10}
NEON_ALL8 = blend_z([(NEON_M[k], w) for k, w in NW.items() if k in NEON_M])
V12_2S = blend_z([(NEW_SC['v12a_c75'], 0.50), (NEW_SC['v12b_c75'], 0.50)])
V14_COMBO = blend_z([(NEW_SC['v14_cv_cal'], 0.55), (NEW_SC['v14_cv_raw'], 0.30), (NEW_SC['v14_cv_excl'], 0.15)])
NEW_ALL3 = blend_z([(V14_COMBO, 0.45), (V12_2S, 0.35), (NEW_SC['rrkm_c75'], 0.20)])
OLD_CORE = blend_z([(ICE_3H, 0.24), (GL_OUT, 0.20), (V10_2W, 0.20), (V9, 0.08), (CP, 0.07), (V11, 0.07), (DM2, 0.14)])
SUPER_ALL = blend_z([(OLD_CORE, 0.45), (NEON_ALL8, 0.25), (NEW_ALL3, 0.30)])


def _sf(sc, s):
    v = sc.get(s, None)
    if v is None:
        return -1e9
    fv = float(v)
    return fv if math.isfinite(fv) else -1e9


def solo_mrr(d, mids):
    vals = []
    for m in mids:
        L = BASE_TOP25[m]; sc = d.get(m, {})
        if not sc: vals.append(0.0); continue
        o = sorted(L, key=lambda s: _sf(sc, s), reverse=True)
        tk = TKEY[m]
        vals.append(next((1.0/i for i, s in enumerate(o[:25], 1) if ik_fm(s)[0] == tk), 0.0))
    return float(np.mean(vals))


def paired_boot(d_base, d_new, mids, n_boot=4000):
    vb, vn = [], []
    for m in mids:
        L = BASE_TOP25[m]; tk = TKEY[m]
        sb, sn = d_base.get(m, {}), d_new.get(m, {})
        ob = sorted(L, key=lambda s: _sf(sb, s), reverse=True) if sb else L
        on = sorted(L, key=lambda s: _sf(sn, s), reverse=True) if sn else L
        vb.append(next((1.0/i for i, s in enumerate(ob[:25], 1) if ik_fm(s)[0] == tk), 0.0))
        vn.append(next((1.0/i for i, s in enumerate(on[:25], 1) if ik_fm(s)[0] == tk), 0.0))
    diff = np.asarray(vn) - np.asarray(vb)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bm = diff[idx].mean(axis=1)
    w = int((diff > 1e-12).sum()); l = int((diff < -1e-12).sum())
    return float(diff.mean()), float((bm > 0).mean()), w, l


def corr_pair(d1, d2, mids):
    xs, ys = [], []
    for m in mids:
        L = BASE_TOP25[m]; z1, z2 = _z(L, d1.get(m, {})), _z(L, d2.get(m, {}))
        for s in L:
            if s in z1 and s in z2: xs.append(z1[s]); ys.append(z2[s])
    return float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 10 else 0.0


print('\n' + '=' * 100)
print('1) ZERO-LEAK STANDALONE MRR@25 ON VAL396 (NEW CC0 ARCHITECTURES vs OUR EXISTING STACK)')
print('=' * 100)
print(f'{"Model":34s} | {"timsNP(246)":>11s} | {"timsPOS":>8s} | {"timsNEG":>8s} | {"Fold0(150)":>10s} | {"NEG_ALL(76)":>11s}')
print('-' * 100)
for lbl, d in [
    ('EXISTING: 4H-ICEBERG (POS)',      ICE_3H),
    ('EXISTING: GLACIER',               GL_OUT),
    ('EXISTING: V10 2-Way (Van+timsCV)',V10_2W),
    ('EXISTING: DreaMS v2 BalNP',       DM2),
    ('EXISTING: NEON17 8-Arch',         NEON_ALL8),
    ('EXISTING: OLD_CORE (7-Mod)',      OLD_CORE),
    ('NEW: V14-56ch CV (cal_score)',    NEW_SC['v14_cv_cal']),
    ('NEW: V14-56ch CV (raw c75)',      NEW_SC['v14_cv_raw']),
    ('NEW: V14-56ch E_excl (IDF)',      NEW_SC['v14_cv_excl']),
    ('NEW: V14-56ch Combo (+E_excl)',   V14_COMBO),
    ('NEW: GenFwdDAG V12a (ep18)',      NEW_SC['v12a_c75']),
    ('NEW: GenFwdDAG V12b (ep14)',      NEW_SC['v12b_c75']),
    ('NEW: GenFwdDAG V12 2-Seed',       V12_2S),
    ('NEW: GenFwdDAG V12a E_excl',      NEW_SC['v12a_excl']),
    ('NEW: NeuralRRKM V1 (kinetics)',   NEW_SC['rrkm_c75']),
    ('NEW: Combined (V14+V12+RRKM)',    NEW_ALL3),
    ('OLD_CORE + NEON17 (V24B proxy)',  blend_z([(OLD_CORE, 0.65), (NEON_ALL8, 0.35)])),
    ('SUPER-ALL (+V14+V12+RRKM!)',      SUPER_ALL),
]:
    print(f'{lbl:34s} | {solo_mrr(d, SLICES["timsNP"]):11.4f} | {solo_mrr(d, SLICES["timsPOS"]):8.4f} | '
          f'{solo_mrr(d, SLICES["timsNEG"]):8.4f} | {solo_mrr(d, SLICES["Fold0"]):10.4f} | {solo_mrr(d, SLICES["NEG_ALL"]):11.4f}', flush=True)

print('\n[ORTHOGONALITY ON timsNP (n=246)]')
for nm, d in [('V14-56ch', V14_COMBO), ('V12-2Seed', V12_2S), ('NeuralRRKM', NEW_SC['rrkm_c75']), ('V14_E_excl', NEW_SC['v14_cv_excl'])]:
    print(f'  Corr({nm:10s}, ...) | ICE={corr_pair(d,ICE_3H,SLICES["timsNP"]):.3f} | '
          f'V10={corr_pair(d,V10_2W,SLICES["timsNP"]):.3f} | '
          f'DM2={corr_pair(d,DM2,SLICES["timsNP"]):.3f} | '
          f'NEON17={corr_pair(d,NEON_ALL8,SLICES["timsNP"]):.3f}', flush=True)

print('\n[PAIRED BOOTSTRAP vs V24B PROXY (OLD_CORE 0.65 + NEON17 0.35)]')
V24B_PX = blend_z([(OLD_CORE, 0.65), (NEON_ALL8, 0.35)])
for lbl, cand in [
    ('+ V14-56ch Combo (w=0.25)',        blend_z([(V24B_PX, 0.75), (V14_COMBO, 0.25)])),
    ('+ GenFwdDAG V12 2-Seed (w=0.25)',  blend_z([(V24B_PX, 0.75), (V12_2S, 0.25)])),
    ('+ NeuralRRKM V1 (w=0.20)',         blend_z([(V24B_PX, 0.80), (NEW_SC['rrkm_c75'], 0.20)])),
    ('+ V14 E_excl ONLY (w=0.15)',       blend_z([(V24B_PX, 0.85), (NEW_SC['v14_cv_excl'], 0.15)])),
    ('+ ALL 3 NEW (w=0.30, SUPER_ALL)',  SUPER_ALL),
    ('+ ALL 3 NEW (w=0.40)',             blend_z([(V24B_PX, 0.60), (NEW_ALL3, 0.40)])),
    ('+ ALL 3 NEW (w=0.50)',             blend_z([(V24B_PX, 0.50), (NEW_ALL3, 0.50)])),
]:
    d_t, p_t, wt, lt = paired_boot(V24B_PX, cand, SLICES['timsNP'])
    d_a, p_a, wa, la = paired_boot(V24B_PX, cand, ALL_MIDS)
    d_n, p_n, wn, ln = paired_boot(V24B_PX, cand, SLICES['NEG_ALL'])
    print(f'  {lbl:34s} | timsNP={d_t:+.5f} (P={p_t:.3f} {wt}W/{lt}L) | '
          f'ALL396={d_a:+.5f} (P={p_a:.3f} {wa}W/{la}L) | NEG={d_n:+.5f} (P={p_n:.3f} {wn}W/{ln}L)', flush=True)

print(f'\n[ALL DONE in {(time.time()-T0)/60:.1f}m]', flush=True)
