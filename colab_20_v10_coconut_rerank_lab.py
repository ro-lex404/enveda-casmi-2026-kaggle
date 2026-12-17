# -*- coding: utf-8 -*-
"""
colab_20_v10_coconut_rerank_lab.py
==================================
Fast (~3.5 min on Colab L4/T4) Holdout Lab testing:
  Stage-3 `4-Seed V10-FwdFrag timsTOF/NP` Forward-Fragmentation Re-ranking
  of Top-15 COCONUT 477k Candidates (on top of 50/50 DM1+DM2)!

Measures on 246 real Enveda `timsNP` molecules:
  1. `DM1+DM2` Top-15 Blind MRR, R@1, R@3, R@10 (re-confirms ~0.500 / 33.7% / 60.2%).
  2. `4-Seed V10-timsNP` alone on Top-15 COCONUT candidates.
  3. Fusion `(1-w)*z(DM1+DM2) + w*z(V10-timsNP)` for w in {0.35, 0.50, 0.65, 0.75}.
  4. Missed-R1 Weak Sim (`n=60`): exact MRR gain for `LOCK=1` (Rank 2!) vs `LOCK=2` (Rank 3)!
"""
import json, math, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')

t0 = time.time()
LOCAL = Path('/content/holdout_250_lab')
VAL_DIR = LOCAL / 'val396'
COCO_DIR = LOCAL / 'coconut477k'
DM1_DIR = LOCAL / 'dm1'
DM2_DIR = LOCAL / 'dm2'
V10_DIR = LOCAL / 'v10_kit'
V10T_DIR = LOCAL / 'v10_tims'

for d, slug in [
    (V10_DIR, 'jnliang/casmi26-scorer-v10-fwdfrag'),
    (V10T_DIR, 'rohanalexbimal/casmi26-v10-tims-v1'),
]:
    if not d.exists() or not any(d.iterdir()):
        d.mkdir(parents=True, exist_ok=True)
        print(f'[DL] {slug} -> {d}', flush=True)
        subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download', '-d', slug, '-p', str(d), '--unzip'], check=True)

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP = torch.bfloat16 if (DEV.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
print(f'[SETUP] Device={DEV} | AMP={AMP}', flush=True)

VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))['prefusion']
VAL_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')

te = rdMolStandardize.TautomerEnumerator()
te.SetMaxTautomers(64); te.SetMaxTransforms(64)
_ikc = {}
def ik14(s):
    if s in _ikc: return _ikc[s]
    m = Chem.MolFromSmiles(str(s)) if s else None
    if m is None: _ikc[s] = ''; return ''
    try: m = te.Canonicalize(m)
    except Exception: pass
    Chem.RemoveStereochemistry(m)
    k = Chem.MolToInchiKey(m)[:14]
    _ikc[s] = k
    return k

TNP_MIDS = sorted([m for m, v in VAL_TRUTH.items() if v.get('bench') == 'timsNP' or m.startswith('val_tnp_')])
TKEY = {m: ik14(VAL_TRUTH[m]['smiles']) for m in TNP_MIDS}
BASE = {m: E004[m][:25] for m in TNP_MIDS}

ADDUCT_DELTA = {
    '[M+H]+': (-1.007276, 1.0), '[M-H]-': (+1.007276, 1.0), '[M+Na]+': (-22.989218, 1.0),
    '[M+NH4]+': (-18.033823, 1.0), '[M+K]+': (-38.963158, 1.0),
    '[M+H-H2O]+': (+17.003289, 1.0), '[M-H2O+H]+': (+17.003289, 1.0),
    '[M+CH2O2-H]-': (-44.998201, 1.0), '[M+FA-H]-': (-44.998201, 1.0), '[M+HCOO]-': (-44.998201, 1.0),
    '[M+Cl]-': (-34.969402, 1.0), '[M-H2O-H]-': (+19.017841, 1.0), '[M+CH3COO]-': (-59.013851, 1.0),
}
neutral_m = {}
sub_df = VAL_DF[VAL_DF['molecule_id'].isin(set(TNP_MIDS))]
for mid, g in sub_df.groupby('molecule_id', sort=False):
    ms = []
    for r in g.itertuples(index=False):
        ad = str(getattr(r, 'adduct', '') or '').strip().replace(' ', '')
        pmz = float(r.precursor_mz)
        if ad in ADDUCT_DELTA and math.isfinite(pmz) and pmz > 30.0:
            sh, dv = ADDUCT_DELTA[ad]
            ms.append((pmz + sh) / dv)
    if ms: neutral_m[str(mid)] = float(np.median(ms))

sys.path.insert(0, str(DM1_DIR)); sys.path.insert(0, str(DM2_DIR)); sys.path.insert(0, str(V10_DIR))
import dreams_infer as dm1, dreams_v2_infer as dm2
import magma_v2_kit as mk, v6_phys_kit as kit6, v10_fwdfrag_kit as kit10

coco_df = pd.read_parquet(COCO_DIR / 'structures.parquet', columns=['smiles', 'inchikey14', 'exact_mass'])
coco_morg = np.load(COCO_DIR / 'morgan_2048_r2.npy', mmap_mode='r')
coco_macc = np.load(COCO_DIR / 'maccs_166.npy', mmap_mode='r')
coco_masses = coco_df['exact_mass'].to_numpy(dtype=np.float64)
coco_smis = coco_df['smiles'].astype(str).to_numpy()
coco_ik14 = coco_df['inchikey14'].astype(str).str[:14].to_numpy()
coco_ord = np.argsort(coco_masses); coco_msort = coco_masses[coco_ord]

def query_ppm(nm, ppm):
    if nm is None or nm <= 30.0: return np.empty(0, dtype=np.int64)
    tol = max(0.002, nm * ppm * 1e-6)
    return coco_ord[int(np.searchsorted(coco_msort, nm - tol, 'left')):int(np.searchsorted(coco_msort, nm + tol, 'right'))]

d1_specs, d1_sl, d2_specs, d2_sl = [], {}, [], {}
for mf, gf in sub_df.groupby('molecule_id', sort=False):
    mf = str(mf); s0 = len(d1_specs); s02 = len(d2_specs)
    for rf in gf.itertuples(index=False):
        pmz = float(rf.precursor_mz)
        if not math.isfinite(pmz) or pmz <= 30.0: continue
        ma = np.asarray(rf.ms2_mzs, dtype=np.float32).reshape(-1)
        ia = np.asarray(rf.ms2_normalized_intensities, dtype=np.float32).reshape(-1)
        nn = min(len(ma), len(ia))
        ok = np.isfinite(ma[:nn]) & np.isfinite(ia[:nn]) & (ma[:nn] > 0) & (ia[:nn] > 0)
        if int(ok.sum()) < 3: continue
        af = str(getattr(rf, 'adduct', '') or '')
        d1_specs.append((dm1.prepare_dreams_spectrum(ma[:nn][ok], ia[:nn][ok], pmz),
                         dm1.parse_is_pos(getattr(rf, 'ionization_mode', None), af),
                         dm1.parse_adduct_id(af), dm1.parse_instr_id(getattr(rf, 'instrument_type', '')),
                         dm1.parse_ce_ev(getattr(rf, 'collision_energy_ev', None))))
        d2_specs.append((dm2.prepare_dreams_spectrum(ma[:nn][ok], ia[:nn][ok], pmz),
                         dm2.parse_is_pos(getattr(rf, 'ionization_mode', None), af),
                         dm2.parse_adduct_id(af), dm2.parse_instr_id(getattr(rf, 'instrument_type', '')),
                         dm2.parse_ce_ev(getattr(rf, 'collision_energy_ev', None))))
    if len(d1_specs) > s0: d1_sl[mf] = (s0, len(d1_specs))
    if len(d2_specs) > s02: d2_sl[mf] = (s02, len(d2_specs))

dm1_ckpts = [str(DM1_DIR / 'best_dreams_fold0.pt'), str(DM1_DIR / 'best_dreams_fold1.pt')]
dm1_qem = [{}, {}]; fp_sum = {}; prior_acc = None
for fi, ckp in enumerate(dm1_ckpts):
    mod, meta = dm1.load_dreams_checkpoint(ckp, device=DEV)
    if 'fp_prior' in meta:
        pt = meta['fp_prior'].float().cpu()
        prior_acc = pt if prior_acc is None else (prior_acc + pt)
    ems, fps = [], []
    with torch.no_grad():
        for i0 in range(0, len(d1_specs), 64):
            ch = d1_specs[i0:i0+64]; L = max(len(x[0]) for x in ch)
            spt = torch.zeros((len(ch), L, 2), dtype=torch.float32)
            for bi, x in enumerate(ch): spt[bi, :len(x[0])] = torch.from_numpy(x[0])
            pol = torch.tensor([x[1] for x in ch], dtype=torch.long, device=DEV)
            add = torch.tensor([x[2] for x in ch], dtype=torch.long, device=DEV)
            ins = torch.tensor([x[3] for x in ch], dtype=torch.long, device=DEV)
            ce = torch.tensor([x[4] for x in ch], dtype=torch.float32, device=DEV)
            with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP):
                fp_p, em = mod.encode_spectrum(spt.to(DEV), pol, add, ins, ce)
            ems.append(em.float().cpu()); fps.append(torch.sigmoid(fp_p.float()).cpu())
    ema = torch.cat(ems); fpa = torch.cat(fps)
    for m, (s0, s1) in d1_sl.items():
        dm1_qem[fi][m] = torch.nn.functional.normalize(ema[s0:s1].mean(0, keepdim=True), dim=-1)[0]
        fm = fpa[s0:s1].mean(0)
        fp_sum[m] = fm if m not in fp_sum else (fp_sum[m] + fm)
    del mod
for m in fp_sum: fp_sum[m] /= 2.0
prior_acc = (prior_acc / 2.0) if prior_acc is not None else torch.full((4096,), 0.05)

dm2_mod, _ = dm2.load_dreams_v2_checkpoint(str(DM2_DIR / 'best_dreams_v2_balanced_np_cv.pt'), device=DEV)
dm2_qem = {}; ems2 = []
with torch.no_grad():
    for i0 in range(0, len(d2_specs), 64):
        ch = d2_specs[i0:i0+64]; L = max(len(x[0]) for x in ch)
        spt = torch.zeros((len(ch), L, 2), dtype=torch.float32)
        for bi, x in enumerate(ch): spt[bi, :len(x[0])] = torch.from_numpy(x[0])
        pol = torch.tensor([x[1] for x in ch], dtype=torch.long, device=DEV)
        add = torch.tensor([x[2] for x in ch], dtype=torch.long, device=DEV)
        ins = torch.tensor([x[3] for x in ch], dtype=torch.long, device=DEV)
        ce = torch.tensor([x[4] for x in ch], dtype=torch.float32, device=DEV)
        with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP):
            _, em2 = dm2_mod.encode_spectrum(spt.to(DEV), pol, add, ins, ce)
        ems2.append(em2.float().cpu())
em2a = torch.cat(ems2)
for m, (s0, s1) in d2_sl.items(): dm2_qem[m] = torch.nn.functional.normalize(em2a[s0:s1].mean(0, keepdim=True), dim=-1)[0]

# Stage-1 Top-60 -> Stage-2 50/50 DM1+DM2 -> Keep Top-15 per molecule for Stage-3 V10-timsNP!
prior_2214 = torch.cat([prior_acc[:2048], prior_acc[3930:4096]], dim=0).clamp(1e-4, 1.0 - 1e-4).numpy()
prefilt = {}; uniq_smis = set()
for m in TNP_MIDS:
    ix = query_ppm(neutral_m.get(m), 5.0)
    if len(ix) == 0: ix = query_ppm(neutral_m.get(m), 10.0)
    if len(ix) == 0: continue
    _, up = np.unique(coco_ik14[ix], return_index=True); ix = ix[np.sort(up)]
    qfp = fp_sum[m].numpy()
    p_cat = np.concatenate([np.clip(qfp[:2048], 1e-5, 1.0 - 1e-5), np.clip(qfp[3930:4096], 1e-5, 1.0 - 1e-5)], axis=0)
    dw = (np.log(p_cat / prior_2214) - np.log((1.0 - p_cat) / (1.0 - prior_2214))).astype(np.float32)
    Xm = np.unpackbits(np.asarray(coco_morg[ix], dtype=np.uint8), axis=1, bitorder='big')[:, :2048].astype(np.float32)
    Xa = np.unpackbits(np.asarray(coco_macc[ix], dtype=np.uint8), axis=1, bitorder='big')[:, 1:167].astype(np.float32)
    Xc = np.concatenate([Xm, Xa], axis=1)
    lo_sc = (Xc @ dw) + float(np.log((1.0 - p_cat) / (1.0 - prior_2214)).sum())
    inter = Xc @ p_cat.astype(np.float32)
    tani = inter / np.maximum(Xc.sum(axis=1) + float(p_cat.sum()) - inter, 1e-6)
    def _zn(v): sd = float(np.std(v)); return (v - float(np.mean(v))) / sd if sd > 1e-8 else np.zeros_like(v)
    h1 = (0.65 * _zn(lo_sc) + 0.35 * _zn(tani)) if len(ix) >= 2 else lo_sc
    tk = np.argsort(-h1)[:60]
    prefilt[m] = [(str(coco_smis[ix[j]]), str(coco_ik14[ix[j]])) for j in tk]
    for sm, _ in prefilt[m]: uniq_smis.add(sm)

c_smis = sorted(uniq_smis)
fp1_l, ds1_l, ok1, fp2_l, ds2_l, gr2_l, ok2 = [], [], [], [], [], [], []
for s in c_smis:
    r1 = dm1.featurize_molecule_fp_desc(s)
    if r1 is not None: ok1.append(s); fp1_l.append(r1[0]); ds1_l.append(r1[1])
    r2 = dm2.featurize_molecule_all(s)
    if r2 is not None: ok2.append(s); fp2_l.append(r2[0]); ds2_l.append(r2[1]); gr2_l.append((r2[4], r2[5], r2[6], r2[7]))
idx1 = {s: i for i, s in enumerate(ok1)}; idx2 = {s: i for i, s in enumerate(ok2)}
fp1_a = np.stack(fp1_l); ds1_a = np.stack(ds1_l); fp2_a = np.stack(fp2_l); ds2_a = np.stack(ds2_l)

em1_folds = []
for ckp in dm1_ckpts:
    mod, _ = dm1.load_dreams_checkpoint(ckp, device=DEV); el = []
    with torch.no_grad():
        for i0 in range(0, len(ok1), 1024):
            fb = torch.from_numpy(dm1.unpack_fp_batch(fp1_a[i0:i0+1024])).to(DEV); db = torch.from_numpy(ds1_a[i0:i0+1024]).to(DEV)
            with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP): el.append(mod.encode_molecule(fb, db).float().cpu())
    em1_folds.append(torch.cat(el)); del mod
el2 = []
with torch.no_grad():
    for i0 in range(0, len(ok2), 512):
        i1 = min(len(ok2), i0 + 512)
        fb = torch.from_numpy(dm2.unpack_fp_batch(fp2_a[i0:i1])).to(DEV); db = torch.from_numpy(ds2_a[i0:i1]).to(DEV)
        gb = {k: (v.to(DEV) if isinstance(v, torch.Tensor) else v) for k, v in dm2.collate_flat_graphs(gr2_l[i0:i1]).items()}
        with torch.amp.autocast('cuda', enabled=(DEV.type == 'cuda'), dtype=AMP): el2.append(dm2_mod.encode_molecule(fb, db, gb).float().cpu())
em2_mol = torch.cat(el2); del dm2_mod
torch.cuda.empty_cache()

top15_by_mid = {}; dm12_scores = {}
for m in TNP_MIDS:
    sel = prefilt.get(m, [])
    if not sel: continue
    q0, q1, q2 = dm1_qem[0][m], dm1_qem[1][m], dm2_qem[m]
    s1 = np.array([0.5*(float(em1_folds[0][idx1[sm]]@q0)+float(em1_folds[1][idx1[sm]]@q1)) if sm in idx1 else np.nan for sm,_ in sel])
    s2 = np.array([float(em2_mol[idx2[sm]]@q2) if sm in idx2 else np.nan for sm,_ in sel])
    def _zn2(a):
        ok = np.isfinite(a); sd = float(np.std(a[ok])) if ok.sum()>=2 else 0.0
        return np.where(ok, (a-float(np.mean(a[ok])))/sd, -99.0) if sd>1e-8 else np.zeros_like(a)
    comb = 0.5*_zn2(s1) + 0.5*_zn2(s2)
    ord_i = np.argsort(-comb)[:15]
    top15_by_mid[m] = [(sel[j][0], sel[j][1], float(comb[j])) for j in ord_i]
    dm12_scores[m] = {sel[j][0]: float(comb[j]) for j in ord_i}

# ── Stage-3: Score Top-15 COCONUT candidates with 4-Seed V10-timsNP! ──
print('\n[STAGE-3] Scoring Top-15 COCONUT candidates with 4-Seed V10-timsNP...', flush=True)
t_v10 = time.time()
s15_smis = sorted({sm for cs in top15_by_mid.values() for sm, _, _ in cs})
dummy_g = kit6.smiles_to_graph('C', max_atoms=96)
gcache, elcache, fcache = {}, {}, {}
for s in s15_smis:
    g = kit6.smiles_to_graph(s, max_atoms=96)
    gcache[s] = g
    if g is not None:
        elcache[s] = g[0][:, 0].astype(np.int64)
        fi = mk.enumerate_cleavage_v2(s, max_frags_out=255, return_masks=True)
        fcache[s] = kit10.build_frag_tensors_v10(fi, max_atoms=g[0].shape[0], max_frags=256)
    else:
        elcache[s] = np.zeros(1, dtype=np.int64)
        fcache[s] = kit10.build_frag_tensors_v10(None, max_atoms=1, max_frags=256)
qrows = {str(m): list(g.itertuples(index=False)) for m, g in sub_df.groupby('molecule_id', sort=False)}

v10_ckpts = [
    (str(V10_DIR / 'final_v10_fwdfrag.pt'), 0.25),
    (str(V10_DIR / 'best_validation_v10_fwdfrag.pt'), 0.25),
    (str(V10T_DIR / 'best_v10_tims_cv_zeroleak.pt'), 0.25),
    (str(V10T_DIR / 'best_v10_tims_full_refit.pt'), 0.25),
]
v10_scores = {}
for ckp, w_v10 in v10_ckpts:
    ck = torch.load(ckp, map_location=DEV, weights_only=False)
    net = kit10.V10TimsFwdFragGPS(ck['cfg']).to(DEV)
    net.load_state_dict(ck['state_dict'], strict=True); net.eval()
    with torch.inference_mode():
        for m, items15 in top15_by_mid.items():
            cs = [x[0] for x in items15]
            rows = qrows.get(m, [])[:32]
            if not rows or len(cs) < 2: continue
            gs = [gcache[s] if gcache[s] is not None else dummy_g for s in cs]
            vg = [gcache[s] is not None for s in cs]
            K = len(cs)
            gb = kit6.collate_graphs(gs, DEV)
            with torch.autocast(device_type='cuda', dtype=AMP, enabled=(DEV.type == 'cuda')):
                H10, av10, gm10, adj10, ae10 = net.encode_graphs(gb, edge_drop=0.0)
            Ag = H10.shape[1]
            mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
            for s in cs:
                mr, ff, fm, fn = fcache[s]
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(elcache[s]); fn_l.append(fn)
            mk_n = max(max(fn_l), 1)
            mret = torch.zeros((K, mk_n, Ag), dtype=torch.float32, device=DEV)
            fft = torch.zeros((K, mk_n, 11), dtype=torch.float32, device=DEV)
            fvt = torch.zeros((K, mk_n), dtype=torch.bool, device=DEV)
            for ci in range(K):
                fn = fn_l[ci]
                if fn > 0:
                    aa = min(Ag, mr_l[ci].shape[1])
                    mret[ci, :fn, :aa] = torch.from_numpy(mr_l[ci][:, :aa]).to(DEV)
                    fft[ci, :fn] = torch.from_numpy(ff_l[ci]).to(DEV); fvt[ci, :fn] = True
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
                    cgroups[(ad, aid, round(float(cev)/5.0)*5.0, int(cek>0.5), pol_i, round(prec,1))].append((mz, it, prec))
                except Exception: continue
            if not cgroups: continue
            sct = np.zeros(K, dtype=np.float64); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = kit10.get_ion_channel_offsets_v10(ad, pol_i)
                with torch.autocast(device_type='cuda', dtype=AMP, enabled=(DEV.type == 'cuda')):
                    c10 = net.encode_condition(
                        torch.full((K,), aid, dtype=torch.long, device=DEV),
                        torch.full((K,), float(cer), dtype=torch.float32, device=DEV),
                        torch.full((K,), float(cki), dtype=torch.float32, device=DEV),
                        torch.full((K,), float(pol_i), dtype=torch.float32, device=DEV),
                        torch.ones((K,), dtype=torch.float32, device=DEV),
                        torch.full((K,), float(prr), dtype=torch.float32, device=DEV),
                    )
                    p10 = net.predict_from_graph_tokens(
                        H10, av10, gm10, adj10, ae10, mret, fft, fvt, c10,
                        torch.from_numpy(ch_act).to(DEV).unsqueeze(0).expand(K, -1))
                p10_np = p10.float().cpu().numpy()
                fg_l = [kit10.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0: continue
                        _, c75, _, _ = kit10.score_forward_v10_multi_metric(
                            mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10_np[ci, :fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                        sct[ci] += c75
                    nsp += 1
            if nsp > 0:
                acc = v10_scores.setdefault(m, {})
                for i, s in enumerate(cs):
                    if vg[i]: acc[s] = acc.get(s, 0.0) + w_v10 * float(sct[i] / nsp)
    del net; torch.cuda.empty_cache()

print(f'[STAGE-3 DONE in {time.time()-t_v10:.1f}s] Evaluating Blind Rescue & WeakSim:', flush=True)
missed_r1 = [m for m in TNP_MIDS if ik14(BASE[m][0]) != TKEY[m]]
for w10 in (0.0, 0.35, 0.50, 0.65, 0.75, 1.0):
    mrrs, r1s, r3s, r10s = [], [], [], []
    wk_l1, wk_l2 = [], []
    for m in TNP_MIDS:
        items = top15_by_mid.get(m, [])
        if not items:
            mrrs.append(0.0); r1s.append(0); r3s.append(0); r10s.append(0); continue
        d12 = np.array([x[2] for x in items])
        d10 = np.array([v10_scores.get(m, {}).get(x[0], np.nan) for x in items])
        def _z(a):
            ok = np.isfinite(a); sd = float(np.std(a[ok])) if ok.sum()>=2 else 0.0
            return np.where(ok, (a-float(np.mean(a[ok])))/sd, 0.0) if sd>1e-8 else np.zeros_like(a)
        comb = (1.0 - w10) * _z(d12) + w10 * _z(d10)
        ord_i = np.argsort(-comb)
        tk = TKEY[m]
        rk = next((pos for pos, j in enumerate(ord_i, 1) if items[j][1] == tk), None)
        mrrs.append(1.0/rk if rk else 0.0)
        r1s.append(int(rk == 1)); r3s.append(int(rk is not None and rk <= 3)); r10s.append(int(rk is not None and rk <= 10))
        if m in missed_r1:
            seen1 = {ik14(BASE[m][0])}
            ins1 = [items[j][1] for j in ord_i if items[j][1] not in seen1][:8]
            rk1 = next((2 + i for i, k in enumerate(ins1) if k == tk), None)
            wk_l1.append(1.0 / rk1 if rk1 else 0.0)
            seen2 = {ik14(BASE[m][0]), ik14(BASE[m][1])}
            ins2 = [items[j][1] for j in ord_i if items[j][1] not in seen2][:8]
            rk2 = next((3 + i for i, k in enumerate(ins2) if k == tk), None)
            wk_l2.append(1.0 / rk2 if rk2 else 0.0)
    print(f'  w_V10={w10:.2f} | BlindMRR={np.mean(mrrs):.4f} R@1={100*np.mean(r1s):.1f}% R@3={100*np.mean(r3s):.1f}% | '
          f'WeakSim LOCK=2:+{np.mean(wk_l2):.4f} LOCK=1:+{np.mean(wk_l1):.4f}', flush=True)

print(f'[ALL DONE in {time.time()-t0:.1f}s]', flush=True)
