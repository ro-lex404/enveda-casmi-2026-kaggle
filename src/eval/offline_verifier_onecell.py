# ── CELL 1: Setup, Drive Mount, Exact RDKit 2026.03.3 & Download Val396 Cache + Public CC0 Scorers (~45s) ──
import gc, glob, json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

if not Path('/content/drive/MyDrive').is_dir():
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)

DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
DRIVE_U = Path('/content/drive/MyDrive/casmi26_ultrams')
DRIVE_D = Path('/content/drive/MyDrive/casmi26_dreams_dh')
DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
DRIVE_V.mkdir(parents=True, exist_ok=True)

LOCAL = Path('/content/val396_bench')
LOCAL.mkdir(parents=True, exist_ok=True)

# 1) Kaggle creds
k_src = DRIVE_A / 'kaggle.json'
assert k_src.is_file(), f'Expected {k_src}'
for dst in (Path.home() / '.kaggle' / 'kaggle.json', Path.home() / '.config' / 'kaggle' / 'kaggle.json'):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(k_src, dst)
    os.chmod(dst, 0o600)
creds = json.loads(k_src.read_text())
os.environ['KAGGLE_USERNAME'] = str(creds['username'])
os.environ['KAGGLE_KEY'] = str(creds['key'])
os.environ['KAGGLE_CONFIG_DIR'] = str(Path.home() / '.kaggle')

# 2) Ensure exact RDKit 2026.03.3 + deps
try:
    import rdkit, scipy
except Exception:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit==2026.03.3', 'pyarrow', 'kaggle', 'scipy'], check=True)

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rdmd
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')

print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"} | RDKit: {Chem.rdBase.rdkitVersion}')

def dl_ds(slug: str, name: str) -> Path:
    dst = LOCAL / name
    if dst.exists() and any(dst.rglob('*')):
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
JNL_V10 = dl_ds('jnliang/casmi26-scorer-v10-fwdfrag', 'jnl_v10')
JNL_V9  = dl_ds('jnliang/casmi26-scorer-v9-fwdfrag', 'jnl_v9')
JNL_CP  = dl_ds('jnliang/casmi26-scorer-v7-crossphys', 'jnl_cp')
JNL_V11 = dl_ds('jnliang/casmi26-scorer-v11-isomercross', 'jnl_v11')
JNL_V7X = dl_ds('jnliang/casmi26-scorer-v7-xinst', 'jnl_v7x')

# Load real V66AG cached outputs
VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))
ICE_OUT = json.loads((VAL_DIR / 'ice_out.json').read_text(encoding='utf-8'))
GL_OUT  = json.loads((VAL_DIR / 'gl_out.json').read_text(encoding='utf-8'))
FIO_OUT = json.loads((VAL_DIR / 'val_fiora_modB.json').read_text(encoding='utf-8'))
ENG_LISTS = json.loads((VAL_DIR / 'eng_lists.json').read_text(encoding='utf-8'))
PC_LISTS  = json.loads((VAL_DIR / 'pc_lists.json').read_text(encoding='utf-8'))
VT_LISTS  = json.loads((VAL_DIR / 'vt_lists.json').read_text(encoding='utf-8'))
P5_LISTS  = json.loads((VAL_DIR / 'p5tail_e1.json').read_text(encoding='utf-8'))
VAL_TEST_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')
BASE_TOP25 = {m: E004['prefusion'].get(m, [])[:25] for m in sorted(VAL_TRUTH.keys())}

if str(VAL_DIR) not in sys.path:
    sys.path.insert(0, str(VAL_DIR))
import gl_fuse

print(f'Loaded {len(VAL_TRUTH)} real V66AG molecules | val_test rows={len(VAL_TEST_DF)} | ICE={len(ICE_OUT)} GL={len(GL_OUT)} FIORA={len(FIO_OUT)}')


# ── CELL 2: Score All 396 Real V66AG Molecules (Top-25 + Wide Pools) with DreaMS F0/F1 & UltraMS F0 (~45s) ──
# Tests BOTH: (a) buggy cross-formula z-scoring (F1, currently in V16-A/B) AND (b) FIXED per-formula + len>=3 (F1+F7)!
import math, time
import numpy as np
import torch

SCORE_CACHE_P = DRIVE_V / 'scores_val396_v1.pt'
FORCE_RECOMPUTE_FOUNDATION = True   # Fast (~40s) — set False once cached if you want instant rerun!

# Load dreams_infer.py & ultrams_infer.py from Drive
for d_code in (DRIVE_D / 'export' / 'kaggle_pkg', DRIVE_D / 'code', DRIVE_U / 'export' / 'kaggle_pkg', DRIVE_U / 'code'):
    if d_code.is_dir() and str(d_code) not in sys.path:
        sys.path.insert(0, str(d_code))
import dreams_infer as dm
import ultrams_infer as um

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP_DTYPE = torch.bfloat16 if (DEVICE.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16

# Collect Top-25 + Wide-Pool (unused V66AG pools: e004 overflow/tail, vt, pc, eng, p5tail — up to 40 extra unique per mol!)
p5_mols = P5_LISTS.get('molecules', P5_LISTS.get('candidates', {})) if isinstance(P5_LISTS, dict) else {}
WIDE_EXTRA = {}
for mid in sorted(VAL_TRUTH.keys()):
    top25 = BASE_TOP25[mid]
    seen = set(top25)
    extra = []
    def _add(lst):
        for s in lst:
            if isinstance(s, str) and s and s not in seen and len(extra) < 40:
                seen.add(s); extra.append(s)
    _add(E004['prefusion'].get(mid, [])[25:])
    for k in ('base_tail', 'fusion_overflow'):
        if k in E004 and isinstance(E004[k], dict):
            _add(E004[k].get(mid, []))
    for src in (VT_LISTS, PC_LISTS, ENG_LISTS):
        if mid in src and isinstance(src[mid], dict):
            for vv in src[mid].values():
                if isinstance(vv, list): _add(vv)
    if isinstance(p5_mols, dict) and mid in p5_mols:
        v = p5_mols[mid]
        if isinstance(v, list): _add(v)
        elif isinstance(v, dict):
            for vv in v.values():
                if isinstance(vv, list): _add(vv)
    WIDE_EXTRA[mid] = extra

# Precompute formulas & shared 4096-bit FP + 32 RDKit desc ONCE for all unique Top-25 + Wide SMILES!
t0 = time.time()
ALL_SMIS = sorted({s for m in VAL_TRUTH for s in (BASE_TOP25[m] + WIDE_EXTRA[m])})
SMI_FM = {}
fp_l, ds_l, smis_ok = [], [], []
for s in ALL_SMIS:
    mol = Chem.MolFromSmiles(s)
    SMI_FM[s] = rdmd.CalcMolFormula(mol) if mol is not None else ''
    rf = dm.featurize_molecule_fp_desc(s)
    if rf is not None:
        smis_ok.append(s); fp_l.append(rf[0]); ds_l.append(rf[1])
SMI_IDX = {s: i for i, s in enumerate(smis_ok)}
FP_ARR = np.stack(fp_l, axis=0)
DS_ARR = np.stack(ds_l, axis=0)
print(f'Featurized {len(smis_ok):,}/{len(ALL_SMIS):,} unique SMILES (Top-25 + Wide) in {time.time()-t0:.1f}s')

def _norm_add(a):
    s = str(a or '').strip().replace(' ', '')
    return s.replace('M-H2O+H', 'M+H-H2O').replace('M-H2O-H', 'M-H-H2O')

def collect_specs(strict_f7: bool = False):
    raw_specs, mid_sl = [], {}
    for mid, g in VAL_TEST_DF.groupby('molecule_id', sort=False):
        mid = str(mid)
        if mid not in VAL_TRUTH: continue
        s0 = len(raw_specs)
        cand_rows = []
        for r in g.itertuples(index=False):
            pmz = float(r.precursor_mz)
            if not math.isfinite(pmz) or pmz <= 30.0 or (strict_f7 and pmz > 2000.0):
                continue
            mzs, ints = r.ms2_mzs, r.ms2_normalized_intensities
            if strict_f7:
                ma = np.asarray(mzs, dtype=np.float32).reshape(-1)
                ia = np.asarray(ints, dtype=np.float32).reshape(-1)
                n = min(len(ma), len(ia))
                ma, ia = ma[:n], ia[:n]
                ok = np.isfinite(ma) & np.isfinite(ia) & (ma > 0.0) & (ma <= 2000.0) & (ia > 0.0)
                if int(ok.sum()) < 3:
                    continue
                mzs, ints = ma[ok], ia[ok]
            af = _norm_add(getattr(r, 'adduct', ''))
            aid = dm.parse_adduct_id(af)
            ip = dm.parse_is_pos(getattr(r, 'ionization_mode', None), af)
            ce = dm.parse_ce_ev(getattr(r, 'collision_energy_ev', None),
                                getattr(r, 'collision_energy_orig', None),
                                getattr(r, 'collision_energy_orig_units', None))
            ins = dm.parse_instr_id(getattr(r, 'instrument_type', ''))
            cand_rows.append((mzs, ints, pmz, ip, aid, ins, ce))
        # Fallback if strict_f7 filtered all rows of a molecule
        if strict_f7 and not cand_rows:
            for r in g.itertuples(index=False):
                pmz = float(r.precursor_mz)
                if not math.isfinite(pmz) or pmz <= 30.0: continue
                af = _norm_add(getattr(r, 'adduct', ''))
                cand_rows.append((r.ms2_mzs, r.ms2_normalized_intensities, pmz,
                                  dm.parse_is_pos(getattr(r, 'ionization_mode', None), af),
                                  dm.parse_adduct_id(af), dm.parse_instr_id(getattr(r, 'instrument_type', '')),
                                  dm.parse_ce_ev(getattr(r, 'collision_energy_ev', None), getattr(r, 'collision_energy_orig', None))))
        raw_specs.extend(cand_rows)
        if len(raw_specs) > s0:
            mid_sl[mid] = (s0, len(raw_specs))
    return raw_specs, mid_sl

RAW_SPECS_ORIG, MID_SL_ORIG = collect_specs(strict_f7=False)
RAW_SPECS_F7,   MID_SL_F7   = collect_specs(strict_f7=True)
print(f'Collected spectra: orig={len(RAW_SPECS_ORIG)} ({len(MID_SL_ORIG)} mols) | strict_F7={len(RAW_SPECS_F7)} ({len(MID_SL_F7)} mols)')

@torch.no_grad()
def run_dreams_ckpt(ckpt_path: Path, raw_specs, mid_sl, tag: str):
    t0 = time.time()
    mod, _ = dm.load_dreams_checkpoint(ckpt_path, device=DEVICE)
    prior = mod.fp_prior.to(DEVICE)
    fp_o, em_o = [], []
    for i0 in range(0, len(raw_specs), 64):
        ch = raw_specs[i0:i0+64]
        arrs = [dm.prepare_dreams_spectrum(x[0], x[1], x[2]) for x in ch]
        L = max(len(a) for a in arrs); B = len(ch)
        spt = torch.zeros((B, L, 2), dtype=torch.float32)
        for bi, a in enumerate(arrs): spt[bi, :len(a)] = torch.from_numpy(a)
        pol = torch.tensor([x[3] for x in ch], dtype=torch.long, device=DEVICE)
        add = torch.tensor([x[4] for x in ch], dtype=torch.long, device=DEVICE)
        ins = torch.tensor([x[5] for x in ch], dtype=torch.long, device=DEVICE)
        ce  = torch.tensor([x[6] for x in ch], dtype=torch.float32, device=DEVICE)
        with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda'), dtype=AMP_DTYPE):
            fl, em = mod.encode_spectrum(spt.to(DEVICE), pol, add, ins, ce)
        fp_o.append(torch.sigmoid(fl).float().cpu()); em_o.append(em.float().cpu())
    sp_fp = torch.cat(fp_o, dim=0); sp_em = torch.cat(em_o, dim=0)

    mol_l = []
    for i0 in range(0, len(smis_ok), 1024):
        fb = torch.from_numpy(dm.unpack_fp_batch(FP_ARR[i0:i0+1024])).to(DEVICE)
        db = torch.from_numpy(DS_ARR[i0:i0+1024]).to(DEVICE)
        with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda'), dtype=AMP_DTYPE):
            mol_l.append(mod.encode_molecule(fb, db).float().cpu())
    mol_em = torch.cat(mol_l, dim=0)

    out_buggy_f1, out_fixed_f1, out_cos, out_lo, out_wide_cos, out_wide_comb = {}, {}, {}, {}, {}, {}
    for mid, (s0, s1) in mid_sl.items():
        qfp = sp_fp[s0:s1].mean(dim=0).to(DEVICE)
        qem = torch.nn.functional.normalize(sp_em[s0:s1].mean(dim=0, keepdim=True), dim=-1)[0].to(DEVICE)
        # 1) Top-25 scoring: BOTH buggy cross-formula z-score AND fixed per-formula z-score!
        cs25 = [s for s in BASE_TOP25[mid] if s in SMI_IDX]
        if len(cs25) >= 2:
            ixs = [SMI_IDX[s] for s in cs25]
            cfp = torch.from_numpy(dm.unpack_fp_batch(FP_ARR[ixs])).to(DEVICE)
            cem = mol_em[ixs].to(DEVICE)
            sc, st, sl, sb_buggy = dm.score_spec_vs_candidates(qfp, qem, cfp, cem, prior)
            out_buggy_f1[mid] = {s: float(sb_buggy[j]) for j, s in enumerate(cs25)}
            out_cos[mid]      = {s: float(sc[j]) for j, s in enumerate(cs25)}
            out_lo[mid]       = {s: float(sl[j]) for j, s in enumerate(cs25)}
            # FIXED F1: z-score cos/lo/tani STRICTLY WITHIN EACH FORMULA GROUP!
            fixed_d = {}
            by_fm = {}
            for j, s in enumerate(cs25):
                by_fm.setdefault(SMI_FM[s], []).append((j, s))
            def _z(v):
                a = np.asarray(v, dtype=np.float64); sd = float(np.std(a))
                return (a - float(np.mean(a))) / sd if sd > 1e-8 else np.zeros_like(a)
            for fm, grp in by_fm.items():
                if len(grp) >= 2:
                    js = [g[0] for g in grp]
                    comb_g = 0.65 * _z(sc[js]) + 0.25 * _z(sl[js]) + 0.10 * _z(st[js])
                    for k_i, (_, s) in enumerate(grp):
                        fixed_d[s] = float(comb_g[k_i])
                else:
                    fixed_d[grp[0][1]] = float(sb_buggy[grp[0][0]])
            out_fixed_f1[mid] = fixed_d
        # 2) Wide-Pool scoring (Top-25 + unused V66AG Ranks 26-65 together!)
        csw = [s for s in (BASE_TOP25[mid] + WIDE_EXTRA[mid]) if s in SMI_IDX]
        if len(csw) >= 2:
            ixw = [SMI_IDX[s] for s in csw]
            cfpw = torch.from_numpy(dm.unpack_fp_batch(FP_ARR[ixw])).to(DEVICE)
            cemw = mol_em[ixw].to(DEVICE)
            scw, stw, slw, sbw = dm.score_spec_vs_candidates(qfp, qem, cfpw, cemw, prior)
            out_wide_cos[mid]  = {s: float(scw[j]) for j, s in enumerate(csw)}
            out_wide_comb[mid] = {s: float(sbw[j]) for j, s in enumerate(csw)}
    del mod, sp_fp, sp_em, mol_em
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    print(f'[{tag}] scored {len(out_fixed_f1)} mols (Top-25 + Wide) in {time.time()-t0:.1f}s', flush=True)
    return dict(buggy_f1=out_buggy_f1, fixed_f1=out_fixed_f1, cos=out_cos, lo=out_lo, wide_cos=out_wide_cos, wide_comb=out_wide_comb)

FOUNDATION_SCORES = {}
dm_f0_p = DRIVE_D / 'ckpts' / 'best_dreams_fold0.pt'
dm_f1_p = DRIVE_D / 'ckpts' / 'best_dreams_fold1.pt'
ums_f0_p = DRIVE_U / 'ckpts' / 'best_ultrams_fold0.pt'

assert dm_f0_p.is_file(), f'Missing {dm_f0_p}'
FOUNDATION_SCORES['dreams_f0_orig'] = run_dreams_ckpt(dm_f0_p, RAW_SPECS_ORIG, MID_SL_ORIG, 'DreaMS_F0_orig')
FOUNDATION_SCORES['dreams_f0_f7']   = run_dreams_ckpt(dm_f0_p, RAW_SPECS_F7,   MID_SL_F7,   'DreaMS_F0_F7')

if dm_f1_p.is_file():
    FOUNDATION_SCORES['dreams_f1_f7'] = run_dreams_ckpt(dm_f1_p, RAW_SPECS_F7, MID_SL_F7, 'DreaMS_F1_F7')
    # Build 2-Fold average (Fold 0 + Fold 1)!
    ens_fixed, ens_cos, ens_wide = {}, {}, {}
    for m in VAL_TRUTH:
        d0, d1 = FOUNDATION_SCORES['dreams_f0_f7']['fixed_f1'].get(m, {}), FOUNDATION_SCORES['dreams_f1_f7']['fixed_f1'].get(m, {})
        c0, c1 = FOUNDATION_SCORES['dreams_f0_f7']['cos'].get(m, {}), FOUNDATION_SCORES['dreams_f1_f7']['cos'].get(m, {})
        w0, w1 = FOUNDATION_SCORES['dreams_f0_f7']['wide_cos'].get(m, {}), FOUNDATION_SCORES['dreams_f1_f7']['wide_cos'].get(m, {})
        if d0 and d1:
            ens_fixed[m] = {s: 0.5 * (d0[s] + d1[s]) for s in d0 if s in d1}
            ens_cos[m]   = {s: 0.5 * (c0[s] + c1[s]) for s in c0 if s in c1}
            ens_wide[m]  = {s: 0.5 * (w0[s] + w1[s]) for s in w0 if s in w1}
    FOUNDATION_SCORES['dreams_2fold_f7'] = dict(fixed_f1=ens_fixed, cos=ens_cos, wide_cos=ens_wide)
    print(f'[DreaMS 2-Fold F0+F1] ready ({len(ens_fixed)} mols)!')
else:
    print(f'[NOTE] {dm_f1_p} not found yet — running with Fold 0 only (re-run Cell 2 once Fold 1 finishes!)')

# Also score UltraMS Fold 0 (Cos + fixed_f1 Comb) to test mathematically inside sum_lam=1.00!
if ums_f0_p.is_file():
    t0 = time.time()
    umod, _ = um.load_ultrams_checkpoint(ums_f0_p, device=DEVICE)
    uprior = umod.fp_prior.to(DEVICE)
    ufp_o, uem_o = [], []
    with torch.no_grad():
        for i0 in range(0, len(RAW_SPECS_F7), 64):
            ch = RAW_SPECS_F7[i0:i0+64]
            pa = [um.prepare_spectrum_peaks(x[0], x[1], x[2], max_peaks=150) for x in ch]
            L = max(len(a[0]) for a in pa); B = len(ch)
            pks = torch.zeros((B, L, 2), dtype=torch.float32); msk = torch.zeros((B, L), dtype=torch.long)
            for bi, (ma, ia) in enumerate(pa):
                n = len(ma); pks[bi, :n, 0] = torch.from_numpy(ma); pks[bi, :n, 1] = torch.from_numpy(ia); msk[bi, :n] = 1
            pmz = torch.tensor([x[2] for x in ch], dtype=torch.float32, device=DEVICE)
            pol = torch.tensor([x[3] for x in ch], dtype=torch.long, device=DEVICE)
            add = torch.tensor([x[4] for x in ch], dtype=torch.long, device=DEVICE)
            ins = torch.tensor([x[5] for x in ch], dtype=torch.long, device=DEVICE)
            ce  = torch.tensor([x[6] for x in ch], dtype=torch.float32, device=DEVICE)
            with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda'), dtype=AMP_DTYPE):
                fl, em = umod.encode_spectrum(pks.to(DEVICE), msk.to(DEVICE), pmz, pol, add, ins, ce)
            ufp_o.append(torch.sigmoid(fl).float().cpu()); uem_o.append(em.float().cpu())
    usp_fp = torch.cat(ufp_o, dim=0); usp_em = torch.cat(uem_o, dim=0)
    umol_l = []
    with torch.no_grad():
        for i0 in range(0, len(smis_ok), 1024):
            fb = torch.from_numpy(um.unpack_fp_batch(FP_ARR[i0:i0+1024])).to(DEVICE)
            db = torch.from_numpy(DS_ARR[i0:i0+1024]).to(DEVICE)
            with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda'), dtype=AMP_DTYPE):
                umol_l.append(umod.encode_molecule(fb, db).float().cpu())
    umol_em = torch.cat(umol_l, dim=0)
    u_cos, u_fixed = {}, {}
    for mid, (s0, s1) in MID_SL_F7.items():
        cs25 = [s for s in BASE_TOP25[mid] if s in SMI_IDX]
        if len(cs25) < 2: continue
        ixs = [SMI_IDX[s] for s in cs25]
        qfp = usp_fp[s0:s1].mean(dim=0).to(DEVICE)
        qem = torch.nn.functional.normalize(usp_em[s0:s1].mean(dim=0, keepdim=True), dim=-1)[0].to(DEVICE)
        cfp = torch.from_numpy(um.unpack_fp_batch(FP_ARR[ixs])).to(DEVICE)
        cem = umol_em[ixs].to(DEVICE)
        sc, st, sl, _ = um.score_spec_vs_candidates(qfp, qem, cfp, cem, uprior)
        u_cos[mid] = {s: float(sc[j]) for j, s in enumerate(cs25)}
        by_fm = {}
        for j, s in enumerate(cs25): by_fm.setdefault(SMI_FM[s], []).append((j, s))
        fd = {}
        for fm, grp in by_fm.items():
            if len(grp) >= 2:
                js = [g[0] for g in grp]
                def _z(v):
                    a = np.asarray(v, dtype=np.float64); sd = float(np.std(a))
                    return (a - float(np.mean(a))) / sd if sd > 1e-8 else np.zeros_like(a)
                cg = 0.65 * _z(sc[js]) + 0.25 * _z(sl[js]) + 0.10 * _z(st[js])
                for k_i, (_, s) in enumerate(grp): fd[s] = float(cg[k_i])
            else:
                fd[grp[0][1]] = float(sc[grp[0][0]])
        u_fixed[mid] = fd
    FOUNDATION_SCORES['ultrams_f0_f7'] = dict(cos=u_cos, fixed_f1=u_fixed)
    del umod, usp_fp, usp_em, umol_em
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    print(f'[UltraMS_F0_F7] scored {len(u_cos)} mols in {time.time()-t0:.1f}s', flush=True)


# ── CELL 3: Score All 396 Real V66AG Molecules with EXACT jnliang V10 (2-seed) + V9 + V7-CP + V11 (2-seed) (~2.5m) ──
# Caches ALL 10+ model scores to Google Drive so Cell 4 mathematical suites rerun in 2 SECONDS!
import glob as _ig_glob, math as _ig_math, sys as _ig_sys, time as _ig_time
from collections import defaultdict as _ig_dd
from functools import lru_cache as _ig_lru
from pathlib import Path as _ig_Path
import numpy as _ig_np, torch as _ig_torch
from rdkit import Chem as _ig_Chem
from rdkit.Chem import rdMolDescriptors as _ig_rdmd

@_ig_lru(maxsize=None)
def _identify(smi):
    m = _ig_Chem.MolFromSmiles(str(smi)) if smi else None
    if m is None: return '', ''
    return _ig_Chem.MolToInchiKey(m)[:14], _ig_rdmd.CalcMolFormula(m)

JNL_CACHE_P = DRIVE_V / 'jnliang_val396_scores_v1.pt'
if JNL_CACHE_P.is_file():
    _jc = torch.load(str(JNL_CACHE_P), map_location='cpu', weights_only=False)
    V10_OUT, V9_OUT, CP_OUT, V11_OUT = _jc['v10'], _jc['v9'], _jc['cp'], _jc['v11']
    print(f'[INSTANT CACHE LOAD] Loaded jnliang V10={len(V10_OUT)} V9={len(V9_OUT)} CP={len(CP_OUT)} V11={len(V11_OUT)} from {JNL_CACHE_P}')
else:
    _t_jnl = _ig_time.time()
    _v10_hits    = sorted(_ig_glob.glob(str(LOCAL / '**/final_v10_fwdfrag.pt'), recursive=True))
    _v10_cv_hits = sorted(_ig_glob.glob(str(LOCAL / '**/best_validation_v10_fwdfrag.pt'), recursive=True))
    _v9_hits     = sorted(_ig_glob.glob(str(LOCAL / '**/final_v9_fwdfrag.pt'), recursive=True))
    _cp_hits     = sorted(_ig_glob.glob(str(LOCAL / '**/final_crossphys.pt'), recursive=True))
    _v7g_hits    = sorted(_ig_glob.glob(str(LOCAL / '**/v7_g_xinst_final/final_model.pt'), recursive=True))
    _v11_cv_hits = sorted(_ig_glob.glob(str(LOCAL / '**/best_validation_v11_isomercross.pt'), recursive=True))
    _v11_fn_hits = sorted(_ig_glob.glob(str(LOCAL / '**/final_v11_isomercross.pt'), recursive=True))
    assert _v10_hits and _v9_hits and _cp_hits and _v7g_hits and _v11_cv_hits, 'Missing jnliang weights!'
    _v10_ckpts = [_v10_hits[0]] + ([_v10_cv_hits[0]] if _v10_cv_hits else [])
    _v11_ckpts = [(_v11_cv_hits[0], 0.60), (_v11_fn_hits[0], 0.40)] if _v11_fn_hits else [(_v11_cv_hits[0], 1.0)]
    for _p in (str(_ig_Path(_v11_cv_hits[0]).parent), str(_ig_Path(_v10_hits[0]).parent),
               str(_ig_Path(_v9_hits[0]).parent), str(_ig_Path(_cp_hits[0]).parent),
               str(_ig_Path(_v7g_hits[0]).parent.parent)):
        if _p not in _ig_sys.path:
            _ig_sys.path.insert(0, _p)
    import magma_v2_kit as _mk, v6_phys_kit as _v6k, v7_xinst_kit as _v7k
    import v7_crossphys_kit as _v7c, v9_fwdfrag_kit as _v9k, v10_fwdfrag_kit as _v10k, v11_isomer_crossphys_kit as _v11k

    _qrows = {}
    for _r in VAL_TEST_DF.itertuples(index=False):
        _qrows.setdefault(str(_r.molecule_id), []).append(_r)
    _top25_by_mid = {m: BASE_TOP25[m] for m in sorted(VAL_TRUTH.keys()) if len(BASE_TOP25[m]) >= 2 and m in _qrows}
    audit_jnl = {}

    _dev = 'cuda' if _ig_torch.cuda.is_available() else 'cpu'
    _v7_amp = (_dev == 'cuda')
    _v7_dtype = _ig_torch.bfloat16 if (_v7_amp and _ig_torch.cuda.is_bf16_supported()) else _ig_torch.float16
    _dummy_g = _v6k.smiles_to_graph('C', max_atoms=96)
    _gcache, _fcache, _fcache255, _fcache256, _elcache, _ftcache = {}, {}, {}, {}, {}, {}
    for _cs in _top25_by_mid.values():
        for _s in _cs:
            if _s not in _fcache:
                _fi = _mk.enumerate_cleavage_v2(str(_s), return_masks=True)
                _fcache[_s] = _fi
                _mol = _ig_Chem.MolFromSmiles(str(_s))
                if _fi is not None and _mol is not None:
                    _elcache[_s] = _ig_np.array([_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in _mol.GetAtoms()][:int(_fi['n_atoms'])], dtype=_ig_np.uint8)
                else:
                    _elcache[_s] = _ig_np.zeros(1, dtype=_ig_np.uint8)
            if _s not in _gcache:
                _gcache[_s] = _v6k.smiles_to_graph(str(_s), max_atoms=96)

    # 3A. Score ALL Top-25 candidates with 2-Seed V10-TIMS-FwdFrag-GPS-Rearrange (FINAL + CV Ep20, 14-ch atom-gated)
    _v10_out, _v9_out, _cp_out = {}, {}, {}
    _v10_accum = {}
    for _v10_p in _v10_ckpts:
        _v10ck = _ig_torch.load(_v10_p, map_location=_dev, weights_only=False)
        _v10net = _v10k.V10TimsFwdFragGPS(_v10ck['cfg']).to(_dev)
        _v10net.load_state_dict(_v10ck['state_dict'], strict=True); _v10net.eval()
        with _ig_torch.inference_mode():
            for _mid, _cs in _top25_by_mid.items():
                _rows = _qrows.get(_mid, [])[:32]
                if not _rows: continue
                _gs, _vg = [], []
                for _s in _cs:
                    _g = _gcache.get(_s)
                    if _g is None: _gs.append(_dummy_g); _vg.append(False)
                    else: _gs.append(_g); _vg.append(True)
                if sum(_vg) < 2: continue
                _K = len(_cs)
                _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
                with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                    _H10, _av10, _gm10, _adj10, _ae10 = _v10net.encode_graphs(_gb, edge_drop=0.0)
                _Ag10 = _H10.shape[1]
                _mr_l, _ff_l, _fm_l, _el_l, _fn_l = [], [], [], [], []
                for _s in _cs:
                    _fi10 = _fcache.get(_s)
                    if _fi10 is not None and len(_fi10['mass']) > 255:
                        if _s not in _fcache255:
                            _fcache255[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=255, return_masks=True)
                        _fi10 = _fcache255[_s]
                    _mr, _ff, _fm, _fn = _v10k.build_frag_tensors_v10(_fi10, max_atoms=_Ag10, max_frags=256)
                    _mr_l.append(_mr); _ff_l.append(_ff); _fm_l.append(_fm); _el_l.append(_elcache[_s]); _fn_l.append(_fn)
                _max_k = max(max(_fn_l), 1)
                _mret_t = _ig_torch.zeros((_K, _max_k, _Ag10), dtype=_ig_torch.float32, device=_dev)
                _fft_t = _ig_torch.zeros((_K, _max_k, 11), dtype=_ig_torch.float32, device=_dev)
                _fvt_t = _ig_torch.zeros((_K, _max_k), dtype=_ig_torch.bool, device=_dev)
                for _ci in range(_K):
                    _fn = _fn_l[_ci]
                    if _fn > 0:
                        _mret_t[_ci, :_fn, :_Ag10] = _ig_torch.from_numpy(_mr_l[_ci][:, :_Ag10]).to(_dev)
                        _fft_t[_ci, :_fn] = _ig_torch.from_numpy(_ff_l[_ci]).to(_dev)
                        _fvt_t[_ci, :_fn] = True
                _cgroups = _ig_dd(list)
                for _r in _rows:
                    try:
                        _prec = float(_r.precursor_mz)
                        if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                        _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                        _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                        if len(_mz) != len(_it) or len(_mz) < 2: continue
                        _ad = str(getattr(_r, 'adduct', '') or '')
                        _aid = _v6k.adduct_to_index(_ad)
                        _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad)
                        _pol_i = 1 if _pol_f >= 0.0 else -1
                        _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                        _cgroups[(_ad, _aid, round(float(_cev) / 5.0) * 5.0, int(_cek > 0.5), _pol_i, round(_prec, 1))].append((_mz, _it, _prec))
                    except Exception:
                        continue
                if not _cgroups: continue
                _sc10_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp10 = 0
                for (_ad, _aid, _cer, _cki, _pol_i, _prr), _spl in _cgroups.items():
                    _, _ch_act = _v10k.get_ion_channel_offsets_v10(_ad, _pol_i)
                    with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                        _c10 = _v10net.encode_condition(
                            _ig_torch.full((_K,), _aid, dtype=_ig_torch.long, device=_dev),
                            _ig_torch.full((_K,), float(_cer), dtype=_ig_torch.float32, device=_dev),
                            _ig_torch.full((_K,), float(_cki), dtype=_ig_torch.float32, device=_dev),
                            _ig_torch.full((_K,), float(_pol_i), dtype=_ig_torch.float32, device=_dev),
                            _ig_torch.ones((_K,), dtype=_ig_torch.float32, device=_dev),
                            _ig_torch.full((_K,), float(_prr), dtype=_ig_torch.float32, device=_dev),
                        )
                        _p10 = _v10net.predict_from_graph_tokens(
                            _H10, _av10, _gm10, _adj10, _ae10, _mret_t, _fft_t, _fvt_t, _c10,
                            _ig_torch.from_numpy(_ch_act).to(_dev).unsqueeze(0).expand(_K, -1))
                    _p10_np = _p10.float().cpu().numpy()
                    _fg_l = [_v10k.compute_frag_channel_gate(_mr_l[_ci], _el_l[_ci], _ch_act)[0] if _fn_l[_ci] > 0 else None for _ci in range(_K)]
                    for _mz, _it, _prec in _spl:
                        for _ci in range(_K):
                            if _fn_l[_ci] == 0: continue
                            _, _c75, _, _ = _v10k.score_forward_v10_multi_metric(
                                _mz, _it, _prec, _pol_i, _ad, _fm_l[_ci], _fg_l[_ci], _p10_np[_ci, :_fn_l[_ci], :],
                                ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                            _sc10_tot[_ci] += _c75
                        _nsp10 += 1
                if _nsp10 > 0:
                    _acc = _v10_accum.setdefault(_mid, {})
                    for _i, _s in enumerate(_cs):
                        if _vg[_i]:
                            _acc[_s] = _acc.get(_s, 0.0) + float(_sc10_tot[_i] / _nsp10) / len(_v10_ckpts)
                        elif _s not in _acc:
                            _acc[_s] = None
        del _v10net, _v10ck
        if _dev == 'cuda': _ig_torch.cuda.empty_cache()
    _v10_out = _v10_accum
    audit_jnl['n_v10'] = len(_v10_out)

    # 3B. Score ALL Top-25 candidates with V9-TIMS-FwdFrag-Coalesced (+0.004 causal Public LB proof!)
    _v9ck = _ig_torch.load(_v9_hits[0], map_location=_dev, weights_only=False)
    _v9net = _v9k.V9TimsFwdFrag(_v9ck['cfg']).to(_dev)
    _v9net.load_state_dict(_v9ck['state_dict'], strict=True); _v9net.eval()
    with _ig_torch.inference_mode():
        for _mid, _cs in _top25_by_mid.items():
            _rows = _qrows.get(_mid, [])[:32]
            if not _rows: continue
            _gs, _vg = [], []
            for _s in _cs:
                _g = _gcache.get(_s)
                if _g is None: _gs.append(_dummy_g); _vg.append(False)
                else: _gs.append(_g); _vg.append(True)
            if sum(_vg) < 2: continue
            _K = len(_cs)
            _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
            with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                _H9, _av9, _gm9, _adj9 = _v9net.encode_graphs(_gb, edge_drop=0.0)
            _Ag9 = _H9.shape[1]
            _mr_l, _ff_l, _fm_l, _fn_l = [], [], [], []
            for _s in _cs:
                _fi9 = _fcache.get(_s)
                if _fi9 is not None and len(_fi9['mass']) > 256:
                    if _s not in _fcache256:
                        _fcache256[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=256, return_masks=True)
                    _fi9 = _fcache256[_s]
                _mr, _ff, _fm, _fn = _v9k.build_frag_tensors_from_finfo(_fi9, max_atoms=_Ag9, max_frags=256)
                _mr_l.append(_mr); _ff_l.append(_ff); _fm_l.append(_fm); _fn_l.append(_fn)
            _max_k = max(max(_fn_l), 1)
            _mret_t = _ig_torch.zeros((_K, _max_k, _Ag9), dtype=_ig_torch.float32, device=_dev)
            _fft_t = _ig_torch.zeros((_K, _max_k, 10), dtype=_ig_torch.float32, device=_dev)
            _fvt_t = _ig_torch.zeros((_K, _max_k), dtype=_ig_torch.bool, device=_dev)
            for _ci in range(_K):
                _fn = _fn_l[_ci]
                if _fn > 0:
                    _mret_t[_ci, :_fn, :_Ag9] = _ig_torch.from_numpy(_mr_l[_ci][:, :_Ag9]).to(_dev)
                    _fft_t[_ci, :_fn] = _ig_torch.from_numpy(_ff_l[_ci]).to(_dev)
                    _fvt_t[_ci, :_fn] = True
            _cgroups = _ig_dd(list)
            for _r in _rows:
                try:
                    _prec = float(_r.precursor_mz)
                    if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                    _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                    _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                    if len(_mz) != len(_it) or len(_mz) < 2: continue
                    _ad = str(getattr(_r, 'adduct', '') or '')
                    _aid = _v6k.adduct_to_index(_ad)
                    _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad)
                    _pol_i = 1 if _pol_f >= 0.0 else -1
                    _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                    _cgroups[(_ad, _aid, round(float(_cev) / 5.0) * 5.0, int(_cek > 0.5), _pol_i, round(_prec, 1))].append((_mz, _it, _prec))
                except Exception:
                    continue
            if not _cgroups: continue
            _sc9_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp9 = 0
            for (_ad, _aid, _cer, _cki, _pol_i, _prr), _spl in _cgroups.items():
                _, _ch_act = _v9k.get_ion_channel_offsets(_ad, _pol_i)
                with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                    _c9 = _v9net.encode_condition(
                        _ig_torch.full((_K,), _aid, dtype=_ig_torch.long, device=_dev),
                        _ig_torch.full((_K,), float(_cer), dtype=_ig_torch.float32, device=_dev),
                        _ig_torch.full((_K,), float(_cki), dtype=_ig_torch.float32, device=_dev),
                        _ig_torch.full((_K,), float(_pol_i), dtype=_ig_torch.float32, device=_dev),
                        _ig_torch.ones((_K,), dtype=_ig_torch.float32, device=_dev),
                        _ig_torch.full((_K,), float(_prr), dtype=_ig_torch.float32, device=_dev),
                    )
                    _p9 = _v9net.predict_from_graph_tokens(_H9, _av9, _gm9, _adj9, _mret_t, _fft_t, _fvt_t, _c9,
                                                           _ig_torch.from_numpy(_ch_act).to(_dev).unsqueeze(0).expand(_K, -1))
                _p9_np = _p9.float().cpu().numpy()
                for _mz, _it, _prec in _spl:
                    for _ci in range(_K):
                        if _fn_l[_ci] == 0: continue
                        _c75, _, _ = _v9k.score_forward_merged_stein_scott(
                            _mz, _it, _prec, _pol_i, _ad, _fm_l[_ci], _p9_np[_ci, :_fn_l[_ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75)
                        _sc9_tot[_ci] += _c75
                    _nsp9 += 1
            if _nsp9 > 0:
                _v9_out[_mid] = {_s: (float(_sc9_tot[_i] / _nsp9) if _vg[_i] else None) for _i, _s in enumerate(_cs)}
    del _v9net, _v9ck
    if _dev == 'cuda': _ig_torch.cuda.empty_cache()
    audit_jnl['n_v9'] = len(_v9_out)

    # 3C. Score ALL Top-25 candidates with V7-CrossPhys (Peak-Atom Cleavage Cross-Attention)
    _gck = _ig_torch.load(_v7g_hits[0], map_location=_dev, weights_only=True)
    _gnet = _v7k.V7GraphXInst(_gck['cfg']).to(_dev); _gnet.load_state_dict(_gck['state_dict'], strict=True); _gnet.eval()
    _cpck = _ig_torch.load(_cp_hits[0], map_location=_dev, weights_only=False)
    _cphead = _v7c.V7CrossPhysHead(**_cpck['cfg']).to(_dev); _cphead.load_state_dict(_cpck['state_dict'], strict=True); _cphead.eval()
    _P_CP = 48
    with _ig_torch.inference_mode():
        for _mid, _cs in _top25_by_mid.items():
            _rows = _qrows.get(_mid, [])[:32]
            if not _rows: continue
            _vrecs48 = []
            for _r in _rows:
                try:
                    _prec = float(_r.precursor_mz)
                    if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                    _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                    _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                    if len(_mz) != len(_it) or len(_mz) < 3: continue
                    _add = str(getattr(_r, 'adduct', '') or '')
                    _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _add)
                    _pol_i = 1 if _pol_f >= 0.0 else -1
                    _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                    _meta4 = _v6k.build_meta_v4(_prec, _cev, _cek, _pol_f)
                    _aid = _v6k.adduct_to_index(_add)
                    _m48, _i48 = _mz, _it
                    if len(_m48) > _P_CP:
                        _top = _ig_np.argsort(-_i48)[:_P_CP]; _top.sort()
                        _m48, _i48 = _m48[_top], _i48[_top]
                    _L48 = len(_m48); _pk48 = _ig_np.zeros((_P_CP, 4), dtype=_ig_np.float32)
                    if _L48 > 0:
                        _pk48[:_L48, 0] = (_m48 / 1000.0).astype(_ig_np.float32)
                        _pk48[:_L48, 1] = _ig_np.sqrt(_ig_np.clip(_i48, 0.0, 1.0)).astype(_ig_np.float32)
                        _pk48[:_L48, 2] = (_ig_np.log1p(100.0 * _ig_np.clip(_i48, 0.0, 1.0)) / _ig_math.log1p(100.0)).astype(_ig_np.float32)
                        _pk48[:_L48, 3] = (_ig_np.maximum(0.0, _prec - _m48) / 1000.0).astype(_ig_np.float32)
                    _vrecs48.append((_pk48, _L48, _meta4, _aid, _m48, _i48, _prec, _pol_i, _add))
                    if len(_vrecs48) >= 16: break
                except Exception:
                    continue
            if not _vrecs48: continue
            _gs, _vg = [], []
            for _s in _cs:
                _g = _gcache.get(_s)
                if _g is None: _gs.append(_dummy_g); _vg.append(False)
                else: _gs.append(_g); _vg.append(True)
            if sum(_vg) < 2: continue
            _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
            with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                _ha, _av, _, _, _ = _v7c.extract_v7g_graph_tokens(_gnet, _gb)
            _ha_f = _ha.float(); _K = len(_cs); _Ag = _ha_f.shape[1]
            _unseen_f = [s for s in _cs if s not in _ftcache]
            if _unseen_f:
                _ft_arr, _ = _v6k.parse_formula_targets([_identify(s)[1] for s in _unseen_f])
                for _si, _ss in enumerate(_unseen_f): _ftcache[_ss] = _ft_arr[_si]
            _ft_c = _ig_torch.from_numpy(_ig_np.stack([_ftcache[s] for s in _cs], axis=0)).to(_dev, dtype=_ig_torch.float32)
            _x4 = _ig_torch.from_numpy(_ig_np.stack([v[0] for v in _vrecs48])).to(_dev)
            _l4 = _ig_torch.tensor([v[1] for v in _vrecs48], device=_dev, dtype=_ig_torch.long)
            _m4 = _ig_torch.from_numpy(_ig_np.stack([v[2] for v in _vrecs48])).to(_dev)
            _a4 = _ig_torch.tensor([v[3] for v in _vrecs48], device=_dev, dtype=_ig_torch.long)
            with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                _hp_b, _pv_b, _, _, _, _fp_b, _ql_b = _v7c.extract_v7g_tokens(_gnet, _x4, _l4, _m4, _a4)
            _wq4 = _ig_torch.softmax(_ql_b.float(), dim=0).cpu().numpy()
            _sccp = _ig_np.zeros(_K, dtype=_ig_np.float64)
            for _bi, (_pk48, _L48, _meta4, _aid, _m48, _i48, _prec, _pol_i, _add) in enumerate(_vrecs48):
                _fl1 = (_fp_b[_bi:_bi+1].float() - _ft_c).abs().mean(dim=-1)
                _pf_np = _ig_np.zeros((_K, _P_CP, _Ag, 6), dtype=_ig_np.float32)
                _pp_np = _ig_np.zeros((_K, _P_CP, 4), dtype=_ig_np.float32)
                _ms_np = _ig_np.zeros((_K, 4), dtype=_ig_np.float32)
                _cm_np = _ig_np.zeros((_K, 3), dtype=_ig_np.float32)
                for _ci, _s in enumerate(_cs):
                    _fi = _fcache.get(_s)
                    _na = min(_Ag, int(_fi['n_atoms'])) if _fi is not None else 0
                    _cal, _raw_m, _cov1, _fexp = _mk.score_spectrum_magma_v2(_m48, _i48, _prec, _pol_i, _add, _fi, ppm_sigma=7.0)
                    _ms_np[_ci] = [_cal, _raw_m, _cov1, _fexp]
                    _nf = float(len(_fi['mass'])) if _fi is not None else 0.0
                    _nr = float(_fi['n_rings']) if _fi is not None else 0.0
                    _cm_np[_ci] = [_ig_math.log1p(max(_na, 1)) / 4.5, _ig_math.log1p(_nr) / 2.5, _ig_math.log1p(_nf / max(_prec - 55.0, 100.0))]
                    if _L48 > 0 and _na > 0:
                        _pf, _pp = _mk.build_peak_atom_cleavage_features(_m48, _prec, _pol_i, _add, _fi, int(_fi['n_atoms']), ppm_sigma=7.0)
                        _pf_np[_ci, :_L48, :_na, :] = _pf[:, :_na, :]; _pp_np[_ci, :_L48, :] = _pp
                _ms_t = _ig_torch.from_numpy(_ms_np).to(_dev); _cm_t = _ig_torch.from_numpy(_cm_np).to(_dev)
                _cphys = _ig_torch.cat([_ms_t, (_fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), _cm_t], dim=-1)
                _hp_r = _hp_b[_bi:_bi+1].float().expand(_K, _P_CP, -1); _pv_r = _pv_b[_bi:_bi+1].expand(_K, _P_CP)
                with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                    _scc, _ = _cphead(_hp_r, _pv_r, _ha_f, _av, _ig_torch.from_numpy(_pf_np).to(_dev), _ig_torch.from_numpy(_pp_np).to(_dev), _cphys, _ms_t[:, 0])
                _sccp += float(_wq4[_bi]) * _scc.float().cpu().numpy()
            _cp_out[_mid] = {_s: (float(_sccp[_i]) if _vg[_i] else None) for _i, _s in enumerate(_cs)}
    del _gnet, _gck, _cphead, _cpck
    if _dev == 'cuda': _ig_torch.cuda.empty_cache()
    audit_jnl['n_cp'] = len(_cp_out)

    # 3D. Score ALL Top-25 candidates with 2-Seed V11-MultiSpec-IsomerCrossPhys-GPS (0.60*CV + 0.40*FINAL)
    # Reuses _gcache & _fcache (only re-runs enumerate_cleavage_v2(..., max_frags_out=191) for >191-frag mols for bit-exact parity!)
    _fcache191 = {}
    _v11_sum, _v11_wsum = {}, {}
    for _v11_p, _v11_w in _v11_ckpts:
        _v11ck = _ig_torch.load(_v11_p, map_location=_dev, weights_only=False)
        _v11net = _v11k.V11MultiSpecIsomerCrossPhys(_v11ck['cfg']).to(_dev)
        _v11net.load_state_dict(_v11ck['state_dict'], strict=True); _v11net.eval()
        with _ig_torch.inference_mode():
            for _mid, _cs in _top25_by_mid.items():
                _rows = _qrows.get(_mid, [])[:32]
                if not _rows or len(_cs) < 2: continue
                _aids, _pols, _ces, _ceks, _precs, _mzs, _its = [], [], [], [], [], [], []
                for _r in _rows:
                    try:
                        _prec = float(_r.precursor_mz)
                        if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                        _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                        _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                        if len(_mz) != len(_it) or len(_mz) < 2: continue
                        _ad = str(getattr(_r, 'adduct', '') or '')
                        _aid = _v6k.adduct_to_index(_ad)
                        _pol_i = 1 if _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad) >= 0.0 else -1
                        _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                        _aids.append(_aid); _pols.append(_pol_i); _ces.append(_cev); _ceks.append(_cek)
                        _precs.append(_prec); _mzs.append(_mz); _its.append(_it)
                    except Exception:
                        continue
                if not _aids: continue
                _gs, _vg = [], []
                for _s in _cs:
                    _g = _gcache.get(_s)
                    if _g is None: _gs.append(_dummy_g); _vg.append(False)
                    else: _gs.append(_g); _vg.append(True)
                if sum(_vg) < 2: continue
                _K = len(_cs)
                _sel = _v11k.select_diverse_spectra_indices(_aids, _pols, _ces, [1]*len(_aids), max_specs=4, rng=None)
                _sps = [(_mzs[i], _its[i], _precs[i], _aids[i], _pols[i], _ces[i], _ceks[i], 1.0) for i in _sel]
                _pk = _v11k.pack_multi_spectra_peaks(_sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
                _mpl = max(int(_pk['pk_valid'].sum()), 1)
                _sb = {k: _ig_torch.from_numpy(v[:_mpl]).unsqueeze(0).to(_dev) for k, v in _pk.items()}
                _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
                _frags = []
                for _s in _cs:
                    _fi11 = _fcache.get(_s)
                    if _fi11 is not None and len(_fi11['mass']) > 191:
                        if _s not in _fcache191:
                            _fcache191[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=191, return_masks=True)
                        _fi11 = _fcache191[_s]
                    _frags.append(_v11k.build_v11_frag_arrays(_fi11, max_atoms=96, max_frags=192))
                _mf = max(max(f[4] for f in _frags), 1)
                _mr = _ig_torch.zeros((_K, _mf, 96), dtype=_ig_torch.float32, device=_dev)
                _fm = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.float32, device=_dev)
                _fc = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.float32, device=_dev)
                _fd = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.uint8, device=_dev)
                _fv = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.bool, device=_dev)
                for _ci, (_a, _b, _c, _d, _fn) in enumerate(_frags):
                    if _fn > 0:
                        _mr[_ci, :_fn] = _ig_torch.from_numpy(_a).to(_dev)
                        _fm[_ci, :_fn] = _ig_torch.from_numpy(_b).to(_dev)
                        _fc[_ci, :_fn] = _ig_torch.from_numpy(_c).to(_dev)
                        _fd[_ci, :_fn] = _ig_torch.from_numpy(_d).to(_dev)
                        _fv[_ci, :_fn] = True
                with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                    _lg11, _, _ = _v11net.forward_slates(_sb, _gb, _mr, _fm, _fc, _fd, _fv, K=_K, edge_drop=0.0)
                _sc11 = _lg11[0].float().cpu().numpy()
                _acc = _v11_sum.setdefault(_mid, {})
                _wcc = _v11_wsum.setdefault(_mid, {})
                for _i, _s in enumerate(_cs):
                    if _vg[_i] and _ig_math.isfinite(float(_sc11[_i])):
                        _acc[_s] = _acc.get(_s, 0.0) + float(_v11_w) * float(_sc11[_i])
                        _wcc[_s] = _wcc.get(_s, 0.0) + float(_v11_w)
                    elif _s not in _acc:
                        _acc[_s] = 0.0; _wcc[_s] = 0.0
        del _v11net, _v11ck
        if _dev == 'cuda': _ig_torch.cuda.empty_cache()
    _v11_out = {m: {s: (d[s] / _v11_wsum[m][s] if _v11_wsum[m][s] > 0.0 else None) for s in d} for m, d in _v11_sum.items()}
    audit_jnl['n_v11'] = len(_v11_out)

    V10_OUT, V9_OUT, CP_OUT, V11_OUT = _v10_out, _v9_out, _cp_out, _v11_out
    torch.save({'v10': V10_OUT, 'v9': V9_OUT, 'cp': CP_OUT, 'v11': V11_OUT}, str(JNL_CACHE_P))
    print(f'[OK] Scored & cached jnliang V10={len(V10_OUT)} V9={len(V9_OUT)} CP={len(CP_OUT)} V11={len(V11_OUT)} in {_ig_time.time()-_t_jnl:.1f}s -> {JNL_CACHE_P}', flush=True)


# ── CELL 4: THE 6 MATHEMATICAL VERIFICATION SUITES (Exact Competition Metric + gl_fuse + 2,000-Resample Paired Bootstrap) ──
import json, time
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as rdmd
from rdkit.Chem.MolStandardize import rdMolStandardize

t0 = time.time()
_taut = rdMolStandardize.TautomerEnumerator()
_taut.SetMaxTautomers(64); _taut.SetMaxTransforms(64)
_key_cache = {}
def metric_key_and_fm(smi: str):
    if smi in _key_cache: return _key_cache[smi]
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        _key_cache[smi] = ('', ''); return ('', '')
    fm = rdmd.CalcMolFormula(m)
    try:
        m2 = _taut.Canonicalize(m)
        Chem.RemoveStereochemistry(m2)
        k = Chem.MolToInchiKey(m2)[:14]
    except Exception:
        Chem.RemoveStereochemistry(m)
        k = Chem.MolToInchiKey(m)[:14]
    _key_cache[smi] = (k, fm)
    return _key_cache[smi]

ALL_MIDS = sorted(VAL_TRUTH.keys())
TRUTH_KEYS = {}
for m in ALL_MIDS:
    k_t, _ = metric_key_and_fm(VAL_TRUTH[m]['smiles'])
    TRUTH_KEYS[m] = {VAL_TRUTH[m]['ik14'], k_t} - {''}

# Precompute formulas and true indices for all Top-25 + Wide SMILES
TOP25_FMS = {m: [metric_key_and_fm(s)[1] for s in BASE_TOP25[m]] for m in ALL_MIDS}
SLICES = {
    'ALL_396': ALL_MIDS,
    'timsNP':  [m for m in ALL_MIDS if VAL_TRUTH[m]['bench'] == 'timsNP'],
    'Fold0':   [m for m in ALL_MIDS if VAL_TRUTH[m]['bench'] != 'timsNP'],
    'POS_320': [m for m in ALL_MIDS if VAL_TRUTH[m]['has_pos']],
    'NEG_76':  [m for m in ALL_MIDS if VAL_TRUTH[m]['has_neg'] and not VAL_TRUTH[m]['has_pos']],
}

def eval_preds(preds_by_mid: dict):
    rr = {}
    r1 = {}
    for m in ALL_MIDS:
        lst = preds_by_mid[m][:25]
        tiks = TRUTH_KEYS[m]
        v = 0.0
        for rank, s in enumerate(lst, 1):
            if metric_key_and_fm(s)[0] in tiks:
                v = 1.0 / rank; break
        rr[m] = v
        r1[m] = 1 if v == 1.0 else 0
    return rr, r1

RNG = np.random.default_rng(20261207)
def compare_arm(name: str, preds: dict, ref_rr: dict, ref_r1: dict, ref_name: str = 'Ref'):
    rr, r1 = eval_preds(preds)
    out = {'name': name}
    parts = []
    for sname, mids in SLICES.items():
        a = np.array([rr[m] for m in mids], dtype=np.float64)
        b = np.array([ref_rr[m] for m in mids], dtype=np.float64)
        d = a - b
        delta = float(d.mean())
        w = int((d > 1e-12).sum()); l = int((d < -1e-12).sum())
        # 2,000-resample paired bootstrap
        idx = RNG.integers(0, len(d), size=(2000, len(d)))
        boot = d[idx].mean(axis=1)
        p_gt0 = float((boot > 0).mean())
        ci = [round(float(np.percentile(boot, 2.5)), 5), round(float(np.percentile(boot, 97.5)), 5)]
        r1_w = sum(1 for m in mids if r1[m] == 1 and ref_r1[m] == 0)
        r1_l = sum(1 for m in mids if r1[m] == 0 and ref_r1[m] == 1)
        out[sname] = dict(mrr=round(float(a.mean()), 5), delta=round(delta, 5), p_gt0=round(p_gt0, 3),
                          ci95=ci, w=w, l=l, r1_w=r1_w, r1_l=r1_l)
        if sname in ('ALL_396', 'timsNP', 'NEG_76'):
            parts.append(f"{sname}={a.mean():.5f} ({delta:+.5f}, P={p_gt0:.2f}, {w}W/{l}L, R1:{r1_w}W/{r1_l}L)")
    print(f"  {name:34s} | " + " | ".join(parts))
    return rr, r1, out

def run_keep1_rerank(pos_dicts, pos_lams, neg_dicts, neg_lams, keep1: bool = True):
    preds = {}
    for m in ALL_MIDS:
        top25 = BASE_TOP25[m]; fms = TOP25_FMS[m]
        if len(top25) <= (2 if keep1 else 1):
            preds[m] = list(top25); continue
        has_pos = any(v is not None for v in (ICE_OUT.get(m) or {}).values()) or any(v is not None for v in (GL_OUT.get(m) or {}).values())
        sdicts = [d.get(m, {}) for d in (pos_dicts if has_pos else neg_dicts)]
        lams   = pos_lams if has_pos else neg_lams
        if keep1:
            rest = top25[1:]
            ord_r = gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], fms[1:], sdicts, lams, top_n=len(rest), min_covered=2)
            preds[m] = [top25[0]] + [rest[i] for i in ord_r]
        else:
            ord_a = gl_fuse.rerank_multi(top25, None, [1.0 / (i + 1) for i in range(len(top25))], fms, sdicts, lams, top_n=len(top25), min_covered=2)
            preds[m] = [top25[i] for i in ord_a]
    return preds

# Baseline references
base_rr, base_r1 = eval_preds(BASE_TOP25)
print(f"Base V66AG prefusion: ALL={np.mean(list(base_rr.values())):.5f} | timsNP={np.mean([base_rr[m] for m in SLICES['timsNP']]):.5f} | NEG={np.mean([base_rr[m] for m in SLICES['NEG_76']]):.5f}")

# Exact Public 0.526 6P H1N1 KEEP1 reference!
pred_0526 = run_keep1_rerank(
    [ICE_OUT, GL_OUT, V10_OUT, V9_OUT, CP_OUT, V11_OUT], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08],
    [V10_OUT, V9_OUT, CP_OUT, V11_OUT],                  [0.48, 0.22, 0.16, 0.14], keep1=True
)
ref_rr, ref_r1, _ = compare_arm("00_Public_0526_6P_KEEP1 (vs Base)", pred_0526, base_rr, base_r1)

REPORT = {}
print("\n================ SUITE 1 & 2: DreaMS F1/F7 FIX + 2-FOLD + 8P GRAND UNIFIED (vs Public 0.526 6P KEEP1) ================")
dm0_bug = FOUNDATION_SCORES['dreams_f0_orig']['buggy_f1']
dm0_f1  = FOUNDATION_SCORES['dreams_f0_orig']['fixed_f1']
dm0_f7  = FOUNDATION_SCORES['dreams_f0_f7']['fixed_f1']
dm0_cos = FOUNDATION_SCORES['dreams_f0_f7']['cos']

arms_s2 = [
    ("01_V16B_exact_buggyF1 (scoring!)", dm0_bug, [0.20, 0.20, 0.20, 0.17, 0.08, 0.08, 0.07], [0.28, 0.34, 0.15, 0.13, 0.10]),
    ("02_V16B_FIX_F1_perFormula",        dm0_f1,  [0.20, 0.20, 0.20, 0.17, 0.08, 0.08, 0.07], [0.28, 0.34, 0.15, 0.13, 0.10]),
    ("03_V16B_FIX_F1_plus_F7",           dm0_f7,  [0.20, 0.20, 0.20, 0.17, 0.08, 0.08, 0.07], [0.28, 0.34, 0.15, 0.13, 0.10]),
    ("04_V16B_DreaMS_COS_only_F7",       dm0_cos, [0.20, 0.20, 0.20, 0.17, 0.08, 0.08, 0.07], [0.28, 0.34, 0.15, 0.13, 0.10]),
]
if 'dreams_2fold_f7' in FOUNDATION_SCORES:
    dm01 = FOUNDATION_SCORES['dreams_2fold_f7']['fixed_f1']
    dm01_cos = FOUNDATION_SCORES['dreams_2fold_f7']['cos']
    arms_s2.append(("05_V16B_DreaMS_2FOLD_F0F1_FIXED", dm01,     [0.20, 0.20, 0.20, 0.17, 0.08, 0.08, 0.07], [0.28, 0.34, 0.15, 0.13, 0.10]))
    arms_s2.append(("06_V16B_DreaMS_2FOLD_COS_ONLY",   dm01_cos, [0.20, 0.20, 0.20, 0.17, 0.08, 0.08, 0.07], [0.28, 0.34, 0.15, 0.13, 0.10]))

best_dm = FOUNDATION_SCORES.get('dreams_2fold_f7', FOUNDATION_SCORES['dreams_f0_f7'])['fixed_f1']
REPORT['suite12'] = []
for aname, dmd, pl, nl in arms_s2:
    pr = run_keep1_rerank([ICE_OUT, GL_OUT, dmd, V10_OUT, V9_OUT, CP_OUT, V11_OUT], pl,
                          [dmd, V10_OUT, V9_OUT, CP_OUT, V11_OUT], nl, keep1=True)
    _, _, r_o = compare_arm(aname, pr, ref_rr, ref_r1)
    REPORT['suite12'].append(r_o)

# Also test adding FIORA Model B on Neg + UltraMS test!
pr_fiora = run_keep1_rerank([ICE_OUT, GL_OUT, best_dm, V10_OUT, V9_OUT, CP_OUT, V11_OUT], [0.20, 0.20, 0.20, 0.17, 0.08, 0.08, 0.07],
                            [best_dm, FIO_OUT, V10_OUT, V9_OUT, CP_OUT, V11_OUT],         [0.24, 0.18, 0.28, 0.12, 0.10, 0.08], keep1=True)
_, _, r_fio = compare_arm("07_8P_Add_FIORA_ModelB_Neg", pr_fiora, ref_rr, ref_r1)
REPORT['suite12'].append(r_fio)

if 'ultrams_f0_f7' in FOUNDATION_SCORES:
    um_cos = FOUNDATION_SCORES['ultrams_f0_f7']['cos']
    pr_u = run_keep1_rerank([ICE_OUT, GL_OUT, best_dm, um_cos, V10_OUT, V9_OUT, CP_OUT, V11_OUT], [0.19, 0.19, 0.18, 0.10, 0.14, 0.07, 0.07, 0.06],
                            [best_dm, um_cos, V10_OUT, V9_OUT, CP_OUT, V11_OUT],                  [0.24, 0.12, 0.30, 0.14, 0.11, 0.09], keep1=True)
    _, _, r_u = compare_arm("08_Add_UltraMS_Cos_w10_sum1", pr_u, ref_rr, ref_r1)
    REPORT['suite12'].append(r_u)

print("\n================ SUITE 3: DreaMS WEIGHT SIMPLEX SWEEP (STRICT sum_lam=1.00, KEEP1) ================")
for w_dm in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
    rem = 1.0 - w_dm
    pl = [0.25*rem, 0.25*rem, w_dm, 0.22*rem, 0.10*rem, 0.10*rem, 0.08*rem]
    nl = [w_dm, 0.48*rem, 0.22*rem, 0.16*rem, 0.14*rem]
    pr = run_keep1_rerank([ICE_OUT, GL_OUT, best_dm, V10_OUT, V9_OUT, CP_OUT, V11_OUT], pl,
                          [best_dm, V10_OUT, V9_OUT, CP_OUT, V11_OUT], nl, keep1=True)
    compare_arm(f"w_DreaMS={w_dm:.2f}", pr, ref_rr, ref_r1)

print("\n================ SUITE 4: BUCKET [2] (60.4% LOST MRR!) — SELECTIVE UNANIMOUS-CONSENSUS RANK-1 FLIP ================")
print("  (Hard Acceptance Gate for LB: Swap Precision >= 70% AND Bootstrap P(>0) >= 95%!)")
# First compute best KEEP1 predictions as starting point
pr_k1_best = run_keep1_rerank([ICE_OUT, GL_OUT, best_dm, V10_OUT, V9_OUT, CP_OUT, V11_OUT], [0.20, 0.20, 0.20, 0.17, 0.08, 0.08, 0.07],
                              [best_dm, V10_OUT, V9_OUT, CP_OUT, V11_OUT],                  [0.28, 0.34, 0.15, 0.13, 0.10], keep1=True)
k1_rr, k1_r1 = eval_preds(pr_k1_best)

# Build per-molecule z-scored same-formula family scores (5 orthogonal families!)
FAMILIES_POS = [('ICE', ICE_OUT), ('GL', GL_OUT), ('DreaMS', best_dm), ('V10', V10_OUT), ('V9', V9_OUT), ('CP', CP_OUT), ('V11', V11_OUT)]
FAMILIES_NEG = [('DreaMS', best_dm), ('V10', V10_OUT), ('V9', V9_OUT), ('CP', CP_OUT), ('V11', V11_OUT), ('FIORA', FIO_OUT)]

def z_within_r1_fm(top25, fms, score_dict):
    fm0 = fms[0]
    idxs = [i for i, f in enumerate(fms) if f == fm0]
    vals = [score_dict.get(top25[i]) for i in idxs]
    valid = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    if len(valid) < 2: return {}
    mu, sd = float(np.mean(valid)), float(np.std(valid))
    if sd < 1e-8: return {}
    return {i: (float(v) - mu) / sd for i, v in zip(idxs, vals) if v is not None and np.isfinite(float(v))}

REPORT['suite4_r1_flip'] = []
for min_agree, z_margin, max_src in [
    (4, 0.6, 3), (4, 1.0, 3), (4, 1.2, 3), (4, 1.5, 3),
    (5, 0.6, 3), (5, 0.9, 3), (5, 1.2, 3), (5, 1.5, 5),
    (6, 0.6, 5), (6, 1.0, 5),
]:
    preds_fl = {}
    n_flips = 0
    for m in ALL_MIDS:
        lst = list(pr_k1_best[m]); fms = [metric_key_and_fm(s)[1] for s in lst]
        if len(lst) < 2:
            preds_fl[m] = lst; continue
        has_pos = any(v is not None for v in (ICE_OUT.get(m) or {}).values()) or any(v is not None for v in (GL_OUT.get(m) or {}).values())
        fams = FAMILIES_POS if has_pos else FAMILIES_NEG
        z_maps = [z_within_r1_fm(lst, fms, d.get(m, {})) for _, d in fams]
        z_maps = [zm for zm in z_maps if 0 in zm]
        best_j, best_score = None, -1e9
        if len(z_maps) >= min_agree:
            for j in range(1, min(max_src, len(lst))):
                if fms[j] != fms[0]: continue
                diffs = [zm[j] - zm[0] for zm in z_maps if j in zm]
                n_pos = sum(1 for x in diffs if x > 0.0)
                n_strong = sum(1 for x in diffs if x >= z_margin)
                # Require ALL available families >= min_agree to agree j > 0 AND at least min_agree with margin >= z_margin
                if len(diffs) >= min_agree and n_pos == len(diffs) and n_strong >= min_agree:
                    sc = float(np.mean(diffs))
                    if sc > best_score:
                        best_score = sc; best_j = j
        if best_j is not None:
            cand = lst.pop(best_j); lst.insert(0, cand); n_flips += 1
        preds_fl[m] = lst
    rr_f, r1_f, out_f = compare_arm(f"R1Flip(K>={min_agree},dz>={z_margin:.1f},r<={max_src}) n={n_flips:2d}", preds_fl, k1_rr, k1_r1)
    r1w, r1l = out_f['ALL_396']['r1_w'], out_f['ALL_396']['r1_l']
    prec = (100.0 * r1w / (r1w + r1l)) if (r1w + r1l) > 0 else 0.0
    out_f['n_flips'] = n_flips; out_f['r1_precision'] = round(prec, 1)
    if n_flips > 0:
        print(f"      -> Swap Precision = {r1w}/{r1w+r1l} ({prec:.1f}%)")
    REPORT['suite4_r1_flip'].append(out_f)

print("\n================ SUITE 5: BUCKET [3] — CROSS-FORMULA RANKS 2-25 RERANKING (KEEP1 LOCKED) ================")
# Pass identical dummy formula ['X']*len(rest) into gl_fuse.rerank_multi so ALL Ranks 2-25 compete across formulas!
dm_wide = FOUNDATION_SCORES.get('dreams_2fold_f7', FOUNDATION_SCORES['dreams_f0_f7'])['cos']
for cf_lam in (0.25, 0.50, 0.75, 1.00):
    preds_cf = {}
    for m in ALL_MIDS:
        top25 = BASE_TOP25[m]
        if len(top25) <= 2: preds_cf[m] = list(top25); continue
        rest = top25[1:]
        has_pos = any(v is not None for v in (ICE_OUT.get(m) or {}).values()) or any(v is not None for v in (GL_OUT.get(m) or {}).values())
        if has_pos:
            sdicts = [ICE_OUT.get(m, {}), GL_OUT.get(m, {}), dm_wide.get(m, {}), V10_OUT.get(m, {}), V9_OUT.get(m, {}), CP_OUT.get(m, {}), V11_OUT.get(m, {})]
            lams = [cf_lam * w for w in (0.20, 0.20, 0.20, 0.17, 0.08, 0.08, 0.07)]
        else:
            sdicts = [dm_wide.get(m, {}), V10_OUT.get(m, {}), V9_OUT.get(m, {}), CP_OUT.get(m, {}), V11_OUT.get(m, {})]
            lams = [cf_lam * w for w in (0.28, 0.34, 0.15, 0.13, 0.10)]
        ord_r = gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], ['ALL'] * len(rest), sdicts, lams, top_n=len(rest), min_covered=2)
        preds_cf[m] = [top25[0]] + [rest[i] for i in ord_r]
    compare_arm(f"CrossFM_R2-25_lam={cf_lam:.2f} (vs K1)", preds_cf, k1_rr, k1_r1)

print("\n================ SUITE 6: BUCKET [4] — TAIL-ONLY WIDE-POOL RESCUE (RANKS 18-25, ZERO R1-17 RISK!) ================")
dm_wpool = FOUNDATION_SCORES.get('dreams_2fold_f7', FOUNDATION_SCORES['dreams_f0_f7'])['wide_cos']
for insert_at, max_add, min_beat_r5 in [(20, 2, 0.0), (18, 3, 0.0), (15, 3, 0.03), (20, 3, -0.02)]:
    preds_wp = {}
    n_ins = 0
    for m in ALL_MIDS:
        lst = list(pr_k1_best[m])[:25]
        wsc = dm_wpool.get(m, {})
        ex = [s for s in WIDE_EXTRA.get(m, []) if s in wsc and s not in set(lst)]
        if ex and len(lst) >= insert_at:
            ref_sc = np.median([wsc[s] for s in lst[:5] if s in wsc]) if any(s in wsc for s in lst[:5]) else 1.0
            ex_sorted = sorted(ex, key=lambda s: -wsc[s])
            picked = [s for s in ex_sorted[:max_add] if wsc[s] >= ref_sc + min_beat_r5]
            if picked:
                lst = (lst[:insert_at - 1] + picked + lst[insert_at - 1:])[:25]
                n_ins += len(picked)
        preds_wp[m] = lst
    compare_arm(f"WideTail(pos={insert_at},k={max_add},d>={min_beat_r5:+.2f}) ins={n_ins:3d}", preds_wp, k1_rr, k1_r1)

(DRIVE_V / 'offline_verification_report.json').write_text(json.dumps(REPORT, indent=2), encoding='utf-8')
print(f"\n[DONE] All 6 mathematical suites complete in {time.time()-t0:.1f}s! Report saved -> {DRIVE_V / 'offline_verification_report.json'}")

