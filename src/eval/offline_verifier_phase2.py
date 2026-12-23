# ==============================================================================
# CASMI 2026 — PHASE 2 OFFLINE MATHEMATICAL VERIFIER (396 REAL V66AG MOLECULES)
# Runs in ~2 min on Colab T4/L4 (0 Kaggle LB slots!) using Drive-cached jnliang
# V10/V9/CP/V11 scores + 2-Fold DreaMS checkpoints + 477k COCONUT 2.0 (CC0).
#
# CHECK 1: Exact sanpier Cell 41 Arm 'a' (4v vs 5v V18-B) & Arm 'b' (ICE-covered
#          6/6 vs 7/7 unanimous + DreaMS_2Fold) + molecule-by-molecule flip dump
#          + additive CrossFM_Cos_R2-25 verification.
# CHECK 2: 477k COCONUT 2.0 Weak-Only "Outside Check" (coverage + blind rescue
#          on all 246 timsNP NPs & the 13 missing-from-Top25 mols + gated R4-10).
# CHECK 3: In-Test Spectral Networking Prototype (DreaMS 512-d cosine + exact
#          biochemical mass shifts across val_test.parquet, host-approved 752297).
# ==============================================================================
import collections, gc, json, math, os, shutil, subprocess, sys, time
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
LOCAL = Path('/content/val396_bench')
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
    import rdkit, scipy, pyarrow
except Exception:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit==2026.03.3', 'pyarrow', 'kaggle', 'scipy'], check=True)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, rdMolDescriptors as rdmd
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
GL_OUT  = json.loads((VAL_DIR / 'gl_out.json').read_text(encoding='utf-8'))
VAL_TEST_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')
ALL_MIDS = sorted(VAL_TRUTH.keys())
BASE_TOP25 = {m: E004['prefusion'].get(m, [])[:25] for m in ALL_MIDS}

if str(VAL_DIR) not in sys.path:
    sys.path.insert(0, str(VAL_DIR))
import gl_fuse

# Instant load of cached jnliang V10/V9/CP/V11 scores from Drive!
JNL_CACHE_P = DRIVE_V / 'jnliang_val396_scores_v1.pt'
assert JNL_CACHE_P.is_file(), f'Missing cached jnliang scores at {JNL_CACHE_P}! Run offline_verifier_onecell.py Cell 3 once.'
_jc = torch.load(str(JNL_CACHE_P), map_location='cpu', weights_only=False)
V10_OUT, V9_OUT, CP_OUT, V11_OUT = _jc['v10'], _jc['v9'], _jc['cp'], _jc['v11']
print(f'[INSTANT LOAD] jnliang V10={len(V10_OUT)} V9={len(V9_OUT)} CP={len(CP_OUT)} V11={len(V11_OUT)} | val396={len(ALL_MIDS)}', flush=True)

# Exact tautomer-canonical InChIKey-14 & formula (matches casmi chem.score_key & sanpier _c2_chem)
_TAUT = rdMolStandardize.TautomerEnumerator()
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

def key_fn(s: str):
    k = metric_key_and_fm(s)[0]
    return k if k else None

TRUTH_KEYS = {}
TRUTH_SMIS = {}
for m in ALL_MIDS:
    tsmi = VAL_TRUTH[m]['smiles']
    TRUTH_SMIS[m] = tsmi
    kt, _ = metric_key_and_fm(tsmi)
    TRUTH_KEYS[m] = {VAL_TRUTH[m]['ik14'], kt} - {''}

TOP25_FMS = {m: [metric_key_and_fm(s)[1] for s in BASE_TOP25[m]] for m in ALL_MIDS}
SLICES = {
    'ALL_396': ALL_MIDS,
    'timsNP':  [m for m in ALL_MIDS if VAL_TRUTH[m]['bench'] == 'timsNP'],
    'Fold0':   [m for m in ALL_MIDS if VAL_TRUTH[m]['bench'] != 'timsNP'],
    'POS_320': [m for m in ALL_MIDS if VAL_TRUTH[m]['has_pos']],
    'NEG_76':  [m for m in ALL_MIDS if VAL_TRUTH[m]['has_neg'] and not VAL_TRUTH[m]['has_pos']],
}

def true_rank(lst, mid):
    tiks = TRUTH_KEYS[mid]
    for r, s in enumerate(lst[:25], 1):
        if metric_key_and_fm(s)[0] in tiks:
            return r
    return 0

def eval_preds(preds_by_mid: dict):
    rr, r1 = {}, {}
    for m in ALL_MIDS:
        rk = true_rank(preds_by_mid[m], m)
        rr[m] = (1.0 / rk) if rk > 0 else 0.0
        r1[m] = 1 if rk == 1 else 0
    return rr, r1

RNG = np.random.default_rng(20261208)
def compare_arm(name: str, preds: dict, ref_rr: dict, ref_r1: dict, show_fold0: bool = False):
    rr, r1 = eval_preds(preds)
    out = {'name': name}
    parts = []
    show_s = ('ALL_396', 'timsNP', 'Fold0', 'NEG_76') if show_fold0 else ('ALL_396', 'timsNP', 'NEG_76')
    for sname, mids in SLICES.items():
        a = np.array([rr[m] for m in mids], dtype=np.float64)
        b = np.array([ref_rr[m] for m in mids], dtype=np.float64)
        d = a - b
        delta = float(d.mean())
        w = int((d > 1e-12).sum()); l = int((d < -1e-12).sum())
        idx = RNG.integers(0, len(d), size=(2000, len(d)))
        boot = d[idx].mean(axis=1)
        p_gt0 = float((boot > 0).mean())
        r1_w = sum(1 for m in mids if r1[m] == 1 and ref_r1[m] == 0)
        r1_l = sum(1 for m in mids if r1[m] == 0 and ref_r1[m] == 1)
        out[sname] = dict(mrr=round(float(a.mean()), 5), delta=round(delta, 5), p_gt0=round(p_gt0, 3),
                          w=w, l=l, r1_w=r1_w, r1_l=r1_l)
        if sname in show_s:
            parts.append(f"{sname}={a.mean():.5f} ({delta:+.5f}, P={p_gt0:.2f}, {w}W/{l}L, R1:{r1_w}W/{r1_l}L)")
    print(f"  {name:38s} | " + " | ".join(parts), flush=True)
    return rr, r1, out

# ── 1. Score 2-Fold DreaMS (Pure Cosine + 512-d Spec Embeddings + 4096-d Head-1 FP) (~15s GPU, cached!) ──
for d_code in (DRIVE_D / 'export' / 'kaggle_pkg', DRIVE_D / 'code'):
    if d_code.is_dir() and str(d_code) not in sys.path:
        sys.path.insert(0, str(d_code))
import dreams_infer as dm

DM_F0_P = DRIVE_D / 'ckpts' / 'best_dreams_fold0.pt'
DM_F1_P = DRIVE_D / 'ckpts' / 'best_dreams_fold1.pt'
assert DM_F0_P.is_file() and DM_F1_P.is_file(), f'Need both Fold 0 & Fold 1 checkpoints in {DRIVE_D / "ckpts"}'

DM_P2_CACHE = DRIVE_V / 'dreams_2fold_phase2_v1.pt'
def _norm_add(a):
    s = str(a or '').strip().replace(' ', '')
    return s.replace('M-H2O+H', 'M+H-H2O').replace('M-H2O-H', 'M-H-H2O')

if DM_P2_CACHE.is_file():
    _dc = torch.load(str(DM_P2_CACHE), map_location='cpu', weights_only=False)
    DM2_COS = _dc['dm2_cos']
    SPEC_EMB_F0 = _dc['spec_emb_f0']   # dict[mid -> tensor(512)]
    SPEC_EMB_F1 = _dc['spec_emb_f1']
    SPEC_EMB_AVG = _dc['spec_emb_avg']
    SPEC_FP_AVG = _dc['spec_fp_avg']   # dict[mid -> tensor(4096)]
    FP_PRIOR_AVG = _dc['fp_prior_avg'] # tensor(4096)
    print(f'[INSTANT LOAD] 2-Fold DreaMS cache ({len(DM2_COS)} mols) from {DM_P2_CACHE}', flush=True)
else:
    t0 = time.time()
    all_t25 = sorted({s for m in ALL_MIDS for s in BASE_TOP25[m]})
    fp_l, ds_l, smis_ok = [], [], []
    for s in all_t25:
        rf = dm.featurize_molecule_fp_desc(s)
        if rf is not None:
            smis_ok.append(s); fp_l.append(rf[0]); ds_l.append(rf[1])
    smi_idx = {s: i for i, s in enumerate(smis_ok)}
    fp_arr = np.stack(fp_l, axis=0)
    ds_arr = np.stack(ds_l, axis=0)

    raw_specs, mid_sl = [], {}
    for mid, g in VAL_TEST_DF.groupby('molecule_id', sort=False):
        mid = str(mid)
        if mid not in VAL_TRUTH:
            continue
        s0 = len(raw_specs)
        cand_rows = []
        for r in g.itertuples(index=False):
            pmz = float(r.precursor_mz)
            if not math.isfinite(pmz) or pmz <= 30.0 or pmz > 2000.0:
                continue
            ma = np.asarray(r.ms2_mzs, dtype=np.float32).reshape(-1)
            ia = np.asarray(r.ms2_normalized_intensities, dtype=np.float32).reshape(-1)
            n = min(len(ma), len(ia))
            ma, ia = ma[:n], ia[:n]
            ok = np.isfinite(ma) & np.isfinite(ia) & (ma > 0.0) & (ma <= 2000.0) & (ia > 0.0)
            if int(ok.sum()) < 3:
                continue
            af = _norm_add(getattr(r, 'adduct', ''))
            cand_rows.append((ma[ok], ia[ok], pmz,
                              dm.parse_is_pos(getattr(r, 'ionization_mode', None), af),
                              dm.parse_adduct_id(af),
                              dm.parse_instr_id(getattr(r, 'instrument_type', '')),
                              dm.parse_ce_ev(getattr(r, 'collision_energy_ev', None),
                                             getattr(r, 'collision_energy_orig', None),
                                             getattr(r, 'collision_energy_orig_units', None))))
        if not cand_rows:
            for r in g.itertuples(index=False):
                pmz = float(r.precursor_mz)
                if not math.isfinite(pmz) or pmz <= 30.0:
                    continue
                af = _norm_add(getattr(r, 'adduct', ''))
                cand_rows.append((r.ms2_mzs, r.ms2_normalized_intensities, pmz,
                                  dm.parse_is_pos(getattr(r, 'ionization_mode', None), af),
                                  dm.parse_adduct_id(af), dm.parse_instr_id(getattr(r, 'instrument_type', '')),
                                  dm.parse_ce_ev(getattr(r, 'collision_energy_ev', None), getattr(r, 'collision_energy_orig', None))))
        raw_specs.extend(cand_rows)
        if len(raw_specs) > s0:
            mid_sl[mid] = (s0, len(raw_specs))

    @torch.no_grad()
    def _encode_fold(ckpt_p: Path):
        mod, _ = dm.load_dreams_checkpoint(ckpt_p, device=DEVICE)
        prior = mod.fp_prior.detach().float().cpu()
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
            fb = torch.from_numpy(dm.unpack_fp_batch(fp_arr[i0:i0+1024])).to(DEVICE)
            db = torch.from_numpy(ds_arr[i0:i0+1024]).to(DEVICE)
            with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda'), dtype=AMP_DTYPE):
                mol_l.append(mod.encode_molecule(fb, db).float().cpu())
        mol_em = torch.cat(mol_l, dim=0)
        cos_d, emb_d, fp_d = {}, {}, {}
        for mid, (s0, s1) in mid_sl.items():
            qfp = sp_fp[s0:s1].mean(dim=0)
            qem = F.normalize(sp_em[s0:s1].mean(dim=0, keepdim=True), dim=-1)[0]
            emb_d[mid] = qem; fp_d[mid] = qfp
            cs25 = [s for s in BASE_TOP25[mid] if s in smi_idx]
            if cs25:
                ixs = [smi_idx[s] for s in cs25]
                sc = (mol_em[ixs] @ qem).numpy()
                cos_d[mid] = {s: float(sc[j]) for j, s in enumerate(cs25)}
        del mod, sp_fp, sp_em, mol_em
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return cos_d, emb_d, fp_d, prior

    c0, SPEC_EMB_F0, fp0, pr0 = _encode_fold(DM_F0_P)
    c1, SPEC_EMB_F1, fp1, pr1 = _encode_fold(DM_F1_P)
    DM2_COS, SPEC_EMB_AVG, SPEC_FP_AVG = {}, {}, {}
    for m in ALL_MIDS:
        if m in c0 and m in c1:
            DM2_COS[m] = {s: 0.5 * (c0[m][s] + c1[m][s]) for s in c0[m] if s in c1[m]}
            SPEC_EMB_AVG[m] = F.normalize((SPEC_EMB_F0[m] + SPEC_EMB_F1[m]).unsqueeze(0), dim=-1)[0]
            SPEC_FP_AVG[m] = 0.5 * (fp0[m] + fp1[m])
    FP_PRIOR_AVG = 0.5 * (pr0 + pr1)
    torch.save(dict(dm2_cos=DM2_COS, spec_emb_f0=SPEC_EMB_F0, spec_emb_f1=SPEC_EMB_F1,
                    spec_emb_avg=SPEC_EMB_AVG, spec_fp_avg=SPEC_FP_AVG, fp_prior_avg=FP_PRIOR_AVG), str(DM_P2_CACHE))
    print(f'[DreaMS 2-Fold] Computed & cached ({len(DM2_COS)} mols) in {time.time()-t0:.1f}s', flush=True)

# ── Build Exact Baselines: 0.526 KEEP1 & V18-A (exact POS 0.526 + NEG 2-Fold DreaMS w=0.28) ──
def run_keep1_rerank(pos_dicts, pos_lams, neg_dicts, neg_lams, cross_fm: bool = False):
    preds = {}
    for m in ALL_MIDS:
        top25 = BASE_TOP25[m]; fms = TOP25_FMS[m]
        if len(top25) <= 2:
            preds[m] = list(top25); continue
        has_pos = any(v is not None for v in (ICE_OUT.get(m) or {}).values()) or any(v is not None for v in (GL_OUT.get(m) or {}).values())
        sdicts = [d.get(m, {}) for d in (pos_dicts if has_pos else neg_dicts)]
        lams   = pos_lams if has_pos else neg_lams
        rest = top25[1:]
        fm_arg = ['ALL'] * len(rest) if cross_fm else fms[1:]
        ord_r = gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], fm_arg, sdicts, lams, top_n=len(rest), min_covered=2)
        preds[m] = [top25[0]] + [rest[i] for i in ord_r]
    return preds

pred_0526 = run_keep1_rerank(
    [ICE_OUT, GL_OUT, V10_OUT, V9_OUT, CP_OUT, V11_OUT], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08],
    [V10_OUT, V9_OUT, CP_OUT, V11_OUT],                  [0.48, 0.22, 0.16, 0.14],
)
pred_v18a = run_keep1_rerank(
    [ICE_OUT, GL_OUT, V10_OUT, V9_OUT, CP_OUT, V11_OUT], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08],
    [DM2_COS, V10_OUT, V9_OUT, CP_OUT, V11_OUT],         [0.28, 0.34, 0.15, 0.13, 0.10],
)
rr_0526, r1_0526 = eval_preds(pred_0526)
rr_v18a, r1_v18a = eval_preds(pred_v18a)
print('\n================================================================================')
print('BASELINES ON VAL396 (396 REAL V66AG MOLECULES: 246 timsNP + 150 Fold0, 76 NEG)')
print('================================================================================')
compare_arm('00_V18-A_KEEP1 (vs 0.526 KEEP1)', pred_v18a, rr_0526, r1_0526, show_fold0=True)

# ==============================================================================
# CHECK 1: EXACT sanpier CELL 41 ARM 'a' (4v vs 5v) & ARM 'b' (6/6 vs 7/7) AUDIT
# ==============================================================================
print('\n================================================================================')
print("CHECK 1: EXACT sanpier CELL 41 ARM 'a' & ARM 'b' PRECISION & MARGIN SWEEP")
print('================================================================================')

_C2_BAD = frozenset(('', 'C', 'CC', 'CCC'))
_LAMS_A4 = (0.48, 0.22, 0.16, 0.14)
_LAMS_A5 = (0.34, 0.15, 0.13, 0.10, 0.28)
_LAMS_B6 = (0.25, 0.25, 0.22, 0.10, 0.10, 0.08)
_LAMS_B5 = (0.34, 0.26, 0.14, 0.14, 0.12)
_LAMS_B7 = (0.22, 0.22, 0.19, 0.09, 0.09, 0.07, 0.12)  # ICE, GL, V10, V9, CP, V11, DM2
_LAMS_B6_1IG = (0.29, 0.23, 0.12, 0.12, 0.10, 0.14)    # ICE/GL, V10, V9, CP, V11, DM2

def _c2_f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan

def _c2_z(L, d):
    a = np.array([_c2_f(d.get(s)) if d else math.nan for s in L], dtype=np.float64)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return {s: math.nan for s in L}
    sd = float(np.std(a[ok]))
    if sd < 1e-9:
        return {s: (0.0 if o else math.nan) for s, o in zip(L, ok)}
    mu = float(np.mean(a[ok]))
    return {s: ((float(v) - mu) / sd if o else math.nan) for s, v, o in zip(L, a, ok)}

def compute_c2_arm(preds_in: dict, arm: str, mode: str, min_agreed: float = 0.0, max_chal_rank: int = 25, sort_by: str = 'default'):
    """Bit-exact replication of sanpier Cell 41 _c2_neural with selectable consensus modes:
       Arm 'a' modes: 'a_4v' (sanpier 0.531), 'a_5v' (V18-B + DreaMS)
       Arm 'b' modes:
         'b_sanpier' : N4 agree + 6-model fused > 0 (exact sanpier Arm b)
         'b_5n_dm'   : N4 + DreaMS (5/5) agree + 6-model fused > 0
         'b_6unanim' : ALL available of (ICE, GL, V10, V9, CP, V11) agree (6/6 or 5/5) + fused > 0
         'b_7unanim' : ALL available of (ICE, GL, V10, V9, CP, V11, DreaMS_2Fold) agree (7/7 or 6/6) + fused > 0
    """
    out = []
    N_all = [V10_OUT, V9_OUT, CP_OUT, V11_OUT]
    for mid in ALL_MIDS:
        L = list(dict.fromkeys(preds_in[mid][:25]))
        if len(L) < 2 or L[0] in _C2_BAD:
            continue
        di, dg = ICE_OUT.get(mid) or {}, GL_OUT.get(mid) or {}
        has_i = any(v is not None for v in di.values())
        has_g = any(v is not None for v in dg.values())
        if (arm == 'a') == (has_i or has_g):
            continue
        N4 = [d.get(mid) or {} for d in N_all]
        if not all(N4):
            continue
        lead = L[0]
        fl = formula_fn(lead)
        same = [s for s in L[1:max_chal_rank] if s not in _C2_BAD and fl and formula_fn(s) == fl]
        if not same:
            continue
        dmd = DM2_COS.get(mid) or {}
        has_dm = math.isfinite(_c2_f(dmd.get(lead)))

        if arm == 'a':
            if mode == 'a_5v' and has_dm:
                M, lams, vote_idx = N4 + [dmd], _LAMS_A5, list(range(5))
            else:
                M, lams, vote_idx = N4, _LAMS_A4, list(range(4))
        else:
            ig_list = ([di, dg] if (has_i and has_g) else ([di] if has_i else [dg]))
            n_ig = len(ig_list)
            if mode == 'b_sanpier':
                M = ig_list + N4
                lams = _LAMS_B6 if n_ig == 2 else _LAMS_B5
                vote_idx = list(range(n_ig, n_ig + 4))
            elif mode == 'b_5n_dm':
                M = ig_list + N4 + ([dmd] if has_dm else [])
                lams = (_LAMS_B7 if n_ig == 2 else _LAMS_B6_1IG) if has_dm else (_LAMS_B6 if n_ig == 2 else _LAMS_B5)
                vote_idx = list(range(n_ig, len(M)))
            elif mode == 'b_6unanim':
                M = ig_list + N4
                lams = _LAMS_B6 if n_ig == 2 else _LAMS_B5
                vote_idx = list(range(len(M)))
            elif mode == 'b_7unanim':
                if not has_dm:
                    continue
                M = ig_list + N4 + [dmd]
                lams = _LAMS_B7 if n_ig == 2 else _LAMS_B6_1IG
                vote_idx = list(range(len(M)))
            else:
                raise ValueError(mode)

        Z = [_c2_z(L, d) for d in M]
        rl = [_c2_f(M[i].get(lead)) for i in vote_idx]
        if not all(math.isfinite(x) for x in rl):
            continue
        cands = []
        for c in same:
            rc = [_c2_f(M[i].get(c)) for i in vote_idx]
            if not all(math.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):
                continue
            dz_vote = [Z[i][c] - Z[i][lead] for i in vote_idx]
            if not all(math.isfinite(x) for x in dz_vote):
                continue
            agreed = min(dz_vote)
            if agreed < min_agreed:
                continue
            fused = sum(l * ((z[c] if math.isfinite(z[c]) else 0.0) - (z[lead] if math.isfinite(z[lead]) else 0.0))
                        for l, z in zip(lams, Z))
            if not math.isfinite(fused):
                continue
            if arm == 'b' and fused <= 0.0:
                continue
            if sort_by == 'agreed' or (sort_by == 'default' and arm == 'a'):
                key_pair = (agreed, fused)
            else:
                key_pair = (fused, agreed)
            cands.append((key_pair, c, agreed, fused, dz_vote))
        if not cands:
            continue
        kl = key_fn(lead)
        if kl is None:
            continue
        cands.sort(key=lambda t: (-t[0][0], -t[0][1], L.index(t[1])))
        pick = next((t for t in cands if key_fn(t[1]) is not None and key_fn(t[1]) != kl), None)
        if pick is None:
            continue
        (m1, m2), chal, agreed, fused, dz_vote = pick
        # Per-model dz snapshot for molecule-by-molecule forensic inspection
        def _dz_one(d):
            zm = _c2_z(L, d.get(mid) or {})
            vc, vl = zm.get(chal, math.nan), zm.get(lead, math.nan)
            return round(vc - vl, 2) if (math.isfinite(vc) and math.isfinite(vl)) else None
        out.append(dict(
            mid=mid, bench=VAL_TRUTH[mid]['bench'],
            lead=lead, chal=chal, chal_rank=L.index(chal) + 1,
            metric=round(m1, 4), second=round(m2, 4),
            agreed=round(agreed, 3), fused=round(fused, 3),
            n_voters=len(vote_idx),
            dz=dict(ICE=_dz_one(ICE_OUT), GL=_dz_one(GL_OUT), DM=_dz_one(DM2_COS),
                    V10=_dz_one(V10_OUT), V9=_dz_one(V9_OUT), CP=_dz_one(CP_OUT), V11=_dz_one(V11_OUT)),
            rk_before=true_rank(L, mid),
        ))
    out.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))
    return out

def apply_swaps(preds_in: dict, entries: list, cap: int):
    picks = {e['mid']: (e['lead'], e['chal']) for e in entries[:cap]}
    out = {}
    for m in ALL_MIDS:
        L = list(preds_in[m])
        if m in picks:
            lead, chal = picks[m]
            if L and L[0] == lead and chal in L[1:]:
                L = [chal, lead] + [t for t in L[1:] if t != chal]
        out[m] = L
    return out

def dump_flips(title: str, preds_in: dict, entries: list, max_show: int = 25):
    print(f'\n  --- {title} (total eligible={len(entries)}) ---', flush=True)
    w_tot = l_tot = n_tot = 0
    for idx, e in enumerate(entries[:max_show], 1):
        m = e['mid']
        L_new = [e['chal'], e['lead']] + [t for t in preds_in[m][1:] if t != e['chal']]
        rb, ra = e['rk_before'], true_rank(L_new, m)
        dr = ((1.0 / ra) if ra else 0.0) - ((1.0 / rb) if rb else 0.0)
        tag = 'WIN ' if dr > 1e-9 else ('LOSS' if dr < -1e-9 else 'neut')
        if dr > 1e-9: w_tot += 1
        elif dr < -1e-9: l_tot += 1
        else: n_tot += 1
        dzs = ' '.join(f'{k}:{v:+.2f}' if v is not None else f'{k}:--' for k, v in e['dz'].items())
        print(f"    #{idx:02d} [{tag}] {m:13s} ({e['bench']:6s}) rk:{rb:2d}->{ra:2d} (c_rk={e['chal_rank']:2d}) "
              f"fus={e['fused']:+.3f} minZ={e['agreed']:+.3f} | {dzs}", flush=True)
    prec = (100.0 * w_tot / (w_tot + l_tot)) if (w_tot + l_tot) > 0 else 0.0
    print(f"    => Shown {min(len(entries), max_show)}: {w_tot}W / {l_tot}L / {n_tot} neut | Non-neutral precision = {prec:.1f}%", flush=True)

# 1A. Arm 'a' (ICE-blind): 4-Voter (sanpier 0.531) vs 5-Voter (V18-B scoring now!)
e_a4 = compute_c2_arm(pred_0526, 'a', 'a_4v')
e_a4_on_v18a = compute_c2_arm(pred_v18a, 'a', 'a_4v')
e_a5_v18b = compute_c2_arm(pred_v18a, 'a', 'a_5v')
pred_0531 = apply_swaps(pred_0526, e_a4, 15)
pred_v18b = apply_swaps(pred_v18a, e_a5_v18b, 15)
rr_0531, r1_0531 = eval_preds(pred_0531)
rr_v18b, r1_v18b = eval_preds(pred_v18b)

print('\n[1A] ARM a (ICE-blind): sanpier 0.531 (4-voter) vs V18-B (5-voter + DreaMS):')
compare_arm('01_sanpier_0531_ArmA_4v_cap15 (vs 0526)', pred_0531, rr_0526, r1_0526, show_fold0=True)
compare_arm('02_V18-A_plus_ArmA_4v_cap15   (vs 0531)', apply_swaps(pred_v18a, e_a4_on_v18a, 15), rr_0531, r1_0531, show_fold0=True)
compare_arm('03_V18-B_ArmA_5v_cap15        (vs 0531)', pred_v18b, rr_0531, r1_0531, show_fold0=True)
for cap_a in (10, 15, 25, 999):
    compare_arm(f'   V18-B_ArmA_5v_cap={cap_a:<3d}     (vs V18-A)', apply_swaps(pred_v18a, e_a5_v18b, cap_a), rr_v18a, r1_v18a)
dump_flips("Arm 'a' 4-Voter (sanpier 0.531)", pred_0526, e_a4, max_show=20)
dump_flips("Arm 'a' 5-Voter (V18-B scoring now!)", pred_v18a, e_a5_v18b, max_show=20)

# 1B. Arm 'b' (ICE-covered) — 4 Variants × Cap & Margin Sweep (measured vs V18-B anchor!)
print("\n[1B] ARM 'b' (ICE-covered Rank-1 Swap) — 4 CONSENSUS MODES vs V18-B ANCHOR:")
BEST_B_PREDS = pred_v18b
BEST_B_NAME = 'None'
BEST_B_SCORE = -1e9
for mode_b in ('b_sanpier', 'b_5n_dm', 'b_6unanim', 'b_7unanim'):
    for sort_b in ('default', 'agreed'):
        eb = compute_c2_arm(pred_v18b, 'b', mode_b, min_agreed=0.0, max_chal_rank=25, sort_by=sort_b)
        for cap_b in (5, 8, 10, 12, 15, 25):
            if cap_b > len(eb) and cap_b != 25:
                continue
            pb = apply_swaps(pred_v18b, eb, cap_b)
            _, _, ob = compare_arm(f'{mode_b:10s} sort={sort_b:7s} cap={min(cap_b, len(eb)):2d}/{len(eb):2d}', pb, rr_v18b, r1_v18b, show_fold0=True)
            if ob['ALL_396']['delta'] > BEST_B_SCORE and ob['timsNP']['delta'] >= 0:
                BEST_B_SCORE = ob['ALL_396']['delta']
                BEST_B_PREDS = pb
                BEST_B_NAME = f'{mode_b}_{sort_b}_cap{min(cap_b, len(eb))}'
    # Also sweep stricter min_agreed & max_chal_rank <= 5 for 6unanim & 7unanim
    if mode_b in ('b_6unanim', 'b_7unanim'):
        for m_ag, m_rk in [(0.2, 25), (0.4, 25), (0.6, 25), (0.0, 5), (0.3, 5), (0.6, 5)]:
            eb = compute_c2_arm(pred_v18b, 'b', mode_b, min_agreed=m_ag, max_chal_rank=m_rk, sort_by='default')
            if eb:
                pb = apply_swaps(pred_v18b, eb, 15)
                compare_arm(f'{mode_b:10s} dz>={m_ag:.1f} r<={m_rk:2d} n={len(eb):2d}', pb, rr_v18b, r1_v18b, show_fold0=True)

# Molecule-by-molecule dumps for exact inspection (especially any Fold0 losses!)
dump_flips("Arm 'b' b_sanpier (4-neural + fused>0)", pred_v18b, compute_c2_arm(pred_v18b, 'b', 'b_sanpier'), max_show=20)
dump_flips("Arm 'b' b_6unanim (6/6 ICE+GL+V10+V9+CP+V11)", pred_v18b, compute_c2_arm(pred_v18b, 'b', 'b_6unanim'), max_show=20)
dump_flips("Arm 'b' b_7unanim (7/7 + 2-Fold DreaMS!)", pred_v18b, compute_c2_arm(pred_v18b, 'b', 'b_7unanim'), max_show=20)

# 1C. Additive Check: CrossFM_Cos_R2-25 stacked ON TOP of V18-B + Best Arm 'b'!
print(f'\n[1C] ADDITIVE CHECK: CrossFM_Cos_R2-25 (KEEP1 locked) ON TOP OF V18-B & ({BEST_B_NAME}):')
for cf_lam in (0.20, 0.30, 0.40):
    pr_cf_base = run_keep1_rerank(
        [ICE_OUT, GL_OUT, V10_OUT, V9_OUT, CP_OUT, V11_OUT], [cf_lam * w for w in (0.25, 0.25, 0.22, 0.10, 0.10, 0.08)],
        [DM2_COS, V10_OUT, V9_OUT, CP_OUT, V11_OUT],         [cf_lam * w for w in (0.28, 0.34, 0.15, 0.13, 0.10)],
        cross_fm=True,
    )
    # Also test CrossFM with DreaMS ONLY on NEG vs POS+NEG (remember POS DreaMS hurt same-FM; check CrossFM!)
    pr_cf_v18b = apply_swaps(pr_cf_base, compute_c2_arm(pr_cf_base, 'a', 'a_5v'), 15)
    compare_arm(f'CrossFM_noPosDM_lam={cf_lam:.2f} + ArmA5 (vs V18-B)', pr_cf_v18b, rr_v18b, r1_v18b, show_fold0=True)
    pr_cf_dmpos = run_keep1_rerank(
        [ICE_OUT, GL_OUT, DM2_COS, V10_OUT, V9_OUT, CP_OUT, V11_OUT], [cf_lam * w for w in (0.20, 0.20, 0.20, 0.17, 0.08, 0.08, 0.07)],
        [DM2_COS, V10_OUT, V9_OUT, CP_OUT, V11_OUT],                  [cf_lam * w for w in (0.28, 0.34, 0.15, 0.13, 0.10)],
        cross_fm=True,
    )
    pr_cf_dmpos_v18b = apply_swaps(pr_cf_dmpos, compute_c2_arm(pr_cf_dmpos, 'a', 'a_5v'), 15)
    compare_arm(f'CrossFM_wPosDM_lam={cf_lam:.2f}  + ArmA5 (vs V18-B)', pr_cf_dmpos_v18b, rr_v18b, r1_v18b, show_fold0=True)

# ==============================================================================
# CHECK 2: 477k COCONUT 2.0 WEAK-ONLY "OUTSIDE CHECK"
# ==============================================================================
print('\n================================================================================')
print('CHECK 2: 477k COCONUT 2.0 WEAK-ONLY "OUTSIDE CHECK" (coltondowning CC0)')
print('================================================================================')

COCO_DIR = dl_ds('coltondowning/natural-product-structure-library-full', 'coconut477k')
coco_struct = pd.read_parquet(COCO_DIR / 'structures.parquet')
coco_mass = pd.read_parquet(COCO_DIR / 'mass_index.parquet')
coco_morg = np.load(COCO_DIR / 'morgan_2048_r2.npy', mmap_mode='r')
coco_macc = np.load(COCO_DIR / 'maccs_166.npy', mmap_mode='r')
print(f'[COCONUT] structures={coco_struct.shape} cols={list(coco_struct.columns)}', flush=True)
print(f'[COCONUT] mass_index={coco_mass.shape} cols={list(coco_mass.columns)} | morgan={coco_morg.shape} {coco_morg.dtype} | maccs={coco_macc.shape} {coco_macc.dtype}', flush=True)

# Auto-detect exact column names in structures.parquet & mass_index.parquet
def _pick_col(df, cands):
    for c in cands:
        if c in df.columns:
            return c
    for c in df.columns:
        cl = c.lower()
        if any(k in cl for k in cands):
            return c
    return None

col_smi = _pick_col(coco_struct, ['smiles', 'canonical_smiles', 'smi'])
col_ik  = _pick_col(coco_struct, ['inchikey14', 'inchikey_14', 'ik14', 'inchikey', 'connectivity'])
col_mw  = _pick_col(coco_struct, ['exact_mass', 'monoisotopic_mass', 'exact_mol_wt', 'mass', 'mw'])
assert col_smi is not None, f'Could not find SMILES column in {list(coco_struct.columns)}'
print(f'[COCONUT] Detected cols: smiles={col_smi} | ik={col_ik} | mass={col_mw}', flush=True)

# Exact sorted monoisotopic mass array for instant O(log N) +-ppm lookup
if col_mw is not None:
    COCO_MASSES = coco_struct[col_mw].to_numpy(dtype=np.float64)
else:
    mc = _pick_col(coco_mass, ['exact_mass', 'monoisotopic_mass', 'mass', 'mw'])
    ic = _pick_col(coco_mass, ['row_idx', 'struct_idx', 'idx', 'index', 'id'])
    assert mc is not None, f'No mass column in structures ({list(coco_struct.columns)}) or mass_index ({list(coco_mass.columns)})'
    if len(coco_mass) == len(coco_struct) and (ic is None or np.array_equal(coco_mass[ic].to_numpy(), np.arange(len(coco_struct)))):
        COCO_MASSES = coco_mass[mc].to_numpy(dtype=np.float64)
    elif ic is not None:
        COCO_MASSES = np.full(len(coco_struct), np.nan, dtype=np.float64)
        COCO_MASSES[coco_mass[ic].to_numpy(dtype=np.int64)] = coco_mass[mc].to_numpy(dtype=np.float64)
    else:
        raise RuntimeError(f'Cannot align mass_index ({list(coco_mass.columns)}) to structures')

COCO_SMIS = coco_struct[col_smi].astype(str).to_numpy()
COCO_IK14 = coco_struct[col_ik].astype(str).str[:14].to_numpy() if col_ik else None
COCO_ORDER = np.argsort(COCO_MASSES)
COCO_MASS_SORTED = COCO_MASSES[COCO_ORDER]

# Exact neutral mass derivation from observed (precursor_mz, adduct) in val_test.parquet
ADDUCT_DELTA = {
    '[M+H]+':       (-1.007276, 1.0),
    '[M-H]-':       (+1.007276, 1.0),
    '[M+Na]+':      (-22.989218, 1.0),
    '[M+NH4]+':     (-18.033823, 1.0),
    '[M+K]+':       (-38.963158, 1.0),
    '[M+H-H2O]+':   (+17.003289, 1.0),
    '[M-H2O+H]+':   (+17.003289, 1.0),
    '[M-2H2O+H]+':  (+35.013854, 1.0),
    '[M+H-2H2O]+':  (+35.013854, 1.0),
    '[M+CH2O2-H]-': (-44.998201, 1.0),
    '[M+FA-H]-':    (-44.998201, 1.0),
    '[M+HCOO]-':    (-44.998201, 1.0),
    '[M+Cl]-':      (-34.969402, 1.0),
    '[M-H2O-H]-':   (+19.017841, 1.0),
    '[M-H-H2O]-':   (+19.017841, 1.0),
    '[M+CH3COO]-':  (-59.013851, 1.0),
    '[2M+H]+':      (-1.007276, 2.0),
    '[2M-H]-':      (+1.007276, 2.0),
    '[2M+Na]+':     (-22.989218, 2.0),
    '[M+2H]2+':     (-1.007276, 0.5),
    '[M]+':         (+0.000549, 1.0),
    '[M]-':         (-0.000549, 1.0),
}

def infer_neutral_mass(mid: str):
    g = VAL_TEST_DF[VAL_TEST_DF['molecule_id'].astype(str) == mid]
    ms = []
    for r in g.itertuples(index=False):
        ad = str(getattr(r, 'adduct', '') or '').strip().replace(' ', '')
        pmz = float(r.precursor_mz)
        if ad in ADDUCT_DELTA and math.isfinite(pmz) and pmz > 30.0:
            shift, div = ADDUCT_DELTA[ad]
            ms.append((pmz + shift) / div)
    return float(np.median(ms)) if ms else None

MID_NEUTRAL_M = {m: infer_neutral_mass(m) for m in ALL_MIDS}
MISSING_T25_MIDS = [m for m in ALL_MIDS if true_rank(BASE_TOP25[m], m) == 0]
print(f'[VAL396] Missing from V66AG Top-25: {len(MISSING_T25_MIDS)} mols '
      f'(timsNP={sum(VAL_TRUTH[m]["bench"]=="timsNP" for m in MISSING_T25_MIDS)}, '
      f'Fold0={sum(VAL_TRUTH[m]["bench"]!="timsNP" for m in MISSING_T25_MIDS)})', flush=True)

def query_coconut_ppm(neutral_m: float, ppm: float = 5.0):
    if neutral_m is None or neutral_m <= 30.0:
        return np.empty(0, dtype=np.int64)
    tol = max(0.002, neutral_m * ppm * 1e-6)
    lo = int(np.searchsorted(COCO_MASS_SORTED, neutral_m - tol, side='left'))
    hi = int(np.searchsorted(COCO_MASS_SORTED, neutral_m + tol, side='right'))
    return COCO_ORDER[lo:hi]

# 2A. Coverage Audit!
if COCO_IK14 is not None:
    coco_ik_set = set(COCO_IK14)
    for label, mids in [('ALL_396', ALL_MIDS), ('timsNP_246', SLICES['timsNP']),
                        ('Fold0_150', SLICES['Fold0']), ('MISSING_Top25', MISSING_T25_MIDS)]:
        in_db = sum(1 for m in mids if bool(TRUTH_KEYS[m] & coco_ik_set))
        in_5ppm = 0
        in_10ppm = 0
        n_cands_5 = []
        for m in mids:
            ix5 = query_coconut_ppm(MID_NEUTRAL_M[m], 5.0)
            ix10 = query_coconut_ppm(MID_NEUTRAL_M[m], 10.0)
            n_cands_5.append(len(ix5))
            if len(ix5) > 0 and bool(TRUTH_KEYS[m] & set(COCO_IK14[ix5])):
                in_5ppm += 1
            if len(ix10) > 0 and bool(TRUTH_KEYS[m] & set(COCO_IK14[ix10])):
                in_10ppm += 1
        print(f'  [COV] {label:14s} (n={len(mids):3d}): in_477k={in_db:3d} ({100*in_db/max(len(mids),1):5.1f}%) | '
              f'in_5ppm={in_5ppm:3d} ({100*in_5ppm/max(len(mids),1):5.1f}%) | '
              f'in_10ppm={in_10ppm:3d} ({100*in_10ppm/max(len(mids),1):5.1f}%) | med_cands@5ppm={int(np.median(n_cands_5))}', flush=True)

# 2B. Fast Head-1 Pre-filter + Exact 2-Fold DreaMS 512-d Cosine Outside Check!
# Auto-detect packed vs unpacked AND bitorder ('big' vs 'little') by verifying bit-for-bit against dreams_infer!
def _unpack_slice(arr, idxs, expected_bits, bitorder='big', drop_first=False):
    sub = np.asarray(arr[idxs])
    if sub.shape[1] == expected_bits:
        return sub.astype(np.float32)
    if sub.shape[1] == expected_bits + 1:
        return (sub[:, 1:] if drop_first else sub[:, :expected_bits]).astype(np.float32)
    u = np.unpackbits(sub.astype(np.uint8), axis=1, bitorder=bitorder)
    if drop_first and u.shape[1] >= expected_bits + 1:
        return u[:, 1:1+expected_bits].astype(np.float32)
    if u.shape[1] >= expected_bits:
        return u[:, :expected_bits].astype(np.float32)
    raise RuntimeError(f'Unexpected FP array shape {sub.shape} for {expected_bits} bits')

def _detect_fp_mode(arr, expected_bits, sl_start, sl_end, name):
    best_cfg, best_acc = ('big', False), -1.0
    for bo in ('big', 'little'):
        for df in (False, True):
            accs = []
            for ti in range(min(10, len(COCO_SMIS))):
                rf = dm.featurize_molecule_fp_desc(str(COCO_SMIS[ti]))
                if rf is None:
                    continue
                fp4096 = dm.unpack_fp_batch(rf[0][None, :])[0]
                try:
                    cand_bits = _unpack_slice(arr, np.array([ti]), expected_bits, bitorder=bo, drop_first=df)[0]
                    accs.append(float(np.mean(fp4096[sl_start:sl_end] == cand_bits)))
                except Exception:
                    pass
            acc = float(np.mean(accs)) if accs else 0.0
            if acc > best_acc:
                best_acc = acc; best_cfg = (bo, df)
    print(f'  [BIT ALIGN] {name:10s}: best_match={100*best_acc:.2f}% (bitorder={best_cfg[0]}, drop_first={best_cfg[1]})', flush=True)
    return best_cfg, best_acc

MORG_CFG, MORG_ACC = _detect_fp_mode(coco_morg, 2048, 0, 2048, 'Morgan2048')
MACC_CFG, MACC_ACC = _detect_fp_mode(coco_macc, 166, 3930, 4096, 'MACCS166')
USE_MORG_PREF = (MORG_ACC > 0.98)
USE_MACC_PREF = (MACC_ACC > 0.98)

# Load 2-Fold DreaMS mol_towers for Stage-2 512-d Cosine scoring of COCONUT Top-K candidates!
t_co = time.time()
mod_f0, _ = dm.load_dreams_checkpoint(DM_F0_P, device=DEVICE)
mod_f1, _ = dm.load_dreams_checkpoint(DM_F1_P, device=DEVICE)

# For all 246 timsNP + all 13 missing-from-Top25 mols (union), run Stage-1 Head-1 prefilter -> Stage-2 2-Fold DreaMS Cosine!
EVAL_COCO_MIDS = sorted(set(SLICES['timsNP']) | set(MISSING_T25_MIDS))
COCO_TOP_RES = {}      # mid -> list of (smi, ik14, cos2f, head1_sc)
stage1_hits_80 = 0
stage1_eligible = 0

prior_2214 = torch.cat([FP_PRIOR_AVG[:2048], FP_PRIOR_AVG[3930:4096]], dim=0).clamp(1e-4, 1.0 - 1e-4).numpy()
cand_pool_smis = set()
PREFILT_BY_MID = {}

for m in EVAL_COCO_MIDS:
    ix = query_coconut_ppm(MID_NEUTRAL_M[m], 5.0)
    if len(ix) == 0:
        ix = query_coconut_ppm(MID_NEUTRAL_M[m], 10.0)
    if len(ix) == 0 or m not in SPEC_FP_AVG:
        PREFILT_BY_MID[m] = []
        continue
    # Deduplicate by InChIKey14 first if available (keeps first representative per connectivity)
    if COCO_IK14 is not None and len(ix) > 1:
        _, u_pos = np.unique(COCO_IK14[ix], return_index=True)
        ix = ix[np.sort(u_pos)]
    has_true_in_pool = (COCO_IK14 is not None) and bool(TRUTH_KEYS[m] & set(COCO_IK14[ix]))
    if has_true_in_pool:
        stage1_eligible += 1

    # Stage 1: Instant Head-1 LogOdds + Soft-Tanimoto prefilter!
    qfp = SPEC_FP_AVG[m].numpy()
    p_m = np.clip(qfp[:2048], 1e-5, 1.0 - 1e-5)
    p_a = np.clip(qfp[3930:4096], 1e-5, 1.0 - 1e-5)
    p_cat = np.concatenate([p_m, p_a], axis=0)
    w_pos = np.log(p_cat / prior_2214)
    w_neg = np.log((1.0 - p_cat) / (1.0 - prior_2214))
    dw = (w_pos - w_neg).astype(np.float32)

    Xm = _unpack_slice(coco_morg, ix, 2048, bitorder=MORG_CFG[0], drop_first=MORG_CFG[1]) if USE_MORG_PREF else np.zeros((len(ix), 2048), dtype=np.float32)
    Xa = _unpack_slice(coco_macc, ix, 166,  bitorder=MACC_CFG[0], drop_first=MACC_CFG[1]) if USE_MACC_PREF else np.zeros((len(ix), 166), dtype=np.float32)
    Xcat = np.concatenate([Xm, Xa], axis=1)
    # Vectorized LogOdds + Soft Tanimoto
    lo = (Xcat @ dw) + float(w_neg.sum())
    inter = Xcat @ p_cat.astype(np.float32)
    tani = inter / np.maximum(Xcat.sum(axis=1) + float(p_cat.sum()) - inter, 1e-6)
    def _zn(v):
        sd = float(np.std(v))
        return (v - float(np.mean(v))) / sd if sd > 1e-8 else np.zeros_like(v)
    h1_sc = 0.65 * _zn(lo) + 0.35 * _zn(tani) if len(ix) >= 2 else lo

    top_k_idx = np.argsort(-h1_sc)[:80]
    sel = [(int(ix[j]), str(COCO_SMIS[ix[j]]), (str(COCO_IK14[ix[j]]) if COCO_IK14 is not None else ''), float(h1_sc[j])) for j in top_k_idx]
    PREFILT_BY_MID[m] = sel
    if has_true_in_pool and any(t[2] in TRUTH_KEYS[m] for t in sel):
        stage1_hits_80 += 1
    for _, smi, _, _ in sel:
        cand_pool_smis.add(smi)

print(f'[COCONUT Stage-1 Head1 Pre-filter] Top-80 recall on eligible pools: {stage1_hits_80}/{stage1_eligible} '
      f'({100*stage1_hits_80/max(stage1_eligible,1):.1f}%) | Unique Stage-2 SMILES={len(cand_pool_smis):,}', flush=True)

# Stage 2: Featurize unique pre-filtered COCONUT SMILES & score with 2-Fold DreaMS mol_tower!
c_smis_all = sorted(cand_pool_smis)
c_fp_l, c_ds_l, c_ok = [], [], []
for s in c_smis_all:
    rf = dm.featurize_molecule_fp_desc(s)
    if rf is not None:
        c_ok.append(s); c_fp_l.append(rf[0]); c_ds_l.append(rf[1])
c_idx = {s: i for i, s in enumerate(c_ok)}
if c_ok:
    c_fp_arr = np.stack(c_fp_l, axis=0)
    c_ds_arr = np.stack(c_ds_l, axis=0)
    em0_l, em1_l = [], []
    with torch.no_grad():
        for i0 in range(0, len(c_ok), 1024):
            fb = torch.from_numpy(dm.unpack_fp_batch(c_fp_arr[i0:i0+1024])).to(DEVICE)
            db = torch.from_numpy(c_ds_arr[i0:i0+1024]).to(DEVICE)
            with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda'), dtype=AMP_DTYPE):
                em0_l.append(mod_f0.encode_molecule(fb, db).float().cpu())
                em1_l.append(mod_f1.encode_molecule(fb, db).float().cpu())
    C_EM0 = torch.cat(em0_l, dim=0)
    C_EM1 = torch.cat(em1_l, dim=0)
else:
    C_EM0 = C_EM1 = torch.zeros((0, 512))
del mod_f0, mod_f1
if torch.cuda.is_available(): torch.cuda.empty_cache()

# Rank COCONUT candidates per molecule by 2-Fold DreaMS Pure Cosine!
for m in EVAL_COCO_MIDS:
    sel = PREFILT_BY_MID.get(m, [])
    if not sel or m not in SPEC_EMB_F0:
        COCO_TOP_RES[m] = []
        continue
    q0, q1 = SPEC_EMB_F0[m], SPEC_EMB_F1[m]
    scored = []
    for _, smi, ik, h1s in sel:
        if smi in c_idx:
            ci = c_idx[smi]
            c2 = 0.5 * (float(C_EM0[ci] @ q0) + float(C_EM1[ci] @ q1))
            scored.append((c2, h1s, smi, ik))
    scored.sort(key=lambda t: (-t[0], -t[1]))
    COCO_TOP_RES[m] = scored

print(f'[COCONUT Stage-2 2-Fold DreaMS] Scored all {len(EVAL_COCO_MIDS)} pools in {time.time()-t_co:.1f}s!', flush=True)

# Report Outside-Check Blind Rescue Recall@K (1, 3, 5, 7, 10, 20)
for label, mids in [('ALL_timsNP_246 (Blind Outside Check)', SLICES['timsNP']),
                    ('MISSING_from_Top25_13 (Real Rescues!)', MISSING_T25_MIDS)]:
    r_hits = {k: 0 for k in (1, 3, 5, 7, 10, 20)}
    mrr_out = 0.0
    n_elig = 0
    for m in mids:
        sc = COCO_TOP_RES.get(m, [])
        if any(t[3] in TRUTH_KEYS[m] for t in sc):
            n_elig += 1
        rk = 0
        for i, (_, _, smi, ik) in enumerate(sc, 1):
            if ik in TRUTH_KEYS[m] or metric_key_and_fm(smi)[0] in TRUTH_KEYS[m]:
                rk = i; break
        if rk > 0:
            mrr_out += 1.0 / rk
            for k in r_hits:
                if rk <= k: r_hits[k] += 1
    n = max(len(mids), 1)
    print(f'  [OUTSIDE CHECK] {label}: in_Top80={n_elig}/{len(mids)} | MRR={mrr_out/n:.4f} | '
          + ' '.join(f'R@{k}={r_hits[k]}/{len(mids)}({100*r_hits[k]/n:.1f}%)' for k in (1, 3, 5, 7, 10)), flush=True)

# Print exact details of the 13 missing-from-Top25 molecules!
print('\n  [MISSING-FROM-TOP25 RESCUE DETAILS (13 mols)]')
for m in MISSING_T25_MIDS:
    sc = COCO_TOP_RES.get(m, [])
    rk = next((i for i, (_, _, smi, ik) in enumerate(sc, 1) if ik in TRUTH_KEYS[m] or metric_key_and_fm(smi)[0] in TRUTH_KEYS[m]), 0)
    top_c = sc[0][0] if sc else math.nan
    r1_dm = DM2_COS.get(m, {}).get(pred_v18b[m][0], math.nan) if pred_v18b[m] else math.nan
    true_c = sc[rk-1][0] if rk > 0 else math.nan
    print(f'    {m:13s} ({VAL_TRUTH[m]["bench"]:6s}, pos={int(VAL_TRUTH[m]["has_pos"])}) | '
          f'COCO_rk={rk:2d} | true_cos={true_c:+.3f} | coco_top1={top_c:+.3f} vs V66_R1={r1_dm:+.3f} (diff={top_c-r1_dm:+.3f})', flush=True)

# Test End-to-End Confidence-Gated COCONUT Injection into V18-B (NO oracle weak knowledge — pure DreaMS cos margin!)
print('\n  [END-TO-END CONFIDENCE-GATED COCONUT INJECTION INTO V18-B (0 ORACLE KNOWLEDGE!)]')
for ins_pos, max_k, cos_margin, max_r1_cos in [
    (4, 5, 0.08, 0.55), (4, 5, 0.12, 0.50), (4, 7, 0.10, 0.55),
    (6, 5, 0.05, 0.60), (6, 7, 0.08, 0.60), (10, 7, 0.05, 0.65),
    (4, 5, 0.05, 0.45), (15, 5, 0.03, 0.70),
]:
    pr_co = {}
    n_trig = 0
    n_ins_tot = 0
    for m in ALL_MIDS:
        L = list(pred_v18b[m])[:25]
        sc = COCO_TOP_RES.get(m, [])
        dmd = DM2_COS.get(m, {})
        if sc and dmd and len(L) >= ins_pos:
            top5_dm = [dmd[s] for s in L[:5] if s in dmd]
            r1_dm = dmd.get(L[0], max(top5_dm) if top5_dm else 1.0)
            max_t5 = max(top5_dm) if top5_dm else 1.0
            if r1_dm <= max_r1_cos:
                exist_iks = {metric_key_and_fm(s)[0] for s in L}
                picked = []
                for c2, _, smi, ik in sc:
                    k_c = ik or metric_key_and_fm(smi)[0]
                    if k_c and k_c not in exist_iks and c2 >= max_t5 + cos_margin:
                        picked.append(smi); exist_iks.add(k_c)
                        if len(picked) >= max_k: break
                if picked:
                    L = (L[:ins_pos - 1] + picked + L[ins_pos - 1:])[:25]
                    n_trig += 1; n_ins_tot += len(picked)
        pr_co[m] = L
    compare_arm(f'COCO_Gate(p={ins_pos:2d},k={max_k},dm>={cos_margin:.2f},r1<={max_r1_cos:.2f}) m={n_trig:2d}', pr_co, rr_v18b, r1_v18b)

# ==============================================================================
# CHECK 3: IN-TEST SPECTRAL NETWORKING PROTOTYPE (HOST-APPROVED 752297!)
# ==============================================================================
print('\n================================================================================')
print('CHECK 3: IN-TEST SPECTRAL NETWORKING PROTOTYPE (DreaMS 512-d + Mass Shifts)')
print('================================================================================')

# 3A. Compute 396x396 DreaMS 2-Fold Spectral Cosine Matrix & Exact Biochemical Mass Shifts!
net_mids = [m for m in ALL_MIDS if m in SPEC_EMB_AVG]
E_mat = torch.stack([SPEC_EMB_AVG[m] for m in net_mids], dim=0)  # (N, 512) unit-norm
COS_MAT = (E_mat @ E_mat.T).numpy()
np.fill_diagonal(COS_MAT, -1.0)
M_VEC = np.array([MID_NEUTRAL_M[m] if MID_NEUTRAL_M[m] is not None else -1e6 for m in net_mids], dtype=np.float64)

BIO_SHIFTS = [
    ('Isomer',      0.0000), ('H2',          2.0157), ('CH2',        14.0157),
    ('O',          15.9949), ('CH4',        16.0313), ('H2O',        18.0106),
    ('CO',         27.9949), ('C2H4',       28.0313), ('CH2O',       30.0106),
    ('Acetyl',     42.0106), ('C2H4O',      44.0262), ('CO2',        43.9898),
    ('Pentose',   132.0423), ('Deoxyhex',  146.0579), ('Hexose',    162.0528),
    ('Glucuron',  176.0321), ('Caffeoyl',  162.0317), ('Galloyl',   152.0110),
]

def match_bio_shift(dm_abs: float, tol_da: float = 0.015):
    for name, val in BIO_SHIFTS:
        if abs(dm_abs - val) <= tol_da:
            return name
    return None

# Precompute RDKit Morgan2048 bit vectors for ground truth + Top-25 candidates for fast Tanimoto!
try:
    from rdkit.Chem import rdFingerprintGenerator
    _MORG_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
except Exception:
    _MORG_GEN = None

_MORG_BV_CACHE = {}
def get_morg_bv(smi: str):
    if smi in _MORG_BV_CACHE:
        return _MORG_BV_CACHE[smi]
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        bv = None
    elif _MORG_GEN is not None:
        bv = _MORG_GEN.GetFingerprint(m)
    else:
        bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
    _MORG_BV_CACHE[smi] = bv
    return bv

truth_bvs = [get_morg_bv(TRUTH_SMIS[m]) for m in net_mids]
# Measure TRUE chemical analog Tanimoto for high DreaMS spectral cosine pairs!
for tau in (0.65, 0.70, 0.75, 0.80, 0.85):
    tanis_all, tanis_bio, n_same_ik = [], [], 0
    n_pairs = 0
    for i in range(len(net_mids)):
        for j in range(i + 1, len(net_mids)):
            if COS_MAT[i, j] >= tau:
                n_pairs += 1
                bvi, bvj = truth_bvs[i], truth_bvs[j]
                if bvi is not None and bvj is not None:
                    t = float(DataStructs.TanimotoSimilarity(bvi, bvj))
                    tanis_all.append(t)
                    if bool(TRUTH_KEYS[net_mids[i]] & TRUTH_KEYS[net_mids[j]]):
                        n_same_ik += 1
                    if M_VEC[i] > 0 and M_VEC[j] > 0 and match_bio_shift(abs(M_VEC[i] - M_VEC[j])) is not None:
                        tanis_bio.append(t)
    print(f'  [ANALOG PROOF] cos>={tau:.2f}: pairs={n_pairs:4d} (same_mol={n_same_ik:2d}) | '
          f'mean_true_Tani={np.mean(tanis_all) if tanis_all else 0:.3f} (med={np.median(tanis_all) if tanis_all else 0:.3f}) | '
          f'bioShift_pairs={len(tanis_bio):3d} mean_Tani={np.mean(tanis_bio) if tanis_bio else 0:.3f}', flush=True)

# 3B. Candidate Reranking via In-Test Spectral Network Propagation (ZERO Ground Truth Used!)
# For each molecule i, neighbors j with COS_MAT[i, j] >= tau contribute Tanimoto(cand_c, R1_j) weighted by cos(i,j) * conf(j)!
# Confidence of neighbor j = DreaMS 2-Fold cosine of j's Rank-1 candidate (purely unsupervised!).
mid_to_ni = {m: i for i, m in enumerate(net_mids)}
r1_bv = {m: get_morg_bv(pred_v18b[m][0]) if pred_v18b[m] else None for m in net_mids}
r1_conf = {m: max(0.0, float(DM2_COS.get(m, {}).get(pred_v18b[m][0], 0.0))) for m in net_mids}

print('\n  [IN-TEST SPECTRAL NETWORKING RERANKING (UNSUPERVISED, vs V18-B ANCHOR)]')
for tau, bio_only, lam_net, allow_r1 in [
    (0.70, False, 0.15, False), (0.70, False, 0.25, False),
    (0.75, False, 0.20, False), (0.75, False, 0.35, False),
    (0.70, True,  0.25, False), (0.65, True,  0.30, False),
    (0.75, False, 0.30, True),  (0.70, True,  0.30, True),
    (0.80, False, 0.40, True),
]:
    pr_net = {}
    n_conn = 0
    for m in ALL_MIDS:
        L = list(pred_v18b[m])
        if m not in mid_to_ni or len(L) < 3:
            pr_net[m] = L; continue
        i = mid_to_ni[m]
        nbrs = []
        for j, mj in enumerate(net_mids):
            if j == i or COS_MAT[i, j] < tau:
                continue
            if bio_only and (M_VEC[i] <= 0 or M_VEC[j] <= 0 or match_bio_shift(abs(M_VEC[i] - M_VEC[j])) is None):
                continue
            if r1_bv[mj] is not None and r1_conf[mj] >= 0.35:
                nbrs.append((mj, float(COS_MAT[i, j]) * r1_conf[mj]))
        if not nbrs:
            pr_net[m] = L; continue
        nbrs.sort(key=lambda x: -x[1])
        nbrs = nbrs[:5]
        n_conn += 1
        net_sc = {}
        w_tot = sum(w for _, w in nbrs)
        for s in L:
            bvc = get_morg_bv(s)
            if bvc is None:
                continue
            net_sc[s] = sum(w * float(DataStructs.TanimotoSimilarity(bvc, r1_bv[mj])) for mj, w in nbrs) / w_tot
        fms = [metric_key_and_fm(s)[1] for s in L]
        if allow_r1:
            ord_a = gl_fuse.rerank_multi(L, None, [1.0 / (k + 1) for k in range(len(L))], fms, [net_sc], [lam_net], top_n=len(L), min_covered=2)
            pr_net[m] = [L[k] for k in ord_a]
        else:
            rest = L[1:]
            ord_r = gl_fuse.rerank_multi(rest, None, [1.0 / (k + 2) for k in range(len(rest))], fms[1:], [net_sc], [lam_net], top_n=len(rest), min_covered=2)
            pr_net[m] = [L[0]] + [rest[k] for k in ord_r]
    compare_arm(f'SpecNet(t={tau:.2f},bio={int(bio_only)},l={lam_net:.2f},r1={int(allow_r1)}) c={n_conn:3d}', pr_net, rr_v18b, r1_v18b)

print(f'\n[ALL 3 PHASE-2 CHECKS COMPLETE in {time.time()-T_START:.1f}s!]', flush=True)
