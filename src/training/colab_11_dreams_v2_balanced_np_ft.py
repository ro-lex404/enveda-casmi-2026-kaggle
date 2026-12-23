# ==============================================================================
# CASMI 2026 — DreaMS v2 BALANCED NP FINE-TUNE (4 Epochs from Ep 8, ~2h on L4!)
#
# Surgical fix for colab_10's 87% synthetic enveda-180 oversampling bias:
#   - Reuses ALREADY-CACHED 1.67 GB 2D-graph corpus pack (5s load, zero scan!)
#   - Reuses ALREADY-SAVED Ep 8 checkpoint (g_gate=0.720, 2D GINE active!)
#   - Rebalances SPEC_WT in RAM: ~35% Enveda-180 timsTOF / ~65% NP+GNPS+MassBank
#     + 2.0x NEG mode!
#   - Evaluates live cv_1000 + val396 + live DreaMS v1 + v2 blend every epoch!
#   - Auto-exports to private Kaggle dataset `rohanalexbimal/casmi26-dreams-v2`.
# ==============================================================================
from __future__ import annotations

import copy
import importlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

T0 = time.time()
SEED = int(os.environ.get('DREAMS_FT_SEED', '20261211'))
EPOCHS = int(os.environ.get('DREAMS_FT_EP', '4'))
SAMPLES_PER_EPOCH = int(os.environ.get('DREAMS_EPOCH_SPECS', '480000'))
PUSH_KAGGLE_DS = os.environ.get('PUSH_KAGGLE_DS', '1') == '1'
FT_MODE = os.environ.get('DREAMS_FT_MODE', 'cv_zeroleak').strip().lower()  # 'cv_zeroleak' | 'full_refit'
FT_INIT = os.environ.get('DREAMS_FT_INIT', 'best_dreams_v2_cv_zeroleak_s20261209.pt').strip()


def main():
    if not Path('/content/drive/MyDrive').is_dir():
        from google.colab import drive
        drive.mount('/content/drive', force_remount=False)

    DRIVE_A = Path('/content/drive/MyDrive/casmi26_modelA')
    DRIVE_V = Path('/content/drive/MyDrive/casmi26_offline_val')
    DRIVE_V2 = Path('/content/drive/MyDrive/casmi26_dreams_v2')
    LOCAL = Path('/content/dreams_v2_work')
    LOCAL.mkdir(parents=True, exist_ok=True)

    k_src = DRIVE_A / 'kaggle.json'
    assert k_src.is_file(), f'Missing {k_src}'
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
    from torch.utils.data import Dataset, DataLoader
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors as rdmd
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog('rdApp.*')
    warnings.filterwarnings('ignore')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert torch.cuda.is_available(), 'CUDA GPU required!'
    DEVICE = torch.device('cuda')
    GPU_NAME = torch.cuda.get_device_name(0)
    GPU_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    USE_BF16 = torch.cuda.is_bf16_supported()
    AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16

    if GPU_GB >= 35.0:
        MICRO_BATCH, GRAD_ACCUM = 160, 2
    elif GPU_GB >= 20.0:
        MICRO_BATCH, GRAD_ACCUM = 96, 3
    else:
        MICRO_BATCH, GRAD_ACCUM = 48, 6

    print('=' * 80)
    print(f'[SETUP] DreaMS v2 BALANCED NP FT | Ep={EPOCHS} | Seed={SEED} | GPU={GPU_NAME} ({GPU_GB:.1f}GB) | BS={MICRO_BATCH}x{GRAD_ACCUM}')
    print('=' * 80, flush=True)

    # Import self-contained dreams_v2_infer.py from Drive
    INFER_PY = DRIVE_V2 / 'export' / 'dreams_v2_infer.py'
    assert INFER_PY.is_file(), f'Missing {INFER_PY}'
    if str(INFER_PY.parent) not in sys.path:
        sys.path.insert(0, str(INFER_PY.parent))
    import dreams_v2_infer as dm
    importlib.reload(dm)

    # Load cached 1.67 GB corpus pack (5s load!)
    PACK_CACHE = DRIVE_V2 / 'cache' / f'dreams_v2_pack_{FT_MODE}_v1.pt'
    LOCAL_PACK = LOCAL / PACK_CACHE.name
    assert PACK_CACHE.is_file(), f'Missing cached pack: {PACK_CACHE}'
    if not LOCAL_PACK.is_file():
        t_cp = time.time()
        shutil.copy2(PACK_CACHE, LOCAL_PACK)
        print(f'[COPIED PACK in {time.time()-t_cp:.1f}s] {LOCAL_PACK}', flush=True)
    PACK = torch.load(str(LOCAL_PACK), map_location='cpu', weights_only=False)

    SPEC_MZ = PACK['spec_mz']; SPEC_IN = PACK['spec_in']; SPEC_OFF = PACK['spec_offsets']
    SPEC_META = PACK['spec_meta']; SPEC_MOL = PACK['spec_mol_idx']; SPEC_WT = PACK['spec_wt']
    MOL_FP_PACKED = PACK['mol_fp_packed']; MOL_DESC = PACK['mol_desc']
    MOL_HARD = PACK['mol_hard_decoys']; FP_PRIOR = PACK['fp_prior']
    GR_NF = PACK['gr_node_f']; GR_NOFF = PACK['gr_node_off']
    GR_ES = PACK['gr_e_src']; GR_ED = PACK['gr_e_dst']; GR_EF = PACK['gr_e_f']; GR_EOFF = PACK['gr_e_off']
    N_SPECS = len(SPEC_MOL); N_MOLS = len(MOL_FP_PACKED)

    # Rebalance weights in RAM: ~35% enveda-180 timsTOF / ~65% NP+GNPS+MassBank + 2x NEG!
    is_env = (SPEC_WT >= 3.5)
    is_neg = (SPEC_META[:, 2] == 0)
    bal_wt = np.where(is_env, 0.35, 1.50).astype(np.float64)
    bal_wt = np.where(is_neg, bal_wt * 2.0, bal_wt)
    SPEC_P = bal_wt / bal_wt.sum()
    pct_env = 100.0 * float(SPEC_P[is_env].sum())
    pct_neg = 100.0 * float(SPEC_P[is_neg].sum())
    print(f'[REBALANCED WEIGHTS] Enveda-180 share: 87.0% -> {pct_env:.1f}% | NP/GNPS/MassBank: {100-pct_env:.1f}% | NEG share: {pct_neg:.1f}%', flush=True)

    # Load benchmarks (cv_1000 + val396 + cached DreaMS v1 val396 scores for live v1+v2 check!)
    VAL_DIR = LOCAL / 'val396_cache'
    if not (VAL_DIR / 'val_truth.json').is_file():
        VAL_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'download',
                        '-d', 'rohanalexbimal/casmi26-offline-val396-cache-v1', '-p', str(VAL_DIR), '--unzip'], check=True)

    cv_q = pd.read_parquet(DRIVE_A / 'cv' / 'cv_1000_queries.parquet')
    cv_p = pd.read_parquet(DRIVE_A / 'cv' / 'cv_1000_isomer_panels.parquet')
    ma_oof = pd.read_parquet(DRIVE_A / 'cv' / 'cv_1000_modelA_oof.parquet')
    ma_map = {(str(m), str(s)): float(v) for m, s, v in zip(ma_oof.molecule_id, ma_oof.smiles, ma_oof.modelA_comb)}
    DM1_VAL = torch.load(str(DRIVE_V / 'dreams_2fold_phase2_v1.pt'), map_location='cpu', weights_only=False)['dm2_cos']

    def build_cv_specs(df_q):
        by_m = {}
        for mid, g in df_q.groupby('molecule_id', sort=False):
            mid = str(mid); sps = []
            for r in g.itertuples(index=False):
                pmz = float(r.precursor_mz)
                if not math.isfinite(pmz) or pmz <= 30.0 or pmz > 2000.0: continue
                ma = np.asarray(r.ms2_mzs, dtype=np.float32).reshape(-1)
                ia = np.asarray(r.ms2_normalized_intensities, dtype=np.float32).reshape(-1)
                nn_ = min(len(ma), len(ia))
                ok = np.isfinite(ma[:nn_]) & np.isfinite(ia[:nn_]) & (ma[:nn_] > 0.0) & (ma[:nn_] <= 2000.0) & (ia[:nn_] > 0.0)
                if int(ok.sum()) < 3: continue
                add = str(getattr(r, 'adduct', '') or '')
                sps.append({
                    'spec': dm.prepare_dreams_spectrum(ma[:nn_][ok], ia[:nn_][ok], pmz),
                    'is_pos': dm.parse_is_pos(getattr(r, 'ionization_mode', None), add),
                    'add_id': dm.parse_adduct_id(add),
                    'ins_id': dm.parse_instr_id(getattr(r, 'instrument_type', '')),
                    'ce': dm.parse_ce_ev(getattr(r, 'collision_energy_ev', None), getattr(r, 'collision_energy_orig', None)),
                })
            if not sps:
                for r in g.itertuples(index=False):
                    add = str(getattr(r, 'adduct', '') or '')
                    sps.append({
                        'spec': dm.prepare_dreams_spectrum(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz)),
                        'is_pos': dm.parse_is_pos(getattr(r, 'ionization_mode', None), add),
                        'add_id': dm.parse_adduct_id(add),
                        'ins_id': dm.parse_instr_id(getattr(r, 'instrument_type', '')),
                        'ce': dm.parse_ce_ev(getattr(r, 'collision_energy_ev', None), getattr(r, 'collision_energy_orig', None)),
                    })
            if sps: by_m[mid] = sps
        return by_m

    CV_SPECS = build_cv_specs(cv_q)
    CV_CANDS = {str(mid): grp['smiles'].astype(str).tolist() for mid, grp in cv_p.groupby('molecule_id', sort=False)}
    VAL_TRUTH = json.loads((VAL_DIR / 'val_truth.json').read_text(encoding='utf-8'))
    E004 = json.loads((VAL_DIR / 'e004_candidate_inputs.json').read_text(encoding='utf-8'))
    VAL_DF = pd.read_parquet(VAL_DIR / 'val_test.parquet')
    VAL_SPECS = build_cv_specs(VAL_DF)
    VAL_MIDS = sorted(VAL_TRUTH.keys())
    VAL_TOP25 = {m: E004['prefusion'].get(m, [])[:25] for m in VAL_MIDS}
    _taut = rdMolStandardize.TautomerEnumerator(); _taut.SetMaxTautomers(64); _taut.SetMaxTransforms(64)
    _kc = {}

    def _ik_fm(s):
        if s in _kc: return _kc[s]
        m = Chem.MolFromSmiles(str(s)) if s else None
        if m is None: _kc[s] = ('', ''); return ('', '')
        fm = rdmd.CalcMolFormula(m)
        try:
            mt = _taut.Canonicalize(m); Chem.RemoveStereochemistry(mt); k = Chem.MolToInchiKey(mt)[:14]
        except Exception:
            Chem.RemoveStereochemistry(m); k = Chem.MolToInchiKey(m)[:14]
        _kc[s] = (k, fm); return (k, fm)

    VAL_TKEY = {m: _ik_fm(VAL_TRUTH[m]['smiles'])[0] for m in VAL_MIDS}
    VAL_TFM = {m: _ik_fm(VAL_TRUTH[m]['smiles'])[1] for m in VAL_MIDS}
    VAL_SLICES = {
        'ALL': VAL_MIDS,
        'timsNP': [m for m in VAL_MIDS if VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_')],
        'Fold0': [m for m in VAL_MIDS if not (VAL_TRUTH[m].get('bench') == 'timsNP' or m.startswith('val_tnp_'))],
        'NEG': [m for m in VAL_MIDS if VAL_TRUTH[m].get('has_neg') and not VAL_TRUTH[m].get('has_pos')],
    }

    bench_smis = sorted({s for cs in CV_CANDS.values() for s in cs} | {s for cs in VAL_TOP25.values() for s in cs})
    BENCH_FP, BENCH_DESC, BENCH_GR, BENCH_OK = [], [], [], []
    for s in bench_smis:
        res = dm.featurize_molecule_all(s)
        if res is not None:
            BENCH_OK.append(s); BENCH_FP.append(res[0]); BENCH_DESC.append(res[1])
            BENCH_GR.append((res[4], res[5], res[6], res[7]))
    BENCH_IDX = {s: i for i, s in enumerate(BENCH_OK)}
    BENCH_FP_ARR = np.stack(BENCH_FP, axis=0); BENCH_DESC_ARR = np.stack(BENCH_DESC, axis=0)

    def _to_dev_graph(gb):
        return {k: (v.to(DEVICE, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in gb.items()}

    def eval_cv1000_panels(score_map):
        rows = []
        for mid, grp in cv_p.groupby('molecule_id', sort=False):
            mid_s = str(mid)
            vals = np.array([score_map.get((mid_s, s), -1e9) for s in grp['smiles'].astype(str)], dtype=np.float64)
            order = np.argsort(-vals, kind='mergesort')
            hits = np.where(grp['is_truth'].to_numpy()[order] == 1)[0]
            rk = int(hits[0]) + 1 if len(hits) else 0
            rows.append((mid_s, str(grp['split_tag'].iloc[0]), 1.0 / rk if (1 <= rk <= 25) else 0.0))
        res = pd.DataFrame(rows, columns=['mid', 'tag', 'mrr'])
        return {t: round(float((res if t == 'ALL' else res[res.tag == t]).mrr.mean()), 4) for t in ('ALL', 'timsNP', 'F0pos', 'F0neg')}

    @torch.no_grad()
    def eval_all(model, tag='Ep'):
        t_ev = time.time(); was_tr = model.training; model.eval()
        fp_prior_t = model.fp_prior.to(DEVICE)
        mol_embs_l = []
        for i0 in range(0, len(BENCH_OK), 1024):
            i1 = min(len(BENCH_OK), i0 + 1024)
            fb = torch.from_numpy(dm.unpack_fp_batch(BENCH_FP_ARR[i0:i1])).to(DEVICE)
            db = torch.from_numpy(BENCH_DESC_ARR[i0:i1]).to(DEVICE)
            gb = _to_dev_graph(dm.collate_flat_graphs(BENCH_GR[i0:i1]))
            with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
                mol_embs_l.append(model.encode_molecule(fb, db, gb).float().cpu())
        bench_embs = torch.cat(mol_embs_l, dim=0)

        def _enc_specs(spec_dict):
            flat, slices = [], {}
            for mid, sps in spec_dict.items():
                s0 = len(flat); flat.extend(sps); slices[mid] = (s0, len(flat))
            fp_l, em_l = [], []
            for i0 in range(0, len(flat), 128):
                ch = flat[i0:i0 + 128]; L = max(len(x['spec']) for x in ch); B = len(ch)
                sp_t = torch.zeros((B, L, 2), dtype=torch.float32)
                for bi, x in enumerate(ch): sp_t[bi, :len(x['spec'])] = torch.from_numpy(x['spec'])
                pol = torch.tensor([x['is_pos'] for x in ch], dtype=torch.long, device=DEVICE)
                add = torch.tensor([x['add_id'] for x in ch], dtype=torch.long, device=DEVICE)
                ins = torch.tensor([x['ins_id'] for x in ch], dtype=torch.long, device=DEVICE)
                ce = torch.tensor([x['ce'] for x in ch], dtype=torch.float32, device=DEVICE)
                with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
                    fl, em = model.encode_spectrum(sp_t.to(DEVICE), pol, add, ins, ce)
                fp_l.append(torch.sigmoid(fl).float().cpu()); em_l.append(em.float().cpu())
            all_fp = torch.cat(fp_l, dim=0); all_em = torch.cat(em_l, dim=0)
            m_fp, m_em = {}, {}
            for mid, (s0, s1) in slices.items():
                m_fp[mid] = all_fp[s0:s1].mean(dim=0)
                m_em[mid] = F.normalize(all_em[s0:s1].mean(dim=0, keepdim=True), dim=-1)[0]
            return m_fp, m_em

        cv_mfp, cv_mem = _enc_specs(CV_SPECS)
        map_cos, map_comb, map_ba = {}, {}, {}

        def _zn(x):
            ok = np.isfinite(x); z = np.zeros_like(x, dtype=np.float64)
            if ok.sum() >= 2 and float(np.std(x[ok])) > 1e-8:
                z[ok] = (x[ok] - float(np.mean(x[ok]))) / float(np.std(x[ok]))
            return z

        for mid, cands in CV_CANDS.items():
            if mid not in cv_mfp: continue
            smis = [s for s in cands if s in BENCH_IDX]
            if not smis: continue
            ixs = [BENCH_IDX[s] for s in smis]
            c_fp = torch.from_numpy(dm.unpack_fp_batch(BENCH_FP_ARR[ixs])).to(DEVICE)
            c_em = bench_embs[ixs].to(DEVICE)
            sc, _, _, sb = dm.score_spec_vs_candidates(cv_mfp[mid].to(DEVICE), cv_mem[mid].to(DEVICE), c_fp, c_em, fp_prior_t)
            za = _zn(np.array([ma_map.get((mid, s), np.nan) for s in smis], dtype=np.float64))
            zd = _zn(sb.astype(np.float64))
            ba = 0.45 * za + 0.55 * zd
            for j, s in enumerate(smis):
                map_cos[(mid, s)] = float(sc[j]); map_comb[(mid, s)] = float(sb[j]); map_ba[(mid, s)] = float(ba[j])

        rc_comb = eval_cv1000_panels(map_comb); rc_cos = eval_cv1000_panels(map_cos); rc_ba = eval_cv1000_panels(map_ba)

        # val396 solo + 50/50 blend with DreaMS v1!
        _, v_mem = _enc_specs(VAL_SPECS)
        val_solo, val_bld = {}, {}
        for sn in ('ALL', 'timsNP', 'Fold0', 'NEG'):
            r_s, r_b = [], []
            for m in VAL_SLICES[sn]:
                if m not in v_mem: continue
                tfm, tk = VAL_TFM[m], VAL_TKEY[m]
                smis = [s for s in VAL_TOP25[m] if _ik_fm(s)[1] == tfm and s in BENCH_IDX]
                if len(smis) < 2: continue
                ixs = [BENCH_IDX[s] for s in smis]
                s2 = (bench_embs[ixs] @ v_mem[m]).numpy()
                d1 = DM1_VAL.get(m, {})
                s1 = np.array([float(d1[s]) if (s in d1 and d1[s] is not None) else np.nan for s in smis], dtype=np.float64)
                sb = 0.50 * _zn(s1) + 0.50 * _zn(s2.astype(np.float64))
                for arr, out_l in ((s2, r_s), (sb, r_b)):
                    o = np.argsort(-arr, kind='mergesort'); f = 0.0
                    for rk, idx_ in enumerate(o, 1):
                        if _ik_fm(smis[int(idx_)])[0] == tk: f = 1.0 / rk; break
                    out_l.append(f)
            val_solo[sn] = round(float(np.mean(r_s)), 4) if r_s else 0.0
            val_bld[sn] = round(float(np.mean(r_b)), 4) if r_b else 0.0

        gv = float(torch.tanh(model.mol_tower.graph_gate).item())
        print(f'[{tag}] ({time.time()-t_ev:.1f}s | g_gate={gv:.3f})', flush=True)
        print(f'  cv_1000 SOLO Comb: ALL={rc_comb["ALL"]:.4f} | timsNP={rc_comb["timsNP"]:.4f} | F0pos={rc_comb["F0pos"]:.4f} | F0neg={rc_comb["F0neg"]:.4f} (Cos={rc_cos["ALL"]:.4f}, F0neg_cos={rc_cos["F0neg"]:.4f})', flush=True)
        print(f'  val396  v2 SOLO  : ALL={val_solo["ALL"]:.4f} | timsNP={val_solo["timsNP"]:.4f} | Fold0={val_solo["Fold0"]:.4f} | NEG={val_solo["NEG"]:.4f}', flush=True)
        print(f'  val396  v1+v2 50%: ALL={val_bld["ALL"]:.4f} | timsNP={val_bld["timsNP"]:.4f} | Fold0={val_bld["Fold0"]:.4f} | NEG={val_bld["NEG"]:.4f} (v1 solo: ALL=0.2858 timsNP=0.3265 NEG=0.2372)', flush=True)
        if was_tr: model.train()
        return rc_comb, rc_cos, rc_ba, val_solo, val_bld

    # Load Ep 8 checkpoint cleanly!
    CK_INIT = DRIVE_V2 / 'ckpts' / FT_INIT
    assert CK_INIT.is_file(), f'Missing Ep 8 ckpt: {CK_INIT}'
    model, _ = dm.load_dreams_v2_checkpoint(CK_INIT, device=DEVICE)
    model.set_fp_prior(FP_PRIOR)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters(): p.requires_grad_(False)
    print(f'[LOADED INIT CKPT] {CK_INIT} (g_gate={float(torch.tanh(model.mol_tower.graph_gate)):.3f})', flush=True)

    K_HARD = 32

    class BalDS(Dataset):
        def __init__(self, indices: np.ndarray): self.indices = np.asarray(indices, dtype=np.int64)
        def __len__(self): return len(self.indices)
        def __getitem__(self, i: int):
            idx = int(self.indices[i]); a, b = int(SPEC_OFF[idx]), int(SPEC_OFF[idx + 1])
            mz = SPEC_MZ[a:b].copy(); inten = SPEC_IN[a:b].copy()
            meta = SPEC_META[idx]
            pmz, ce, is_pos, add_id, ins_id = float(meta[0]), float(meta[1]), int(meta[2]), int(meta[3]), int(meta[4])
            midx = int(SPEC_MOL[idx])
            if len(mz) > 6:
                keep = np.random.random(len(mz)) > 0.15
                keep[np.argsort(inten)[-2:]] = True
                mz = mz[keep]; inten = inten[keep]
            inten = np.clip(inten * np.random.uniform(0.80, 1.20, size=len(inten)).astype(np.float32), 1e-4, 1.0)
            mx = float(inten.max())
            if mx > 0.0: inten = inten / mx
            mz = mz * (1.0 + np.random.normal(0.0, 3e-6, size=len(mz)).astype(np.float32))
            if is_pos == 1 and np.random.random() < 0.5:
                mz = mz - dm.ELECTRON_MASS; pmz = pmz - dm.ELECTRON_MASS
            mz = np.clip(mz, 1.0, 1999.9)
            if len(mz) > dm.N_HIGHEST_PEAKS:
                sel = np.sort(np.argsort(inten)[-dm.N_HIGHEST_PEAKS:]); mz = mz[sel]; inten = inten[sel]
            spec = np.empty((1 + len(mz), 2), dtype=np.float32)
            spec[0, 0] = pmz; spec[0, 1] = dm.PRECURSOR_INTENSITY
            spec[1:, 0] = mz; spec[1:, 1] = inten
            return spec, ce, is_pos, add_id, ins_id, midx

    def collate_bal(batch):
        B = len(batch); L = max(len(x[0]) for x in batch)
        spec = torch.zeros((B, L, 2), dtype=torch.float32)
        ce = torch.empty((B,), dtype=torch.float32); is_pos = torch.empty((B,), dtype=torch.long)
        add_id = torch.empty((B,), dtype=torch.long); ins_id = torch.empty((B,), dtype=torch.long)
        midx = np.empty((B,), dtype=np.int64)
        for i, (sp, c, po, ad, ins, mi) in enumerate(batch):
            spec[i, :len(sp)] = torch.from_numpy(sp); ce[i] = c; is_pos[i] = po; add_id[i] = ad; ins_id[i] = ins; midx[i] = mi
        panel_midx = np.empty((B, 1 + K_HARD), dtype=np.int64); panel_midx[:, 0] = midx
        for i in range(B):
            mi = int(midx[i]); hd = MOL_HARD[mi]; valid_hd = hd[hd >= 0]
            if len(valid_hd) >= K_HARD:
                panel_midx[i, 1:] = valid_hd[:K_HARD]
            else:
                nv = len(valid_hd)
                if nv > 0: panel_midx[i, 1:1 + nv] = valid_hd
                rf = np.random.randint(0, N_MOLS, size=K_HARD - nv)
                rf[rf == mi] = (mi + 1) % N_MOLS
                panel_midx[i, 1 + nv:] = rf
        uniq_m, inv_idx = np.unique(panel_midx.reshape(-1), return_inverse=True)
        gr_list = []
        for m_i in uniq_m:
            na, nb = int(GR_NOFF[m_i]), int(GR_NOFF[m_i + 1])
            ea, eb = int(GR_EOFF[m_i]), int(GR_EOFF[m_i + 1])
            gr_list.append((GR_NF[na:nb], GR_ES[ea:eb], GR_ED[ea:eb], GR_EF[ea:eb]))
        return {
            'spec': spec, 'ce': ce, 'is_pos': is_pos, 'add_id': add_id, 'ins_id': ins_id,
            'uniq_fp': torch.from_numpy(dm.unpack_fp_batch(MOL_FP_PACKED[uniq_m])),
            'uniq_desc': torch.from_numpy(MOL_DESC[uniq_m]),
            'graph_batch': dm.collate_flat_graphs(gr_list),
            'panel_local': torch.from_numpy(inv_idx.reshape(B, 1 + K_HARD).astype(np.int64)),
            'true_midx': torch.from_numpy(midx),
        }

    def compute_loss(fp_logits, spec_emb, uniq_mol_emb, true_fp, panel_local, true_midx, logit_scale):
        p = torch.sigmoid(fp_logits)
        l_cos = (1.0 - F.cosine_similarity(p, true_fp, dim=-1, eps=1e-6)).mean()
        inter = (p * true_fp).sum(dim=-1)
        l_tani = (1.0 - inter / (p.sum(dim=-1) + true_fp.sum(dim=-1) - inter).clamp_min(1e-6)).mean()
        l_bce = F.binary_cross_entropy_with_logits(fp_logits, true_fp)
        true_mol_emb = uniq_mol_emb[panel_local[:, 0]]; B = spec_emb.shape[0]
        sim_mat = (spec_emb @ true_mol_emb.T) * logit_scale
        fn_mask = (true_midx.unsqueeze(1) == true_midx.unsqueeze(0)) & (~torch.eye(B, device=spec_emb.device, dtype=torch.bool))
        tb = torch.arange(B, device=spec_emb.device)
        l_glob = 0.5 * (F.cross_entropy(sim_mat.masked_fill(fn_mask, -1e4), tb) + F.cross_entropy(sim_mat.T.masked_fill(fn_mask, -1e4), tb))
        panel_emb = uniq_mol_emb[panel_local]
        l_hard = F.cross_entropy(torch.einsum('bd,bkd->bk', spec_emb, panel_emb) * logit_scale, torch.zeros(B, dtype=torch.long, device=spec_emb.device))
        return 1.0 * l_cos + 0.5 * l_tani + 0.5 * l_bce + 0.75 * l_glob + 0.85 * l_hard, (float(l_cos), float(l_glob), float(l_hard))

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    n_draw = min(SAMPLES_PER_EPOCH, N_SPECS)
    steps_per_ep = max(1, (n_draw // MICRO_BATCH) // GRAD_ACCUM)
    tot_steps = EPOCHS * steps_per_ep; warm = max(30, int(0.08 * tot_steps))
    pgs = dm.build_llrd_param_groups(model, backbone_top_lr=2.5e-5, head_lr=1.0e-4, llrd=0.85, weight_decay=0.02, freeze_backbone=False)
    opt = torch.optim.AdamW(pgs, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: float(st + 1) / warm if st < warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - warm) / max(1, tot_steps - warm))))
    )
    scaler = torch.amp.GradScaler('cuda', enabled=(not USE_BF16))

    BEST_OUT = DRIVE_V2 / 'ckpts' / ('best_dreams_v2_balanced_np_cv.pt' if FT_MODE == 'cv_zeroleak' else f'best_dreams_v2_balanced_np_{FT_MODE}.pt')
    best_sel = -1.0; gstep = 0
    for ep in range(1, EPOCHS + 1):
        rng_ep = np.random.default_rng(SEED + ep * 7919)
        ep_idx = rng_ep.choice(N_SPECS, size=n_draw, replace=(n_draw > N_SPECS), p=SPEC_P)
        loader = DataLoader(BalDS(ep_idx), batch_size=MICRO_BATCH, shuffle=True, drop_last=True,
                            num_workers=0, pin_memory=True, collate_fn=collate_bal)
        t_ep = time.time(); model.train(); opt.zero_grad(set_to_none=True)
        print(f'  [BalFT Ep {ep}/{EPOCHS}] Starting {steps_per_ep} opt steps ({len(loader)} micro-batches, BS={MICRO_BATCH}x{GRAD_ACCUM})...', flush=True)
        rt = rc = rg = rh = 0.0; nm = 0
        for bi, batch in enumerate(loader, 1):
            sp = batch['spec'].to(DEVICE, non_blocking=True)
            ce = batch['ce'].to(DEVICE, non_blocking=True)
            pol = batch['is_pos'].to(DEVICE, non_blocking=True)
            add = batch['add_id'].to(DEVICE, non_blocking=True)
            ins = batch['ins_id'].to(DEVICE, non_blocking=True)
            ufp = batch['uniq_fp'].to(DEVICE, non_blocking=True)
            uds = batch['uniq_desc'].to(DEVICE, non_blocking=True)
            gb = _to_dev_graph(batch['graph_batch'])
            pl = batch['panel_local'].to(DEVICE, non_blocking=True)
            tmi = batch['true_midx'].to(DEVICE, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=AMP_DTYPE):
                fp_l, s_em = model.encode_spectrum(sp, pol, add, ins, ce)
                u_em = model.encode_molecule(ufp, uds, gb)
                loss, parts = compute_loss(fp_l, s_em, u_em, ufp[pl[:, 0]], pl, tmi, model.get_logit_scale())
                loss_s = loss / GRAD_ACCUM
            scaler.scale(loss_s).backward()
            rt += float(loss.detach()); rc += parts[0]; rg += parts[1]; rh += parts[2]; nm += 1
            if bi % GRAD_ACCUM == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                gstep += 1
                dec = min(0.998, (1.0 + gstep) / (10.0 + gstep))
                with torch.no_grad():
                    for ps, pd_ in zip(model.parameters(), ema_model.parameters()):
                        pd_.data.mul_(dec).add_(ps.data, alpha=1.0 - dec)
            if bi == GRAD_ACCUM * 10 or (bi % (GRAD_ACCUM * 100) == 0):
                print(f'  [BalFT Ep {ep}/{EPOCHS} | {bi//GRAD_ACCUM:4d}/{steps_per_ep}] tot={rt/nm:.4f} (cos={rc/nm:.3f} gNCE={rg/nm:.3f} hNCE={rh/nm:.3f}) | {time.time()-t_ep:.0f}s', flush=True)

        rc_comb, rc_cos, rc_ba, vs, vb = eval_all(ema_model, f'BalFT Ep {ep} EMA')
        sel = 0.25 * rc_comb['ALL'] + 0.25 * rc_comb['timsNP'] + 0.20 * rc_comb['F0neg'] + 0.15 * vb['ALL'] + 0.15 * vb['timsNP']
        print(f'==> BalFT Ep {ep} done in {(time.time()-t_ep)/60:.1f}m | sel={sel:.4f} (best={best_sel:.4f})', flush=True)
        if sel > best_sel:
            best_sel = sel
            dm.save_dreams_v2_checkpoint(ema_model, BEST_OUT, meta={'ep': ep, 'sel': sel, 'cv1000': rc_comb, 'val_solo': vs, 'val_bld': vb})
            print(f'  >>> [SAVED BEST] {BEST_OUT} ({BEST_OUT.stat().st_size/1e6:.1f} MB)', flush=True)

    _mchk, _ = dm.load_dreams_v2_checkpoint(BEST_OUT, device=DEVICE)
    print(f'[STRICT RELOAD OK] {BEST_OUT} | best_sel={best_sel:.4f}', flush=True)
    del _mchk; torch.cuda.empty_cache()

    if PUSH_KAGGLE_DS:
        EXP = LOCAL / 'kaggle_export_dreams_v2'
        if EXP.exists(): shutil.rmtree(EXP)
        EXP.mkdir(parents=True)
        shutil.copy2(INFER_PY, EXP / 'dreams_v2_infer.py')
        for _bp in sorted((DRIVE_V2 / 'ckpts').glob('best_dreams_v2_balanced_np*.pt')) + sorted((DRIVE_V2 / 'ckpts').glob('stage2_meta_pl_v1.pt')):
            shutil.copy2(_bp, EXP / _bp.name)
        meta_ds = {'title': 'CASMI26 DreaMS v2 Graph DualTower', 'id': 'rohanalexbimal/casmi26-dreams-v2', 'licenses': [{'name': 'CC0-1.0'}]}
        (EXP / 'dataset-metadata.json').write_text(json.dumps(meta_ds, indent=2), encoding='utf-8')
        r_v = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'version', '-p', str(EXP), '-m', f'Balanced NP FT (best_sel={best_sel:.4f})'], capture_output=True, text=True)
        if r_v.returncode != 0:
            r_c = subprocess.run([sys.executable, '-m', 'kaggle.cli', 'datasets', 'create', '-p', str(EXP)], capture_output=True, text=True)
            print(f'[KAGGLE CREATE] rc={r_c.returncode} | {r_c.stdout.strip()} | {r_c.stderr.strip()}', flush=True)
        else:
            print(f'[KAGGLE VERSION] rc={r_v.returncode} | {r_v.stdout.strip()}', flush=True)
    print(f'[ALL DONE in {(time.time()-T0)/60:.1f} min!]', flush=True)


if __name__ == '__main__':
    main()
