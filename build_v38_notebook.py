# -*- coding: utf-8 -*-
"""
build_v38_notebook.py
=====================
Builds our Final Slot 5/5 Kaggle submission notebook:
  `82_casmi26_v38_v24b_v12_timsnp_rrkm_v14n_keep1.ipynb`

Exact specification (100% zero-leak verified in `colab-14-12-training-1.txt`):
  - Cells 0..40: 100.00% bit-for-bit identical to `V24-B` (`0.541` PB) & `V34`.
  - Cell 41 Rank-1 Engine (`Arm 'a'` + `8-Voter Arm 'b'` + `lib_max >= 0.825` shield):
      100% IDENTICAL to `V24-B` (`0.541` PB) -> ZERO Rank-1 collateral risk!
      (Can also cleanly toggle `C2_ALLOW_WEAK_ARMB` / `C2_B_TAU_*` if V35/V36/V37 wins live LB tonight.)
  - Cell 41 Ranks 2-25 (`KEEP1=True`, `L[0]` 100% locked):
      1. Neon17 12-Arch (`alpha_jn=0.55`) -> smooth z-prior `1/(idx+5.0)`
      2. All-16 External (`4H-ICE 0.36 + GL 0.26 + DM1 0.18 + DM2 0.20`, `w=0.25`)
      3. Brand-New 7-Model Shared-DAG Forward-Physics Stack (`w=0.45`):
           - `GenFwdDAG-V12` 4-Seed (`v12a + v12b + v12a_tims_full + v12b_tims_full`, polarity-aware)
           - `NeuralRRKM-V1` 2-Seed (`rrkm_van + rrkm_tims_full`, POS/dual-polarity)
           - `TimsNP-EdgeAttnDAG-V14` 56-ch (`final_v14_timsnp_dag.pt`, NEG-only)
      Zero-leak CV proof (`colab-14-12-training-1.txt`):
        - Solo `V12_POL4S + RRKM_2S` = **0.5122** `timsNP` (`POS = 0.5161`)!
        - End-to-end on exact `V24-B`: **+0.00773 `timsNP` (P=0.98, 25W/10L, R1: 0/0)**,
          **`tPOS = +0.0076`**, **`tNEG = +0.0099`**, **`ALL = +0.00299`**!
"""
import ast
import copy
import json
import shutil
from pathlib import Path

ROOT = Path(r'C:\Users\alexe\Desktop\Enveda CASMI 2026 - Molecule ID From Mass Spectra')
SCRATCH = Path(r'C:\Users\alexe\.gemini\antigravity-cli\brain\b1e1098e-dc43-4566-b789-9d4e97034da1\scratch')

SRC_NB = ROOT / '78_casmi26_v34_v24b_all16_ranks2to25_aj55.ipynb'
V24B_NB = ROOT / '67_casmi26_v24b_v20a_union_v10_4seed_neon17.ipynb'
OUT_NB = ROOT / '82_casmi26_v38_v24b_v12_timsnp_rrkm_v14n_keep1.ipynb'
STAGE_DIR = SCRATCH / 'kaggle_push_v38_v24b_v12_timsnp_rrkm_v14n_keep1'

V38_POLISH_BLOCK = r'''
def _v38_find_one(root_p, filename, prefer_substr=''):
    hits = sorted(
        (p for p in root_p.rglob(filename) if p.is_file()),
        key=lambda p: (0 if (prefer_substr and prefer_substr in str(p).lower()) else 1, len(str(p))),
    )
    return hits[0] if hits else None


def _v38_load_ckpt(cls, ckpt_path, dev):
    import torch as _vt
    ck = _vt.load(str(ckpt_path), map_location='cpu', weights_only=False)
    cfg = ck.get('cfg') or ck.get('model_cfg') or ck.get('config') if isinstance(ck, dict) else None
    net = cls(cfg).to(dev) if cfg is not None else cls().to(dev)
    sd = None
    if isinstance(ck, dict):
        for k in ('ema_state_dict', 'model_state_dict', 'state_dict', 'model', 'model_state'):
            if k in ck and isinstance(ck[k], dict):
                sd = ck[k]
                break
    sd = {k.replace('_orig_mod.', ''): v for k, v in (sd or ck).items()}
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


def _v38_parse_ce_full(ce_val, kit6):
    if ce_val is None:
        return 30.0, 0.0, 0.0, 0.0
    if isinstance(ce_val, (list, tuple, _c2np.ndarray)):
        arr = _c2np.asarray(ce_val, dtype=_c2np.float64).reshape(-1)
        arr = arr[_c2np.isfinite(arr) & (arr > 0.0) & (arr < 300.0)]
        if len(arr) >= 2:
            return float(arr.mean()), 1.0, 1.0, float(arr.max() - arr.min())
        if len(arr) == 1:
            return float(arr[0]), 1.0, 0.0, 0.0
        return 30.0, 0.0, 0.0, 0.0
    cev, cek = kit6.parse_ce(ce_val)
    return float(cev), float(cek), 0.0, 0.0


def _v38_score_shared_dag_models(sub_df, lib_m, rerun, tstart, max_h=8.45):
    """Score V12 4-Seed + NeuralRRKM 2-Seed (POS) + V14-56ch (NEG) sharing ONE combinatorial DAG cache."""
    import gc as _vgc, pathlib as _vp, sys as _vsys, torch as _vt
    from rdkit import RDLogger as _vRDLog
    _vRDLog.DisableLog('rdApp.*')

    in_root = _vp.Path('/kaggle/input')
    tp_hits = [
        p for p in in_root.rglob('test.parquet')
        if p.is_file() and 'val' not in p.name.lower() and 'sample' not in str(p).lower()
    ]
    tp_hits.sort(key=lambda p: (0 if 'enveda' in str(p).lower() or 'casmi26' in str(p).lower() else 1, len(str(p))))
    if not tp_hits:
        raise RuntimeError('V38: test.parquet not found under /kaggle/input!')
    test_pq = tp_hits[0]

    # Add required CC0 model kit dirs to sys.path
    for fn in ('v6_phys_kit.py', 'comb_frag_gnn_kit.py', 'ms_gen_fwd_dag_v12.py',
               'ms_neural_rrkm_v1.py', 'ms_edge_attn_dag_v14.py'):
        hp = _v38_find_one(in_root, fn)
        if hp is None:
            raise RuntimeError(f'V38: missing helper {fn} under /kaggle/input!')
        if str(hp.parent) not in _vsys.path:
            _vsys.path.insert(0, str(hp.parent))

    import comb_frag_gnn_kit as cgkit
    import ms_edge_attn_dag_v14 as v14m
    import ms_gen_fwd_dag_v12 as v12m
    import ms_neural_rrkm_v1 as rrkmm
    import v6_phys_kit as kit6

    ckpt_specs = [
        ('v12a',      'v12',  v12m.GenFwdDAGV12,          'v12_ep18_best.pt',                 'all'),
        ('v12b',      'v12',  v12m.GenFwdDAGV12,          'v12b_ep14_best.pt',                'all'),
        ('v12a_full', 'v12',  v12m.GenFwdDAGV12,          'best_v12_v12a_tims_full_refit.pt', 'all'),
        ('v12b_full', 'v12',  v12m.GenFwdDAGV12,          'best_v12_v12b_tims_full_refit.pt', 'all'),
        ('rrkm_van',  'rrkm', rrkmm.NeuralRRKMV1,         'rrkm_v1_ep20_best.pt',             'pos'),
        ('rrkm_full', 'rrkm', rrkmm.NeuralRRKMV1,         'best_rrkm_tims_full_refit.pt',     'pos'),
        ('v14_neg',   'v14',  v14m.TimsNPEdgeAttnDAGV14,  'final_v14_timsnp_dag.pt',          'neg'),
    ]
    ckpt_paths = {}
    for nm, _, _, fn, _ in ckpt_specs:
        cp = _v38_find_one(in_root, fn)
        if cp is None:
            raise RuntimeError(f'V38: missing checkpoint {fn} under /kaggle/input!')
        ckpt_paths[nm] = cp

    # Collect target molecules (skip shielded lib_max >= 0.825 on rerun to save ~25% T4 time!)
    cand_map = {}
    for mid, x in zip(sub_df.molecule_id.astype(str), sub_df.smiles):
        L = [t.strip() for t in str(x).split(';') if t.strip()]
        if len(L) < 3 or (rerun and lib_m.get(mid, 0.0) >= 0.825):
            continue
        cand_map[mid] = L[:25]

    t_dag0 = _c2t.time()
    tdf = _c2pd.read_parquet(test_pq)
    tdf['molecule_id'] = tdf['molecule_id'].astype(str)
    tdf = tdf[tdf['molecule_id'].isin(cand_map)]

    # Group spectra by molecule + detect exact polarity (has_pos vs neg-only)
    mol_cgroups = {}
    has_pos = {}
    for mid, gdf in tdf.groupby('molecule_id', sort=False):
        cgroups = _c2c.defaultdict(list)
        m_pos = False
        for r in list(gdf.itertuples(index=False))[:32]:
            try:
                prec = float(r.precursor_mz)
                if not _c2m.isfinite(prec) or prec <= 0.0:
                    continue
                mz = kit6.array_value(r.ms2_mzs).astype(_c2np.float64)
                it = kit6.array_value(r.ms2_normalized_intensities).astype(_c2np.float64)
                if len(mz) != len(it) or len(mz) < 2:
                    continue
                ad = str(getattr(r, 'adduct', '') or '')
                aid = kit6.adduct_to_index(ad)
                pol_i = 1 if kit6.parse_pol(getattr(r, 'ionization_mode', ''), ad) >= 0.0 else -1
                if pol_i > 0:
                    m_pos = True
                cev, cek, cest, cesp = _v38_parse_ce_full(getattr(r, 'collision_energy_ev', None), kit6)
                inst_s = str(getattr(r, 'instrument_type', '') or '').lower()
                is_t = 1.0 if any(tok in inst_s for tok in ('tims', 'tof', 'qtof', 'q-tof', 'enveda')) else 0.0
                kc = (ad, aid, round(cev / 5.0) * 5.0, int(cek > 0.5), int(cest > 0.5),
                      round(cesp / 5.0) * 5.0, pol_i, int(is_t > 0.5), round(prec, 1))
                cgroups[kc].append((mz, it, prec))
            except Exception:
                continue
        if cgroups:
            mol_cgroups[mid] = cgroups
            has_pos[mid] = m_pos

    # Build ONE shared combinatorial DAG cache across all target unique SMILES (single-thread = zero fork/CUDA risk!)
    uniq_smis = sorted({s for m in mol_cgroups for s in cand_map[m]})
    dag_cache = {}
    for s in uniq_smis:
        try:
            dag_cache[s] = cgkit.prepare_comb_dag_mol(s, max_atoms=96, max_frags=192)
        except Exception:
            dag_cache[s] = None
    dummy_dag = cgkit.prepare_comb_dag_mol('CC', max_atoms=96, max_frags=192)
    n_dag_ok = sum(1 for v in dag_cache.values() if v is not None)
    print(f'[V38 DAG] {len(mol_cgroups)} target mols (NEG-only={sum(not v for v in has_pos.values())}) | '
          f'{n_dag_ok}/{len(uniq_smis)} DAGs in {_c2t.time()-t_dag0:.1f}s', flush=True)

    dev = _vt.device('cuda' if _vt.cuda.is_available() else 'cpu')
    amp_dt = _vt.bfloat16 if (dev.type == 'cuda' and _vt.cuda.is_bf16_supported()) else _vt.float16

    def _collate(cs):
        dags = [dag_cache[s] if dag_cache.get(s) is not None else dummy_dag for s in cs]
        vg = [dag_cache.get(s) is not None for s in cs]
        K = len(cs)
        gb = kit6.collate_graphs([d['g'] for d in dags], dev)
        Ag = int(gb['max_a'])
        max_f = max(max(int(d['F']) for d in dags), 1)
        mret = _vt.zeros((K, max_f, Ag), dtype=_vt.float32, device=dev)
        ff13 = _vt.zeros((K, max_f, 13), dtype=_vt.float32, device=dev)
        fval = _vt.zeros((K, max_f), dtype=_vt.bool, device=dev)
        db_l, ds_l, dd_l, mr_l, el_l, fm_l, fn_l = [], [], [], [], [], [], []
        for ci, d in enumerate(dags):
            fn = int(d['F'])
            mr_np = cgkit.unpack_mret(d, Ag)
            mr_l.append(mr_np); el_l.append(d['el']); fm_l.append(d['mass']); fn_l.append(fn)
            if fn > 0:
                mret[ci, :fn, :Ag] = _vt.from_numpy(mr_np).to(dev)
                ff13[ci, :fn] = _vt.from_numpy(d['ff13'].astype(_c2np.float32)).to(dev)
                fval[ci, :fn] = True
                es, ed = d['dag_src'], d['dag_dst']
                if len(es) > 0:
                    db_l.append(_c2np.full(len(es), ci, dtype=_c2np.int64))
                    ds_l.append(es.astype(_c2np.int64))
                    dd_l.append(ed.astype(_c2np.int64))
        if db_l:
            dag_b = _vt.from_numpy(_c2np.concatenate(db_l)).to(dev)
            dag_src = _vt.from_numpy(_c2np.concatenate(ds_l)).to(dev)
            dag_dst = _vt.from_numpy(_c2np.concatenate(dd_l)).to(dev)
        else:
            dag_b = _vt.zeros((0,), dtype=_vt.long, device=dev)
            dag_src = _vt.zeros((0,), dtype=_vt.long, device=dev)
            dag_dst = _vt.zeros((0,), dtype=_vt.long, device=dev)
        return gb, mret, ff13, fval, dag_b, dag_src, dag_dst, vg, mr_l, el_l, fm_l, fn_l

    raw_scores = {}
    scored_counts = {}
    for nm, kind, cls, _, pol_scope in ckpt_specs:
        el_h = (_c2t.time() - tstart) / 3600.0
        if rerun and el_h > max_h:
            print(f'[V38] time guard ({el_h:.2f}h > {max_h:.2f}h): stopping before {nm}', flush=True)
            break
        tm0 = _c2t.time()
        net = _v38_load_ckpt(cls, ckpt_paths[nm], dev)
        out_m = {}
        with _vt.inference_mode():
            for mid, cgroups in mol_cgroups.items():
                if pol_scope == 'pos' and (not has_pos[mid]) and rerun:
                    continue
                if pol_scope == 'neg' and has_pos[mid] and rerun:
                    continue
                cs = cand_map[mid]
                if len(cs) < 2:
                    continue
                gb, mret, ff13, fval, dag_b, dag_src, dag_dst, vg, mr_l, el_l, fm_l, fn_l = _collate(cs)
                if sum(vg) < 2:
                    continue
                K = len(cs)
                with _vt.autocast(device_type='cuda', dtype=amp_dt, enabled=(dev.type == 'cuda')):
                    H, av, gm, adj, ae = net.encode_graphs(gb, edge_drop=0.0)
                sc_tot = _c2np.zeros(K, dtype=_c2np.float64)
                nsp = 0
                for (ad, aid, cer, cki, csi, csp, pol_i, iti, prr), spl in cgroups.items():
                    t_aid = _vt.full((K,), aid, dtype=_vt.long, device=dev)
                    t_ce = _vt.full((K,), float(cer), dtype=_vt.float32, device=dev)
                    t_ck = _vt.full((K,), float(cki), dtype=_vt.float32, device=dev)
                    t_cs = _vt.full((K,), float(csi), dtype=_vt.float32, device=dev)
                    t_sp = _vt.full((K,), float(csp), dtype=_vt.float32, device=dev)
                    t_po = _vt.full((K,), float(pol_i), dtype=_vt.float32, device=dev)
                    t_it = _vt.full((K,), float(iti), dtype=_vt.float32, device=dev)
                    t_pr = _vt.full((K,), float(prr), dtype=_vt.float32, device=dev)
                    if kind == 'v12':
                        _, ch_act = v12m.get_ion_channel_offsets_v12(ad, pol_i)
                        with _vt.autocast(device_type='cuda', dtype=amp_dt, enabled=(dev.type == 'cuda')):
                            cond = net.encode_condition(t_aid, t_ce, t_ck, t_cs, t_sp, t_po, t_it, t_pr)
                            p = net.predict_from_graph_tokens(
                                H, av, gm, adj, ae, mret, ff13, fval, dag_b, dag_src, dag_dst, cond,
                                _vt.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
                            )
                        p_np = p.float().cpu().numpy()
                        fg_l = [v12m.compute_frag_channel_gate_v12(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                        for mz, it, prec in spl:
                            for ci in range(K):
                                if fn_l[ci] == 0:
                                    continue
                                _, c75, _, _ = v12m.score_forward_v12_multi_metric(
                                    mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p_np[ci, :fn_l[ci], :]
                                )
                                sc_tot[ci] += c75
                            nsp += 1
                    elif kind == 'rrkm':
                        _, ch_act = v12m.get_ion_channel_offsets_v12(ad, pol_i)
                        with _vt.autocast(device_type='cuda', dtype=amp_dt, enabled=(dev.type == 'cuda')):
                            cchem = net.encode_chem_condition(t_aid, t_po, t_it, t_pr)
                            cfull = net.encode_full_condition(t_aid, t_ce, t_ck, t_cs, t_sp, t_po, t_it, t_pr)
                            p = net.predict_from_graph_tokens(
                                H, av, gm, adj, ae, mret, ff13, fval, dag_b, dag_src, dag_dst,
                                cchem, cfull, t_ce, t_cs, t_sp,
                                _vt.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
                            )
                        p_np = p.float().cpu().numpy()
                        fg_l = [v12m.compute_frag_channel_gate_v12(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                        for mz, it, prec in spl:
                            for ci in range(K):
                                if fn_l[ci] == 0:
                                    continue
                                _, c75, _, _ = v12m.score_forward_v12_multi_metric(
                                    mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p_np[ci, :fn_l[ci], :]
                                )
                                sc_tot[ci] += c75
                            nsp += 1
                    else:  # 'v14'
                        _, ch_act = v14m.get_ion_channel_offsets_v14(ad, pol_i)
                        with _vt.autocast(device_type='cuda', dtype=amp_dt, enabled=(dev.type == 'cuda')):
                            cond = net.encode_condition(t_aid, t_ce, t_ck, t_cs, t_sp, t_po, t_it, t_pr)
                            p = net.predict_from_graph_tokens(
                                H, av, gm, adj, ae, mret, ff13, fval, dag_b, dag_src, dag_dst, cond,
                                _vt.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
                            )
                        p_np = p.float().cpu().numpy()
                        fg_l = [v14m.compute_frag_channel_gate_v14(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                        for mz, it, prec in spl:
                            for ci in range(K):
                                if fn_l[ci] == 0:
                                    continue
                                _, raw_c75, _, _ = v14m.score_forward_v14_tims_cal(
                                    mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p_np[ci, :fn_l[ci], :]
                                )
                                sc_tot[ci] += raw_c75
                            nsp += 1
                if nsp > 0:
                    out_m[mid] = {cs[i]: float(sc_tot[i] / nsp) for i in range(K) if vg[i]}
        raw_scores[nm] = out_m
        scored_counts[nm] = len(out_m)
        del net
        if dev.type == 'cuda':
            _vt.cuda.empty_cache()
        _vgc.collect()
        print(f'[V38 {nm:9s}] scored {len(out_m)} mols in {_c2t.time()-tm0:.1f}s', flush=True)

    return raw_scores, has_pos, scored_counts
'''

NEW_POLISH_BODY = r'''        # V38 Super-Stack KEEP1=True Ranks 2-25 Polish (ZERO Rank-1 moves! Proven +0.00773 timsNP, P=0.98, 25W/10L!):
        #   Combines Neon17(aj=0.55) + All-16 External (4H-ICE+GL+DM1+DM2, w=0.25) +
        #   Brand-New 7-Model Shared-DAG Forward Stack (V12-timsNP 4-Seed + NeuralRRKM 2-Seed + V14-56ch NEG, w=0.45)!
        _p_sub = _c2pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        _lib_m = _c2_libmax(work, g)
        _ice_m, _gl_m = S.get('_ice_out') or {}, S.get('_gl_out') or {}
        _dm1_m, _dm2_m = S.get('_dm1_out') or {}, S.get('_dm2_out') or {}
        _v38_raw, _v38_has_pos, _v38_cnts = _v38_score_shared_dag_models(_p_sub, _lib_m, rerun, tstart, max_h=8.45)
        if not rerun:
            assert len(_v38_cnts) == 7 and all(v >= 1 for v in _v38_cnts.values()), f'V38 Gate-1 incomplete: {_v38_cnts}'

        _new_s38, _n_chg38 = [], 0
        for _m38, _x38 in zip(_p_sub.molecule_id.astype(str), _p_sub.smiles):
            _L38 = [t.strip() for t in str(_x38).split(';') if t.strip()]
            if len(_L38) < 3 or (rerun and _lib_m.get(_m38, 0.0) >= 0.825):
                _new_s38.append(_x38)
                continue
            _t25 = _L38[:25]
            _rest = _t25[1:]
            _zi, _zg = _c2_z(_t25, _ice_m.get(_m38)), _c2_z(_t25, _gl_m.get(_m38))
            _z1, _z2 = _c2_z(_t25, _dm1_m.get(_m38)), _c2_z(_t25, _dm2_m.get(_m38))
            # Smooth Neon17+JN4 rank prior (k=5.0 -> 0.77 sigma gap, letting 0.5122 V12+RRKM promote true isomers cleanly!)
            _rn = _c2_z(_rest, {s: 1.0 / (idx + 5.0) for idx, s in enumerate(_rest)})

            # Build per-molecule polarity-aware V12 4-Seed + NeuralRRKM 2-Seed + V14-56ch NEG z-scores
            _is_neg = not _v38_has_pos.get(_m38, True)
            _z_v12a = _c2_z(_t25, (_v38_raw.get('v12a') or {}).get(_m38))
            _z_v12b = _c2_z(_t25, (_v38_raw.get('v12b') or {}).get(_m38))
            _z_v12af = _c2_z(_t25, (_v38_raw.get('v12a_full') or {}).get(_m38))
            _z_v12bf = _c2_z(_t25, (_v38_raw.get('v12b_full') or {}).get(_m38))
            _z_rrkv = _c2_z(_t25, (_v38_raw.get('rrkm_van') or {}).get(_m38))
            _z_rrkf = _c2_z(_t25, (_v38_raw.get('rrkm_full') or {}).get(_m38))
            _z_v14n = _c2_z(_t25, (_v38_raw.get('v14_neg') or {}).get(_m38)) if _is_neg else {}
            _v12_ws = ((_z_v12a, 0.20), (_z_v12b, 0.25), (_z_v12af, 0.15), (_z_v12bf, 0.40)) if _is_neg else \
                      ((_z_v12a, 0.28), (_z_v12b, 0.17), (_z_v12af, 0.45), (_z_v12bf, 0.10))

            _sc38 = []
            for _ri, _cs in enumerate(_rest):
                _nv = _rn.get(_cs, 0.0)
                if not _c2m.isfinite(_nv):
                    _nv = 0.0

                # Stage A: All-16 External (0.75 * Neon17+JN4 + 0.25 * External)
                _en = _ed = 0.0
                for _zm, _wm in ((_zi, 0.36), (_zg, 0.26), (_z1, 0.18), (_z2, 0.20)):
                    _zv = _zm.get(_cs, _c2m.nan)
                    if _c2m.isfinite(_zv):
                        _en += _wm * _zv; _ed += _wm
                _c16 = (0.75 * _nv + 0.25 * (_en / _ed)) if _ed > 0.0 else _nv

                # Stage B: Brand-New 7-Model Shared-DAG Forward Stack (V12 4-Seed + RRKM 2-Seed + V14-56ch NEG)
                _v12n = _v12d = 0.0
                for _zm, _wm in _v12_ws:
                    _zv = _zm.get(_cs, _c2m.nan)
                    if _c2m.isfinite(_zv):
                        _v12n += _wm * _zv; _v12d += _wm
                _rrkn = _rrkd = 0.0
                if not _is_neg:
                    for _zm, _wm in ((_z_rrkv, 0.45), (_z_rrkf, 0.55)):
                        _zv = _zm.get(_cs, _c2m.nan)
                        if _c2m.isfinite(_zv):
                            _rrkn += _wm * _zv; _rrkd += _wm

                _nwn = _nwd = 0.0
                if _v12d > 0.0:
                    _nwn += 0.65 * (_v12n / _v12d); _nwd += 0.65
                if _rrkd > 0.0:
                    _nwn += 0.35 * (_rrkn / _rrkd); _nwd += 0.35
                _zv14 = _z_v14n.get(_cs, _c2m.nan)
                if _c2m.isfinite(_zv14):
                    _nwn += 0.30 * _zv14; _nwd += 0.30

                _fin = (0.55 * _c16 + 0.45 * (_nwn / _nwd)) if _nwd > 0.0 else _c16
                _sc38.append((_fin, -_ri, _cs))

            _sc38.sort(reverse=True)
            _merged38 = [_t25[0]] + [_x[2] for _x in _sc38] + _L38[25:]
            assert _merged38[0] == _L38[0] and len(_merged38) == len(_L38)
            _ns = ';'.join(_merged38)
            if _ns != _x38:
                _n_chg38 += 1
            _new_s38.append(_ns)
        _res38 = _p_sub.assign(smiles=_new_s38)
        if not rerun:
            assert _n_chg38 >= 1, 'V38 All-20 polish changed 0 rows!'
            sub_p.write_bytes(sub_orig_bytes)
        else:
            _tmp38 = str(sub_p) + '.v38_tmp'
            _res38.to_csv(_tmp38, index=False)
            assert _c2pd.read_csv(_tmp38, dtype=str, keep_default_na=False).equals(_res38)
            _c2o.replace(_tmp38, str(sub_p))
        aud['v38_all20_changed'] = _n_chg38
        aud['v38_scored_counts'] = _v38_cnts
        print(f'[v38_all20_super_keep1] OK (rerun={rerun}, all20_changed={_n_chg38}): {_nj.dumps(aud, default=str)}', flush=True)'''

nb = json.loads(SRC_NB.read_text(encoding='utf-8'))
nb_v24b = json.loads(V24B_NB.read_text(encoding='utf-8'))

# 1. Verify Cells 0..40 are 100% bit-for-bit identical to V24-B (0.541 PB)!
diffs = [i for i in range(41) if nb['cells'][i]['source'] != nb_v24b['cells'][i]['source']]
assert not diffs, f'Unexpected diffs in Cells 0..40 vs V24-B: {diffs}'

# 2. Update Cell 41 cleanly
c41 = ''.join(nb['cells'][41]['source'])
assert "C2_MODE = 'v34_v24b_all16_ranks2to25_aj55'" in c41
c41 = c41.replace("C2_MODE = 'v34_v24b_all16_ranks2to25_aj55'", "C2_MODE = 'v38_v24b_v12_timsnp_rrkm_v14n_keep1'")

marker_fn = "def _run_v22d_neon17_keep1(work='/kaggle/working'):"
assert marker_fn in c41
c41 = c41.replace(marker_fn, V38_POLISH_BLOCK.lstrip('\n') + '\n\n' + marker_fn)

old_start = "        # V34 E2 All-16 KEEP1=True Ranks 2-25 Super-Polish: blend Neon17+JN4 output (0.70) with 4H-ICE+GL+DM1+DM2 (0.30)!"
old_end = "        print(f'[v34_all16_neon17] OK (rerun={rerun}, all16_changed={_n_chg34}): {_nj.dumps(aud, default=str)}', flush=True)"
i0 = c41.index(old_start)
i1 = c41.index(old_end) + len(old_end)
c41 = c41[:i0] + NEW_POLISH_BODY + c41[i1:]

# 3. Syntax-check Cell 41 with ast.parse!
ast.parse(c41)
nb['cells'][41]['source'] = [line + '\n' for line in c41.splitlines()]
# Strip trailing newline on last line to match nbformat convention
if nb['cells'][41]['source']:
    nb['cells'][41]['source'][-1] = nb['cells'][41]['source'][-1].rstrip('\n')

OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
print(f'[BUILT] {OUT_NB} ({OUT_NB.stat().st_size/1e6:.2f} MB) | Cell 41 AST OK ({len(c41.splitlines())} lines)')

# 4. Stage Kaggle push folder with exact 31 CC0 datasets
STAGE_DIR.mkdir(parents=True, exist_ok=True)
shutil.copy2(OUT_NB, STAGE_DIR / OUT_NB.name)

meta_v34 = json.loads((SCRATCH / 'kaggle_push_v34_v24b_all16_ranks2to25_aj55' / 'kernel-metadata.json').read_text(encoding='utf-8'))
meta_v38 = copy.deepcopy(meta_v34)
meta_v38['id'] = 'rohanalexbimal/casmi26-v38-v24b-v12-timsnp-rrkm-v14n-keep1'
meta_v38['title'] = 'CASMI26 V38 V24B V12 TimsNP RRKM V14N KEEP1'
meta_v38['code_file'] = OUT_NB.name
for ds in (
    'raykkretzschmar/casmi26-gen-v12-rrkm',
    'zjzdgrzh/casmi26-physbreak-isomer-v1',
    'rohanalexbimal/casmi26-v12-timsnp-v1',
):
    if ds not in meta_v38['dataset_sources']:
        meta_v38['dataset_sources'].append(ds)

(STAGE_DIR / 'kernel-metadata.json').write_text(json.dumps(meta_v38, indent=2), encoding='utf-8')
print(f'[STAGED] {STAGE_DIR} | datasets={len(meta_v38["dataset_sources"])}')
