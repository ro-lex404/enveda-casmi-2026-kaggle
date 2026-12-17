"""Purpose: train the FRNet fragment re-ranker weights shipped with the solution (architecture model.py and rule-based
feature code fragfeat.py of the public FR code, both unchanged and SHA-256 pinned) on the Enveda CASMI 2026 train set.
Each train structure gives one query (k spectra of one library); its candidate group is the true structure plus same-formula
and near-mass negative structures drawn from the train structures, public structure databases (data/derived/structdb_v1)
and the engine-1 candidate pool chemistry. The script reads only the fixed input whitelist below (sha256 asserted before
use) and its own outputs under --root; it has no other data input.
Version: 1.0.0 (2026-11-14, H-A-111 s3b)
Usage (H .venv-kaggle python -I -B -X utf8; CPU steps hide CUDA; <= 6 worker processes; --root first):
  scripts/fr_train_clean_v1.py --root <out dir> pool --workers 6
  scripts/fr_train_clean_v1.py --root <out dir> queries
  scripts/fr_train_clean_v1.py --root <out dir> features --tag full --workers 6
  scripts/fr_train_clean_v1.py --root <out dir> verify --tag full
  scripts/fr_train_clean_v1.py --root <out dir> train --tag full [--gpu-mem-gb 5.5]
      GPU listwise training (model.listwise_loss), validation group MRR each epoch, best/last checkpoints in the
      {state, args, ep} format, log, provenance, result.
Inputs (whitelist): data/raw/train.parquet, data/derived/structure_keys.parquet, data/derived/structdb_v1/entries.parquet,
  runs/20261104_h54_s2/pool_chem/pool_chemistry.json, runs/20261113_h111_s2_fr2to25/dataset/{fragfeat.py, model.py}.
Outputs: <root>/{data/pool.parquet, data/train_structs.parquet, data/queries.parquet, data/feats/<tag>/, train_<tag>/,
  code/, numba_cache/, heartbeat.txt}. Refuses to overwrite finished outputs.
"""
import os
import sys

if __name__ == '__main__' and 'train' not in sys.argv[1:]:
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import argparse, hashlib, importlib.util, json, platform, re, shutil, threading, time, queue as _queue
from multiprocessing import Pool
from pathlib import Path

import numpy as np

VERSION = '1.0.0'
REPO = Path(__file__).resolve().parents[1]
ROOT_ENV = 'FR_TRAIN_CLEAN_ROOT'          # set by main() so spawned workers find the same output root
ASSET_SRC = REPO / 'runs/20261113_h111_s2_fr2to25/dataset'
PIN = {'fragfeat.py': '7b54023d89617fafebbd052e500dba30a7825d8e6893e8bf6567fe11ab7f8ecf',
       'model.py': 'b6276a285903181455df40bfe1215788f31f3ed6466066152efa68d2f21f596d'}
TRAIN = REPO / 'data/raw/train.parquet'
SKEYS = REPO / 'data/derived/structure_keys.parquet'
STRUCTDB = REPO / 'data/derived/structdb_v1/entries.parquet'
POOLCHEM = REPO / 'runs/20261104_h54_s2/pool_chem/pool_chemistry.json'
WHITELIST = {TRAIN: '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98',
             SKEYS: '9c68c4a3b12395c61c8f430d5e2f333f6d88a0caa5540657d1043b3b86facc7f',
             STRUCTDB: 'b976eff78cd20981d5dbe5e1dc1f9ae3de5d368ced9a414b0b2c008f03cc6e01',
             POOLCHEM: 'd84cd40ea83271997539749b9e3e7c140b4536116911a0b1c6e4482fa765c767',
             ASSET_SRC / 'fragfeat.py': PIN['fragfeat.py'],
             ASSET_SRC / 'model.py': PIN['model.py']}
SEED = 20261113
VAL_PCT = 4
K_VALS = np.array([1, 2, 3, 4, 5, 6, 7, 8])          # spectra per query, shaped like the visible test (400 molecules)
K_P = np.array([55, 97, 99, 106, 24, 14, 2, 3], float); K_P /= K_P.sum()
N_SAME_CAP, N_NEAR_CAP = 300, 40                      # pool members offered to a worker per query
N_SIM, N_SAME, N_NEAR = 8, 16, 4                      # accepted negatives: 8 most similar same-formula, 16 same-formula, 4 near-mass
NEAR_DA = 0.02
MIN_NEG = 2


def root():
    r = os.environ.get(ROOT_ENV)
    assert r, f'{ROOT_ENV} not set (pass --root)'
    return Path(r).resolve()


def data_dir():
    return root() / 'data'


def code_dir():
    return root() / 'code'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _own(p):
    try:
        Path(p).resolve().relative_to(root())
        return True
    except ValueError:
        return False


def check_input(p):
    """A whitelisted input (sha asserted) or one of this script's own outputs under --root; anything else is refused."""
    p = Path(p)
    if _own(p):
        return p
    want = WHITELIST.get(p)
    assert want is not None, f'refused: {p} is not on the input whitelist'
    got = sha(p)
    assert got == want, f'{p}: sha {got} differs from the whitelist {want}'
    return p


def rel(p):
    """Path for records: relative to --root for own outputs, relative to the repository for whitelisted inputs."""
    p = Path(p).resolve()
    for base in (root(), REPO):
        try:
            return str(p.relative_to(base)).replace('\\', '/')
        except ValueError:
            pass
    return str(p)


def write_new(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False, default=str) + '\n')


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def khash(s, salt=SEED):
    return int(hashlib.sha256(f'{salt}:{s}'.encode()).hexdigest()[:16], 16)


def versions():
    import pandas, rdkit
    out = dict(python=platform.python_version(), numpy=np.__version__, pandas=pandas.__version__, rdkit=rdkit.__version__)
    try:
        import numba
        out['numba'] = numba.__version__
    except Exception:
        pass
    try:
        import torch
        out['torch'] = torch.__version__
        out['cuda'] = torch.version.cuda
    except Exception:
        pass
    return out


def heartbeat(text):
    (root() / 'heartbeat.txt').write_text(f'{now()} {text}\n', encoding='utf-8')


# ------------------------------------------------------------------------------------------------ asset modules
def load_modules():
    """Import the pinned fragfeat.py / model.py from a private code copy (numba cache stays in the output root)."""
    code = code_dir()
    code.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('NUMBA_CACHE_DIR', str(root() / 'numba_cache'))
    mods = {}
    for n, s in PIN.items():
        dst = code / n
        if not dst.exists() or sha(dst) != s:
            tmp = code / (n + '.tmp')
            shutil.copyfile(check_input(ASSET_SRC / n), tmp)
            os.replace(tmp, dst)
        assert sha(dst) == s, n
        name = 'frclean_' + n[:-3]
        if name in sys.modules:
            mods[n[:-3]] = sys.modules[name]
            continue
        spec = importlib.util.spec_from_file_location(name, dst)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        mods[n[:-3]] = m
    return mods['fragfeat'], mods['model']


# ------------------------------------------------------------------------------------------------ pool
_PT = {}


def formula_mass(f):
    from rdkit import Chem
    if not _PT:
        _PT['pt'] = Chem.GetPeriodicTable()
    if not isinstance(f, str) or not f:
        return float('nan')
    m = re.fullmatch(r'((?:[A-Z][a-z]?\d*)+)([+-]\d*)?', f)
    if not m:
        return float('nan')
    tot = 0.0
    try:
        for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', m.group(1)):
            tot += _PT['pt'].GetMostCommonIsotopeMass(el) * (int(n) if n else 1)
    except Exception:
        return float('nan')
    if m.group(2):
        ch = m.group(2)
        q = int(ch[1:]) if len(ch) > 1 else 1
        tot -= (q if ch[0] == '+' else -q) * 0.00054857990
    return tot


def _formula_chunk(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    out = []
    for s in smiles:
        try:
            m = Chem.MolFromSmiles(s)
            out.append(CalcMolFormula(m) if m is not None else None)
        except Exception:
            out.append(None)
    return out


def cmd_pool(a):
    import pandas as pd
    D = data_dir()
    out = D / 'pool.parquet'
    tf = D / 'train_structs.parquet'
    if out.exists() or tf.exists():
        raise SystemExit('pool output exists')
    t0 = time.time()
    sk = pd.read_parquet(check_input(SKEYS), columns=['normalized_smiles', 'inchikey14', 'metric_ik14', 'n_spectra'])
    sm = sk.normalized_smiles.tolist()
    chunks = [sm[i:i + 4000] for i in range(0, len(sm), 4000)]
    with Pool(a.workers) as p:
        forms = [f for part in p.imap(_formula_chunk, chunks) for f in part]
    sk['formula'] = forms
    sk['mass'] = [formula_mass(f) for f in forms]
    D.mkdir(parents=True, exist_ok=True)
    sk.to_parquet(tf, index=False)
    parts = [pd.DataFrame(dict(key=sk.metric_ik14, smiles=sk.normalized_smiles, formula=sk.formula, mass=sk.mass, src='train'))]
    sd = pd.read_parquet(check_input(STRUCTDB), columns=['source', 'smiles', 'formula', 'mass', 'std_ik14'])
    parts.append(pd.DataFrame(dict(key=sd.std_ik14, smiles=sd.smiles, formula=sd.formula, src='structdb:' + sd.source)))
    pc = json.loads(check_input(POOLCHEM).read_text(encoding='utf-8'))
    parts.append(pd.DataFrame(dict(key=[v[0] for v in pc.values()], smiles=list(pc.keys()), formula=[v[1] for v in pc.values()], src='poolchem')))
    del pc
    pool = pd.concat(parts, ignore_index=True)
    n_in = len(pool)
    pool = pool[pool.key.notna() & pool.smiles.notna() & pool.formula.notna() & (pool.smiles.str.len() > 0)]
    pool = pool.drop_duplicates('key', keep='first').reset_index(drop=True)
    miss = pool.mass.isna()
    pool.loc[miss, 'mass'] = [formula_mass(f) for f in pool.formula[miss]]
    pool['mass'] = pool.mass.astype(float)
    pool.to_parquet(out, index=False)
    summ = dict(version=VERSION, created=now(), rows_in=n_in, unique_keys=len(pool), rows_out=len(pool),
                by_src={k: int(v) for k, v in pool.src.str.split(':').str[0].value_counts().items()},
                formulas=int(pool.formula.nunique()), mass_nan=int(pool.mass.isna().sum()),
                train_structs=len(sk), train_formula_unparsed=int(sk.formula.isna().sum()),
                inputs={rel(p): sha(p) for p in (SKEYS, STRUCTDB, POOLCHEM)}, seconds=round(time.time() - t0, 1),
                pool_sha256=sha(out), train_structs_sha256=sha(tf), script_sha256=sha(__file__))
    write_new(D / 'pool_summary.json', summ)
    print(json.dumps({k: v for k, v in summ.items() if k != 'inputs'}, indent=1))


# ------------------------------------------------------------------------------------------------ queries
def cmd_queries(a):
    import pandas as pd
    import pyarrow.parquet as pq
    D = data_dir()
    out = D / 'queries.parquet'
    if out.exists():
        raise SystemExit('queries output exists')
    ff, _ = load_modules()
    usable = set(ff.USABLE_ADDUCTS)
    t0 = time.time()
    tr = pq.read_table(check_input(TRAIN), columns=['normalized_smiles', 'ingest_lib', 'adduct', 'ionization_mode', 'precursor_mz', 'num_peaks']).to_pandas()
    tr['row'] = np.arange(len(tr), dtype=np.int64)
    n_rows = len(tr)
    tr = tr[tr.adduct.isin(usable) & tr.ionization_mode.isin(['positive', 'negative']) & (tr.num_peaks.fillna(0) >= 1)]
    ts = pd.read_parquet(check_input(D / 'train_structs.parquet'))
    tr = tr.merge(ts[['normalized_smiles', 'metric_ik14', 'inchikey14', 'formula', 'mass']], on='normalized_smiles', how='inner')
    n_struct_all = ts.metric_ik14.nunique()
    bad = tr.metric_ik14.isna() | tr.formula.isna()
    tr = tr[~bad]
    # representative SMILES per key = most spectra (ties: smallest string); spectra pool = all usable spectra of the key
    from collections import Counter
    tr = tr.sort_values(['metric_ik14', 'ingest_lib', 'row'], kind='stable')
    K, L, R, S = (tr[c].to_numpy() for c in ('metric_ik14', 'ingest_lib', 'row', 'normalized_smiles'))
    sinfo = ts.drop_duplicates('normalized_smiles').set_index('normalized_smiles')[['inchikey14', 'formula', 'mass']].to_dict('index')
    kb = np.concatenate([[0], np.flatnonzero(K[1:] != K[:-1]) + 1, [len(K)]])
    rows = []
    for s, e in zip(kb[:-1], kb[1:]):
        key = K[s]
        rng = np.random.default_rng(khash(key, SEED + 1))
        seg = L[s:e]
        libs = sorted(set(seg))
        lib = libs[int(rng.integers(len(libs)))]
        rl = R[s:e][seg == lib]
        k = int(min(rng.choice(K_VALS, p=K_P), len(rl)))
        sel = np.sort(rng.choice(rl, size=k, replace=False))
        cnt = Counter(S[s:e])
        smi = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        r0 = sinfo[smi]
        rows.append((key, smi, r0['inchikey14'], r0['formula'], float(r0['mass']), 'val' if khash(key, SEED + 2) % 100 < VAL_PCT else 'train',
                     lib, k, sel.tolist(), int(e - s)))
    q = pd.DataFrame(rows, columns=['qkey', 'smiles', 'raw_ik14', 'formula', 'mass', 'split', 'lib', 'k', 'rows', 'n_usable_spectra'])
    q.to_parquet(out, index=False)
    summ = dict(version=VERSION, created=now(), train_rows=n_rows, usable_rows_kept=int(len(tr)), structures_metric_keys=int(n_struct_all),
                queries=len(q), split=q.split.value_counts().to_dict(), k_dist=q.k.value_counts().sort_index().to_dict(),
                libs=q.lib.value_counts().to_dict(), usable_adducts=sorted(usable), train_sha256=sha(TRAIN), queries_sha256=sha(out),
                seconds=round(time.time() - t0, 1), script_sha256=sha(__file__))
    write_new(D / 'queries_summary.json', summ)
    print(json.dumps(summ, indent=1))


# ------------------------------------------------------------------------------------------------ features (workers)
_W = {}


def _winit():
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    ff, _ = load_modules()
    assert ff.HAVE_NUMBA and ff.warmup()
    cap = {}
    orig = ff.standardize

    def std_cap(m):           # records fragfeat's standardized mol; mol_tables strips its stereo in place right after
        r = orig(m)
        cap['m'] = r
        return r
    ff.standardize = std_cap
    _W.update(ff=ff, cap=cap, std=orig, gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048), fp={})


def _fp(s):
    c = _W['fp']
    v = c.get(s)
    if v is None and s not in c:
        from rdkit import Chem
        try:
            m = Chem.MolFromSmiles(s)
            v = _W['gen'].GetFingerprint(m) if m is not None else None
        except Exception:
            v = None
        if len(c) > 400000:
            c.clear()
        c[s] = v
    return v


def _feat(spec, qtab, smi):
    """fragfeat.featurize plus the standardized key it actually used (None if not featurizable)."""
    from rdkit import Chem
    _W['cap'].clear()
    try:
        f = _W['ff'].featurize(spec, qtab, smi)
    except Exception:
        return None, None, 'error'
    if f is None:
        return None, None, 'none'
    m = _W['cap'].get('m')
    return f, (Chem.MolToSmiles(m) if m is not None else None), 'ok'


def _work(items):
    from rdkit import DataStructs
    ff = _W['ff']
    out = []
    for it in items:
        t0 = time.perf_counter()
        st = dict(qkey=it['qkey'], status='', tried=0, feat_fail=0, dup=0, n_sim=0, n_rand=0, n_near=0)
        spec = ff.merge_spectra(it['spectra'])
        if spec is None or len(spec['mz']) < 3:
            st['status'] = 'few_peaks'
            out.append((st, None))
            continue
        qtab = ff.query_table(spec)
        f0, k0, s0 = _feat(spec, qtab, it['smiles'])
        if f0 is None or k0 is None:
            st['status'] = 'truth_' + s0
            out.append((st, None))
            continue
        rng = np.random.default_rng(khash(it['qkey'], SEED + 3))
        same = list(it['same'])
        tfp = _fp(it['smiles'])
        cfp = [_fp(s) for s in same]
        okc = [i for i, v in enumerate(cfp) if v is not None]
        sims = np.full(len(same), -1.0)
        if tfp is not None and okc:
            sims[okc] = DataStructs.BulkTanimotoSimilarity(tfp, [cfp[i] for i in okc])
        sim_order = [int(i) for i in np.argsort(-sims, kind='stable') if sims[i] >= 0]
        top = set(sim_order[:N_SIM * 2])
        rest = [i for i in range(len(same)) if i not in top]
        rest = [rest[i] for i in rng.permutation(len(rest))] if rest else []
        near = list(it['near'])
        near = [near[i] for i in rng.permutation(len(near))] if near else []
        seen = {k0}
        feats, keys, kinds = [f0], [k0], ['truth']

        def take(smiles_iter, want, kind, max_try):
            got = 0
            for s in smiles_iter:
                if got >= want or max_try <= 0:
                    break
                max_try -= 1
                st['tried'] += 1
                f, k, _s = _feat(spec, qtab, s)
                if f is None or k is None:
                    st['feat_fail'] += 1
                    continue
                if k in seen:
                    st['dup'] += 1
                    continue
                seen.add(k)
                feats.append(f); keys.append(k); kinds.append(kind)
                got += 1
            return got
        used = set()

        def gen(idx_list):
            for i in idx_list:
                if i not in used:
                    used.add(i)
                    yield same[i]
        st['n_sim'] = take(gen(sim_order), N_SIM, 'sim', N_SIM * 2)
        st['n_near'] = take(iter(near), N_NEAR, 'near', N_NEAR * 2)
        need_same = N_SAME + (N_NEAR - st['n_near']) - st['n_sim']
        st['n_rand'] = take(gen(rest + sim_order), need_same, 'rand', need_same * 2 + 2)
        nneg = len(feats) - 1
        if nneg < MIN_NEG:
            st['status'] = 'few_negatives'
            out.append((st, None))
            continue
        st['status'] = 'ok'
        st['n_cand'] = len(feats)
        st['n_peaks'] = int(len(spec['mz']))
        st['seconds'] = round(time.perf_counter() - t0, 4)
        out.append((st, dict(feats=feats, keys=keys, kinds=kinds)))
    return out


FIELDS = ('node_cat', 'node_x', 'edge', 'edge_cat', 'edge_x', 'peak_x')


def _flush(buf, path):
    d = {}
    fs = [f for g in buf for f in g['feats']]
    d['nn'] = np.array([f['node_cat'].shape[0] for f in fs], np.int32)
    d['ne'] = np.array([f['edge'].shape[0] for f in fs], np.int32)
    d['np_'] = np.array([f['peak_x'].shape[0] for f in fs], np.int32)
    d['qid'] = np.concatenate([np.full(len(g['feats']), g['qid'], np.int64) for g in buf])
    d['label'] = np.concatenate([np.array([1] + [0] * (len(g['feats']) - 1), np.float32) for g in buf])
    for k in FIELDS:
        d[k] = np.concatenate([f[k] for f in fs], 0)
    d['glob_x'] = np.stack([f['glob_x'] for f in fs]).astype(np.float32)
    tmp = Path(str(path) + '.tmp.npz')
    np.savez(tmp, **d)
    os.replace(tmp, path)
    return len(fs)


def _payloads(q, pool_smiles, pool_key, fidx, mass_order, mass_sorted, pool_formula, specs):
    for r in q.itertuples(index=False):
        rng = np.random.default_rng(khash(r.qkey, SEED + 4))
        cand = fidx.get(r.formula, np.zeros(0, np.int64))
        if len(cand):
            kk = pool_key[cand]
            cand = cand[(kk != r.qkey) & (kk != r.raw_ik14)]
        if len(cand) > N_SAME_CAP:
            cand = np.sort(rng.choice(cand, N_SAME_CAP, replace=False))
        lo, hi = np.searchsorted(mass_sorted, [r.mass - NEAR_DA, r.mass + NEAR_DA])
        near = mass_order[lo:hi]
        near = near[pool_formula[near] != r.formula] if len(near) else near
        if len(near):
            kk = pool_key[near]
            near = near[(kk != r.qkey) & (kk != r.raw_ik14)]
        if len(near) > N_NEAR_CAP:
            near = np.sort(rng.choice(near, N_NEAR_CAP, replace=False))
        yield dict(qkey=r.qkey, smiles=r.smiles, spectra=[specs[i] for i in r.rows],
                   same=[pool_smiles[i] for i in cand], near=[pool_smiles[i] for i in near])


def cmd_features(a):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    D = data_dir()
    od = D / 'feats' / a.tag
    if od.exists():
        raise SystemExit(f'{od} exists')
    od.mkdir(parents=True)
    t0 = time.time()
    q = pd.read_parquet(check_input(D / 'queries.parquet'))
    sel = []
    for split, n in (('train', a.n_train), ('val', a.n_val)):
        qs = q[q.split == split]
        if n and n < len(qs):
            qs = qs.iloc[np.sort(np.random.default_rng(SEED + (5 if split == 'train' else 6)).choice(len(qs), n, replace=False))]
        sel.append(qs)
    q = pd.concat(sel, ignore_index=True)
    pool = pd.read_parquet(check_input(D / 'pool.parquet'), columns=['key', 'smiles', 'formula', 'mass'])
    pool_smiles = pool.smiles.to_numpy(object)
    pool_key = pool.key.to_numpy(object)
    pool_formula = pool.formula.to_numpy(object)
    codes, uniq = pd.factorize(pool.formula)
    order = np.argsort(codes, kind='stable')
    bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    fidx = {f: order[bounds[i]:bounds[i + 1]] for i, f in enumerate(uniq)}
    mv = pool.mass.to_numpy(float)
    okm = np.flatnonzero(np.isfinite(mv))
    mass_order = okm[np.argsort(mv[okm], kind='stable')]
    mass_sorted = mv[mass_order]
    del pool
    print(f'[features] {len(q)} queries, pool {len(pool_smiles)} ({time.time() - t0:.0f}s)', flush=True)
    need = np.unique(np.concatenate([np.asarray(r, np.int64) for r in q.rows]))
    tb = pq.read_table(check_input(TRAIN), columns=['ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'ionization_mode', 'precursor_mz'])
    tb = tb.take(pa.array(need))
    specs = {}
    cols = {c: tb.column(c).to_pylist() for c in ('adduct', 'ionization_mode', 'precursor_mz')}
    mz, it = tb.column('ms2_mzs'), tb.column('ms2_normalized_intensities')
    for j, row in enumerate(need):
        specs[int(row)] = dict(mz=np.asarray(mz[j].as_py(), np.float64), it=np.asarray(it[j].as_py(), np.float64),
                               adduct=cols['adduct'][j], mode=1 if cols['ionization_mode'][j] == 'positive' else -1,
                               prec=float(cols['precursor_mz'][j]))
    del tb, mz, it
    print(f'[features] spectra loaded {len(specs)} ({time.time() - t0:.0f}s)', flush=True)
    for split in ('train', 'val'):
        qs = q[q.split == split].sort_values(['formula', 'qkey']).reset_index(drop=True)
        gen = _payloads(qs, pool_smiles, pool_key, fidx, mass_order, mass_sorted, pool_formula, specs)

        def chunks():
            c = []
            for p in gen:
                c.append(p)
                if len(c) == a.chunk:
                    yield c
                    c = []
            if c:
                yield c
        buf, metas, stats, shard, qid, ncand = [], [], [], 0, (0 if split == 'train' else 10_000_000), 0
        t1 = time.time()
        nchunk = 0
        with Pool(a.workers, initializer=_winit) as p:
            for res in p.imap(_work, chunks()):
                nchunk += 1
                for st, g in res:
                    st['split'] = split
                    stats.append(st)
                    if g is None:
                        continue
                    g['qid'] = qid
                    st['qid'] = qid
                    for k, kind in zip(g['keys'], g['kinds']):
                        metas.append((qid, kind, k))
                    buf.append(g)
                    qid += 1
                    if len(buf) >= a.shard_q:
                        ncand += _flush(buf, od / f'{split}_{shard:03d}.npz')
                        shard += 1
                        buf = []
                if nchunk % (a.workers * 4) == 0:
                    ok = sum(s['status'] == 'ok' for s in stats)
                    print(f'[features] {split} {len(stats)}/{len(qs)} ok {ok} ({time.time() - t1:.0f}s)', flush=True)
                    heartbeat(f'features {a.tag} {split} {len(stats)}/{len(qs)}')
        if buf:
            ncand += _flush(buf, od / f'{split}_{shard:03d}.npz')
            shard += 1
        pd.DataFrame(metas, columns=['qid', 'kind', 'ffkey']).to_parquet(od / f'{split}_cands.parquet', index=False)
        sdf = pd.DataFrame(stats)
        sdf.to_parquet(od / f'{split}_stats.parquet', index=False)
        okd = sdf[sdf.status == 'ok']
        print(json.dumps(dict(split=split, queries=len(sdf), status=sdf.status.value_counts().to_dict(), shards=shard, candidates=ncand,
                              mean_cand=round(float(okd.n_cand.mean()), 2) if len(okd) else None,
                              s_per_query=round(float(okd.seconds.mean()), 3) if len(okd) else None, wall=round(time.time() - t1, 1))), flush=True)
    files = sorted(od.glob('*.npz'))
    summ = dict(version=VERSION, created=now(), tag=a.tag, n_train_req=a.n_train, n_val_req=a.n_val,
                workers=a.workers, seconds=round(time.time() - t0, 1), files={f.name: dict(bytes=f.stat().st_size, sha256=sha(f)) for f in files},
                inputs={rel(p): sha(p) for p in (D / 'queries.parquet', D / 'pool.parquet', TRAIN)},
                params=dict(N_SAME_CAP=N_SAME_CAP, N_NEAR_CAP=N_NEAR_CAP, N_SIM=N_SIM, N_SAME=N_SAME, N_NEAR=N_NEAR, NEAR_DA=NEAR_DA,
                            MIN_NEG=MIN_NEG, SEED=SEED), script_sha256=sha(__file__))
    for split in ('train', 'val'):
        sdf = pd.read_parquet(od / f'{split}_stats.parquet')
        okd = sdf[sdf.status == 'ok']
        summ[split] = dict(queries=len(sdf), status=sdf.status.value_counts().to_dict(), kept=len(okd),
                           candidates=int(okd.n_cand.sum()), mean_cand=round(float(okd.n_cand.mean()), 2),
                           neg_kinds=dict(sim=int(okd.n_sim.sum()), rand=int(okd.n_rand.sum()), near=int(okd.n_near.sum())),
                           dup_skipped=int(sdf.dup.sum()), feat_fail=int(sdf.feat_fail.sum()),
                           s_per_query_mean=round(float(okd.seconds.mean()), 4))
    write_new(od / 'summary.json', summ)
    print(json.dumps({k: summ[k] for k in ('train', 'val', 'seconds')}, indent=1))


# ------------------------------------------------------------------------------------------------ verify
def cmd_verify(a):
    import pandas as pd
    D = data_dir()
    od = D / 'feats' / a.tag
    tr = pd.read_parquet(check_input(od / 'train_cands.parquet'))
    va = pd.read_parquet(check_input(od / 'val_cands.parquet'))
    q = pd.read_parquet(check_input(D / 'queries.parquet'), columns=['qkey', 'raw_ik14', 'split'])
    st = pd.concat([pd.read_parquet(od / f'{s}_stats.parquet') for s in ('train', 'val')]).rename(columns={'split': 'feat_split'})
    st = st[st.status == 'ok'].merge(q, on='qkey', how='left')
    trk = set(tr[tr.kind == 'truth'].ffkey)
    vak = set(va[va.kind == 'truth'].ffkey)
    res = dict(version=VERSION, created=now(), tag=a.tag,
               candidates=dict(train=len(tr), val=len(va)),
               val_truths=len(vak), val_truth_ffkey_in_train_truths=len(vak & trk),
               val_truth_ffkey_in_train_any=int(len(vak & set(tr.ffkey))),
               split_mismatch=int((st.feat_split != st.split).sum()),
               query_keys_shared_by_splits=int(len(set(st[st.feat_split == 'val'].qkey) & set(st[st.feat_split == 'train'].qkey))))
    write_new(od / 'verify.json', res)
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------ training (GPU)
def baselines(store):
    """Validation MRR of trivial rankers: random (expected), fragfeat explained-intensity shares (no learning)."""
    d = store.d
    out = {}
    n = (store.qend - store.qstart).astype(float)
    out['random_expected_mrr'] = float(np.mean([np.sum(1.0 / np.arange(1, int(k) + 1)) / k for k in n]))
    for name, col in (('share_le2', 1), ('sqrt_share_le2', 3), ('share_le1', 0)):
        rr = []
        for s, e in zip(store.qstart, store.qend):
            v = d['glob_x'][s:e, col]
            lab = d['label'][s:e]
            pv = v[lab == 1][0]
            rr.append(1.0 / (1 + np.sum((v >= pv) & (lab == 0))))
        out[name + '_mrr'] = float(np.mean(rr))
    return out


def evaluate(net, store, dev, bq=128, mask=None):
    import torch
    md = _MD['model']
    net.eval()
    ranks, losses = [], []
    idx = np.arange(store.nq) if mask is None else np.flatnonzero(mask)
    with torch.no_grad():
        for i in range(0, len(idx), bq):
            b = store.batch(idx[i:i + bq], dev)
            s = net(b)
            losses.append(float(md.listwise_loss(s, b['group'], b['label'], b['n_groups'])) * b['n_groups'])
            ranks.append(md.group_ranks(s, b['group'], b['label'], b['n_groups']).cpu().numpy())
    r = np.concatenate(ranks)
    net.train()
    return dict(mrr=float(np.mean(1.0 / r)), top1=float(np.mean(r == 1)), top3=float(np.mean(r <= 3)),
                loss=float(np.sum(losses) / len(r)), n=int(len(r)))


_MD = {}


def cmd_train(a):
    import torch
    out = root() / f'train_{a.tag}'
    if (out / 'best.pt').exists() or (out / 'train_log.jsonl').exists():
        raise SystemExit(f'{out} has a finished or running training')
    out.mkdir(parents=True, exist_ok=True)
    ff, md = load_modules()
    _MD['model'] = md
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu')
    mem_cap = None
    if dev.type == 'cuda':
        total = torch.cuda.get_device_properties(0).total_memory
        frac = min(1.0, a.gpu_mem_gb * (1 << 30) / total)
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        mem_cap = dict(gb=a.gpu_mem_gb, fraction=round(frac, 4), device_total_gb=round(total / (1 << 30), 2))
    od = data_dir() / 'feats' / a.tag
    t0 = time.time()
    tr = md.Store(sorted(str(check_input(p)) for p in od.glob('train_*.npz')))
    va = md.Store(sorted(str(check_input(p)) for p in od.glob('val_*.npz')))
    # validation queries whose truth (fragfeat key) is also a train truth are left out of the validation metric
    import pandas as pd
    tc = pd.read_parquet(check_input(od / 'train_cands.parquet'))
    vc = pd.read_parquet(check_input(od / 'val_cands.parquet'))
    vt = vc[vc.kind == 'truth'].set_index('qid').ffkey
    leak = set(vt[vt.isin(set(tc[tc.kind == 'truth'].ffkey))].index)
    vmask = np.array([int(qq) not in leak for qq in va.qids])
    mem = sum(v.nbytes for v in tr.d.values()) + sum(v.nbytes for v in va.d.values())
    info = dict(train_queries=int(tr.nq), train_cands=int(len(tr.d['qid'])), val_queries=int(va.nq), val_cands=int(len(va.d['qid'])),
                val_masked_leak=int((~vmask).sum()), store_bytes=int(mem), load_s=round(time.time() - t0, 1), device=str(dev),
                gpu=torch.cuda.get_device_name(0) if dev.type == 'cuda' else None, gpu_mem_cap=mem_cap)
    base = baselines(va)
    print('[train]', json.dumps(info), json.dumps(base), flush=True)
    net = md.FRNet(d=a.d, layers=a.layers, no_frag=False).to(dev)
    n_params = int(sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_ep = (tr.nq + a.bq - 1) // a.bq
    total = steps_per_ep * a.epochs
    warm = min(a.warmup, total // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(1.0, s / total)))))
    args = dict(gpu=0, tag=f'clean_v1:{a.tag}', no_frag=False, epochs=a.epochs, d=a.d, layers=a.layers, bq=a.bq, lr=a.lr, wd=a.wd,
                seed=a.seed, warmup=warm, trainer='fr_train_clean_v1.py', trainer_version=VERSION)
    prov = dict(version=VERSION, item='H-A-111 s3b', created=now(), args=args, info=info, val_baselines=base,
                n_params=n_params, versions=versions(), script_sha256=sha(__file__), modules={n: sha(code_dir() / n) for n in PIN},
                data_summary_sha256=sha(od / 'summary.json'), data_files={p.name: sha(p) for p in sorted(od.glob('*.npz'))},
                inputs={rel(p): sha(p) for p in (data_dir() / 'queries.parquet', data_dir() / 'pool.parquet')},
                whitelist={rel(p): s for p, s in WHITELIST.items()},
                determinism='seeded (torch, numpy, per-epoch permutation); CUDA index_add_ atomics and TF32 make runs close but not bit-identical')
    write_new(out / 'provenance.json', prov)
    log = (out / 'train_log.jsonl').open('x', encoding='utf-8', newline='\n')

    def emit(obj):
        log.write(json.dumps(obj) + '\n'); log.flush()
        print('[train]', json.dumps(obj), flush=True)
    emit(dict(event='start', time=now(), **info, val_baselines=base, steps_per_epoch=steps_per_ep, total_steps=total, n_params=n_params))
    best, best_ep, step = -1.0, -1, 0
    ev0 = evaluate(net, va, dev, mask=vmask)
    emit(dict(event='val', ep=0, step=0, **ev0))
    rng = np.random.default_rng(a.seed)
    sub_train = np.sort(rng.choice(tr.nq, min(3000, tr.nq), replace=False))
    tmask = np.zeros(tr.nq, bool); tmask[sub_train] = True
    gpu_t0 = time.time()
    for ep in range(1, a.epochs + 1):
        perm = np.random.default_rng(a.seed * 1000 + ep).permutation(tr.nq)
        batches = [perm[i:i + a.bq] for i in range(0, tr.nq, a.bq)]
        qd = _queue.Queue(maxsize=6)

        def producer():
            for bsel in batches:
                qd.put(tr.batch(bsel, dev))
            qd.put(None)
        th = threading.Thread(target=producer, daemon=True)
        th.start()
        te, ls, ns = time.time(), 0.0, 0
        while True:
            b = qd.get()
            if b is None:
                break
            s = net(b)
            loss = md.listwise_loss(s, b['group'], b['label'], b['n_groups'])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
            opt.step(); sched.step(); step += 1
            ls += float(loss) * b['n_groups']; ns += b['n_groups']
            if step % a.log_every == 0:
                emit(dict(event='step', ep=ep, step=step, loss=round(ls / ns, 5), lr=opt.param_groups[0]['lr'], gnorm=round(float(gn), 3),
                          steps_s=round(a.log_every / max(1e-9, time.time() - te), 2)))
                heartbeat(f'train {a.tag} ep {ep} step {step}/{total}')
                te = time.time()
        th.join()
        ev = evaluate(net, va, dev, mask=vmask)
        evt = evaluate(net, tr, dev, mask=tmask)
        peak = round(torch.cuda.max_memory_allocated() / (1 << 30), 3) if dev.type == 'cuda' else None
        emit(dict(event='val', ep=ep, step=step, train_loss=round(ls / max(ns, 1), 5), **ev,
                  train_sub_mrr=round(evt['mrr'], 5), elapsed_s=round(time.time() - gpu_t0, 1), gpu_peak_alloc_gb=peak))
        ck = dict(state={k: v.detach().cpu() for k, v in net.state_dict().items()}, args=args, ep=ep)
        torch.save(ck, out / 'last.pt')
        if ev['mrr'] > best:
            best, best_ep = ev['mrr'], ep
            torch.save(ck, out / 'best.pt.tmp')
            os.replace(out / 'best.pt.tmp', out / 'best.pt')
        if (root() / 'STOP').exists():
            emit(dict(event='stopped_by_file', ep=ep))
            break
    gpu_s = time.time() - gpu_t0
    # reload check: the saved best checkpoint loads with weights_only and reproduces the validation number
    ck = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
    net2 = md.FRNet(d=int(ck['args']['d']), layers=int(ck['args']['layers']), no_frag=bool(ck['args']['no_frag']))
    net2.load_state_dict(ck['state']); net2.to(dev)
    ev_re = evaluate(net2, va, dev, mask=vmask)
    res = dict(event='done', time=now(), best_ep=best_ep, best_val_mrr=best, reload_val_mrr=ev_re['mrr'], train_seconds=round(gpu_s, 1),
               best_sha256=sha(out / 'best.pt'), best_bytes=(out / 'best.pt').stat().st_size, last_sha256=sha(out / 'last.pt'),
               gpu_peak_alloc_gb=round(torch.cuda.max_memory_allocated() / (1 << 30), 3) if dev.type == 'cuda' else None)
    emit(res)
    log.close()
    write_new(out / 'result.json', dict(version=VERSION, item='H-A-111 s3b', **res, val_baselines=base, info=info, args=args))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='output root (data/, train_<tag>/, code/ are written below it)')
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('pool'); p.add_argument('--workers', type=int, default=6)
    sp.add_parser('queries')
    f = sp.add_parser('features'); f.add_argument('--tag', required=True); f.add_argument('--n-train', type=int, default=0)
    f.add_argument('--n-val', type=int, default=0); f.add_argument('--workers', type=int, default=6)
    f.add_argument('--chunk', type=int, default=64); f.add_argument('--shard-q', type=int, default=8000)
    v = sp.add_parser('verify'); v.add_argument('--tag', required=True)
    t = sp.add_parser('train'); t.add_argument('--tag', required=True)
    t.add_argument('--epochs', type=int, default=12); t.add_argument('--bq', type=int, default=64); t.add_argument('--lr', type=float, default=5e-4)
    t.add_argument('--wd', type=float, default=1e-4); t.add_argument('--d', type=int, default=128); t.add_argument('--layers', type=int, default=5)
    t.add_argument('--seed', type=int, default=SEED); t.add_argument('--warmup', type=int, default=500); t.add_argument('--clip', type=float, default=1.0)
    t.add_argument('--log-every', type=int, default=200); t.add_argument('--cpu', action='store_true')
    t.add_argument('--gpu-mem-gb', type=float, default=5.5)
    a = ap.parse_args()
    os.environ[ROOT_ENV] = str(Path(a.root).resolve())
    root().mkdir(parents=True, exist_ok=True)
    if getattr(a, 'workers', 0):
        assert a.workers <= 6, 'CPU limit for this work: 6 processes'
    dict(pool=cmd_pool, queries=cmd_queries, features=cmd_features, verify=cmd_verify, train=cmd_train)[a.cmd](a)


if __name__ == '__main__':
    main()
