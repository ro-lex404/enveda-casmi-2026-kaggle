"""Fragment-annotated molecular graphs for the learned isomer re-ranker (FR model).

For one query (a molecule's merged MS/MS peaks) and one candidate SMILES we enumerate every connected piece left after
removing 1 or 2 bonds of the heavy-atom graph (implicit H stay on their atom), and match each piece's neutral mass
against every peak for all charge carriers the precursor adduct allows and H shifts -2..+3. The result is a graph whose
atoms and bonds carry how much intensity they help explain, plus a per-peak table of which peaks are explained:

  node_cat  int8  (n, 6)   element, degree, total H, aromatic, in ring, formal-charge sign
  node_x    f32   (n, 4)   max matched peak intensity of 1-cut / 2-cut pieces containing the atom, sqrt versions
  edge      int16 (m, 2)   bond endpoints
  edge_cat  int8  (m, 3)   bond type, in ring, conjugated
  edge_x    f32   (m, 4)   max matched peak intensity of pieces made by cutting this bond (1-cut, 2-cut) + sqrt versions
  peak_x    f32   (p, 7)   m/z / M, intensity, sqrt intensity, explained by <=1 cut, only by 2 cuts, min |dh| / 3, negative mode
  glob_x    f32   (12,)    explained intensity shares and counts (see GLOB_NAMES)

Everything is deterministic and depends only on the spectrum and the SMILES, so the same code runs offline and in the
Kaggle kernel.
"""
from __future__ import annotations

import numpy as np

AMU = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.9949146196, 'P': 30.97376163,
       'S': 31.97207100, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
       'Na': 22.9897692809, 'K': 38.96370668, 'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213}
H = AMU['H']
E = 0.00054857990
PROTON = H - E
NH4 = AMU['N'] + 4 * H
FORMATE = AMU['C'] + 2 * H + 2 * AMU['O']
CARRIERS = {
    '[M+H]+': (PROTON,), '[M-H2O+H]+': (PROTON,), '[M-2H2O+H]+': (PROTON,), '[M+H-H2O]+': (PROTON,),
    '[M+NH4]+': (PROTON, NH4 - E), '[M+Na]+': (PROTON, AMU['Na'] - E), '[M+K]+': (PROTON, AMU['K'] - E),
    '[M-H]-': (-PROTON,), '[M-H2O-H]-': (-PROTON,), '[M+CH2O2-H]-': (-PROTON, FORMATE - PROTON),
    '[M+Cl]-': (-PROTON, AMU['Cl'] + E),
}
USABLE_ADDUCTS = set(CARRIERS)
DH = np.arange(-2, 4)
TOL = 0.005
MAX_PEAKS = 48
MAX_BONDS_2 = 110
ELEMS = ['C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I']
GLOB_NAMES = ['share_le1', 'share_le2', 'sqrt_share_le1', 'sqrt_share_le2', 'top5_le2', 'top10_le2', 'n_unexpl_top10',
              'n_peaks', 'n_heavy', 'n_bonds', 'only1cut', 'neg_mode']


# ---------------------------------------------------------------------------------------------------------------
# spectrum side
# ---------------------------------------------------------------------------------------------------------------
def _carriers(adduct, mode):
    c = CARRIERS.get(adduct)
    if c is not None:
        return c
    if isinstance(adduct, str) and adduct.endswith('-'):
        return (-PROTON,)
    if isinstance(adduct, str) and adduct.endswith('+'):
        return (PROTON,)
    return (PROTON,) if mode > 0 else (-PROTON,)


def merge_spectra(spectra):
    """Merge a molecule's spectra into one peak table.

    spectra: list of dicts mz, it (base peak = 1), adduct, mode (+1/-1), prec.
    Peaks of the same ionization mode within TOL are merged (intensity = mean over that mode's spectra, absent = 0).
    Peaks within 0.5 Da of or above the precursor are dropped (they are the intact ion, not fragments). Keeps the
    MAX_PEAKS most intense. Returns dict mz, it, neg (bool), carriers per mode, M (neutral mass estimate) or None.
    """
    out_mz, out_it, out_neg = [], [], []
    carriers = {1: set(), -1: set()}
    M = None
    for mode in (1, -1):
        ss = [s for s in spectra if s['mode'] == mode]
        if not ss:
            continue
        mzs, its = [], []
        for s in ss:
            mz = np.asarray(s['mz'], np.float64).ravel(); it = np.asarray(s['it'], np.float64).ravel()
            k = min(len(mz), len(it)); mz, it = mz[:k], it[:k]
            ok = np.isfinite(mz) & np.isfinite(it) & (it > 0.005) & (mz < float(s['prec']) - 0.5)
            mz, it = mz[ok], it[ok]
            if len(it):
                it = it / it.max()
            mzs.append(mz); its.append(it)
            carriers[mode].update(_carriers(s['adduct'], mode))
        mz = np.concatenate(mzs); it = np.concatenate(its)
        if len(mz) == 0:
            continue
        o = np.argsort(mz); mz, it = mz[o], it[o]
        grp = np.concatenate([[0], np.cumsum(np.diff(mz) > TOL)])
        gm = np.bincount(grp, weights=mz * it) / np.maximum(np.bincount(grp, weights=it), 1e-12)
        gi = np.bincount(grp, weights=it) / len(ss)
        out_mz.append(gm); out_it.append(gi); out_neg.append(np.full(len(gm), mode < 0))
    if not out_mz:
        return None
    mz = np.concatenate(out_mz); it = np.concatenate(out_it); neg = np.concatenate(out_neg)
    o = np.argsort(-it)[:MAX_PEAKS]
    mz, it, neg = mz[o], it[o], neg[o]
    it = it / it.max()
    return dict(mz=mz, it=it, neg=neg, carriers={k: tuple(sorted(v)) for k, v in carriers.items()})


def query_table(spec):
    """Sorted neutral masses each peak would correspond to: arrays q, peak index, |dh|."""
    q, pi, dh = [], [], []
    for p in range(len(spec['mz'])):
        mode = -1 if spec['neg'][p] else 1
        for car in spec['carriers'][mode]:
            for d in DH:
                q.append(spec['mz'][p] - car - d * H); pi.append(p); dh.append(abs(d))
    q = np.asarray(q, np.float64); pi = np.asarray(pi, np.int64); dh = np.asarray(dh, np.int64)
    o = np.argsort(q)
    return q[o], pi[o], dh[o]


# ---------------------------------------------------------------------------------------------------------------
# fragment matching kernel
# ---------------------------------------------------------------------------------------------------------------
def _find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def _cut(n, w, ea, eb, removed, parent, acc, root_hit, q, qp, qdh, pit, k, node_f, edge_f, peak_lvl, peak_dh, cut_list, ncut):
    for a in range(n):
        parent[a] = a
        acc[a] = 0.0
    ncomp = n
    for e in range(ea.shape[0]):
        if removed[e]:
            continue
        ra = _find(parent, ea[e]); rb = _find(parent, eb[e])
        if ra != rb:
            parent[ra] = rb
            ncomp -= 1
    if ncomp < 2:
        return
    for a in range(n):
        acc[_find(parent, a)] += w[a]
    best_cut = 0.0
    for a in range(n):
        root_hit[a] = 0.0
        if parent[a] == a:
            m = acc[a]
            lo = np.searchsorted(q, m - 0.005)
            best = 0.0
            j = lo
            while j < q.shape[0] and q[j] <= m + 0.005:
                p = qp[j]
                if pit[p] > best:
                    best = pit[p]
                if peak_lvl[p] == 0 or peak_lvl[p] > k:
                    peak_lvl[p] = k
                    peak_dh[p] = qdh[j]
                elif peak_lvl[p] == k and qdh[j] < peak_dh[p]:
                    peak_dh[p] = qdh[j]
                j += 1
            root_hit[a] = best
            if best > best_cut:
                best_cut = best
    if best_cut <= 0.0:
        return
    for a in range(n):
        v = root_hit[_find(parent, a)]   # the root, not parent[a] (v1 bug: order-dependent attribution)
        if v > node_f[a, k - 1]:
            node_f[a, k - 1] = v
    for c in range(ncut):
        e = cut_list[c]
        if best_cut > edge_f[e, k - 1]:
            edge_f[e, k - 1] = best_cut


def _annotate(n, w, ea, eb, q, qp, qdh, pit, npk, max2):
    nb = ea.shape[0]
    node_f = np.zeros((n, 2), np.float64)
    edge_f = np.zeros((nb, 2), np.float64)
    peak_lvl = np.zeros(npk, np.int64)
    peak_dh = np.zeros(npk, np.int64)
    parent = np.empty(n, np.int64); acc = np.empty(n, np.float64); root_hit = np.empty(n, np.float64)
    removed = np.zeros(nb, np.bool_)
    cut_list = np.zeros(2, np.int64)
    for i in range(nb):
        removed[i] = True
        cut_list[0] = i
        _cut(n, w, ea, eb, removed, parent, acc, root_hit, q, qp, qdh, pit, 1, node_f, edge_f, peak_lvl, peak_dh, cut_list, 1)
        if max2:
            for j in range(i + 1, nb):
                removed[j] = True
                cut_list[1] = j
                _cut(n, w, ea, eb, removed, parent, acc, root_hit, q, qp, qdh, pit, 2, node_f, edge_f, peak_lvl, peak_dh, cut_list, 2)
                removed[j] = False
        removed[i] = False
    return node_f, edge_f, peak_lvl, peak_dh


try:
    from numba import njit
    _find = njit(cache=True, nogil=True)(_find)
    _cut = njit(cache=True, nogil=True)(_cut)
    _annotate = njit(cache=True, nogil=True)(_annotate)
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False


# ---------------------------------------------------------------------------------------------------------------
# molecule side
# ---------------------------------------------------------------------------------------------------------------
_BT = {1.0: 0, 2.0: 1, 3.0: 2, 1.5: 3}
_STD = {}


def standardize(m):
    """Source-independent form: neutralized charges + RDKit canonical tautomer (so a candidate's features do not depend
    on which database its SMILES came from; without this the model learns the truth's SMILES style)."""
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if not _STD:
        t = rdMolStandardize.TautomerEnumerator(); t.SetMaxTautomers(64); t.SetMaxTransforms(256)
        _STD['t'] = t; _STD['u'] = rdMolStandardize.Uncharger()
    try:
        m = _STD['u'].uncharge(m)
        return _STD['t'].Canonicalize(m)
    except Exception:
        return m


def mol_tables(smi):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    try:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
    except Exception:
        m = None
    if m is None or m.GetNumAtoms() == 0 or m.GetNumAtoms() > 150:
        return None
    m = standardize(m)
    if m is None:
        return None
    # canonical atom order: features must not depend on how the input SMILES happened to number the atoms
    # (round trip through canonical SMILES without stereo: canonical atom AND bond order)
    Chem.RemoveStereochemistry(m)
    m = Chem.MolFromSmiles(Chem.MolToSmiles(m))
    if m is None:
        return None
    pt = Chem.GetPeriodicTable()
    n = m.GetNumAtoms()
    w = np.empty(n, np.float64)
    cat = np.zeros((n, 6), np.int8)
    for a in m.GetAtoms():
        s = a.GetSymbol(); i = a.GetIdx()
        am = AMU.get(s)
        if am is None:
            am = pt.GetMostCommonIsotopeMass(s)
        hs = a.GetTotalNumHs()
        w[i] = am + hs * H
        fc = a.GetFormalCharge()
        cat[i] = (ELEMS.index(s) + 1 if s in ELEMS else 0, min(a.GetDegree(), 5), min(hs, 3), int(a.GetIsAromatic()),
                  int(a.IsInRing()), 0 if fc == 0 else (1 if fc > 0 else 2))
    bonds = list(m.GetBonds())
    ea = np.array([b.GetBeginAtomIdx() for b in bonds], np.int64)
    eb = np.array([b.GetEndAtomIdx() for b in bonds], np.int64)
    ecat = np.array([(_BT.get(b.GetBondTypeAsDouble(), 0), int(b.IsInRing()), int(b.GetIsConjugated())) for b in bonds],
                    np.int8).reshape(-1, 3)
    return w, ea, eb, cat, ecat


def featurize(spec, qtab, smi):
    """One candidate -> dict of arrays (see module doc) or None if the SMILES does not parse."""
    t = mol_tables(smi)
    if t is None:
        return None
    w, ea, eb, cat, ecat = t
    q, qp, qdh = qtab
    pit = spec['it'].astype(np.float64)
    npk = len(pit)
    node_f, edge_f, lvl, pdh = _annotate(len(w), w, ea, eb, q, qp, qdh, pit, npk, len(ea) <= MAX_BONDS_2)
    M = w.sum()
    le1 = (lvl == 1); le2 = (lvl >= 1)
    tot = pit.sum(); stot = np.sqrt(pit).sum()
    order = np.argsort(-pit)
    glob = np.array([pit[le1].sum() / tot, pit[le2].sum() / tot, np.sqrt(pit[le1]).sum() / stot, np.sqrt(pit[le2]).sum() / stot,
                     le2[order[:5]].mean(), le2[order[:10]].mean(), (~le2[order[:10]]).sum() / 10.0,
                     npk / MAX_PEAKS, len(w) / 50.0, len(ea) / 50.0, float(len(ea) > MAX_BONDS_2), spec['neg'].mean()], np.float32)
    peak_x = np.stack([spec['mz'] / M, pit, np.sqrt(pit), le1, (lvl == 2), np.where(le2, pdh, 3) / 3.0, spec['neg']], 1).astype(np.float32)
    node_x = np.concatenate([node_f, np.sqrt(node_f)], 1).astype(np.float32)
    edge_x = np.concatenate([edge_f, np.sqrt(edge_f)], 1).astype(np.float32)
    return dict(node_cat=cat, node_x=node_x, edge=np.stack([ea, eb], 1).astype(np.int16), edge_cat=ecat, edge_x=edge_x,
                peak_x=peak_x, glob_x=glob)


def warmup():
    spec = dict(mz=np.array([77.04, 105.03]), it=np.array([1.0, 0.5]), neg=np.array([False, False]), carriers={1: (PROTON,), -1: ()})
    return featurize(spec, query_table(spec), 'CCOC(=O)c1ccccc1O') is not None
