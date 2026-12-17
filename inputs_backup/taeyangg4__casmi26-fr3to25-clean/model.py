"""FR re-ranker: graph network over the fragment-annotated candidate + transformer over the annotated peaks.

score(candidate | spectrum) = head([graph readout, peak readout, global features])
Plain PyTorch (no torch_geometric), so the Kaggle kernel needs nothing beyond torch.
"""
import numpy as np
import torch
import torch.nn as nn

NODE_CARD = (10, 6, 4, 2, 2, 3)
EDGE_CARD = (4, 2, 2)


class GINE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.norm = nn.LayerNorm(d)
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, h, src, dst, e):
        msg = torch.relu(h[src] + e)
        agg = torch.zeros_like(h).index_add_(0, dst, msg)
        return self.norm(h + self.mlp((1 + self.eps) * h + agg))


class FRNet(nn.Module):
    def __init__(self, d=128, layers=5, peak_layers=2, no_frag=False):
        super().__init__()
        self.no_frag = no_frag
        self.node_emb = nn.ModuleList([nn.Embedding(c, d) for c in NODE_CARD])
        self.edge_emb = nn.ModuleList([nn.Embedding(c, d) for c in EDGE_CARD])
        self.node_lin = nn.Linear(4, d)
        self.edge_lin = nn.Linear(4, d)
        self.gnn = nn.ModuleList([GINE(d) for _ in range(layers)])
        self.peak_in = nn.Sequential(nn.Linear(7, d), nn.GELU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.peak_tf = nn.TransformerEncoder(enc, peak_layers)
        self.glob = nn.Sequential(nn.Linear(12, 64), nn.GELU())
        self.head = nn.Sequential(nn.Linear(3 * d + d + 64, 2 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * d, 1))

    def forward(self, b):
        node_x, edge_x, peak_x, glob_x = b['node_x'], b['edge_x'], b['peak_x'], b['glob_x']
        if self.no_frag:   # ablation: structure only (no fragment annotation, peaks keep only m/z & intensity)
            node_x = torch.zeros_like(node_x); edge_x = torch.zeros_like(edge_x)
            peak_x = torch.cat([peak_x[..., :3], torch.zeros_like(peak_x[..., 3:6]), peak_x[..., 6:]], -1)
            glob_x = torch.cat([torch.zeros_like(glob_x[:, :7]), glob_x[:, 7:]], 1)
        h = self.node_lin(node_x)
        for i, emb in enumerate(self.node_emb):
            h = h + emb(b['node_cat'][:, i])
        e = self.edge_lin(edge_x)
        for i, emb in enumerate(self.edge_emb):
            e = e + emb(b['edge_cat'][:, i])
        src = torch.cat([b['edge'][:, 0], b['edge'][:, 1]]); dst = torch.cat([b['edge'][:, 1], b['edge'][:, 0]])
        e2 = torch.cat([e, e])
        for layer in self.gnn:
            h = layer(h, src, dst, e2)
        g = b['graph']; ng = b['n_graphs']
        cnt = torch.zeros(ng, device=h.device).index_add_(0, g, torch.ones_like(g, dtype=h.dtype)).clamp_min(1)
        hsum = torch.zeros(ng, h.shape[1], device=h.device).index_add_(0, g, h)
        hmax = torch.full((ng, h.shape[1]), -1e4, device=h.device).index_reduce_(0, g, h, 'amax')
        w = node_x[:, 0:2].sum(1, keepdim=True)                       # intensity-weighted pooling over explaining atoms
        hw = torch.zeros(ng, h.shape[1], device=h.device).index_add_(0, g, h * w)
        wsum = torch.zeros(ng, 1, device=h.device).index_add_(0, g, w).clamp_min(1e-3)
        gr = torch.cat([hsum / cnt[:, None], hmax, hw / wsum], 1)
        p = self.peak_tf(self.peak_in(peak_x), src_key_padding_mask=~b['peak_mask'])
        pm = b['peak_mask'].unsqueeze(-1).to(p.dtype)
        pr = (p * pm * peak_x[..., 1:2]).sum(1) / (pm * peak_x[..., 1:2]).sum(1).clamp_min(1e-3)
        return self.head(torch.cat([gr, pr, self.glob(glob_x)], 1)).squeeze(1)


class Store:
    """All shards of one split in memory, with fast per-query batching."""

    def __init__(self, files):
        parts = [dict(np.load(f)) for f in files]
        self.d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        d = self.d
        self.no = np.concatenate([[0], np.cumsum(d['nn'])]); self.eo = np.concatenate([[0], np.cumsum(d['ne'])])
        self.po = np.concatenate([[0], np.cumsum(d['np_'])])
        q = d['qid']
        brk = np.flatnonzero(np.diff(q)) + 1
        self.qstart = np.concatenate([[0], brk]); self.qend = np.concatenate([brk, [len(q)]])
        self.qids = q[self.qstart]
        self.nq = len(self.qstart)

    @staticmethod
    def _ranges(starts, lens):
        tot = int(lens.sum())
        off = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
        return np.arange(tot) + off

    def batch(self, qsel, device):
        d = self.d
        cands = np.concatenate([np.arange(self.qstart[i], self.qend[i]) for i in qsel])
        group = np.concatenate([np.full(self.qend[i] - self.qstart[i], j) for j, i in enumerate(qsel)])
        nn_, ne, npk = d['nn'][cands], d['ne'][cands], d['np_'][cands]
        ni = self._ranges(self.no[cands], nn_); ei = self._ranges(self.eo[cands], ne); pi = self._ranges(self.po[cands], npk)
        node_shift = np.concatenate([[0], np.cumsum(nn_)[:-1]])
        edge = d['edge'][ei].astype(np.int64) + np.repeat(node_shift, ne)[:, None]
        P = int(npk.max())
        peak = np.zeros((len(cands), P, 7), np.float32); mask = np.zeros((len(cands), P), bool)
        rr = np.repeat(np.arange(len(cands)), npk); cc = np.arange(len(pi)) - np.repeat(np.concatenate([[0], np.cumsum(npk)[:-1]]), npk)
        peak[rr, cc] = d['peak_x'][pi]; mask[rr, cc] = True
        t = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a)).to(device, dt, non_blocking=True)
        return dict(node_cat=t(d['node_cat'][ni], torch.long), node_x=t(d['node_x'][ni]), edge=t(edge, torch.long),
                    edge_cat=t(d['edge_cat'][ei], torch.long), edge_x=t(d['edge_x'][ei]), peak_x=t(peak),
                    peak_mask=t(mask, torch.bool), glob_x=t(d['glob_x'][cands]),
                    graph=t(np.repeat(np.arange(len(cands)), nn_), torch.long), n_graphs=len(cands),
                    group=t(group, torch.long), label=t(d['label'][cands]), n_groups=len(qsel))


def listwise_loss(s, group, label, n_groups):
    mx = torch.full((n_groups,), -1e9, device=s.device).index_reduce_(0, group, s, 'amax')
    ex = torch.zeros(n_groups, device=s.device).index_add_(0, group, torch.exp(s - mx[group]))
    lse = mx + torch.log(ex)
    pos = torch.zeros(n_groups, device=s.device).index_add_(0, group, s * label)
    return (lse - pos).mean()


def group_ranks(s, group, label, n_groups):
    """rank of the positive within its group (1 = best), ties counted pessimistically."""
    ps = torch.zeros(n_groups, device=s.device).index_add_(0, group, s * label)
    better = torch.zeros(n_groups, device=s.device).index_add_(0, group, ((s >= ps[group]) & (label == 0)).float())
    return better + 1
