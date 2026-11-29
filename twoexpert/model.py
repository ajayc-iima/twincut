"""The forward expert: a graph network that gives every fragment hypothesis its own rate.

For a spectrum under acquisition condition c and a candidate structure, each hypothesis a has log rate

    log r_a(c) = T[c, kind_a] + u_c . b_a,        b_a = MLP([h_retained, h_lost, kind embedding])

where h are atom embeddings from four GINE layers and T is a kind-level rate table (twoexpert.ratetable). Two-bond
tokens get their own table T2 and condition vector v_c, and describe both cuts by summing the atom embeddings on
each side. The rates are normalised over all hypotheses lighter than the precursor window, so each candidate defines
a proper mixture density over fragment masses. Each peak j then has density

    f_j = beta_c + (1 - beta_c) * sum_a softmax(log r)_a * N(m_j; mass_a, sigma_j) / U(window)

(beta_c = background share for unexplained peaks), and the candidate's score is sum_j w_j log f_j with
w_j = sqrt intensity, normalised. For [M+Na]+ spectra the density mixes two charge carriers with weight pi_c.
The score is a log-likelihood ratio against a uniform background, so it is comparable across candidates.
"""
import math

import numpy as np

HIDDEN = 96
LAYERS = 4
D = 8
KINDS = 30
KINDS2 = 30
CONDITIONS = 20
TWO_BOND_INIT = -2.  # two-bond kinds start 2 nats below the condition's median single-bond log rate


def build(logbase, bglogit, two_bond=False):
    import torch
    from torch import nn

    class GINE(nn.Module):
        def __init__(self, h):
            super().__init__()
            self.bond = nn.Embedding(4 * 2 * 2, h)
            self.mlp = nn.Sequential(nn.Linear(h, 2 * h), nn.SiLU(), nn.Linear(2 * h, h))
            self.norm = nn.LayerNorm(h)

        def forward(self, x, src, dst, bond):
            msg = torch.relu(x[src] + self.bond(bond))
            agg = torch.zeros_like(x).index_add_(0, dst, msg)
            return self.norm(x + self.mlp(x + agg))

    class ForwardModel(nn.Module):
        def __init__(self):
            super().__init__()
            h = HIDDEN
            self.two_bond = two_bond
            self.embed = nn.ModuleList([nn.Embedding(n, h) for n in (13, 2, 2, 7, 5, 8, 8, 3)])
            self.layers = nn.ModuleList([GINE(h) for _ in range(LAYERS)])
            self.kind = nn.Embedding(KINDS, 32)
            self.hyp = nn.Sequential(nn.Linear(2 * h + 32, h), nn.SiLU(), nn.Linear(h, D))
            self.cond = nn.Embedding(CONDITIONS, 16)
            self.u = nn.Linear(16, D, bias=False)
            self.u2 = nn.Linear(16, D, bias=False)
            nn.init.zeros_(self.u.weight)
            nn.init.zeros_(self.u2.weight)
            self.logbase = nn.Parameter(torch.as_tensor(logbase))
            self.bglogit = nn.Parameter(torch.as_tensor(bglogit))
            self.pilogit = nn.Parameter(torch.full((CONDITIONS,), math.log(.75 / .25)))
            if two_bond:
                self.kind2 = nn.Embedding(KINDS2, 32)
                self.hyp2 = nn.Sequential(nn.Linear(2 * h + 32, h), nn.SiLU(), nn.Linear(h, D))
                self.v = nn.Linear(16, D, bias=False)
                self.v2 = nn.Linear(16, D, bias=False)
                nn.init.zeros_(self.v.weight)
                nn.init.zeros_(self.v2.weight)
                lb = torch.as_tensor(logbase)
                self.logbase2 = nn.Parameter((lb.median(1).values + TWO_BOND_INIT)[:, None].repeat(1, KINDS2).clone())

        def atoms(self, atom, src, dst, bond):
            x = sum(e(atom[:, i].long()) for i, e in enumerate(self.embed))
            b = (bond[:, 0].long() * 2 + bond[:, 1].long()) * 2 + bond[:, 2].long()
            for layer in self.layers:
                x = layer(x, src, dst, b)
            return x

        def basis(self, x, ret, lost, kind):
            return self.hyp(torch.cat([x[ret], x[lost], self.kind(kind.long())], 1))

        def pair_basis(self, x, a, kind):
            return self.hyp2(torch.cat([x[a[:, 0]] + x[a[:, 2]], x[a[:, 1]] + x[a[:, 3]], self.kind2(kind.long())], 1))

        def condition_terms(self):
            e = self.cond.weight
            return self.u(e), self.u2(e), self.pilogit.sigmoid(), self.bglogit.sigmoid()

    return ForwardModel()


def load(path, rate_table, seed, two_bond):
    """A trained model; rate_table = np.load(models/rate_table.npz)."""
    import torch
    m = build(rate_table[f"logbase_{seed}"], rate_table[f"bglogit_{seed}"], two_bond)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()


class Batcher:
    """Assembles graph and match tensors for a set of pairs of a pair bundle (twoexpert.matching.pair_bundle)."""

    def __init__(self, bundle, lib, pairs=None, device="cpu"):
        import torch
        self.t = torch
        self.b, self.lib, self.pl, self.dev = bundle, lib, pairs, torch.device(device)
        self.weight = torch.as_tensor(bundle["weight"], device=self.dev)
        self.c = torch.as_tensor(bundle["c"], device=self.dev)
        if "key" not in bundle:
            key = bundle["spec"] * bundle["n_mol"] + bundle["mol"]
            order = np.argsort(key)
            bundle["key"], bundle["pair_order"] = key[order], order

    def pairs(self, spec, mol):
        key = spec * self.b["n_mol"] + mol
        pos = self.b["key"].searchsorted(key)
        assert np.array_equal(self.b["key"][pos], key)
        return self.b["pair_order"][pos]

    def tensors(self, pid):
        t, b, lib, dev = self.t, self.b, self.lib, self.dev
        T = lambda x: t.as_tensor(np.ascontiguousarray(x), device=dev)
        cat = lambda parts: np.concatenate(parts) if len(parts) and sum(map(len, parts)) else np.zeros(0, np.int64)
        mols, inv = np.unique(b["mol"][pid], return_inverse=True)
        a0, a1 = lib.atom_off[mols], lib.atom_off[mols + 1]
        e0, e1 = lib.edge_off[mols], lib.edge_off[mols + 1]
        h0, h1 = lib.hyp[mols], lib.hyp[mols + 1]
        abase = np.r_[0, np.cumsum(a1 - a0)][:-1]
        hbase = np.r_[0, np.cumsum(h1 - h0)][:-1]
        aidx = cat([np.arange(x, y) for x, y in zip(a0, a1)])
        eidx = cat([np.arange(x, y) for x, y in zip(e0, e1)])
        hidx = cat([np.arange(x, y) for x, y in zip(h0, h1)])
        edge = lib.edge[eidx].astype(np.int64) + np.repeat(abase, e1 - e0)[:, None]
        hshift = np.repeat(abase, h1 - h0)
        g = dict(atom=T(lib.atom[aidx]), src=T(edge[:, 0]), dst=T(edge[:, 1]), bond=T(lib.bond[eidx]),
                 ret=T(lib.ret[hidx].astype(np.int64) + hshift), lost=T(lib.lost[hidx].astype(np.int64) + hshift),
                 kind=T(lib.kind[hidx]))
        # one row per (pair, carrier branch)
        nb = b["nbranch"][pid]
        pb_pair = np.repeat(np.arange(len(pid)), nb)
        pb_branch = cat([np.arange(n) for n in nb])
        lim = b["lim"][pid][pb_pair, pb_branch]
        start = hbase[inv][pb_pair]
        w = dict(spec=T(b["spec"][pid]), pb_pair=T(pb_pair), pb_branch=T(pb_branch), nb=T(nb), npair=len(pid),
                 win_pb=T(np.repeat(np.arange(len(pb_pair)), lim)),
                 win_h=T(cat([np.arange(s, s + n) for s, n in zip(start, lim)])))
        off = b["match_off"]
        lo, hi = off[pid[pb_pair] * 2 + pb_branch], off[pid[pb_pair] * 2 + pb_branch + 1]
        midx = cat([np.arange(x, y) for x, y in zip(lo, hi)])
        m_pb = np.repeat(np.arange(len(pb_pair)), hi - lo)
        w.update(m_pb=T(m_pb), m_h=T(b["ma"][midx].astype(np.int64) + start[m_pb]),
                 m_j=T(b["mj"][midx].astype(np.int64)), m_k=T(b["mk"][midx]))
        if self.pl is not None:
            pl = self.pl
            q0, q1 = pl.off[mols], pl.off[mols + 1]
            qbase = np.r_[0, np.cumsum(q1 - q0)][:-1]
            qidx = cat([np.arange(x, y) for x, y in zip(q0, q1)])
            g["patoms"] = T(np.asarray(pl.atoms[qidx]).astype(np.int64) + np.repeat(abase, q1 - q0)[:, None])
            g["pkind"] = T(np.asarray(pl.kind[qidx]))
            plim = b["plim"][pid][pb_pair, pb_branch]
            pstart = qbase[inv][pb_pair]
            w["pwin_pb"] = T(np.repeat(np.arange(len(pb_pair)), plim))
            w["pwin_h"] = T(cat([np.arange(s, s + n) for s, n in zip(pstart, plim)]))
            po = b["pmatch_off"]
            lo, hi = po[pid[pb_pair] * 2 + pb_branch], po[pid[pb_pair] * 2 + pb_branch + 1]
            midx = cat([np.arange(x, y) for x, y in zip(lo, hi)])
            m_pb = np.repeat(np.arange(len(pb_pair)), hi - lo)
            r = b["spec"][pid][pb_pair][m_pb]
            width = b["precursor"][r].astype(np.float64) - 1.5
            logscale = np.log(width * .39894228 / b["sigma"][r, b["pj"][midx]]).astype(np.float32)
            w.update(pm_pb=T(m_pb), pm_h=T(b["pa"][midx].astype(np.int64) + pstart[m_pb]),
                     pm_j=T(b["pj"][midx].astype(np.int64)),
                     pm_logk=T(logscale) - .5 * T(np.abs(b["pdz"][midx])) ** 2)
        return g, w


def pair_scores(model, g, w, weight, cvec, generative=False):
    """Per-pair score sum_j w_j log f_j (see module docstring). Returns a tensor of length w["npair"]."""
    import torch
    x = model.atoms(g["atom"], g["src"], g["dst"], g["bond"])
    basis = model.basis(x, g["ret"], g["lost"], g["kind"])
    u, u2, pi, bg = model.condition_terms()
    c = cvec[w["spec"]]
    npb = len(w["pb_pair"])
    pbc = c[w["pb_pair"]]
    first = (w["pb_branch"] == 0)[:, None]
    uu = torch.where(first, u[pbc], u2[pbc])
    P = weight.shape[1]
    pb = [w["win_pb"]]
    logits = [model.logbase[pbc[w["win_pb"]], g["kind"][w["win_h"]].long()] + (uu[w["win_pb"]] * basis[w["win_h"]]).sum(1)]
    use_pairs = model.two_bond and len(g.get("pkind", ())) > 0
    if use_pairs:
        pbasis = model.pair_basis(x, g["patoms"], g["pkind"])
        vv = torch.where(first, model.v(model.cond.weight)[pbc], model.v2(model.cond.weight)[pbc])
        pb.append(w["pwin_pb"])
        logits.append(model.logbase2[pbc[w["pwin_pb"]], g["pkind"][w["pwin_h"]].long()]
                      + (vv[w["pwin_pb"]] * pbasis[w["pwin_h"]]).sum(1))
    allpb, alll = torch.cat(pb), torch.cat(logits)
    mx = torch.full((npb,), -1e30, device=alll.device).scatter_reduce(0, allpb, alll, "amax", include_self=True)
    norm = torch.zeros(npb, device=alll.device).index_add_(0, allpb, (alll - mx[allpb]).exp())
    lognorm = norm.clamp_min(1e-30).log() + mx
    nonempty = norm > 0
    ratio_pb = torch.zeros(npb * P, device=alll.device)
    lm = (model.logbase[pbc[w["m_pb"]], g["kind"][w["m_h"]].long()] + (uu[w["m_pb"]] * basis[w["m_h"]]).sum(1)
          + w["m_k"] - lognorm[w["m_pb"]])
    ratio_pb.index_add_(0, w["m_pb"] * P + w["m_j"], lm.exp())
    if use_pairs and len(w["pm_pb"]):
        lp = (model.logbase2[pbc[w["pm_pb"]], g["pkind"][w["pm_h"]].long()] + (vv[w["pm_pb"]] * pbasis[w["pm_h"]]).sum(1)
              + w["pm_logk"] - lognorm[w["pm_pb"]])
        ratio_pb.index_add_(0, w["pm_pb"] * P + w["pm_j"], lp.exp())
    ratio_pb = ratio_pb.view(npb, P)
    nb = w["nb"]
    pip = pi[c]
    wpb = torch.where(w["pb_branch"] == 0, torch.where(nb[w["pb_pair"]] == 2, 1 - pip[w["pb_pair"]], 1.),
                      pip[w["pb_pair"]]) * nonempty
    tot = torch.zeros(w["npair"], device=alll.device).index_add_(0, w["pb_pair"], wpb)
    ratio = torch.zeros(w["npair"], P, device=alll.device).index_add_(
        0, w["pb_pair"], ratio_pb * (wpb / tot.clamp_min(1e-12)[w["pb_pair"]])[:, None])
    bgp = bg[c][:, None]
    raw = (weight[w["spec"]] * (bgp + (1 - bgp) * ratio).clamp_min(1e-30).log()).sum(1)
    return torch.where(tot > 0, raw, torch.zeros_like(raw))


def score_bundle(models, bundle, lib, pairs=None, chunk=384, threads=4):
    """Mean score of one or more models over every pair of a bundle (CPU, no gradient)."""
    import torch
    torch.set_num_threads(threads)
    batcher = Batcher(bundle, lib, pairs)
    out = []
    for m in models:
        s = np.zeros(len(bundle["spec"]), np.float32)
        with torch.no_grad():
            for i in range(0, len(s), chunk):
                pid = np.arange(i, min(i + chunk, len(s)))
                g, w = batcher.tensors(pid)
                s[pid] = pair_scores(m, g, w, batcher.weight, batcher.c).numpy()
        out.append(s)
    return np.mean(out, 0)


def export_basis(model, lib, chunk=4096):
    """Per-hypothesis basis b_a of every molecule of a bond library (float16), for the fast CPU scorer."""
    import torch
    out = np.zeros((int(lib.hyp[-1]), D), np.float16)
    T = lambda x: torch.as_tensor(np.ascontiguousarray(x))
    with torch.no_grad():
        for i in range(0, len(lib.ids), chunk):
            mols = np.arange(i, min(i + chunk, len(lib.ids)))
            a0, a1 = lib.atom_off[mols[0]], lib.atom_off[mols[-1] + 1]
            e0, e1 = lib.edge_off[mols[0]], lib.edge_off[mols[-1] + 1]
            h0, h1 = lib.hyp[mols[0]], lib.hyp[mols[-1] + 1]
            ash = np.repeat(lib.atom_off[mols] - a0, lib.edge_off[mols + 1] - lib.edge_off[mols])
            hsh = np.repeat(lib.atom_off[mols] - a0, lib.hyp[mols + 1] - lib.hyp[mols])
            edge = lib.edge[e0:e1].astype(np.int64) + ash[:, None]
            x = model.atoms(T(lib.atom[a0:a1]), T(edge[:, 0]), T(edge[:, 1]), T(lib.bond[e0:e1]))
            b = model.basis(x, T(lib.ret[h0:h1].astype(np.int64) + hsh), T(lib.lost[h0:h1].astype(np.int64) + hsh),
                            T(lib.kind[h0:h1]))
            out[h0:h1] = b.float().numpy().astype(np.float16)
    u, u2, pi, bg = (x.detach().float().numpy() for x in model.condition_terms())
    terms = dict(logbase=model.logbase.detach().numpy(), u=u, u2=u2, pi=pi, bglogit=model.bglogit.detach().numpy())
    return out, terms


def score_single_bond(spec, mol, conditions, obs, lib, basis, terms):
    """Fast CPU scoring of many pairs with an exported single-bond model (identical to pair_scores up to the
    float16 basis)."""
    from .matching import _kernels, branches
    precursor, centers, sigma, weight = obs
    nbranch, shift = branches(conditions, spec)
    out = np.zeros(len(spec), np.float32)
    _kernels()["score_single"](spec, mol, nbranch, lib.hyp, lib.mass, lib.kind, basis.astype(np.float32), precursor,
                               centers, shift, sigma, weight, conditions, terms["logbase"].astype(np.float64),
                               terms["u"].astype(np.float64), terms["u2"].astype(np.float64),
                               terms["bglogit"].astype(np.float64), terms["pi"].astype(np.float64), out)
    return out
