"""Train a spectral encoder to predict bond-path and atom-pair fingerprints.

Feature extraction runs under RDKit. All fitting uses official training spectra.
The extension only updates scores within the incumbent's top 16 (including ties).
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1] / "work"
OUT = WORK / "ion8"
CACHE = WORK / "massspecgym_data/cache"
PAPER = WORK / "paper_table3"
TOP = 16
SEED = 8023
N_BITS = 2048
N_IONS = 16384


def arr(name):
    return np.load(CACHE / (name + ".npy"), mmap_mode="r")


def rows_for(fold):
    return np.flatnonzero(arr("folds") == {"train": 0, "val": 1, "paper": 2}[fold])


def shortlist(fold):
    base = np.load(WORK / "round6" / fold / "round4.npy", mmap_mode="r")
    cutoff = np.partition(base, -TOP, axis=1)[:, -TOP]
    take = np.isfinite(base) & (base >= cutoff[:, None])
    i, j = np.where(take)
    if fold == "paper":
        mol = np.load(PAPER / "pool.npy", mmap_mode="r")[i, j]
    else:
        query = arr("query_ids")[rows_for(fold)]
        mol = arr("candidate_indices")[arr("candidate_offsets")[query[i]] + j]
    return base, i, j, mol


def prepare(fold):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as gen
    RDLogger.DisableLog("rdApp.*")
    out = OUT / (fold + "_features.npz")
    if out.exists():
        print("reusing", out, flush=True)
        return
    if fold == "train":
        ids = np.unique(arr("query_molecule_indices")[arr("query_ids")[rows_for(fold)]])
    else:
        ids = np.unique(shortlist(fold)[-1])
    path = gen.GetRDKitFPGenerator(maxPath=5, branchedPaths=False, fpSize=N_BITS // 2,
                                   numBitsPerFeature=1, countSimulation=True)
    pair = gen.GetAtomPairGenerator(maxDistance=12, fpSize=N_BITS // 2, countSimulation=True)
    bits = np.empty((len(ids), N_BITS // 8), np.uint8)
    src = (PAPER if fold == "paper" else CACHE) / "molecule_smiles.jsonl"
    pos = 0
    with src.open(encoding="utf8") as handle:
        for n, line in enumerate(handle):
            if n != ids[pos]:
                continue
            mol = Chem.MolFromSmiles(json.loads(line))
            if mol is None:
                raise ValueError(f"Unparsable molecule {n}")
            x = np.r_[path.GetFingerprintAsNumPy(mol), pair.GetFingerprintAsNumPy(mol)]
            bits[pos] = np.packbits(x)
            pos += 1
            if pos % 15000 == 0:
                print(fold, "encoded", pos, "/", len(ids), flush=True)
            if pos == len(ids):
                break
    assert pos == len(ids)
    np.savez(out, ids=ids, packed=bits)
    print("saved", fold, pos, flush=True)


def features(fold):
    import torch
    rows = rows_for(fold)
    split = "test" if fold == "paper" else fold
    part = WORK / "data/compact/msg" / split / "part_00000"
    names = np.load(part / "names.npy")
    lookup = {name.split("_collision")[0]: i for i, name in enumerate(names)}
    with (CACHE / "metadata.tsv").open(encoding="utf8") as h:
        order = np.array([lookup[r["identifier"]] for r in csv.DictReader(h, delimiter="\t") if r["fold"] == split])
    assert len(np.unique(order)) == len(rows)
    rng = np.random.default_rng(SEED)
    coef = rng.integers(1, 200003, size=18, dtype=np.int32)
    fvec = np.load(part / "form_vec.npy", mmap_mode="r")
    peak_type = np.load(part / "peak_type.npy", mmap_mode="r")
    intensity = np.load(part / "intens.npy", mmap_mode="r")
    ion = np.load(part / "ion_vec.npy", mmap_mode="r")
    # Two formula tokens per assigned fragment and three tokens per measured peak.
    # Retain up to 28 intense raw peaks; the prefix distributions are train/val identically.
    size = 2 * (fvec.shape[1] - 1) + 3 * 28
    tokens = np.empty((len(rows),size), dtype=np.int32)
    weights = np.empty((len(rows),size), dtype=np.float16)
    peak_data = arr("peaks")
    for start in range(0,len(rows),512):
        sl = slice(start, start + 512)
        ix = order[sl]
        formula = fvec[ix].astype(np.int32)
        typ = peak_type[ix]
        assigned = (typ == 0) & (intensity[ix] > 0)
        parent = formula[typ == 3]
        assert len(parent) == len(ix)
        ion_id = ion[ix].astype(np.int32)
        # Gather complete assigned fragments before dropping the nonfragment slot.
        keep = np.argsort(~assigned,axis=1)[:, :fvec.shape[1]-1]
        def take(matrix):
            return np.take_along_axis(matrix, keep, axis=1)
        a = take((formula @ coef + ion_id * 991) % N_IONS)
        b = take(((parent[:, None] - formula) @ coef + ion_id * 991) % N_IONS)
        u = take(np.where(assigned, np.sqrt(intensity[ix].astype("f").clip(0)), 0))
        raw = peak_data[rows[sl]]
        mz = raw[:, 1:, 0]
        loss = raw[:, :1, 0] - mz
        valid = (mz > 0) & (loss > 1.5)
        strength = np.where(valid,np.sqrt(raw[:,1:,1].clip(0)),0)
        best = np.argsort(-strength,axis=1)[:,:28]
        m,l,v = (np.take_along_axis(t,best,axis=1) for t in (mz,loss,strength))
        # 32 bins/Da for the two high-resolution channels, nominal mass pair for the third.
        mhi = np.rint(m*32).astype("i") % N_IONS
        lhi = np.rint(l*32).astype("i") % N_IONS
        ml = (np.rint(m).astype("i")*977 + np.rint(l).astype("i")*617) % N_IONS
        tokens[sl] = np.concatenate([a,b+N_IONS,mhi+2*N_IONS,lhi+3*N_IONS,ml+4*N_IONS],axis=1)
        w = np.concatenate([u,u,v,v,.65*v],axis=1)
        weights[sl] = w / np.maximum(1,np.sqrt((w*w).sum(1,keepdims=True)))
    return (torch.from_numpy(tokens), torch.from_numpy(weights),
            torch.from_numpy(arr("formula_features")[rows].copy())), rows


def network():
    import torch
    from torch import nn
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.ions = nn.EmbeddingBag(N_IONS * 5, 96, mode="sum", sparse=True)
            self.formula = nn.Sequential(nn.Linear(126, 96), nn.LayerNorm(96), nn.SiLU())
            self.out = nn.Sequential(nn.Linear(192,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.12),nn.Linear(256,N_BITS))

        def forward(self, tok,w,context):
            spec = self.ions(tok, per_sample_weights=w.float())
            return self.out(torch.cat([spec,self.formula(context)],dim=-1))
    return Encoder()


def train():
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    x, rows = features("train")
    f = np.load(OUT / "train_features.npz")
    mol = arr("query_molecule_indices")[arr("query_ids")[rows]]
    group = np.searchsorted(f["ids"],mol)
    np.testing.assert_array_equal(f["ids"][group],mol)
    target = torch.from_numpy(np.unpackbits(f["packed"],axis=1))
    freq = target.float().mean(0)
    weight = torch.rsqrt((freq*(1-freq)).clamp_min(.016))
    order = np.argsort(group,kind="stable")
    blocks = np.split(order,np.flatnonzero(np.diff(group[order]))+1)
    net = network()
    opt1 = torch.optim.SparseAdam(net.ions.parameters(),lr=.014)
    opt2 = torch.optim.AdamW(list(net.formula.parameters())+list(net.out.parameters()),lr=.002)
    # Two acquisitions per molecule and epoch balance prolific library entries.
    for ep in range(16):
        if ep == 12:
            for opt in (opt1,opt2):
                opt.param_groups[0]["lr"] *= .35
        perm = np.concatenate([rng.choice(b, min(2,len(b)),replace=False) for b in blocks])
        rng.shuffle(perm)
        err = 0.
        for i in range(0,len(perm),256):
            ids = perm[i:i+256]
            pred = net(*(v[ids] for v in x))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(pred,target[group[ids]].float(),weight=weight)
            opt1.zero_grad(); opt2.zero_grad(); loss.backward(); opt1.step(); opt2.step()
            err += loss.item()*len(ids)
        print("epoch",ep+1,"CE",round(err/len(perm),4),flush=True)
    torch.save({"state":net.state_dict(),"freq":freq},OUT / "encoder.pt")


def score(fold):
    import torch
    torch.set_num_threads(2)
    checkpoint_path = OUT / "encoder.pt"
    if fold == "paper":
        frozen = json.loads((OUT / "validation.json").read_text())
        assert hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() == frozen["checkpoint_sha256"]
        assert source_digest() == frozen["source_sha256"]
    checkpoint = torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    model = network()
    model.load_state_dict(checkpoint["state"]);model.eval()
    x,rows = features(fold)
    with torch.inference_mode():
        prob = torch.cat([model(*(v[start:start+256] for v in x)).sigmoid() for start in range(0,len(rows),256)]).numpy()
    freq = checkpoint["freq"].numpy().clip(.005,.995)
    f = np.load(OUT / (fold+"_features.npz"))
    base,i,j,mol = shortlist(fold)
    idx = np.searchsorted(f["ids"],mol)
    np.testing.assert_array_equal(f["ids"][idx],mol)
    packed = f["packed"]
    out = np.zeros(base.shape,np.float32)
    # A symmetric match restricted to discriminating bits in this query's shortlist.
    cuts = np.r_[0,np.flatnonzero(np.diff(i))+1,len(i)]
    for q,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
        assert i[a] == q
        bits = np.unpackbits(packed[idx[a:b]],axis=1).astype(np.float32)
        pool = bits.mean(0)
        varying = (pool>0)&(pool<1)
        if varying.any():
            # Compare local mean-centered structures with independent spectral evidence.
            v = bits[:,varying]-pool[varying]
            # Suppress bits made predictable by the candidate composition alone.
            w = (freq[varying]*(1-freq[varying])+.04)**-.25
            pred = (prob[q,varying]-pool[varying])*w
            v *= w
            sim = v@pred / np.maximum(np.linalg.norm(v,axis=1)*np.linalg.norm(pred),1e-6)
            out[q,j[a:b]] = sim - sim.mean()
    np.save(OUT/(fold+".npy"),out)
    print("scored",fold,flush=True)


def source_digest():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def validate():
    with np.load(ROOT / "results/mist_v2_cosine_full_val.scores.npz") as f:
        labels, query = f["labels"], f["query_ids"]
    group = arr("inchikeys")[arr("query_molecule_indices")[query]]
    base = np.load(WORK / "round6/val/round4.npy", mmap_mode="r")
    signal = np.load(OUT / "val.npy", mmap_mode="r")
    weights = [0, .5, 1, 2, 4, 8]
    hits = []
    for w in weights:
        combined = base + w * signal
        top = combined == combined.max(1, keepdims=True)
        hits.append(((top & labels).sum(1) / top.sum(1)).astype("f"))
    hits = np.array(hits)
    by_val = hits.mean(1,dtype=np.float64)
    best = int(by_val.argmax())
    groups = np.random.default_rng(337).permutation(np.unique(group))
    oof = np.empty(len(query))
    picked = []
    for fold in np.array_split(groups,3):
        hold = np.isin(group,fold)
        weight_idx = hits[:,~hold].mean(1).argmax()
        picked.append(weights[weight_idx])
        oof[hold] = hits[weight_idx,hold]
    _, membership = np.unique(group, return_inverse=True)
    counts = np.bincount(membership)
    delta = np.bincount(membership, weights=oof-hits[0])
    rng = np.random.default_rng(SEED + 1)
    bootstrap = []
    for _ in range(2000):
        sample = rng.integers(len(counts), size=len(counts))
        bootstrap.append(delta[sample].sum() / counts[sample].sum())
    record = dict(seed=SEED, pool="incumbent top 16, retaining ties", weights=weights,
                  full_validation=by_val.tolist(), chosen_weight=weights[best],
                  grouped_weights=picked, grouped_validation=float(oof.mean()),
                  grouped_delta_95=np.quantile(bootstrap,[.025,.975]).tolist(),
                  molecule_macro_delta=float((delta/counts).mean()),
                  source_sha256=source_digest(),
                  checkpoint_sha256=hashlib.sha256((OUT / "encoder.pt").read_bytes()).hexdigest())
    (OUT / "validation.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","train","score","validate"])
    parser.add_argument("fold",nargs="?",choices=["train","val","paper"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.action=="prepare":
        prepare(args.fold)
    elif args.action=="train":
        train()
    elif args.action=="validate":
        validate()
    else:
        score(args.fold)


if __name__=="__main__":
    main()
