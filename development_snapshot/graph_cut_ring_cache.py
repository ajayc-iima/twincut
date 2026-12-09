"""Cache connected products that need two bond cuts, including products from rings."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # The portable Windows chemistry interpreter uses an isolated path.
from frag3 import CACHE, PAPER, WORK, H, cut_masses
from graph_cut_cache import candidate_ids, write_library

OUT = WORK/"graph_cut_ring10"


def block(lines):
    masses, kinds, counts = [], [], []
    for line in lines:
        _, middle, ring, precursor = cut_masses(json.loads(line))
        mm, kk = [], []
        for bond_type, values in enumerate((middle, ring)):
            if not len(values):
                continue
            mass = np.round(values[:,None]+np.array([-2*H,0.,2*H]),4)
            relative = (5*values/precursor).astype(int).clip(0,4)
            kind = (bond_type*5+relative[:,None])*3+np.arange(3)
            keep = (mass>5)&(mass<precursor-1)
            mm.append(mass[keep])
            kk.append(kind[keep])
        if mm:
            m = np.concatenate(mm)
            k = np.concatenate(kk)
            order = np.lexsort((k,m))
            m, k = m[order], k[order]
            keep = np.r_[True, (np.diff(m)!=0)|(np.diff(k)!=0)] if len(m) else np.empty(0,bool)
            masses.append(m[keep].astype("<f4").tobytes())
            kinds.append(k[keep].astype("u1").tobytes())
            counts.append(int(keep.sum()))
        else:
            counts.append(0)
    return b"".join(masses), b"".join(kinds), counts


def build(split, workers):
    if split=="paper":
        _, ids = candidate_ids(split)
    else:
        with np.load(WORK/"graph_cut10"/split/"index.npz") as index:
            ids = index["ids"]
    path = (PAPER if split=="paper" else CACHE)/"molecule_smiles.jsonl"
    write_library(split,path,ids,OUT/split,block,workers)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits",nargs="+",choices=["train","panel","val","paper"])
    p.add_argument("--workers",type=int,default=3)
    args = p.parse_args()
    for split in args.splits:
        build(split,args.workers)
