"""Count which validation candidates can explain the target's strongest measured ions."""
import json

from graph_cut_likelihood import (ION, OUT, RESULTS, Library, incumbent, load, lower, measurements,
                                  normalized, tied)
from likelihood8 import load_data
from numba import njit
import numpy as np


@njit
def support(ix, mols, target, offsets, mass, c, precursor, centers, sd, weights):
    groups = np.empty(len(ix),np.int32)
    for row,r in enumerate(ix):
        counts = np.zeros(centers.shape[1],np.int32)
        truth = np.zeros(centers.shape[1],np.bool_)
        threshold = .1*weights[r].max()**2
        for j,m in enumerate(mols):
            lo = offsets[m]
            hi = lower(mass,lo,offsets[m+1],precursor[r]-1.5-ION[c[r]//10])
            if lo==hi:
                continue
            for p in range(centers.shape[1]):
                if not weights[r,p]:
                    break
                if weights[r,p]**2 < threshold:
                    continue
                center = centers[r,p]
                entry = lower(mass,lo,hi,center-3*sd[r,p])
                if entry<hi and mass[entry]<=center+3*sd[r,p]:
                    counts[p] += 1
                    if j==target[row]:
                        truth[p] = True
        if len(mols)==1:
            groups[row] = 0
        elif not weights[r].any():
            groups[row] = 1
        elif not truth.any():
            groups[row] = 2
        else:
            fewest = counts[truth].min()
            groups[row] = 3 if fewest==1 else (4 if fewest<=.05*len(mols) else 5)
    return groups


def main():
    _, y, valid, _ = load("val")
    _, entries, _, _, _, _ = load_data("val")
    lib = Library("val")
    _, *obs = measurements("val")
    codes = np.empty(len(y),int)
    for ix, ids in entries:
        ix = np.asarray(ix)
        codes[ix] = support(ix,lib.index(ids),y[ix].argmax(1),lib.offsets,lib.mass,*obs)
    rec = json.loads((RESULTS/"graph_cut_validation.json").read_text())
    assert rec["grouped_weights"]==[rec["weight"]]*3
    base = incumbent("val",valid)
    d,_ = normalized(OUT/"val.npy",valid,rec["floor"])
    a,b = tied(base,y), tied(base+rec["weight"]*d,y)
    names = ["only_one_candidate","no_product_peak","no_target_path","target_exclusive",
             "shared_with_at_most_five_percent","shared_with_more_than_five_percent"]
    result = dict(protocol="Descriptive use of validation truth after fitting. Consider product peaks at least 10% as intense as the strongest usable product peak. A path must match within three Gaussian bandwidths. Assign each spectrum by its most selective target-supported peak.",
                  spectra=len(y), groups={})
    for j,name in enumerate(names):
        mask = codes==j
        if mask.any():
            result["groups"][name]=dict(n=int(mask.sum()),baseline=a[mask].mean(),combined=b[mask].mean())
    assert sum(x["n"] for x in result["groups"].values())==len(y)
    (RESULTS/"graph_cut_evidence_audit.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=="__main__":
    main()
