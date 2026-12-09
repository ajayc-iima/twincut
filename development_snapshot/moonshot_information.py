"""Descriptive audits of frozen rankings and molecule-matched repeated acquisitions."""
import csv
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from round8_evaluate import CACHE, RESULTS, WORK, load, official
from paper_quicksort import numpy124_argsort


def nll(scores, labels, temperature):
    scaled = scores / temperature
    return float(np.mean(logsumexp(scaled,axis=1)-scaled[labels])/np.log(2))


def score_matrix(split):
    p = WORK / "finalist9" / split
    return np.load(p/"incumbent.npy") + np.load(p/"delta.npy")


def calibration():
    _,val,_,_ = load("val")
    v = score_matrix("val")
    t = float(np.exp(minimize_scalar(lambda x:nll(v,val,np.exp(x)),bounds=(-3,3),method="bounded").x))
    _,y,valid,_ = load("paper")
    s = score_matrix("paper")
    with (CACHE/"metadata.tsv").open(encoding="utf8") as f:
        ids = [r["identifier"] for r in csv.DictReader(f,delimiter="\t") if r["fold"]=="test"]
    with (WORK/"paper_table3/queries.jsonl").open() as f:
        observations = {q["id"]: q for q in map(json.loads,f)}
    peak_bins = defaultdict(list)
    for i,(identifier,n) in enumerate(zip(ids,valid.sum(1))):
        q=observations[identifier]
        mz=np.array(q["spectrum"]["mz"])
        intensity=np.array(q["spectrum"]["intensity"])
        precursor=float(q["precursor_mz"])
        count=((intensity>0)&(mz>0)&(mz<precursor-max(.02,20e-6*precursor))).sum()
        winner=numpy124_argsort(s[i,:n].tolist())[-1]
        peak_bins[int(np.digitize(count,[3,6,11,21,50]))].append(int(y[i,winner]))
    return dict(temperature_from_validation=t,cross_entropy_test_bits=nll(s,y,t),
                cross_entropy_uniform_bits=float(np.mean(np.log2(valid.sum(1)))),
                peak_count_bins=[dict(group=g,n=len(peak_bins[i]),correct=sum(peak_bins[i]))
                                 for i,g in enumerate(["0-2","3-5","6-10","11-20","21-49","50+"])])


def repeats():
    with (CACHE/"metadata.tsv").open(encoding="utf8") as f:
        meta=[r for r in csv.DictReader(f,delimiter="\t") if r["fold"]=="val"]
    rows=np.flatnonzero(np.load(CACHE/"folds.npy")==1)
    mol=np.load(CACHE/"query_molecule_indices.npy")[np.load(CACHE/"query_ids.npy")[rows]]
    keys=np.load(CACHE/"inchikeys.npy",mmap_mode="r")[mol]
    probs=np.load(WORK/"mist_v2_val_prob.npy",mmap_mode="r")
    with np.load(WORK/"views8/val/inputs.npz") as d:
        order=d["order"]
    fp=np.load(CACHE/"fingerprints_packed.npy",mmap_mode="r")
    panels=defaultdict(list)
    for i,r in enumerate(meta):
        if keys[i].decode()==r["inchikey"][:14]:
            panels[r["formula"]].append(i)
    records=[]
    for ix in panels.values():
        ix=np.array(ix)
        distinct,first,code=np.unique(keys[ix],return_index=True,return_inverse=True)
        if len(first)<2:
            continue
        bits=np.unpackbits(fp[mol[ix[first]]],axis=1).astype("f")
        bits/=np.linalg.norm(bits,axis=1,keepdims=True).clip(1e-8)
        scores=probs[order[ix]]@bits.T
        for j in range(len(first)):
            v=scores[code==j]
            if len(v)<2:
                continue
            def hits(x):
                tied=x==x.max(1,keepdims=True)
                return (tied[:,j]/tied.sum(1)).mean()
            a,b=np.triu_indices(len(v),1)
            records.append([hits(v),hits(v[a]+v[b]),hits(v.mean(0,keepdims=True))])
    a=np.array(records)
    return dict(eligible_validation_molecules=len(a),macro_single_two_all=a.mean(0).tolist(),
                design="Same formula panels of measured validation isomers, molecules with 2+ acquisitions. Pairs uniformly averaged within molecule. True identity used only to group acquisitions of the same standard; separate protocol.")


def routing():
    base,y,valid,_=load("paper")
    rows=np.flatnonzero(np.load(CACHE/"folds.npy")==2)
    h={}
    for name,file in (("MIST","table3_released_exact_full_test"),("round3","round3_paper_full_test")):
        entries=json.loads((RESULTS/(file+".json")).read_text())["per_spectrum"]
        assert np.array_equal(rows,[r["row"] for r in entries])
        h[name]=np.array([r["hit@1"] for r in entries],dtype=bool)
    total=np.load(WORK/"finalist9/paper/incumbent.npy")
    prior=np.load(WORK/"density8/neighbors/paper.npy")
    for name,s in (("round4",base),("library",prior),("round8",total),("finalist9",score_matrix("paper"))):
        h[name]=official(s,y,valid)[:,0].astype(bool)
    return dict(correct={k:int(a.sum()) for k,a in h.items()},oracle_hits=int(np.logical_or.reduce(list(h.values())).sum()),
                n=len(y),definition="Perfect hindsight routing among the fixed first choices of the named systems, on identical query rows.")


if __name__=="__main__":
    result=dict(calibration=calibration(),matched_measured_isomers=repeats(),oracle_routing=routing())
    (RESULTS/"moonshot_information.json").write_text(json.dumps(result,indent=2))
    print(result)
