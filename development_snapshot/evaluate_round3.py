"""Evaluate a single frozen candidate scorer on the two MassSpecGym test pools."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from experiment import atomic_json
from paper_quicksort import numpy124_argsort

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1]/"work"
CACHE = Path(os.environ.get("MASSSPECGYM_DATA_DIR",WORK/"massspecgym_data"))/"cache"
RESULTS = ROOT/"results"
FREEZE = RESULTS/"round3_freeze.json"
METRICS = ("hit@1","hit@5","hit@20","uniform_tie_hit@1","uniform_tie_hit@5","uniform_tie_hit@20")


def sha(path):
    with path.open("rb") as h:
        return hashlib.file_digest(h,"sha256").hexdigest()


def load_reference(name, field, tie_field, rows, queries, counts):
    source = RESULTS/name
    data = json.loads(source.read_text())
    records = sorted(data["per_spectrum"], key=lambda r:r["row"])
    for k,expected in (("row",rows),("query",queries),("candidates",counts)):
        if not np.array_equal([r[k] for r in records], expected):
            raise ValueError(f"{name}: reference {k} alignment differs")
    return (np.array([r[field] for r in records],float),
            np.array([r[tie_field] for r in records],float),sha(source))


def input_data(pool):
    rows = np.flatnonzero(np.load(CACHE/"folds.npy",mmap_mode="r")==2)
    queries = np.load(CACHE/"query_ids.npy",mmap_mode="r")[rows]
    if len(rows)!=17556 or not np.all(np.diff(rows)>0):
        raise ValueError("Official test rows differ")
    if pool=="paper":
        src = WORK/"paper_table3"
        counts = np.load(src/"counts.npy")
        labels = np.load(src/"labels.npy")
        mol = np.load(src/"keys.npy",mmap_mode="r")[np.load(src/"target.npy")]
        matrices = np.load(src/"pool.npy",mmap_mode="r")
        if not np.array_equal(matrices>=0,np.arange(256)<counts[:,None]):
            raise ValueError("Incorrect paper candidate mask")
        functions = [
            ("Round 2", "table3_stack_exact_full_test.json", "hit@1","expected_tie_hit@1"),
            ("Published augmented MIST", "table3_released_exact_full_test.json", "hit@1","expected_tie_hit1")]
    else:
        offsets = np.load(CACHE/"candidate_offsets.npy",mmap_mode="r")
        counts = offsets[queries+1] - offsets[queries]
        indices = np.arange(256) + offsets[queries,None]
        valid = np.arange(256)<counts[:,None]
        idx = np.where(valid,indices,0)
        labels = valid & np.load(CACHE/"candidate_positive.npy",mmap_mode="r")[idx]
        matrices = np.load(CACHE/"candidate_indices.npy",mmap_mode="r")[idx]
        mol = np.load(CACHE/"inchikeys.npy",mmap_mode="r")[np.load(CACHE/"query_molecule_indices.npy",mmap_mode="r")[queries]]
        functions = [
            ("Round 2", "stack_v2_full_test.json","hit@1","expected_tie_hit@1"),
            ("Published augmented MIST", "table3_released_official_full_test.json","torch_hit1","expected_tie_hit1")]
    refs = {name:load_reference(fn,field,tie,rows,queries,counts) for name,fn,field,tie in functions}
    if not np.all(labels.sum(1)>=1) or np.any(labels & (np.arange(256)>=counts[:,None])):
        raise ValueError("Missing target or padding positive")
    if pool=="paper" and (int(refs["Round 2"][0].sum()),int(refs["Published augmented MIST"][0].sum()))!=(7470,7076):
        raise ValueError("Paper controls do not reproduce prior hit counts")
    return rows,queries,counts,labels,mol,matrices,refs


def score(pool):
    rows,queries,counts,labels,mol,matrices,refs=input_data(pool)
    path = WORK/"round3"/pool/"primary.npy"
    hashes = dict(freeze=sha(FREEZE), scores=sha(path), evaluator=sha(Path(__file__)))
    scores = np.load(path,mmap_mode="r")
    if scores.shape!=labels.shape or not np.issubdtype(scores.dtype,np.floating):
        raise ValueError("Expected full score matrix in official test-row order")
    records=[]
    for i,(r,q,n) in enumerate(zip(rows,queries,counts)):
        y = labels[i,:n]
        s = scores[i,:n].astype("float32",copy=False)
        if not np.isfinite(s).all():
            raise ValueError(f"Nonfinite valid score in row {r}")
        if pool=="paper":
            order=numpy124_argsort(s.tolist())[::-1]
        else:
            order=torch.argsort(torch.tensor(s),descending=True).tolist()
        best=s[y].max()
        equal=s==best
        tied=int(equal.sum())
        correct_tied=int((equal & y).sum())
        ahead=int((s>best).sum())
        rec = dict(row=int(r),query=int(q),candidates=int(n),prediction_molecule=int(matrices[i,order[0]]))
        for k in (1,5,20):
            rec[f"hit@{k}"]=int(y[order[:k]].any())
            places=min(tied,max(0,k-ahead))
            rec[f"uniform_tie_hit@{k}"]=1-math.comb(tied-correct_tied,places)/math.comb(tied,places)
        records.append(rec)
    if hashes["scores"]!=sha(path) or hashes["freeze"]!=sha(FREEZE):
        raise ValueError("Scores or validation selection changed during scoring")
    values=np.array([[rec[k] for k in METRICS] for rec in records]).T
    _,identity=np.unique(mol,return_inverse=True)
    cluster_n=np.bincount(identity)
    vectors=[values[0]]
    for h,t,_ in refs.values():
        vectors.extend((values[0]-h, values[3]-t))
    totals=np.array([np.bincount(identity,weights=v) for v in vectors])
    rng=np.random.default_rng(3089)
    dist=[]
    for _ in range(5000):
        sampled=rng.integers(0,len(cluster_n),len(cluster_n))
        dist.append(totals[:,sampled].sum(1)/cluster_n[sampled].sum())
    intervals=np.quantile(dist,[.025,.975],axis=0).T
    comparisons={}
    for j,(name,(h,t,fhash)) in enumerate(refs.items()):
        gain=values[0]-h
        comparisons[name] = dict(reference_sha256=fhash,reference_hit1=h.mean(),reference_correct=int(h.sum()),
                                 gain=gain.mean(),paired_gain_95_ci=intervals[1+2*j].tolist(),
                                 equal_molecule_weight_reference=float(np.mean(np.bincount(identity,weights=h)/cluster_n)),
                                 newly_correct=int((gain>0).sum()),newly_incorrect=int((gain<0).sum()),
                                 tie_adjusted_reference=t.mean(),tie_adjusted_gain=(values[3]-t).mean(),
                                 paired_tie_adjusted_gain_95_ci=intervals[2+2*j].tolist())
    summary = dict(zip(METRICS,values.mean(1)))
    strata={}
    for name,which in (("1-16",counts<=16),("17-64",(counts>16)&(counts<=64)),
                       ("65-255",(counts>64)&(counts<256)),("256",counts==256)):
        if which.any():
            strata[name]=dict(spectra=int(which.sum()),hit1=float(values[0,which].mean()),
                              reference_hit1=float(refs["Published augmented MIST"][0][which].mean()),
                              round2_hit1=float(refs["Round 2"][0][which].mean()))
    summary.update(pool=pool,fold="test", correct=int(values[0].sum()), spectra=len(rows), molecules=len(cluster_n),
                   equal_molecule_weight_hit1=float(np.mean(totals[0]/cluster_n)), candidate_count_strata=strata,
                   hit1_95_ci=intervals[0].tolist(),comparisons=comparisons,hashes=hashes,
                   confidence="paired percentile bootstrap over molecules, 5,000 draws, seed 3089")
    atomic_json(RESULTS/f"round3_{pool}_full_test.json",dict(summary=summary,per_spectrum=records))
    print(json.dumps(summary,indent=2),flush=True)
    return summary


def report():
    result={p:json.loads((RESULTS/f"round3_{p}_full_test.json").read_text())["summary"] for p in ("paper","test")}
    if any(r["hashes"]["freeze"]!=sha(FREEZE) for r in result.values()):
        raise ValueError("Reports are from different frozen rules")
    paper=result["paper"]
    local=paper["comparisons"]["Round 2"]
    published=paper["comparisons"]["Published augmented MIST"]
    lines=[
        "# Third-round MassSpecGym results",
        "",
        f"On the exact published benchmark, the third-round model ranked the recorded structure first for "
        f"**{paper['correct']:,} of {paper['spectra']:,} spectra ({paper['hit@1']:.2%})**. The reproduced "
        f"augmented MIST reference correctly ranked **{published['reference_correct']:,} ({published['reference_hit1']:.2%})**, "
        f"and our previous model correctly ranked **{local['reference_correct']:,} ({local['reference_hit1']:.2%})**. "
        "[Published reference, Table 3](https://arxiv.org/html/2606.19624v2).",
        "", "| Test pool | Hit@1 | Hit@5 | Hit@20 | Uniform-tie Hit@1 / @5 / @20 |", "|---|---:|---:|---:|---|",
        *[f"| {name} | {r['hit@1']:.2%} | {r['hit@5']:.2%} | {r['hit@20']:.2%} | "
          f"{r['uniform_tie_hit@1']:.2%} / {r['uniform_tie_hit@5']:.2%} / {r['uniform_tie_hit@20']:.2%} |"
          for name,r in zip(("Exact published pool","Official v1.5 pool"),result.values())],
        "", "| Test pool | Reference | Reference Hit@1 | Third-round difference (paired 95% interval) |",
        "|---|---|---:|---:|",
    ]
    for name,r in zip(("Exact published pool","Official v1.5 pool"),result.values()):
        for ref,v in r["comparisons"].items():
            lo,hi=v["paired_gain_95_ci"]
            lines.append(f"| {name} | {ref} | {v['reference_hit1']:.2%} | {100*v['gain']:+.2f} points "
                         f"({100*lo:+.2f} to {100*hi:+.2f}) |")
    lines.extend(["","Each reference and the new rule were scored on identical candidates within each comparison. "
                  "The exact Table 3 evaluation uses descending reversal of NumPy 1.24 quicksort. "
                  "The official v1.5 evaluation uses descending PyTorch argsort. The pool changes for 13,446 spectra.",
                  "",f"Intervals resample molecules with replacement across {paper['molecules']:,} exact-paper identities, "
                  f"or {result['test']['molecules']:,} official-pool identities. Multiple spectra of the same molecule "
                  "move together. Validation supplied the selection weights. The team had already seen earlier "
                  "aggregate results from these public test spectra. The intervals condition on the selected models.",
                  "", "[Frozen selection](results/round3_freeze.json) · "
                  "[Exact-paper predictions](results/round3_paper_full_test.json) · "
                  "[Official v1.5 predictions](results/round3_test_full_test.json)"])
    (ROOT/"ROUND3_RESULT.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["paper","test","report"])
    args=parser.parse_args()
    torch.set_num_threads(1)
    report() if args.action=="report" else score(args.action)
