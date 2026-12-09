"""Test how fragment-peak count and target fingerprint collisions relate to round-four errors."""
import csv
import json
from pathlib import Path

import numpy as np

from experiment import atomic_json
from paper_quicksort import numpy124_argsort
from round3_geometry import ROOT, WORK, PAPER, CACHE

PEAK_NAMES=["0–2","3–5","6–10","11–20","21–49","50+"]
SIZE_NAMES=["1–16","17–64","65–255","256"]


def below_precursor(mz,intensity,precursor):
    # Exclude the precursor, isotope peaks above it, and small mass errors.
    return int(np.sum((intensity>0)&(mz>0)&(mz<precursor-max(.02,20e-6*precursor))))


def grouped(peaks,counts,errors,molecules):
    s = np.digitize(counts,[17,65,256])
    p = np.digitize(peaks,[3,6,11,21,50])
    cells=np.arange(24).reshape(6,4)
    labels=cells[p,s]
    n=np.bincount(labels,minlength=24).reshape(6,4)
    wrong=np.bincount(labels,weights=errors,minlength=24).reshape(6,4)
    assert np.all(n>0)
    rates=wrong/n
    sizes=n.sum(0)/n.sum()
    adjusted=rates@sizes
    # Paired draws preserve candidate-count and peak-count association within molecules.
    _,ix=np.unique(molecules,return_inverse=True)
    bins=labels+24*ix
    n_m=np.bincount(bins,minlength=24*(ix.max()+1)).reshape(-1,24)
    w_m=np.bincount(bins,weights=errors,minlength=n_m.size).reshape(-1,24)
    rng=np.random.default_rng(614)
    delta=[]
    for _ in range(2000):
        draw=np.bincount(rng.integers(len(n_m),size=len(n_m)),minlength=len(n_m))
        nb=(draw@n_m).reshape(6,4)
        wb=(draw@w_m).reshape(6,4)
        if np.all(nb[[0,5]]>0):
            direct=(wb[[0,5]]/nb[[0,5]])@sizes
            delta.append(direct[0]-direct[1])
    return dict(by_peak=[dict(group=name,spectra=int(n[j].sum()),
                              errors=int(wrong[j].sum()),error_rate=float(wrong[j].sum()/n[j].sum()),
                              adjusted_error_rate=float(adjusted[j]),
                              list_sizes={v:dict(n=int(n[j,k]),error_rate=float(rates[j,k])) for k,v in enumerate(SIZE_NAMES)})
                         for j,name in enumerate(PEAK_NAMES)],
                list_size_weights=dict(zip(SIZE_NAMES,sizes.tolist())),
                adjusted_sparse_minus_rich=float(adjusted[0]-adjusted[-1]),
                sparse_minus_rich_95_ci=np.quantile(delta,[.025,.975]).tolist(),
                nonempty_bootstrap_resamples=len(delta),min_peaks=int(peaks.min()),max_peaks=int(peaks.max()))


def main():
    with (CACHE/"metadata.tsv").open(encoding="utf8") as h:
        ids=[r["identifier"] for r in csv.DictReader(h,delimiter="\t") if r["fold"]=="test"]
    lookup={n:i for i,n in enumerate(ids)}
    paper_peaks=np.full(len(ids),-1)
    with (PAPER/"queries.jsonl").open(encoding="utf8") as h:
        for line in h:
            q=json.loads(line); spec=q["spectrum"]; j=lookup[q["id"]]
            assert paper_peaks[j]==-1
            paper_peaks[j]=below_precursor(np.array(spec["mz"]),np.array(spec["intensity"]),float(q["precursor_mz"]))
    raw_peaks=np.full(len(ids),-1)
    with (CACHE.parent/"MassSpecGym1.5.tsv").open(encoding="utf8") as h:
        for r in csv.DictReader(h,delimiter="\t"):
            if r["fold"]!="test":continue
            j=lookup[r["identifier"]]
            assert raw_peaks[j]==-1
            raw_peaks[j]=below_precursor(np.fromstring(r["mzs"],sep=","),np.fromstring(r["intensities"],sep=","),
                                         float(r["precursor_mz"]))
    assert min(paper_peaks.min(),raw_peaks.min())>=0
    scores=np.load(WORK/"round6/paper/round4.npy",mmap_mode="r")
    counts=np.load(PAPER/"counts.npy")
    target=np.load(PAPER/"target.npy")
    labels=np.load(PAPER/"labels.npy")
    pool=np.load(PAPER/"pool.npy",mmap_mode="r")
    fp=np.load(PAPER/"fp.npy",mmap_mode="r")
    allkeys=np.load(PAPER/"keys.npy",mmap_mode="r")
    keys=allkeys[target]
    assert len(lookup)==len(counts)==17556 and np.all(labels.sum(1)==1)
    errors=[]; colliders=[]; indistinguishable=[]
    for i,n in enumerate(counts):
        ix=pool[i,:n]
        order=numpy124_argsort(scores[i,:n].tolist())[::-1]
        errors.append(not labels[i,order[0]])
        same=np.all(fp[ix]==fp[ix[labels[i,:n]][0]],axis=1)
        # This representation-specific oracle is granted the true fingerprint.
        assert (same & labels[i,:n]).sum()==1
        colliders.append(int(same.sum()-1))
        indistinguishable.append(bool(same[order[0]] and not labels[i,order[0]]))
    errors=np.array(errors); colliders=np.array(colliders); indistinguishable=np.array(indistinguishable)
    assert errors.sum()==8303
    chance=1/(colliders+1.)
    collisions=dict(spectra=len(chance),distinct_molecules=len(set(keys)),spectra_with_false_collision=int((colliders>0).sum()),
                    molecules_ever_with_false_collision=len(set(keys[colliders>0])),most_collision_decoys=int(colliders.max()),
                    ceiling=float(chance.mean()),unavoidable_expected_errors=float((1-chance).sum()),
                    actual_wrong_winner_sharing_target_fp=int(indistinguishable.sum()),
                    fraction_errors_sharing_target_fp=float(indistinguishable.sum()/errors.sum()))
    report=dict(model="round four",target="paper exact pool",published_query=grouped(paper_peaks,counts,errors,keys),
                raw_release_query=grouped(raw_peaks,counts,errors,keys),fingerprint=collisions,
                nqueries_agree_peak_count=int((paper_peaks==raw_peaks).sum()))
    atomic_json(ROOT/"results/round6_sparse_evidence.json",report)
    x=report["published_query"]
    raw=report["raw_release_query"]
    ci=x["sparse_minus_rich_95_ci"]
    lines=["# Spectral evidence and fingerprint ambiguity",
           "",
           f"The model made {errors.sum():,} first-choice errors across {len(ids):,} paper test spectra. "
           "For each spectrum, we counted positive-intensity peaks below the precursor by more than "
           "the larger of 0.020 Da and 20 ppm. This excludes the precursor and heavier peaks. "
           "A retained peak is spectral evidence, though multiple peaks need not represent independent fragments.",
           "", "| Fragment-like peaks | Spectra | Observed error | Error with common list-size mix |",
           "|---|---:|---:|---:|",
           *[f"| {r['group']} | {r['spectra']:,} | {r['error_rate']:.2%} | {r['adjusted_error_rate']:.2%} |" for r in x["by_peak"]],
           "",f"The 0–2 versus 50+ peak groups differed by **{100*x['adjusted_sparse_minus_rich']:+.2f} percentage "
           f"points** in adjusted error rate (95% molecule bootstrap {100*ci[0]:+.2f} to {100*ci[1]:+.2f}). "
           "Adjustment applies the same proportions of 1–16, 17–64, 65–255 and 256 candidate lists to each peak "
           "group. The interval resamples molecules and keeps those standard weights fixed. This is an observed "
           "association. Molecular class, instrument and collision energy may also influence difficulty.",
           "",f"The queries in the reproduction package contained at most {x['max_peaks']} qualifying peaks. "
           f"Repeating the analysis with the original v1.5 peak lists matched by spectrum ID gave a maximum of "
           f"{raw['max_peaks']} and an adjusted sparse-minus-rich difference of "
           f"{100*raw['adjusted_sparse_minus_rich']:+.2f} points. The numerical file includes every peak-count × "
           "candidate-count cell for both representations.", "",
           "## Ambiguity of the molecular fingerprint",
           "",f"For **{collisions['spectra_with_false_collision']:,} spectra** ({100*np.mean(colliders>0):.2f}%), "
           "at least one candidate with different 2D connectivity had exactly the same 4,096 Morgan fingerprint "
           "bits as the target. Giving an oracle the true fingerprint and choosing uniformly from the matches "
           f"would place the target first **{chance.mean():.2%}** of the time across the full pool. "
           f"That corresponds to {collisions['unavoidable_expected_errors']:.1f} expected errors from ties alone.",
           "",f"Among the model’s {errors.sum():,} actual mistakes, the winning incorrect candidate shared all "
           f"target fingerprint bits in {indistinguishable.sum():,} cases ({np.mean(indistinguishable[errors]):.2%}). "
           "The remaining mistakes involved structures the fingerprint distinguishes. A graph representation or "
           "fragment-specific evidence could distinguish some fingerprint collisions. Neither this measurement "
           "nor a small number of peaks establishes that two structures are physically indistinguishable by MS/MS.",
           "", "[All strata and bootstrap intervals](results/round6_sparse_evidence.json) · "
           "[Shortlist and error analysis](ROUND4_SHORTLIST_AND_ERROR_AUDIT.md)"]
    (ROOT/"SPECTRAL_EVIDENCE_AUDIT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(json.dumps(dict(peak=x["by_peak"],difference=x["adjusted_sparse_minus_rich"],ci=ci,
                          raw_difference=raw["adjusted_sparse_minus_rich"],collision=collisions)),flush=True)


if __name__=="__main__":
    main()

