"""Audit shortlist ceilings and structure similarity of errors for frozen round four."""
import json
from pathlib import Path
import numpy as np
from paper_quicksort import numpy124_argsort
from round3_geometry import WORK,ROOT,PAPER
from experiment import atomic_json

K=(1,5,12,20,50,100)

def bootstrap_delta(deltas,identities):
    _,ix=np.unique(identities,return_inverse=True)
    n=np.bincount(ix)
    sums=np.bincount(ix,weights=deltas)
    rng=np.random.default_rng(317)
    simulated=[]
    for _ in range(5000):
        draw=rng.integers(len(n),size=len(n))
        simulated.append(sums[draw].sum()/n[draw].sum())
    return np.quantile(simulated,[.025,.975]).tolist()

def main():
    scores=np.load(WORK/"round6/paper/round4.npy",mmap_mode="r")
    pool=np.load(PAPER/"pool.npy",mmap_mode="r")
    target=np.load(PAPER/"target.npy")
    keys=np.load(PAPER/"keys.npy",mmap_mode="r")[target]
    y=np.load(PAPER/"labels.npy")
    counts=np.load(PAPER/"counts.npy")
    fp=np.load(PAPER/"fp.npy",mmap_mode="r")
    ranks=[]; ties=[]
    winner_similarity=[]; comparison=[]; percentiles=[]
    for i,n in enumerate(counts):
        order=numpy124_argsort(scores[i,:n].tolist())[::-1]
        true=y[i,:n]
        rank=np.flatnonzero(true[order])[0]+1
        ranks.append(rank)
        best=scores[i,:n][true].max()
        ahead=int(np.sum(scores[i,:n]>best))
        equal=(scores[i,:n]==best)
        ties.append((ahead,int(equal.sum()-(equal&true).sum()+1)))
        if rank==1:
            winner_similarity.append(np.nan);comparison.append(np.nan);percentiles.append(np.nan)
            continue
        predicted=order[0]
        bits=fp[pool[i,:n]]
        ref=fp[target[i]]
        inter=np.bitwise_count(bits&ref).sum(1)
        union=np.bitwise_count(bits|ref).sum(1)
        sim=inter/np.maximum(union,1)
        v=float(sim[predicted])
        winner_similarity.append(v)
        background=~true.copy()
        background[predicted]=False
        # When another string has the same connectivity as the predicted one,
        # it is still another listed decoy; all listed alternatives have equal weight.
        others=sim[background]
        comparison.append(float(others.mean()) if len(others) else np.nan)
        percentiles.append(float(np.mean((others<v)+0.5*(others==v))) if len(others) else np.nan)
    ranks=np.asarray(ranks)
    wrong=ranks>1
    winner=np.asarray(winner_similarity)
    comparison=np.asarray(comparison)
    percentiles=np.asarray(percentiles)
    eligible=np.isfinite(comparison)
    delta=winner[eligible]-comparison[eligible]
    t=np.array(ties)
    def stats(mask):
        matched=mask & eligible
        return dict(spectra=int(mask.sum()),errors=int((mask & wrong).sum()),comparable_errors=int(matched.sum()),
                    hit1=float(np.mean(ranks[mask]==1)),
                    shortlist={str(k):float(np.mean(ranks[mask]<=k)) for k in K},
                    wrong_winner_similarity=float(winner[matched].mean()) if matched.any() else None,
                    alternative_decoy_similarity=float(comparison[matched].mean()) if matched.any() else None,
                    winner_percentile=float(percentiles[matched].mean()) if matched.any() else None)
    all_=stats(np.ones(len(ranks),bool))
    strata={n:stats(m) for n,m in (("1–16",counts<=16),("17–64",(counts>16)&(counts<=64)),
                                     ("65–255",(counts>64)&(counts<256)),("256",counts==256))}
    short={}
    for k in K:
        correct=int((ranks<=k).sum())
        # Best / worst possible within tied scores, independent of candidate file order.
        short[k]=dict(correct=correct,rate=correct/len(ranks),missing=int(len(ranks)-correct),
                      optimistic=float((t[:,0]<k).mean()),pessimistic=float((t[:,0]+t[:,1]<=k).mean()))
    reference=json.loads((ROOT/"results/duel4_combined.json").read_text())["duel"]
    for idx,k in enumerate((1,5,20),start=1):
        np.testing.assert_allclose(reference[idx], short[k]["rate"],rtol=0,atol=1e-12)
    ci=bootstrap_delta(delta,keys[eligible])
    needed=int(np.ceil(.9*len(ranks)))
    minimum_k=int(np.sort(ranks)[needed-1])
    hits=int((ranks==1).sum())
    obj=dict(model="round four combined",pool="published Table 3",sizes=strata,overall=all_,
             coverage=short,empirical_k_for_90_percent=minimum_k,required_hits=needed,current_hits=hits,
             mean_paired_similarity_delta=float(delta.mean()),molecule_bootstrap_95_ci=ci)
    atomic_json(ROOT/"results/round6_round4_error_audit.json",obj)
    lines=[
        "# What a 90% top-one target would require",
        "",
        f"The frozen fourth-round model placed the correct structure first for **{hits:,} of {len(ranks):,} spectra "
        f"({hits/len(ranks):.2%})** on the exact published formula-known candidate lists. A 90% score would require "
        f"{needed:,} first-place identifications, or **{needed-hits:,} more**. With these rankings, the smallest "
        f"shortlist that covers 90% of targets contains **{minimum_k} candidates**. Even a perfect decision among "
        "a shorter list cannot recover structures excluded from it.",
        "", "| Shortlist length | Correct structure present | Coverage | Correct structure absent |",
        "|---:|---:|---:|---:|",
        *[f"| {k} | {v['correct']:,} | {v['rate']:.2%} | {v['missing']:,} |" for k,v in short.items()],
        "", "Coverage uses the paper’s tie ordering and each spectrum’s entire candidate list. Once the shortlist "
        "length exceeds the number of supplied candidates, every target is included by construction. "
        "Coverage measures the upper limit for a perfect reranker restricted to that shortlist.",
        "", "## How close are the wrong first choices?",
        "", f"For {eligible.sum():,} mistaken rankings with at least one other incorrect candidate, the wrong first "
        f"choice had mean Tanimoto similarity **{all_['wrong_winner_similarity']:.3f}** to the target. "
        f"The other incorrect candidates for those same spectra averaged **{all_['alternative_decoy_similarity']:.3f}**. "
        f"The mean within-spectrum difference was **{delta.mean():+.3f}** "
        f"(95% molecule-cluster bootstrap interval {ci[0]:+.3f} to {ci[1]:+.3f}). "
        "Each query contributes equally. Similarity uses radius-2, 4,096-bit Morgan fingerprints without chirality. "
        "A higher similarity indicates shared local molecular environments. Confirming which arrangement produced "
        "the spectrum requires additional evidence.",
        "", "| Candidate count | Spectra | Top-one errors | Comparable errors | Wrong winner similarity | Other decoy similarity | Winner percentile against other decoys |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[f"| {n} | {v['spectra']:,} | {v['errors']:,} | {v['comparable_errors']:,} | "
          f"{v['wrong_winner_similarity']:.3f} | {v['alternative_decoy_similarity']:.3f} | {v['winner_percentile']:.1%} |"
          for n,v in strata.items()],
        "", "The background excludes the winner and every correct candidate. The percentile gives half credit "
        "for a tie in fingerprint similarity. Repeated acquisitions of a molecule remain together in the bootstrap. "
        "These are descriptive diagnostics for a model evaluated previously on the same public data.",
        "", "[Full numerical audit](results/round6_round4_error_audit.json) · "
        "[Fourth-round model](ROUND4_RESULT.md)",
    ]
    (ROOT/"ROUND4_SHORTLIST_AND_ERROR_AUDIT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(json.dumps(obj,indent=2),flush=True)

if __name__=="__main__":
    main()
