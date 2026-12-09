"""Apply the v1.5 validation freeze to each exact Table 3 test candidate list."""
import hashlib
import json

from stack_v2 import CACHE, EXPERTS, FREEZE, RESULTS, ROOT, SEED, mixture
from experiment import atomic_json
from paper_quicksort import numpy124_argsort
import numpy as np

PAPER = ROOT.parents[1] / "work/paper_table3"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def main():
    freeze = json.loads(FREEZE.read_text())
    if tuple(freeze["experts"]) != EXPERTS or freeze["source_sha256"] != digest(ROOT/"stack_v2.py"):
        raise ValueError("Validation freeze does not match calibration code")
    baseline_path = RESULTS/"table3_released_exact_full_test.json"
    release = json.loads(baseline_path.read_text())
    reference = {r["row"]:r["hit@1"] for r in release["per_spectrum"]}
    rows = np.flatnonzero(np.load(CACHE/"folds.npy",mmap_mode="r")==2)
    qids = np.load(CACHE/"query_ids.npy",mmap_mode="r")[rows]
    counts = np.load(PAPER/"counts.npy")
    labels = np.load(PAPER/"labels.npy")
    keys = np.load(PAPER/"keys.npy",mmap_mode="r")[np.load(PAPER/"target.npy")]
    pool = np.load(PAPER/"pool.npy",mmap_mode="r")
    valid = pool>=0
    if not np.array_equal(valid,np.arange(256)<counts[:,None]):
        raise ValueError("Non-contiguous candidate mask")
    if sorted(reference) != rows.tolist() or not np.all(labels.sum(1)>=1):
        raise ValueError("Target coverage mismatch")
    base = np.array([reference[int(r)] for r in rows],float)
    if round(100*base.mean(),2) != 40.31:
        raise ValueError("Published reference reproduction differs from 40.31%")
    experts = {}
    hashes = {n:digest(PAPER/(n+".npy")) for n in ("pool","counts","labels","target")}
    for n in EXPERTS:
        path = PAPER/(n+".npy")
        hashes[n] = digest(path)
        raw = np.load(path).astype("float32",copy=False)
        if raw.shape!=labels.shape or not np.isfinite(raw[valid]).all():
            raise ValueError(f"{n}: missing candidate scores")
        if n == "mist_v2_cosine":
            control = raw.copy()
        # Exact float32 normalization from the frozen stack_v2.read_inputs.
        raw[~valid] = 0
        m = raw.sum(1, dtype="float64") / counts
        raw -= m[:, None]
        raw[~valid] = 0
        sd = np.sqrt(np.einsum("ij,ij->i", raw, raw) / counts)
        raw /= np.maximum(sd, 1e-9)[:, None]
        experts[n] = raw
    rules = {"primary":freeze, **freeze["ablations"]}
    matrices = {"mist_cosine":control}
    for name,rule in rules.items():
        matrices[name] = mixture([experts[n] for n in rule["experts"]], np.arange(len(rows)),
                                 np.array(rule["weights"],"float32"),counts)
    records = []
    for i,n in enumerate(counts):
        y = labels[i,:n]
        record = dict(row=int(rows[i]),query=int(qids[i]),candidates=int(n),published_hit1=int(base[i]))
        for name,m in matrices.items():
            s = m[i,:n]
            order = numpy124_argsort(s.tolist())[::-1]
            if name=="primary":
                tied = s==s.max()
                record["expected_tie_hit@1"] = float((y & tied).sum()/tied.sum())
                for k in (1,5,20):
                    record[f"hit@{k}"] = int(y[order[:k]].any())
                record["prediction_molecule"] = int(pool[i,order[0]])
            else:
                record[name+"_hit1"] = int(y[order[0]])
        records.append(record)
    primary = np.array([r["hit@1"] for r in records],float)
    controls = {"published_augmented_mist":base}
    for k in matrices:
        if k != "primary":
            controls[k] = np.array([r[k+"_hit1"] for r in records],float)
    _, group = np.unique(keys,return_inverse=True)
    size = np.bincount(group)
    sums = np.array([np.bincount(group,weights=w) for w in
                     [primary]+[primary-h for h in controls.values()]])
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(5000):
        ind = rng.integers(len(size),size=len(size))
        boot.append(sums[:,ind].sum(1)/size[ind].sum())
    ci = np.quantile(boot,[.025,.975],axis=0).T
    summary = {k:float(np.mean([r[k] for r in records])) for k in
               ("hit@1","hit@5","hit@20","expected_tie_hit@1")}
    paired = {name:dict(hit1=float(h.mean()),gain=float((primary-h).mean()),
                        paired_gain_95_ci=ci[j+1].tolist()) for j,(name,h) in enumerate(controls.items())}
    summary.update(fold="test", pool="exact published MassSpecGym in the Wild Table 3",
                   spectra=len(records), molecules=len(size), correct=int(primary.sum()), comparisons=paired,
                   hit1_95_ci=ci[0].tolist(), seed=SEED, resamples=5000,
                   frozen_rule_sha256=digest(FREEZE), paper_source_sha256=digest(ROOT/"paper_stack.py"),
                   validation_family=freeze["family"], score_and_input_sha256=hashes,
                   reference_report_sha256=digest(baseline_path),
                   tie_convention="descending reversal of NumPy 1.24 argsort",
                   model_selection="official v1.5 validation folds")
    dest = RESULTS/"table3_stack_exact_full_test.json"
    atomic_json(dest,dict(summary=summary,per_spectrum=records))
    pc = paired["published_augmented_mist"]
    lines = [
        "# Exact Table 3 replication",
        "",
        f"The frozen scoring rule ranked the recorded structure first for **{int(primary.sum()):,} of "
        f"{len(rows):,} spectra ({primary.mean():.2%})**. The released reference predictions gave "
        f"**{int(base.sum()):,} correct ({base.mean():.2%})** on the same spectra, targets, candidate "
        "structures and sorting convention. Both used the authors’ released formula-known test pool. "
        "[MassSpecGym in the Wild, Table 3](https://arxiv.org/html/2606.19624v2).",
        "",
        f"The paired difference was **{pc['gain']*100:+.2f} percentage points**. A 5,000-resample "
        f"bootstrap clustered by {len(size):,} molecules gave a 95% interval of "
        f"**{pc['paired_gain_95_ci'][0]*100:+.2f} to {pc['paired_gain_95_ci'][1]*100:+.2f} points**. "
        f"Hit@5 was {summary['hit@5']:.2%}, Hit@20 was {summary['hit@20']:.2%}, and expected "
        f"Hit@1 with uniform tie resolution was {summary['expected_tie_hit@1']:.2%}.",
        "",
        "| Comparison model on the exact paper candidates | Hit@1 | Full-model gain (paired 95% interval) |",
        "|---|---:|---:|",
        *[f"| {name.replace('_',' ')} | {v['hit1']:.2%} | {100*v['gain']:+.2f} points "
          f"({100*v['paired_gain_95_ci'][0]:+.2f} to {100*v['paired_gain_95_ci'][1]:+.2f}) |"
          for name,v in paired.items()],
        "", "The full rule and each ablation were selected on the official v1.5 validation fold. "
        "We applied those frozen choices to the paper candidates. The prior project had already reported "
        "test results on the official release. These intervals measure variation across molecules for "
        "fixed models and exclude uncertainty across retraining seeds.",
        "", "[Frozen choices](results/stack_v2_freeze.json) · "
        "[Per-spectrum predictions](results/table3_stack_exact_full_test.json) · "
        "[Official v1.5 results](MIST_V2_RESULTS.md)",
    ]
    (ROOT/"TABLE3_RESULT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
