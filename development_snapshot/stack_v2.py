"""Fit candidate-ranking weights on grouped validation folds; apply frozen rule to test.

Each feature comes from a named expert, standardized over the valid candidates
within a spectrum. Differential reliability by candidate count is an optional
interaction. Neither candidate position nor any target identifier is a feature.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.optimize import minimize
from experiment import atomic_json, rank_metrics
import torch

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CACHE = Path(os.environ.get("MASSSPECGYM_DATA_DIR", ROOT.parents[1] / "work/massspecgym_data")) / "cache"
EXPERTS = ("mist_v2_cosine", "mist_v2_likelihood", "mist_v2_balanced",
           "dual_epoch6", "structure_prior_v2", "nn_transfer", "fragment_evidence_v2")
SEED = 3089
FREEZE = RESULTS / "stack_v2_freeze.json"


def read_inputs(fold, names):
    base = None
    expert_scores = []
    provenance = {}
    raw_cosine = None
    for name in names:
        src = RESULTS / f"{name}_full_{fold}.scores.npz"
        with np.load(src, allow_pickle=False) as archive:
            if str(archive["fold"]) != fold:
                raise ValueError(f"{src}: wrong fold")
            fields = {k: archive[k] for k in ("counts", "rows", "labels", "query_ids")}
            if base is None:
                base = fields
            elif any(not np.array_equal(fields[k], base[k]) for k in fields):
                raise ValueError(f"{name}: rows, labels, or candidate lists differ")
            raw = archive["scores"].astype("float32", copy=False)
            valid = np.arange(raw.shape[1]) < base["counts"][:, None]
            if raw.shape != fields["labels"].shape or not np.isfinite(raw[valid]).all():
                raise ValueError(f"{name}: invalid scores")
            if name == "mist_v2_cosine":
                raw_cosine = raw.copy()
            raw[~valid] = 0
            m = raw.sum(1, dtype="float64") / base["counts"]
            raw -= m[:, None]
            raw[~valid] = 0
            sd = np.sqrt(np.einsum("ij,ij->i", raw, raw) / base["counts"])
            raw /= np.maximum(sd, 1e-9)[:, None]
            expert_scores.append(raw)
            provenance[name] = hashlib.sha256(src.read_bytes()).hexdigest()
    n = 19429 if fold == "val" else 17556
    if len(base["rows"]) != n or len(np.unique(base["rows"])) != n or not (base["labels"].sum(1)==1).all():
        raise ValueError("Expected every official spectrum with exactly one positive")
    folds = np.load(CACHE/"folds.npy", mmap_mode="r")
    query_ids = np.load(CACHE/"query_ids.npy", mmap_mode="r")
    official_rows = np.flatnonzero(folds == (1 if fold == "val" else 2))
    if not np.array_equal(np.sort(base["rows"]), official_rows):
        raise ValueError("Rows differ from the official fold")
    if not np.array_equal(query_ids[base["rows"]], base["query_ids"]):
        raise ValueError("Query assignments differ from the official fold")
    offsets = np.load(CACHE/"candidate_offsets.npy", mmap_mode="r")
    pos = np.load(CACHE/"candidate_positive.npy", mmap_mode="r")
    q = base["query_ids"]
    if not np.array_equal(offsets[q+1]-offsets[q],base["counts"]):
        raise ValueError("Candidate counts differ from the official lists")
    selected_label = base["labels"].argmax(1)
    if (selected_label >= base["counts"]).any() or not pos[offsets[q]+selected_label].all():
        raise ValueError("Positive target differs from official candidate labels")
    base["raw_cosine"] = raw_cosine
    return base, expert_scores, provenance


def gates(counts):
    # Near zero for typical large lists; smooth change across shorter lists.
    return np.log2(np.maximum(counts, 1) / 256.).clip(-6, 0).astype("float32") / 4


def mixture(scores, indices, pars, counts):
    rows = np.asarray(indices)
    p = len(scores)
    gate = gates(counts[rows])
    z = np.zeros((len(rows), scores[0].shape[1]), "float32")
    for i, x in enumerate(scores):
        w = pars[i] if len(pars) == p else pars[i] + gate[:, None] * pars[p+i]
        z += w * x[rows]
    return z


def fit_weights(scores, base, indices, conditional):
    # One representative per molecule plus sampled spectra prevent large
    # technical-replicate series from dominating the calibration set.
    xs = [x[indices].copy() for x in scores]
    counts = base["counts"][indices]
    ys = base["labels"][indices].argmax(1)
    valid = np.arange(xs[0].shape[1]) < counts[:, None]
    gate = gates(counts)
    row = np.arange(len(counts))
    p = len(xs)
    def objective(params):
        w = params.astype("float32")
        z = np.zeros_like(xs[0])
        for i, x in enumerate(xs):
            wi = w[i] if not conditional else w[i] + w[p+i]*gate[:, None]
            z += wi * x
        z[~valid] = -np.inf
        z -= z.max(1, keepdims=True)
        target = z[row, ys].copy()
        np.exp(z, out=z)
        denom = z.sum(1)
        loss = (np.log(denom)-target).mean(dtype="float64")
        z /= denom[:, None]
        z[row, ys] -= 1
        dx = np.stack([np.einsum("ij,ij->i", z, x) for x in xs])
        grad = dx.mean(1, dtype="float64")
        if conditional:
            grad = np.r_[grad, (dx * gate).mean(1, dtype="float64")]
        reg = .003
        return loss + reg * (params @ params)/2, grad + reg * params
    init = np.zeros(p*(2 if conditional else 1))
    init[0] = 1.
    result = minimize(objective, init, jac=True, method="L-BFGS-B",
                      bounds=[(-8,8)]*len(init), options={"maxiter":60,"ftol":1e-8})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError("Fit failed")
    return result.x.astype("float32")


def hits(scores, base, ind):
    valid = np.arange(scores.shape[1]) < base["counts"][ind,None]
    scores[~valid] = -np.inf
    top = scores == scores.max(1, keepdims=True)
    return ((top & base["labels"][ind]).any(1) / top.sum(1))


def select_rule(names, scores, b, fold, train):
    families = ["expert:"+name for name in names]+["global", "count_conditional"]
    oof = {f:np.zeros(len(fold)) for f in families}
    for k in range(3):
        v = np.flatnonzero(fold==k)
        for name, x in zip(names,scores):
            oof["expert:"+name][v] = hits(x[v], b, v)
        for f in families[len(names):]:
            w = fit_weights(scores, b, train[fold[train]!=k], f=="count_conditional")
            oof[f][v] = hits(mixture(scores, v, w, b["counts"]), b, v)
    values = {f:float(h.mean()) for f,h in oof.items()}
    winner = max(values, key=values.get)
    if winner.startswith("expert:"):
        params = np.eye(len(names))[names.index(winner.split(":")[1])]
    else:
        params = fit_weights(scores, b, train, winner=="count_conditional")
    return dict(experts=names, weights=params.tolist(), family=winner, oof_scores=values)


def fit():
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    b, scores, shas = read_inputs("val", EXPERTS)
    mol = np.load(CACHE/"query_molecule_indices.npy", mmap_mode="r")[b["query_ids"]]
    keys = np.load(CACHE/"inchikeys.npy", mmap_mode="r")[mol]
    unique, identity = np.unique(keys, return_inverse=True)
    rng = np.random.default_rng(SEED)
    groups = np.arange(len(unique))
    rng.shuffle(groups)
    assignment = np.empty(len(groups), int)
    assignment[groups] = np.arange(len(groups))%3
    fold = assignment[identity]
    permutation = rng.permutation(len(fold))
    first = permutation[np.unique(identity[permutation], return_index=True)[1]]
    extra = rng.choice(np.setdiff1d(np.arange(len(fold)), first), 2000, replace=False)
    train = np.sort(np.r_[first, extra])
    primary = select_rule(EXPERTS, scores, b, fold, train)
    ablations = {}
    for key, names in (("mist_only", EXPERTS[:3]), ("without_fragment", EXPERTS[:-1])):
        xs = [scores[EXPERTS.index(name)] for name in names]
        ablations[key] = select_rule(names, xs, b, fold, train)
    record = dict(**primary, ablations=ablations,
                  metric="pooled out-of-fold expected random-tie Hit@1",
                  grouped_folds=3, molecules=len(unique), calibration_rows=len(train),
                  seed=SEED, validation_sha256=shas, input_test=False,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    atomic_json(FREEZE, record)
    print(json.dumps(record, indent=2), flush=True)


def evaluate():
    frozen = json.loads(FREEZE.read_text())
    if frozen["source_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Scorer changed after freeze")
    for name in frozen["experts"]:
        src = RESULTS / f"{name}_full_val.scores.npz"
        if hashlib.sha256(src.read_bytes()).hexdigest() != frozen["validation_sha256"][name]:
            raise ValueError(f"Validation score provenance changed for {name}")
    b, scores, hashes = read_inputs("test", frozen["experts"])
    all_scores = mixture(scores, np.arange(len(b["rows"])), np.array(frozen["weights"],"float32"), b["counts"])
    mask = np.arange(all_scores.shape[1]) < b["counts"][:, None]
    all_scores[~mask] = -np.inf
    score_path = RESULTS/"stack_v2_full_test.scores.npz"
    stage = score_path.with_suffix(".partial")
    with stage.open("wb") as handle:
        np.savez_compressed(handle, scores=all_scores, fold=np.array("test"),
                            **{k:b[k] for k in ("labels","rows","query_ids","counts")})
    stage.replace(score_path)
    ablation_scores = {}
    for name, rule in frozen["ablations"].items():
        xs = [scores[frozen["experts"].index(n)] for n in rule["experts"]]
        ablation_scores[name] = mixture(xs, np.arange(len(b["rows"])), np.array(rule["weights"],"float32"), b["counts"])
    records = []
    baseline = []
    ids = np.load(CACHE/"candidate_indices.npy", mmap_mode="r")
    offsets = np.load(CACHE/"candidate_offsets.npy", mmap_mode="r")
    for i, (y, count, row, q) in enumerate(zip(b["labels"], b["counts"], b["rows"], b["query_ids"])):
        s = all_scores[i,:count]
        winner = int(torch.argsort(torch.from_numpy(s), descending=True)[0])
        records.append(dict(row=int(row),query=int(q),candidates=int(count),
                            prediction_molecule=int(ids[offsets[q]+winner]), **rank_metrics(s,y[:count])))
        for name, arr in ablation_scores.items():
            k = torch.argsort(torch.from_numpy(arr[i,:count]), descending=True)[0].item()
            records[-1][name+"_hit1"] = int(y[k])
        baseline.append(rank_metrics(b["raw_cosine"][i,:count], y[:count]))
    names = ("hit@1","hit@5","hit@20","expected_tie_hit@1")
    summary = {key:float(np.mean([r[key] for r in records])) for key in names}
    summary.update(fold="test", spectra=len(records), limit=0, selection=frozen["family"],
                   comparison_target=.4031, published_point_target_exceeded=summary["hit@1"]>.4031,
                   expert_test_sha256=hashes, freeze_sha256=hashlib.sha256(FREEZE.read_bytes()).hexdigest())
    mol = np.load(CACHE/"query_molecule_indices.npy", mmap_mode="r")[b["query_ids"]]
    keys = np.load(CACHE/"inchikeys.npy", mmap_mode="r")[mol]
    _, groups = np.unique(keys, return_inverse=True)
    sizes = np.bincount(groups)
    primary = np.array([r["hit@1"] for r in records])
    control = np.array([r["hit@1"] for r in baseline])
    ablation_hits = {k:np.array([r[k+"_hit1"] for r in records]) for k in ablation_scores}
    samples = [primary, primary-control] + [primary-h for h in ablation_hits.values()]
    sums = np.stack([np.bincount(groups, weights=w) for w in samples])
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(2000):
        draw = rng.integers(0,len(sizes),len(sizes))
        boot.append(sums[:,draw].sum(1)/sizes[draw].sum())
    ci = np.quantile(boot, [.025,.975], axis=0).T
    summary.update(mist_cosine_hit1=float(control.mean()), gain_vs_mist_cosine=float((primary-control).mean()),
                   molecule_bootstrap_95_ci=ci[0].tolist(), paired_gain_95_ci=ci[1].tolist(), molecules=len(sizes))
    summary["ablations"] = {
        k:dict(hit1=float(h.mean()), gain_with_full_model=float((primary-h).mean()),
               paired_gain_95_ci=ci[2+j].tolist(), family=frozen["ablations"][k]["family"])
        for j,(k,h) in enumerate(ablation_hits.items())
    }
    atomic_json(RESULTS/"stack_v2_full_test.json", dict(summary=summary, per_spectrum=records))
    target_string = "exceeded" if summary["published_point_target_exceeded"] else "fell below or equalled"
    report = [
        "# MassSpecGym formula-known structure retrieval",
        "",
        f"On all {len(records):,} official test spectra, the selected model ranked the recorded structure "
        f"first in **{summary['hit@1']:.2%}** of cases and in the first five in **{summary['hit@5']:.2%}**. "
        f"The test point estimate {target_string} the published **40.31%** for augmented MIST. "
        "This arithmetic comparison uses our official v1.5 evaluation. The audit's "
        "published reproduction package uses its own candidate ordering and tie convention. "
        "A paired replication on that package is reported separately when available. "
        "[Published comparator, Table 3](https://arxiv.org/html/2606.19624v2).",
        "",
        "| Measure | Result |", "|---|---:|",
        f"| Hit@1 with uniform tie resolution | {summary['expected_tie_hit@1']:.2%} |",
        f"| Hit@20 | {summary['hit@20']:.2%} |",
        f"| 95% molecule-bootstrap interval for Hit@1 | {ci[0,0]:.2%} to {ci[0,1]:.2%} |",
        f"| Locally evaluated pretrained MIST with cosine scoring | {control.mean():.2%} |",
        f"| Gain over that local control (paired 95% interval) | {(primary-control).mean()*100:+.2f} points "
        f"({ci[1,0]*100:+.2f} to {ci[1,1]*100:+.2f}) |",
        "", "| Prespecified ablation | Test Hit@1 | Full model gain (paired 95% interval) |",
        "|---|---:|---:|",
        *[f"| {k} | {v['hit1']:.2%} | {v['gain_with_full_model']*100:+.2f} points "
          f"({v['paired_gain_95_ci'][0]*100:+.2f} to {v['paired_gain_95_ci'][1]*100:+.2f}) |"
          for k,v in summary["ablations"].items()],
        "", "## How the model was chosen", "",
        f"The selected family was `{frozen['family']}`. A three-fold comparison kept spectra from each "
        "validation molecule together and scored every validation spectrum out of fold. The scalar "
        "stack uses a linear combination of expert scores standardized within each candidate list. "
        "The conditional version also learns how weights vary with list length. After choosing the family, "
        "we refit its parameters on the validation calibration sample and froze them before test scoring.",
        "", "| Family | Out-of-fold expected Hit@1 |", "|---|---:|",
        *[f"| {f} | {v:.2%} |" for f,v in frozen['oof_scores'].items()],
        "", "The pretrained MIST checkpoint benefits from external synthetic spectra. "
        "Its contribution is measured by running the unmodified cosine scoring control on the same candidates. "
        "[Pretrained checkpoint release](https://zenodo.org/records/23303289).",
        "", "An earlier experiment had already opened this public test fold. This follow-up selected its "
        "new scoring weights on validation. A fresh external dataset would provide a fully independent "
        "replication. Bootstrap intervals cover variation across test molecules for these fixed models.",
        "", "The frozen weights and score hashes are in [stack_v2_freeze.json](results/stack_v2_freeze.json). "
        "All per-spectrum measurements are in [stack_v2_full_test.json](results/stack_v2_full_test.json).",
    ]
    (ROOT/"MIST_V2_RESULTS.md").write_text("\n".join(report)+"\n",encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["fit","evaluate"])
    args=parser.parse_args()
    torch.set_num_threads(1)
    fit() if args.action=="fit" else evaluate()
