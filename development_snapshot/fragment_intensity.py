"""Train a marked fragment detection model against structurally close isomers."""
import json
import fragment_likelihood as pilot
import numpy as np
import torch
from torch.nn import functional as F
from round8_evaluate import load, normalized, tied, official

OUT = pilot.WORK/"fragment_intensity"
MODEL = pilot.ROOT/"references/fragment_intensity.pt"


def observation(peaks, lookup):
    bins, weights = next(pilot.events(peaks))
    tokens = lookup[bins]
    out = np.zeros((len(peaks), int(lookup.max())+1), dtype=np.float32)
    rows, cols = np.where((tokens >= 0) & (weights > 0))
    np.maximum.at(out, (rows, tokens[rows, cols]), weights[rows, cols])
    return out


class Detector(pilot.Detector):
    def __init__(self, width):
        super().__init__(2 * width)


def likelihood(logits, observed):
    detection, intensity = logits.chunk(2, dim=-1)
    present = observed > 0
    marks = -(intensity.sigmoid() - observed).square() / .18
    return (detection * present - F.softplus(detection) + marks * present).sum(-1)


def hard_negatives():
    cache = pilot.cache
    queries = np.unique(cache("query_ids")[cache("folds")==0])
    offsets, pool, labels = (cache(name) for name in
                             ("candidate_offsets","candidate_indices","candidate_positive"))
    packed, target = cache("fingerprints_packed"), cache("query_molecule_indices")
    hardest = {}
    popcount = np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1)
    for q in queries:
        sl = slice(offsets[q],offsets[q+1])
        candidates = pool[sl][~labels[sl].astype(bool)]
        reference = packed[target[q]]
        bits = packed[candidates]
        similarity = popcount[bits & reference].sum(1) / popcount[bits | reference].sum(1).clip(1)
        hardest[int(q)] = candidates[np.argsort(-similarity,kind="stable")[:12]]
    return hardest


@torch.inference_mode()
def score(split):
    from likelihood8 import load_data
    packed, groups, base, _, _, _ = load_data(split)
    state = torch.load(MODEL,weights_only=True)
    lookup = state["lookup"].numpy()
    model = Detector(int(lookup.max()+1))
    model.load_state_dict(state["model"])
    model.eval()
    rows = np.flatnonzero(pilot.cache("folds") == (1 if split=="val" else 2))
    y = torch.from_numpy(observation(pilot.cache("peaks")[rows],lookup))
    c = pilot.conditions(rows)
    out = np.full_like(base,-np.inf)
    for ix, ids in groups:
        ix = np.asarray(ix)
        bits = pilot.folded(packed[ids])
        for condition in np.unique(c[ix]):
            group = ix[c[ix]==condition]
            pred = model(bits,torch.full((len(ids),),int(condition)))
            out[group,:len(ids)] = likelihood(pred[None],y[group,None]).numpy()
    np.testing.assert_array_equal(np.isfinite(out),np.isfinite(base))
    np.save(OUT/(split+".npy"),out)


def evaluate(split):
    root = pilot.ROOT/"results"
    old = json.loads((root/"fragment_likelihood_validation.json").read_text())
    _, y, valid, keys = load(split)
    path = pilot.WORK/"finalist9"/split
    base = np.load(path/"incumbent.npy") + np.load(path/"delta.npy")
    old_delta,_ = normalized(pilot.WORK/"fragment_likelihood"/(split+".npy"),valid,old["floor"])
    base += old["weight"]*old_delta
    record = root/"fragment_intensity_validation.json"
    if split=="val":
        d,floor = normalized(OUT/"val.npy",valid,None)
        weights = [0.,.125,.25,.5,1.]
        hits = np.stack([tied(base+w*d,y) for w in weights])
        groups = np.array_split(np.random.default_rng(337).permutation(np.unique(keys)),3)
        oof = np.empty(len(y))
        for group in groups:
            held = np.isin(keys,group)
            oof[held] = hits[hits[:,~held].mean(1).argmax(),held]
        best = hits.mean(1).argmax() if oof.mean()>hits[0].mean() else 0
        result = dict(grid=weights, validation=hits.mean(1).tolist(), grouped=float(oof.mean()),
                      weight=weights[best], floor=floor)
    else:
        frozen=json.loads(record.read_text())
        d,_=normalized(OUT/"paper.npy",valid,frozen["floor"])
        old_hits=official(base,y,valid)
        assert old_hits.sum(0).tolist()==[11251,14638,15710]
        new=official(base+frozen["weight"]*d,y,valid)
        result=dict(baseline=old_hits.mean(0).tolist(), metrics=new.mean(0).tolist(),
                    counts=new.sum(0).tolist(), delta=(new-old_hits).sum(0).tolist())
        record=root/"fragment_intensity_exact.json"
    record.write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=["val","paper"])
    args=parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    if args.split=="val":
        pilot.fit(5, hard_negatives(), model_type=Detector, observe=observation,
                  log_likelihood=likelihood, checkpoint=MODEL)
    elif json.loads((pilot.ROOT/"results/fragment_intensity_validation.json").read_text())["weight"]<=0:
        parser.error("The validation-selected weight is zero.")
    score(args.split)
    evaluate(args.split)
