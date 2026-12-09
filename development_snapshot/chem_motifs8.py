"""Score canonical, stereochemistry-free SMILES fragments as a train-only chemistry prior."""
import argparse
import json
import os
from pathlib import Path

for option in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[option] = "2"
import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1] / "work"
OUT = WORK / "density8/motifs"
CACHE = WORK / "massspecgym_data/cache"


def set_ids(split):
    from chem_density8 import fold_data, train_groups, sample_arrays
    if split == "train":
        groups = train_groups()
        positives, negatives = sample_arrays([(p, d[:4]) for p, d in groups])
        sample = np.r_[positives, negatives]
        ids, inverse = np.unique(sample, return_inverse=True)
        np.savez(OUT / "train_sample.npz", indices=inverse, y=(np.arange(len(sample)) < len(positives)))
    else:
        _, pool = fold_data(split)
        ids = np.unique(pool[pool >= 0])
    np.save(OUT / (split + "_ids.npy"), ids)


def canonical_string(raw):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        raise ValueError("Invalid input structure")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def canonicalize(split):
    ids = np.load(OUT / (split + "_ids.npy"))
    folder = WORK / "paper_table3" if split == "paper" else CACHE
    dest = OUT / (split + "_strings.txt")
    stage = dest.with_suffix(".tmp")
    idx = 0
    with (folder / "molecule_smiles.jsonl").open(encoding="utf8") as handle, stage.open("w", encoding="utf8") as out:
        for i, line in enumerate(handle):
            if i != ids[idx]:
                continue
            out.write(canonical_string(json.loads(line)) + "\n")
            idx += 1
            if idx == len(ids):
                break
    assert idx == len(ids)
    stage.replace(dest)
    print(split, idx, "canonical structures", flush=True)


def text_features():
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(analyzer="char", ngram_range=(2,6), n_features=2**18, binary=True,
                             alternate_sign=False, lowercase=False, norm=None, dtype=np.float32)


def train():
    from sklearn.linear_model import LogisticRegression
    from scipy.sparse import vstack
    strings = (OUT / "train_strings.txt").read_text().splitlines()
    transform = text_features()
    # Separate documents by blank guards, allowing prefix/suffix motifs to be learned.
    blocks = [transform.transform(["^" + text + "$" for text in strings[i:i+4096]])
              for i in range(0, len(strings), 4096)]
    with np.load(OUT / "train_sample.npz") as sample:
        x = vstack(blocks, format="csr")[sample["indices"]]
        y = sample["y"]
    # Class-conditional document frequency ratios stabilize rare chemical fragments.
    pos = np.asarray(x[y].sum(0)).ravel()
    neg = np.asarray(x[~y].sum(0)).ravel()
    ratio = np.log((pos + 1.0) / (neg * (y.sum() / (~y).sum()) + 1.0)).astype(np.float32)
    classifier = LogisticRegression(C=.04, max_iter=200, solver="liblinear", class_weight="balanced",
                                    random_state=824, tol=.001)
    classifier.fit(x.multiply(ratio), y)
    weight = classifier.coef_.ravel() * ratio
    np.save(OUT / "ngram_weight.npy", weight.astype(np.float32))
    print("train strings", len(strings), "nonzero fragment weights", np.count_nonzero(weight), flush=True)


def score(split):
    from chem_density8 import fold_data
    if split == "paper":
        assert (OUT / "freeze.json").is_file()
    packed, pool = fold_data(split)
    ids = np.load(OUT / (split + "_ids.npy"))
    strings = (OUT / (split + "_strings.txt")).read_text().splitlines()
    assert len(ids) == len(strings)
    weight = np.load(OUT / "ngram_weight.npy")
    transform = text_features()
    lookup = np.full(len(packed), -np.inf, dtype=np.float32)
    for i in range(0, len(ids), 4096):
        text = ["^" + s + "$" for s in strings[i:i+4096]]
        lookup[ids[i:i+4096]] = transform.transform(text) @ weight
    scores = np.where(pool >= 0, lookup[pool], -np.inf)
    assert np.array_equal(np.isfinite(scores), pool >= 0)
    np.save(OUT / (split + ".npy"), scores)


def select():
    from chem_density8 import top1
    base = np.load(WORK / "round6/val/round4.npy")
    scores = np.load(OUT / "val.npy")
    with np.load(ROOT / "results/mist_v2_cosine_full_val.scores.npz") as info:
        y, q = info["labels"], info["query_ids"]
    keys = np.load(CACHE / "inchikeys.npy", mmap_mode="r")[np.load(CACHE / "query_molecule_indices.npy")[q]]
    grid = [0., .0625, .125, .25, .5, 1.]
    curve = np.stack([top1(base if w == 0 else base + w*scores, y) for w in grid])
    folds = np.array_split(np.random.default_rng(337).permutation(np.unique(keys)), 3)
    oof = np.empty(len(y))
    weights = []
    for fold in folds:
        held = np.isin(keys, fold)
        best = curve[:, ~held].mean(1).argmax()
        oof[held] = curve[best, held]
        weights.append(grid[best])
    result = dict(grid=grid, validation=curve.mean(1).tolist(), chosen=grid[curve.mean(1).argmax()],
                  grouped_weights=weights, grouped_oof=oof.mean(), structure_only=top1(scores,y).mean())
    (OUT / "freeze.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["ids", "canonicalize", "train", "score", "select"])
    parser.add_argument("split", choices=["train","val","paper"], nargs="?", default="train")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "ids":
        set_ids(args.split)
    elif args.action == "canonicalize":
        canonicalize(args.split)
    elif args.action == "train":
        train()
    elif args.action == "score":
        score(args.split)
    else:
        select()
