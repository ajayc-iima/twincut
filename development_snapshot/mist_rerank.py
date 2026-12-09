"""Run the published MSG augmented MIST weights and score complete candidate sets."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import types
import os
import numpy as np
import torch
from experiment import CACHE, Cache

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1] / "work"
UPSTREAM = WORK / "mist_v2" / "src"
RESULTS = ROOT / "results"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_model():
    artifacts = json.loads((UPSTREAM / "mist/artifacts.json").read_text())["artifacts"]
    for key in ("msg-aug", "msg-compact"):
        assert digest(WORK / artifacts[key]["filename"]) == artifacts[key]["sha256"]
    sys.path.insert(0, str(UPSTREAM))
    # Native ARM64 environment: feed exact vocab constants exported using RDKit.
    vocab = types.ModuleType("mist.utils.chem_utils")
    vocab.__dict__.update(json.loads((ROOT / "mist_constants.json").read_text()))
    vocab.NORM_VEC = np.asarray(vocab.NORM_VEC)
    sys.modules[vocab.__name__] = vocab
    from mist.models import ScaledMIST
    ckpt = torch.load(WORK / artifacts["msg-aug"]["filename"], weights_only=True, map_location="cpu")
    model = ScaledMIST(**ckpt["config"]["model"])
    model.load_state_dict(ckpt["ema_model"], strict=True)
    return model.eval()


def predict(model, fold):
    part = WORK / "data/compact/msg" / fold / "part_00000"
    fields = dict(form_vec="form_vec", ion_vec="ion_vec", intens="intens", types="peak_type",
                  num_peaks="lengths", instruments="instruments")
    arrays = {key: np.load(part / (value + ".npy"), mmap_mode="r") for key, value in fields.items()}
    n = len(arrays["num_peaks"])
    output = WORK / f"mist_v2_{fold}_prob.npy"
    if output.exists():
        return np.load(output, mmap_mode="r")
    stage = output.with_suffix(".partial.npy")
    result = np.lib.format.open_memmap(stage, mode="w+", dtype="float32", shape=(n,4096))
    order = np.argsort(arrays["num_peaks"], kind="stable")
    with torch.inference_mode():
        for start in range(0,n,48):
            ids = order[start:start+48]
            length = int(arrays["num_peaks"][ids].max())
            batch = {}
            for key, values in arrays.items():
                value = values[ids]
                if value.ndim >= 2:
                    value = value[:, :length]
                batch[key] = torch.from_numpy(value).to(torch.float32 if key in ("form_vec","intens") else torch.long)
            pred = model(batch)[0]
            assert torch.isfinite(pred).all()
            result[ids] = pred.numpy()
            if start % 1920 == 0:
                print(fold,start,n,flush=True)
    result.flush()
    del result
    stage.replace(output)
    return np.load(output, mmap_mode="r")


def score(data, fold, prob):
    rows = data.rows(fold)
    with (CACHE/"metadata.tsv").open(encoding="utf8") as file:
        all_ids = [r["identifier"] for r in csv.DictReader(file,delimiter="\t")]
    names = np.load(WORK / "data/compact/msg" / fold / "part_00000/names.npy")
    lookup = {s.split("_collision")[0]: i for i,s in enumerate(names)}
    assert len(lookup)==len(rows)==len(names)
    reordered = np.array([lookup[all_ids[i]] for i in rows])
    query = data.query_ids[rows]
    groups = {}
    for i,q in enumerate(query):
        groups.setdefault(int(q),[]).append(i)
    scores = {key:np.full((len(rows),256),-np.inf,np.float32) for key in ("cosine","likelihood","balanced")}
    counts = np.zeros(len(rows),dtype=np.int32)
    labels = np.zeros((len(rows),256),dtype=bool)
    for q,indices in groups.items():
        fp,y,_ = data.candidates(q)
        fp = fp.astype(np.float32)
        size = fp.sum(1).clip(1)
        p = np.asarray(prob[reordered[indices]]).clip(1e-6,1-1e-6)
        logodds = np.log(p)-np.log1p(-p)
        cos = (p@fp.T)/(np.linalg.norm(p,axis=1)[:,None]*np.sqrt(size))
        # Log likelihood differs by a query-wide additive constant.
        ll = logodds@fp.T
        # Compare to background odds among supplied candidates with Jeffreys smoothing.
        bg = (fp.sum(0)+0.5)/(len(fp)+1)
        balanced = (logodds-np.log(bg/(1-bg)))@fp.T
        for key, val in zip(scores,(cos,ll,balanced),strict=True):
            scores[key][indices,:len(fp)] = val
        counts[indices] = len(fp)
        labels[indices,:len(fp)] = y
    for key, value in scores.items():
        dest = RESULTS/f"mist_v2_{key}_full_{fold}.scores.npz"
        stage = dest.with_suffix(".partial")
        with stage.open("wb") as file:
            np.savez_compressed(file, scores=value, labels=labels, counts=counts, rows=rows,query_ids=query,fold=np.array(fold))
        stage.replace(dest)
    print(fold,"scores ready",flush=True)


if __name__=="__main__":
    torch.set_num_threads(int(os.getenv("MIST_THREADS","4")))
    net = load_model()
    cache = Cache()
    for split in ("val","test"):
        score(cache,split,predict(net,split))
