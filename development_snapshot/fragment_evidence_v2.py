"""Check whether one or two non-ring bond cuts explain observed fragment masses."""
from pathlib import Path
import json
import os
import time
import numpy as np
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.getenv("MASSSPECGYM_DATA_DIR", ROOT.parents[1]/"work/massspecgym_data")) / "cache"
RESULTS = ROOT / "results"
PT = Chem.GetPeriodicTable()
H = PT.GetMostCommonIsotopeMass(1)
E = 0.00054858
RDLogger.DisableLog("rdApp.warning")


def fragments(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid cached candidate structure")
    # DFS descendants of a bridge are precisely one of its detached components.
    masses, end, cut = [], [], []
    seen = set()
    def visit(atom):
        idx = atom.GetIdx()
        seen.add(idx)
        start = len(masses)
        isotope = atom.GetIsotope()
        mass = PT.GetMassForIsotope(atom.GetAtomicNum(), isotope) if isotope else PT.GetMostCommonIsotopeMass(atom.GetAtomicNum())
        masses.append(mass + H*atom.GetTotalNumHs())
        end.append(-1)
        for bond in atom.GetBonds():
            child = bond.GetOtherAtom(atom)
            if child.GetIdx() in seen:
                continue
            n = len(masses)
            visit(child)
            if not bond.IsInRing():
                cut.append(n)
        end[start] = len(masses)
    visit(mol.GetAtomWithIdx(0))
    if len(seen)!=mol.GetNumAtoms() or not cut:
        return (np.empty(0),)*2
    cs = np.r_[0.,np.cumsum(masses)]
    start = np.array(cut,dtype=int)
    stop = np.asarray(end)[start]
    weights = cs[stop]-cs[start]
    total = cs[-1]
    single = np.r_[weights,total-weights]
    a,b = np.triu_indices(len(start),1)
    # Postorder cut collection: nested subtree a is inside b.
    inside = (start[b]<=start[a]) & (stop[a]<=stop[b])
    middle = np.where(inside,weights[b]-weights[a],total-weights[a]-weights[b])
    return single,middle


def matched(base, peaks, adduct, shifts):
    if not len(base):
        return np.zeros(len(peaks),bool)
    masses = np.sort((base[:,None]+adduct+H*np.asarray(shifts)).ravel())
    idx = masses.searchsorted(peaks)
    err = np.minimum(abs(masses[idx.clip(0,len(masses)-1)]-peaks),
                     abs(masses[(idx-1).clip(0,len(masses)-1)]-peaks))
    return err <= np.maximum(0.003,peaks*15e-6)


def evidence(frag, peaks, sodium):
    valid = (peaks[1:,1]>0) & (peaks[1:,0]<peaks[0,0]-1.5)
    mz,intensity = peaks[1:][valid].T
    if not len(mz):
        return 0.
    adduct = PT.GetMostCommonIsotopeMass(11)-E if sodium else H-E
    one,two = frag
    # One severed bond leaves one uncapped valence, two leave two.
    first = matched(one,mz,adduct,[-1,0,1])
    second = matched(two,mz,adduct,[-2,0,2])
    weights = np.sqrt(intensity)
    return np.dot(weights,np.maximum(first,.5*second))/weights.sum()


def run(fold):
    file = RESULTS / f"mist_v2_cosine_full_{fold}.scores.npz"
    while not file.exists():
        time.sleep(3)
    with np.load(file) as raw:
        data = dict(raw)
    arr = lambda name: np.load(CACHE/(name+".npy"),mmap_mode="r")
    offset, ids, peaks, meta = map(arr,("candidate_offsets","candidate_indices","peaks","formula_features"))
    scores = data["scores"]
    groups = {}
    index = {}
    for i,(q,size) in enumerate(zip(data["query_ids"],data["counts"])):
        values = scores[i,:size]
        low = np.partition(values,max(0,size-16))[max(0,size-16)]
        cols = np.flatnonzero(values>=low)
        groups[i] = cols
        for mol in ids[offset[q]+cols]:
            index[int(mol)] = None
    with (CACHE/"molecule_smiles.jsonl").open(encoding="utf8") as handle:
        for j,s in enumerate(handle):
            if j in index:
                index[j] = json.loads(s)
    print(fold,len(index),"shortlisted molecules",flush=True)
    # Cache fragments locally for structurally identical candidates across spectra.
    cached = {}
    for i,cols in groups.items():
        r = data["rows"][i]
        q = data["query_ids"][i]
        scores[i,:data["counts"][i]] = 0
        for col,m in zip(cols,ids[offset[q]+cols]):
            if m not in cached:
                cached[m] = fragments(index[m])
            scores[i,col] = evidence(cached[m],peaks[r],meta[r,121])
        if i%2000==0:
            print(fold,i,flush=True)
    output=RESULTS/f"fragment_evidence_v2_full_{fold}.scores.npz"
    stage=output.with_suffix(".partial")
    with stage.open("wb") as handle:
        np.savez_compressed(handle,**data)
    stage.replace(output)

if __name__=="__main__":
    for fold in ("val","test"):
        run(fold)
