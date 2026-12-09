"""Apply the frozen MIST score transforms and cut rules to the audit's candidate lists."""
from pathlib import Path
import csv
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]/"work"
PAPER=WORK/"paper_table3"
CACHE=WORK/"massspecgym_data/cache"
RESULTS=ROOT/"results"

def save(name,values):
    stage=PAPER/(name+".tmp")
    with stage.open("wb") as handle:
        np.save(handle,values)
    stage.replace(PAPER/(name+".npy"))

def mist():
    p=np.load(WORK/"mist_v2_test_prob.npy",mmap_mode="r")
    names=np.load(WORK/"data/compact/msg/test/part_00000/names.npy")
    ix={name.split("_collision")[0]:i for i,name in enumerate(names)}
    with (CACHE/"metadata.tsv").open(encoding="utf8") as h:
        reorder=np.array([ix[r["identifier"]] for r in csv.DictReader(h,delimiter="\t") if r["fold"]=="test"])
    pool=np.load(PAPER/"pool.npy",mmap_mode="r")
    fp=np.load(PAPER/"fp.npy",mmap_mode="r")
    counts=np.load(PAPER/"counts.npy")
    assert len(reorder)==len(set(reorder))==len(pool)==17556
    groups={}
    for i, row in enumerate(pool):
        groups.setdefault(row.tobytes(),[]).append(i)
    out=[np.full(pool.shape,-np.inf,np.float32) for _ in range(3)]
    for ix in groups.values():
        n=counts[ix[0]]
        f=np.unpackbits(fp[pool[ix[0],:n]],axis=-1).astype("f")
        x=p[reorder[ix]].clip(1e-6,1-1e-6)
        logit=np.log(x)-np.log1p(-x)
        bg=(f.sum(0)+.5)/(len(f)+1)
        out[0][ix,:n]=(x@f.T)/(np.linalg.norm(x,axis=1)[:,None]*np.sqrt(f.sum(1).clip(1)))
        out[1][ix,:n]=logit@f.T
        out[2][ix,:n]=(logit-np.log(bg/(1-bg)))@f.T
    for name,arr in zip(("cosine","likelihood","balanced"),out):
        save("mist_v2_"+name,arr)
    print("MIST paper scores complete",flush=True)

def cuts():
    sys.path.insert(0,str(ROOT))
    from fragment_evidence_v2 import fragments,evidence
    def arr(name): return np.load(CACHE/(name+".npy"),mmap_mode="r")
    rows=np.flatnonzero(arr("folds")==2)
    peaks,meta,off,ids,qids=map(arr,("peaks","formula_features","candidate_offsets","candidate_indices","query_ids"))
    pool=np.load(PAPER/"pool.npy",mmap_mode="r")
    cos=np.load(PAPER/"mist_v2_cosine.npy")
    counts=np.load(PAPER/"counts.npy")
    official=np.load(PAPER/"official_id.npy")
    oldcos=np.load(RESULTS/"mist_v2_cosine_full_test.scores.npz")["scores"]
    old=np.load(RESULTS/"fragment_evidence_v2_full_test.scores.npz")["scores"]
    out=np.full(pool.shape,-np.inf,np.float32)
    terms=[]
    reused=0
    for i,(r,n) in enumerate(zip(rows,counts)):
        q=qids[r]
        old_ids=ids[off[q]:off[q+1]]
        v=oldcos[i,:len(old_ids)]
        active=v>=np.partition(v,max(0,len(v)-16))[max(0,len(v)-16)]
        previous=dict(zip(old_ids[active],old[i,:len(v)][active]))
        v=cos[i,:n]
        out[i,:n]=0
        for j in np.flatnonzero(v>=np.partition(v,max(0,n-16))[max(0,n-16)]):
            m=pool[i,j]
            if official[m] in previous:
                out[i,j]=previous[official[m]]
                reused+=1
            else:
                terms.append((int(m),i,j))
    print("Reused",reused,"compute",len(terms),flush=True)
    needed={m for m,i,j in terms}
    with (PAPER/"molecule_smiles.jsonl").open(encoding="utf8") as h:
        smiles={i:json.loads(s) for i,s in enumerate(h) if i in needed}
    last=None
    for m,i,j in sorted(terms):
        if m!=last:
            frag=fragments(smiles[m])
            last=m
        r=rows[i]
        out[i,j]=evidence(frag,peaks[r],meta[r,121])
    save("fragment_evidence_v2",out)
    print("Fragment scores complete",flush=True)

if __name__=="__main__":
    {"mist":mist,"cuts":cuts}[sys.argv[1]]()
