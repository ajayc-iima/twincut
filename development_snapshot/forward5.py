"""Learn which graph-cut product ions are observed from the measured training spectra."""
from pathlib import Path
import sys, json, os, hashlib
from collections import defaultdict
import numpy as np
from rdkit import Chem, RDLogger

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]/"work"
CACHE=WORK/"massspecgym_data/cache"
PAPER=WORK/"paper_table3"
RESULTS=ROOT/"results"
MODEL=RESULTS/"forward5_rates.npz"
PT=Chem.GetPeriodicTable()
H=PT.GetMostCommonIsotopeMass(1)
ION=np.array([H,PT.GetMostCommonIsotopeMass(11)])-.00054858
BINS=1<<18
MASK=2**32-1
RDLogger.DisableLog("rdApp.*")

def mix(x):
    x=np.asarray(x,dtype=np.uint64)&MASK
    x^=x>>16
    x=(x*0x7feb352d)&MASK
    x^=x>>15
    x=(x*0x846ca68b)&MASK
    return (x^(x>>16)).astype(np.int64)

def descriptors(smiles):
    """Index connected fragments from a single bridge cut and two-cut rings."""
    mol=Chem.MolFromSmiles(smiles)
    atoms=list(mol.GetAtoms())
    n=len(atoms)
    edges=[[] for _ in atoms]
    atom=[]; masses=[]; heter=[]
    for a in atoms:
        z=a.GetAtomicNum()
        h=a.GetTotalNumHs()
        isotope=a.GetIsotope()
        masses.append((PT.GetMassForIsotope(z,isotope) if isotope else PT.GetMostCommonIsotopeMass(z))+h*H)
        atom.append(z*128+h*16+(a.GetFormalCharge()+3)*2+int(a.GetIsAromatic()))
        heter.append(int(z not in (1,6)))
    for b in mol.GetBonds():
        u,v=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        t=int(2*b.GetBondTypeAsDouble())
        edges[u].append((v,t)); edges[v].append((u,t))
    code=np.array(atom,np.int64)
    wl=mix(code)
    # Radius-one local code uses a permutation-invariant sum of the neighboring signatures.
    root=np.array([int(wl[i])*7+sum(int(wl[j])*(5+t) for j,t in adj) for i,adj in enumerate(edges)])
    root=mix(root)
    enter={}; finish={}; tree=[]; parent={}; types={}; extra=[]
    def dfs(i,p):
        enter[i]=len(tree); tree.append(i); parent[i]=p
        for j,t in edges[i]:
            if j==p: continue
            if j not in enter:
                types[j]=t; dfs(j,i)
            elif j not in finish:
                extra.append((i,j,t))
        finish[i]=len(tree)
    dfs(0,-1)
    if len(tree)!=n or n<2: return None
    tag=[0]*n
    for k,(i,j,t) in enumerate(extra):
        tag[i]^=1<<k; tag[j]^=1<<k
    for i in reversed(tree[1:]): tag[parent[i]]^=tag[i]
    order=np.array(tree)
    stop=np.array([finish[i] for i in tree])
    desc=np.stack([masses,np.ones(n),heter,root]).T[order]
    cum=np.vstack([np.zeros(4),np.cumsum(desc,0)])
    sub=cum[stop]-cum[:-1]; total=cum[-1]
    groups=defaultdict(list)
    for u in tree[1:]: groups[tag[u]].append(enter[u])
    descriptors=[]; kinds=[]; envs=[]
    def append(values,kind,env):
        descriptors.append(np.atleast_2d(values));kinds.append(np.broadcast_to(kind,len(np.atleast_2d(values))))
        envs.append(np.broadcast_to(env,len(np.atleast_2d(values))))
    for sig,ss in groups.items():
        s=np.array(ss)
        ins=order[s]
        par=np.array([parent[i] for i in ins])
        typ=np.array([types[i] for i in ins])
        # Boundary chemistry for the retained and lost sides of the first bond.
        own=mix(root[ins]+19*root[par]+23*typ)
        opp=mix(root[par]+19*root[ins]+23*typ)
        if sig==0:
            append(sub[s],0,own)
            append(total-sub[s],0,opp)
        elif sig.bit_count()==1:
            i,j,t=extra[sig.bit_length()-1]
            ci=np.where((s<=enter[i]) & (enter[i]<stop[s]),i,j)
            cj=np.where(ci==i,j,i)
            append(sub[s],1,mix(own+mix(root[ci]+19*root[cj]+23*t)))
            append(total-sub[s],1,mix(opp+mix(root[cj]+19*root[ci]+23*t)))
        if len(s)<2: continue
        a,b=np.triu_indices(len(s),1)
        nest=stop[s[b]]<=stop[s[a]]
        if sig==0:
            middle=np.where(nest[:,None],sub[s[a]]-sub[s[b]],total-sub[s[a]]-sub[s[b]])
            append(middle,2,mix(np.where(nest,own[a],opp[a])+opp[b]))
        else:
            v=np.where(nest[:,None],sub[s[a]]-sub[s[b]],sub[s[a]]+sub[s[b]])
            e=np.where(nest,own[a]+opp[b],own[a]+own[b])
            ec=np.where(nest,opp[a]+own[b],opp[a]+opp[b])
            append(v,1,mix(e));append(total-v,1,mix(ec))
    if not descriptors: return None
    v=np.concatenate(descriptors)
    kind=np.concatenate(kinds); env=np.concatenate(envs)
    m,size,heter_count,topo=v.T
    # Three product-ion hypotheses per event; index 1 is the unshifted component.
    shifts=np.where(kind[:,None]==0,np.array([-1.,0,1]),np.array([-2.,0,2]))
    mass=(m[:,None]+shifts*H).ravel()
    shift=np.tile(np.arange(3),len(v))
    kind=np.repeat(kind,3)
    env=np.repeat(env,3)
    coarse=(10*np.minimum(6,np.log2(np.maximum(1,size)).astype(int))+
            np.minimum(8,heter_count.astype(int)))*10+np.floor(9*size/n).astype(int)
    coarse=np.repeat(coarse,3)*9+3*kind+shift
    # Signed average-intensity values may share a hash bin, with shrinkage at every level.
    rootkey=mix(env+coarse*1009)
    fragkey=mix(np.repeat(topo.astype(np.int64),3)+shift*389+kind*997)
    combined=mix(fragkey+rootkey*31)
    order=np.argsort(mass)
    return (mass[order],np.stack([coarse,rootkey,fragkey,combined])[:,order])

def bucket(keys,sodium):
    # Adduct is measured acquisition context; no test structure labels.
    return mix(keys+int(sodium)*15485863)&(BINS-1)

def targets(mass,observed,intensity):
    if not len(observed): return np.zeros(len(mass),np.float32)
    order=np.argsort(observed); observed=observed[order];intensity=intensity[order]
    k=observed.searchsorted(mass)
    a=np.minimum(k,len(observed)-1);b=np.maximum(0,k-1)
    tol=np.maximum(.0025,mass*12e-6)
    return np.maximum(intensity[a]*np.exp(-.5*((mass-observed[a])/tol)**2),
                      intensity[b]*np.exp(-.5*((mass-observed[b])/tol)**2)).astype("f")

def arr(name): return np.load(CACHE/(name+".npy"),mmap_mode="r")
def get_smiles(path,needed):
    keep=set(int(x) for x in needed)
    with path.open(encoding="utf8") as f:
        return {i:json.loads(s) for i,s in enumerate(f) if i in keep}

def train():
    if MODEL.exists(): return
    rows=np.flatnonzero(arr("folds")==0)
    qi=arr("query_ids"); mol=arr("query_molecule_indices")[qi[rows]]
    p=arr("peaks");meta=arr("formula_features")
    grouped=defaultdict(list)
    for i in np.random.default_rng(5923).permutation(len(rows)):
        r=int(rows[i]);grouped[(mol[i],int(meta[r,121]))].append(r)
    smiles=get_smiles(CACHE/"molecule_smiles.jsonl",np.unique(mol))
    acc=np.zeros((4,BINS),np.float64); cnt=np.zeros_like(acc)
    n=0;current=-1
    for j,((m,na),rr) in enumerate(sorted(grouped.items())):
        if m!=current:
            d=descriptors(smiles[m]); current=m
        if d is None: continue
        masses,keys=d
        ix=bucket(keys,na);t=np.zeros(len(masses),"f")
        for r in rr[:3]:
            peaks=p[r];use=(peaks[1:,1]>0)&(peaks[1:,0]<peaks[0,0]-1.5)
            t+=targets(masses+ION[na],peaks[1:,0][use],np.sqrt(peaks[1:,1][use]))
        t/=min(3,len(rr)); n+=min(3,len(rr))
        # Repeated indistinguishable events should add at most one observation per
        # molecule/adduct for an identical mass/key combination.
        mk=np.rint(masses*1e4).astype(np.int64)
        for k in range(4):
            _,take=np.unique((mk<<18)+ix[k],return_index=True)
            np.add.at(acc[k],ix[k,take],t[take]);np.add.at(cnt[k],ix[k,take],1)
        if j%5000==0: print("trained",j,"molecule-adducts",flush=True)
    tmp=MODEL.with_suffix(".tmp")
    with tmp.open("wb") as f: np.savez_compressed(f,total=acc.astype("f"),count=cnt.astype("f"),training_spectra=n)
    tmp.replace(MODEL)
    print("training complete",n,flush=True)

def predict_rate(descriptor,model,na):
    masses,keys=descriptor
    ix=bucket(keys,na)
    sums=model[0][np.arange(4)[:,None],ix];counts=model[1][np.arange(4)[:,None],ix]
    # Hierarchical shrinkage estimates sqrt intensity. Combine exact topology
    # and boundary chemistry before the most specific interaction.
    base=(sums[0]+.24)/(counts[0]+8)
    b=(sums[1]+12*base)/(counts[1]+12)
    f=(sums[2]+8*base)/(counts[2]+8)
    rate=(sums[3]+8*(b+f)/2)/(counts[3]+8)
    # Collapse chemically degenerate product-ion hypotheses.
    m=np.round(masses+ION[na],4)
    starts=np.r_[0,np.flatnonzero(np.diff(m)>0)+1]
    return m[starts],np.maximum.reduceat(rate,starts)

def score(theory,peaks):
    mz,rate=theory
    ok=(mz>10)&(mz<peaks[0,0]-1.5)
    mz=mz[ok];rate=rate[ok]
    use=(peaks[1:,1]>0)&(peaks[1:,0]<peaks[0,0]-1.5)
    observed,wt=peaks[1:,0][use],np.sqrt(peaks[1:,1][use])
    if not len(mz) or not len(wt): return 0.
    # Bidirectional spectral alignment against predicted ion intensities.
    # Neighbouring near-degenerate masses are merged to approximate a single peak.
    starts=np.r_[0,np.flatnonzero(np.diff(mz)>.0015)+1]
    mz=mz[starts];rate=np.maximum.reduceat(rate,starts)
    near=mz.searchsorted(observed)
    best=np.zeros(len(wt))
    scale=np.maximum(.0025,observed*12e-6)
    for offset in (-2,-1,0,1):
        j=(near+offset).clip(0,len(mz)-1)
        best=np.maximum(best,rate[j]*np.exp(-.5*((mz[j]-observed)/scale)**2))
    return float((wt@best)/(np.linalg.norm(wt)*np.linalg.norm(rate)+1e-12))

def evaluate(fold):
    model=np.load(MODEL)
    model=(model["total"],model["count"])
    split="test" if fold=="paper" else fold
    rows=np.flatnonzero(arr("folds")==dict(test=2,val=1)[split]); q=arr("query_ids")[rows]
    base=np.load(WORK/"round3"/fold/"primary.npy",mmap_mode="r")
    paper=fold=="paper"
    if paper:
        pool=np.load(PAPER/"pool.npy",mmap_mode="r");counts=np.load(PAPER/"counts.npy")
    else:
        off=arr("candidate_offsets"); ids=arr("candidate_indices");counts=off[q+1]-off[q]
    out=np.where(np.arange(256)<counts[:,None],np.float32(0),np.float32(-np.inf))
    peaks=arr("peaks")[rows];sodium=arr("formula_features")[rows,121].astype(int)
    records=[]
    for i,n in enumerate(counts):
        v=base[i,:n];k=max(0,n-32);cols=np.flatnonzero(v>=np.partition(v,k)[k])
        mol=pool[i,cols] if paper else ids[off[q[i]]+cols]
        records.extend(zip(mol,[i]*len(mol),cols))
    records=np.asarray(records,dtype=np.int32);records=records[np.argsort(records[:,0],kind="stable")]
    bounds=np.r_[0,np.flatnonzero(np.diff(records[:,0]))+1,len(records)]
    unique=records[bounds[:-1],0]
    smiles=get_smiles((PAPER if paper else CACHE)/"molecule_smiles.jsonl",unique)
    print(fold,len(unique),"unique structures",len(records),"scores",flush=True)
    for j,(m,lo,hi) in enumerate(zip(unique,bounds[:-1],bounds[1:])):
        d=descriptors(smiles[m]);pred={}
        if d is not None:
            for _,i,col in records[lo:hi]:
                na=sodium[i]
                if na not in pred: pred[na]=predict_rate(d,model,na)
                out[i,col]=score(pred[na],peaks[i])
        if j%10000==0: print(fold,j,flush=True)
    path=WORK/f"forward5_{fold}.npy"
    temp=path.with_suffix(".partial")
    with temp.open("wb") as f: np.save(f,out)
    temp.replace(path)
    print(fold,"finished",flush=True)

if __name__=="__main__":
    for action in sys.argv[1:]:
        train() if action=="train" else evaluate(action)
