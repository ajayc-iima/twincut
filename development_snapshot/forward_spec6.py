"""Predict fragment-formula and high-resolution spectral embeddings from candidate fingerprints.

Only official training spectra fit the frequency weights, the spectral basis, or the network.
The same formula dictionaries, random hash and network are used for both evaluation pools.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="2"
import csv
import numpy as np
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
import torch
from torch import nn
from round3_geometry import WORK,CACHE,PAPER,ROOT

OUT=WORK/"round6"
DIM=8192
LATENT=128
SEED=775
def arr(name):
    return np.load(CACHE/(name+".npy"),mmap_mode="r")

def tokens(fold):
    rows=np.flatnonzero(arr("folds")=={"train":0,"val":1,"paper":2}[fold])
    split="test" if fold=="paper" else fold
    part=WORK/"data/compact/msg"/split/"part_00000"
    names=np.load(part/"names.npy")
    lookup={name.split("_collision")[0]:i for i,name in enumerate(names)}
    with (CACHE/"metadata.tsv").open(encoding="utf8") as h:
        source=[lookup[r["identifier"]] for r in csv.DictReader(h,delimiter="\t") if r["fold"]==split]
    assert len(set(source))==len(rows)==len(names)
    types=np.load(part/"peak_type.npy")[source]
    ions=np.load(part/"ion_vec.npy")[source]
    intens=np.load(part/"intens.npy")[source].astype("f")
    formulas=np.load(part/"form_vec.npy")[source]
    pos=types==3
    assert np.all(pos.sum(1)==1)
    r,j=np.where((types==0)&(intens>0))
    parent=formulas[pos]
    coefficients=np.random.default_rng(SEED).integers(1,200000,size=18,dtype="int64")
    def formula_token(vec):
        return ((vec@coefficients + ions[r,j].astype("int64")*367)%DIM).astype("int32")
    block=sparse.csr_matrix((np.tile(np.sqrt(intens[r,j]),2),(np.tile(r,2),
        np.r_[formula_token(formulas[r,j]),DIM+formula_token(parent[r].astype("int32")-formulas[r,j].astype("int32"))])),shape=(len(rows),4*DIM))
    # In sparse batches, record product-ion and neutral-loss mass channels.
    extra=[]
    for start in range(0,len(rows),2000):
        p=arr("peaks")[rows[start:start+2000]]
        mz=p[:,1:,0]; inten=p[:,1:,1]; loss=p[:,0:1,0]-mz
        a,b=np.where((inten>0)&(loss>1.5))
        values=np.sqrt(inten[a,b])*.7
        cols=np.r_[2*DIM+np.rint(mz[a,b]*32).astype(int)%DIM,
                   3*DIM+np.rint(loss[a,b]*32).astype(int)%DIM]
        extra.append(sparse.csr_matrix((np.tile(values,2),(np.tile(a,2),cols)),shape=(len(p),4*DIM)))
    matrix=block+sparse.vstack(extra,format="csr")
    matrix.data=np.minimum(matrix.data,1)
    return rows,matrix

def normalize(a):
    return a/np.linalg.norm(a,axis=-1,keepdims=True).clip(1e-6)

def context(rows):
    m=arr("formula_features")[rows]
    return np.stack([m[:,121],m[:,122],m[:,124].clip(0,1.5),m[:,125],m[:,119]],axis=1).astype("f")

class Simulator(nn.Module):
    def __init__(self):
        super().__init__()
        self.mol=nn.Sequential(nn.Linear(4096,256),nn.LayerNorm(256),nn.GELU())
        self.cond=nn.Sequential(nn.Linear(5,64),nn.GELU(),nn.Linear(64,512))
        self.out=nn.Sequential(nn.Linear(256,256),nn.GELU(),nn.Linear(256,LATENT))
    def decode(self,h,c):
        scale,shift=self.cond(c).chunk(2,dim=-1)
        return nn.functional.normalize(self.out(h*(1+.5*scale.tanh())+shift),dim=-1)
    def forward(self,f,c):
        return self.decode(self.mol(f),c)

def train():
    rows,t=tokens("train")
    df=np.bincount(t.indices,minlength=t.shape[1])
    idf=np.sqrt(np.log1p(len(rows)/(1+df))).astype("f")
    t=t.multiply(idf).tocsr()
    lengths=np.asarray(t.multiply(t).sum(1)).ravel().clip(1e-6)
    t=t.multiply((lengths**-.5)[:,None]).tocsr()
    c=context(rows)
    ids=arr("query_molecule_indices")[arr("query_ids")[rows]]
    # Pool repeat acquisitions at similar energy to fit a separate contribution per molecule.
    conditions=np.column_stack([ids,c[:,0],c[:,1],np.where(c[:,3]>0,np.digitize(c[:,2],[.2,.45]),-1)])
    _,first,g=np.unique(conditions,axis=0,return_index=True,return_inverse=True)
    aggregate=sparse.csr_matrix((1/np.bincount(g)[g].astype("f"),(g,np.arange(len(rows)))),shape=(len(first),len(rows)))
    t=(aggregate@t).tocsr()
    learned_context=aggregate@c
    print("Training spectral basis on",len(first),"profiles",flush=True)
    _,_,basis=randomized_svd(t,LATENT,n_iter=3,random_state=SEED)
    targets=torch.from_numpy(normalize(t@basis.T).astype("f"))
    molecules=torch.from_numpy(np.unpackbits(arr("fingerprints_packed")[ids[first]],axis=1))
    conditions=torch.from_numpy(learned_context.astype("f"))
    torch.manual_seed(SEED)
    model=Simulator(); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    for epoch in range(20):
        if epoch==15:
            for group in opt.param_groups: group["lr"]=.00035
        order=torch.randperm(len(first)); losses=[]
        for i in range(0,len(first),256):
            idx=order[i:i+256]
            pred=model(molecules[idx].float(),conditions[idx]); y=targets[idx]
            loss=1-(pred*y).sum(1).mean()
            opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
        if epoch%5==4: print("epoch",epoch+1,"loss",round(np.mean(losses),4),flush=True)
    path=ROOT/"references/forward_spec6.pt"
    torch.save(model.state_dict(),path)
    np.savez_compressed(OUT/"basis.npz",idf=idf,basis=basis)
    return model.eval(),idf,basis

@torch.no_grad()
def score(fold,model,idf,basis):
    rows,t=tokens(fold)
    y=torch.from_numpy(normalize(t.multiply(idf)@basis.T).astype("f"))
    c=torch.from_numpy(context(rows))
    if fold=="paper":
        pool=np.load(PAPER/"pool.npy"); packed=np.load(PAPER/"fp.npy",mmap_mode="r")
    else:
        q=arr("query_ids")[rows];off=arr("candidate_offsets");ids=arr("candidate_indices")
        pool=np.full((len(rows),256),-1,dtype=np.int32)
        for i,k in enumerate(q):
            block=ids[off[k]:off[k+1]];pool[i,:len(block)]=block
        packed=arr("fingerprints_packed")
    valid=pool>=0
    distinct,inv=np.unique(pool[valid],return_inverse=True)
    index=pool.copy();index[valid]=inv
    # Encode once per candidate. Reuse its hidden features across spectra and conditions.
    h=np.lib.format.open_memmap(OUT/f"molecular_hidden_{fold}.npy",mode="w+",dtype="float16",shape=(len(distinct),256))
    for i in range(0,len(h),512):
        ix=distinct[i:i+512]; x=torch.from_numpy(np.unpackbits(packed[ix],axis=1).astype("f"))
        h[i:i+len(ix)]=model.mol(x).numpy()
    out=np.full(pool.shape,-np.inf,dtype="f")
    for i in range(0,len(rows),16):
        sl=slice(i,i+16);r,j=np.where(valid[sl]);r=r+i
        p=model.decode(torch.from_numpy(h[index[r,j]].astype("f")),c[r])
        out[r,j]=(p*y[r]).sum(1).numpy()
    folder=OUT/fold;folder.mkdir(parents=True,exist_ok=True)
    tmp=folder/"simulator.tmp"
    with tmp.open("wb") as f: np.save(f,out)
    tmp.replace(folder/"simulator.npy")
    print("Completed",fold,flush=True)
if __name__=="__main__":
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    m,idf,basis=train()
    for fold in ("val","paper"):
        score(fold,m,idf,basis)

