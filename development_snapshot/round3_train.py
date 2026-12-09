"""Round 3 grouped validation, candidate-permutation-equivariant ranking, and frozen application."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="2"
import numpy as np
import torch
from torch import nn
from stack_v2 import ROOT, RESULTS, CACHE, EXPERTS, SEED, gates, fit_weights
from experiment import atomic_json

WORK=ROOT.parents[1]/"work"
BASE=WORK/"round3"
PAPER=WORK/"paper_table3"
FEATURES=EXPERTS+("whiten","whiten_cos","soft_jaccard","binary_tanimoto","bitcal","frag3_ring","frag3_rare","frag3_precision")
P=len(FEATURES)
FAMILY=("previous","linear","neural","tree","blend")
ART=ROOT/"references/round3"
FREEZE=RESULTS/"round3_freeze.json"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def paths(fold,name):
    if name in EXPERTS or name.startswith("frag3_"):
        if fold=="paper":
            return PAPER/(name+".npy")
        return RESULTS/f"{name}_full_{fold}.scores.npz"
    return BASE/fold/(name+".npy")


def prepare(fold):
    folder=BASE/fold
    folder.mkdir(parents=True,exist_ok=True)
    split="val" if fold=="val" else "test"
    with np.load(RESULTS/f"mist_v2_cosine_full_{split}.scores.npz") as a:
        b={k:a[k] for k in ("rows","counts","labels","query_ids")}
    if fold=="paper":
        for k in ("counts","labels"):
            b[k]=np.load(PAPER/(k+".npy"))
    n=len(b["rows"])
    peaks=np.load(CACHE/"peaks.npy",mmap_mode="r")[b["rows"]]
    meta=np.load(CACHE/"formula_features.npy",mmap_mode="r")[b["rows"]]
    context=np.stack([gates(b["counts"]),np.log1p((peaks[:,1:,1]>0).sum(1))/4,
                      meta[:,119],meta[:,121],meta[:,122],meta[:,124],meta[:,125]],axis=1)
    mask=np.arange(256)<b["counts"][:,None]
    # Bound working memory. Float32 score columns are contiguous on disk.
    x=np.lib.format.open_memmap(folder/"z.npy",mode="w+",dtype="float32",shape=(P,n,256))
    hashes={}
    for j,name in enumerate(FEATURES):
        path=paths(fold,name)
        hashes[name]=digest(path)
        if path.suffix==".npz":
            with np.load(path) as raw:
                arr=raw["scores"]
                for k in ("rows","counts","labels","query_ids"):
                    if not np.array_equal(b[k],raw[k]):
                        raise ValueError(f"{name}: wrong {k}")
        else:
            arr=np.load(path,mmap_mode="r")
        if arr.shape!=(n,256) or not np.isfinite(arr[mask]).all():
            raise ValueError(f"{name}: invalid candidate scores")
        for start in range(0,n,512):
            sl=slice(start,start+512)
            v=np.array(arr[sl],dtype="float32",copy=True)
            valid=mask[sl]
            v[~valid]=0
            m=v.sum(1,dtype="float64")/b["counts"][sl]
            v-=m[:,None]
            v[~valid]=0
            sd=np.sqrt(np.einsum("ij,ij->i",v,v)/b["counts"][sl])
            x[j,sl]=v/np.maximum(sd,1e-9)[:,None]
        if j==0:
            v=np.where(mask,arr,-np.inf)
            peak=v.max(1)
            context=np.column_stack([context,peak,((v>=peak[:,None]-.03)&mask).sum(1)/b["counts"]])
        del arr
    x.flush()
    b["context"]=np.asarray(context,dtype="float32")
    coord=np.arange(256)
    b["mask"]=coord<b["counts"][:,None]
    return b,x,hashes


class Refiner(nn.Module):
    """Use query context to modulate the weighting of candidate evidence."""
    def __init__(self,width):
        super().__init__()
        self.linear=nn.Parameter(torch.zeros(2,P))
        self.width=width
        if width:
            self.local=nn.Linear(2*P,width)
            self.gate=nn.Linear(9,width)
            self.output=nn.Linear(width,1,bias=False)
            nn.init.zeros_(self.output.weight)

    def forward(self,x,context,mask):
        coeff=self.linear[0]+context[:,:1]*self.linear[1]
        base=(x*coeff[:,None,:]).sum(-1)
        if self.width:
            v=x.clamp(-10,10)
            top=v.masked_fill(~mask[:,:,None],-20).amax(1)
            deficit=torch.log1p((top[:,None,:]-v).clamp_min(0))
            hidden=torch.nn.functional.gelu(self.local(torch.cat((v,deficit),dim=-1)))
            scale=2*torch.sigmoid(self.gate(context))
            base=base+self.output(hidden*scale[:,None,:]).squeeze(-1)
        return base.masked_fill(~mask,-torch.inf)


def batch(x,b,rows):
    return (torch.from_numpy(np.ascontiguousarray(x[:,rows].transpose(1,2,0))),
            torch.from_numpy(b["context"][rows]),torch.from_numpy(b["mask"][rows]))


def train_model(model,x,b,ids,epochs,lr,seed):
    init=model.linear.detach().clone()
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.005)
    rng=np.random.default_rng(seed)
    target=b["labels"].argmax(1)
    for ep in range(epochs):
        order=rng.permutation(ids)
        for start in range(0,len(order),64):
            rows=order[start:start+64]
            scores=model(*batch(x,b,rows))
            loss=nn.functional.cross_entropy(scores,torch.from_numpy(target[rows]))
            loss=loss+.003*(model.linear-init).square().sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
    return model.eval()


@torch.inference_mode()
def predict(model,x,b,ids):
    result=np.empty((len(ids),256),"f")
    for start in range(0,len(ids),64):
        rows=ids[start:start+64]
        result[start:start+len(rows)]=model(*batch(x,b,rows)).numpy()
    return result


def tree_data(x,b,ids,base,training):
    # Shuffle within every training query so the booster cannot learn label-first
    # order from pseudo-pair sampling or sorting ties during optimization.
    rng=np.random.default_rng(SEED)
    xy=[]; labels=[]; lens=[]; margins=[]; coords=[]
    for j,i in enumerate(ids):
        n=int(b["counts"][i])
        margin=base[j,:n]
        threshold=np.partition(margin,max(0,n-48))[max(0,n-48)]
        col=np.flatnonzero(margin>=threshold)
        if training:
            if not b["labels"][i,col].any() or len(col)<2:
                continue
            rng.shuffle(col)
        vec=x[:,i,col].T
        top=x[:,i,:n].max(1)
        f=np.column_stack([vec,np.log1p(np.maximum(0,top-vec)),np.broadcast_to(b["context"][i],(len(col),9))])
        xy.append(f);lens.append(len(col));labels.append(b["labels"][i,col])
        margins.append(margin[col])
        coords.append(j*256+col)
    return np.concatenate(xy),np.concatenate(labels),np.array(lens),np.concatenate(margins),np.concatenate(coords)


def train_tree(x,b,ids,base):
    import xgboost as xb
    feat,y,groups,margin,_=tree_data(x,b,ids,base,True)
    mat=xb.DMatrix(feat,label=y.astype("f"),group=groups,base_margin=margin,nthread=2)
    return xb.train(dict(objective="rank:pairwise",eta=.055,max_depth=3,min_child_weight=10,
                         reg_lambda=8,tree_method="hist",nthread=2,seed=SEED,max_bin=64,
                         lambdarank_pair_method="mean",lambdarank_num_pair_per_sample=2),mat,75)


def pred_tree(tree,x,b,ids,base):
    import xgboost as xb
    scores=base.copy()
    for start in range(0,len(ids),350):
        sl=slice(start,start+350)
        feat,_,_,margin,coords=tree_data(x,b,ids[sl],base[sl],False)
        mat=xb.DMatrix(feat,base_margin=margin,nthread=2)
        scores[sl].reshape(-1)[coords]=tree.predict(mat)
    return scores


def fit_models(x,b,ids):
    torch.manual_seed(SEED)
    prev=Refiner(0)
    w=fit_weights(x[:len(EXPERTS)],b,ids,True)
    with torch.no_grad():
        prev.linear[:,:len(EXPERTS)].copy_(torch.from_numpy(w.reshape(2,-1)))
    linear=Refiner(0)
    linear.load_state_dict(prev.state_dict())
    train_model(linear,x,b,ids,7,.012,SEED)
    neural=Refiner(24)
    with torch.no_grad():
        neural.linear.copy_(linear.linear)
    train_model(neural,x,b,ids,5,.002,SEED)
    tree=train_tree(x,b,ids,predict(linear,x,b,ids))
    return prev,linear,neural,tree


def predict_family(models,x,b,ids):
    prev,lin,net,tree=models
    vals={k:predict(m,x,b,ids) for k,m in zip(FAMILY[:3],(prev,lin,net))}
    vals["tree"]=pred_tree(tree,x,b,ids,vals["linear"])
    vals["blend"]=.5*vals["neural"]+.5*vals["tree"]
    return vals


def metric(s,b,ids):
    label=b["labels"][ids]
    best=np.where(label,s,-np.inf).max(1)
    above=(s>best[:,None]).sum(1)
    equal=(s==best[:,None]).sum(1)
    return np.stack([np.clip((k-above)/equal,0,1) for k in (1,5)],axis=1)


def store_matrix(fold,arr):
    dest=BASE/fold/"primary.npy"
    stage=dest.with_suffix(".tmp")
    with stage.open("wb") as f: np.save(f,arr)
    stage.replace(dest)


def fit():
    if FREEZE.exists(): raise FileExistsError(FREEZE)
    b,x,hashes=prepare("val")
    mol=np.load(CACHE/"query_molecule_indices.npy")[b["query_ids"]]
    _,grp=np.unique(np.load(CACHE/"inchikeys.npy",mmap_mode="r")[mol],return_inverse=True)
    rng=np.random.default_rng(SEED)
    g=np.arange(grp.max()+1)
    rng.shuffle(g)
    fold=np.empty_like(g)
    fold[g]=np.arange(len(g))%3
    split=fold[grp]
    perm=rng.permutation(len(grp))
    first=perm[np.unique(grp[perm],return_index=True)[1]]
    extra=rng.choice(np.setdiff1d(np.arange(len(grp)),first),2000,replace=False)
    training=np.sort(np.r_[first,extra])
    oof={k:np.zeros((len(grp),2)) for k in FAMILY}
    predictions={k:np.empty((len(grp),256),"f") for k in FAMILY}
    for k in range(3):
        tr=training[split[training]!=k]
        va=np.flatnonzero(split==k)
        models=fit_models(x,b,tr)
        vals=predict_family(models,x,b,va)
        for name,s in vals.items():
            predictions[name][va]=s
            oof[name][va]=metric(s,b,va)
        print("OOF",k,{key:oof[key][va].mean(0).tolist() for key in FAMILY},flush=True)
    means={k:v.mean(0).tolist() for k,v in oof.items()}
    winner=max(FAMILY,key=lambda k:means[k][0])
    models=fit_models(x,b,training)
    ART.mkdir(exist_ok=True,parents=True)
    for name,m in zip(FAMILY[:3],models[:3]): torch.save(m.state_dict(),ART/(name+".pt"))
    models[3].save_model(ART/"tree.ubj")
    if winner=="previous":
        # Exact previous rule as registered on all validation, before refitting.
        frozen=json.loads((RESULTS/"stack_v2_freeze.json").read_text())
        with torch.no_grad():
            models[0].linear[:,:len(EXPERTS)].copy_(torch.tensor(frozen["weights"]).reshape(2,-1))
        torch.save(models[0].state_dict(),ART/"previous.pt")
    config=dict(features=FEATURES,selection="3-fold molecule-grouped validation, highest uniform-tie Hit@1",family=winner,
                oof_uniform_hit1_hit5=means,seed=SEED,calibration_size=len(training),
                validation_inputs=hashes,model_sha256={p.name:digest(p) for p in ART.iterdir() if p.is_file()},
                source_sha256=digest(Path(__file__)),prior_test_seen=True)
    atomic_json(FREEZE,config)
    store_matrix("val",predictions[winner])
    print("frozen",winner,means,flush=True)


def apply(fold):
    import xgboost as xb
    config=json.loads(FREEZE.read_text())
    assert config["source_sha256"]==digest(Path(__file__))
    for name,expected in config["model_sha256"].items():
        assert digest(ART/name)==expected
    b,x,_=prepare(fold)
    models=[]
    for name,width in zip(FAMILY[:3],(0,0,24)):
        m=Refiner(width)
        m.load_state_dict(torch.load(ART/(name+".pt"),weights_only=True))
        models.append(m.eval())
    tree=xb.Booster()
    tree.load_model(ART/"tree.ubj")
    vals=predict_family((*models,tree),x,b,np.arange(len(x[0])))
    store_matrix(fold,vals[config["family"]])
    print("scored",fold,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("fit","test","paper"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.action=="fit": fit()
    else: apply(args.action)
