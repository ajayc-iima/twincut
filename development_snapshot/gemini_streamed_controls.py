"""Stream the Gemini feature-assignment ablation through the frozen model."""
from round3_train import ROOT,BASE,CACHE,RESULTS,FEATURES,Refiner,gates
import numpy as np
import torch,json
torch.set_num_threads(2)
with np.load(RESULTS/"mist_v2_cosine_full_test.scores.npz") as a:
    rows,counts,y,v=[a[k] for k in ("rows","counts","labels","scores")]
peaks=np.load(CACHE/"peaks.npy",mmap_mode="r")[rows]
meta=np.load(CACHE/"formula_features.npy",mmap_mode="r")[rows]
mask=np.arange(256)<counts[:,None];peak=v.max(1)
ctx=np.stack([gates(counts),np.log1p((peaks[:,1:,1]>0).sum(1))/4,meta[:,119],meta[:,121],meta[:,122],meta[:,124],meta[:,125],peak,((v>=peak[:,None]-.03)&mask).sum(1)/counts],1).astype("f")
model=Refiner(24);model.load_state_dict(torch.load(ROOT/"references/round3/neural.pt",weights_only=True));model.eval()
z=np.load(BASE/"test/z.npy",mmap_mode="r")
rng=np.random.default_rng(2026)
stats={k:[] for k in ("intact","drop_whitening","shuffle_candidate_evidence")}
with torch.inference_mode():
    for st in range(0,len(rows),96):
        sl=slice(st,st+96)
        original=np.ascontiguousarray(z[:,sl].transpose(1,2,0))
        for k in stats:
            x=original.copy()
            if k=="drop_whitening": x[:,:,[FEATURES.index(f) for f in ("whiten","whiten_cos")]]=0
            if k=="shuffle_candidate_evidence":
                for i,n in enumerate(counts[sl]):
                    perm=rng.permutation(n)
                    x[i,:n]=original[i,perm]
                    x[i,:n,4]=original[i,:n,4]
            s=model(torch.from_numpy(x),torch.from_numpy(ctx[sl]),torch.from_numpy(mask[sl])).numpy()
            top=s==s.max(1)[:,None]
            stats[k].extend(((top*y[sl]).sum(1)/top.sum(1)).tolist())
out={k:float(np.mean(a)) for k,a in stats.items()}
(RESULTS/"gemini_streamed_controls.json").write_text(json.dumps(out,indent=2))
print(out)
