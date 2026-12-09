"""Apply frozen nearest-neighbour model to the paper's exact forward candidate pools."""
import json
import hashlib
from pathlib import Path
from nn_transfer import Cache, CONFIG, ROOT, load_library, score_fold, np

PAPER=ROOT.parents[1]/'work/paper_table3'

class Fingerprints:
    def __init__(self, local, paper):
        self.local=local
        self.paper=paper
    def __getitem__(self, ids):
        if np.all(ids >= len(self.local)):
            return self.paper[ids-len(self.local)]
        assert np.all(ids < len(self.local))
        return self.local[ids]

def main():
    cfg=json.loads(CONFIG.read_text())
    assert cfg['source_sha256']==hashlib.sha256((ROOT/'nn_transfer.py').read_bytes()).hexdigest()
    data=Cache()
    lib=load_library(data)
    rows=data.rows('test')
    pool=np.load(PAPER/'pool.npy',mmap_mode='r')
    true=np.load(PAPER/'labels.npy',mmap_mode='r')
    counts=np.load(PAPER/'counts.npy')
    query_ids=data.query_ids.copy()
    group={}
    pieces=[]
    labels=[]
    for i,(row,n) in enumerate(zip(rows,counts)):
        ids=pool[i,:n]
        key=(ids.tobytes(), true[i,:n].tobytes())
        if key not in group:
            group[key]=len(group)
            pieces.append(ids+len(data.fingerprints_packed))
            labels.append(true[i,:n])
        query_ids[row]=group[key]
    data.query_ids=query_ids
    data.candidate_indices=np.concatenate(pieces)
    data.candidate_offsets=np.r_[0,np.cumsum([len(a) for a in pieces])]
    data.candidate_positive=np.concatenate(labels)
    data.fingerprints_packed=Fingerprints(data.fingerprints_packed,np.load(PAPER/'fp.npy',mmap_mode='r'))
    rr,y,c,s=score_fold(data,lib,'test',[cfg['selected']])
    assert np.array_equal(rr,rows) and np.array_equal(y,true) and np.array_equal(c,counts)
    assert np.isfinite(s[0][np.arange(256)<c[:,None]]).all()
    temp=PAPER/'nn_transfer.partial.npy'
    np.save(temp,s[0])
    temp.replace(PAPER/'nn_transfer.npy')
    print('NN ready for',len(rows),'test spectra',flush=True)
if __name__=='__main__': main()
