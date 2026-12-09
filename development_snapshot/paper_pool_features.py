"""Construct RDKit feature cache for frozen forward-pool candidates, reusing identical strings only."""
from pathlib import Path
import os
import numpy as np
import json
import csv
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from collections import Counter
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]/'work'
DIR=WORK/'paper_table3'
CACHE=Path(os.getenv('MASSSPECGYM_DATA_DIR', str(WORK/'massspecgym_data')))/'cache'
def main():
    RDLogger.DisableLog('rdApp.*')
    smiles={}
    def encode(s):
        i=smiles.get(s)
        if i is None:
            i=len(smiles)
            smiles[s]=i
        return i
    with (CACHE/'metadata.tsv').open() as h:
        official=[r['identifier'] for r in csv.DictReader(h,delimiter='\t') if r['fold']=='test']
    positions={s:i for i,s in enumerate(official)}
    pool=np.full((len(official),256),-1,np.int32)
    target=np.full(len(official),-1,np.int32)
    with (DIR/'queries.jsonl').open() as h:
        for line in h:
            q=json.loads(line)
            target[positions[q['id']]]=encode(q['target_smiles'])
    with (DIR/'candidates_formula.jsonl').open() as h:
        for line in h:
            q=json.loads(line)
            j=positions[q['id']]
            pool[j,:len(q['candidates'])]=[encode(s) for s in q['candidates']]
    assert min(target)>=0 and min(pool[:,0])>=0
    existing=np.full(len(smiles),-1,np.int32)
    with (CACHE/'molecule_smiles.jsonl').open() as h:
        for idx,line in enumerate(h):
            lookup=smiles.get(json.loads(line))
            if lookup is not None:
                existing[lookup]=idx
    have=np.flatnonzero(existing>=0)
    print('Published unique molecular strings',len(smiles),'identical strings in local cache',len(have),flush=True)
    fp=np.lib.format.open_memmap(DIR/'fp.partial.npy','w+',dtype=np.uint8,shape=(len(smiles),512))
    keys=np.lib.format.open_memmap(DIR/'keys.partial.npy','w+',dtype='S14',shape=(len(smiles),))
    existing_fp=np.load(CACHE/'fingerprints_packed.npy',mmap_mode='r')
    existing_keys=np.load(CACHE/'inchikeys.npy',mmap_mode='r')
    for start in range(0,len(have),20000):
        i=have[start:start+20000]
        fp[i]=existing_fp[existing[i]]
        keys[i]=existing_keys[existing[i]]
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
    completed=0
    with (DIR/'molecule_smiles.jsonl').open('w',encoding='utf8') as f:
        for smi,i in smiles.items():
            f.write(json.dumps(smi)+'\n')
            if existing[i]>=0: continue
            mol=Chem.MolFromSmiles(smi)
            assert mol is not None, smi
            fp[i]=np.packbits(generator.GetFingerprintAsNumPy(mol))
            keys[i]=Chem.MolToInchiKey(mol)[:14]
            completed+=1
            if completed%20000==0: print('RDKit molecules',completed,flush=True)
    counts=(pool>=0).sum(1)
    labels=(pool>=0)&(keys[pool]==keys[target,None])
    print('Max/min correct candidates',labels.sum(1).max(),labels.sum(1).min(),flush=True)
    del fp,keys
    for name in ('fp','keys'): (DIR/f'{name}.partial.npy').replace(DIR/f'{name}.npy')
    for name,arr in dict(pool=pool,target=target,labels=labels,counts=counts,official_id=existing).items(): np.save(DIR/f'{name}.npy',arr)
    (DIR/'feature_manifest.json').write_text(json.dumps(dict(unique_smiles=len(smiles),reused=len(have),rdkit_computed=completed,spectra=len(pool)),indent=2))
if __name__=='__main__': main()
