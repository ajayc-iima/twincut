"""Verify the <=2 bond-cut mass enumeration against direct deletion on small graphs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from itertools import combinations
import json
import numpy as np
from rdkit import Chem
from frag3 import cut_masses,H,TABLE,RESULTS

def oracle(smiles):
    mol=Chem.MolFromSmiles(smiles)
    z=[(TABLE.GetMassForIsotope(a.GetAtomicNum(),a.GetIsotope()) if a.GetIsotope() else TABLE.GetMostCommonIsotopeMass(a.GetAtomicNum()))+H*a.GetTotalNumHs() for a in mol.GetAtoms()]
    edges=[(b.GetBeginAtomIdx(),b.GetEndAtomIdx(),b.IsInRing()) for b in mol.GetBonds()]
    out=[set() for _ in range(3)]
    for k in (1,2):
        for cut in combinations(range(len(edges)),k):
            adj=[[] for _ in z]
            for i,(a,b,_) in enumerate(edges):
                if i not in cut:
                    adj[a].append(b)
                    adj[b].append(a)
            done=set()
            for first in range(len(z)):
                if first in done: continue
                component={first}; pending=[first]
                while pending:
                    for j in adj[pending.pop()]:
                        if j not in component: component.add(j);pending.append(j)
                done|=component
                if len(component)==len(z): continue
                boundary=[(a,b,r) for a,b,r in edges if (a in component)!=(b in component)]
                if len(boundary)!=k: continue
                cat=0 if k==1 else (2 if all(r for _,_,r in boundary) else 1)
                out[cat].add(round(sum(z[j] for j in component),5))
    return out

smiles=["COC","CC(C)CC","C1CCCCC1","Cc1ccc(O)cc1","c1ccc2ccccc2c1","C1CC2CCC1C2","C1CC2(CC1)CCC2","O=C1NCCC1","C1CC1C2CC2","[13CH3]C1CCC(O)CC1","CC[NH2+]CC"]
for s in smiles:
    expected=oracle(s)
    for i,masses in enumerate(cut_masses(s)[:3]):
        assert set(masses.tolist())==expected[i],(s,i,masses,expected[i])
(RESULTS/"frag3_graph_checks.json").write_text(json.dumps(dict(cases=smiles,checks="independent comparison against all one- and two-edge deletions, connected components and element/isotope sums",passed=True),indent=2))
print("Passed",len(smiles),"complete graph enumerations")
