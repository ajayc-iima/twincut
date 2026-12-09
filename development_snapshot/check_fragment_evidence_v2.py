"""Verify fragment masses by independently disconnecting each eligible bond pair in RDKit."""
import csv
import sys
import itertools
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fragment_evidence_v2 import CACHE, ROOT, evidence, fragments


def enumerated_by_removal(smiles):
    mol = Chem.MolFromSmiles(smiles)
    bridges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds() if not b.IsInRing()]
    pt = Chem.GetPeriodicTable()
    mass = np.array([(pt.GetMassForIsotope(a.GetAtomicNum(),a.GetIsotope()) if a.GetIsotope()
                      else pt.GetMostCommonIsotopeMass(a.GetAtomicNum())) + a.GetTotalNumHs()*1.007825032
                     for a in mol.GetAtoms()])
    values = [[],[]]
    for n in (1,2):
        for cut in itertools.combinations(bridges,n):
            graph = Chem.RWMol(mol)
            for u,v in cut:
                graph.RemoveBond(u,v)
            components = Chem.GetMolFrags(graph,asMols=False)
            assert len(components) == n+1
            for component in components:
                if all((u in component or v in component) for u,v in cut):
                    values[n-1].append(mass[list(component)].sum())
    return [np.sort(x) for x in values]


def run_checks():
    cases = ['C','CC','CCCCCCC','CC(C)(O)CC(C)CO','C1CCCCC1','Cc1ccc(CCO)cc1',
             'C1CC2CCC1C2','C1CC1CCC2CC2','[13CH3]C(=O)O','N[C@@](F)(C)CO']
    for s in cases:
        reference = enumerated_by_removal(s)
        mol = Chem.MolFromSmiles(s)
        permuted = Chem.RenumberAtoms(mol,list(reversed(range(mol.GetNumAtoms()))))
        for representation in (s,Chem.MolToSmiles(permuted,canonical=False)):
            for observed, expected in zip(fragments(representation),reference):
                np.testing.assert_allclose(np.sort(observed), expected,rtol=0,atol=1e-6)
    # The methyl/CH2OH bridge in ethanol leaves CH3O on one side.
    frag = fragments('CCO')
    for sodium,ion in [(False,1.00727645),(True,22.98922070)]:
        expected = 12 + 3*1.007825032 + 15.99491462 + ion
        # Include an unmatched peak, a precursor-near peak and padding.
        peaks = np.array([[46.0418648+ion,1.1],[expected,1.],[13.3333,.25],
                          [46.0418648+ion-.8,1.],[0.,0.]])
        np.testing.assert_allclose(evidence(frag,peaks,sodium),2/3)
        assert evidence(frag,peaks,not sodium) == 0
    # Check all metadata adduct flags, parent masses and inferred peak padding conventions.
    cached = np.load(CACHE/'peaks.npy',mmap_mode='r')
    context = np.load(CACHE/'formula_features.npy',mmap_mode='r')
    n = 0
    with (CACHE/'metadata.tsv').open(encoding='utf8',newline='') as file:
        for n,row in enumerate(csv.DictReader(file,delimiter='\t'),1):
            assert row['adduct'] in ('[M+H]+','[M+Na]+')
            assert bool(context[n-1,121]) == (row['adduct']=='[M+Na]+')
            assert cached[n-1,0,0] == np.float32(row['precursor_mz'])
    assert n == len(cached)
    for block in np.array_split(cached,32):
        assert np.all(block[:,0,1] == np.float32(1.1))
        assert np.all((block[:,1:,1]>=0)&(block[:,1:,1]<=1))
        assert np.all(block[:,1:,1][block[:,1:,0]==0] == 0)
    result = dict(molecular_graphs=len(cases),checked_atom_orders=2,all_cut_multisets_agree=True,
                  proton_and_sodium_peak_fixtures=True,cache_rows_checked=n,
                  disconnected_structures='scorer returns no fragment evidence')
    target = ROOT/'results'/'fragment_evidence_v2_checks.json'
    target.write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    run_checks()

