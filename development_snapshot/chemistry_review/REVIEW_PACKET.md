# Chemistry review packet

Six validation examples selected reproducibly, including failures. These are illustrative cases from early models; they are not an unbiased accuracy estimate or held-out evidence.

The task is to distinguish candidates with a supplied molecular formula from one MS/MS spectrum. Absolute stereochemistry is outside the two-dimensional identity metric. Peak plots show the top 60 retained measured peaks, excluding the extra precursor token.

For each case, assess whether the leading peaks and plausible neutral losses can discriminate the structures; whether protonation/adduct, collision energy and instrument conditions change that interpretation; and whether the benchmark label is defensible. Record uncertainty and alternative assignments. No fragment assignments have been asserted by the model.

The reviewer can focus on organic structure elucidation and MS interpretation; instrument-specific fragmentation claims may need an MS/MS specialist. This packet has not been sent to anyone.

## Case 1: contrastive only correct

MassSpecGymID0030361; 256 candidates; Orbitrap; collision-energy field: 22.060395.

![Spectrum](case_1_spectrum.png)

![Candidate structures](case_1_structures.svg)

Correct structure: `CN/C(=C\[N+](=O)[O-])NCCSCc1ccc(CN(C)C)o1`

Contrastive prediction: `CN/C(=C\[N+](=O)[O-])NCCSCc1ccc(CN(C)C)o1`

One-pass prediction: `CCN(CC)CCNC(=O)c1ccc(N)cc1S(N)(=O)=O`

Reviewer notes: diagnostic peaks / competing explanations / confidence / missing information.

## Case 2: contrastive only correct

MassSpecGymID0092074; 256 candidates; Orbitrap; collision-energy field: 60.0.

![Spectrum](case_2_spectrum.png)

![Candidate structures](case_2_structures.svg)

Correct structure: `CCOc1ccc2[nH]cc(C(=O)NCc3ccccc3)c(=O)c2n1`

Contrastive prediction: `CCOc1ccc2[nH]cc(C(=O)NCc3ccccc3)c(=O)c2n1`

One-pass prediction: `O=C(N[C@@H](CCc1nc2ccccc2[nH]1)C(=O)O)c1ccccc1`

Reviewer notes: diagnostic peaks / competing explanations / confidence / missing information.

## Case 3: onepass only correct

MassSpecGymID0215985; 256 candidates; Orbitrap; collision-energy field: 60.0.

![Spectrum](case_3_spectrum.png)

![Candidate structures](case_3_structures.svg)

Correct structure: `O=C(CCC(=O)N1CCCC1c1nc2ccccc2s1)NCCc1c[nH]c2ccccc12`

Contrastive prediction: `Cc1cccc(C)c1NC(=O)C(Cc1c[nH]c2ccccc12)NC(=O)CCc1nccs1`

One-pass prediction: `O=C(CCC(=O)N1CCCC1c1nc2ccccc2s1)NCCc1c[nH]c2ccccc12`

Reviewer notes: diagnostic peaks / competing explanations / confidence / missing information.

## Case 4: onepass only correct

MassSpecGymID0002827; 30 candidates; Orbitrap; collision-energy field: 90.0.

![Spectrum](case_4_spectrum.png)

![Candidate structures](case_4_structures.svg)

Correct structure: `COc1cc(OC)n2nc(S(=O)(=O)Nc3c(Cl)ccc(C)c3Cl)nc2n1`

Contrastive prediction: `NC(N)=N/C(N)=N/c1ccc(Oc2ccc(Cl)cc2Cl)cc1S(=O)(=O)O`

One-pass prediction: `COc1cc(OC)n2nc(S(=O)(=O)Nc3c(Cl)ccc(C)c3Cl)nc2n1`

Reviewer notes: diagnostic peaks / competing explanations / confidence / missing information.

## Case 5: both incorrect

MassSpecGymID0037094; 76 candidates; QTOF; collision-energy field: missing.

![Spectrum](case_5_spectrum.png)

![Candidate structures](case_5_structures.svg)

Correct structure: `CC(O)(CS(=O)(=O)c1ccc(F)cc1)C(=O)Nc1ccc(C#N)c(C(F)(F)F)c1`

Contrastive prediction: `C[C@H]1Oc2c(F)cc(-c3cccc(S(C)(=O)=NC(=O)C(F)(F)F)c3)cc2NC1=O`

One-pass prediction: `CC1(C)C(=O)N(c2ccc(F)c(C(F)(F)F)c2)C(=O)N1S(=O)(=O)c1ccccc1`

Reviewer notes: diagnostic peaks / competing explanations / confidence / missing information.

## Case 6: both incorrect

MassSpecGymID0045583; 256 candidates; QTOF; collision-energy field: 40.0.

![Spectrum](case_6_spectrum.png)

![Candidate structures](case_6_structures.svg)

Correct structure: `CNC(=C[N+](=O)[O-])NCCSCc1ccc(CN(C)C)o1`

Contrastive prediction: `C[C@H](Cn1cccn1)NC(=O)[C@@H]1CCCN(S(C)(=O)=O)C1`

One-pass prediction: `C[C@@H](Cn1ccnc1)NC(=O)[C@H]1CCCN(S(C)(=O)=O)C1`

Reviewer notes: diagnostic peaks / competing explanations / confidence / missing information.
