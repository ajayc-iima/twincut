# Fragment evidence beyond bridge cuts

The first model checks only bonds outside rings. A ring can remain connected after one bond breaks and split after a second one breaks. This extension enumerates connected components obtainable with one or two bond cuts, including fragments from rings, bridged systems, and fused rings. It evaluates the 16 highest-scoring MIST candidates plus exact ties at the cutoff. All other candidates retain a zero value for these three features and remain eligible for final retrieval.

A depth-first spanning tree assigns each subtree a bit mask of the non-tree edges that cross its boundary. A zero mask identifies a bridge. Two tree edges with equal nonzero masks disconnect a component if both are cut. A mask containing a single non-tree edge identifies the corresponding tree-edge / non-tree-edge cut pair. The procedure sums isotope masses and attached hydrogen masses over actual component atoms. Disconnected input SMILES receive zero evidence. [Graph oracle and test cases](check_frag3.py)

For the observed adduct, a single bridge cut allows a hydrogen offset of −1, 0 or +1. Two cuts allow −2, 0 or +2. Each peak contributes according to the square root of its relative intensity. Peak m/z values within 1.5 Da of the precursor or above it are excluded. The software calculates three scores.

| Feature | Calculation |
|---|---|
| Ring and bridge support | For each peak choose the highest Gaussian mass match, using a width of max(1.8 mDa, 9 ppm). A single bridge cleavage has weight 1.0, a two-bridge cleavage 0.7, and two ring cuts 0.5. Sum normalized intensity-weighted support. |
| Distinguishing peaks | Calculate support for each shortlisted candidate and peak. Give a peak more weight when few of the shortlisted candidates explain it. This uses only the candidates supplied for that query. |
| Mass precision | Use a narrower Gaussian kernel. Downweight peak matches in regions where many distinct fragment masses lie within 0.6 Da. When the precursor mass discrepancy is under 0.05 Da, also allow a precursor-referenced neutral-loss match with a modest penalty. |

Masses can coincide for unrelated fragment structures. The rules do not predict a bond's dissociation energy, charge migration or the probability of a real fragmentation pathway. Including these features in a scorer tests whether their mass evidence helps distinguish candidates on this dataset. The paper-pool computation reruns the shortlist and peak discrimination for each published candidate set.

Run the project RDKit interpreter on `check_frag3.py`, then `frag3.py val test paper`. The score matrices in each split use the same row, mask, and candidate indexing as their MIST cosine inputs. No test outcome enters the scoring rules.
