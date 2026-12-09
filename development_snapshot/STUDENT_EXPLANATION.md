# Identifying a molecule from its fragments

Imagine a chemist has an unknown molecule. A mass spectrometer breaks copies of it into smaller pieces and measures their mass-to-charge ratios. The resulting peaks provide clues about the original structure, rather like pieces of a broken LEGO model.

Our AI receives those clues and a list of possible molecules. The candidates have the same molecular formula: the same numbers of each kind of atom, arranged differently. Its job is to rank the candidates and put the correct structure first.

We compare a model that examines the evidence once with a model that updates its ranking, revisits the evidence and repeats that process four times. Repeated computation is a design choice we test, not proof that the model reasons like a person.

We use a public dataset with known answers. Training examples teach the model; validation examples guide development; a separate test set measures the final result after the model is fixed. Success means identifying more molecules correctly under a clearly stated comparison, not merely fitting the training examples.

The potential chemistry contribution is a better computational method for interpreting experimental measurements. Such a method could help narrow down the identity of a compound in a plant extract, biological sample or environmental sample. The practical output is a shortlist for further chemical investigation. This benchmark experiment alone does not demonstrate performance on every real sample or instrument.

The research contribution is to establish whether candidate-conditioned repeated attention improves molecular identification, how much computation it costs, and when it fails. A careful negative result is informative too: our first pilot favoured the one-pass model, and subsequent comparisons are recorded separately.

**One sentence:** We are teaching an AI to identify a molecule from the pieces it breaks into, and testing whether checking its answer several times makes it more accurate.
