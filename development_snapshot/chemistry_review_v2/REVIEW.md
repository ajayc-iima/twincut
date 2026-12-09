# What changed when the fragment evidence entered the ranker?

The full model and the comparison model each fitted their weights on validation. These examples show disagreements between them on test spectra. To sample examples, the script shuffles the test rows with seed 737 and takes the first eligible case in each direction. It requires at least 16 candidates and a unique winning score for the full model.

## MassSpecGymID0206105

The full model gained a correct top-one identification. Formula **C19H18FN3OS**, adduct [M+H]+, 256 candidates. The five most intense available product-ion peaks are at m/z 356.1221, 147.0436, 260.0646, 271.1124, 234.0982.

![Reference and prediction](MassSpecGymID0206105.svg)

## MassSpecGymID0028434

The full model lost a correct top-one identification. Formula **C24H20N6O3**, adduct [M+H]+, 256 candidates. The five most intense available product-ion peaks are at m/z 263.1297, 338.1061, 235.1209, 207.0914, 235.1043.

![Reference and prediction](MassSpecGymID0028434.svg)

The fragment score checks mass compatibility after one or two non-ring bond cuts. Rearrangements, ring cleavages and alternative ion chemistry can yield additional explanations. A chemist can use these examples to assess which proposed cleavages deserve experimental follow-up.