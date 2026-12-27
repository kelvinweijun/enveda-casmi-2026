# Paired isomer study protocol, version 1

This is a local analysis plan written after the competition pilot and inspection of data availability, before computing the new models' scores. It is not a registered report. Earlier competition experiments may have used these library records. No pilot outcomes enter model fitting.

## Question

Does removing a candidate pair's average preference under nearby unrelated spectra improve top-1 identification for formulas absent from training? Does training exposure change discrimination for the same pairs at fixed acquisition conditions?

## Panels

Use CASMI 2026 train.parquet only. Construct two panels independently, enveda-180 timsTOF (A, query 40 eV) and pluskal_ms2 Orbitrap (B, query 30 NCE). Train on 60 in each source's native units. Select single energies, protonated positive ions, at least five peaks, precursor 100 to 900, first eligible row per identity and setting. Exclude identities in the prior 1,091-row validation audit. Select by deterministic SHA-256 ordering up to 4,096 formulas per source with two distinct connectivity keys and matching formula. Use one pair per formula and query both members. Reserve A formulas from B. Check consistency between energies, valid molecular structures, neutral formula, and distinct spectra. Keep fingerprint collisions and give half credit for ties. Require at least eight other formulas within 10% in precursor mass. Donors are both query spectra of the nearest eight such formulas in the same source. No labels are used for choosing donors. Record exclusions.

## Controlled training

Fit a small fingerprint MLP on binned fragments and neutral losses, 128 hidden units with GELU, 1,024 radius-two Morgan bits, binary cross-entropy, AdamW, learning rate 0.003, batch size 128, 24 epochs. No early stopping. Repeat seeds 19, 43, 71. For each source and seed randomly partition formulas into equal halves and train complementary models on both members of their assigned formulas. Score each pair twice, once with a model trained on neither member and once with the complementary model trained on both. Hold training set size fixed. In a second experiment train two complementary models on one randomly assigned member per formula and then the opposite member. Compare preference for the exposed member and accuracy on each member. No data sharing across sources in fitting.

## Measures

The raw candidate margin is the dot product of fingerprint logit vector and the bit difference between the two structures. The adjusted margin subtracts its mean over the 16 donor spectra. Positive rescaling by a donor standard deviation cannot change a single model's binary decision. Average outcomes over seeds, not logits. The primary contrast is adjusted minus raw balanced accuracy in the neither-exposed condition on A, then independently on B. Claim replicated benefit only if both two-sided 95% intervals are wholly positive. Secondary contrasts include both versus neither, the one-member condition, global mean subtraction, paired score ordering, and library cosine. Use paired bootstrap over formula averages (10,000 resamples, seed 603). Intervals describe observed formula variation conditional on fitted models. Report each training seed. Do not treat donors, spectra, or seeds as independent test units.

## Interpretation

The same donor set serves both members. A spectrum-independent preference gets exactly half credit averaged over the pair. Separately measure whether the model assigns the larger signed margin to the correct member when both spectra are scored. Subtracting a common offset cannot change that ordering. These are conditional ranking tests with guaranteed candidate coverage. Do not infer open-world identification accuracy. The pilot, frozen competition checkpoint diagnostics with uncertain exposure, broader retrieval, cross-source and scaffold analyses are exploratory. Document deviations and all tested primary outcomes regardless of sign.
