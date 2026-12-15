# Reproduction guide

## What runs from this checkout

- Run `python scripts/report_results.py` to summarize the sanitized export with the standard library.
- Use [results.ipynb](../notebooks/results.ipynb) to compare the two splits and review the measured versus unrelated spectrum control.
- Run `python -m pytest -q tests` to exercise the package, ranking rules and score checks. The source-only suite omits checks that require copies of the upstream competition notebooks.
- With an authorized local copy of the competition training data, stages 00 through 07 and [run_all.py](../scripts/run_all.py) implement the baseline. The original Kaggle rerun environment and hidden test cannot be reconstructed from this repository.

## Training and inference

1. Build the identity table, spectral library and mass-indexed candidate pool. The first block of a standardized InChIKey identifies the structure after canonicalizing tautomers and removing stereochemistry.
2. Construct separate simulation and validation identities. Fit the validation FPNet with these identities excluded. Generate ranker rows with and without reference matches.
3. Train the boosted-tree ranker and evaluate the held-out lists before fitting the full FPNet. Use [default.yaml](../configs/default.yaml) for the settings and stage overrides. The baseline notebook expects the source and RDKit wheel to be mounted when run offline on Kaggle.
4. Pairwise fingerprint training, graph-based structure scoring and model comparisons are in scripts 08–23. Later scripts explore fragment evidence, analogue search, mass calibration, external libraries, candidate recovery and neural fusion.

## Submitted ranking changes

[Neural Tail](../casmi/final_rules.py) uses four scores in the order v10, v9, cross-physics, v11. [Feature construction](../casmi/neural_likelihood.py) combines the first two score columns into one family, compares candidates within and across formulas, and includes initial rank. [Training](../scripts/177_fit_neural_likelihood.py) optimizes a regularized conditional likelihood on reachable answers from GNPS and the permitted MassBank subset. The final application keeps the leader fixed and skips strong library hits at 0.825 or above. [Script 182](../scripts/182_build_neural_tail.py) contains the original integration and checks.

The later Iter17 family combines twelve scorers. Isomer Consensus uses LOTUS genus support within formula groups. Majority First requires support from at least five of eight new models and three of four existing models before allowing an otherwise eligible first-place exchange. The other late variants change rank two or insert a missing structure at rank twelve. Scripts 184–222 record these controlled comparisons. Scripts 223–236 document subsequent validation work.

## Historical dependencies

The numbered experiments are research records. Running all of them in sequence is unsupported. Many expect local intermediates in `analog_research/`, upstream assets in `tools/`, or previously generated Kaggle notebook directories. Historical training-account names in builders were replaced with placeholders. The account wrapper and operational monitoring scripts are excluded. Reusing these experiments requires providing their inputs, configuring your own destinations, and respecting the applicable licenses. The builders reference the original datasets and notebooks without redistributing them.

The [manifest](../results/notebook_manifest.json) lists local notebook hashes and the upstream Kaggle sources for selected entries. A digest identifies a build, but it cannot recover a missing file. Public upstream work includes [Cosmorin’s Iter17 reproduction](https://www.kaggle.com/code/cosmorin/how-to-reach-silver-casmi26-0-532-reproduction), the [neural scorer dataset](https://www.kaggle.com/datasets/cosmorin/casmi26-neon-3neural-scorers), and [discussion 765296](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765296) on structural evidence. Consult the [competition rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules) and each data provider's terms before reuse.

## Reading the tables

- `submissions.csv` contains only submission reference, status, displayed scores and UTC time. The notebook manifest maps selected references to builds. The word “selected” here means documented in this archive.
- `silver_dec15_public_vs_proxy.csv` compares each simulated ranking against the 0.533 Isomer Consensus reference. Positive ranks mean the first matching guess, while zero indicates no hit in the stored list. The local proxy omits portions of the full Kaggle pipeline.
- `mass_matched_*.csv` describe the donor controls. The labels “known” and “unseen” describe presence in the training catalogue. They do not establish exposure to each model's training data.
- `cross_source_combined.csv` includes a stress scenario that adds 211 known controls and charges for moving existing correct answers lower. Bootstrap intervals do not account for repeated model selection.
- The team rank was read directly from the private leaderboard. The leaderboard CSV returned by the Kaggle CLI during this check still contained the public scores.
