# Enveda CASMI 2026

A research archive for [Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra). The task was to rank up to 25 candidate molecular structures for each group of tandem mass spectra. The score is mean reciprocal rank (MRR).

**Varianceofx placed 585th of 7,425 teams on the preliminary private leaderboard**, up 115 positions. Kaggle displayed a bronze medal. This snapshot was taken on 15 December 2026, Singapore time, while results were awaiting verification.

| Result | Rank | Score |
| --- | ---: | ---: |
| Public leaderboard | 700 | 0.533 |
| [Private leaderboard](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard) | 585 | 0.376 |
| Best individual private result observed, Neural Tail | — | 0.378 |

**The most useful finding was a reversal.** Four entries tied at the displayed public maximum. Their private scores ranged from 0.372 to 0.376. A model that kept the first guess fixed and reranked the rest scored only 0.524 publicly, yet reached 0.378 privately. The leaderboard reports 0.376 for the team. See the [postmortem](docs/POSTMORTEM.md) for the validation failure, timing and limitations.

## Follow-up research

[Shared score offsets obscure isomer discrimination in neural MS/MS retrieval](https://doi.org/10.5281/zenodo.25687163) is a version 2 preprint by tensorhydra. The [standalone research repository](https://github.com/tensorhydra/msms-score-centering) includes the paper, a replay that requires no competition data and [38 model checkpoints](https://github.com/tensorhydra/msms-score-centering/releases/tag/v2.0.0). After screening for training overlap, subtracting a background score helped MIST by 3.48 percentage points on timsTOF and 2.28 on Orbitrap. ICEBERG already exceeded 95% accuracy in these two-candidate tests and changed little. The [original study snapshot](spectrum-study/) remains available here.

## Trained models

[Download the trained models on Hugging Face](https://huggingface.co/tensorhydra/enveda-casmi-2026-checkpoints). The archive includes 52 neural checkpoints in SafeTensors format, the baseline ranker and fitted reranking parameters. The model card shows how to load GraphNet.

Use the [checkpoint manifest](https://huggingface.co/tensorhydra/enveda-casmi-2026-checkpoints/blob/main/manifest.json) to find individual files and their SHA-256 hashes. After downloading the full archive, run `python verify.py` from its root to check all 91 artifacts.

## Explore the results

Run this from the repository root with Python 3.11. It uses the standard library and the bundled [submission history](results/submissions.csv).

```sh
python scripts/report_results.py
```

The [results notebook](notebooks/results.ipynb) compares the two leaderboards and checks the gap between training-catalogue and unseen molecules. The charts need pandas and matplotlib. The optional synthetic ranking example imports the local package. No Kaggle login or external data is needed.

## Train and test

```sh
python -m venv .venv
# Activate the environment, then run
python -m pip install -r requirements.txt
python -m pytest -q tests
```

For local training, obtain the authorized [competition data](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data). Point the configuration at the directory containing `train.parquet`. The training run is compute intensive and writes intermediate files to `artifacts/`.

```sh
python scripts/run_all.py --set paths.comp_dir=./data --set library.max_per_structure=5
```

The [baseline notebook](notebooks/casmi26_meta_pipeline.ipynb) and command-line runner implement library retrieval, a spectrum-to-fingerprint network and a boosted-tree ranker. They give a training and validation starting point. The competition entries also used upstream notebooks, additional neural scorers and large external catalogues. Those dependencies are identified in the [asset manifest](results/notebook_manifest.json). Rebuilding the exact Kaggle reruns requires the original assets and the hidden test environment.

## Project map

| Area | Contents |
| --- | --- |
| [casmi](casmi/) | Spectrum preprocessing, chemical identity, spectral library search, FPNet, graph models, fragment evidence, rankers and validation |
| [Final decision rules](casmi/final_rules.py) | Neural Tail coefficients and ranking, LOTUS consensus, model voting and protected runner-up rules |
| [Scripts](scripts/) | Training stages, offline experiments, notebook builders and counterfactual evaluations |
| [Tests](tests/) | Data-free regression tests for core algorithms, final rules and the score export |
| [Results](results/) | Sanitized scores, aggregate validation tables and notebook provenance |
| [Reproduction notes](docs/REPRODUCIBILITY.md) | Stage guide, assumptions, external inputs and attribution |

The trained checkpoints are hosted separately on Hugging Face. This repository excludes competition data, third-party notebook bundles, authentication files and raw predictions.
