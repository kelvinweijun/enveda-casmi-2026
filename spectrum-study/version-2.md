# Version 2 of the paired MS/MS retrieval preprint

[Version 2](https://github.com/kelvinweijun/enveda-casmi-2026/releases/tag/spectrum-centering-v2) · [Version 1](https://github.com/kelvinweijun/enveda-casmi-2026/releases/tag/spectrum-centering-v1)

## What changed

The preprint now evaluates the ICEBERG 2.1 msg_all checkpoint on 4,096 timsTOF pairs and 2,474 Orbitrap pairs. Every pair has finite target and donor margins. The selection, MIST predictions, MLP predictions, exclusion screen and definitions of success remain unchanged. The primary MLP experiments and external retrieval results are the same as in version 1.

| Sample | A · timsTOF | B · Orbitrap |
| --- | ---: | ---: |
| All pairs, version 2 | 4,096 | 2,474 |
| Removed by connectivity screen | 1 | 767 |
| Screened pairs, version 2 | 4,095 | 1,707 |
| Of which already in version 1 | 1,024 | 707 |
| Additional screened pairs | 3,071 | 1,000 |

The main analysis uses GPU predictions for every ICEBERG pair. Figure 3 compares the original CPU sample with the same pairs evaluated on GPU and with the additional pairs. All three analyses are exploratory. The added pairs share experimental sources and donor spectra with the originals.

The MIST gain minus the ICEBERG gain on the screened pairs was 3.55 percentage points on A (95% interval 2.77 to 4.33) and 2.24 on B (1.07 to 3.40). These paired contrasts describe the specific scoring systems and candidate sets. Models have different inputs, pretraining and starting accuracies. Neither binary accuracy nor joint assignment measures identification in a full database.

## Reproduce the archived calculations

Run the NumPy-only checks in the [README](README.md). The compare script regenerates the matched estimates from joint decision frequencies. The GPU sensitivity script regenerates the CPU and GPU agreement estimates and checks that both subsets recombine to the full ICEBERG result. The 10,000-draw bootstrap conditions on fitted models and donors. A different order of equivalent observations can change the endpoints slightly. The paper uses the order of the public frequency tables.

In runtime_counts.csv, divide each raw or centered value by four for pair accuracy. Disagreements count individual queries out of two, including differences in tie credit. Empty CPU fields identify additional pairs outside the original comparison. Each count is the frequency of a pattern. Overlap is the number of candidates present in the union of the MassSpecGym v1 and v1.5 train and validation sets. Select zero to reproduce the screen. This filter cannot establish pretraining history.

## Repeat the GPU inference from the input data

Rebuilding the inference requires permission to access the original competition data on Kaggle. Use the preparation, MLP and MIST steps in the README. Then build a private script with `python make_job.py YOUR_KAGGLE_USERNAME`. The generator checks the hash of the expanded script before use. The template and the job digest use LF newlines. The generated folder contains selection indices and should stay private.

With an authenticated Kaggle CLI and available GPU quota, run the following from the study directory, replacing YOUR_KAGGLE_USERNAME with your username. Choose a different notebook slug in the generated metadata if that name is already used for unrelated work.

```sh
kaggle kernels push -p cache/frozen_job --accelerator NvidiaTeslaT4
kaggle kernels status YOUR_KAGGLE_USERNAME/casmi26-paired-spectrum-audit
```

After completion, use the version number from the push output in place of VERSION.

```sh
kaggle kernels output YOUR_KAGGLE_USERNAME/casmi26-paired-spectrum-audit/VERSION -p cache/gpu-v2
python compare.py --collect kaggle
```

Check the log for selection verification, the RDKit version, zero prediction failures and final counts of 4,096 and 2,474. Confirm that both A_ice.npy and B_ice.npy exist. The archived script catches inference exceptions, so a completed status by itself is insufficient. The script uses mounted input data and the public Kaggle ICEBERG package. It uses network access to fetch a hash-pinned RDKit 2025.03.6 wheel on Python 3.13. The archived MIST adapter is present but unused. All MIST values come from the CPU path described in the README.

The [execution record](results/gpu_provenance.json) identifies the completed job and hardware. Kaggle images and hosted dependencies can change. Check the actual environment, coverage and score digests before comparing runs. The original CPU and GPU environments differed in hardware, batch sizes, PyTorch and RDKit. Cross-runtime agreement is a sensitivity check.
