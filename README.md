# NN-FF-FD-RA: Resolution-Aware Fourier-Feature Neural Correction

This repository provides the numerical implementation, trained model
artifacts, evaluation data, and reproducibility materials associated with
the research work:

**Resolution-Aware Fourier-Feature Neural Correction for the
One-Dimensional Cubic Focusing Nonlinear Schrödinger Equation**

## Repository structure

- `src/`: numerical operators, solvers, data utilities, and neural models.
- `scripts/`: training, evaluation, benchmarking, and result-export scripts.
- `tests/`: numerical validation and conservation/convergence checks.
- `data/nn_fd/`: training dataset, model checkpoints, normalization
  parameters, and training summaries.
- `results/nn_fd/`: raw evaluation artifacts used by the result-export script.
- `results/`: selected manuscript tables and result summaries.
- `figures/`: manuscript figures.
- `REPRODUCIBILITY_MANIFEST.csv`: metadata and SHA256 values for 15
  selected archived data, model, and evaluation artifacts. This is a
  selected-artifact checksum manifest, not a complete inventory of all
  source files, scripts, figures, audit outputs, or environment components.

## Requirements

Run from the repository root:

```bash
pip install -r requirements.txt
```

## Evaluation artifacts

| Experiment | File |
|---|---|
| Pointwise holdout (TEST28) | `results/nn_fd/nn_ff_fd_ra_holdout_test28.npz` |
| Unseen resolution (TEST29) | `results/nn_fd/nn_ff_fd_ra_robustness_n512_test29.npz` |
| Independent realizations (TEST37) | `results/nn_fd/independent_realization_generalization_test37.npz` |
| CPU operator benchmark (TEST38S) | `results/nn_fd/operator_cpu_benchmark_test38s.npz` |
| Error-distribution metrics | `results/nn_fd/paper_results_final/test28_error_metrics.npz` |

The training dataset and baseline, V3, and original pointwise RA model
artifacts are stored under `data/nn_fd/`.

The grouped-split RA candidate is a separate lineage and is not substituted
for the original pointwise model in this release.

## Exporting tables and figures

Run from the repository root:

```bash
python scripts/paper_results_final.py
```

The script reads archived evaluation arrays and exports tables, figures,
and a summary under:

`results/nn_fd/paper_results_final_20_8/`

This is a result-export workflow; it does not retrain the neural models.

Training and evaluation scripts are also provided. The V3 training
script resolves inputs and outputs relative to the repository root and
refuses to start if any of its canonical checkpoint, normalization, or
training-history outputs already exists. Back up or move those files
explicitly before retraining. Other training scripts may have different
overwrite behavior; preserve canonical artifacts before running them.

## Reproducibility

Archived arrays, checkpoints, normalization parameters, source files,
and exported manuscript results support inspection and reproduction of
the results directly supported by those archived inputs.

The script `scripts/paper_results_final.py` reads archived NPZ inputs
and exports the tables, figures, and summaries supported by those inputs.
It does not retrain the neural models or regenerate the original evaluation
datasets.

The inspected v1.0.0 repository snapshot does not contain the
complete original producer/evaluator workflows for TEST29, TEST37,
TEST38S, or the archived Table S1 metrics. For TEST29, the snapshot
includes a limited evaluator for one independent `N=512` group
(200 realizations, seed 20260825); it does not provide the complete
five-group evaluation stream or the paired analysis workflow. The
dedicated TEST37 and TEST38S producer/evaluator workflows and the
Table S1 metrics producer are absent from this snapshot.

The paired TEST29 analysis reported in the later manuscript revision
is a validated reconstruction from the pinned generator and archived
seed summaries, not recovery of the original production workflow.
Therefore, archived outputs can be inspected, but the complete set of
evaluation workflows cannot be rerun end-to-end from this snapshot
alone.

The paired FD4 and symmetry-audit materials prepared for manuscript
Revision v7 are not part of the v1.0.0 Zenodo release. They must be cited
or linked separately if they are subsequently deposited or supplied as
journal supplementary files.

The file `requirements.txt` specifies minimum dependency versions, not
an exact environment lock. The original software environment is not fully
recoverable from this release.

## Citation

Please cite the version-specific v1.0.0 software release:

Jalili, M. (2026). *mrmlili/NLS_NN_FD_Project: NN-FF-FD-RA Research
Code and Data Release* (Version v1.0.0) [Computer software]. Zenodo.
https://doi.org/10.5281/zenodo.24176760

Version-specific DOI: `10.5281/zenodo.24176760`.
Concept DOI (all versions): `10.5281/zenodo.24176759`.

The v1.0.0 release corresponds to GitHub tag `v1.0.0`, which resolves
to commit `b4e2d2dc8253d6a64bdf8d3c11b99032b1342ed0`. For reproducibility,
cite the version-specific DOI and identify any later repository commit
used for additional analyses.

## Licenses

- Software source code in `src/`, `scripts/`, and `tests/`: MIT License
  (`LICENSE`).
- Research datasets, model artifacts, numerical results, tables, and
  figures: Creative Commons Attribution 4.0 International (`LICENSE-DATA`).

Third-party dependencies remain subject to their respective licenses.

## Repository

https://github.com/mrmlili/NLS_NN_FD_Project