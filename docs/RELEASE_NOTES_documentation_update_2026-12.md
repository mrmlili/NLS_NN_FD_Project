# Documentation update proposal — December 2026

This branch is an additive update based on the immutable v1.0.0 release snapshot.

- Base Git tag: `v1.0.0`
- Base commit: `b4e2d2dc8253d6a64bdf8d3c11b99032b1342ed0`
- Zenodo version DOI: https://doi.org/10.5281/zenodo.24176760
- Zenodo concept DOI: https://doi.org/10.5281/zenodo.24176759

## Changes

1. README now cites the existing version-specific Zenodo DOI and identifies the exact GitHub commit associated with v1.0.0.
2. README narrows the reproducibility claim: archived-input export is distinguished from regenerating datasets or rerunning all producer/evaluator workflows. It explicitly notes that one limited TEST29 `N=512` evaluator group (200 realizations, seed 20260825) is present, while the complete five-group and paired workflow is not.
3. README identifies the absent complete TEST29 workflow and the absent dedicated TEST37/TEST38S producer/evaluator workflows and archived Table S1 metrics producer.
4. README states that the 15-entry manifest is a selected-artifact checksum manifest, not a complete inventory.
5. README clarifies that `requirements.txt` contains minimum dependency versions, not an exact environment lock.
6. Comments in `src/nn_data.py` distinguish the exactly periodic phase, the finite Gaussian image sum (generally not exactly periodic), and the periodic-indexed finite-difference grid convention. The boundary-mismatch comment makes no unquantified smallness claim. No numerical operation, parameter, random draw, formula, or output is changed.
7. `scripts/train_nn_fd_v3.py` now resolves the model import from the repository `src/` directory and its data/output paths from the repository root, independent of the current working directory. Before loading data or training, it refuses to run if any of its three canonical output artifacts already exists, preventing accidental overwrite. This guard has been reviewed statically but not runtime-tested.

## Explicit non-changes

- The v1.0.0 Git tag, base commit, and Zenodo record are unchanged.
- The NN-FF-FD-RA model, checkpoint, training data, archived evaluation arrays, and numerical calculations are unchanged.
- No training or evaluation was run by this documentation/path patch. No runtime import/preflight test has yet been reported; the V3 path/import repair has been reviewed statically only.
- The Revision v7 paired FD4/symmetry supplementary package is not part of the v1.0.0 Zenodo archive. It requires a separate versioned deposit or journal supplementary upload.
- This branch is a proposal for review. No new Zenodo version has been published by this change.
