# Reproducibility manifest scope

`REPRODUCIBILITY_MANIFEST.csv` in the v1.0.0 snapshot contains 15 selected entries covering the training dataset, selected baseline/V3/pointwise-RA model artifacts, selected evaluation arrays, and one archived error-metrics file.

It is a selected-artifact checksum manifest. It is not a complete inventory of:
- all source modules and scripts;
- all manuscript figures and tables;
- all paired FD4/symmetry audit outputs prepared for the later Revision v7;
- the full software environment or exact dependency lock;
- every producer/evaluator workflow required to regenerate all reported experiments.

The manifest is intentionally not expanded with artifacts that are not present in the repository snapshot. The Revision v7 paired audit supplement must be attached to a journal submission or deposited separately before it can be listed as a repository/archive artifact.

For exact file verification, use the byte size and SHA-256 values recorded per row. The `SourceRelativePath` field identifies the corresponding source-package path; `RepositoryPath` identifies the path within this repository.
