# Numerical companion

Article: Error-Guided Active Learning for Neural Operators with Imbalanced Candidate Pools
Target journal: Neurocomputing
Prepared: 2026-11-30
Authors: Shiqiang Wei; Ye Li (corresponding author).
Affiliation: College of Computer Science and Technology, Nanjing University of
Aeronautics and Astronautics, Nanjing, 211106, China.
Corresponding author email: blueyeli20@nuaa.edu.cn.
First author email: blue2949198910@nuaa.edu.cn.

## Scope and files

This subdirectory contains numerical results supporting the manuscript, a
SHA-256 data manifest, and a Python verification script. Research implementations
and PDE preparation code are in the repository's `tailrisk_al/` directory.
Local training datasets are packaged separately; see the repository README
for the prepared assets and current publication status. Model checkpoints
are not included. Public CNS source data are available at
https://doi.org/10.18419/darus-2986.

- data/all_policy_cells.csv: 672 architecture/PDE/seed/budget/policy cells for
  mean relative L2 error and CVaR90. The design comprises two architectures,
  four PDE tasks, three seeds, four budgets and seven policies.
- data/nll_cells.csv: 96 NLL baseline cells, including five saved metrics and
  source-summary identifiers, under the manuscript's common final-training protocol.
- data/conditional_seed_bootstrap.csv: paired gains and exploratory conditional
  seed-bootstrap ranges for the fixed benchmark tasks. Budgets remain grouped
  within each seed trajectory; these are not uncertainty estimates over new PDEs.
- The remaining CSVs provide allocation controls, architecture comparisons,
  imbalance studies, physical/reference checks, cost summaries and diagnostics.
- data/evidence_solution_figure_values.npz and evidence_provenance.json document
  saved solution-figure values and their provenance.
- data/manifest_20261111.json records hashes of 31 data files. The historical
  date is retained because these numerical results have not been changed.

## Conventions

CVaR90 is the average of the largest 10% of relative solution errors.
Paired percentage reductions are 100 * (1 - method_error / comparator_error);
positive values favor the method. The stored identifier
residual_tail_static_allocation denotes Error-Guided AL; target_mass_random
denotes Target-mass Random; learned_uq denotes the NLL-DeepONet/NLL-FNO baseline.
Ensemble-uncertainty and NLL baselines are distinct policies.

## Verification

Extract the complete archive, then run from the extracted directory:

    python verify_numerical_data.py

Only the Python standard library is required. The script verifies data hashes,
the primary design cells, NLL metric agreement, paired summary reductions and
conditional bootstrap ranges. It does not train models or rerun PDE simulations.
The LaTeX typesetting source is supplied in a separate archive.

## Main-text Figure 1: availability and observed prediction error

The distribution_figure folder supports the revised Figure 1. It contains
all 3,000 source-labelled test errors from existing Burgers / DeepONet /
Target-mass Random / B=1024 results (seeds 42, 43, 44), per-seed source
means, a plotting summary, a reconstruction script and SHA-256 hashes.
All five sources contain 200 test inputs per seed. Error bars are one
sample standard deviation across the three source means, not a confidence
interval. Source names follow the Burgers input generator. Prediction
errors describe the stated trained model and budget; they are retrospective
diagnostics rather than inputs to acquisition. No models were retrained.

Run: python distribution_figure/plot_distribution.py
Dependencies: NumPy and Matplotlib. PDF, SVG and PNG outputs are produced.

The additional_input_diagnostics folder preserves the input-gradient arrays
and acquired-source counts from the earlier three-panel figure. These
support the compact textual description in Section 5.2. Its plotting script
reconstructs the archived three-panel illustration, not current Figure 1.
The original numerical-result files and their manifest remain unchanged.


Additional fixed-selection training-duration evidence

training_duration/ contains the current-method Burgers 400/800-epoch audit:
36 original/audit records, 18 matched selections, full training/validation
histories, paired metric summaries, provenance hashes and reconstruction code.
Run python training_duration/reconstruct.py to verify all audit CSV values
and rebuild its figure. The original main-study files are unchanged.
