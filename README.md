# Error-Guided Active Learning for Neural Operators

Research code accompanying **Error-Guided Active Learning for Neural Operators
with Imbalanced Candidate Pools**, by Shiqiang Wei and Ye Li.

The method combines target input frequencies, learned solution-error estimates
and within-region coverage to allocate expensive PDE solution queries. The
experiments evaluate DeepONet and Fourier neural operators on CE, Burgers,
Darcy and compressible Navier–Stokes problems.

The current method identifier is **`residual_tail_static_allocation`**.
`residual_tail` is an earlier variant and must not be substituted for the
proposed method. Target-mass Random is `target_mass_random`.

The code and benchmark data are published in
[release v0.1.0](https://github.com/WRDLTF1/error-guided-al/releases/tag/v0.1.0).
See `docs/REPRODUCTION.md` for supported entry points and historical-runner
dependencies. No software license has been selected.

## Verify the reported results without training

From the repository root:

```sh
python results/verify_numerical_data.py
python results/training_duration/reconstruct.py
```

The first script uses only the Python standard library. It recomputes the
primary paired improvements and conditional seed-bootstrap summaries. The
second requires NumPy and Matplotlib; it checks the 400/800-epoch Burgers audit
and rebuilds its figure from the saved records. See `results/README.md` for
the complete numerical companion.

## Environment

The original environment uses Python 3.9, PyTorch 2.5.0 and CUDA 12.4. Create
an isolated environment, install an appropriate PyTorch build for your device,
then install the pinned Python dependencies:

```sh
python -m pip install -r requirements.txt
```

The numerical verifiers do not require a GPU. Full active-learning experiments
train many probe and final models; the short code tests are not paper results.

## Data

The release assets contain the exact local numerical datasets:

- [burgers-main.zip](https://github.com/WRDLTF1/error-guided-al/releases/download/v0.1.0/burgers-main.zip): three medium-mixture datasets, seeds 42–44.
- [ce-main.zip](https://github.com/WRDLTF1/error-guided-al/releases/download/v0.1.0/ce-main.zip): the shared CE dataset.
- [darcy-main.zip](https://github.com/WRDLTF1/error-guided-al/releases/download/v0.1.0/darcy-main.zip): the shared Darcy dataset.
- [burgers-imbalance.zip](https://github.com/WRDLTF1/error-guided-al/releases/download/v0.1.0/burgers-imbalance.zip): mild and severe Burgers datasets, seeds 42–44.

Extract each required asset **at the repository root**; each archive contains
`tailrisk_al/data/...`. `configs/datasets.json` records sizes and SHA-256 hashes.
Run `python scripts/verify_datasets.py` after extracting all four assets.
The published [SHA256SUMS.txt](https://github.com/WRDLTF1/error-guided-al/releases/download/v0.1.0/SHA256SUMS.txt)
provides SHA-256 checksums for the four archives.

CNS raw files remain at the official [PDEBench source](https://doi.org/10.18419/darus-2986).
Use `tailrisk_al/cns_data.py` for downloading, checksum verification and
preprocessing. The original source terms apply to those files. See
`docs/DATA.md` for preparation commands and the input-context provenance note.

## Run the main method and shared baselines

The portable launcher defaults to printing a command without starting training:

```sh
python scripts/run_experiment.py --task burgers --architecture deeponet --method residual_tail_static_allocation --seed 42
```

After extracting the data, add `--execute` to train. Use `--architecture fno`
for FNO acquisition and evaluation. The six supported policies are the proposed
method, Random, Target-mass Random, Core-set, LCMD and ensemble uncertainty.
The launcher fixes the paper settings, rejects existing output directories and
checks the published local dataset hash before training.

The NLL baseline has a separate training protocol. Its original implementations
and frozen configurations are included; do not replace it with ensemble
uncertainty or run it under the relative-MSE probe schedule. The reproduction
scope and historical-runner dependencies are detailed in `docs/REPRODUCTION.md`.

## Code map

- `tailrisk_al/acquisition.py`: input features, partitions, predicted errors,
  regional quotas and coverage, plus competing acquisition rules.
- `tailrisk_al/model.py`, `fno_model.py`, `fno_acquisition_model.py`: operator
  networks, training and metrics.
- `tailrisk_al/*_data.py`: local PDE solvers and CNS preparation.
- `tailrisk_al/*uq*.py`: learned predictive-uncertainty baseline and its protocols.
- `tailrisk_al/audit_convergence.py`: final-model retraining on fixed selections.
- `tailrisk_al/tests/`: small implementation tests.
- `configs/`: fixed configurations, source fingerprints and dataset hashes.
- `results/`: primary results, matched controls, other supporting analyses and
  the training-duration audit, with verification/reconstruction scripts.

Original research modules are copied without method changes. Their SHA-256
fingerprints are listed in `configs/source_sha256.json`. The portable launcher
is a packaging addition and does not modify the acquisition implementation.

## Experimental interpretation

The four training-query budgets are 512, 1024, 2048 and 4096, including 256
initial samples. The common 1000-example labeled validation set is additional
to these training-query budgets. Test solutions are used for evaluation.
Final checkpoints are selected by validation mean relative error.

Across the fixed four-PDE collection and three seeds, mean paired CVaR90 gains
over Target-mass Random are 2.86% for DeepONet and 10.02% for FNO. These are
aggregate comparisons, with all baseline outcomes retained in the companion.
The additional 800-epoch Burgers study is a fixed-selection sensitivity audit;
it does not replace the original main results.
