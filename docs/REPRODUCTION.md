# Reproduction scope

## Working without the private research workspace

The numerical companion verification and the six-policy portable launcher do
not require the original directory of archived experiments. The latter uses
the original shared active-learning runner with explicit paper settings and
the exact dataset files. It defaults to a dry run. Full training is not part
of packaging validation, and a new machine is not guaranteed to reproduce
floating-point trajectories bit for bit.

## Learned predictive uncertainty

The seventh baseline uses a separate NLL objective for acquisition and a fresh
relative-MSE evaluation operator. The source components are included:

- DeepONet: `predictive_uq_model.py` and `learned_uq_acquisition.py`.
- FNO: `fno_predictive_uq.py` and `fno_learned_uq_acquisition.py`.
- Frozen configurations: `configs/learned_uq_baseline_v1.json` and
  `configs/fno_learned_uq_v1.json`.
- Original orchestration: `run_learned_uq_baseline.py`,
  `run_learned_uq_high_budget.py`, `run_fno_learned_uq.py` and
  `run_fno_learned_uq_cns_coord_fix.py`.

The original orchestration scripts validate historical reports, source hashes
and saved intermediate runs. Those archival dependencies are not all included
in this compact release, so these scripts are provided for provenance and
are **not advertised as fresh-clone command-line entry points**. The same
qualification applies to historical control/diagnostic wrappers. A portable
NLL acquisition entry point and complete automated reruns of every supporting
study are still packaging work; the complete saved numerical comparisons can
already be verified independently.

DeepONet NLL probes warm-start network weights between rounds, reset the Adam
optimizer, and use 1500 epochs with batch size 32. FNO NLL probes are trained
afresh for 150 epochs. The CNS final-FNO coordinate adapter is documented in
the original correction wrapper; this changes coordinate representation, not
the selected labels or frozen training configuration.

## Tests

From the repository root, in the research Python environment:

```sh
python scripts/run_tests.py
```

The runner executes 61 implementation tests and explicitly skips one original
workspace audit that requires archived models and run records. Original test
files remain unchanged. Most checks use small synthetic fixtures; they do not
establish the paper's numerical performance or replace full training.

## Publication state

The source is published at https://github.com/WRDLTF1/error-guided-al and the
four local dataset archives are attached to
https://github.com/WRDLTF1/error-guided-al/releases/tag/v0.1.0.
Anonymous access to the checksum file, the four download endpoints and the
tagged source archive was verified on 2026-12-02. Dataset payloads were checked
locally; they were not downloaded again during the anonymous-access check.
No software license has been selected.
