# Packaging changes

The 39 research Python files listed in `configs/source_sha256.json` are exact
copies of the research workspace. New scripts under `scripts/` provide portable
launch, dataset checks and the public test selection.

The numerical companion is copied from the submission supplement. The local
Python executable path was removed from `results/training_duration/environment.json`;
its entry in the adjacent `sha256.json` was updated accordingly. The companion
READMEs now point to this candidate's code, separate data assets and reproduction
scope; the audit README's checksum was refreshed. No numerical
measurements, selection indices or training histories were changed.

The local PDE NPZ files are copied byte for byte. Their metadata uses a relative
anchor-dataset path in place of a machine-specific absolute path. CNS numerical
fields, model checkpoints, manuscript drafts and unrelated projects are not
included. CNS preparation uses the official source and preserves its provenance.

No license has been added. Code and the four local dataset archives are
published at https://github.com/WRDLTF1/error-guided-al/releases/tag/v0.1.0.
