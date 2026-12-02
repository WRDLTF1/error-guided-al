Burgers fixed-selection training-duration audit

Scope: DeepONet; budgets 1024 and 4096; seeds 42,43,44; current
residual_tail_static_allocation, target_mass_random, ensemble_uncertainty.
records.json contains the 36 original/audit records, selected indices,
training configuration, per-epoch history and validation/test metrics.
All 18 new fits use fresh 800-epoch cosine schedules; original fits use 400.
Checkpoint selection uses validation mean relative-L2, never test CVaR90.
The two schedules are independent fits, not checkpoint continuation.

Reconstruct and verify: python reconstruct.py
Requires numpy and matplotlib. Writes the vector figure and verifies the
three supplied CSV files against records.json. Positive paired gains mean
lower error: 100*(1-ours/baseline), averaged across paired seeds.
The provenance file records source/data/code SHA-256 hashes. code/ contains
the audit wrapper and relevant training sources for reference; running
the historical training wrapper requires archived run artifacts. See the
repository's docs/REPRODUCTION.md for source, data and portable-runner scope.
No raw PDE fields or model checkpoints are included in this numerical supplement.
The main-study results and all previously supplied evidence are unchanged.
