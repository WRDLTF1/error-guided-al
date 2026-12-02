# Data preparation and provenance

The exact frozen local datasets are supplied as separate prepared release
assets. Keeping them outside Git history makes source clones small. Their
checksums are in `configs/datasets.json`; generated values may vary with
solver-library versions, so use the frozen assets for comparisons with the
stored numerical results.

To generate the medium Burgers dataset, for each seed 42, 43 and 44 run:

```sh
python -m tailrisk_al.burgers_data --output tailrisk_al/data/burgers_medium_seed42.npz --seed 42 --imbalance medium --train_n 10000 --val_n 1000 --test_n 1000 --nx 128 --viscosity 0.01 --final_time 0.5 --dt 0.001
```

Replace both the filename seed and `--seed` together. CE and Darcy use one
shared generated dataset across the three training seeds:

```sh
python -m tailrisk_al.ce_data --output tailrisk_al/data/ce_medium_train10000_seed42.npz --seed 42 --imbalance medium --train_n 10000 --val_n 1000 --test_n 1000 --nx 128 --length 16 --final_time 4 --dt 0.005
python -m tailrisk_al.darcy_data --output tailrisk_al/data/darcy_medium_seed42.npz --seed 42 --imbalance medium --train_n 10000 --val_n 1000 --test_n 1000 --nx 32
```

For anchored mild/severe Burgers data, use the matching medium dataset as
`--anchor_dataset`; this preserves the evaluation arrays and the nested pool
construction. The released metadata records the source mixtures.

Prepare CNS from the official source rather than republishing the raw files:

```sh
python -m tailrisk_al.cns_data --download --raw_dir tailrisk_al/data/pdebench_cns_raw --output tailrisk_al/data/cns_medium_seed42.npz --train_n 10000 --val_n 1000 --test_n 1000 --spatial_stride 8 --target_time 0.4 --seed 42
```

The downloader lists the five official file IDs and checksums. Downloading the
raw trajectories can be substantially larger than the processed benchmark.
Training/validation/test source rows are disjoint. Source R2 has a known
filename-versus-HDF5-viscosity discrepancy: the fixed input context is the
filename configuration code, not a verified physical viscosity. This is also
described in the manuscript; neither filenames nor attributes are silently
changed during preparation. `configs/cns_preprocessing.json` records the
original preprocessing metadata.

Datasets include candidate-pool numerical solutions because this is an offline
active-learning benchmark. Acquisition training accesses the currently queried
labels; do not train on the full stored pool when reproducing query budgets.
