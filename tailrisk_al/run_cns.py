"""Prepare (optionally download) and run the frozen method on PDEBench 1D CNS.

This wrapper deliberately reuses the established sequential runner.  CNS-only
changes are confined to the public-data adapter, multichannel input features,
and the output coordinate/channel encoding; acquisition hyperparameters and
training logic are unchanged.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tailrisk_al.cns_data import download_cns_sources, load_dataset, prepare_cns_dataset
from tailrisk_al.run_burgers import main as run_shared_protocol


DEFAULT_RAW_DIR = "tailrisk_al/data/pdebench_cns_raw"
DEFAULT_DATA = "tailrisk_al/data/cns_medium_seed42.npz"
DEFAULT_OUTPUT = "tailrisk_al/runs/cns_medium_current_seed42"


def main() -> None:
    # Parse only the data-preparation switches, then forward every experiment
    # switch unchanged to the shared, already-tested active-learning runner.
    preparation = argparse.ArgumentParser(add_help=False)
    preparation.add_argument("--prepare", action="store_true")
    preparation.add_argument("--download", action="store_true")
    preparation.add_argument("--raw_dir", default=DEFAULT_RAW_DIR)
    preparation.add_argument("--spatial_stride", type=int, default=8)
    preparation.add_argument("--target_time", type=float, default=0.4)
    preparation.add_argument("--skip_md5", action="store_true")
    prep_args, remaining = preparation.parse_known_args()

    forwarded_data = DEFAULT_DATA
    if "--data" in remaining:
        position = remaining.index("--data")
        if position + 1 >= len(remaining):
            raise ValueError("--data requires a path")
        forwarded_data = remaining[position + 1]
    help_requested = "--help" in remaining or "-h" in remaining
    if prep_args.download:
        download_cns_sources(prep_args.raw_dir)
    if prep_args.prepare or prep_args.download:
        prepare_cns_dataset(
            raw_dir=prep_args.raw_dir,
            output=forwarded_data,
            spatial_stride=prep_args.spatial_stride,
            target_time=prep_args.target_time,
            seed=42,
            # download_cns_sources has already verified every checksum; avoid
            # scanning roughly 60 GB a second time in the same command.
            verify_md5=(not prep_args.skip_md5 and not prep_args.download),
        )
    elif not help_requested and not Path(forwarded_data).exists():
        raise FileNotFoundError(
            f"Prepared CNS dataset not found: {forwarded_data}. "
            "Use --prepare after placing the five official files in --raw_dir, "
            "or add --download to fetch them first."
        )

    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *remaining]
        run_shared_protocol(
            dataset_loader=load_dataset,
            default_data=DEFAULT_DATA,
            default_output_dir=DEFAULT_OUTPUT,
        )
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()
