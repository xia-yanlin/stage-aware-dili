"""Resolve an external project snapshot for analyses requiring original records."""
import argparse
import os
import sys
from pathlib import Path


def raw_data_dir(required=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--raw-data-dir", type=Path)
    args, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    if args.raw_data_dir is not None:
        os.environ["DILI_RAW_DATA_DIR"] = str(args.raw_data_dir.resolve())
    value = os.environ.get("DILI_RAW_DATA_DIR")
    if not value:
        raise SystemExit("Supply --raw-data-dir PATH or DILI_RAW_DATA_DIR pointing to the external project snapshot.")
    root = Path(value).resolve()
    if not root.is_dir() or (required and not (root / required).exists()):
        raise SystemExit(f"Missing external analysis input: {root / (required or '')}")
    return root
