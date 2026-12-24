"""Pack local Parquet files into token and domain shards."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("RAYON_NUM_THREADS", "4")

from ssd_moe.data import PACKED_DIR, SMOKE_DIR, prepare_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, help="Use this directory for all five splits.")
    parser.add_argument("--smoke", action="store_true", help="Use small splits in data/packed/smoke.")
    parser.add_argument("--tokens-per-domain", type=int, help="Pack 10,000,000 training tokens per domain by default.")
    parser.add_argument("--val-tokens", type=int, help="Pack 500,000 tokens per validation split by default.")
    parser.add_argument("--seed", type=int, default=42, help="Set the seed for the domain switch positions.")
    args = parser.parse_args()
    out = args.out_dir or (SMOKE_DIR if args.smoke else PACKED_DIR)
    manifest = prepare_data(
        args.raw_dir, out, smoke=args.smoke, tokens_per_domain=args.tokens_per_domain,
        val_tokens=args.val_tokens, seed=args.seed,
    )
    print(json.dumps({"output": str(out), "splits": manifest["splits"]}, indent=2))


if __name__ == "__main__":
    main()
