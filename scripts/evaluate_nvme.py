"""Repeat a physical decode benchmark from an exported store."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ssd_moe.data import PACKED_DIR, SMOKE_DIR
from ssd_moe.train import benchmark_store


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"])
    parser.add_argument("--decode-tokens", type=int)
    parser.add_argument("--decode-contexts", type=int)
    parser.add_argument("--prefetch-min-prob", type=float, default=0.06)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cfg = json.loads((args.store / "manifest.json").read_text(encoding="utf-8"))["config"]
    smoke = cfg["d_model"] == 64
    data = args.data_dir or (SMOKE_DIR if smoke else PACKED_DIR)
    tokens = args.decode_tokens if args.decode_tokens is not None else (6 if smoke else 512)
    contexts = args.decode_contexts if args.decode_contexts is not None else (1 if smoke else 8)
    if contexts < 1:
        parser.error("Specify at least one decode context.")
    if not 2 <= tokens <= cfg["max_seq_len"]:
        parser.error("Specify a decode length from 2 to the model context limit.")
    device = torch.device(args.device or ("cpu" if smoke else "cuda"))
    min_prob = 0.0 if smoke else args.prefetch_min_prob
    rows = benchmark_store(args.store, data, device, tokens, contexts, prefetch_min_prob=min_prob)
    text = json.dumps(dict(config=cfg, splits=rows), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
