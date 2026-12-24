"""Train and evaluate all four arms. The default runs a small smoke test."""

import argparse
import os
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import torch

from ssd_moe.train import run_ablation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["micro_smoke", "full_ablation"], default="micro_smoke")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--run-dir", type=Path, default=Path("runs"))
    parser.add_argument("--device", choices=["cuda", "cpu"],
                        help="Use CPU for smoke and CUDA for the full run by default.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=250, help="Set the checkpoint interval in steps.")
    parser.add_argument("--decode-tokens", type=int, help="Set the physical decode length per context.")
    parser.add_argument("--decode-contexts", type=int, help="Set the number of contexts per split.")
    parser.add_argument("--random-phase", action="store_true", help="Vary the working-set window offset.")
    parser.add_argument("--only-arm", choices=["baseline_moe", "naive_sticky_moe", "workingset_tiered_moe", "ssd_native_full"],
                        help="Retrain and re-evaluate a single arm against an existing report.")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    stopping = False

    def interrupt(*_):
        nonlocal stopping
        if stopping:
            raise KeyboardInterrupt
        stopping = True
        print("Stop requested. Training will save the current step.", flush=True)

    previous = signal.signal(signal.SIGINT, interrupt)
    try:
        report = run_ablation(**vars(args), stop_requested=lambda: stopping)
    except KeyboardInterrupt:
        print("Run interrupted. Use --resume to load the last complete checkpoint.")
        return 130
    finally:
        signal.signal(signal.SIGINT, previous)
    print(f"Completed {args.preset} in {report['metadata']['elapsed_seconds']:.2f} s.")
    print(args.run_dir / "ablation_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
