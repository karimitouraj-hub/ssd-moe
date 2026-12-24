"""Download deepseek-ai/DeepSeek-V2-Lite (15.7B, 31.41 GB BF16) directly into
models/DeepSeek-V2-Lite using 4 parallel HTTPS streams with Content-Length
verification and zero duplicate ~/.cache/huggingface blob overhead.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter
import urllib.request


REPO = "deepseek-ai/DeepSeek-V2-Lite"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/main"
OUT_DIR = Path(r"C:\Users\karim\ssd_moe\models\DeepSeek-V2-Lite")
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "modeling_deepseek.py",
    "configuration_deepseek.py",
    "model.safetensors.index.json",
    "model-00001-of-000004.safetensors",
    "model-00002-of-000004.safetensors",
    "model-00003-of-000004.safetensors",
    "model-00004-of-000004.safetensors",
]


def download_one(fname: str) -> tuple[str, int, float]:
    t0 = perf_counter()
    dest = OUT_DIR / fname
    url = f"{BASE_URL}/{fname}"
    req = urllib.request.Request(url, headers={"User-Agent": "ssd_moe/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        expected = int(resp.headers.get("Content-Length", "0"))
        if dest.exists() and expected > 0 and dest.stat().st_size == expected:
            return fname, expected, 0.0
        tmp = dest.with_suffix(dest.suffix + ".part")
        written = 0
        with tmp.open("wb") as fh:
            while True:
                chunk = resp.read(16 * 1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                written += len(chunk)
        if expected > 0 and written != expected:
            raise RuntimeError(f"Size mismatch for {fname}: got {written}, expected {expected}")
        tmp.replace(dest)
    return fname, dest.stat().st_size, perf_counter() - t0


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    print(f"Downloading {REPO} -> {OUT_DIR} (4 parallel streams, zero duplicate cache)...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(download_one, f): f for f in FILES}
        for fut in as_completed(futs):
            fname, size, secs = fut.result()
            print(f"  [OK] {fname} ({size / 1e6:,.1f} MB in {secs:.1f}s)", flush=True)

    idx = json.loads((OUT_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = sorted(set(idx["weight_map"].values()))
    total_actual = sum((OUT_DIR / s).stat().st_size for s in shards)
    print(
        f"Verified shards: {len(shards)} files, {total_actual:,} bytes "
        f"(index total_size={idx['metadata']['total_size']:,}) in {perf_counter() - t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
