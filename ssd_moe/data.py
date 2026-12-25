"""Pack disjoint source rows and expose contiguous token batches."""

import hashlib
import json
from collections import Counter
from contextlib import ExitStack, closing
from itertools import cycle
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

PACKED_DIR = Path("data/packed")
SMOKE_DIR = PACKED_DIR / "smoke"
DOMAIN_IDS = {"prose": 0, "math": 1, "code": 2}
COLUMNS = {"prose": "text", "math": "text", "code": "code"}
VAL_SPLITS = ("val_prose", "val_math", "val_code", "val_mixed_switch")
EOS_ID = 50279
VOCAB_SIZE = 50280


def _switch_blocks(total, seed):
    """Reserve space for all remaining blocks, including the final math block."""
    if total < 384:
        raise ValueError("Use at least 384 validation tokens for three 128-token blocks.")
    rng = Random(seed)
    cycles = max((total + 767) // 768, round(total / 576))
    order = cycle(("prose", "code", "math"))
    for remaining in reversed(range(3 * cycles)):
        low = max(128, total - 256 * remaining)
        high = min(256, total - 128 * remaining)
        length = rng.randint(low, high)
        yield next(order), length
        total -= length


def _documents(source, name, tokenizer, batch_size, *, train_stop=None, eos_id=EOS_ID):
    """Read the tail backward by document. Keep token order within each document."""
    tail = train_stop is None
    row = source.metadata.num_rows if tail else -1
    groups = range(source.num_row_groups)
    for group in reversed(groups) if tail else groups:
        batches = source.iter_batches(
            row_groups=[group], columns=[COLUMNS[name]], batch_size=batch_size, use_threads=False
        )
        # Arrow reads a row group forward. Retain at most one group for reverse traversal.
        for batch in reversed(list(batches)) if tail else batches:
            texts = batch.column(0).to_pylist()
            if tail:
                texts.reverse()
            else:
                texts = texts[:train_stop - row - 1]
                if not texts:
                    return
            encoded = tokenizer.encode_batch_fast([t or "" for t in texts], add_special_tokens=False)
            for doc in encoded:
                row += -1 if tail else 1
                ids = doc.ids
                if ids:
                    ids.append(eos_id)
                    yield row, ids


def _document(stream, name, remaining, *, eos_id=EOS_ID, dtype="<u2"):
    try:
        row, ids = next(stream)
    except StopIteration:
        raise ValueError(f"Insufficient disjoint rows in {name}.parquet for the token budget.") from None
    if len(ids) > remaining:
        ids = ids[:remaining]
        ids[-1] = eos_id
    return row, np.asarray(ids, dtype=dtype)


def _take_tail(stream, name, count, *, eos_id=EOS_ID, dtype="<u2"):
    tokens = np.empty(count, dtype=dtype)
    pos = 0
    while pos < count:
        first_row, document = _document(stream, name, count - pos, eos_id=eos_id, dtype=dtype)
        tokens[pos:pos + len(document)] = document
        pos += len(document)
    return tokens, first_row


def _write_train(root, streams, rows, budget, *, eos_id=EOS_ID, dtype="<u2"):
    # Choose the least represented domain after each document. Break ties by domain ID.
    written = {name: 0 for name in DOMAIN_IDS}
    with (
        (root / "train.tokens.bin").open("wb") as tokens,
        (root / "train.domains.bin").open("wb") as domains,
    ):
        while min(written.values()) < budget:
            name = min(written, key=written.get)
            row, doc = _document(streams[name], name, budget - written[name], eos_id=eos_id, dtype=dtype)
            tokens.write(doc.tobytes())
            domains.write(bytes([DOMAIN_IDS[name]]) * len(doc))
            written[name] += len(doc)
            rows[name]["train"] = [0, row + 1]


def _pack(raw, root, tokenizer, blocks, manifest, *, eos_id=EOS_ID, dtype="<u2"):
    totals = Counter()
    for name, size in blocks:
        totals[name] += size
    mixed, streams = {}, {}
    rows = manifest["rows"]
    batch_size = 4 if manifest["smoke"] else 64
    with ExitStack() as stack:
        for name, domain_id in DOMAIN_IDS.items():
            source = stack.enter_context(pq.ParquetFile(raw / f"{name}.parquet"))
            tail = _documents(source, name, tokenizer, batch_size, eos_id=eos_id)
            with closing(tail):
                val, val_start = _take_tail(tail, name, manifest["val_tokens"], eos_id=eos_id, dtype=dtype)
                mixed[name], mixed_start = _take_tail(tail, name, totals[name], eos_id=eos_id, dtype=dtype)
            split = f"val_{name}"
            rows[name] = {
                split: [val_start, source.metadata.num_rows],
                "val_mixed_switch": [mixed_start, val_start],
            }
            val.tofile(root / f"{split}.tokens.bin")
            (root / f"{split}.domains.bin").write_bytes(bytes([domain_id]) * len(val))
            train = _documents(source, name, tokenizer, batch_size, train_stop=mixed_start, eos_id=eos_id)
            streams[name] = stack.enter_context(closing(train))
        _write_train(root, streams, rows, manifest["tokens_per_domain"], eos_id=eos_id, dtype=dtype)

    with (
        (root / "val_mixed_switch.tokens.bin").open("wb") as tokens,
        (root / "val_mixed_switch.domains.bin").open("wb") as domains,
    ):
        for name, size in blocks:
            tokens.write(mixed[name][:size].tobytes())
            domains.write(bytes([DOMAIN_IDS[name]]) * size)
            mixed[name] = mixed[name][size:]


def shard_digests(root):
    """Identify all packed inputs for checkpoint and comparison checks."""
    digests = {}
    for split in ("train", *VAL_SPLITS):
        for kind in ("tokens", "domains"):
            path = Path(root) / f"{split}.{kind}.bin"
            with path.open("rb") as handle:
                digests[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return digests


def prepare_data(
    raw_dir=Path("data/raw"), out_dir=None, *, smoke=False, tokens_per_domain=None,
    val_tokens=None, seed=42,
):
    """Pack the staged corpus. The manifest gives half-open source row ranges."""
    raw = Path(raw_dir)
    out = Path(out_dir) if out_dir is not None else (SMOKE_DIR if smoke else PACKED_DIR)
    if tokens_per_domain is None:
        tokens_per_domain = 4096 if smoke else 10_000_000
    if val_tokens is None:
        val_tokens = 1024 if smoke else 500_000
    if tokens_per_domain < 1:
        raise ValueError("Use a positive training token count.")
    blocks = list(_switch_blocks(val_tokens, seed))
    tokenizer = Tokenizer.from_file(str(raw / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    if tokenizer.get_vocab_size() != VOCAB_SIZE or tokenizer.id_to_token(EOS_ID) != "<|endoftext|>":
        raise ValueError("The tokenizer does not match the staged OLMoE vocabulary.")
    manifest = {
        "smoke": smoke, "seed": seed, "tokens_per_domain": tokens_per_domain,
        "val_tokens": val_tokens, "domain_ids": DOMAIN_IDS, "eos_id": EOS_ID,
        "splits": {"train": 3 * tokens_per_domain, **dict.fromkeys(VAL_SPLITS, val_tokens)},
        "rows": {},
    }
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as stage:
        root = Path(stage)
        _pack(raw, root, tokenizer, blocks, manifest)
        manifest["sha256"] = shard_digests(root)
        metadata = root / "manifest.json"
        metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Publish the manifest last. Do not advertise an interrupted replacement.
        (out / metadata.name).unlink(missing_ok=True)
        for path in root.glob("*.bin"):
            path.replace(out / path.name)
        metadata.replace(out / metadata.name)
    return manifest


def prepare_custom_data(
    raw_dir, tokenizer_path, out_dir, *, eos_id: int, tokens_per_domain: int = 1_000_000,
    val_tokens: int = 100_000, seed: int = 42,
):
    """Pack disjoint uint32 shards for models whose vocabulary exceeds 65,535 (e.g. DeepSeek-V2-Lite)."""
    raw, out = Path(raw_dir), Path(out_dir)
    blocks = list(_switch_blocks(val_tokens, seed))
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    use_u32 = tokenizer.get_vocab_size() > 65535 or eos_id > 65535
    dtype = "<u4" if use_u32 else "<u2"
    manifest = {
        "smoke": False,
        "seed": seed,
        "token_dtype": "uint32" if use_u32 else "uint16",
        "vocab_size": tokenizer.get_vocab_size(),
        "tokens_per_domain": tokens_per_domain,
        "val_tokens": val_tokens,
        "domain_ids": DOMAIN_IDS,
        "eos_id": eos_id,
        "splits": {"train": 3 * tokens_per_domain, **dict.fromkeys(VAL_SPLITS, val_tokens)},
        "rows": {},
    }
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as stage:
        root = Path(stage)
        _pack(raw, root, tokenizer, blocks, manifest, eos_id=eos_id, dtype=dtype)
        manifest["sha256"] = shard_digests(root)
        metadata = root / "manifest.json"
        metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (out / metadata.name).unlink(missing_ok=True)
        for path in root.glob("*.bin"):
            path.replace(out / path.name)
        metadata.replace(out / metadata.name)
    return manifest


class PackedSplit:
    """Map one split. The operating system keeps modified pages private to this process."""

    def __init__(self, root, split):
        root = Path(root)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        count = manifest["splits"][split]
        is_u32 = manifest.get("token_dtype") == "uint32"
        itemsize = 4 if is_u32 else 2
        dt = "<u4" if is_u32 else "<u2"
        tokens = root / f"{split}.tokens.bin"
        domains = root / f"{split}.domains.bin"
        if tokens.stat().st_size != itemsize * count or domains.stat().st_size != count:
            raise ValueError(f"File sizes for {split} do not match the manifest.")
        self.tokens = np.memmap(tokens, mode="c", dtype=dt)
        self.domains = np.memmap(domains, mode="c", dtype=np.uint8)

    def __len__(self):
        return len(self.tokens)

    def batch(self, start: int, batch_size: int, seq_len: int):
        """Return input, next-token, and input-domain views. Treat these views as read-only."""
        end = start + batch_size * seq_len
        if start < 0 or batch_size < 1 or seq_len < 1 or end >= len(self):
            raise ValueError("The batch requires positive dimensions and one extra target token.")
        raw_slice = self.tokens[start:end + 1]
        if raw_slice.dtype == np.uint32:
            raw_slice = raw_slice.astype(np.int64)
        tokens = torch.from_numpy(raw_slice)
        domains = torch.from_numpy(self.domains[start:end])
        shape = (batch_size, seq_len)
        return tokens[:-1].view(shape), tokens[1:].view(shape), domains.view(shape)
