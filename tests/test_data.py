"""Exercise the shard format and the boundary between source rows."""

import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from tokenizers import Tokenizer

from ssd_moe.data import COLUMNS, DOMAIN_IDS, EOS_ID, PackedSplit, _switch_blocks, prepare_data


@pytest.fixture
def raw(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    shutil.copyfile(Path("data/raw/tokenizer.json"), source / "tokenizer.json")
    for domain, column in COLUMNS.items():
        docs = [f"{domain} document number {row}." for row in range(192)]
        pq.write_table(pa.table({column: docs}), source / f"{domain}.parquet", row_group_size=23)
    return source


def test_deterministic_documents_and_views(raw, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        manifest = prepare_data(raw, root, smoke=True, tokens_per_domain=71, val_tokens=454)
    for f in first.iterdir():
        assert f.read_bytes() == (second / f.name).read_bytes()
    data = PackedSplit(first, "train")
    mixed = PackedSplit(first, "val_mixed_switch")
    tokenizer = Tokenizer.from_file(str(raw / "tokenizer.json"))
    for domain, domain_id in DOMAIN_IDS.items():
        parts = {
            "train": data.tokens[data.domains == domain_id],
            "val_mixed_switch": mixed.tokens[mixed.domains == domain_id],
            f"val_{domain}": PackedSplit(first, f"val_{domain}").tokens,
        }
        for split, tokens in parts.items():
            start, stop = manifest["rows"][domain][split]
            rows = range(start, stop)
            expected = []
            for row in rows if split == "train" else reversed(rows):
                text = f"{domain} document number {row}."
                expected.extend(tokenizer.encode(text, add_special_tokens=False).ids)
                expected.append(EOS_ID)
            assert tokens.tolist() == expected[:len(tokens) - 1] + [EOS_ID]
    x, y, d = data.batch(2, 7, 30)
    assert (x.dtype, y.dtype, d.dtype) == (torch.uint16, torch.uint16, torch.uint8)
    assert x.shape == y.shape == d.shape == (7, 30)
    assert x.data_ptr() == data.tokens.ctypes.data + 4
    assert y.data_ptr() == x.data_ptr() + 2
    assert d.data_ptr() == data.domains.ctypes.data + 2
    for args in [(-1, 1, 1), (3, 7, 30), (2, 0, 30)]:
        with pytest.raises(ValueError):
            data.batch(*args)


def test_train_cannot_consume_validation_rows(raw, tmp_path):
    root = tmp_path / "packed"
    tokenizer = Tokenizer.from_file(str(raw / "tokenizer.json"))
    sizes = []
    for name in DOMAIN_IDS:
        docs = [f"{name} document number {row}." for row in range(192)]
        sizes.append(sum(len(t.ids) + 1 for t in tokenizer.encode_batch(docs, add_special_tokens=False)))
    # The shortest file provides this budget only if training consumes validation rows.
    with pytest.raises(ValueError, match="disjoint rows"):
        prepare_data(raw, root, smoke=True, tokens_per_domain=min(sizes), val_tokens=384)
    assert not (root / "manifest.json").exists()


@pytest.mark.parametrize("count", [384, 768, 769, 1024, 500_000])
def test_complete_switch_blocks(count):
    blocks = list(_switch_blocks(count, seed=123))
    assert [domain for domain, _ in blocks] == ["prose", "code", "math"] * (len(blocks) // 3)
    assert sum(size for _, size in blocks) == count
    assert all(128 <= size <= 256 for _, size in blocks)
