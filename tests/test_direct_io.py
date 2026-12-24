"""Exercise the operating system's direct I/O on a local expert store."""

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from ssd_moe import direct_io
from ssd_moe.direct_io import ALIGNMENT, DirectReader, DirectWriter


def test_shared_handle_and_coalesced_span(tmp_path, monkeypatch):
    path = tmp_path / "test.nvme_experts"
    records = [bytes([i]) * (192 * ALIGNMENT) for i in range(1, 5)]
    size = len(records[0])
    flags = []
    if os.name == "nt":
        create = direct_io._create_file

        def capture_open(*args):
            flags.append(args[5])
            return create(*args)

        monkeypatch.setattr(direct_io, "_create_file", capture_open)
    with DirectWriter(path) as writer:
        for index in reversed(range(len(records))):
            writer.write(index * size, memoryview(records[index]))
    assert writer.closed
    assert path.stat().st_size == 4 * size
    with DirectReader(path) as reader:
        lengths = []
        if os.name == "nt":
            assert flags == [0x60000000, 0x60000000]
            read_file = direct_io._read_file

            def capture_read(*args):
                lengths.append(args[2])
                return read_file(*args)

            monkeypatch.setattr(direct_io, "_read_file", capture_read)
        else:
            import fcntl

            assert fcntl.fcntl(reader._handle, fcntl.F_GETFL) & os.O_DIRECT
            preadv = os.preadv

            def capture_readv(fd, buffers, offset):
                lengths.append(sum(map(len, buffers)))
                return preadv(fd, buffers, offset)

            monkeypatch.setattr(os, "preadv", capture_readv)
        with reader.read(0, 4 * size) as span:
            assert ctypes.addressof(ctypes.c_char.from_buffer(span)) % ALIGNMENT == 0
            assert span[:] == b"".join(records)
        assert lengths == [4 * size]

        def check(index):
            with reader.read(index * size, size) as buf:
                assert buf[:] == records[index]

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(check, [1, 3, 0, 2] * 2))
        with pytest.raises(OSError):
            reader.read(3 * size, 2 * size)
        with pytest.raises(OSError):
            reader.read(4 * size, size)
    assert reader.closed
    reader.close()
    with pytest.raises(ValueError, match="closed"):
        reader.read(0, size)
    # Windows rejects this operation if a file handle remains open.
    path.unlink()


def test_span_validation_and_missing_store(tmp_path):
    path = tmp_path / "missing.nvme_experts"
    with pytest.raises(OSError):
        DirectReader(path)
    with DirectWriter(path) as writer:
        with pytest.raises(ValueError):
            writer.write(0, b"short")
        with pytest.raises(ValueError):
            writer.write(1, bytes(ALIGNMENT))
        writer.write(0, bytes(ALIGNMENT))
    with DirectReader(path) as reader:
        for offset, length in ((-4096, 4096), (1, 4096), (0, 0), (0, 4097), (0, 2**32)):
            with pytest.raises(ValueError):
                reader.read(offset, length)
