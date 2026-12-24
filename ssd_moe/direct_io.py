"""Sector-aligned expert storage. Each request uses one unbuffered transfer."""

import ctypes
import mmap
import os
import threading
from types import TracebackType
from typing import Self


ALIGNMENT = 4096


def _validate_span(offset: int, length: int) -> None:
    if offset < 0 or length <= 0 or offset % ALIGNMENT or length % ALIGNMENT:
        raise ValueError("Use a nonnegative offset and a positive length in multiples of 4096 bytes.")
    if length > 0xFFFFFFFF or offset + length > (1 << 63) - 1:
        raise ValueError("The span exceeds the file or transfer size limit.")


if os.name == "nt":
    from ctypes import wintypes as win

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    FILE_FLAG_NO_BUFFERING = 0x20000000
    FILE_FLAG_OVERLAPPED = 0x40000000
    _BACKEND = "FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED"
    _ERROR_IO_PENDING = 997
    _GENERIC_READ, _GENERIC_WRITE = 0x80000000, 0x40000000
    _CREATE_ALWAYS, _OPEN_EXISTING, _FILE_SHARE_READ = 2, 3, 1

    class _Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", win.DWORD),
            ("OffsetHigh", win.DWORD),
            ("hEvent", win.HANDLE),
        ]

    _create_file = _kernel32.CreateFileW
    _create_file.argtypes = [
        win.LPCWSTR, win.DWORD, win.DWORD, win.LPVOID, win.DWORD, win.DWORD, win.HANDLE,
    ]
    _create_file.restype = win.HANDLE
    _create_event = _kernel32.CreateEventW
    _create_event.argtypes = [win.LPVOID, win.BOOL, win.BOOL, win.LPCWSTR]
    _create_event.restype = win.HANDLE
    _close_handle = _kernel32.CloseHandle
    _close_handle.argtypes = [win.HANDLE]
    _close_handle.restype = win.BOOL
    _read_file, _write_file = _kernel32.ReadFile, _kernel32.WriteFile
    for _operation in (_read_file, _write_file):
        _operation.argtypes = [
            win.HANDLE, win.LPVOID, win.DWORD, win.LPDWORD, ctypes.POINTER(_Overlapped),
        ]
        _operation.restype = win.BOOL
    _get_result = _kernel32.GetOverlappedResult
    _get_result.argtypes = [win.HANDLE, ctypes.POINTER(_Overlapped), win.LPDWORD, win.BOOL]
    _get_result.restype = win.BOOL

    def _open(path: str | os.PathLike, write: bool) -> int:
        handle = _create_file(
            os.fspath(path),
            _GENERIC_WRITE if write else _GENERIC_READ,
            0 if write else _FILE_SHARE_READ,
            None,
            _CREATE_ALWAYS if write else _OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
            None,
        )
        if handle == win.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        return handle

    def _close(handle: int) -> None:
        if not _close_handle(handle):
            raise ctypes.WinError(ctypes.get_last_error())

    def _transfer_ptr(handle: int, offset: int, address: int, length: int, write: bool, on_issue=None) -> int:
        operation = _write_file if write else _read_file
        count = win.DWORD()
        request = _Overlapped(Offset=offset & 0xFFFFFFFF, OffsetHigh=offset >> 32)
        request.hEvent = _create_event(None, True, False, None)
        if not request.hEvent:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if on_issue is not None:
                on_issue()
            if not operation(handle, address, length, None, ctypes.byref(request)):
                error = ctypes.get_last_error()
                if error != _ERROR_IO_PENDING:
                    raise ctypes.WinError(error)
            if not _get_result(handle, ctypes.byref(request), ctypes.byref(count), True):
                raise ctypes.WinError(ctypes.get_last_error())
            return count.value
        except (KeyboardInterrupt, SystemExit):
            _get_result(handle, ctypes.byref(request), ctypes.byref(count), True)
            raise
        finally:
            _close(request.hEvent)

    def _transfer(handle: int, offset: int, buf: mmap.mmap, write: bool, on_issue=None) -> int:
        address = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        return _transfer_ptr(handle, offset, address, len(buf), write, on_issue)

else:
    _BACKEND = "O_DIRECT"

    def _open(path: str | os.PathLike, write: bool) -> int:
        if not hasattr(os, "O_DIRECT"):
            raise OSError("This platform does not support O_DIRECT.")
        access = os.O_WRONLY | os.O_CREAT | os.O_TRUNC if write else os.O_RDONLY
        return os.open(path, access | os.O_DIRECT, 0o600)

    _close = os.close

    def _transfer(handle: int, offset: int, buf: mmap.mmap, write: bool, on_issue=None) -> int:
        operation = os.pwritev if write else os.preadv
        if on_issue is not None:
            on_issue()
        return operation(handle, [buf], offset)


class _DirectFile:
    backend = _BACKEND
    _write = False

    def __init__(self, path: str | os.PathLike):
        self._condition = threading.Condition()
        self._active = 0
        self._handle = _open(path, self._write)

    @property
    def closed(self) -> bool:
        return self._handle is None

    def close(self) -> None:
        with self._condition:
            if self.closed:
                return
            handle, self._handle = self._handle, None
            self._condition.wait_for(lambda: self._active == 0)
            _close(handle)

    def __enter__(self) -> Self:
        if self.closed:
            raise ValueError("The expert store is closed.")
        return self

    def __exit__(self, exc_type, exc_value, traceback: TracebackType | None) -> None:
        self.close()

    def _submit(self, offset: int, buf: mmap.mmap, on_issue=None) -> None:
        if ctypes.addressof(ctypes.c_char.from_buffer(buf)) % ALIGNMENT:
            raise OSError("The operating system did not allocate a 4096-byte aligned buffer.")
        # Block close() during I/O. Do not serialize independent span requests.
        with self._condition:
            if self.closed:
                raise ValueError("The expert store is closed.")
            handle = self._handle
            self._active += 1
        try:
            count = _transfer(handle, offset, buf, self._write, on_issue)
            if count != len(buf):
                raise OSError(f"Short direct transfer at {offset}. Got {count} of {len(buf)} bytes.")
        finally:
            with self._condition:
                self._active -= 1
                if self._active == 0:
                    self._condition.notify_all()


class DirectReader(_DirectFile):
    def read(self, offset: int, length: int, *, on_issue=None) -> mmap.mmap:
        """Read one span. The caller must close the returned anonymous mapping."""
        _validate_span(offset, length)
        buf = mmap.mmap(-1, length)
        try:
            self._submit(offset, buf, on_issue)
            return buf
        except BaseException:
            buf.close()
            raise

    def read_into_ptr(self, offset: int, length: int, address: int, *, on_issue=None) -> None:
        """Zero-copy unbuffered DMA directly into a caller-owned 4096-byte aligned buffer."""
        _validate_span(offset, length)
        if address % ALIGNMENT:
            raise ValueError("Target buffer address must be 4096-byte aligned.")
        if os.name == "nt":
            with self._condition:
                if self.closed:
                    raise ValueError("The expert store is closed.")
                handle = self._handle
                self._active += 1
            try:
                count = _transfer_ptr(handle, offset, address, length, False, on_issue)
                if count != length:
                    raise OSError(f"Short direct transfer at {offset}. Got {count} of {length} bytes.")
            finally:
                with self._condition:
                    self._active -= 1
                    if self._active == 0:
                        self._condition.notify_all()
        else:
            with self.read(offset, length, on_issue=on_issue) as tmp:
                dst = (ctypes.c_char * length).from_address(address)
                ctypes.memmove(dst, ctypes.addressof(ctypes.c_char.from_buffer(tmp)), length)


class DirectWriter(_DirectFile):
    """Create or truncate an expert store."""

    _write = True

    def write(self, offset: int, data: bytes | bytearray | memoryview) -> None:
        with memoryview(data).cast("B") as view:
            _validate_span(offset, view.nbytes)
            with mmap.mmap(-1, view.nbytes) as buf:
                buf[:] = view
                self._submit(offset, buf)
