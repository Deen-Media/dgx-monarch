"""Queued reads through the Linux kernel's own asynchronous I/O, without a library.

One thread hands the drive many reads at once and collects them as they finish.
This interface copies every result through a system call. io_uring shares rings
with the kernel instead, and those need memory barriers that Python cannot
give on ARM.
"""
from __future__ import annotations

import ctypes
import errno
import os
import platform

# io_setup, io_destroy, io_submit, io_getevents
_CALLS = {"aarch64": (0, 1, 2, 4), "x86_64": (206, 207, 209, 208)}
_READ = 0  # IOCB_CMD_PREAD


class _Request(ctypes.Structure):
    _fields_ = [
        ("tag", ctypes.c_uint64), ("key", ctypes.c_uint32), ("flags", ctypes.c_uint32),
        ("opcode", ctypes.c_uint16), ("priority", ctypes.c_int16), ("fd", ctypes.c_uint32),
        ("address", ctypes.c_uint64), ("nbytes", ctypes.c_uint64), ("offset", ctypes.c_int64),
        ("reserved", ctypes.c_uint64), ("more_flags", ctypes.c_uint32), ("event_fd", ctypes.c_uint32),
    ]


class _Done(ctypes.Structure):
    _fields_ = [("tag", ctypes.c_uint64), ("request", ctypes.c_uint64),
                ("result", ctypes.c_int64), ("result2", ctypes.c_int64)]


class ReadQueue:
    """Up to ``depth`` reads in flight. For one thread at a time."""

    def __init__(self, depth: int) -> None:
        if depth < 1:
            raise ValueError("a queue needs a depth of at least 1")
        calls = _CALLS.get(platform.machine())
        if calls is None:
            raise OSError(errno.ENOSYS, f"queued reads are not set up for {platform.machine()}")
        self._setup, self._destroy, self._submit, self._collect = calls
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._libc.syscall.restype = ctypes.c_long
        self.depth = depth
        self._requests = (_Request * depth)()
        self._done = (_Done * depth)()
        self._idle = list(range(depth))
        self._context = ctypes.c_ulong(0)
        self._call(self._setup, ctypes.c_long(depth), ctypes.byref(self._context))

    @property
    def in_flight(self) -> int:
        """How many reads the kernel still holds."""
        return self.depth - len(self._idle)

    @property
    def full(self) -> bool:
        """Whether another read has to wait for one to finish."""
        return not self._idle

    def submit(self, fd: int, offset: int, address: int, nbytes: int) -> int | None:
        """Queue one read and return its tag, or None if the kernel cannot take more right now."""
        tag = self._idle[-1]
        request = self._requests[tag]
        ctypes.memset(ctypes.byref(request), 0, ctypes.sizeof(request))
        request.tag, request.opcode, request.fd = tag, _READ, fd
        request.address, request.nbytes, request.offset = address, nbytes, offset
        pointer = ctypes.pointer(request)
        try:
            taken = self._call(self._submit, self._context, ctypes.c_long(1), ctypes.byref(pointer))
        except OSError as error:
            if error.errno == errno.EAGAIN and self.in_flight:
                return None
            raise
        if taken != 1:
            return None
        self._idle.pop()
        return tag

    def collect(self) -> list[tuple[int, int]]:
        """Wait for at least one read; return (tag, bytes read or negative error number) for each finished one."""
        if not self.in_flight:
            return []
        count = self._call(self._collect, self._context, ctypes.c_long(1), ctypes.c_long(self.depth),
                           ctypes.byref(self._done), None)
        finished = [(int(self._done[i].tag), int(self._done[i].result)) for i in range(count)]
        self._idle.extend(tag for tag, _ in finished)
        return finished

    def close(self) -> None:
        """Wait for every read in flight and give the queue back."""
        if self._context.value:
            self._call(self._destroy, self._context)
            self._context = ctypes.c_ulong(0)
            self._idle = list(range(self.depth))

    def _call(self, number: int, *arguments: object) -> int:
        while True:
            result = self._libc.syscall(ctypes.c_long(number), *arguments)
            if result >= 0:
                return int(result)
            code = ctypes.get_errno()
            if code != errno.EINTR:
                raise OSError(code, os.strerror(code))
