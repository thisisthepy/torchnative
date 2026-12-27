"""The memory of this process, as the tests that bound it read it."""

import ctypes
import os
import sys


def charged():
    """Bytes of memory that are this process's own: not the pages of a file it has mapped."""
    if sys.platform == "darwin":
        class Usage(ctypes.Structure):
            # rusage_info_v0: a uuid, seven counters, ri_phys_footprint, two times.
            _fields_ = [("uuid", ctypes.c_uint8 * 16), ("counters", ctypes.c_uint64 * 7),
                        ("footprint", ctypes.c_uint64), ("times", ctypes.c_uint64 * 2)]
        usage = Usage()
        assert ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 0, ctypes.byref(usage)) == 0
        return usage.footprint
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) * 1024 for line in f if line.startswith("RssAnon"))
