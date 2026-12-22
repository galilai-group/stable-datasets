"""Helpers the byte sources share."""

from __future__ import annotations

import os
import weakref


MiB = 1 << 20


def fmt_bytes(n: int) -> str:
    for unit, size in (("TiB", 1 << 40), ("GiB", 1 << 30), ("MiB", MiB), ("KiB", 1 << 10)):
        if n >= size:
            return f"{n / size:g} {unit}"
    return f"{n} B"


def forget_runtime_after_fork(instances: weakref.WeakSet) -> None:
    """Have every live source in ``instances`` drop its runtime (threads, event loops, open files) in a forked child:
    ``_forget_runtime()`` is called on each."""
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=lambda: [src._forget_runtime() for src in list(instances)])
