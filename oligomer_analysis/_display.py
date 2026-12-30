# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Text the package prints, made safe for any console encoding."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def printable(value: Any) -> str:
    """``str(value)`` with every non-ASCII character as a backslash escape.

    A console or a redirected file on Windows often encodes with cp1252,
    which has no Greek letters; printing a file name such as ``\u03b1_syn.npz``
    would otherwise raise ``UnicodeEncodeError`` after the work was done.
    """
    s = str(value)
    return s if s.isascii() else s.encode("ascii", "backslashreplace").decode("ascii")


def cache_file_path(out_npz: Any) -> Path:
    """The file ``numpy.savez_compressed`` writes for ``out_npz``.

    NumPy appends ``.npz`` when the name does not already end with it.
    """
    s = str(Path(out_npz))
    return Path(s if s.endswith(".npz") else s + ".npz")


def contact_stats_path(out_npz: Any) -> Path:
    """The per-frame contact statistics file written beside a cache."""
    out = Path(out_npz)
    return out.with_name(out.stem + "_contact_stats.csv")
