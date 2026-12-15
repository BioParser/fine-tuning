"""Shared filesystem utilities: atomic file writes and safe output-path containment (stdlib only)."""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
from pathlib import Path

_SAFE_CHILD_NAME = re.compile(r"^[^/\\\x00]+$")


def truncate_utf8(text: str, max_bytes: int) -> str:
    """Truncate ``text`` so its UTF-8 encoding is at most ``max_bytes`` bytes without splitting codepoints."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically via a same-directory temporary file and ``os.replace``.

    Readers (including parallel GPU workers sharing a cache directory) observe either the complete
    file or no file, never a partial write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_prefix = f".{truncate_utf8(path.name, 120)}."
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=tmp_prefix,
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(text)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def safe_child_path(base_dir: Path, name: str, suffix: str = "") -> Path:
    """Validate an identifier ``name`` and verify ``base_dir / (name + suffix)`` stays inside ``base_dir``."""
    if (
        not name
        or name in (".", "..")
        or ".." in name
        or not _SAFE_CHILD_NAME.fullmatch(name)
        or Path(name).name != name
    ):
        raise ValueError(f"unsafe article identifier: {name!r}")
    root = base_dir.resolve()
    target = (root / f"{name}{suffix}").resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f"path escapes output directory: {target}")
    return target


def restrict_dir_permissions(folder: Path) -> None:
    """Restrict confidential model/metadata directory tree permissions to owner-only (0o700 / 0o600)."""
    if folder.is_symlink() or not folder.is_dir():
        return
    try:
        os.chmod(folder, 0o700)
        for child in folder.iterdir():
            if child.is_symlink():
                continue
            if child.is_dir():
                restrict_dir_permissions(child)
            elif child.is_file():
                os.chmod(child, 0o600)
    except OSError:
        pass
