"""Permissions for file-backed memory ranges."""

from __future__ import annotations

from dataclasses import dataclass


# Indexed by the ELF PF_R, PF_W, and PF_X bits.
_PERMISSIONS = ("none", "x", "w", "wx", "r", "rx", "rw", "rwx")


def format_permissions(flags: int) -> str:
    return _PERMISSIONS[flags & 7]


def parse_permissions(value: object, label: str) -> int:
    if not isinstance(value, str) or value not in _PERMISSIONS:
        raise ValueError(f"{label} permissions must be r, w, x, rw, rx, wx, rwx, or none. Received {value!r}")
    return _PERMISSIONS.index(value)


@dataclass(frozen=True)
class PermissionRange:
    """A half-open virtual address range with a permission mask."""

    start: int
    end: int
    flags: int

    @property
    def size(self) -> int:
        return self.end - self.start
