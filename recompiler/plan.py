"""Summarize compiled sections and the actual placement attempt for recr --plan."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json

from binary.permissions import PermissionRange, format_permissions
from recompiler.placement import Object, Space


@dataclass
class BuildPlan:
    success: bool = False
    sections: list[dict] = field(default_factory=list)
    space: dict[str, dict[str, int]] = field(default_factory=dict)
    trampolines: dict[str, dict[str, int]] = field(default_factory=dict)
    replacements: dict[str, dict[str, int]] = field(default_factory=dict)

    def compiled(self, extension: Object) -> None:
        self.sections = [
            dict(name=s.name, size=len(s.data), alignment=s.alignment, permissions=format_permissions(s.permissions))
            for s in extension.sections.values()
        ]

    def available(self, free: list[PermissionRange]) -> None:
        for region in free:
            counts = self.space.setdefault(format_permissions(region.flags), dict(freed=0, largest=0))
            counts["freed"] += region.size
            counts["largest"] = max(counts["largest"], region.size)

    def placed(self, space: Space, extension: Object) -> None:
        for counts in self.space.values():
            counts["used"] = counts["freed"]
        for region in space.ranges:
            self.space[format_permissions(region.flags)]["used"] -= region.size
        if space.growth is not None:
            for added in space.growth.sections.values():
                counts = self.space.setdefault(format_permissions(added.flags), dict(freed=0, largest=0, used=0))
                counts["added"] = added.size
                counts["used"] += added.used
        for report, section in zip(self.sections, extension.sections.values(), strict=True):
            report["placements"] = [dict(address=f.address, size=len(f.data)) for f in section.fragments]
        self.success = True

    def render(self) -> str:
        return json.dumps(asdict(self), indent=2)
