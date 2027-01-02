"""Report compiled storage requirements and the results of dry-run placement."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json

from binary.permissions import PermissionRange, format_permissions
from recompiler.placement import Object, Space
from recompiler.target import Target


def address_bounds(bounds: tuple[int, int], bits: int, size: int = 1) -> tuple[int, int]:
    """Clip inclusive branch bounds to starts that fit the address space."""
    return max(0, bounds[0]), min((1 << bits) - size, bounds[1])


@dataclass
class BuildPlan:
    success: bool = False
    hooks: list[dict] = field(default_factory=list)
    assembly_patches: list[dict] = field(default_factory=list)
    sections: list[dict] = field(default_factory=list)
    space: dict[str, dict[str, int]] = field(default_factory=dict)
    trampolines: dict[str, dict] = field(default_factory=dict)
    replacements: dict[str, dict[str, int]] = field(default_factory=dict)

    def compiled(self, extension: Object, target: Target) -> None:
        self.sections = [
            dict(name=s.name, size=len(s.data), alignment=s.alignment, permissions=format_permissions(s.permissions),
                 placement_alignment=s.placement_alignment(target))
            for s in extension.sections.values()
        ]

    def requirements(self) -> dict[str, dict[str, int]]:
        """Count each intact section and each original trampoline once."""
        totals: dict[str, dict[str, int]] = {}

        def include(permissions: str, size: int, alignment: int) -> None:
            group = totals.setdefault(permissions, dict(size=0, largest=0, alignment=1))
            group["size"] += size
            group["largest"] = max(group["largest"], size)
            group["alignment"] = max(group["alignment"], alignment)

        for section in self.sections:
            include(section["permissions"], section["size"], section["placement_alignment"])
        for hook in self.hooks:
            if "relay_size" in hook:
                include("rx", hook["relay_size"], 1)
        for trampoline in self.trampolines.values():
            include("rx", trampoline["size"], trampoline["alignment"])
        for patch in self.assembly_patches:
            include("rx", patch["trampoline_size"], patch["trampoline_alignment"])
        return totals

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

    def render(self, *, requirements_only: bool = False) -> str:
        report = asdict(self)
        if not self.assembly_patches:
            del report["assembly_patches"]
        report["requirements"] = self.requirements()
        if requirements_only:
            del report["space"], report["replacements"]
        return json.dumps(report, indent=2)
