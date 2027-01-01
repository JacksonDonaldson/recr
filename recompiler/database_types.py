"""Translate saved Ghidra program database types into C declarations."""

from __future__ import annotations

from collections import defaultdict
from functools import partial
from typing import TYPE_CHECKING

from recompiler.c_types import CType, IDENTIFIER
from recompiler.exports import _RUNTIME_VALUE_RESULT, _WIDE_ATOMIC
from recompiler.ghidra_types import GhidraTypes
from recompiler.structures import Member, Structure, Structures
from recompiler.target import Target

if TYPE_CHECKING:
    from parsers.gbf import Database


# Ghidra Function Data v3 packs the signature source into bits 4 through 6.
_VARARGS = 0x01
_CUSTOM_STORAGE = 0x08
_DEFAULT_SOURCE = 2
_COMMITTED_SOURCES = {0, 1, 3, 4}  # analysis, user-defined, imported, AI
_PARAMETER = 6


class DatabaseTypes:
    def __init__(self, db: Database, target: Target, symbols: dict, functions: dict) -> None:
        self.scalars = GhidraTypes(None, target)
        self.functions = functions
        self.conventions = db.rows("Calling Conventions", (0,))
        self.builtins = db.rows("Built-in datatypes", (0,))
        self.pointers = db.rows("Pointers", (2,))
        self.typedefs = db.rows("Typedefs", (2,))
        self.arrays = db.rows("Arrays", (1,))
        self.records = db.rows("Composite Data Types", (6,))
        self.callbacks = db.rows("Function Definitions", (2,))
        self.structures = Structures(target)
        self.components: dict[int, list[dict]] = defaultdict(list)
        if self.records and db.has_table("Component Data Types"):
            for row in db.rows("Component Data Types", (0,)).values():
                self.components[row["Parent"]].append(row)
        for key, record in self.records.items():
            load = None if record["Is Union"] else partial(self._structure, key)
            self.structures.register(record["Name"], load)
        for callback in self.callbacks.values():
            self.structures.register(callback["Name"], None)
        self.parameters: dict[int, list[dict]] = defaultdict(list)
        for symbol in symbols.values():
            if symbol["Symbol Type"] == _PARAMETER:
                self.parameters[symbol["Namespace"]].append(symbol)

    def _structure(self, key: int) -> Structure | None:
        record = self.records[key]
        fields = self.components.get(key)
        if not fields:
            return None
        members = []
        cursor = ordinal = 0
        for row in sorted(fields, key=lambda r: r["Ordinal"]):
            offset = row["Offset"]
            width = row["Component Size"]
            # Non-packed Ghidra records count implicit undefined bytes in
            # their ordinals, but omit those bytes from the component table.
            if record["Pack"] == -1:
                ordinal += offset - cursor
            if row["Ordinal"] != ordinal:
                return None
            ordinal += 1
            cursor = offset + width
            datatype = self._type(row["Data Type ID"])
            if datatype is None:
                return None
            members.append(Member(row["Field Name"] or "", offset, width, datatype))
        if record["Pack"] == -1:
            ordinal += record["Length"] - cursor
        if ordinal != record["Number Of Components"]:
            return None
        return Structure(record["Length"], members, record["Alignment"])

    def _type(self, key: int, indirect: bool = False, seen: frozenset[int] = frozenset()) -> CType | None:
        if key in seen or len(seen) >= 64:
            return None
        if key == 0:
            return self.scalars.resolve("undefined", indirect=indirect)
        if key in self.builtins:
            return self.scalars.resolve(self.builtins[key]["Name"], indirect=indirect)
        if key in self.typedefs:
            return self._type(self.typedefs[key]["Data Type ID"], indirect, seen | {key})
        if key in self.pointers:
            pointer = self.pointers[key]
            if pointer["Length"] not in (-1, self.scalars.target.bits // 8):
                return None
            pointee = pointer["Data Type ID"]
            base = CType.from_scalar("void") if pointee == -1 else self._type(pointee, True, seen | {key})
            return base.pointer() if base else None
        if key in self.arrays:
            array = self.arrays[key]
            count = array["Dimension"]
            if count <= 0 or array["Length"] != -1:
                return None
            element = self._type(array["Data Type ID"], False, seen | {key})
            if element is None or element.is_void:
                return None
            return element.array(f"[{count}]")
        if key in self.records and not self.records[key]["Is Union"]:
            return self.structures.resolve(self.records[key]["Name"], indirect, len(seen) + 1)
        if indirect and (key in self.records or key in self.callbacks):
            record = self.records.get(key) or self.callbacks[key]
            if IDENTIFIER.fullmatch(record["Name"]):
                tag = "union" if record.get("Is Union") else "struct"
                return self.scalars.resolve(f"{tag} {record['Name']}", indirect=True)
        return None

    def data(self, type_id: int) -> CType | None:
        if self.builtins.get(type_id, {}).get("Name") == "string":
            return CType("char {}[]", postfix=True)
        result = self._type(type_id)
        return result if result and not result.is_void else None

    def arguments(self, key: int) -> list[tuple[dict, CType]] | None:
        params = self.parameters.get(key, ())
        # "Variable Offset" stores the ordinal for a parameter, not a stack address.
        if {p["Variable Offset"] for p in params} != set(range(len(params))):
            return None
        args = []
        for param in sorted(params, key=lambda p: p["Variable Offset"]):
            arg = self._type(param["Datatype"])
            if arg is None or not arg.supported_value or arg.is_void:
                return None
            args.append((param, arg))
        return args

    def _supported_abi(self, record: dict, name: str) -> bool:
        if record["Flags"] & _CUSTOM_STORAGE:
            return False
        target = self.scalars.target
        convention = record["Calling Convention ID"]
        if convention not in (0, 1):  # unknown and default are rendered without a convention
            spelling = self.conventions.get(convention, {}).get("Name")
            # Ghidra uses __stdcall even for ordinary x86-64 System V DWARF.
            supported = {"__cdecl"}
            if target.machine != "EM_386":
                supported.add("__stdcall")
                if target.pe_image_base is not None:
                    supported.add("__fastcall")
            if spelling not in supported:
                return False
        if target.bits == 32 and _WIDE_ATOMIC.fullmatch(name):
            return False
        return True

    def missing_prototype(self, key: int, name: str) -> bool:
        record = self.functions[key]
        return (
            record["Flags"] >> 4 == _DEFAULT_SOURCE
            and self._supported_abi(record, name)
            and not _RUNTIME_VALUE_RESULT.fullmatch(name)
        )

    def function(self, key: int, name: str, *, for_hook: bool = True) -> CType | None:
        record = self.functions.get(key)
        if not record or record["Flags"] >> 4 not in _COMMITTED_SOURCES or not self._supported_abi(record, name):
            return None
        flags = record["Flags"]
        result = self._type(record["Return DataType ID"])
        if result is None or not result.supported_value:
            return None
        if result.is_void and _RUNTIME_VALUE_RESULT.fullmatch(name):
            return None
        params = self.arguments(key)
        if params is None:
            return None
        args = [arg for _, arg in params]
        if flags & _VARARGS:
            if not args:
                return None
            if not for_hook and name == "printf" and len(args) == 1 and args[0].render() == "char *":
                args[0] = CType.from_scalar("char", "const").pointer()
            args.append(CType("...{}"))
        return result.function(args)
