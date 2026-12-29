"""Locate file-scope C hooks and edit their original UTF-8 byte ranges."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
import re

from tree_sitter import Language, Node, Parser
import tree_sitter_c


HOOK_PREFIX = "__recr_hook_"
_C_TOKENS = re.compile(
    r'/\*.*?\*/|//[^\n]*(?:(?<=\\)\n[^\n]*)*|"(?:\\[\s\S]|[^"\\])*"|'
    r"'(?:\\[\s\S]|[^'\\])*'|@(?P<force>@)?(?P<hook>[A-Za-z_][A-Za-z_0-9]*)",
    re.DOTALL,
)
_ACTIVE_TOKENS = re.compile(_C_TOKENS.pattern.encode() + rb"|^[ \t]*#(?:\\\n|[^\n])*", re.DOTALL | re.MULTILINE)
_C = Language(tree_sitter_c.language())
_LINE_MARKER = re.compile(rb'^# [0-9]+ "[^\n]*', re.MULTILINE)
_TYPE_TOKENS = re.compile(_ACTIVE_TOKENS.pattern + rb"|\w+|\S", re.DOTALL | re.MULTILINE)
_TYPE_OPERANDS = (b"__typeof__", b"__typeof", b"typeof", b"_Atomic", b"_BitInt")


def _reference(node: Node) -> bool:
    """Exclude names being declared, including variables shadowing a hook."""
    parent = node.parent
    if not parent:
        return False
    # The grammar can read sizeof(f()) or typeof(f()) as a function type.
    if node.type == "type_identifier" and parent.type == "type_descriptor":
        context = parent.parent
        return context is not None and (
            context.type == "sizeof_expression"
            or (context.type == "macro_type_specifier" and context.text.startswith((b"typeof", b"__typeof")))
        )
    if node.type != "identifier":
        return False
    if parent.type == "init_declarator":
        return node == parent.child_by_field_name("value")
    # GNU attribute names have the same shape as arguments and calls.
    arguments = parent.parent if parent.type == "call_expression" else parent
    if arguments and arguments.type == "argument_list" and arguments.parent.type == "attribute_specifier":
        return False
    return parent.type.endswith("_expression") or parent.type in (
        "argument_list", "initializer_list", "initializer_pair", "return_statement", "expression_statement", "for_statement",
    )


@dataclass(frozen=True)
class HookScan:
    names: tuple[str, ...] = ()
    forced: frozenset[str] = frozenset()
    definitions: tuple[str, ...] = ()


def scan_hooks(source: str, *, template: bool = False) -> tuple[str, HookScan]:
    """Discover marked functions before rewriting their declarations and uses."""
    data = source.encode()
    if b"@" not in data:
        return source, HookScan()
    candidates = {m.start(): m for m in _ACTIVE_TOKENS.finditer(data) if m["hook"]}
    if not candidates:
        return source, HookScan()

    # A one-byte stand-in lets the C grammar parse markers without moving
    # any tokens. An embedded @ is only part of a larger identifier.
    identifiers = data.replace(b"@", b"z")
    masked = _parser_input(identifiers)
    root = Parser(_C).parse(masked).root_node
    hooks: dict[str, bool] = {}
    definitions = []
    edits = []
    for declaration, identifier, _ in _functions(root):
        marker = candidates.pop(identifier.start_byte, None)
        if not marker or marker.end() != identifier.end_byte:
            continue
        name = marker["hook"].decode()
        force = bool(marker["force"])
        if not template and name in hooks and hooks[name] != force:
            raise ValueError(f"cannot mix @{name} and @@{name}. Use the same marker for every declaration and definition")
        hooks[name] = force or hooks.get(name, False)
        if declaration.type == "function_definition":
            definitions.append(name)
        edits.append(Edit(*marker.span(), (HOOK_PREFIX + name).encode()))

    unmasked = None
    for marker in candidates.values():
        name = marker["hook"].decode()
        if name not in hooks:
            continue
        view = root
        if masked[marker.start()] != identifiers[marker.start()]:
            # A typeof operand may itself contain a reference to a hook.
            if unmasked is None:
                unmasked = Parser(_C).parse(identifiers).root_node
            view = unmasked
        node = view.descendant_for_byte_range(*marker.span())
        if node and node.byte_range == marker.span() and _reference(node):
            edits.append(Edit(*marker.span(), (HOOK_PREFIX + name).encode()))
    forced = frozenset(name for name, force in hooks.items() if force)
    return apply_edits(data, edits), HookScan(tuple(hooks), forced, tuple(definitions))


def rewrite_hooks(source: str, *, template: bool = False) -> tuple[str, tuple[str, ...], frozenset[str]]:
    rewritten, scan = scan_hooks(source, template=template)
    return rewritten, scan.names, scan.forced


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    replacement: bytes


def apply_edits(source: bytes, edits: list[Edit], start: int = 0, end: int | None = None) -> str:
    """Apply non-overlapping edits in coordinates of the unmodified source."""
    stop = len(source) if end is None else end
    parts = []
    for edit in sorted(edits, key=lambda edit: edit.start):
        if not start <= edit.start <= edit.end <= stop:
            raise ValueError("overlapping or out-of-range C source edits")
        parts.extend((source[start:edit.start], edit.replacement))
        start = edit.end
    parts.append(source[start:stop])
    return b"".join(parts).decode()


def _file_scope(node: Node) -> Iterator[Node]:
    for child in node.named_children:
        if child.type in ("function_definition", "declaration"):
            yield child
        elif child.type in ("preproc_if", "preproc_ifdef", "preproc_else", "preproc_elif", "preproc_elifdef"):
            # Templates see all branches, including alternatives to a definition.
            yield from _file_scope(child)


def _declarator(node: Node) -> tuple[Node, Node | None] | None:
    """Identify the name and its nearest binding operator, ignoring parentheses."""
    operator = None
    while node.type != "identifier":
        if node.type == "parenthesized_declarator":
            children = [child for child in node.named_children if not child.is_extra and child.type != "ms_call_modifier"]
            if len(children) != 1:
                return None
            node, = children
        else:
            operator = node
            inner = node.child_by_field_name("declarator")
            if inner is None:
                return None
            node = inner
    return node, operator


@dataclass(frozen=True)
class HookDeclaration:
    name: str
    declaration: Node
    identifier: Node
    parameters: Node
    body: Node | None

    def inline_type(self) -> Node | None:
        specifier = self.declaration.child_by_field_name("type")
        if specifier and specifier.child_by_field_name("body"):
            return specifier
        return None

    def prototype(self, source: bytes) -> str | None:
        """Copy a single declaration, keeping attributes and nested declarators."""
        node = self.declaration
        if len(node.children_by_field_name("declarator")) != 1:
            return None
        if not any(child.type == "parameter_declaration" for child in self.parameters.named_children):
            return None
        end = self.body.start_byte if self.body else node.children[-1].start_byte
        edits = [Edit(self.identifier.start_byte, self.identifier.end_byte, self.name.encode())]
        stack = [child for child in node.named_children if child.start_byte < end]
        while stack:
            child = stack.pop()
            if (child.type in ("identifier", "type_identifier") and child != self.identifier
                    and child.text.startswith(HOOK_PREFIX.encode())):
                return None
            if child.type == "comment" or (
                child.type == "storage_class_specifier" and child.parent == node
                and child.text in (b"extern", b"static", b"inline")
            ):
                edits.append(Edit(child.start_byte, child.end_byte, b" "))
            elif child.type in ("enum_specifier", "struct_specifier", "union_specifier") and (
                body := child.child_by_field_name("body")
            ):
                # Repeating a definition in the header would create a second type.
                tag = child.child_by_field_name("name")
                if tag is None or child.parent != node:
                    return None
                separator = b"" if source[body.end_byte:body.end_byte + 1].isspace() else b" "
                edits.append(Edit(tag.end_byte, body.end_byte, separator))
            else:
                stack.extend(child.named_children)
        signature = apply_edits(source, edits, node.start_byte, end).strip()
        return f"extern {signature};"


def _parser_input(source: bytes) -> bytes:
    # A macro from a system header can put line directives inside a declarator.
    # Hide them only from the parser, retaining the compiler's byte offsets.
    masked = _LINE_MARKER.sub(lambda match: b" " * len(match[0]), source)
    if not any(word in masked for word in (*_TYPE_OPERANDS, b"_Complex", b"__complex__", b"__attribute")):
        return masked

    # Stand in for specifiers outside the grammar with a type or qualifier
    # of the same byte width. Only the target compiler interprets operands.
    result = bytearray(masked)
    depth = 0
    previous = b""
    pending = b""
    for match in _TYPE_TOKENS.finditer(masked):
        token = match[0]
        if token.startswith((b"/*", b"//")):
            continue
        if depth:
            if token == b"(":
                depth += 1
            elif token == b")":
                depth -= 1
                if not depth:
                    result[start:match.end()] = replacement.ljust(match.end() - start)
            continue
        if pending and token == b"(":
            replacement = pending
            depth = 1
        pending = b""
        if token in _TYPE_OPERANDS:
            start, pending = match.start(), b"int"
        elif token in (b"__attribute__", b"__attribute") and previous in (b"*", b"short", b"long", b"unsigned", b"signed"):
            start, pending = match.start(), b"const"
        elif token in (b"_Complex", b"__complex__"):
            result[match.start():match.end()] = b"const".ljust(len(token))
        previous = token
    return bytes(result)


def _functions(root: Node) -> Iterator[tuple[Node, Node, Node]]:
    """Yield file-scope functions, their names and the bound parameter lists."""
    for node in _file_scope(root):
        body = node.child_by_field_name("body")
        # Error recovery in a body is harmless here. Never infer a signature
        # from a recovered declaration or a K&R parameter declaration list.
        if any(child.has_error or child.type == "declaration" for child in node.children if child != body):
            continue
        for declarator in node.children_by_field_name("declarator"):
            if declarator.type == "init_declarator" or not (binding := _declarator(declarator)):
                continue
            identifier, operator = binding
            if operator and operator.type == "function_declarator":
                parameters = operator.child_by_field_name("parameters")
                if parameters is not None:
                    yield node, identifier, parameters


def hook_declarations(source: bytes, names: set[str]) -> Iterator[HookDeclaration]:
    tree = Parser(_C).parse(_parser_input(source))
    wanted = {(HOOK_PREFIX + name).encode(): name for name in names}
    for node, identifier, parameters in _functions(tree.root_node):
        if name := wanted.get(identifier.text):
            yield HookDeclaration(name, node, identifier, parameters, node.child_by_field_name("body"))


def template_prototypes(sources: list[tuple[Path, str]], missing: set[str]) -> dict[str, str]:
    """Copy marked C prototypes into a header under the originals' names."""
    declarations = {}
    definitions = {}
    for path, rewritten in sources:
        source = rewritten.encode()
        for hook in hook_declarations(source, missing):
            name = hook.name
            if hook.body:
                if name in definitions:
                    raise ValueError(
                        f"cannot choose between multiple definitions of @{name} before preprocessing "
                        f"in {definitions[name]} and {path}"
                    )
                definitions[name] = path
            # Later definitions may depend on symbols introduced after a forward declaration.
            if name not in declarations and (signature := hook.prototype(source)):
                declarations[name] = signature
    if absent := missing - declarations.keys():
        name = min(absent)
        raise ValueError(f"cannot extract a C prototype for @{name}. Use a separate declaration and (void) for no parameters")
    return declarations


def source_prototypes(rewritten: str, missing: set[str]) -> dict[str, str]:
    return template_prototypes([(Path("<source>"), rewritten)], missing)
