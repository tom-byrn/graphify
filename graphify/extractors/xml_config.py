"""Generic XML structural extractor.

Deterministic extraction for ``.xml`` files that no dedicated path claims
(``pom.xml`` is a package manifest; ``.xaml``/``.csproj`` have their own
suffixes), so plugin descriptors, Spring contexts and ``web.xml`` contribute
nodes to code-only / AST-only runs instead of being dropped (#2851).

Only identified elements become nodes: an element with an ``id``, ``name`` or
``key`` attribute, under its nearest identified ancestor, and scoped by it, so
``<property name="ds">`` in two beans is two nodes, not one shared hub. Markup alone carries
no graph signal, and minting a node per element would explode data-shaped XML.
Attribute values and leaf text that name a Java class
(``implementationClass="com.x.Foo"``, ``<listener-class>com.x.L</listener-class>``)
become ``references`` edges to an FQN stub the Java resolver can re-point at
the real definition.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.parsers import expat

from graphify.extractors.base import _FILE_OWNER, _claim_id, _file_stem, _make_id
from graphify.extractors.java_spi import java_type_stub
from graphify.ids import normalize_id

_XML_MAX_BYTES = 1_048_576  # 1 MiB
_XML_MAX_ELEMENTS = 500
_XML_MAX_DEPTH = 8
_IDENTIFYING_ATTRS = ("id", "name", "key")
_XML_MAX_LABEL = 256  # an identifier longer than this is data, not a name

# A class name as XML configuration writes it: lower-case package segments,
# then an upper-case simple name (optionally nested). Stricter than a Java
# identifier on purpose, so plugin ids (`com.example.myplugin`), action ids
# (`Editor.Copy`) and versions (`1.2.3`) are not read as classes.
_CLASS_NAME_RE = re.compile(r"^(?:[a-z_][\w]*\.)+[A-Z][\w]*(?:[.$][A-Z][\w]*)*$")


def _local_name(name: str) -> str:
    return name.rsplit("}", 1)[-1] if name.startswith("{") else name


class _EntityDeclared(Exception):
    """The document declares an entity, so it is refused before any expansion."""


def _parse_with_lines(raw: bytes) -> tuple[ET.Element, dict[int, int]]:
    """Parse ``raw`` and map each element (by ``id()``) to its start line.

    A first expat pass records each start tag's line (ElementTree drops
    positions, and its C parser hides the expat one) and raises
    ``_EntityDeclared`` at the first entity declaration. Expat reports a
    declaration before any reference to it can expand, in whatever encoding
    the file uses, so a billion-laughs document never reaches ElementTree.
    Both passes see elements in document order, which is ``root.iter()``.
    """
    starts: list[int] = []
    counter = expat.ParserCreate()

    def refuse(*_args) -> None:
        raise _EntityDeclared

    counter.EntityDeclHandler = refuse
    counter.StartElementHandler = lambda _name, _attrs: starts.append(counter.CurrentLineNumber)
    counter.Parse(raw, True)
    root = ET.fromstring(raw)
    return root, {id(elem): line for elem, line in zip(root.iter(), starts)}


def _is_android_resource_variant(path: Path) -> bool:
    """Whether ``path`` sits in an Android ``res/values-<qualifier>/`` directory.

    ``values-fr/strings.xml`` or ``values-night/themes.xml`` repeat the names
    of ``values/``, once per locale or configuration, so only ``values/`` is
    indexed. Decided from the path alone, like the ``.properties`` check.
    """
    parent = path.parent
    return parent.name.startswith("values-") and parent.parent.name == "res"


def extract_xml(path: Path) -> dict:
    """Extract identified elements and Java class references from an XML file."""
    if _is_android_resource_variant(path):
        return {"nodes": [], "edges": [], "skipped": "android resource variant"}
    try:
        with path.open("rb") as _f:
            raw = _f.read(_XML_MAX_BYTES + 1)
    except OSError as exc:
        return {"nodes": [], "edges": [], "error": str(exc)}
    if len(raw) > _XML_MAX_BYTES:
        return {"nodes": [], "edges": [], "error": "xml file too large to index"}
    # Declines are `skipped`, not `error`: the same bytes always decline the
    # same way, and an error re-queues the file on every run (#2879).
    try:
        root, elem_lines = _parse_with_lines(raw)
    except _EntityDeclared:
        # Entity expansion is the XML bomb vector; no configuration file needs it.
        return {"nodes": [], "edges": [], "skipped": "xml entity declarations are not indexed"}
    except (ET.ParseError, expat.ExpatError) as exc:
        return {"nodes": [], "edges": [], "skipped": f"not well-formed xml: {exc}"}

    stem = _file_stem(path)
    str_path = str(path)
    nodes: list[dict] = []
    edges: list[dict] = []
    # Local nodes are owned by what they name, so two names that normalize to
    # one id stay two nodes. A Java stub needs its exact global id to resolve.
    owners: dict[str, object] = {}
    emitted: set[str] = set()
    seen_edges: set[tuple[str, str, str]] = set()

    def add_node(nid: str, label: str, line: int) -> None:
        emitted.add(nid)
        nodes.append({"id": nid, "label": label, "file_type": "code",
                      "source_file": str_path, "source_location": f"L{line}"})

    def add_edge(src: str, tgt: str, relation: str, line: int, context: str | None = None) -> None:
        if src and tgt and src != tgt and (src, tgt, relation) not in seen_edges:
            seen_edges.add((src, tgt, relation))
            edge = {"source": src, "target": tgt, "relation": relation,
                    "confidence": "EXTRACTED", "source_file": str_path,
                    "source_location": f"L{line}", "weight": 1.0}
            if context:
                edge["context"] = context
            edges.append(edge)

    file_nid = _make_id(str(path))
    owners[file_nid] = _FILE_OWNER
    add_node(file_nid, path.name, 1)
    root_tag = _local_name(root.tag)
    root_line = elem_lines.get(id(root), 1)
    root_nid = _claim_id(owners, ("root", root_tag), stem, root_tag)
    if root_nid:
        add_node(root_nid, root_tag, root_line)
        add_edge(file_nid, root_nid, "contains", root_line)
    else:
        root_nid = file_nid

    def link_class(owner: str, value: str | None, line: int) -> None:
        value = (value or "").strip()
        if not _CLASS_NAME_RE.match(value):
            return
        stub = java_type_stub(value)
        stub_owner = ("class", stub["label"])
        if owners.setdefault(stub["id"], stub_owner) != stub_owner:
            return  # a local node holds that id; linking would hit the wrong node
        if stub["id"] not in emitted:
            emitted.add(stub["id"])
            nodes.append(stub)
        add_edge(owner, stub["id"], "references", line, context="xml_class")

    budget = [_XML_MAX_ELEMENTS]

    def walk(elem: ET.Element, owner: str, scope: tuple[str, ...], depth: int) -> None:
        for child in elem:
            if budget[0] <= 0 or depth > _XML_MAX_DEPTH:
                return
            if not isinstance(child.tag, str):
                continue  # comment / processing instruction
            budget[0] -= 1
            tag = _local_name(child.tag)
            line = elem_lines.get(id(child), 1)
            attrs = {_local_name(k): v for k, v in child.attrib.items()}
            ident = next((attrs[a].strip() for a in _IDENTIFYING_ATTRS
                          if attrs.get(a, "").strip()), "")
            child_owner, child_scope = owner, scope
            if ident and len(ident) <= _XML_MAX_LABEL and normalize_id(ident):
                path = scope + (tag, ident)
                nid = _claim_id(owners, ("element",) + path, stem, *path)
                if nid:
                    if nid not in emitted:
                        add_node(nid, ident, line)
                    add_edge(owner, nid, "contains", line)
                    child_owner, child_scope = nid, path
            for value in attrs.values():
                link_class(child_owner, value, line)
            if len(child) == 0:
                link_class(child_owner, child.text, line)
            walk(child, child_owner, child_scope, depth + 1)

    for value in root.attrib.values():
        link_class(root_nid, value, root_line)
    walk(root, root_nid, (), 1)
    return {"nodes": nodes, "edges": edges}
