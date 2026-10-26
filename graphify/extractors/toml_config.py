"""TOML structural extractor.

Deterministic extraction for ``.toml`` files that are not package manifests
(``pyproject.toml`` and ``Cargo.toml`` keep their own manifest path), so tool
and host configuration contributes nodes to code-only / AST-only runs instead
of being dropped as unclassified (#2851).

Mirrors ``extract_yaml`` in shape: a file node plus ``contains`` edges to
tables and keys, with a pair/depth cap to keep data-heavy TOML from exploding.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from graphify.extractors.base import _FILE_OWNER, _claim_id, _file_stem, _make_id
from graphify.ids import normalize_id

_TOML_MAX_BYTES = 1_048_576  # 1 MiB
_TOML_MAX_PAIRS = 500
_TOML_MAX_DEPTH = 6

_HEADER_RE = re.compile(r"^\s*\[\[?\s*(?P<key>[^\]]+?)\s*\]\]?\s*(?:#.*)?$")
_ASSIGN_RE = re.compile(r"^\s*(?P<key>[A-Za-z0-9_.\-\s\"']+?)\s*=")
# TOML lines end in LF or CRLF only; str.splitlines() would also split on
# \f, \v and Unicode separators inside strings and skew every later line.
_LINE_BREAK_RE = re.compile(r"\r?\n")


def _key_parts(dotted: str) -> tuple[str, ...]:
    """Split a TOML dotted key, honouring quoted segments (``a."b.c".d``)."""
    parts = re.findall(r'"([^"]*)"|\'([^\']*)\'|([^.\s]+)', dotted)
    return tuple(next(p for p in group if p) for group in parts if any(group))


def _line_index(text: str) -> dict[tuple[str, ...], int]:
    """Map each table path and key path to the line that first declares it.

    tomllib reports no positions, so this is a best-effort line scan. A
    multi-line string's continuation lines can look like assignments, so only
    the first declaration of a path is kept.
    """
    index: dict[tuple[str, ...], int] = {}
    table: tuple[str, ...] = ()
    for lineno, line in enumerate(_LINE_BREAK_RE.split(text), 1):
        header = _HEADER_RE.match(line)
        if header:
            table = _key_parts(header.group("key"))
            # `[a.b]` also defines `a` implicitly, here if nowhere earlier.
            for i in range(1, len(table) + 1):
                index.setdefault(table[:i], lineno)
            continue
        assign = _ASSIGN_RE.match(line)
        if assign:
            key = table + _key_parts(assign.group("key"))
            for i in range(len(table) + 1, len(key) + 1):
                index.setdefault(key[:i], lineno)
    return index


def _find_inline_key(lines: list[str], key: str, start: int) -> int | None:
    """Line of ``key = `` at or after line ``start``: an inline-table key
    (``{ name = "a" }``), which the line scan cannot place by path."""
    pattern = re.compile(r"(?:^|[{,\s])[\"']?" + re.escape(key) + r"[\"']?\s*=")
    for lineno in range(max(start, 1), len(lines) + 1):
        if pattern.search(lines[lineno - 1]):
            return lineno
    return None


def extract_toml(path: Path) -> dict:
    """Extract structural nodes/edges from a ``.toml`` file."""
    try:
        from graphify.manifest_ingest import _load_toml_module
        toml = _load_toml_module()
    except ImportError as exc:
        return {"nodes": [], "edges": [], "error": str(exc)}

    try:
        with path.open("rb") as _f:
            raw = _f.read(_TOML_MAX_BYTES + 1)
        if len(raw) > _TOML_MAX_BYTES:
            return {"nodes": [], "edges": [], "error": "toml file too large to index"}
        text = raw.decode("utf-8", errors="ignore")
    except OSError as exc:
        return {"nodes": [], "edges": [], "error": str(exc)}
    try:
        data = toml.loads(text)
    except Exception as exc:  # noqa: BLE001 - TOMLDecodeError, or RecursionError on deep nesting
        # Skipped, not an error: the same bytes always fail the same way, and an
        # error re-queues the file on every run (#2879).
        return {"nodes": [], "edges": [], "skipped": f"not valid toml: {exc}"}

    stem = _file_stem(path)
    str_path = str(path)
    lines = _line_index(text)
    text_lines = _LINE_BREAK_RE.split(text)
    nodes: list[dict] = []
    edges: list[dict] = []
    # Owned by key path, so `a-b` and `a_b` (one normalized id) stay two nodes.
    owners: dict[str, object] = {}
    emitted: set[str] = set()

    def add_node(nid: str, label: str, line: int) -> None:
        emitted.add(nid)
        nodes.append({"id": nid, "label": label, "file_type": "code",
                      "source_file": str_path, "source_location": f"L{line}"})

    def add_edge(src: str, tgt: str, line: int) -> None:
        if src != tgt:
            edges.append({"source": src, "target": tgt, "relation": "contains",
                          "confidence": "EXTRACTED", "source_file": str_path,
                          "source_location": f"L{line}", "weight": 1.0})

    file_nid = _make_id(str(path))
    owners[file_nid] = _FILE_OWNER
    add_node(file_nid, path.name, 1)

    pair_count = [0]

    def walk(obj: Any, parent_nid: str, key_path: tuple[str, ...], depth: int,
             parent_line: int) -> None:
        if depth > _TOML_MAX_DEPTH:
            return
        if isinstance(obj, dict):
            for key, val in obj.items():
                if pair_count[0] >= _TOML_MAX_PAIRS:
                    return
                pair_count[0] += 1
                if not normalize_id(key):
                    continue
                child_path = key_path + (key,)
                line = lines.get(child_path) or _find_inline_key(text_lines, key, parent_line) or parent_line
                key_nid = _claim_id(owners, child_path, stem, *child_path)
                if not key_nid:
                    continue
                if key_nid not in emitted:  # a repeated `[[table]]` key is one node
                    add_node(key_nid, key, line)
                    add_edge(parent_nid, key_nid, line)
                if isinstance(val, (dict, list)):
                    walk(val, key_nid, child_path, depth + 1, line)
        elif isinstance(obj, list):
            # Arrays of tables (`[[bin]]`) recurse without minting index nodes;
            # arrays of scalars carry no key structure.
            for item in obj:
                if isinstance(item, (dict, list)):
                    walk(item, parent_nid, key_path, depth + 1, parent_line)

    walk(data, file_nid, (), 0, 1)
    return {"nodes": nodes, "edges": edges}
