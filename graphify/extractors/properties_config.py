"""Java ``.properties`` structural extractor.

Deterministic extraction for ``.properties`` files (Spring/Java configuration,
resource bundles) so they contribute nodes to code-only / AST-only runs instead
of being dropped as unclassified (#2851).

Mirrors ``extract_yaml`` in shape: a file node plus ``contains`` edges to each
key, capped so a large resource bundle does not explode into orphan nodes.
"""

from __future__ import annotations

import re
from pathlib import Path

from graphify.extractors.base import _FILE_OWNER, _claim_id, _file_stem, _make_id
from graphify.ids import normalize_id

_PROPERTIES_MAX_BYTES = 1_048_576  # 1 MiB
_PROPERTIES_MAX_KEYS = 500

# Only these end a line in Properties.load; str.splitlines() also splits on
# \f, \v and Unicode separators, which are ordinary characters there.
_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")
# Properties.load treats only space, tab and form feed as whitespace.
_WHITESPACE = " \t\f"
_ESCAPES = {"t": "\t", "n": "\n", "r": "\r", "f": "\f"}

# ISO 639-1 language codes: the `_de` in a ResourceBundle name `messages_de`.
_ISO_639_1 = frozenset("""
aa ab ae af ak am an ar as av ay az ba be bg bh bi bm bn bo br bs ca ce ch co
cr cs cu cv cy da de dv dz ee el en eo es et eu fa ff fi fj fo fr fy ga gd gl
gn gu gv ha he hi ho hr ht hu hy hz ia id ie ig ii ik io is it iu ja jv ka kg
ki kj kk kl km kn ko kr ks ku kv kw ky la lb lg li ln lo lt lu lv mg mh mi mk
ml mn mr ms mt my na nb nd ne ng nl nn no nr nv ny oc oj om or os pa pi pl ps
pt qu rm rn ro ru rw sa sc sd se sg si sk sl sm sn so sq sr ss st su sv sw ta
te tg th ti tk tl tn to tr ts tt tw ty ug uk ur uz ve vi vo wa wo xh yi yo za
zh zu
""".split())
# `<base>_<lang>`, optionally `_<COUNTRY>` (or a UN M.49 region) and `_<variant>`.
_BUNDLE_VARIANT_RE = re.compile(r"^.+?_(?P<lang>[a-z]{2})(?:_(?:[A-Z]{2}|\d{3})(?:_\w+)?)?$")


def _is_bundle_translation(path: Path) -> bool:
    """Whether ``path`` is a ResourceBundle translation (``messages_de.properties``).

    Each translation repeats the base bundle's keys, so indexing them all adds
    one copy of every key per language (half of spring-petclinic's graph). The
    base bundle is still indexed. Decided from the name alone, so the result
    cannot go stale in the per-file cache when a sibling changes.
    """
    match = _BUNDLE_VARIANT_RE.match(path.stem)
    return bool(match) and match.group("lang") in _ISO_639_1


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash-continued lines, per ``java.util.Properties.load``.

    Returns ``(first_line_number, logical_line)`` pairs with comment and blank
    lines dropped. A line continues when it ends in an odd number of
    backslashes; the continuation's leading whitespace is discarded.
    """
    out: list[tuple[int, str]] = []
    buf: list[str] = []
    start = 0
    for lineno, raw in enumerate(_LINE_BREAK_RE.split(text), 1):
        line = raw.lstrip(_WHITESPACE)
        if not buf:
            if not line or line[0] in "#!":
                continue
            start = lineno
        trailing = len(line) - len(line.rstrip("\\"))
        if trailing % 2 == 1:
            buf.append(line[:-1])
            continue
        buf.append(line)
        out.append((start, "".join(buf)))
        buf = []
    if buf:
        out.append((start, "".join(buf)))
    return out


def _split_key(line: str) -> str:
    """Return the unescaped key of a logical line.

    The key ends at the first unescaped ``=``, ``:`` or whitespace. Escapes
    decode as ``Properties.load`` does: ``\\t \\n \\r \\f``, ``\\uXXXX``, and
    a backslash before any other character drops the backslash. A malformed
    ``\\u`` (which makes Java reject the whole file) is kept as a literal ``u``.
    """
    key: list[str] = []
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and i + 1 < len(line):
            esc = line[i + 1]
            hex_digits = line[i + 2:i + 6]
            if esc == "u" and len(hex_digits) == 4 and all(c in "0123456789abcdefABCDEF" for c in hex_digits):
                key.append(chr(int(hex_digits, 16)))
                i += 6
                continue
            key.append(_ESCAPES.get(esc, esc))
            i += 2
            continue
        if ch in "=:" or ch in _WHITESPACE:
            break
        key.append(ch)
        i += 1
    return "".join(key)


def extract_properties(path: Path) -> dict:
    """Extract a file node and one ``contains``-linked node per key."""
    if _is_bundle_translation(path):
        return {"nodes": [], "edges": [], "skipped": "resource bundle translation"}
    try:
        with path.open("rb") as _f:
            raw = _f.read(_PROPERTIES_MAX_BYTES + 1)
    except OSError as exc:
        return {"nodes": [], "edges": [], "error": str(exc)}
    if len(raw) > _PROPERTIES_MAX_BYTES:
        return {"nodes": [], "edges": [], "error": "properties file too large to index"}
    # As PropertyResourceBundle reads it (Java 9+): UTF-8, and ISO-8859-1 when
    # the bytes are not valid UTF-8, the encoding older files were written in.
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("iso-8859-1")

    stem = _file_stem(path)
    str_path = str(path)
    file_nid = _make_id(str(path))
    nodes: list[dict] = [{
        "id": file_nid, "label": path.name, "file_type": "code",
        "source_file": str_path, "source_location": "L1",
    }]
    edges: list[dict] = []
    # A key that normalizes to the file's own id gets a suffixed id instead.
    owners: dict[str, object] = {file_nid: _FILE_OWNER}
    emitted: set[str] = {file_nid}

    for lineno, line in _logical_lines(text):
        if len(nodes) > _PROPERTIES_MAX_KEYS:
            break
        key = _split_key(line)
        if not normalize_id(key):
            continue
        key_nid = _claim_id(owners, key, stem, key)
        if not key_nid or key_nid in emitted:
            continue  # a repeated key is one property (the last value wins)
        emitted.add(key_nid)
        nodes.append({
            "id": key_nid, "label": key, "file_type": "code",
            "source_file": str_path, "source_location": f"L{lineno}",
        })
        edges.append({
            "source": file_nid, "target": key_nid, "relation": "contains",
            "confidence": "EXTRACTED", "source_file": str_path,
            "source_location": f"L{lineno}", "weight": 1.0,
        })
    return {"nodes": nodes, "edges": edges}
