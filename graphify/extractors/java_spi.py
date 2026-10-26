"""Java ServiceLoader provider-configuration extractor.

``META-INF/services/<fully.qualified.Interface>`` lists, one per line, the
classes that provide that service (#2851). The file names the interface and
each line names a provider, so both become ``references`` edges to an
FQN-labeled, sourceless stub. ``_resolve_java_type_references`` re-points an
FQN stub at the real Java definition when the corpus has one; a provider or
service from a dependency stays parked on its stub, as an external import does.
"""

from __future__ import annotations

import re
from pathlib import Path

from graphify.extractors.base import _make_id

_SPI_MAX_BYTES = 262_144  # 256 KiB: these files are a handful of lines
_SPI_MAX_PROVIDERS = 500

# A binary class name: dotted Java identifiers, `$` allowed for nested types.
JAVA_FQN_RE = re.compile(r"^[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)+$")


def java_type_stub(fqn: str) -> dict:
    """The sourceless stub for a Java type named by its binary name.

    ``Outer$Inner`` is written ``Outer.Inner`` because that is the form the
    Java resolver indexes nested definitions under; it resolves the stub by
    that label, not by id. The id is namespaced: a bare ``com_example_impl``
    equals the file id of ``com/example/Impl.java`` in a root-level source
    tree, and id-collision handling would then rename the real class.
    """
    label = fqn.replace("$", ".")
    return {"id": _make_id("ref", "java", label), "label": label, "file_type": "code",
            "source_file": "", "source_location": ""}


def extract_java_spi(path: Path) -> dict:
    """Link a provider-configuration file to its service and providers."""
    service = path.name
    if not JAVA_FQN_RE.match(service):
        return {"nodes": [], "edges": [], "skipped": "not a provider-configuration file name"}
    try:
        with path.open("rb") as _f:
            raw = _f.read(_SPI_MAX_BYTES + 1)
    except OSError as exc:
        return {"nodes": [], "edges": [], "error": str(exc)}
    if len(raw) > _SPI_MAX_BYTES:
        return {"nodes": [], "edges": [], "error": "provider-configuration file too large to index"}
    text = raw.decode("utf-8", errors="ignore")

    str_path = str(path)
    file_nid = _make_id(str(path))
    nodes: list[dict] = [{"id": file_nid, "label": service, "file_type": "code",
                          "source_file": str_path, "source_location": "L1"}]
    edges: list[dict] = []
    seen_ids: set[str] = {file_nid}
    linked: set[tuple[str, str]] = set()

    def link(fqn: str, line: int, context: str) -> None:
        stub = java_type_stub(fqn)
        if stub["id"] == file_nid or (stub["id"], context) in linked:
            return  # the file's own id, or a provider listed twice
        linked.add((stub["id"], context))
        if stub["id"] not in seen_ids:
            seen_ids.add(stub["id"])
            nodes.append(stub)
        edges.append({"source": file_nid, "target": stub["id"], "relation": "references",
                      "confidence": "EXTRACTED", "source_file": str_path,
                      "source_location": f"L{line}", "weight": 1.0, "context": context})

    link(service, 1, "spi_service")
    providers = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        provider = line.split("#", 1)[0].strip()
        if not provider or not JAVA_FQN_RE.match(provider):
            continue
        if providers >= _SPI_MAX_PROVIDERS:
            break
        providers += 1
        link(provider, lineno, "spi_provider")
    return {"nodes": nodes, "edges": edges}
