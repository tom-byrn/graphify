"""Dockerfile structural extractor.

Deterministic extraction for ``Dockerfile``, ``Dockerfile.<variant>``,
``<name>.dockerfile`` and ``Containerfile`` (#2851, #1692). Each ``FROM`` starts
a build stage; a stage depends on its base (an earlier stage or an external
image) and on any stage it copies from (``COPY --from=<stage>``).
"""

from __future__ import annotations

import re
from pathlib import Path

from graphify.extractors.base import _FILE_OWNER, _claim_id, _file_stem, _make_id

_DOCKERFILE_MAX_BYTES = 1_048_576  # 1 MiB
_DOCKERFILE_MAX_STAGES = 500  # a generated Dockerfile must not mint unbounded nodes

_INSTRUCTION_RE = re.compile(r"^\s*(?P<op>[A-Za-z]+)(?:\s+(?P<args>.*))?$", re.DOTALL)
_DIRECTIVE_RE = re.compile(r"^#\s*(?P<key>[A-Za-z][A-Za-z0-9]*)\s*=\s*(?P<value>\S*)\s*$")
# `RUN <<EOF` / `COPY <<-"EOT" /dst`: the body up to the delimiter line is
# script or file content, never instructions (Dockerfile syntax 1.4+).
_HEREDOC_RE = re.compile(r"<<(?P<dash>-?)(?P<quote>[\"']?)(?P<word>[A-Za-z_][A-Za-z0-9_]*)(?P=quote)")
_HEREDOC_OPS = frozenset({"RUN", "COPY", "ADD"})
_LINE_BREAK_RE = re.compile(r"\r?\n")


def _instructions(text: str) -> list[tuple[int, str, str]]:
    """Return ``(line, OPCODE, args)`` per instruction, continuations joined.

    Honours the ``# escape=`` parser directive (Windows images use a backtick),
    which only counts in the leading run of ``# key=value`` lines, as Docker
    reads it. Comment lines inside a continued instruction are skipped, and
    heredoc bodies are skipped whole, as Docker does.
    """
    escape = "\\"
    lines = _LINE_BREAK_RE.split(text)
    for line in lines:
        directive = _DIRECTIVE_RE.match(line)
        if not directive:
            break
        if directive.group("key").lower() == "escape" and directive.group("value") in ("\\", "`"):
            escape = directive.group("value")

    out: list[tuple[int, str, str]] = []
    buf: list[str] = []
    heredocs: list[tuple[str, bool]] = []  # (delimiter, strip leading tabs)
    start = 0
    for lineno, line in enumerate(lines, 1):
        if heredocs:
            delimiter, strip_tabs = heredocs[0]
            if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                heredocs.pop(0)
            continue
        stripped = line.strip()
        if not buf:
            if not stripped or stripped.startswith("#"):
                continue
            start = lineno
        elif not stripped or stripped.startswith("#"):
            continue  # BuildKit skips empty and comment lines inside a continuation
        if stripped.endswith(escape):
            buf.append(stripped[:-1])
            continue
        buf.append(stripped)
        match = _INSTRUCTION_RE.match(" ".join(buf))
        buf = []
        if match:
            op, args = match.group("op").upper(), (match.group("args") or "").strip()
            out.append((start, op, args))
            if op in _HEREDOC_OPS:
                heredocs = [(m.group("word"), bool(m.group("dash"))) for m in _HEREDOC_RE.finditer(args)]
    return out


def _split_flags(args: str) -> tuple[dict[str, list[str]], list[str]]:
    """Split leading ``--flag=value`` options from positional arguments.

    A flag can repeat (``RUN --mount=... --mount=...``), so each maps to a list.
    """
    flags: dict[str, list[str]] = {}
    words = args.split()
    while words and words[0].startswith("--"):
        name, _, value = words.pop(0)[2:].partition("=")
        flags.setdefault(name.lower(), []).append(value)
    return flags, words


_ARG_REF_RE = re.compile(r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)(?::(?P<op>[-+])(?P<word>[^}]*))?\}|(?P<bare>[A-Za-z_][A-Za-z0-9_]*))")


def _expand_args(value: str, args: dict[str, str]) -> str:
    """Substitute ``$NAME``, ``${NAME}``, ``${NAME:-word}`` and ``${NAME:+word}``
    from the global ``ARG`` defaults, as Docker does for ``FROM``. A name with
    no default is left as written: its value only exists at build time."""
    def sub(match: re.Match) -> str:
        name = match.group("braced") or match.group("bare")
        op, word = match.group("op"), match.group("word") or ""
        current = args.get(name)
        if op == "-":
            return current if current else word
        if op == "+":
            return word if current else ""
        return current if current is not None else match.group(0)
    return _ARG_REF_RE.sub(sub, value)


def extract_dockerfile(path: Path) -> dict:
    """Extract build stages, base images, and ``COPY --from`` and
    ``RUN --mount=from=`` stage links."""
    try:
        with path.open("rb") as _f:
            raw = _f.read(_DOCKERFILE_MAX_BYTES + 1)
    except OSError as exc:
        return {"nodes": [], "edges": [], "error": str(exc)}
    if len(raw) > _DOCKERFILE_MAX_BYTES:
        return {"nodes": [], "edges": [], "error": "dockerfile too large to index"}
    text = raw.decode("utf-8", errors="ignore")

    stem = _file_stem(path)
    str_path = str(path)
    nodes: list[dict] = []
    edges: list[dict] = []
    # Owned by what they name, so stages `a.b` and `a-b` (one normalized id)
    # stay two nodes and an image is one node however often it is used.
    owners: dict[str, object] = {}
    emitted: set[str] = set()

    def add_node(nid: str, label: str, line: int, file_type: str = "code") -> None:
        if nid and nid not in emitted:
            emitted.add(nid)
            nodes.append({"id": nid, "label": label, "file_type": file_type,
                          "source_file": str_path, "source_location": f"L{line}"})

    def image_node(image: str, line: int) -> str:
        # Namespaced so an image called `node` or `python` can never collapse
        # onto a same-named code node (J-4 in json_config). `type` keeps one
        # image a single node across Dockerfiles: id-collision handling leaves
        # these shared anchors alone, as it does import-module anchors.
        nid = _claim_id(owners, ("image", image), "ref", "image", image)
        if nid and nid not in emitted:
            emitted.add(nid)
            nodes.append({"id": nid, "label": image, "file_type": "concept",
                          "type": "container_image", "source_file": str_path,
                          "source_location": f"L{line}"})
        return nid

    def add_edge(src: str, tgt: str, relation: str, line: int, context: str) -> None:
        if src and tgt and src != tgt:
            edges.append({"source": src, "target": tgt, "relation": relation,
                          "confidence": "EXTRACTED", "source_file": str_path,
                          "source_location": f"L{line}", "weight": 1.0,
                          "context": context})

    file_nid = _make_id(str(path))
    owners[file_nid] = _FILE_OWNER
    add_node(file_nid, path.name, 1)

    # Stage name (lower-cased, as Docker matches it) and index -> stage node id.
    stage_by_ref: dict[str, str] = {}
    current_stage: str | None = None
    stage_index = 0
    global_args: dict[str, str] = {}  # ARGs before the first FROM, usable in FROM

    def depends_on_stage_or_image(ref: str, line: int, context: str) -> None:
        assert current_stage is not None
        target = stage_by_ref.get(ref.lower()) or image_node(ref, line)
        add_edge(current_stage, target, "depends_on", line, context)

    for line, op, args in _instructions(text):
        if op == "ARG" and current_stage is None:
            for decl in args.split():
                name, sep, default = decl.partition("=")
                if sep:
                    global_args[name] = default.strip("\"'")
        elif op == "FROM":
            if stage_index >= _DOCKERFILE_MAX_STAGES:
                break
            _flags, words = _split_flags(args)
            if not words:
                continue
            image = _expand_args(words[0], global_args)
            alias = words[2] if len(words) >= 3 and words[1].lower() == "as" else None
            label = alias or f"stage {stage_index}"
            stage_owner = ("stage", alias.lower()) if alias else ("stage-index", stage_index)
            stage_nid = _claim_id(owners, stage_owner, stem, "stage", alias or str(stage_index))
            add_node(stage_nid, label, line)
            add_edge(file_nid, stage_nid, "contains", line, "stage")
            base = stage_by_ref.get(image.lower()) or image_node(image, line)
            add_edge(stage_nid, base, "depends_on", line, "base_image")
            stage_by_ref[str(stage_index)] = stage_nid
            if alias:
                stage_by_ref[alias.lower()] = stage_nid
            current_stage = stage_nid
            stage_index += 1
        elif op in ("COPY", "ADD") and current_stage:
            flags, _words = _split_flags(args)
            for source in flags.get("from", [])[-1:]:
                # `COPY --from=<image>` copies straight out of an external image.
                depends_on_stage_or_image(source, line, "copy_from")
        elif op == "RUN" and current_stage:
            flags, _words = _split_flags(args)
            for mount in flags.get("mount", []):
                # `--mount=type=bind,from=deps,target=/x` reads another stage.
                for option in mount.split(","):
                    key, _, value = option.partition("=")
                    if key == "from" and value:
                        depends_on_stage_or_image(value, line, "mount_from")
    return {"nodes": nodes, "edges": edges}
