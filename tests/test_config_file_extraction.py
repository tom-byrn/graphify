"""Deterministic extraction for Java/config files (#2851).

``.properties``, ``.toml``, non-POM ``.xml``, Dockerfiles and
``META-INF/services/*`` were unclassified, so they never reached the graph.
Classification and extraction land together: a file classified as code with
no extractor would enter the manifest with no graph node (#1689).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from graphify.detect import FileType, classify_file, detect
from graphify.extract import _get_extractor, collect_files, extract
from graphify.extractors.dockerfile import extract_dockerfile
from graphify.extractors.java_spi import extract_java_spi
from graphify.extractors.properties_config import extract_properties
from graphify.extractors.toml_config import extract_toml
from graphify.extractors.xml_config import extract_xml


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _labels(result: dict) -> set[str]:
    return {n["label"] for n in result["nodes"]}


def _edges(result: dict, relation: str) -> set[tuple[str, str]]:
    label = {n["id"]: n["label"] for n in result["nodes"]}
    return {
        (label.get(e["source"], e["source"]), label.get(e["target"], e["target"]))
        for e in result["edges"] if e["relation"] == relation
    }


@pytest.mark.parametrize("rel", [
    "res/custom.properties",
    "host.toml",
    "META-INF/plugin.xml",
    "Dockerfile",
    "dockerfile",
    "Dockerfile.fly",
    "api.Dockerfile",
    "Containerfile",
    "src/main/resources/META-INF/services/com.example.Api",
])
def test_classified_as_code_with_an_extractor(tmp_path, rel):
    path = _write(tmp_path / rel, "x\n")
    assert classify_file(path) is FileType.CODE
    assert _get_extractor(path) is not None


def test_lookalike_names_are_not_claimed(tmp_path):
    # Notes about a Dockerfile stay a document.
    assert classify_file(_write(tmp_path / "Dockerfile.md", "# x\n")) is FileType.DOCUMENT
    # A `services/` dir outside META-INF is not a ServiceLoader registry.
    assert classify_file(_write(tmp_path / "notes/services/com.example.Api", "x\n")) is None


def test_pom_xml_and_pyproject_keep_the_manifest_path(tmp_path):
    from graphify.manifest_ingest import extract_package_manifest

    assert _get_extractor(_write(tmp_path / "pom.xml", "<project/>")) is extract_package_manifest
    assert _get_extractor(_write(tmp_path / "pyproject.toml", "")) is extract_package_manifest


def test_detect_and_collect_files_pick_up_name_routed_files(tmp_path):
    _write(tmp_path / "Dockerfile.fly", "FROM alpine\n")
    _write(tmp_path / "META-INF/services/com.example.Api", "com.example.Impl\n")
    res = detect(tmp_path)
    code = sorted(Path(p).name for p in res["files"].get("code", []))
    assert code == ["Dockerfile.fly", "com.example.Api"]
    assert not res.get("unclassified")
    assert sorted(p.name for p in collect_files(tmp_path)) == ["Dockerfile.fly", "com.example.Api"]


# --- .properties -----------------------------------------------------------

def test_properties_keys_follow_java_syntax(tmp_path):
    path = _write(tmp_path / "app.properties", (
        "# comment\n"
        "! also a comment\n"
        "server.port=8080\n"
        "spring.datasource.url : jdbc:h2:mem\n"
        "long.value = first \\\n"
        "    second\n"
        "key\\ with\\ spaces=1\n"
        "bare.key\n"
    ))
    result = extract_properties(path)
    assert _labels(result) == {
        "app.properties", "server.port", "spring.datasource.url",
        "long.value", "key with spaces", "bare.key",
    }
    lines = {n["label"]: n["source_location"] for n in result["nodes"]}
    assert lines["server.port"] == "L3"
    assert lines["key with spaces"] == "L7"
    assert ("app.properties", "server.port") in _edges(result, "contains")


def test_properties_continuation_is_not_a_key(tmp_path):
    # The continued line `second` must not be read as a key of its own.
    result = extract_properties(_write(tmp_path / "a.properties", "a=first \\\nsecond\nb=2\n"))
    assert _labels(result) == {"a.properties", "a", "b"}


def test_properties_cap_bounds_output(tmp_path):
    body = "".join(f"k{i}=v\n" for i in range(2000))
    result = extract_properties(_write(tmp_path / "messages.properties", body))
    assert len(result["nodes"]) <= 501


def test_properties_escapes_decode_like_java(tmp_path):
    # Properties.load decodes \t \n \r \f and \uXXXX; other escapes drop the backslash.
    path = _write(tmp_path / "e.properties", "\\u0041pp=1\nx\\ty=2\nq\\:r=3\n")
    assert _labels(extract_properties(path)) == {"e.properties", "App", "x\ty", "q:r"}


def test_properties_only_java_line_breaks_split_lines(tmp_path):
    # \f is whitespace and \u2028 an ordinary character, not line breaks.
    path = _write(tmp_path / "b.properties", "a=1\u2028b=2\r\n\fc=3\rd=4\n")
    result = extract_properties(path)
    assert _labels(result) == {"b.properties", "a", "c", "d"}
    lines = {n["label"]: n["source_location"] for n in result["nodes"]}
    assert lines["c"] == "L2" and lines["d"] == "L3"


def test_properties_keys_that_normalize_alike_stay_distinct(tmp_path):
    # `a.b`, `a_b` and `a-b` share a normalized id; none may be dropped, and
    # a key named like the file must not take over the file node.
    path = _write(tmp_path / "c.properties", "a.b=1\na_b=2\na-b=3\na.b=4\nproperties=5\n")
    result = extract_properties(path)
    labels = [n["label"] for n in result["nodes"]]
    assert sorted(labels) == sorted(["c.properties", "a.b", "a_b", "a-b", "properties"])
    assert len({n["id"] for n in result["nodes"]}) == len(labels)


# --- .toml -----------------------------------------------------------------

def test_toml_tables_and_keys(tmp_path):
    path = _write(tmp_path / "host.toml", (
        'title = "x"\n'
        "\n"
        "[server]\n"
        "port = 80\n"
        "\n"
        "[[plugins]]\n"
        'name = "a"\n'
    ))
    result = extract_toml(path)
    assert "error" not in result
    assert {"host.toml", "title", "server", "port", "plugins", "name"} <= _labels(result)
    contains = _edges(result, "contains")
    assert ("server", "port") in contains
    assert ("plugins", "name") in contains
    lines = {n["label"]: n["source_location"] for n in result["nodes"]}
    assert lines["server"] == "L3"
    assert lines["port"] == "L4"


def test_toml_same_key_under_two_tables_stays_distinct(tmp_path):
    result = extract_toml(_write(tmp_path / "c.toml", "[a]\nname = 1\n[b]\nname = 2\n"))
    names = [n for n in result["nodes"] if n["label"] == "name"]
    assert len(names) == 2


def test_toml_parse_error_is_skipped_not_failed(tmp_path):
    # The same bytes always fail the same way; an `error` would re-queue the
    # file on every run (#2879).
    result = extract_toml(_write(tmp_path / "bad.toml", "[unclosed\n"))
    assert result["nodes"] == [] and "error" not in result
    assert result["skipped"].startswith("not valid toml")


def test_toml_keys_that_normalize_alike_stay_distinct(tmp_path):
    result = extract_toml(_write(tmp_path / "k.toml", 'a-b = 1\na_b = 2\n"a.b" = 3\ntoml = 4\n'))
    labels = [n["label"] for n in result["nodes"]]
    assert sorted(labels) == sorted(["k.toml", "a-b", "a_b", "a.b", "toml"])
    assert len({n["id"] for n in result["nodes"]}) == len(labels)


def test_toml_lines_for_inline_tables_and_implicit_tables(tmp_path):
    path = _write(tmp_path / "l.toml", (
        "[tool.lint]\n"                                # L1 defines `tool` implicitly
        "select = [\"E\"]\n"
        "deps = [\n"
        "  { name = \"a\", version = \"1\" },\n"    # L4
        "]\n"
        "point = { x = 1, y = 2 }\n"                   # L6
    ))
    lines = {n["label"]: n["source_location"] for n in extract_toml(path)["nodes"]}
    assert lines["tool"] == "L1" and lines["lint"] == "L1"
    assert lines["name"] == "L4" and lines["version"] == "L4"
    assert lines["x"] == "L6" and lines["y"] == "L6"


# --- Dockerfile ------------------------------------------------------------

def test_dockerfile_stages_base_images_and_copy_from(tmp_path):
    path = _write(tmp_path / "Dockerfile", (
        "# syntax=docker/dockerfile:1\n"
        "FROM --platform=$BUILDPLATFORM node:20 AS build\n"
        "RUN npm ci && \\\n"
        "    npm run build\n"
        "FROM build AS test\n"
        "FROM nginx:1.27\n"
        "COPY --from=build /app/dist /usr/share/nginx/html\n"
        "COPY --from=busybox:1.36 /bin/sh /bin/sh\n"
    ))
    result = extract_dockerfile(path)
    assert {"Dockerfile", "build", "test", "stage 2", "node:20", "nginx:1.27", "busybox:1.36"} == _labels(result)
    deps = _edges(result, "depends_on")
    assert ("build", "node:20") in deps
    assert ("test", "build") in deps  # FROM an earlier stage, not an image
    assert ("stage 2", "build") in deps  # COPY --from
    assert ("stage 2", "busybox:1.36") in deps
    assert ("Dockerfile", "build") in _edges(result, "contains")


def test_dockerfile_image_ids_are_namespaced(tmp_path):
    # An image named like a code symbol must not share that symbol's id.
    result = extract_dockerfile(_write(tmp_path / "Dockerfile", "FROM python\n"))
    image = next(n for n in result["nodes"] if n["label"] == "python")
    assert image["id"] != "python" and image["file_type"] == "concept"


def test_dockerfile_escape_directive(tmp_path):
    path = _write(tmp_path / "Dockerfile", (
        "# escape=`\n"
        "FROM mcr.microsoft.com/windows/servercore AS base\n"
        "RUN dir `\n"
        "    c:\\\n"
        "FROM base\n"
    ))
    assert ("stage 1", "base") in _edges(extract_dockerfile(path), "depends_on")


def test_dockerfile_heredoc_body_is_not_instructions(tmp_path):
    path = _write(tmp_path / "Dockerfile", (
        "FROM alpine AS base\n"
        "RUN <<EOF\n"
        "FROM not-a-stage AS nope\n"
        "EOF\n"
        "COPY <<-\"A\" <<B /dst/\n"
        "\tFROM also-not-a-stage\n"
        "\tA\n"
        "FROM still-not\n"
        "B\n"
        "FROM base AS final\n"
    ))
    result = extract_dockerfile(path)
    assert _labels(result) == {"Dockerfile", "base", "alpine", "final"}
    assert ("final", "base") in _edges(result, "depends_on")


def test_dockerfile_escape_directive_only_counts_at_the_top(tmp_path):
    # A plain comment ends the directive block, so this `escape=` is a comment
    # and the backtick is not a line continuation.
    path = _write(tmp_path / "Dockerfile", (
        "# hello\n"
        "# escape=`\n"
        "FROM alpine AS a `\n"
        "FROM busybox AS b\n"
    ))
    assert {"a", "b"} <= _labels(extract_dockerfile(path))


def test_dockerfile_stage_names_that_normalize_alike_stay_distinct(tmp_path):
    path = _write(tmp_path / "Dockerfile", "FROM alpine AS a.b\nFROM alpine AS a-b\nCOPY --from=a.b /x /y\n")
    result = extract_dockerfile(path)
    assert [n["label"] for n in result["nodes"]].count("alpine") == 1
    assert ("a-b", "a.b") in _edges(result, "depends_on")
    assert len({n["id"] for n in result["nodes"]}) == len(result["nodes"])


# --- META-INF/services -----------------------------------------------------

def test_spi_links_service_and_providers(tmp_path):
    path = _write(tmp_path / "META-INF/services/com.example.Api", (
        "# providers\n"
        "com.example.impl.FastApi\n"
        "\n"
        "com.example.impl.Outer$Inner  # nested\n"
        "not a class name\n"
    ))
    result = extract_java_spi(path)
    refs = {(e["context"], next(n["label"] for n in result["nodes"] if n["id"] == e["target"]))
            for e in result["edges"]}
    assert refs == {
        ("spi_service", "com.example.Api"),
        ("spi_provider", "com.example.impl.FastApi"),
        ("spi_provider", "com.example.impl.Outer.Inner"),
    }


def test_spi_resolves_to_java_definitions(tmp_path):
    _write(tmp_path / "src/com/example/Api.java", "package com.example;\npublic interface Api {}\n")
    _write(tmp_path / "src/com/example/Impl.java",
           "package com.example;\npublic class Impl implements Api {}\n")
    spi = _write(tmp_path / "res/META-INF/services/com.example.Api",
                 "com.example.Impl\norg.vendor.External\n")
    paths = sorted(tmp_path.rglob("*.java")) + [spi]
    result = extract(paths, cache_root=tmp_path)
    by_id = {n["id"]: n for n in result["nodes"]}
    targets: dict[str, list[dict]] = {}
    for e in result["edges"]:
        if e.get("context", "").startswith("spi_"):
            targets.setdefault(e["context"], []).append(by_id[e["target"]])
    assert [n["label"] for n in targets["spi_service"]] == ["Api"]
    assert targets["spi_service"][0]["source_file"].endswith("Api.java")
    providers = {n["label"]: n["source_file"] for n in targets["spi_provider"]}
    assert providers["Impl"].endswith("Impl.java")
    assert providers["org.vendor.External"] == ""  # external stays on its stub


# --- .xml ------------------------------------------------------------------

def test_xml_identified_elements_and_class_references(tmp_path):
    path = _write(tmp_path / "META-INF/plugin.xml", (
        "<idea-plugin>\n"
        "  <id>com.example.myplugin</id>\n"
        "  <extensions defaultExtensionNs=\"com.intellij\">\n"
        "    <applicationService serviceImplementation=\"com.example.Service\"/>\n"
        "  </extensions>\n"
        "  <actions>\n"
        "    <action id=\"Example.Run\" class=\"com.example.RunAction\" text=\"Run\"/>\n"
        "  </actions>\n"
        "</idea-plugin>\n"
    ))
    result = extract_xml(path)
    assert {"plugin.xml", "idea-plugin", "Example.Run"} <= _labels(result)
    refs = _edges(result, "references")
    assert ("idea-plugin", "com.example.Service") in refs
    assert ("Example.Run", "com.example.RunAction") in refs
    # A plugin id and an action id are not class names.
    assert "com.example.myplugin" not in {t for _, t in refs}
    assert ("idea-plugin", "Example.Run") in _edges(result, "contains")


def test_xml_leaf_text_class_reference(tmp_path):
    path = _write(tmp_path / "web.xml", (
        "<web-app xmlns=\"https://jakarta.ee/xml/ns/jakartaee\">\n"
        "  <listener><listener-class>com.example.web.StartupListener</listener-class></listener>\n"
        "</web-app>\n"
    ))
    assert ("web-app", "com.example.web.StartupListener") in _edges(extract_xml(path), "references")


def test_xml_entity_declarations_are_refused(tmp_path):
    path = _write(tmp_path / "bomb.xml", (
        "<?xml version=\"1.0\"?>\n"
        "<!DOCTYPE lolz [<!ENTITY lol \"lol\"><!ENTITY lol2 \"&lol;&lol;\">]>\n"
        "<lolz>&lol2;</lolz>\n"
    ))
    result = extract_xml(path)
    assert result["nodes"] == [] and "error" not in result
    assert "entity" in result["skipped"]


@pytest.mark.parametrize("body", ["<a><b></a>", "", "{{ template }}"])
def test_xml_that_is_not_well_formed_is_skipped_not_failed(tmp_path, body):
    result = extract_xml(_write(tmp_path / "bad.xml", body))
    assert result["nodes"] == [] and "error" not in result
    assert result["skipped"].startswith("not well-formed xml")


def test_xml_cap_bounds_output(tmp_path):
    body = "<root>" + "".join(f'<item id="i{i}"/>' for i in range(2000)) + "</root>"
    result = extract_xml(_write(tmp_path / "data.xml", body))
    assert len(result["nodes"]) <= 502


def test_xml_nodes_carry_their_line(tmp_path):
    path = _write(tmp_path / "beans.xml", (
        "<?xml version=\"1.0\"?>\n"
        "<beans>\n"
        "  <!-- a comment -->\n"
        "  <bean id=\"one\" class=\"com.example.One\"/>\n"
        "  <bean id=\"two\"\n"
        "        class=\"com.example.Two\"/>\n"
        "</beans>\n"
    ))
    result = extract_xml(path)
    lines = {n["label"]: n["source_location"] for n in result["nodes"] if n["source_file"]}
    assert lines == {"beans.xml": "L1", "beans": "L2", "one": "L4", "two": "L5"}
    ref_lines = {e["source_location"] for e in result["edges"] if e["relation"] == "references"}
    assert ref_lines == {"L4", "L5"}


def test_xml_ids_that_normalize_alike_stay_distinct(tmp_path):
    path = _write(tmp_path / "x.xml", '<r><a id="b.c"/><a id="b_c"/><a id="b.c"/></r>')
    result = extract_xml(path)
    assert sorted(n["label"] for n in result["nodes"]) == sorted(["x.xml", "r", "b.c", "b_c"])
    assert len(_edges(result, "contains")) == 3  # file->r, r->b.c, r->b_c (no duplicate)


# --- watch -----------------------------------------------------------------

@pytest.mark.parametrize("rel", ["Dockerfile", "META-INF/services/com.example.Api"])
def test_watch_rebuilds_on_a_name_routed_change(tmp_path, monkeypatch, rel):
    # A suffix-only filter dropped these events, so the graph never saw the edit.
    from tests.test_language_override_lifecycle import drive_watch, graph_labels

    events = pytest.importorskip("watchdog.events")
    source = tmp_path / rel
    source.parent.mkdir(parents=True, exist_ok=True)
    body = "FROM alpine AS watched\n" if rel == "Dockerfile" else "com.example.Watched\n"
    expected = "watched" if rel == "Dockerfile" else "com.example.Watched"

    def change():
        source.write_text(body)
        return events.FileModifiedEvent(str(source))

    drive_watch(tmp_path, monkeypatch, [change])
    assert expected in graph_labels(tmp_path)
    assert not (tmp_path / "graphify-out" / "needs_update").exists()


# --- review findings -------------------------------------------------------

@pytest.mark.parametrize("name", ["dockerfile.go", "Dockerfile.py", "Dockerfile.sh", "Dockerfile.dockerignore"])
def test_source_files_named_like_dockerfiles_keep_their_own_extractor(tmp_path, name):
    from graphify.extract import extract_dockerfile as dockerfile_extractor

    path = _write(tmp_path / name, "package dockerfile\n")
    assert _get_extractor(path) is not dockerfile_extractor


def test_spi_directory_readme_stays_a_document(tmp_path):
    path = _write(tmp_path / "META-INF/services/README.md", "# Providers\n")
    assert classify_file(path) is FileType.DOCUMENT


def test_utf16_entity_bomb_is_refused(tmp_path):
    # A byte search for `<!ENTITY` misses UTF-16, whose letters are NUL-separated.
    body = (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        '<!DOCTYPE r [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>\n'
        '<r><item id="&b;"/></r>\n'
    )
    path = tmp_path / "bomb.xml"
    path.write_bytes(body.encode("utf-16"))
    result = extract_xml(path)
    assert result["nodes"] == [] and "entity" in result["skipped"]


def test_xml_scopes_names_by_their_identified_ancestor(tmp_path):
    path = _write(tmp_path / "ctx.xml", (
        "<beans>\n"
        '  <bean id="a"><property name="ds"/></bean>\n'
        '  <bean id="b"><property name="ds"/></bean>\n'
        "</beans>\n"
    ))
    result = extract_xml(path)
    ds = [n for n in result["nodes"] if n["label"] == "ds"]
    assert len(ds) == 2  # one per bean, not a shared hub
    assert {("a", "ds"), ("b", "ds")} <= _edges(result, "contains")


def test_properties_latin1_keys_survive(tmp_path):
    path = tmp_path / "legacy.properties"
    path.write_bytes("größe=1\n".encode("iso-8859-1"))
    assert "größe" in _labels(extract_properties(path))


def test_resource_bundle_translations_and_android_variants_are_skipped(tmp_path):
    base = _write(tmp_path / "messages.properties", "welcome=Hi\n")
    assert _labels(extract_properties(base)) == {"messages.properties", "welcome"}
    for name in ("messages_de.properties", "messages_zh_TW.properties", "messages_es_419.properties"):
        result = extract_properties(_write(tmp_path / name, "welcome=x\n"))
        assert result["nodes"] == [] and result["skipped"] == "resource bundle translation", name
    # Not a language code, so an ordinary file.
    assert "url" in _labels(extract_properties(_write(tmp_path / "app_db.properties", "url=x\n")))
    strings = '<resources><string name="app">X</string></resources>'
    assert "app" in _labels(extract_xml(_write(tmp_path / "res/values/strings.xml", strings)))
    variant = extract_xml(_write(tmp_path / "res/values-fr/strings.xml", strings))
    assert variant["nodes"] == [] and variant["skipped"] == "android resource variant"


def test_dockerfile_global_args_blank_continuations_and_mounts(tmp_path):
    path = _write(tmp_path / "Dockerfile", (
        "ARG BASE=node:20\n"
        "ARG TAG\n"
        "FROM ${BASE} AS deps\n"
        "FROM alpine:${TAG} \\\n"
        "\n"
        "    AS final\n"
        "RUN --mount=type=cache,target=/c --mount=type=bind,from=deps,target=/d make\n"
    ))
    result = extract_dockerfile(path)
    assert {"node:20", "alpine:${TAG}", "deps", "final"} <= _labels(result)
    deps = _edges(result, "depends_on")
    assert ("deps", "node:20") in deps and ("final", "deps") in deps


def test_one_base_image_node_across_dockerfiles(tmp_path):
    a = _write(tmp_path / "a/Dockerfile", "FROM alpine:3\n")
    b = _write(tmp_path / "b/Dockerfile", "FROM alpine:3\n")
    from graphify.build import build_from_json

    result = extract([a, b], cache_root=tmp_path)
    # Not split per file by id-collision handling, so the build merges them.
    assert len({n["id"] for n in result["nodes"] if n["label"] == "alpine:3"}) == 1
    graph = build_from_json(result)
    image = [n for n, d in graph.nodes(data=True) if d.get("label") == "alpine:3"]
    assert len(image) == 1 and graph.degree(image[0]) == 2  # a stage from each file


def test_sibling_dockerfiles_and_spi_files_do_not_rename_each_other(tmp_path):
    def ids(paths):
        return {n["id"] for n in extract(paths, cache_root=tmp_path)["nodes"]}

    main = _write(tmp_path / "app/Dockerfile", "FROM alpine AS base\n")
    alone = ids([main])
    dev = _write(tmp_path / "app/Dockerfile.dev", "FROM alpine AS base\n")
    assert alone <= ids([main, dev])
    api = _write(tmp_path / "META-INF/services/com.example.Api", "com.example.A\n")
    spi_alone = ids([api])
    other = _write(tmp_path / "META-INF/services/com.example.Spi", "com.example.B\n")
    assert spi_alone <= ids([api, other])


def test_spi_stub_does_not_rename_a_root_level_java_class(tmp_path):
    # `com/example/Impl.java` at the repo root has the file id `com_example_impl`,
    # which a bare FQN stub id would collide with.
    _write(tmp_path / "com/example/Api.java", "package com.example;\npublic interface Api {}\n")
    _write(tmp_path / "com/example/Impl.java",
           "package com.example;\npublic class Impl implements Api {}\n")
    java = sorted(tmp_path.rglob("*.java"))
    before = {n["id"] for n in extract(java, cache_root=tmp_path)["nodes"]}
    spi = _write(tmp_path / "META-INF/services/com.example.Api", "com.example.Impl\n")
    result = extract(java + [spi], cache_root=tmp_path)
    assert before <= {n["id"] for n in result["nodes"]}
    by_id = {n["id"]: n for n in result["nodes"]}
    targets = {by_id[e["target"]]["source_file"] for e in result["edges"]
               if e.get("context") == "spi_provider"}
    assert len(targets) == 1 and next(iter(targets)).endswith("Impl.java")


def test_incremental_spi_change_resolves_against_unchanged_java(tmp_path):
    # Mirrors watch's incremental rebuild: only the SPI file is re-extracted and
    # the unchanged Java corpus arrives as resolution context (#2406).
    _write(tmp_path / "src/com/example/Api.java", "package com.example;\npublic interface Api {}\n")
    _write(tmp_path / "src/com/example/Impl.java",
           "package com.example;\npublic class Impl implements Api {}\n")
    spi = _write(tmp_path / "res/META-INF/services/com.example.Api", "com.example.Impl\n")
    java = sorted(tmp_path.rglob("*.java"))
    full = extract(java + [spi], cache_root=tmp_path)
    by_id = {n["id"]: n for n in full["nodes"]}

    def spi_targets(result, nodes_by_id):
        return sorted(nodes_by_id[e["target"]]["label"] for e in result["edges"]
                      if e.get("context", "").startswith("spi_"))

    assert spi_targets(full, by_id) == ["Api", "Impl"]
    context = [n for n in full["nodes"] if str(n.get("source_file", "")).endswith(".java")]
    context_edges = [e for e in full["edges"] if str(e.get("source_file", "")).endswith(".java")]
    incremental = extract([spi], cache_root=tmp_path, resolution_context_nodes=context,
                          resolution_context_edges=context_edges)
    resolved = {e["target"] for e in incremental["edges"] if e.get("context", "").startswith("spi_")}
    assert resolved == {e["target"] for e in full["edges"] if e.get("context", "").startswith("spi_")}


def test_dockerfile_cap_bounds_output(tmp_path):
    body = "".join(f"FROM img{i} AS s{i}\n" for i in range(2000))
    result = extract_dockerfile(_write(tmp_path / "Dockerfile", body))
    assert len(result["nodes"]) <= 1 + 2 * 500  # file + a stage and an image per FROM
