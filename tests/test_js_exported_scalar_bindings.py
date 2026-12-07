from __future__ import annotations

import pytest

from graphify.extract import extract, extract_js


@pytest.mark.parametrize("suffix", [".js", ".ts"])
def test_exported_scalar_bindings_emit_nodes(tmp_path, suffix):
    source = tmp_path / f"constants{suffix}"
    source.write_text(
        """
export const NUMBER = 42;
export const STRING = "value";
export const BOOLEAN = true;
export const TEMPLATE = `value-${NUMBER}`;
export const MEMBER = process.env.VALUE;
export const LOGICAL = process.env.VALUE ?? "fallback";
export const TERNARY = BOOLEAN ? "yes" : "no";

const internalScalar = 1;
function helper() {
  const localScalar = 2;
}
""",
        encoding="utf-8",
    )

    result = extract_js(source)
    labels = {node["label"] for node in result["nodes"]}

    assert {
        "NUMBER",
        "STRING",
        "BOOLEAN",
        "TEMPLATE",
        "MEMBER",
        "LOGICAL",
        "TERNARY",
    } <= labels
    assert "internalScalar" not in labels
    assert "localScalar" not in labels


def test_exported_scalar_fix_skips_unsupported_binding_patterns(tmp_path):
    source = tmp_path / "patterns.ts"
    source.write_text(
        """
const config = { source: 1 };
const items = [1];
export const { source: renamed } = config;
export const [first] = items;
export const $ = 1;
export const _ = 2;
""",
        encoding="utf-8",
    )

    result = extract_js(source)
    labels = {node["label"] for node in result["nodes"]}

    assert "$" not in labels
    assert "_" not in labels
    assert not any("renamed" in label or "first" in label for label in labels)
    assert all(edge["source"] != edge["target"] for edge in result["edges"])


def test_exported_scalar_binding_satisfies_named_import_target(tmp_path):
    exporter = tmp_path / "constants.ts"
    exporter.write_text(
        """
export const A_PREFIX = process.env.A_PREFIX ?? "X>";
export const A_MAX = Number(process.env.A_MAX || 10);
""",
        encoding="utf-8",
    )
    importer = tmp_path / "consumer.ts"
    importer.write_text(
        'import { A_PREFIX, A_MAX } from "./constants";\n',
        encoding="utf-8",
    )

    result = extract(
        [exporter, importer],
        cache_root=tmp_path,
        parallel=False,
    )
    node_ids = {node["id"] for node in result["nodes"]}
    import_targets = {
        edge["target"]
        for edge in result["edges"]
        if edge["relation"] == "imports"
    }

    assert import_targets
    assert import_targets <= node_ids


# #2443: `const X = 1; export { X }` is the same module API as
# `export const X = 1`, but the declaration's parent is the program rather than
# an export_statement, so the scalar got no node and every named import of it
# pointed at a sourceless stub.


@pytest.mark.parametrize("suffix", [".js", ".ts"])
def test_clause_exported_scalar_bindings_emit_nodes(tmp_path, suffix):
    source = tmp_path / f"constants{suffix}"
    source.write_text(
        """
export { HOISTED };
const NUMBER = 42;
const STRING = "value";
let COUNTER = 0;
const MEMBER = process.env.VALUE;
const RENAMED = 1;
const HOISTED = 2;
const internalScalar = 1;
function helper() {
  const localScalar = 2;
}
export { NUMBER, STRING, COUNTER };
export { MEMBER, RENAMED as PUBLIC_NAME };
""",
        encoding="utf-8",
    )

    result = extract_js(source)
    by_label = {node["label"]: node for node in result["nodes"]}

    assert {"NUMBER", "STRING", "COUNTER", "MEMBER", "RENAMED", "HOISTED"} <= set(by_label)
    assert "internalScalar" not in by_label
    assert "localScalar" not in by_label
    assert by_label["NUMBER"]["source_location"] == "L3"
    assert all(edge["source"] != edge["target"] for edge in result["edges"])


def test_reexport_clause_does_not_export_a_same_named_local(tmp_path):
    # `export { X } from "./m"` forwards m's X; it never refers to the local
    # binding, so a local scalar of that name stays suppressed.
    source = tmp_path / "barrel.ts"
    source.write_text(
        """
const SHADOW = 1;
const $ = 2;
export { SHADOW } from "./other";
export { $ };
""",
        encoding="utf-8",
    )

    result = extract_js(source)
    labels = {node["label"] for node in result["nodes"]}

    assert "SHADOW" not in labels
    assert "$" not in labels


def test_clause_exported_scalar_binding_satisfies_named_import_target(tmp_path):
    exporter = tmp_path / "constants.ts"
    exporter.write_text(
        """
const CREDIT_RULES = { min: 1 };
const DISCLAIMER_SHORT = "Not financial advice";
const MAX = 3;
const LOCAL = 7;
export { CREDIT_RULES, DISCLAIMER_SHORT, MAX, LOCAL as PUBLIC };
""",
        encoding="utf-8",
    )
    importer = tmp_path / "consumer.ts"
    importer.write_text(
        'import { CREDIT_RULES, DISCLAIMER_SHORT, MAX, PUBLIC } from "./constants";\n',
        encoding="utf-8",
    )

    result = extract(
        [exporter, importer],
        cache_root=tmp_path,
        parallel=False,
    )
    sourced_labels = {
        node["id"]: node["label"] for node in result["nodes"] if node.get("source_file")
    }
    import_targets = {
        edge["target"]
        for edge in result["edges"]
        if edge["relation"] == "imports"
    }

    assert import_targets <= set(sourced_labels)
    # A renamed export (`LOCAL as PUBLIC`) lands on the local binding's node.
    assert {sourced_labels[target] for target in import_targets} == {
        "CREDIT_RULES", "DISCLAIMER_SHORT", "MAX", "LOCAL",
    }
