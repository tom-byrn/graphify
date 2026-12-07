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
const LOGICAL = process.env.VALUE ?? "fallback";
const RENAMED = 1;
const HOISTED = 2;
const internalScalar = 1;
function helper() {
  const localScalar = 2;
}
export { NUMBER, STRING, COUNTER };
export { LOGICAL, RENAMED as PUBLIC_NAME };
""",
        encoding="utf-8",
    )

    result = extract_js(source)
    by_label = {node["label"]: node for node in result["nodes"]}

    assert {"NUMBER", "STRING", "COUNTER", "LOGICAL", "RENAMED", "HOISTED"} <= set(by_label)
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


@pytest.mark.parametrize("suffix", [".js", ".ts"])
def test_clause_exported_alias_initializers_emit_no_node(tmp_path, suffix):
    # `const X = other` only renames a binding. Import resolution already
    # follows that chain to the real definition; a local node for X would
    # stand in front of it.
    source = tmp_path / f"aliases{suffix}"
    source.write_text(
        """
import * as ns from "./impl";
import { thing } from "./impl";
const PLAIN = thing;
const MEMBER = ns.member;
const COMPUTED = ns["member"];
const WRAPPED = (thing);
const REAL = 1;
export { PLAIN, MEMBER, COMPUTED, WRAPPED, REAL };
""",
        encoding="utf-8",
    )

    result = extract_js(source)
    labels = {node["label"] for node in result["nodes"]}

    assert "REAL" in labels
    assert not {"PLAIN", "MEMBER", "COMPUTED", "WRAPPED"} & labels


def test_clause_exported_alias_keeps_calls_on_the_real_definition(tmp_path):
    impl = tmp_path / "impl.ts"
    impl.write_text(
        """
export function fetchUser(id: string) { return id; }
export class Client { get() { return 1; } }
""",
        encoding="utf-8",
    )
    index = tmp_path / "index.ts"
    index.write_text(
        """
import { fetchUser as _fetchUser, Client as _Client } from "./impl";
const fetchUser = _fetchUser;
const Client = _Client;
export { fetchUser, Client };
export function load() { return fetchUser("1"); }
export function make() { return new Client(); }
""",
        encoding="utf-8",
    )
    app = tmp_path / "app.ts"
    app.write_text(
        """
import { fetchUser, Client } from "./index";
export function main() { new Client().get(); return fetchUser("x"); }
""",
        encoding="utf-8",
    )

    result = extract([impl, index, app], cache_root=tmp_path, parallel=False)
    by_id = {node["id"]: node for node in result["nodes"]}

    def callees(caller_label):
        return {
            (by_id[edge["target"]]["label"], by_id[edge["target"]]["source_file"].rsplit("/", 1)[-1])
            for edge in result["edges"]
            if edge["relation"] == "calls" and by_id[edge["source"]]["label"] == caller_label
        }

    assert ("fetchUser()", "impl.ts") in callees("main()")
    assert ("Client", "impl.ts") in callees("main()")
    assert callees("load()") == {("fetchUser()", "impl.ts")}
    assert callees("make()") == {("Client", "impl.ts")}


def test_type_only_and_next_line_reexport_clauses_export_no_local_value(tmp_path):
    # `export type { X }` and `export { type X }` export no value. A re-export
    # whose `from` sits on the next line parses as a bare clause followed by
    # stray statements, so it has to be recognised by what follows it.
    source = tmp_path / "barrel.ts"
    source.write_text(
        """
const TYPE_STATEMENT = 1;
const TYPE_SPECIFIER = 2;
const SHADOW = 3;
const REAL = 4;
export type { TYPE_STATEMENT };
export { type TYPE_SPECIFIER, REAL };
export { SHADOW }
from "./other";
""",
        encoding="utf-8",
    )

    result = extract_js(source)
    labels = {node["label"] for node in result["nodes"]}

    assert "REAL" in labels
    assert not {"TYPE_STATEMENT", "TYPE_SPECIFIER", "SHADOW"} & labels


@pytest.mark.parametrize(
    "type_declaration",
    [
        "type Version = typeof Version;",
        "interface Version { major: number }",
        "namespace Version { export type T = string; }",
        "export interface Version { major: number }",
    ],
)
def test_clause_exported_scalar_merged_with_a_type_keeps_the_type_node(tmp_path, type_declaration):
    # TypeScript merges a value and a type of one name into a single export.
    # The type already has a node; the scalar must not move it.
    def version_node(body):
        source = tmp_path / "version.ts"
        source.write_text(body, encoding="utf-8")
        nodes = [node for node in extract_js(source)["nodes"] if node["label"] == "Version"]
        assert len(nodes) == 1
        return nodes[0]

    type_only = version_node(f"\n\n{type_declaration}\n")
    merged = version_node(f'\nconst Version = "1.0";\n{type_declaration}\nexport {{ Version }};\n')

    assert merged == type_only
