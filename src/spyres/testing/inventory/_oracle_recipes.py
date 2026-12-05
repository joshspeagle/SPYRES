# SPDX-License-Identifier: GPL-3.0-or-later
"""Declarative oracle recipe schema, TOML codec, and provenance gates.

Each ``*.toml`` manifest under ``benchmarks/fortran_mesa/recipes/`` defines a
clean-tree MESA ``26.4.1`` recipe whose ``id`` matches the filename stem.
``_oracle_provenance`` re-exports these symbols so existing callers work without
change while keeping recipe schema logic isolated from Rust call-graph parsing.
"""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import json
import pathlib
import re
import sys
import tomllib

REPO_REF_PREFIXES: tuple[str, ...] = (
    "benchmarks/fortran_mesa/",
    "benchmarks/module_hex/",
    "benchmarks/history_harness/reference_histories/",
    "benchmarks/history_harness/reference_artifacts/",
    "tests/fixtures/golden/",
)
_CRATE_DATA_RE = re.compile(r"^crates/spyres-[a-z0-9_-]+/tests/data/")

RECIPE_DIR_REL: str = "benchmarks/fortran_mesa/recipes/"
RECIPE_SCHEMA_VERSION: int = 1
VALID_RECIPE_KINDS: tuple[str, ...] = (
    "driver",
    "replay",
    "tap",
    "suite",
    "checksum",
)
VALID_MESA_VERSIONS: tuple[str, ...] = ("26.4.1", "r26.4.1")
EXPECTED_MESA_COMMIT_PREFIX: str = "c8c2026"

PROBE_MANIFEST_VERSION: int = 1
DEFAULT_PROBE_MANIFEST_REL: str = "benchmarks/fortran_mesa/replay/probes.toml"
VALID_PROBE_KINDS: tuple[str, ...] = ("kernel", "compare_only")
VALID_PROBE_FIELD_TYPES: tuple[str, ...] = (
    "i",
    "l",
    "s",
    "r",
    "a",
    "v",
    "iv",
    "sv",
)
VALID_PROBE_CONFIG_TYPES: tuple[str, ...] = ("i", "l", "r", "s")
VALID_PROBE_CALL_MODES: tuple[str, ...] = ("wrapper", "explicit")
VALID_PROBE_ELEMENT_LABEL_KINDS: tuple[str, ...] = ("named", "grouped")

# Bundles whose contents are MESA 26.4.1 output, with code markers that show
# a test loads them.
MESA_ORIGIN_BUNDLES: dict[str, tuple[str, ...]] = {
    "mesa_test_inputs": (
        "mesa_test_input",
        "require_mesa_test_input_path",
        "resolve_mesa_test_inputs_dir",
    ),
    "mesa_module_hex": ("module_hex",),
    "mesa_histories": ("mesa_histories", "histories"),
    "mesa_stepdumps": ("stepdump",),
    "mesa_stepdump_windows": ("stepdump_window",),
    "mesa_replay": ("replay",),
    "mesa_astero_tracks": ("astero_tracks", "astero-tracks"),
    "mesa_pulse_export": ("pulse_export",),
    "mesa_adipls_captures": ("adipls_captures", "ADIPLS_CAPTURES"),
}

_RECIPE_TOP_KEYS: frozenset[str] = frozenset({"schema_version", "recipe"})
_RECIPE_REQUIRED_STR_KEYS: tuple[str, ...] = (
    "id",
    "kind",
    "description",
    "mesa_version",
    "workdir",
)
_RECIPE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_MODULE_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_FORBIDDEN_RECIPE_TOKENS: tuple[str, ...] = (
    "/" + "home/",
    "/" + "mnt/",
    "/" + "tmp/",
    "." + "venvs",
    "file" + "://",
)


@dataclasses.dataclass(frozen=True)
class OracleRecipe:
    """Declarative recipe specification for regenerating MESA oracles."""

    schema_version: int
    id: str
    kind: str
    description: str
    modules: tuple[str, ...]
    mesa_version: str
    mesa_git_commit: str
    sdk_version: str
    math_backend: str
    workdir: str
    sources: tuple[str, ...]
    commands: tuple[str, ...]
    outputs: tuple[str, ...] = ()
    bundle_outputs: tuple[str, ...] = ()
    upstream_inputs: tuple[str, ...] = ()
    legacy_recipes: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    fflags: str = ""
    requires_mesa: bool = True
    pristine_mesa_safe: bool = True
    deterministic: bool = True
    probe_manifest: str = ""
    probe_families: tuple[str, ...] = ()


_RECIPE_KEYS: frozenset[str] = frozenset(
    f.name
    for f in dataclasses.fields(OracleRecipe)
    if f.name != "schema_version"
)


def is_safe_relpath(rel: str, *, allow_dot: bool = False) -> bool:
    """Return ``True`` when ``rel`` is a safe repository-relative POSIX path."""
    if not rel or "\\" in rel or rel.startswith("/"):
        return False
    if rel == ".":
        return allow_dot
    parts = pathlib.PurePosixPath(rel).parts
    return bool(parts) and ".." not in parts


def is_bundle_ref(ref: str) -> bool:
    """Return ``True`` for a ``<bundle>:<member>`` reference."""
    return ":" in ref and not ref.startswith(("/", "."))


def is_repo_ref_location(rel: str) -> bool:
    """Return ``True`` when ``rel`` lives under an allowed reference root."""
    return rel.startswith(REPO_REF_PREFIXES) or bool(_CRATE_DATA_RE.match(rel))


def _toml_quote(value: str) -> str:
    """Serialize a plain string as a basic TOML quoted literal."""
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _toml_str_array(key: str, values: tuple[str, ...]) -> list[str]:
    """Render ``key = [...]`` cleanly at 1 value inline or multiline."""
    if not values:
        return []
    if len(values) == 1:
        return [f"{key} = [{_toml_quote(values[0])}]"]
    lines = [f"{key} = ["]
    lines.extend(f"  {_toml_quote(val)}," for val in values)
    lines.append("]")
    return lines


def _as_str(
    table: dict[str, object],
    field_name: str,
    source: str,
    *,
    required: bool = False,
) -> str:
    """Extract and validate a string field from a TOML table."""
    raw = table.get(field_name)
    if raw is None:
        if required:
            raise ValueError(f"{source}: missing [recipe].{field_name}")
        return ""
    if not isinstance(raw, str):
        raise ValueError(f"{source}: [recipe].{field_name} must be a string")
    return raw


def _as_str_tuple(raw: object, field_name: str, source: str) -> tuple[str, ...]:
    """Extract and validate a list-of-strings field."""
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(v, str) for v in raw):
        raise ValueError(
            f"{source}: [recipe].{field_name} must be an array of strings"
        )
    return tuple(raw)


def _as_bool(raw: object, field_name: str, source: str, default: bool) -> bool:
    """Extract and validate a boolean field with a default."""
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise ValueError(f"{source}: [recipe].{field_name} must be a boolean")
    return raw


def _as_env_pairs(raw: object, source: str) -> tuple[tuple[str, str], ...]:
    """Extract and validate ``[recipe.env]`` key-value string pairs."""
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: [recipe.env] must be a table")
    pairs: list[tuple[str, str]] = []
    for key, val in sorted(raw.items()):
        if not isinstance(key, str) or not isinstance(val, str):
            raise ValueError(
                f"{source}: [recipe.env] keys and values must be strings"
            )
        pairs.append((key, val))
    return tuple(pairs)


def _build_recipe(
    schema_version: int, tbl: dict[str, object], source: str
) -> OracleRecipe:
    """Construct ``OracleRecipe`` from a validated ``[recipe]`` TOML table."""
    req = {
        key: _as_str(tbl, key, source, required=True)
        for key in _RECIPE_REQUIRED_STR_KEYS
    }
    return OracleRecipe(
        schema_version=schema_version,
        id=req["id"],
        kind=req["kind"],
        description=req["description"],
        modules=_as_str_tuple(tbl.get("modules"), "modules", source),
        mesa_version=req["mesa_version"],
        mesa_git_commit=_as_str(tbl, "mesa_git_commit", source),
        sdk_version=_as_str(tbl, "sdk_version", source),
        math_backend=_as_str(tbl, "math_backend", source),
        fflags=_as_str(tbl, "fflags", source),
        workdir=req["workdir"],
        sources=_as_str_tuple(tbl.get("sources"), "sources", source),
        commands=_as_str_tuple(tbl.get("commands"), "commands", source),
        outputs=_as_str_tuple(tbl.get("outputs"), "outputs", source),
        bundle_outputs=_as_str_tuple(
            tbl.get("bundle_outputs"), "bundle_outputs", source
        ),
        upstream_inputs=_as_str_tuple(
            tbl.get("upstream_inputs"), "upstream_inputs", source
        ),
        legacy_recipes=_as_str_tuple(
            tbl.get("legacy_recipes"), "legacy_recipes", source
        ),
        env=_as_env_pairs(tbl.get("env"), source),
        requires_mesa=_as_bool(
            tbl.get("requires_mesa"), "requires_mesa", source, True
        ),
        pristine_mesa_safe=_as_bool(
            tbl.get("pristine_mesa_safe"), "pristine_mesa_safe", source, True
        ),
        deterministic=_as_bool(
            tbl.get("deterministic"), "deterministic", source, True
        ),
        probe_manifest=_as_str(tbl, "probe_manifest", source),
        probe_families=_as_str_tuple(
            tbl.get("probe_families"), "probe_families", source
        ),
    )


def parse_recipe(text: str, *, source: str = "<recipe>") -> OracleRecipe:
    """Parse one declarative oracle recipe TOML specification.

    Args:
        text: Raw TOML content of the recipe file.
        source: Display label or path for error diagnostics.

    Returns:
        Parsed ``OracleRecipe`` instance.

    Raises:
        ValueError: If required fields are missing or malformed.
    """
    raw = tomllib.loads(text)
    unknown_top = sorted(set(raw.keys()) - _RECIPE_TOP_KEYS)
    if unknown_top:
        raise ValueError(f"{source}: unexpected top-level keys {unknown_top}")
    schema_raw = raw.get("schema_version")
    if isinstance(schema_raw, bool) or not isinstance(schema_raw, int):
        raise ValueError(f"{source}: schema_version must be an integer")
    tbl = raw.get("recipe")
    if not isinstance(tbl, dict):
        raise ValueError(f"{source}: missing [recipe] table")
    unknown_keys = sorted(set(tbl.keys()) - _RECIPE_KEYS)
    if unknown_keys:
        raise ValueError(f"{source}: unexpected [recipe] keys {unknown_keys}")
    return _build_recipe(schema_raw, tbl, source)


def _dump_bool(key: str, value: bool) -> str:
    """Format one TOML boolean assignment."""
    return f"{key} = {'true' if value else 'false'}"


def _dump_recipe_optional_fields(recipe: OracleRecipe) -> list[str]:
    """Render optional string metadata lines for ``dump_recipe``."""
    lines: list[str] = []
    for key, val in (
        ("mesa_git_commit", recipe.mesa_git_commit),
        ("sdk_version", recipe.sdk_version),
        ("math_backend", recipe.math_backend),
        ("fflags", recipe.fflags),
        ("probe_manifest", recipe.probe_manifest),
    ):
        if val:
            lines.append(f"{key} = {_toml_quote(val)}")
    return lines


def dump_recipe(recipe: OracleRecipe) -> str:
    """Serialize an ``OracleRecipe`` into canonical sorted TOML text."""
    lines: list[str] = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        "# Declarative MESA 26.4.1 oracle recipe.",
        "",
        f"schema_version = {recipe.schema_version}",
        "",
        "[recipe]",
        f"id = {_toml_quote(recipe.id)}",
        f"kind = {_toml_quote(recipe.kind)}",
        f"description = {_toml_quote(recipe.description)}",
        *_toml_str_array("modules", recipe.modules),
        f"mesa_version = {_toml_quote(recipe.mesa_version)}",
        *_dump_recipe_optional_fields(recipe),
        f"workdir = {_toml_quote(recipe.workdir)}",
        _dump_bool("requires_mesa", recipe.requires_mesa),
        _dump_bool("pristine_mesa_safe", recipe.pristine_mesa_safe),
        _dump_bool("deterministic", recipe.deterministic),
    ]
    for key in (
        "sources",
        "upstream_inputs",
        "legacy_recipes",
        "commands",
        "outputs",
        "bundle_outputs",
        "probe_families",
    ):
        lines.extend(_toml_str_array(key, getattr(recipe, key)))
    if recipe.env:
        lines.extend(["", "[recipe.env]"])
        for env_key, env_val in sorted(recipe.env):
            lines.append(f"{env_key} = {_toml_quote(env_val)}")
    lines.append("")
    return "\n".join(lines)


def _recipe_toolchain_errors(rel_path: str, recipe: OracleRecipe) -> list[str]:
    """Validate MESA version, SDK, math backend, and command fields."""
    errs: list[str] = []
    if recipe.mesa_version not in VALID_MESA_VERSIONS:
        errs.append(
            f"{rel_path}: mesa_version {recipe.mesa_version!r} must be one "
            f"of {VALID_MESA_VERSIONS}"
        )
    if recipe.mesa_git_commit and not recipe.mesa_git_commit.startswith(
        EXPECTED_MESA_COMMIT_PREFIX
    ):
        errs.append(
            f"{rel_path}: mesa_git_commit {recipe.mesa_git_commit!r} does "
            f"not start with {EXPECTED_MESA_COMMIT_PREFIX!r}"
        )
    if (
        recipe.requires_mesa
        and recipe.kind != "checksum"
        and not recipe.sdk_version.strip()
    ):
        errs.append(
            f"{rel_path}: sdk_version is required when requires_mesa=true"
        )
    if (
        recipe.kind in ("driver", "replay", "tap")
        and not recipe.math_backend.strip()
    ):
        errs.append(
            f"{rel_path}: math_backend is required for kind={recipe.kind!r}"
        )
    if not recipe.pristine_mesa_safe:
        errs.append(
            f"{rel_path}: pristine_mesa_safe must be true (never mutate "
            "$MESA_DIR)"
        )
    if not recipe.commands or any(not c.strip() for c in recipe.commands):
        errs.append(f"{rel_path}: commands must be a non-empty string list")
    return errs


def _recipe_metadata_errors(rel_path: str, recipe: OracleRecipe) -> list[str]:
    """Validate identity, modules, and toolchain metadata of ``recipe``."""
    errs: list[str] = []
    if recipe.schema_version != RECIPE_SCHEMA_VERSION:
        errs.append(
            f"{rel_path}: unsupported schema_version "
            f"{recipe.schema_version!r}; expected {RECIPE_SCHEMA_VERSION}"
        )
    if not _RECIPE_ID_RE.match(recipe.id):
        errs.append(f"{rel_path}: invalid recipe id {recipe.id!r}")
    elif rel_path.endswith(".toml"):
        stem = pathlib.PurePosixPath(rel_path).stem
        if stem != recipe.id:
            errs.append(
                f"{rel_path}: recipe id {recipe.id!r} does not match "
                f"filename stem {stem!r}"
            )
    if recipe.kind not in VALID_RECIPE_KINDS:
        errs.append(
            f"{rel_path}: invalid kind {recipe.kind!r}; expected one of "
            f"{VALID_RECIPE_KINDS}"
        )
    if not recipe.description.strip():
        errs.append(f"{rel_path}: description must be non-empty")
    if not recipe.modules or any(
        not _MODULE_ID_RE.match(m) for m in recipe.modules
    ):
        errs.append(f"{rel_path}: modules must be non-empty module identifiers")
    errs.extend(_recipe_toolchain_errors(rel_path, recipe))
    return errs


def _recipe_hygiene_errors(rel_path: str, recipe: OracleRecipe) -> list[str]:
    """Reject leaked local machine paths inside declarative recipe strings."""
    fields: list[str] = [
        recipe.description,
        recipe.fflags,
        recipe.workdir,
        *recipe.sources,
        *recipe.commands,
        *recipe.outputs,
        *recipe.bundle_outputs,
        *recipe.upstream_inputs,
        *recipe.legacy_recipes,
        recipe.probe_manifest,
        *recipe.probe_families,
    ]
    for env_key, env_val in recipe.env:
        fields.extend((env_key, env_val))
    hits: set[str] = set()
    for text in fields:
        for tok in _FORBIDDEN_RECIPE_TOKENS:
            if tok in text:
                hits.add(tok)
    if not hits:
        return []
    return [f"{rel_path}: forbidden machine-path token(s): {sorted(hits)}"]


def _recipe_output_errors(
    repo_root: pathlib.Path,
    rel_path: str,
    recipe: OracleRecipe,
    *,
    check_outputs_exist: bool,
) -> list[str]:
    """Validate repository ``outputs`` and ``bundle_outputs`` entries."""
    errs: list[str] = []
    if not recipe.outputs and not recipe.bundle_outputs:
        errs.append(
            f"{rel_path}: recipe must declare outputs or bundle_outputs"
        )
    for out in recipe.outputs:
        if not is_safe_relpath(out):
            errs.append(f"{rel_path}: invalid output path {out!r}")
        elif not is_repo_ref_location(out):
            errs.append(
                f"{rel_path}: output {out!r} is outside allowed reference areas"
            )
        elif check_outputs_exist and not (repo_root / out).is_file():
            errs.append(f"{rel_path}: declared output {out!r} does not exist")
    for bout in recipe.bundle_outputs:
        if not is_bundle_ref(bout):
            errs.append(f"{rel_path}: invalid bundle output {bout!r}")
            continue
        bundle, member_pat = bout.split(":", 1)
        if bundle not in MESA_ORIGIN_BUNDLES:
            errs.append(
                f"{rel_path}: bundle {bundle!r} is not a MESA-origin bundle"
            )
        elif not member_pat.strip():
            errs.append(
                f"{rel_path}: bundle output {bout!r} has empty member pattern"
            )
    return errs


def _recipe_path_errors(
    repo_root: pathlib.Path,
    rel_path: str,
    recipe: OracleRecipe,
    *,
    check_outputs_exist: bool,
) -> list[str]:
    """Validate ``workdir``, ``sources``, ``legacy_recipes``, and outputs."""
    errs: list[str] = []
    if not is_safe_relpath(recipe.workdir, allow_dot=True):
        errs.append(f"{rel_path}: invalid workdir {recipe.workdir!r}")
    elif not (repo_root / recipe.workdir).is_dir():
        errs.append(
            f"{rel_path}: workdir {recipe.workdir!r} is not a directory"
        )
    if not recipe.sources:
        errs.append(f"{rel_path}: sources must name at least one repo file")
    for src in recipe.sources:
        if not is_safe_relpath(src):
            errs.append(f"{rel_path}: invalid source path {src!r}")
        elif not (repo_root / src).is_file():
            errs.append(f"{rel_path}: missing source file {src!r}")
    for leg in recipe.legacy_recipes:
        if not is_safe_relpath(leg):
            errs.append(f"{rel_path}: invalid legacy_recipes path {leg!r}")
        elif not (repo_root / leg).exists():
            errs.append(f"{rel_path}: missing legacy recipe {leg!r}")
    for up_in in recipe.upstream_inputs:
        if not is_safe_relpath(up_in):
            errs.append(f"{rel_path}: invalid upstream_inputs path {up_in!r}")
    errs.extend(
        _recipe_output_errors(
            repo_root,
            rel_path,
            recipe,
            check_outputs_exist=check_outputs_exist,
        )
    )
    return errs


def _is_int(val: object) -> bool:
    """Return ``True`` when ``val`` is an ``int`` (excluding ``bool``)."""
    return isinstance(val, int) and not isinstance(val, bool)


def _collect_forbidden_tokens(obj: object, hits: set[str]) -> None:
    """Collect forbidden machine-path tokens recursively from parsed TOML."""
    if isinstance(obj, str):
        for tok in _FORBIDDEN_RECIPE_TOKENS:
            if tok in obj:
                hits.add(tok)
    elif isinstance(obj, dict):
        for key, val in obj.items():
            _collect_forbidden_tokens(key, hits)
            _collect_forbidden_tokens(val, hits)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_forbidden_tokens(item, hits)


def _parse_probe_schema_tokens(
    raw: str, label: str, allowed_types: tuple[str, ...]
) -> tuple[list[str], list[str]]:
    """Parse ``name:type`` whitespace tokens and return ``(names, errors)``."""
    names: list[str] = []
    seen: set[str] = set()
    errs: list[str] = []
    for tok in raw.split():
        if ":" not in tok:
            errs.append(f"{label}: token {tok!r} must use '<name>:<type>'")
            continue
        name, ty = tok.split(":", 1)
        if not name:
            errs.append(f"{label}: empty field name in {tok!r}")
        elif name in seen:
            errs.append(f"{label}: duplicate field {name!r}")
        else:
            seen.add(name)
            names.append(name)
        if ty not in allowed_types:
            errs.append(
                f"{label}: unsupported field type {ty!r} in {tok!r}; "
                f"expected one of {allowed_types}"
            )
    if not names and not errs:
        errs.append(f"{label}: schema must not be empty")
    return names, errs


def _validate_probe_header(data: dict[str, object], source: str) -> list[str]:
    """Validate top-level fields of a ``probes.toml`` manifest."""
    errs: list[str] = []
    ver = data.get("version")
    if not _is_int(ver) or ver != PROBE_MANIFEST_VERSION:
        errs.append(
            f"{source}: version must be {PROBE_MANIFEST_VERSION}, got {ver!r}"
        )
    marker = data.get("marker")
    if not isinstance(marker, str) or not marker.strip():
        errs.append(f"{source}: marker must be a non-empty string")
    context = data.get("context")
    if not isinstance(context, str) or not context.strip():
        errs.append(f"{source}: context must be a non-empty schema string")
    else:
        _, ctx_errs = _parse_probe_schema_tokens(
            context, f"{source}: context", VALID_PROBE_FIELD_TYPES
        )
        errs.extend(ctx_errs)
    key_fields = data.get("key_fields")
    if (
        not isinstance(key_fields, list)
        or not key_fields
        or not all(isinstance(k, str) and k.strip() for k in key_fields)
    ):
        errs.append(f"{source}: key_fields must be a non-empty string list")
    max_len = data.get("max_line_len")
    if (
        not isinstance(max_len, int)
        or isinstance(max_len, bool)
        or max_len <= 0
    ):
        errs.append(f"{source}: max_line_len must be a positive integer")
    probes = data.get("probes")
    if not isinstance(probes, list) or not probes:
        errs.append(f"{source}: manifest must define non-empty [[probes]]")
    return errs


def _validate_probe_config(cfg: object, label: str) -> list[str]:
    """Validate optional ``[probes.config]`` field specifications."""
    if not isinstance(cfg, dict):
        return [f"{label}.config: must be a table"]
    fields = cfg.get("fields")
    if not isinstance(fields, list):
        return [f"{label}.config: fields must be an array of tables"]
    errs: list[str] = []
    for idx, item in enumerate(fields):
        flab = f"{label}.config.fields[{idx}]"
        if not isinstance(item, dict):
            errs.append(f"{flab}: must be a table")
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            errs.append(f"{flab}: name must be a non-empty string")
        ty = item.get("type")
        if ty not in VALID_PROBE_CONFIG_TYPES:
            errs.append(f"{flab}: invalid config type {ty!r}")
        if "count" in item:
            cnt = item["count"]
            if not isinstance(cnt, int) or isinstance(cnt, bool) or cnt <= 0:
                errs.append(f"{flab}: count must be a positive integer")
    return errs


def _validate_probe_element_labels(raw_labels: object, label: str) -> list[str]:
    """Validate optional ``[probes.element_labels]`` tables."""
    if not isinstance(raw_labels, dict):
        return [f"{label}.element_labels: must be a table"]
    errs: list[str] = []
    for fname, spec in sorted(raw_labels.items()):
        elab = f"{label}.element_labels.{fname}"
        if not isinstance(spec, dict):
            errs.append(f"{elab}: must be a table")
            continue
        kind = spec.get("kind")
        if kind not in VALID_PROBE_ELEMENT_LABEL_KINDS:
            errs.append(f"{elab}: invalid kind {kind!r}")
            continue
        if kind == "named":
            names = spec.get("names")
            if (
                not isinstance(names, list)
                or not names
                or not all(isinstance(n, str) and n.strip() for n in names)
            ):
                errs.append(f"{elab}: named labels require non-empty names")
        else:
            groups = spec.get("groups")
            glabel = spec.get("group_label")
            if (
                not isinstance(groups, list)
                or not groups
                or not all(isinstance(g, str) and g.strip() for g in groups)
            ):
                errs.append(f"{elab}: grouped labels require non-empty groups")
            if not isinstance(glabel, str) or not glabel.strip():
                errs.append(
                    f"{elab}: grouped labels require non-empty group_label"
                )
    return errs


def _validate_probe_fortran(raw_ftn: object, label: str) -> list[str]:
    """Validate optional ``[probes.fortran]`` overlay metadata."""
    if not isinstance(raw_ftn, dict):
        return [f"{label}.fortran: must be a table"]
    errs: list[str] = []
    ftn_file = raw_ftn.get("file")
    if not isinstance(ftn_file, str) or not is_safe_relpath(ftn_file):
        errs.append(f"{label}.fortran: file must be a safe relative path")
    sub = raw_ftn.get("subroutine")
    if not isinstance(sub, str) or not sub.strip():
        errs.append(f"{label}.fortran: subroutine must be a non-empty string")
    mode = raw_ftn.get("call_mode")
    if mode not in VALID_PROBE_CALL_MODES:
        errs.append(f"{label}.fortran: invalid call_mode {mode!r}")
    sites = raw_ftn.get("sites")
    if not isinstance(sites, list) or not sites:
        errs.append(f"{label}.fortran: sites must be a non-empty list")
        return errs
    for idx, site in enumerate(sites):
        if not isinstance(site, dict) or not _is_int(site.get("id")):
            errs.append(f"{label}.fortran.sites[{idx}]: id must be an integer")
    return errs


def _validate_probe_schema_fields(
    entry: dict[str, object], plab: str
) -> list[str]:
    """Validate ``schema`` and ``key_fields`` consistency for one probe."""
    errs: list[str] = []
    schema_raw = entry.get("schema")
    field_names: list[str] = []
    if not isinstance(schema_raw, str) or not schema_raw.strip():
        errs.append(f"{plab}: schema must be a non-empty string")
    else:
        field_names, s_errs = _parse_probe_schema_tokens(
            schema_raw, f"{plab} schema", VALID_PROBE_FIELD_TYPES
        )
        errs.extend(s_errs)
    key_fields = entry.get("key_fields")
    if (
        not isinstance(key_fields, list)
        or not key_fields
        or not all(isinstance(k, str) and k.strip() for k in key_fields)
    ):
        errs.append(f"{plab}: key_fields must be a non-empty string list")
    elif field_names:
        missing = [k for k in key_fields if k not in field_names]
        if missing:
            errs.append(f"{plab}: key_fields {missing} missing from schema")
    return errs


def _validate_probe_entry(
    entry: object, idx: int, source: str, seen: set[str]
) -> tuple[str | None, list[str]]:
    """Validate one ``[[probes]]`` entry and return ``(family, errors)``."""
    plab = f"{source}: probes[{idx}]"
    if not isinstance(entry, dict):
        return None, [f"{plab}: must be a table"]
    errs: list[str] = []
    family = entry.get("family")
    if not isinstance(family, str) or not family.strip():
        errs.append(f"{plab}: family must be a non-empty string")
        fam_out: str | None = None
    elif family in seen:
        errs.append(f"{plab}: duplicate family {family!r}")
        fam_out = None
    else:
        seen.add(family)
        fam_out = family
        plab = f"{source}: probe {family!r}"
    if entry.get("kind") not in VALID_PROBE_KINDS:
        errs.append(f"{plab}: invalid kind {entry.get('kind')!r}")
    rank = entry.get("rank")
    if (
        not isinstance(rank, int)
        or isinstance(rank, bool)
        or not (0 <= rank <= 255)
    ):
        errs.append(f"{plab}: rank must be an integer in 0..255")
    errs.extend(_validate_probe_schema_fields(entry, plab))
    if "config" in entry:
        errs.extend(_validate_probe_config(entry["config"], plab))
    if "element_labels" in entry:
        errs.extend(
            _validate_probe_element_labels(entry["element_labels"], plab)
        )
    if "fortran" in entry:
        errs.extend(_validate_probe_fortran(entry["fortran"], plab))
    return fam_out, errs


def validate_probe_manifest(
    text: str, *, source: str = "<probes>"
) -> tuple[frozenset[str], list[str]]:
    """Validate a declarative ``probes.toml`` record/replay manifest.

    Args:
        text: Raw TOML content of the probe manifest.
        source: Display label or path for diagnostics.

    Returns:
        Pair ``(families, errors)`` containing parsed family names and any
        validation error messages.
    """
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return frozenset(), [f"{source}: {exc}"]
    hits: set[str] = set()
    _collect_forbidden_tokens(data, hits)
    errs = _validate_probe_header(data, source)
    if hits:
        errs.append(
            f"{source}: forbidden machine-path token(s): {sorted(hits)}"
        )
    families: set[str] = set()
    raw_probes = data.get("probes")
    if isinstance(raw_probes, list):
        for idx, entry in enumerate(raw_probes):
            fam, p_errs = _validate_probe_entry(entry, idx, source, families)
            del fam
            errs.extend(p_errs)
    return frozenset(families), errs


def _recipe_probe_errors(
    repo_root: pathlib.Path, rel_path: str, recipe: OracleRecipe
) -> list[str]:
    """Validate optional ``probe_manifest`` and ``probe_families`` linkage."""
    if not recipe.probe_manifest and not recipe.probe_families:
        return []
    errs: list[str] = []
    if recipe.kind != "replay":
        errs.append(
            f"{rel_path}: probe_manifest/probe_families require kind='replay'"
        )
    if recipe.probe_families and not recipe.probe_manifest:
        errs.append(f"{rel_path}: probe_families requires probe_manifest")
        return errs
    if not is_safe_relpath(recipe.probe_manifest) or not (
        recipe.probe_manifest.endswith(".toml")
    ):
        errs.append(
            f"{rel_path}: invalid probe_manifest path {recipe.probe_manifest!r}"
        )
        return errs
    pm_path = repo_root / recipe.probe_manifest
    if not pm_path.is_file():
        errs.append(
            f"{rel_path}: missing probe_manifest {recipe.probe_manifest!r}"
        )
        return errs
    families, pm_errs = validate_probe_manifest(
        pm_path.read_text(encoding="utf-8"), source=recipe.probe_manifest
    )
    errs.extend(f"{rel_path}: {err}" for err in pm_errs)
    missing = [f for f in recipe.probe_families if f not in families]
    if missing:
        errs.append(
            f"{rel_path}: probe_families {missing} missing from "
            f"{recipe.probe_manifest!r}"
        )
    return errs


def validate_recipe(
    repo_root: pathlib.Path,
    rel_path: str,
    recipe: OracleRecipe,
    *,
    check_outputs_exist: bool = True,
) -> list[str]:
    """Validate one parsed ``OracleRecipe`` against repository invariants."""
    return [
        *_recipe_metadata_errors(rel_path, recipe),
        *_recipe_hygiene_errors(rel_path, recipe),
        *_recipe_path_errors(
            repo_root,
            rel_path,
            recipe,
            check_outputs_exist=check_outputs_exist,
        ),
        *_recipe_probe_errors(repo_root, rel_path, recipe),
    ]


def recipe_covers_reference(recipe: OracleRecipe, reference: str) -> bool:
    """Return whether ``recipe`` declares ``reference`` among its outputs.

    Args:
        recipe: Parsed declarative recipe.
        reference: Repository reference path or ``<bundle>:<member>`` string.

    Returns:
        ``True`` when ``reference`` matches ``recipe.outputs`` or
        ``recipe.bundle_outputs``.
    """
    if is_bundle_ref(reference):
        return any(
            reference == pat or fnmatch.fnmatchcase(reference, pat)
            for pat in recipe.bundle_outputs
        )
    return reference in recipe.outputs


def recipes_for_reference(
    recipes: dict[str, OracleRecipe], reference: str
) -> tuple[OracleRecipe, ...]:
    """Return loaded recipes whose declared outputs cover ``reference``."""
    return tuple(
        recipe
        for _, recipe in sorted(recipes.items())
        if recipe_covers_reference(recipe, reference)
    )


def _load_recipes_with_paths(
    repo_root: pathlib.Path, rel_dir: str
) -> tuple[dict[str, tuple[str, OracleRecipe]], list[str]]:
    """Load ``*.toml`` recipes along with their repository-relative paths."""
    recipe_dir = repo_root / rel_dir
    if not recipe_dir.is_dir():
        return {}, [f"{rel_dir}: recipe directory does not exist"]
    loaded: dict[str, tuple[str, OracleRecipe]] = {}
    errors: list[str] = []
    for path in sorted(recipe_dir.glob("*.toml")):
        rel_path = path.relative_to(repo_root).as_posix()
        try:
            recipe = parse_recipe(
                path.read_text(encoding="utf-8"), source=rel_path
            )
        except (OSError, tomllib.TOMLDecodeError, ValueError) as exc:
            errors.append(f"{rel_path}: {exc}")
            continue
        if recipe.id in loaded:
            errors.append(f"{rel_path}: duplicate recipe id {recipe.id!r}")
            continue
        loaded[recipe.id] = (rel_path, recipe)
    return loaded, errors


def load_recipes(
    repo_root: pathlib.Path, rel_dir: str = RECIPE_DIR_REL
) -> tuple[dict[str, OracleRecipe], list[str]]:
    """Load all ``*.toml`` declarative recipe manifests under ``rel_dir``.

    Args:
        repo_root: Repository root.
        rel_dir: Repository-relative recipe directory path.

    Returns:
        Pair ``(recipes_by_id, parse_errors)``.
    """
    loaded, errors = _load_recipes_with_paths(repo_root, rel_dir)
    return {rid: rec for rid, (_, rec) in loaded.items()}, errors


def validate_recipes(
    repo_root: pathlib.Path,
    rel_dir: str = RECIPE_DIR_REL,
    *,
    check_outputs_exist: bool = True,
) -> list[str]:
    """Load and validate all declarative oracle recipes under ``rel_dir``.

    Args:
        repo_root: Repository root.
        rel_dir: Repository-relative directory containing ``*.toml`` recipes.
        check_outputs_exist: Whether to require every declared output file to
            exist on disk.

    Returns:
        List of all schema, file, hygiene, and output-ownership errors.
    """
    loaded, errors = _load_recipes_with_paths(repo_root, rel_dir)
    if not loaded and not errors:
        return [f"{rel_dir}: no recipe manifests found"]
    output_owners: dict[str, str] = {}
    for recipe_id, (rel_path, recipe) in sorted(loaded.items()):
        errors.extend(
            validate_recipe(
                repo_root,
                rel_path,
                recipe,
                check_outputs_exist=check_outputs_exist,
            )
        )
        for out in recipe.outputs:
            prev = output_owners.get(out)
            if prev is not None:
                errors.append(
                    f"{rel_path}: output {out!r} is already claimed by {prev!r}"
                )
            else:
                output_owners[out] = recipe_id
    default_pm = repo_root / DEFAULT_PROBE_MANIFEST_REL
    already_checked = any(
        rec.kind == "replay"
        and rec.probe_manifest == DEFAULT_PROBE_MANIFEST_REL
        for _, rec in loaded.values()
    )
    if default_pm.is_file() and not already_checked:
        _, pm_errs = validate_probe_manifest(
            default_pm.read_text(encoding="utf-8"),
            source=DEFAULT_PROBE_MANIFEST_REL,
        )
        errors.extend(pm_errs)
    return errors


def _load_cached_recipe(
    repo_root: pathlib.Path,
    cache: dict[str, tuple[OracleRecipe | None, list[str]]],
    recipe_rel: str,
) -> tuple[OracleRecipe | None, list[str]]:
    """Parse and validate a declarative ``.toml`` recipe once per context."""
    cached = cache.get(recipe_rel)
    if cached is not None:
        return cached
    path = repo_root / recipe_rel
    try:
        recipe = parse_recipe(
            path.read_text(encoding="utf-8"), source=recipe_rel
        )
    except (OSError, tomllib.TOMLDecodeError, ValueError) as exc:
        result: tuple[OracleRecipe | None, list[str]] = (None, [str(exc)])
        cache[recipe_rel] = result
        return result
    errs = validate_recipe(
        repo_root, recipe_rel, recipe, check_outputs_exist=False
    )
    result = (recipe, errs)
    cache[recipe_rel] = result
    return result


def check_recipe_reference(
    repo_root: pathlib.Path,
    cache: dict[str, tuple[OracleRecipe | None, list[str]]],
    ref: str,
    recipe_rel: str,
    *,
    required: bool,
) -> list[tuple[str, str]]:
    """Validate ``recipe_rel`` and declarative output linkage for ``ref``.

    Args:
        repo_root: Repository root.
        cache: Mutable cache keyed by recipe relative path.
        ref: Reference path or ``<bundle>:<member>`` string.
        recipe_rel: Declared recipe path on an ``OracleEntry``.
        required: Whether an empty ``recipe_rel`` is a failure.

    Returns:
        List of ``("recipe", message)`` check failures (empty when valid).
    """
    if not recipe_rel:
        return [("recipe", f"{ref!r} names no recipe")] if required else []
    if not is_safe_relpath(recipe_rel):
        return [("recipe", f"recipe {recipe_rel!r} is not a relative path")]
    if not (repo_root / recipe_rel).exists():
        return [("recipe", f"recipe {recipe_rel!r} does not exist")]
    if not recipe_rel.endswith(".toml"):
        return []
    if not recipe_rel.startswith(RECIPE_DIR_REL):
        return [
            (
                "recipe",
                f"declarative recipe {recipe_rel!r} must live under "
                f"{RECIPE_DIR_REL!r}",
            )
        ]
    if not (repo_root / recipe_rel).is_file():
        return [("recipe", f"recipe {recipe_rel!r} is not a file")]
    recipe_obj, errs = _load_cached_recipe(repo_root, cache, recipe_rel)
    if errs:
        return [("recipe", "; ".join(errs))]
    if recipe_obj is not None and not recipe_covers_reference(recipe_obj, ref):
        return [
            (
                "recipe",
                f"recipe {recipe_rel!r} does not declare {ref!r} in outputs",
            )
        ]
    return []


def _parse_cli_args(argv: list[str] | None) -> argparse.Namespace:
    """Build and parse CLI options for recipe validation."""
    parser = argparse.ArgumentParser(
        description="Validate declarative MESA 26.4.1 oracle recipes."
    )
    default_root = pathlib.Path(__file__).resolve().parents[4]
    parser.add_argument("--repo-root", type=pathlib.Path, default=default_root)
    parser.add_argument("--check-recipes", action="store_true")
    parser.add_argument("--allow-missing-outputs", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Validate declarative oracle recipes from the command line."""
    args = _parse_cli_args(argv)
    repo_root = args.repo_root.resolve()
    loaded, _ = load_recipes(repo_root)
    errors = validate_recipes(
        repo_root,
        check_outputs_exist=not args.allow_missing_outputs,
    )
    if args.json:
        payload = {
            "ok": not errors,
            "recipe_count": len(loaded),
            "recipes": sorted(loaded),
            "errors": errors,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    elif errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
    else:
        print(
            f"Validated {len(loaded)} declarative oracle recipes under "
            f"{RECIPE_DIR_REL}"
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
