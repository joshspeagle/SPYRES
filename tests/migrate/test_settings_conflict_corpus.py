# SPDX-License-Identifier: GPL-3.0-or-later
"""Validation suite for the V2-S2 settings and conflict corpus (#1812).

Verifies structural completeness, exact rule coverage, source-line fidelity,
Fortran ``&namelist ... /`` grammar, MESA 26.4.1 control key membership,
``.mod`` snapshot header integrity, auxiliary TOML specs, and leak hygiene
across ``tests/fixtures/settings_conflict_corpus/``.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import pathlib
import re
import tomllib
from typing import Any

import pytest

pytestmark = pytest.mark.invariant

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
CORPUS_DIR: pathlib.Path = (
    REPO_ROOT / "tests" / "fixtures" / "settings_conflict_corpus"
)
MANIFEST_PATH: pathlib.Path = CORPUS_DIR / "manifest.toml"
NAMELIST_KEYS_PATH: pathlib.Path = (
    REPO_ROOT
    / "crates"
    / "spyres-schema"
    / "data"
    / "mesa_26_4_1_namelist_keys.txt"
)

EXPECTED_WARNING_IDS: frozenset[str] = frozenset(
    {
        "CFG-OVR-001",
        "CFG-OVR-002",
        "CFG-OVR-003",
        "CFG-OVR-004",
        "CFG-INERT-001",
        "CFG-INERT-002",
        "CFG-INERT-003",
        "CFG-INERT-004",
        "CFG-INCON-001",
        "CFG-INCON-002",
        "CFG-INCON-003",
        "CFG-INCON-004",
        "CFG-INCON-005",
        "CFG-STAGE-001",
        "CFG-STAGE-002",
        "CFG-RTW-001",
        "CFG-RTW-002",
        "CFG-RTW-003",
    }
)

VALID_WARNING_CLASSES: frozenset[str] = frozenset(
    {
        "overwrite",
        "inert",
        "inconsistent",
        "stage",
        "runtime_write",
        "clean",
        "policy",
    }
)
VALID_RUNNER_KINDS: frozenset[str] = frozenset(
    {"star", "binary", "multi_stage"}
)
VALID_SEVERITIES: frozenset[str] = frozenset({"error", "warn", "note"})
VALID_WRITE_KINDS: frozenset[str] = frozenset(
    {
        "MesaDefault",
        "InlistAssignment",
        "StageDefault",
        "StarJobAction",
        "ExplicitOverride",
        "ExtrasHook",
        "MesaInternalWrite",
    }
)
PROVENANCE_REQUIRED_CLASSES: frozenset[str] = frozenset(
    {"overwrite", "runtime_write"}
)

RULE_ID_RE: re.Pattern[str] = re.compile(
    r"^CFG-(OVR|INERT|INCON|STAGE|RTW|POLICY)-\d{3}$"
)
UPSTREAM_REF_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_./-]+:\d+")
LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tmp-path", re.compile("/" + "tmp/")),
    ("mnt-path", re.compile("/" + "mnt/")),
    ("home-path", re.compile("/" + "home/")),
    ("coord-dir", re.compile(r"\." + "coordination")),
    ("agent-label", re.compile("claude" + "-a")),
    ("model-name", re.compile("gem" + "ini", re.IGNORECASE)),
    ("ledger-id", re.compile(r"\bL" + r"-\d+\b")),
    ("em-dash", re.compile(chr(0x2014))),
)

_IDENT_RE: re.Pattern[str] = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^()]*)\))?\s*="
)
_MOD_PROP_KEYS: frozenset[str] = frozenset(
    {
        "version_number",
        "M/Msun",
        "model_number",
        "star_age",
        "initial_z",
        "initial_y",
        "n_shells",
        "net_name",
        "species",
    }
)
SECYER: float = 365.25 * 86400.0
MESA_STAGE_DEFAULTS: dict[tuple[str, str], Any] = {
    ("star_job", "create_pre_main_sequence_model"): False,
    ("star_job", "load_saved_model"): False,
    ("star_job", "load_model_filename"): "undefined",
    ("controls", "max_timestep"): 0.0,
}
_INT_RE: re.Pattern[str] = re.compile(r"^[+-]?\d+$")
_FLOAT_RE: re.Pattern[str] = re.compile(
    r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$"
)


@dataclasses.dataclass(frozen=True, slots=True)
class NamelistAssign:
    """Single parsed Fortran namelist assignment."""

    section: str
    key: str
    subscript: str | None
    raw_value: str
    line: int


def _load_toml(path: pathlib.Path) -> dict[str, Any]:
    """Load and parse a UTF-8 TOML file into a top-level dictionary."""
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _load_manifest() -> dict[str, Any]:
    """Load the corpus ``manifest.toml``."""
    assert MANIFEST_PATH.is_file(), f"Missing manifest: {MANIFEST_PATH}"
    return _load_toml(MANIFEST_PATH)


def _load_mesa_namelist_keys() -> dict[str, frozenset[str]]:
    """Load MESA 26.4.1 bare control keys indexed by lowercase section name."""
    sections: dict[str, set[str]] = {}
    current: str | None = None
    for raw_line in NAMELIST_KEYS_PATH.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            current = stripped[1:-1].strip().lower()
            sections.setdefault(current, set())
        elif current is not None:
            sections[current].add(stripped.lower())
    return {sec: frozenset(keys) for sec, keys in sections.items()}


def _strip_fortran_comment(line: str) -> str:
    """Strip trailing Fortran ``!`` comments outside quoted string literals."""
    in_quote: str | None = None
    idx = 0
    while idx < len(line):
        ch = line[idx]
        if in_quote is not None:
            if ch == in_quote:
                if idx + 1 < len(line) and line[idx + 1] == in_quote:
                    idx += 2
                    continue
                in_quote = None
        elif ch in ("'", '"'):
            in_quote = ch
        elif ch == "!":
            return line[:idx]
        idx += 1
    return line


def _has_open_quote(text: str) -> bool:
    """Return whether ``text`` leaves a Fortran quote literal unclosed."""
    in_quote: str | None = None
    idx = 0
    while idx < len(text):
        ch = text[idx]
        if in_quote is not None:
            if ch == in_quote:
                if idx + 1 < len(text) and text[idx + 1] == in_quote:
                    idx += 2
                    continue
                in_quote = None
        elif ch in ("'", '"'):
            in_quote = ch
        idx += 1
    return in_quote is not None


def _parse_assignment_line(
    path: pathlib.Path,
    line_no: int,
    section: str,
    body: str,
) -> NamelistAssign:
    """Parse one ``key[(sub)] = value`` line inside a namelist block."""
    match = _IDENT_RE.match(body)
    if match is None:
        raise ValueError(
            f"{path}:{line_no}: malformed namelist assignment {body!r}"
        )
    key = match.group(1)
    subscript = match.group(2)
    raw_value = body[match.end() :].strip()
    if not raw_value:
        raise ValueError(
            f"{path}:{line_no}: empty value for assignment {key!r}"
        )
    if _has_open_quote(raw_value):
        raise ValueError(
            f"{path}:{line_no}: unterminated string literal in {body!r}"
        )
    return NamelistAssign(
        section=section,
        key=key,
        subscript=subscript.strip() if subscript is not None else None,
        raw_value=raw_value,
        line=line_no,
    )


def _process_namelist_line(
    path: pathlib.Path,
    line_no: int,
    cleaned: str,
    active_section: str | None,
    assignments: list[NamelistAssign],
) -> str | None:
    """Process one non-empty comment-stripped line and return next section."""
    if active_section is None:
        if not cleaned.startswith("&"):
            raise ValueError(
                f"{path}:{line_no}: statement outside &section block: "
                f"{cleaned!r}"
            )
        header = cleaned[1:].strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", header):
            raise ValueError(
                f"{path}:{line_no}: invalid namelist header {cleaned!r}"
            )
        return header.lower()

    if cleaned == "/" or cleaned.lower() == "&end":
        return None

    if cleaned.endswith("/") and not _has_open_quote(cleaned[:-1]):
        body = cleaned[:-1].strip()
        if body:
            assignments.append(
                _parse_assignment_line(path, line_no, active_section, body)
            )
        return None

    assignments.append(
        _parse_assignment_line(path, line_no, active_section, cleaned)
    )
    return active_section


def _parse_fortran_namelist_file(path: pathlib.Path) -> list[NamelistAssign]:
    """Validate Fortran ``&section ... /`` syntax and extract assignments.

    Args:
        path: Path to a MESA ``inlist`` file.

    Returns:
        Ordered list of parsed ``NamelistAssign`` records.

    Raises:
        ValueError: If namelist headers, terminators, or assignments are
            malformed or unclosed.
    """
    assignments: list[NamelistAssign] = []
    active_section: str | None = None
    for line_no, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        cleaned = _strip_fortran_comment(raw_line).strip()
        if cleaned:
            active_section = _process_namelist_line(
                path, line_no, cleaned, active_section, assignments
            )

    if active_section is not None:
        raise ValueError(f"{path}: unclosed namelist block '&{active_section}'")
    return assignments


def _check_source_entry(
    case_dir: pathlib.Path,
    source: dict[str, Any],
    *,
    require_key_text: bool,
) -> None:
    """Verify a ``sources`` or ``writes`` item cites a real matching line."""
    rel_file = source.get("file")
    line_no = source.get("line")
    loc = source.get("loc")
    assert isinstance(rel_file, str) and rel_file, f"Missing file in {source}"
    assert not pathlib.PurePosixPath(rel_file).is_absolute(), rel_file
    assert ".." not in pathlib.PurePosixPath(rel_file).parts, rel_file
    assert isinstance(line_no, int) and line_no >= 1, f"Bad line in {source}"
    assert loc == f"{rel_file}:{line_no}", (
        f"Expected loc={rel_file}:{line_no}, got {loc!r}"
    )

    target = case_dir / rel_file
    assert target.is_file(), f"Missing cited source file: {target}"
    lines = target.read_text(encoding="utf-8").splitlines()
    assert line_no <= len(lines), (
        f"{target}:{line_no} out of range (file has {len(lines)} lines)"
    )
    actual_line = lines[line_no - 1]
    if require_key_text:
        key = source.get("key")
        text = source.get("text")
        assert isinstance(key, str) and key, f"Missing key in {source}"
        assert isinstance(text, str) and text, f"Missing text in {source}"
        assert key in actual_line, (
            f"{target}:{line_no}: expected key {key!r} on line {actual_line!r}"
        )
        assert text in actual_line, (
            f"{target}:{line_no}: expected {text!r} on line {actual_line!r}"
        )


def _parse_mod_header_props(
    lines: list[str],
) -> tuple[dict[str, str], int | None]:
    """Extract scalar properties and zone header index from ``.mod`` lines."""
    props: dict[str, str] = {}
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("lnd "):
            return (props, idx)
        parts = stripped.split(None, 1)
        if len(parts) == 2 and parts[0] in _MOD_PROP_KEYS:
            props[parts[0]] = parts[1].strip()
    return (props, None)


def _verify_mod_file(mod_path: pathlib.Path) -> None:
    """Verify minimal MESA ASCII ``.mod`` header fields and zone row count."""
    lines = mod_path.read_text(encoding="utf-8").splitlines()
    props, col_header_idx = _parse_mod_header_props(lines)
    required_keys = (
        "version_number",
        "M/Msun",
        "initial_z",
        "n_shells",
        "net_name",
        "species",
    )
    for required in required_keys:
        assert required in props, f"{mod_path}: missing property {required}"
    n_shells = int(props["n_shells"])
    species = int(props["species"])
    assert col_header_idx is not None, f"{mod_path}: missing shell header row"
    cols = lines[col_header_idx].split()
    assert len(cols) == 5 + species, (
        f"{mod_path}: expected 5 + {species} columns, got {len(cols)}"
    )
    data_rows = [ln for ln in lines[col_header_idx + 1 :] if ln.strip()]
    assert len(data_rows) == n_shells, (
        f"{mod_path}: expected {n_shells} shell rows, got {len(data_rows)}"
    )


def _validate_warning_entry(warning: dict[str, Any]) -> None:
    """Validate required fields and formatting on one expected warning."""
    rule_id = warning.get("id")
    subject = warning.get("subject")
    warning_code = warning.get("warning_code")
    severity = warning.get("severity")
    upstream_ref = warning.get("upstream_ref")
    sources = warning.get("sources")
    assert isinstance(rule_id, str) and RULE_ID_RE.fullmatch(rule_id)
    assert isinstance(subject, str) and subject
    assert warning_code == f"{rule_id}:{subject}", (
        f"Malformed warning_code {warning_code!r} for {rule_id}:{subject}"
    )
    assert severity in VALID_SEVERITIES, severity
    assert "effective_value" in warning
    assert isinstance(sources, list) and bool(sources)
    assert isinstance(upstream_ref, str)
    assert UPSTREAM_REF_RE.match(upstream_ref), upstream_ref
    _validate_rule_specific_fields(rule_id, warning)


def _validate_rule_specific_fields(
    rule_id: str, warning: dict[str, Any]
) -> None:
    """Verify contract diagnostic metadata fields per warning rule."""
    if rule_id == "CFG-OVR-002":
        assert isinstance(warning.get("include_chain"), list)
        assert bool(warning["include_chain"])
    elif rule_id == "CFG-INERT-001":
        assert isinstance(warning.get("gate_control"), str)
        assert "gate_value" in warning
    elif rule_id == "CFG-INERT-002":
        assert isinstance(warning.get("active_selector"), str)
        assert "active_selector_value" in warning
    elif rule_id == "CFG-INERT-003":
        assert isinstance(warning.get("used_quantity"), str)
    elif rule_id == "CFG-INERT-004":
        assert isinstance(warning.get("inventory_status"), str)
    elif rule_id == "CFG-STAGE-001":
        for field in ("stage_from", "stage_to", "old_value", "new_value"):
            assert field in warning
    elif rule_id == "CFG-STAGE-002":
        for field in ("model_handoff_kind", "expected_path", "actual_path"):
            assert isinstance(warning.get(field), str)
    elif rule_id == "CFG-RTW-001":
        assert isinstance(warning.get("model_number"), int)
        assert isinstance(warning.get("actor"), str)
    elif rule_id == "CFG-RTW-002":
        assert isinstance(warning.get("model_number"), int)
        assert isinstance(warning.get("actor"), str)
        assert isinstance(warning.get("reason"), str) and warning["reason"]
    elif rule_id == "CFG-RTW-003":
        assert isinstance(warning.get("site_id"), str)


def _validate_policy_case(
    entry: dict[str, Any],
    exp: dict[str, Any],
    warnings: list[dict[str, Any]],
) -> None:
    """Verify clean-strict, stale-ack, and note-nonblocking policy rules."""
    if entry["id"] == "clean_strict_pass":
        assert exp["strict_config"] is True
        assert not exp["acknowledge"]
        assert exp["expected_exit_code"] == 0
        assert not warnings
    elif entry["id"] == "stale_ack":
        assert exp["strict_config"] is True
        assert bool(exp["acknowledge"])
        assert exp["expected_exit_code"] != 0
        assert any(w["id"] == "CFG-POLICY-001" for w in warnings)
    elif (
        entry["warning_class"] == "runtime_write"
        and entry["target_rule"] == "CFG-RTW-003"
    ):
        assert exp["strict_config"] is True
        assert exp["expected_exit_code"] == 0
        assert all(w["severity"] == "note" for w in warnings)
    else:
        assert bool(warnings)

    if any(w["severity"] == "error" for w in warnings):
        assert exp["expected_exit_code"] != 0, entry["id"]


def _validate_provenance_entries(
    entry: dict[str, Any], exp: dict[str, Any]
) -> None:
    """Verify ordered write histories in ``[[expected_provenance]]``."""
    provenance_entries = exp.get("expected_provenance", [])
    needs_prov = (
        entry["warning_class"] in PROVENANCE_REQUIRED_CLASSES
        or entry["target_rule"] == "CFG-STAGE-001"
    )
    if needs_prov:
        assert isinstance(provenance_entries, list)
        assert bool(provenance_entries), entry["id"]

    for prov in provenance_entries:
        assert isinstance(prov.get("key"), str) and prov["key"]
        assert isinstance(prov.get("namelist"), str) and prov["namelist"]
        assert "effective_value" in prov
        writes = prov.get("writes")
        assert isinstance(writes, list) and bool(writes)
        expected_seq = 1
        for write in writes:
            assert write.get("seq") == expected_seq
            expected_seq += 1
            assert isinstance(write.get("stage_id"), str)
            assert write.get("kind") in VALID_WRITE_KINDS
            assert "value" in write
        assert writes[-1]["value"] == prov["effective_value"]


def _validate_auxiliary_toml_files(
    case_dir: pathlib.Path, exp: dict[str, Any]
) -> None:
    """Validate optional ``spyres.toml`` and runtime/CLI override specs."""
    spyres_toml = case_dir / "spyres.toml"
    if spyres_toml.is_file():
        cfg = _load_toml(spyres_toml)
        assert cfg.get("schema") == "spyres-config/1"
        assert cfg.get("mesa_release") == "26.4.1"
        policy = cfg.get("policy")
        assert isinstance(policy, dict)
        assert policy.get("acknowledge") == exp["acknowledge"]
        expected_mode = "strict" if exp["strict_config"] else "warn"
        assert policy.get("mode") == expected_mode

    cli_toml = case_dir / "cli_overrides.toml"
    if cli_toml.is_file():
        cli_cfg = _load_toml(cli_toml)
        assert cli_cfg.get("schema") == "spyres-cli-overrides/1"
        assert isinstance(cli_cfg.get("caller_site"), str)
        assert isinstance(cli_cfg.get("controls"), dict)

    extras_toml = case_dir / "extras_override.toml"
    if extras_toml.is_file():
        extras_cfg = _load_toml(extras_toml)
        assert extras_cfg.get("schema") == "spyres-extras-runtime-spec/1"
        calls = extras_cfg.get("calls")
        assert isinstance(calls, list) and bool(calls)
        for call in calls:
            assert isinstance(call.get("reason"), str) and call["reason"]
            assert isinstance(call.get("actor"), str) and call["actor"]


def _parse_fortran_literal(raw: str) -> bool | int | float | str:
    """Parse a scalar Fortran namelist or ``.mod`` header literal."""
    token = raw.strip()
    lower = token.lower()
    if lower == ".true.":
        return True
    if lower == ".false.":
        return False
    if len(token) >= 2 and token[0] in ("'", '"') and token[-1] == token[0]:
        quote = token[0]
        return token[1:-1].replace(quote * 2, quote)
    if _INT_RE.fullmatch(token):
        return int(token)
    normalized = token.replace("d", "e").replace("D", "e")
    if _FLOAT_RE.fullmatch(normalized):
        return float(normalized)
    raise ValueError(f"Unsupported Fortran literal: {raw!r}")


def _values_match(expected: Any, actual: Any) -> bool:
    """Compare typed TOML and parsed source values without bool/int aliasing."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(
            float(expected), float(actual), rel_tol=1e-12, abs_tol=0.0
        )
    return bool(expected == actual)


def _strip_subscript(key: str) -> str:
    """Return the bare key name without an optional array subscript."""
    return key.split("(", 1)[0]


def _parse_case_inlists(
    case_dir: pathlib.Path,
) -> tuple[
    dict[str, dict[int, NamelistAssign]],
    dict[str, dict[tuple[str, str], Any]],
]:
    """Parse every ``inlist*`` file into line-indexed and key-indexed maps."""
    by_line: dict[str, dict[int, NamelistAssign]] = {}
    by_key: dict[str, dict[tuple[str, str], Any]] = {}
    for inlist_path in sorted(
        path
        for path in case_dir.iterdir()
        if path.is_file() and path.name.startswith("inlist")
    ):
        assigns = _parse_fortran_namelist_file(inlist_path)
        by_line[inlist_path.name] = {item.line: item for item in assigns}
        by_key[inlist_path.name] = {
            (item.section, item.key.lower()): _parse_fortran_literal(
                item.raw_value
            )
            for item in assigns
        }
    return (by_line, by_key)


def _extract_cited_value(
    case_dir: pathlib.Path,
    rel_file: str,
    line_no: int,
    inlists_by_line: dict[str, dict[int, NamelistAssign]],
) -> Any:
    """Extract and parse the literal value at ``rel_file:line_no``."""
    if rel_file in inlists_by_line:
        assign = inlists_by_line[rel_file].get(line_no)
        assert assign is not None, (
            f"{case_dir}/{rel_file}:{line_no}: no parsed namelist assignment"
        )
        return _parse_fortran_literal(assign.raw_value)

    target = case_dir / rel_file
    lines = target.read_text(encoding="utf-8").splitlines()
    actual_line = lines[line_no - 1]
    if rel_file.endswith(".mod"):
        props, _ = _parse_mod_header_props([actual_line])
        assert len(props) == 1, (
            f"{target}:{line_no}: expected one .mod header property"
        )
        return _parse_fortran_literal(next(iter(props.values())))
    if rel_file.endswith(".toml"):
        parsed = tomllib.loads(actual_line.strip())
        assert len(parsed) == 1, (
            f"{target}:{line_no}: expected one TOML key assignment"
        )
        return next(iter(parsed.values()))
    raise ValueError(f"Unsupported cited value file: {target}:{line_no}")


def _source_matches_key(src: dict[str, Any], qualified_key: str) -> bool:
    """Check whether a cited source entry matches ``qualified_key``."""
    parts = qualified_key.split(".")
    bare_key = _strip_subscript(parts[-1]).lower()
    src_key = _strip_subscript(str(src.get("key", ""))).lower()
    if src_key != bare_key:
        return False
    src_file = str(src.get("file", ""))
    if len(parts) == 3:
        return src_file == parts[0]
    if parts[0] == "mod":
        return src_file.endswith(".mod")
    return not src_file.endswith(".mod")


def _validate_mapping_effective_values(
    case_dir: pathlib.Path,
    warning: dict[str, Any],
    inlists_by_line: dict[str, dict[int, NamelistAssign]],
    *,
    metadata_keys: frozenset[str],
) -> None:
    """Check each key in a structured ``effective_value`` against sources."""
    effective = warning["effective_value"]
    assert isinstance(effective, dict), warning["warning_code"]
    sources = warning["sources"]
    checked_count = 0
    for key, expected_val in effective.items():
        if key in metadata_keys:
            continue
        matching = [src for src in sources if _source_matches_key(src, key)]
        assert matching, (
            f"{warning['warning_code']}: no source for effective key {key!r}"
        )
        actual_val = _extract_cited_value(
            case_dir,
            matching[-1]["file"],
            matching[-1]["line"],
            inlists_by_line,
        )
        assert _values_match(expected_val, actual_val), (
            f"{warning['warning_code']}: {key}={expected_val!r} "
            f"!= cited {actual_val!r}"
        )
        checked_count += 1
    assert checked_count > 0, warning["warning_code"]


def _validate_provenance_values(
    case_dir: pathlib.Path,
    exp: dict[str, Any],
    inlists_by_line: dict[str, dict[int, NamelistAssign]],
) -> None:
    """Check provenance ``writes[*].value`` and ``effective_value`` entries."""
    for prov in exp.get("expected_provenance", []):
        writes = prov["writes"]
        for write in writes:
            cited = _extract_cited_value(
                case_dir, write["file"], write["line"], inlists_by_line
            )
            expected_cited = cited
            if (
                write["kind"] == "MesaInternalWrite"
                and prov["key"] == "controls.max_timestep"
            ):
                expected_cited = float(cited) * SECYER
            assert _values_match(write["value"], expected_cited), (
                f"{exp['id']}: provenance {prov['key']} seq={write['seq']} "
                f"value {write['value']!r} != cited {expected_cited!r}"
            )
        assert _values_match(writes[-1]["value"], prov["effective_value"]), (
            f"{exp['id']}: provenance {prov['key']} effective_value "
            f"{prov['effective_value']!r} != last write {writes[-1]['value']!r}"
        )


def _validate_warning_values(
    case_dir: pathlib.Path,
    exp: dict[str, Any],
    warning: dict[str, Any],
    inlists_by_line: dict[str, dict[int, NamelistAssign]],
    inlists_by_key: dict[str, dict[tuple[str, str], Any]],
) -> None:
    """Check one warning's values against cited files and stage defaults."""
    rule_id = str(warning["id"])
    subject = str(warning["subject"])
    sources = warning["sources"]
    code = str(warning["warning_code"])

    if rule_id.startswith("CFG-OVR-"):
        matching = [s for s in sources if _source_matches_key(s, subject)]
        assert matching, f"{code}: no source for subject {subject!r}"
        cited = _extract_cited_value(
            case_dir,
            matching[-1]["file"],
            matching[-1]["line"],
            inlists_by_line,
        )
        assert _values_match(warning["effective_value"], cited), (
            f"{code}: effective_value {warning['effective_value']!r} "
            f"!= cited {cited!r}"
        )
        prov_matches = [
            p for p in exp.get("expected_provenance", []) if p["key"] == subject
        ]
        assert prov_matches, f"{code}: missing expected_provenance entry"
        assert _values_match(
            warning["effective_value"], prov_matches[0]["effective_value"]
        ), f"{code}: effective_value disagrees with expected_provenance"
    elif rule_id == "CFG-INERT-001":
        gate_key = str(warning["gate_control"])
        gate_src = [s for s in sources if _source_matches_key(s, gate_key)]
        subj_src = [s for s in sources if _source_matches_key(s, subject)]
        assert gate_src and subj_src, code
        gate_val = _extract_cited_value(
            case_dir,
            gate_src[-1]["file"],
            gate_src[-1]["line"],
            inlists_by_line,
        )
        subj_val = _extract_cited_value(
            case_dir,
            subj_src[-1]["file"],
            subj_src[-1]["line"],
            inlists_by_line,
        )
        assert _values_match(warning["gate_value"], gate_val), code
        assert _values_match(warning["effective_value"], subj_val), code
    elif rule_id == "CFG-INERT-002":
        sel_key = str(warning["active_selector"])
        sel_src = [s for s in sources if _source_matches_key(s, sel_key)]
        subj_src = [s for s in sources if _source_matches_key(s, subject)]
        assert sel_src and subj_src, code
        sel_val = _extract_cited_value(
            case_dir, sel_src[-1]["file"], sel_src[-1]["line"], inlists_by_line
        )
        subj_val = _extract_cited_value(
            case_dir,
            subj_src[-1]["file"],
            subj_src[-1]["line"],
            inlists_by_line,
        )
        assert _values_match(warning["active_selector_value"], sel_val), code
        assert _values_match(warning["effective_value"], subj_val), code
    elif rule_id == "CFG-INERT-003":
        if isinstance(warning["effective_value"], dict):
            _validate_mapping_effective_values(
                case_dir,
                warning,
                inlists_by_line,
                metadata_keys=frozenset({"derived_expr"}),
            )
        else:
            mod_src = [s for s in sources if str(s["file"]).endswith(".mod")]
            inl_src = [s for s in sources if _source_matches_key(s, subject)]
            assert mod_src and inl_src, code
            mod_val = _extract_cited_value(
                case_dir,
                mod_src[-1]["file"],
                mod_src[-1]["line"],
                inlists_by_line,
            )
            inl_val = _extract_cited_value(
                case_dir,
                inl_src[-1]["file"],
                inl_src[-1]["line"],
                inlists_by_line,
            )
            assert _values_match(warning["effective_value"], mod_val), code
            assert not _values_match(warning["effective_value"], inl_val), code
    elif rule_id == "CFG-INERT-004":
        subj_src = [s for s in sources if _source_matches_key(s, subject)]
        assert subj_src, code
        cited = _extract_cited_value(
            case_dir,
            subj_src[-1]["file"],
            subj_src[-1]["line"],
            inlists_by_line,
        )
        assert _values_match(warning["effective_value"], cited), code
    elif rule_id.startswith("CFG-INCON-"):
        _validate_mapping_effective_values(
            case_dir,
            warning,
            inlists_by_line,
            metadata_keys=frozenset({"active_mstar_msun"}),
        )
        effective = warning["effective_value"]
        if "active_mstar_msun" in effective:
            assert _values_match(
                effective["active_mstar_msun"], effective["mod.M/Msun"]
            ), code
    elif rule_id == "CFG-STAGE-001":
        assert _values_match(
            warning["new_value"], warning["effective_value"]
        ), code
        assert not _values_match(warning["old_value"], warning["new_value"]), (
            code
        )
        _, qualified = subject.split(":", 1)
        namelist, key = qualified.split(".", 1)
        lookup = (namelist.lower(), key.lower())
        part1 = inlists_by_key["inlist_part1"]
        part2 = inlists_by_key["inlist_part2"]
        expected_old = part1.get(lookup, MESA_STAGE_DEFAULTS.get(lookup))
        expected_new = part2.get(lookup, MESA_STAGE_DEFAULTS.get(lookup))
        assert expected_old is not None and expected_new is not None, code
        assert _values_match(warning["old_value"], expected_old), (
            f"{code}: old_value {warning['old_value']!r} != {expected_old!r}"
        )
        assert _values_match(warning["new_value"], expected_new), (
            f"{code}: new_value {warning['new_value']!r} != {expected_new!r}"
        )
    elif rule_id == "CFG-STAGE-002":
        part1 = inlists_by_key["inlist_part1"]
        part2 = inlists_by_key["inlist_part2"]
        exp_path = part1[("star_job", "save_model_filename")]
        act_path = part2[("star_job", "load_model_filename")]
        assert _values_match(warning["expected_path"], exp_path), code
        assert _values_match(warning["actual_path"], act_path), code
        assert _values_match(warning["effective_value"], act_path), code
        assert not _values_match(exp_path, act_path), code
    elif rule_id == "CFG-RTW-001":
        prior_src = [s for s in sources if _source_matches_key(s, subject)]
        assert prior_src, code
        prior_cited = _extract_cited_value(
            case_dir,
            prior_src[-1]["file"],
            prior_src[-1]["line"],
            inlists_by_line,
        )
        assert _values_match(warning["prior_value"], prior_cited), code
        if isinstance(warning["effective_value"], dict):
            _validate_mapping_effective_values(
                case_dir,
                warning,
                inlists_by_line,
                metadata_keys=frozenset({"derived_expr"}),
            )
        else:
            sj_values: list[Any] = []
            for src in sources:
                fname = str(src["file"])
                if fname not in inlists_by_line:
                    continue
                assign = inlists_by_line[fname][int(src["line"])]
                val = _parse_fortran_literal(assign.raw_value)
                if assign.section == "star_job" and not isinstance(val, bool):
                    sj_values.append(val)
            assert sj_values, f"{code}: no non-bool star_job value source"
            assert _values_match(warning["effective_value"], sj_values[-1]), (
                code
            )
    elif rule_id == "CFG-RTW-002":
        prior_src = [
            s
            for s in sources
            if s["file"] in inlists_by_line and _source_matches_key(s, subject)
        ]
        assert prior_src, code
        prior_cited = _extract_cited_value(
            case_dir,
            prior_src[-1]["file"],
            prior_src[-1]["line"],
            inlists_by_line,
        )
        assert _values_match(warning["prior_value"], prior_cited), code
        extras_cfg = _load_toml(case_dir / "extras_override.toml")
        call = extras_cfg["calls"][0]
        assert _values_match(warning["prior_value"], call["old_value"]), code
        new_src = [
            s
            for s in sources
            if s["file"] == "extras_override.toml" and s["key"] == "new_value"
        ]
        assert new_src, code
        new_cited = _extract_cited_value(
            case_dir, new_src[-1]["file"], new_src[-1]["line"], inlists_by_line
        )
        assert _values_match(warning["effective_value"], new_cited), code
    elif rule_id == "CFG-RTW-003":
        base_subject = subject.split("@", 1)[0]
        controls = inlists_by_key["inlist"]
        hi_t_years = float(
            controls[("controls", "hi_t_max_years_for_timestep")]
        )
        if base_subject == "controls.max_years_for_timestep":
            assert _values_match(
                warning["prior_value"],
                controls[("controls", "max_years_for_timestep")],
            ), code
            assert _values_match(warning["effective_value"], hi_t_years), code
        elif base_subject == "controls.max_timestep":
            assert _values_match(
                warning["prior_value"],
                MESA_STAGE_DEFAULTS[("controls", "max_timestep")],
            ), code
            assert _values_match(
                warning["effective_value"], hi_t_years * SECYER
            ), code
        else:
            raise AssertionError(f"Unexpected CFG-RTW-003 subject: {subject!r}")
    elif rule_id == "CFG-POLICY-001":
        spyres_cfg = _load_toml(case_dir / "spyres.toml")
        ack_list = spyres_cfg["policy"]["acknowledge"]
        assert warning["effective_value"] in ack_list, code
        assert warning["effective_value"] in exp["acknowledge"], code
    else:
        raise AssertionError(f"Unhandled rule_id {rule_id!r} in {code}")


def _validate_case_values(case_dir: pathlib.Path, exp: dict[str, Any]) -> None:
    """Check warning and provenance values against parsed fixture sources."""
    inlists_by_line, inlists_by_key = _parse_case_inlists(case_dir)
    _validate_provenance_values(case_dir, exp, inlists_by_line)
    for warning in exp.get("expected_warnings", []):
        _validate_warning_values(
            case_dir, exp, warning, inlists_by_line, inlists_by_key
        )


def _validate_case_inputs(
    case_dir: pathlib.Path, mesa_keys: dict[str, frozenset[str]]
) -> None:
    """Validate inlists, ``rn`` script targets, and ``.mod`` files in a case."""
    inlist_files = sorted(
        path
        for path in case_dir.iterdir()
        if path.is_file() and path.name.startswith("inlist")
    )
    assert inlist_files, f"{case_dir}: expected at least one inlist file"

    stage_generated: set[str] = set()
    stage_outputs: list[tuple[str, str]] = []
    rn_path = case_dir / "rn"
    if rn_path.is_file():
        for raw in rn_path.read_text(encoding="utf-8").splitlines():
            tokens = raw.strip().split()
            if len(tokens) >= 3 and tokens[0] == "do_one":
                assert (case_dir / tokens[1]).is_file(), tokens[1]
                stage_generated.add(tokens[2])
                if tokens[2]:
                    stage_outputs.append((tokens[1], tokens[2]))

    parsed_by_inlist: dict[str, dict[tuple[str, str], Any]] = {}
    for inlist_path in inlist_files:
        inlist_map: dict[tuple[str, str], Any] = {}
        for assign in _parse_fortran_namelist_file(inlist_path):
            allowed = mesa_keys.get(assign.section)
            assert allowed is not None, (
                f"{inlist_path}:{assign.line}: unknown &{assign.section}"
            )
            assert assign.key.lower() in allowed, (
                f"{inlist_path}:{assign.line}: key {assign.key!r} is not "
                f"in MESA 26.4.1 &{assign.section}"
            )
            inlist_map[(assign.section, assign.key.lower())] = (
                _parse_fortran_literal(assign.raw_value)
            )
            raw_stripped = assign.raw_value.strip("'\"")
            if assign.key.lower() in {
                "extra_controls_inlist_name",
                "inlist_names",
            }:
                assert (case_dir / raw_stripped).is_file(), raw_stripped
            if assign.key.lower() == "load_model_filename":
                if raw_stripped not in stage_generated:
                    assert (case_dir / raw_stripped).is_file(), raw_stripped
        parsed_by_inlist[inlist_path.name] = inlist_map

    for inlist_name, output_model in stage_outputs:
        stage_keys = parsed_by_inlist[inlist_name]
        assert (
            stage_keys.get(("star_job", "save_model_when_terminate")) is True
        ), (
            f"{case_dir}/{inlist_name}: missing "
            "save_model_when_terminate = .true."
        )
        assert (
            stage_keys.get(("star_job", "save_model_filename")) == output_model
        ), (
            f"{case_dir}/{inlist_name}: expected "
            f"save_model_filename = {output_model!r}"
        )

    for mod_path in sorted(case_dir.glob("*.mod")):
        _verify_mod_file(mod_path)


def test_manifest_and_case_directories_are_bijective() -> None:
    """Verify ``manifest.toml`` indexes every corpus directory cleanly."""
    manifest = _load_manifest()
    assert manifest.get("schema") == "spyres-settings-conflict-corpus/1"
    assert manifest.get("mesa_release") == "26.4.1"
    assert manifest.get("contract_doc") == "docs/design/settings-contract.md"
    assert manifest.get("issue") == "#1812"

    raw_cases = manifest.get("cases")
    assert isinstance(raw_cases, list) and len(raw_cases) == 22

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    seen_expected: set[str] = set()
    for entry in raw_cases:
        assert isinstance(entry, dict)
        case_id = entry["id"]
        rel_path = entry["path"]
        expected_file = entry["expected_file"]
        assert isinstance(case_id, str) and case_id
        assert case_id == rel_path
        assert expected_file == f"{rel_path}/expected.toml"
        assert case_id not in seen_ids, f"Duplicate case id {case_id!r}"
        assert rel_path not in seen_paths, f"Duplicate path {rel_path!r}"
        assert expected_file not in seen_expected, expected_file
        seen_ids.add(case_id)
        seen_paths.add(rel_path)
        seen_expected.add(expected_file)
        assert (CORPUS_DIR / rel_path).is_dir(), rel_path
        assert (CORPUS_DIR / expected_file).is_file(), expected_file

    disk_dirs = {path.name for path in CORPUS_DIR.iterdir() if path.is_dir()}
    assert disk_dirs == seen_paths


def test_corpus_covers_all_rule_ids_and_policy_cases() -> None:
    """Verify 100% coverage of all 18 rule IDs plus clean and stale cases."""
    manifest = _load_manifest()
    observed_rules: set[str] = set()
    observed_ids: set[str] = set()
    for entry in manifest["cases"]:
        case_id = entry["id"]
        observed_ids.add(case_id)
        expected = _load_toml(CORPUS_DIR / entry["expected_file"])
        for warning in expected.get("expected_warnings", []):
            observed_rules.add(warning["id"])

    assert EXPECTED_WARNING_IDS <= observed_rules, (
        f"Missing warning IDs: {sorted(EXPECTED_WARNING_IDS - observed_rules)}"
    )
    assert "CFG-POLICY-001" in observed_rules
    assert "clean_strict_pass" in observed_ids
    assert "stale_ack" in observed_ids


def test_expected_toml_schema_and_policy_invariants() -> None:
    """Verify fail-closed schema invariants in every case ``expected.toml``."""
    manifest = _load_manifest()
    for entry in manifest["cases"]:
        case_dir = CORPUS_DIR / entry["path"]
        exp = _load_toml(CORPUS_DIR / entry["expected_file"])

        assert exp.get("id") == entry["id"]
        assert exp.get("warning_class") == entry["warning_class"]
        assert exp["warning_class"] in VALID_WARNING_CLASSES
        assert isinstance(exp.get("description"), str) and exp["description"]
        assert exp.get("runner_kind") in VALID_RUNNER_KINDS
        entry_path = exp.get("entry_path")
        assert isinstance(entry_path, str) and (case_dir / entry_path).is_file()
        assert isinstance(exp.get("strict_config"), bool)
        acknowledgements = exp.get("acknowledge")
        assert isinstance(acknowledgements, list)
        for ack in acknowledgements:
            assert isinstance(ack, str) and "*" not in ack and ":" in ack
        assert isinstance(exp.get("expected_exit_code"), int)

        warnings = exp.get("expected_warnings")
        assert isinstance(warnings, list)
        for warning in warnings:
            assert isinstance(warning, dict)
            _validate_warning_entry(warning)

        _validate_policy_case(entry, exp, warnings)
        _validate_provenance_entries(entry, exp)
        _validate_auxiliary_toml_files(case_dir, exp)


def test_all_cited_sources_and_references_resolve_to_exact_lines() -> None:
    """Verify every cited ``(file, line)`` and fixture path resolves cleanly."""
    manifest = _load_manifest()
    for entry in manifest["cases"]:
        case_dir = CORPUS_DIR / entry["path"]
        exp = _load_toml(CORPUS_DIR / entry["expected_file"])

        for warning in exp.get("expected_warnings", []):
            for src in warning["sources"]:
                _check_source_entry(case_dir, src, require_key_text=True)

        for prov in exp.get("expected_provenance", []):
            for write in prov["writes"]:
                _check_source_entry(case_dir, write, require_key_text=False)


def test_fixture_inlists_have_valid_namelist_structure_and_mesa_keys() -> None:
    """Verify Fortran namelist grammar, MESA 26.4.1 keys, and ``.mod`` files."""
    manifest = _load_manifest()
    mesa_keys = _load_mesa_namelist_keys()
    for entry in manifest["cases"]:
        _validate_case_inputs(CORPUS_DIR / entry["path"], mesa_keys)


def test_expected_values_match_parsed_sources() -> None:
    """Assert warning and provenance values match parsed source lines."""
    manifest = _load_manifest()
    for entry in manifest["cases"]:
        case_dir = CORPUS_DIR / entry["path"]
        exp = _load_toml(CORPUS_DIR / entry["expected_file"])
        _validate_case_values(case_dir, exp)


def test_value_check_rejects_mismatched_values() -> None:
    """Assert value checks fail when expected values diverge from sources."""
    ovr_dir = CORPUS_DIR / "cfg_ovr_001_repeated_scalar"
    ovr_exp = _load_toml(ovr_dir / "expected.toml")
    bad_ovr = copy.deepcopy(ovr_exp)
    bad_ovr["expected_warnings"][0]["effective_value"] = 0.7
    with pytest.raises(AssertionError):
        _validate_case_values(ovr_dir, bad_ovr)

    bad_prov = copy.deepcopy(ovr_exp)
    bad_prov["expected_provenance"][0]["writes"][0]["value"] = 0.9
    with pytest.raises(AssertionError):
        _validate_case_values(ovr_dir, bad_prov)

    rtw_dir = CORPUS_DIR / "cfg_rtw_001_star_job_set_irradiation"
    rtw_exp = _load_toml(rtw_dir / "expected.toml")
    bad_rtw = copy.deepcopy(rtw_exp)
    bad_rtw["expected_warnings"][0]["prior_value"] = 2.0e8
    with pytest.raises(AssertionError):
        _validate_case_values(rtw_dir, bad_rtw)

    stage_dir = CORPUS_DIR / "cfg_stage_001_control_change_across_stages"
    stage_exp = _load_toml(stage_dir / "expected.toml")
    bad_stage = copy.deepcopy(stage_exp)
    bad_stage["expected_warnings"][0]["old_value"] = 2.0
    with pytest.raises(AssertionError):
        _validate_case_values(stage_dir, bad_stage)


def test_corpus_and_test_suite_have_zero_leaks() -> None:
    """Verify zero local paths, internal labels, or prose em-dashes exist."""
    files_to_scan = [pathlib.Path(__file__)]
    for path in sorted(CORPUS_DIR.rglob("*")):
        if path.is_file():
            files_to_scan.append(path)

    for file_path in files_to_scan:
        text = file_path.read_text(encoding="utf-8")
        for label, pattern in LEAK_PATTERNS:
            match = pattern.search(text)
            assert match is None, (
                f"Forbidden {label} token found in {file_path}: "
                f"{match.group(0)!r}"
            )
