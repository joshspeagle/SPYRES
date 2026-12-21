"""Declarative Class 2/3 conflict evaluator and policy checker for MESA inlists.

Evaluates MESA ``26.4.1`` inertness rules (``CFG-INERT-001`` to
``CFG-INERT-004``), physical/structural consistency rules (``CFG-INCON-001`` to
``CFG-INCON-005``), and acknowledgement policy hygiene (``CFG-POLICY-001``)
using pure Python without importing compiled Rust extensions.
"""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from spyres.migrate._fortran_scan import (
    inline_includes,
    strip_fortran_comments,
)
from spyres.migrate.schema import MigrationEntry, MigrationStatus

if TYPE_CHECKING:
    from spyres.migrate.resolver import (
        ConflictWarning,
        ControlProvenance,
        ResolutionResult,
        SourceLocation,
        StageResolution,
    )

DEFAULT_CONFLICT_RULES_PATH = Path(__file__).with_name("conflict_rules.toml")
DEFAULT_Z_TOL = 1.0e-3
DEFAULT_MASS_TOL = 1.0e-3
DEFAULT_Y_TOL = 1.0e-3

_VALID_Z_TOL_ENV = 1.0e-12
_BIT_ROTATION = 4
_BIT_RSP2 = 6
_BIT_RSP = 15

_MOD_NUMERIC_KEYS = frozenset(
    {
        "M/Msun",
        "initial_z",
        "initial_y",
        "star_age",
        "Teff",
    }
)
_MOD_INT_KEYS = frozenset({"model_number", "n_shells", "species"})
_HYDRO_VAR_COLS = frozenset(
    {
        "lnd",
        "lnT",
        "lnR",
        "L",
        "dq",
        "v",
        "u",
        "w",
        "Hp_face",
        "lnPgas",
        "j_rot",
        "omega",
        "mlt_vc",
        "D_omega",
        "am_nu_rot",
    }
)
_ZFRACS_SCALE_MAP: dict[int, str] = {
    1: "ag89",
    2: "gn93",
    3: "gs98",
    4: "l03",
    5: "ags05",
    6: "a09",
    7: "l09",
    8: "a09",
    9: "mb22",
    10: "aag21",
}
_KAP_PREFIX_ABUND_FAMILIES: dict[str, str] = {
    "gn93": "gn93",
    "gn93_co": "gn93",
    "gs98": "gs98",
    "gs98_co": "gs98",
    "op_gs98": "gs98",
    "oplib_gs98": "gs98",
    "a09": "a09",
    "a09_co": "a09",
    "op_a09_nans_removed_by_hand": "a09",
    "oplib_agss09": "a09",
    "oplib_aag21": "aag21",
    "oplib_mb22": "mb22",
    "lowt_fa05_gs98": "gs98",
    "lowt_fa05_gn93": "gn93",
    "lowt_fa05_a09p": "a09",
    "lowt_af94_gn93": "gn93",
    "lowt_rt14_ag89": "ag89",
    "lowt_fa05_mb22": "mb22",
    "lowt_fa05_aag21": "aag21",
    "aesopus": "a09",
}
_NON_METAL_ISOS = frozenset({"neut", "prot", "h1", "h2", "h3", "he3", "he4"})
_INERT_WIND_REFS = (
    "kap/private/kap_eval.f90:520,631; kap/private/kap_eval.f90:432,447; "
    "star/private/winds.f90:336"
)


class AcknowledgementValidationError(ValueError):
    """Raised when an acknowledgement selector violates contract syntax."""


@dataclass(frozen=True)
class ModModelHeader:
    """Parsed metadata and isotope list from a MESA ``.mod`` file header."""

    path: str
    rel_path: str
    version_number: str = ""
    file_type: int | None = None
    m_msun: float | None = None
    initial_z: float | None = None
    initial_y: float | None = None
    net_name: str = ""
    species: int | None = None
    columns: tuple[str, ...] = ()
    isotope_names: tuple[str, ...] = ()
    lines_by_key: dict[str, int] = field(default_factory=dict)
    raw_lines_by_key: dict[str, str] = field(default_factory=dict)

    @property
    def has_rotation(self) -> bool:
        """Return True if saved model ``file_type`` sets rotation bit."""
        if self.file_type is None:
            return False
        return bool((self.file_type >> _BIT_ROTATION) & 1)

    @property
    def has_rsp(self) -> bool:
        """Return True if saved model ``file_type`` sets RSP bit."""
        if self.file_type is None:
            return False
        return bool((self.file_type >> _BIT_RSP) & 1)

    @property
    def has_rsp2(self) -> bool:
        """Return True if saved model ``file_type`` sets RSP2 bit."""
        if self.file_type is None:
            return False
        return bool((self.file_type >> _BIT_RSP2) & 1)


@dataclass(frozen=True)
class ConflictRuleTable:
    """Loaded declarative rule table from ``conflict_rules.toml``."""

    defaults: dict[tuple[str, str], Any]
    inert_key_overrides: dict[tuple[str, str], dict[str, Any]]
    inert_gate_predicates: tuple[dict[str, Any], ...]
    inert_mode_rules: tuple[dict[str, Any], ...]
    inert_ignored_rules: tuple[dict[str, Any], ...]
    blend_ordering_rules: tuple[dict[str, Any], ...]
    incon_refs: dict[str, Any]


@dataclass(frozen=True)
class SpyresConfigSpec:
    """Parsed ``spyres.toml`` (``spyres-config/1``) workspace policy."""

    path: str
    rel_path: str
    policy_mode: str = "warn"
    acknowledge: tuple[str, ...] = ()
    acknowledge_line: int | None = None
    acknowledge_text: str = ""
    section_entries: tuple[tuple[str, str, Any, int, str], ...] = ()


@dataclass(frozen=True)
class RuntimeStageContext:
    """Runtime model context passed into per-stage conflict evaluators."""

    base_dir: Path
    mesa_dir: Path | None = None
    loaded_mod: ModModelHeader | None = None
    is_binary_component: bool = False
    component_label: str = ""


def _parse_fortran_float(token: str) -> float | None:
    cleaned = token.strip().replace("D", "e").replace("d", "e")
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def _strip_quotes(token: str) -> str:
    s = token.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    return s


def parse_mod_header(
    mod_path: Path, *, base_dir: Path | None = None
) -> ModModelHeader | None:
    """Parse MESA ASCII ``.mod`` header metadata and isotope column list."""
    if not mod_path.is_file():
        return None
    try:
        text = mod_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    rel_path = mod_path.name
    if base_dir is not None:
        try:
            rel_path = (
                mod_path.resolve().relative_to(base_dir.resolve()).as_posix()
            )
        except ValueError:
            rel_path = str(mod_path)

    lines = text.splitlines()
    file_type: int | None = None
    values: dict[str, Any] = {}
    lines_by_key: dict[str, int] = {}
    raw_lines_by_key: dict[str, str] = {}
    columns: tuple[str, ...] = ()

    header_started = False
    header_done = False
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            if header_started and values:
                header_done = True
            continue
        if stripped.startswith("!"):
            continue

        if not header_started:
            if "--" in stripped:
                prefix = stripped.split("--", 1)[0].strip()
                if prefix.lstrip("-+").isdigit():
                    file_type = int(prefix)
            header_started = True
            continue

        if header_done:
            tokens = stripped.split()
            columns = tuple(tokens)
            break

        parts = stripped.split(None, 1)
        if len(parts) < 2:
            continue
        key, raw_val = parts[0], parts[1].strip()
        if key in _MOD_NUMERIC_KEYS:
            parsed_f = _parse_fortran_float(raw_val)
            if parsed_f is not None:
                values[key] = parsed_f
                lines_by_key[key] = line_no
                raw_lines_by_key[key] = stripped
        elif key in _MOD_INT_KEYS:
            if raw_val.lstrip("-+").isdigit():
                values[key] = int(raw_val)
                lines_by_key[key] = line_no
                raw_lines_by_key[key] = stripped
        elif key in ("version_number", "net_name"):
            values[key] = _strip_quotes(raw_val)
            lines_by_key[key] = line_no
            raw_lines_by_key[key] = stripped
        elif "--" not in stripped and key not in _HYDRO_VAR_COLS:
            # Handle trailing numeric/header fields before column block.
            lines_by_key[key] = line_no
            raw_lines_by_key[key] = stripped

    species_val = values.get("species")
    species_count = species_val if isinstance(species_val, int) else None
    iso_names: tuple[str, ...] = ()
    if columns:
        if species_count is not None and 0 < species_count <= len(columns):
            iso_names = tuple(c.lower() for c in columns[-species_count:])
        else:
            iso_names = tuple(
                c.lower() for c in columns if c not in _HYDRO_VAR_COLS
            )

    return ModModelHeader(
        path=str(mod_path),
        rel_path=rel_path,
        version_number=str(values.get("version_number", "")),
        file_type=file_type,
        m_msun=values.get("M/Msun"),
        initial_z=values.get("initial_z"),
        initial_y=values.get("initial_y"),
        net_name=str(values.get("net_name", "")),
        species=species_count,
        columns=columns,
        isotope_names=iso_names,
        lines_by_key=lines_by_key,
        raw_lines_by_key=raw_lines_by_key,
    )


def _find_net_file(
    net_name: str, mesa_dir: Path | None, base_dir: Path | None
) -> Path | None:
    cleaned = net_name.strip().strip("'\"")
    if not cleaned:
        return None
    if base_dir is not None:
        local = base_dir / cleaned
        if local.is_file():
            return local
    if mesa_dir is not None:
        candidate = mesa_dir / "data" / "net_data" / "nets" / cleaned
        if candidate.is_file():
            return candidate
    return None


def _parse_net_iso_tokens(body: str) -> set[str]:
    isos: set[str] = set()
    cleaned = re.sub(r"!.*", "", body)
    tokens = [t for t in re.split(r"[\s,]+", cleaned.strip()) if t]
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx].lower()
        if (
            tok.isalpha()
            and idx + 2 < len(tokens)
            and tokens[idx + 1].isdigit()
            and tokens[idx + 2].isdigit()
        ):
            lo = int(tokens[idx + 1])
            hi = int(tokens[idx + 2])
            for mass_num in range(lo, hi + 1):
                isos.add(f"{tok}{mass_num}")
            idx += 3
            continue
        if re.fullmatch(r"[a-z]+\d+|neut|prot", tok):
            isos.add(tok)
        idx += 1
    return isos


def _collect_net_isos_recursive(
    net_path: Path,
    mesa_dir: Path | None,
    base_dir: Path | None,
    seen: set[Path],
) -> set[str]:
    resolved = net_path.resolve()
    if resolved in seen:
        return set()
    seen.add(resolved)
    text = net_path.read_text(encoding="utf-8", errors="replace")
    isos: set[str] = set()

    for inc_match in re.finditer(
        r"include\s+['\"]([^'\"]+)['\"]", text, flags=re.IGNORECASE
    ):
        sub_path = _find_net_file(inc_match.group(1), mesa_dir, base_dir)
        if sub_path is not None:
            isos.update(
                _collect_net_isos_recursive(sub_path, mesa_dir, base_dir, seen)
            )

    for block_match in re.finditer(
        r"add_isos(?:_and_reactions)?\s*\((.*?)\)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        isos.update(_parse_net_iso_tokens(block_match.group(1)))

    return isos


def load_net_isotopes(
    net_name: str,
    mesa_dir: Path | None,
    *,
    base_dir: Path | None = None,
) -> frozenset[str] | None:
    """Return isotope set declared by a MESA ``.net`` file when available."""
    target = _find_net_file(net_name, mesa_dir, base_dir)
    if target is None:
        return None
    isos = _collect_net_isos_recursive(target, mesa_dir, base_dir, set())
    return frozenset(isos) if isos else None


_EXTRAS_RELAX_CALL_RE = re.compile(
    r"\bcall\s+(star_relax_[a-z0-9_]+)\b", re.IGNORECASE
)
_RELAX_PHASE_BOOL_FLAGS: tuple[str, ...] = (
    # Model construction triggers (star/private/init.f90:1077-1118;
    # star/job/run_star_support.f90:1788-1795).
    "create_pre_main_sequence_model",
    "create_initial_model",
    "create_rsp_model",
    "create_rsp2_model",
    "create_merger_model",
    # Mass, core, and surface cut relaxation
    # (star/job/run_star_support.f90:2422-2492;
    # star/private/remove_shells.f90:1024-1030).
    "relax_mass",
    "relax_initial_mass",
    "relax_mass_to_remove_h_env",
    "relax_initial_mass_to_remove_h_env",
    "relax_mass_scale",
    "relax_initial_mass_scale",
    "relax_core",
    "relax_initial_core",
    "remove_surface_by_relax_to_star_cut",
    # Composition, Z, Y, and accretion composition
    # (star/job/run_star_support.f90:2236-2242,2386-2415).
    "relax_z",
    "relax_initial_z",
    "relax_y",
    "relax_initial_y",
    "relax_initial_composition",
    "relax_initial_to_xaccrete",
    # Nuclear, opacity, and surface dq factor relaxation
    # (star/job/run_star_support.f90:2435-2462).
    "relax_dxdt_nuc_factor",
    "relax_initial_dxdt_nuc_factor",
    "relax_eps_nuc_factor",
    "relax_initial_eps_nuc_factor",
    "relax_opacity_max",
    "relax_initial_opacity_max",
    "relax_max_surf_dq",
    "relax_initial_max_surf_dq",
    # Center boundary relaxation (star/job/run_star_support.f90:2502-2530).
    "relax_m_center",
    "relax_initial_m_center",
    "relax_r_center",
    "relax_initial_r_center",
    "relax_v_center",
    "relax_initial_v_center",
    "relax_l_center",
    "relax_initial_l_center",
    # Atmosphere, opacity factor, irradiation, and mass_change
    # (star/job/run_star_support.f90:2534-2585).
    "relax_tsurf_factor",
    "relax_initial_tsurf_factor",
    "relax_tau_factor",
    "relax_initial_tau_factor",
    "relax_opacity_factor",
    "relax_initial_opacity_factor",
    "relax_irradiation",
    "relax_initial_irradiation",
    "relax_mass_change",
    "relax_initial_mass_change",
    # Angular momentum and entropy (star/job/run_star_support.f90:2886,3007).
    "relax_initial_angular_momentum",
    "relax_initial_entropy",
    # Rotation relaxation (star/job/run_star_support.f90:1029-1064,2593-2658).
    "relax_omega",
    "relax_initial_omega",
    "relax_omega_div_omega_crit",
    "relax_initial_omega_div_omega_crit",
    "relax_surface_rotation_v",
    "relax_initial_surface_rotation_v",
    "near_zams_relax_omega",
    "near_zams_relax_omega_div_omega_crit",
    "near_zams_relax_initial_surface_rotation_v",
)
_RELAX_PHASE_POS_FLAGS: tuple[str, ...] = (
    "relax_tau_factor_after_core_he_burn",
    "relax_tau_factor_after_core_c_burn",
)


@lru_cache(maxsize=4)
def _load_mesa_defaults_map(mesa_dir_str: str) -> dict[tuple[str, str], Any]:
    """Derive scalar default values from MESA .defaults via resolver."""
    from spyres.migrate.resolver import load_mesa_defaults_bundle

    bundle = load_mesa_defaults_bundle(Path(mesa_dir_str))
    out: dict[tuple[str, str], Any] = {}
    for nl, chunks in bundle.items():
        nl_l = nl.lower()
        for _label, assigns in chunks:
            for a in assigns:
                if a.subscript is None and not a.is_slice:
                    out[(nl_l, a.key.lower())] = a.value
    return out


def _apply_mesa_defaults(
    tbl: ConflictRuleTable, mesa_dir: Path | None
) -> ConflictRuleTable:
    if mesa_dir is None:
        return tbl
    mesa_map = _load_mesa_defaults_map(str(mesa_dir.resolve()))
    if not mesa_map:
        return tbl
    merged = {**tbl.defaults, **mesa_map}
    return ConflictRuleTable(
        defaults=merged,
        inert_key_overrides=tbl.inert_key_overrides,
        inert_gate_predicates=tbl.inert_gate_predicates,
        inert_mode_rules=tbl.inert_mode_rules,
        inert_ignored_rules=tbl.inert_ignored_rules,
        blend_ordering_rules=tbl.blend_ordering_rules,
        incon_refs=tbl.incon_refs,
    )


@lru_cache(maxsize=128)
def _find_extras_relax_calls(
    base_dir_str: str,
) -> tuple[tuple[str, int, str], ...]:
    """Scan case src/run_*_extras.f90 for active calls to star_relax_*."""
    base_dir = Path(base_dir_str)
    src_dir = base_dir / "src"
    if not src_dir.is_dir():
        return ()
    found: list[tuple[str, int, str]] = []
    seen: set[tuple[str, int, str]] = set()
    for fname in ("run_star_extras.f90", "run_binary_extras.f90"):
        fpath = src_dir / fname
        if not fpath.is_file():
            continue
        located = inline_includes(fpath, (src_dir, base_dir))
        for loc_src, line_no, raw_line in located:
            code = strip_fortran_comments(raw_line, blank_strings=True)
            if not code.strip():
                continue
            for match in _EXTRAS_RELAX_CALL_RE.finditer(code):
                routine = match.group(1).lower()
                loc_path = Path(loc_src)
                try:
                    rel = loc_path.resolve().relative_to(base_dir.resolve())
                    rel_s = rel.as_posix()
                except ValueError:
                    rel_s = loc_path.name
                item = (rel_s, line_no, routine)
                if item not in seen:
                    seen.add(item)
                    found.append(item)
    return tuple(sorted(found))


@lru_cache(maxsize=4)
def load_conflict_rules(path: Path | None = None) -> ConflictRuleTable:
    """Load and cache the declarative conflict rules TOML specification."""
    target = DEFAULT_CONFLICT_RULES_PATH if path is None else Path(path)
    raw = tomllib.loads(target.read_text(encoding="utf-8"))
    defaults: dict[tuple[str, str], Any] = {}
    for nl, entries in raw.get("defaults", {}).items():
        if isinstance(entries, Mapping):
            for k, val in entries.items():
                defaults[(str(nl).lower(), str(k).lower())] = val

    overrides: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in raw.get("inert_key_overrides", []):
        if isinstance(entry, Mapping):
            k_tuple = (
                str(entry.get("namelist", "")).lower(),
                str(entry.get("key", "")).lower(),
            )
            overrides[k_tuple] = dict(entry)

    return ConflictRuleTable(
        defaults=defaults,
        inert_key_overrides=overrides,
        inert_gate_predicates=tuple(raw.get("inert_gate_predicates", ())),
        inert_mode_rules=tuple(raw.get("inert_mode_rules", ())),
        inert_ignored_rules=tuple(raw.get("inert_ignored_rules", ())),
        blend_ordering_rules=tuple(raw.get("blend_ordering_rules", ())),
        incon_refs=dict(raw.get("incon_refs", {})),
    )


@lru_cache(maxsize=1)
def _load_migration_controls() -> dict[tuple[str, str], MigrationEntry]:
    """Load V2-M1 migration map entries safely without raising in wheel."""
    try:
        from spyres.migrate.store import (
            default_map_dir,
            load_migration_map_with_errors,
        )

        m_map, _errs = load_migration_map_with_errors(default_map_dir())
    except (FileNotFoundError, OSError, ValueError):
        return {}
    if m_map is None:
        return {}
    out: dict[tuple[str, str], MigrationEntry] = {}
    for entry in m_map.entries:
        if entry.namelist:
            out[(entry.namelist.lower(), entry.mesa_name.lower())] = entry
    return out


_ACK_RULE_CODE_RE = re.compile(
    r"^CFG-(?:OVR|INERT|INCON|STAGE|RTW|POLICY)-\d{3}$", re.IGNORECASE
)


def validate_acknowledgements(acknowledged: Sequence[str]) -> list[str]:
    """Validate and normalize acknowledgement patterns per settings contract.

    Accepts exact bare rule codes (``CFG-OVR-002``) and scoped
    ``<rule_code>:<subject>`` entries. Rejects wildcards (``*``), bare class
    prefixes (``CFG-OVR``), empty subjects (``CFG-OVR-002:``), and malformed
    tokens.
    """
    cleaned: list[str] = []
    for raw in acknowledged:
        ack = raw.strip()
        if not ack:
            continue
        if "*" in ack:
            raise AcknowledgementValidationError(
                f"Wildcard acknowledgement {ack!r} is forbidden; "
                "expected exact '<rule_code>' or '<rule_code>:<subject>'."
            )
        if ":" in ack:
            rule_part, subj_part = ack.split(":", 1)
            if not _ACK_RULE_CODE_RE.fullmatch(rule_part) or not (
                subj_part.strip()
            ):
                raise AcknowledgementValidationError(
                    f"Malformed scoped acknowledgement {ack!r}; "
                    "expected '<rule_code>:<non-empty subject>'."
                )
        elif not _ACK_RULE_CODE_RE.fullmatch(ack):
            raise AcknowledgementValidationError(
                f"Invalid acknowledgement {ack!r}; expected exact "
                "'<rule_code>' (e.g. 'CFG-OVR-002') or "
                "'<rule_code>:<subject>'."
            )
        cleaned.append(ack)
    return cleaned


def load_spyres_config(
    config_path: Path, *, base_dir: Path | None = None
) -> SpyresConfigSpec | None:
    """Parse ``spyres.toml`` (``spyres-config/1``) policy and defaults."""
    if not config_path.is_file():
        return None
    raw_text = config_path.read_text(encoding="utf-8", errors="replace")
    data = tomllib.loads(raw_text)
    rel = config_path.name
    if base_dir is not None:
        try:
            rel = (
                config_path.resolve().relative_to(base_dir.resolve()).as_posix()
            )
        except ValueError:
            rel = str(config_path)

    policy = data.get("policy", {})
    mode = str(policy.get("mode", "warn")).strip().lower() or "warn"
    raw_acks = policy.get("acknowledge", [])
    acks = tuple(validate_acknowledgements([str(x) for x in raw_acks]))

    lines = raw_text.splitlines()
    ack_line: int | None = None
    ack_text = ""
    for idx, ln in enumerate(lines, start=1):
        if re.match(r"^\s*acknowledge\s*=", ln):
            ack_line = idx
            ack_text = ln.strip()
            break

    section_entries: list[tuple[str, str, Any, int, str]] = []
    current_section: str | None = None
    known_nls = {
        "star_job",
        "eos",
        "kap",
        "controls",
        "pgstar",
        "binary_job",
        "binary_controls",
        "pgbinary",
        "astero_search_controls",
        "astero_pgstar_controls",
        "colors",
    }
    for idx, ln in enumerate(lines, start=1):
        hdr_match = re.match(r"^\s*\[([A-Za-z0-9_]+)\]\s*$", ln)
        if hdr_match:
            hdr = hdr_match.group(1).lower()
            current_section = hdr if hdr in known_nls else None
            continue
        if current_section is None:
            continue
        sec_tbl = data.get(current_section, {})
        if not isinstance(sec_tbl, Mapping):
            continue
        assign_match = re.match(r"^\s*([A-Za-z0-9_]+)\s*=", ln)
        if assign_match:
            key = assign_match.group(1)
            for k_raw, v_raw in sec_tbl.items():
                if k_raw.lower() == key.lower():
                    section_entries.append(
                        (current_section, k_raw, v_raw, idx, ln.strip())
                    )
                    break

    return SpyresConfigSpec(
        path=str(config_path),
        rel_path=rel,
        policy_mode=mode,
        acknowledge=acks,
        acknowledge_line=ack_line,
        acknowledge_text=ack_text,
        section_entries=tuple(section_entries),
    )


def load_cli_overrides(
    overrides_path: Path, *, base_dir: Path | None = None
) -> list[tuple[str, str, Any, str, str, int]]:
    """Load ``cli_overrides.toml`` (``spyres-cli-overrides/1``) entries."""
    if not overrides_path.is_file():
        return []
    raw_text = overrides_path.read_text(encoding="utf-8", errors="replace")
    data = tomllib.loads(raw_text)
    rel = overrides_path.name
    if base_dir is not None:
        try:
            rel = (
                overrides_path.resolve()
                .relative_to(base_dir.resolve())
                .as_posix()
            )
        except ValueError:
            rel = str(overrides_path)

    lines = raw_text.splitlines()
    out: list[tuple[str, str, Any, str, str, int]] = []
    current_section: str | None = None
    skip_keys = {"schema", "caller_site", "arg"}
    for idx, ln in enumerate(lines, start=1):
        hdr_match = re.match(r"^\s*\[([A-Za-z0-9_]+)\]\s*$", ln)
        if hdr_match:
            current_section = hdr_match.group(1).lower()
            continue
        if current_section is None or current_section in skip_keys:
            continue
        sec_tbl = data.get(current_section, {})
        if not isinstance(sec_tbl, Mapping):
            continue
        assign_match = re.match(r"^\s*([A-Za-z0-9_]+)\s*=", ln)
        if assign_match:
            key = assign_match.group(1)
            for k_raw, v_raw in sec_tbl.items():
                if k_raw.lower() == key.lower():
                    out.append(
                        (
                            current_section,
                            k_raw,
                            v_raw,
                            ln.strip(),
                            rel,
                            idx,
                        )
                    )
                    break
    return out


EXTRAS_RUNTIME_SPEC_SCHEMA = "spyres-extras-runtime-spec/1"
_JULIAN_YEAR_SEC = 31557600.0
_RTW_WRITE_KINDS: frozenset[str] = frozenset({"ExplicitOverride", "ExtrasHook"})


@dataclass(frozen=True)
class ExtrasRuntimeCall:
    """One runtime override or extras hook from ``extras_override.toml``."""

    kind: str
    model_number: int | None
    stage_id: str
    namelist: str
    key: str
    old_value: Any
    new_value: Any
    actor: str
    reason: str
    retry_context: str
    key_source: SourceLocation
    value_source: SourceLocation
    key_line_text: str
    value_line_text: str


def _parse_call_line_spans(
    raw_text: str, rel: str
) -> list[dict[str, tuple[int, str]]]:
    """Capture 1-based line spans and text for each ``[[calls]]`` block."""
    blocks: list[dict[str, tuple[int, str]]] = []
    cur: dict[str, tuple[int, str]] | None = None
    for idx, ln in enumerate(raw_text.splitlines(), start=1):
        if re.match(r"^\s*\[\[calls\]\]\s*$", ln):
            cur = {}
            blocks.append(cur)
            continue
        if cur is None:
            continue
        if re.match(r"^\s*\[", ln):
            cur = None
            continue
        m = re.match(r"^\s*([A-Za-z0-9_]+)\s*=", ln)
        if m:
            cur[m.group(1).lower()] = (idx, ln.strip())
    _ = rel
    return blocks


def load_extras_overrides(
    overrides_path: Path, *, base_dir: Path | None = None
) -> list[ExtrasRuntimeCall]:
    """Load ``extras_override.toml`` (``spyres-extras-runtime-spec/1``)."""
    from spyres.migrate.resolver import SourceLocation

    if not overrides_path.is_file():
        return []
    raw_text = overrides_path.read_text(encoding="utf-8", errors="replace")
    data = tomllib.loads(raw_text)
    schema = data.get("schema")
    if schema != EXTRAS_RUNTIME_SPEC_SCHEMA:
        raise ValueError(
            f"{overrides_path}: expected schema "
            f"{EXTRAS_RUNTIME_SPEC_SCHEMA!r}, got {schema!r}."
        )
    rel = overrides_path.name
    if base_dir is not None:
        try:
            rel = (
                overrides_path.resolve()
                .relative_to(base_dir.resolve())
                .as_posix()
            )
        except ValueError:
            rel = str(overrides_path)

    raw_calls = data.get("calls", [])
    if not isinstance(raw_calls, list):
        raise ValueError(f"{overrides_path}: 'calls' must be a list.")
    spans = _parse_call_line_spans(raw_text, rel)
    out: list[ExtrasRuntimeCall] = []
    for i, item in enumerate(raw_calls):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"{overrides_path}: calls[{i}] must be a TOML table."
            )
        kind = str(item.get("kind", "")).strip()
        if kind not in _RTW_WRITE_KINDS:
            raise ValueError(
                f"{overrides_path}: calls[{i}].kind {kind!r} must be one of "
                f"{sorted(_RTW_WRITE_KINDS)}."
            )
        nl = str(item.get("namelist", "")).strip().lower()
        key = str(item.get("key", "")).strip()
        actor = str(item.get("actor", "")).strip()
        reason = str(item.get("reason", "")).strip()
        if not nl or not key:
            raise ValueError(
                f"{overrides_path}: calls[{i}] requires non-empty "
                "namelist and key."
            )
        if kind == "ExplicitOverride" and (not actor or not reason):
            raise ValueError(
                f"{overrides_path}: calls[{i}] ExplicitOverride requires "
                "non-empty actor and reason."
            )
        raw_mn = item.get("model_number")
        model_number = (
            raw_mn
            if isinstance(raw_mn, int) and not isinstance(raw_mn, bool)
            else None
        )
        span = spans[i] if i < len(spans) else {}
        key_ln, key_txt = span.get("key", (1, f'key = "{key}"'))
        val_ln, val_txt = span.get("new_value", (key_ln, ""))
        out.append(
            ExtrasRuntimeCall(
                kind=kind,
                model_number=model_number,
                stage_id=str(item.get("stage_id", "stage_1")).strip()
                or "stage_1",
                namelist=nl,
                key=key,
                old_value=item.get("old_value"),
                new_value=item.get("new_value"),
                actor=actor,
                reason=reason,
                retry_context=str(item.get("retry_context", "accepted")),
                key_source=SourceLocation(rel, key_ln, nl),
                value_source=SourceLocation(rel, val_ln, nl),
                key_line_text=key_txt,
                value_line_text=val_txt,
            )
        )
    return out


def _next_stage_seq(stage: StageResolution) -> int:
    """Return the next monotonic sequence number across resolved entries."""
    best = 0
    for ctrl in stage.resolved.values():
        for ev in ctrl.history:
            if ev.seq > best:
                best = ev.seq
    return best + 1


def _append_runtime_write(
    stage: StageResolution,
    *,
    namelist: str,
    key: str,
    value: Any,
    raw_token: str,
    kind: Any,
    source: SourceLocation,
    model_number: int | None,
    reason: str | None = None,
    actor: str | None = None,
) -> ControlProvenance:
    """Append one runtime write event and update effective value in place."""
    from spyres.migrate.resolver import ControlProvenance, WriteEvent

    nl_l = namelist.lower()
    key_l = key.lower()
    pair = (nl_l, key_l)
    entry = stage.resolved.get(pair)
    if entry is None:
        entry = ControlProvenance(
            key=key_l,
            namelist=nl_l,
            effective_value=value,
            display_key=key,
        )
        stage.resolved[pair] = entry
    ev = WriteEvent(
        seq=_next_stage_seq(stage),
        stage_id=stage.stage_id,
        model_number=model_number,
        kind=kind,
        subscript=None,
        value=value,
        raw_token=raw_token,
        source=source,
        reason=reason,
        actor=actor,
    )
    entry.history.append(ev)
    entry.effective_value = value
    return entry


def _evaluate_rtw_001(
    stage: StageResolution,
    rules: ConflictRuleTable,
    ctx: RuntimeStageContext,
    reg: Mapping[tuple[str, str], MigrationEntry],
) -> list[ConflictWarning]:
    """Emit Class 5 ``CFG-RTW-001`` diagnostics for ``star_job`` actions."""
    from spyres.migrate.resolver import ConflictWarning, WriteKind

    if ctx.is_binary_component:
        return []
    defaults = rules.defaults
    warnings: list[ConflictWarning] = []

    irrad_flag: str | None = None
    for cand in ("set_irradiation", "set_initial_irradiation"):
        if bool(_eff_val(stage, "star_job", cand, defaults)):
            irrad_flag = cand
            break
    if irrad_flag is not None and _is_explicit(
        stage, "star_job", "set_to_this_irrad_flux"
    ):
        new_flux = _eff_val(
            stage, "star_job", "set_to_this_irrad_flux", defaults
        )
        prior_flux = _eff_val(stage, "controls", "irradiation_flux", defaults)
        if new_flux != prior_flux:
            flag_src = _last_source(stage, "star_job", irrad_flag)
            target_src = _last_source(
                stage, "star_job", "set_to_this_irrad_flux"
            )
            prior_src = _last_source(stage, "controls", "irradiation_flux")
            if target_src is not None:
                _append_runtime_write(
                    stage,
                    namelist="controls",
                    key="irradiation_flux",
                    value=new_flux,
                    raw_token=repr(new_flux),
                    kind=WriteKind.STAR_JOB_ACTION,
                    source=target_src,
                    model_number=0,
                    reason=f"star_job:{irrad_flag}",
                    actor=f"star_job:{irrad_flag}",
                )
            subj = "controls.irradiation_flux"
            srcs = tuple(
                s for s in (flag_src, target_src, prior_src) if s is not None
            )
            warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-RTW-001:{subj}",
                    rule="CFG-RTW-001",
                    subject=subj,
                    warning_class="runtime_write",
                    severity="warn",
                    stage_id=stage.stage_id,
                    message=(
                        f"star_job {irrad_flag} overwrites {subj} "
                        f"({prior_flux!r} -> {new_flux!r}) at model_number 0."
                    ),
                    sources=srcs,
                    details={
                        "effective_value": new_flux,
                        "prior_value": prior_flux,
                        "model_number": 0,
                        "actor": f"star_job:{irrad_flag}",
                        "upstream_ref": (
                            "star/job/run_star_support.f90:2357-2362"
                        ),
                    },
                )
            )

    omega_flag = bool(_eff_val(stage, "star_job", "set_omega", defaults)) or (
        bool(_eff_val(stage, "star_job", "set_initial_omega", defaults))
    )
    surf_flag_name: str | None = None
    for cand in ("set_surface_rotation_v", "set_initial_surface_rotation_v"):
        if bool(_eff_val(stage, "star_job", cand, defaults)):
            surf_flag_name = cand
            break
    if (
        omega_flag
        and surf_flag_name is not None
        and _is_explicit(stage, "star_job", "new_omega")
    ):
        prior_omega = _eff_val(stage, "star_job", "new_omega", defaults)
        surf_v = _eff_val(stage, "star_job", "new_surface_rotation_v", defaults)
        ctrl_omega = stage.resolved.get(("star_job", "new_omega"))
        subj = _canon_subject("star_job", "new_omega", ctrl_omega, reg)
        srcs = tuple(
            s
            for s in (
                _last_source(stage, "star_job", "new_omega"),
                _last_source(stage, "star_job", surf_flag_name),
                _last_source(stage, "star_job", "new_surface_rotation_v"),
            )
            if s is not None
        )
        warnings.append(
            ConflictWarning(
                warning_id=f"CFG-RTW-001:{subj}",
                rule="CFG-RTW-001",
                subject=subj,
                warning_class="runtime_write",
                severity="warn",
                stage_id=stage.stage_id,
                message=(
                    f"star_job {surf_flag_name} overwrites {subj} "
                    f"({prior_omega!r}) from new_surface_rotation_v "
                    f"({surf_v!r}) at model_number 0."
                ),
                sources=srcs,
                details={
                    "effective_value": {
                        "star_job.new_surface_rotation_v": surf_v,
                        "derived_expr": "new_surface_rotation_v*1e5/r(1)",
                    },
                    "prior_value": prior_omega,
                    "model_number": 0,
                    "actor": f"star_job:{surf_flag_name}",
                    "upstream_ref": "star/job/run_star_support.f90:2158-2165",
                },
            )
        )
    return warnings


def _evaluate_rtw_002(
    stage: StageResolution,
    rules: ConflictRuleTable,
    ctx: RuntimeStageContext,
) -> list[ConflictWarning]:
    """Emit Class 5 ``CFG-RTW-002`` warnings from ``extras_override.toml``."""
    from spyres.migrate.resolver import ConflictWarning, WriteKind

    if ctx.is_binary_component:
        return []
    calls = load_extras_overrides(
        ctx.base_dir / "extras_override.toml", base_dir=ctx.base_dir
    )
    if not calls:
        return []
    warnings: list[ConflictWarning] = []
    defaults = rules.defaults
    for call in calls:
        prior_val = (
            _eff_val(stage, call.namelist, call.key, defaults)
            if call.old_value is None
            else call.old_value
        )
        prior_src = _last_source(stage, call.namelist, call.key)
        wkind = (
            WriteKind.EXPLICIT_OVERRIDE
            if call.kind == "ExplicitOverride"
            else WriteKind.EXTRAS_HOOK
        )
        _append_runtime_write(
            stage,
            namelist=call.namelist,
            key=call.key,
            value=call.new_value,
            raw_token=repr(call.new_value),
            kind=wkind,
            source=call.value_source,
            model_number=call.model_number,
            reason=call.reason or None,
            actor=call.actor or None,
        )
        subj = f"{call.namelist}.{call.key}"
        srcs = tuple(
            s
            for s in (prior_src, call.key_source, call.value_source)
            if s is not None
        )
        details: dict[str, Any] = {
            "effective_value": call.new_value,
            "prior_value": prior_val,
            "model_number": call.model_number,
            "kind": call.kind,
            "retry_context": call.retry_context,
            "upstream_ref": "star/job/run_star_support.f90:212,733",
        }
        if call.actor:
            details["actor"] = call.actor
        if call.reason:
            details["reason"] = call.reason
        warnings.append(
            ConflictWarning(
                warning_id=f"CFG-RTW-002:{subj}",
                rule="CFG-RTW-002",
                subject=subj,
                warning_class="runtime_write",
                severity="warn",
                stage_id=stage.stage_id,
                message=(
                    f"{call.kind} mutates {subj} "
                    f"({prior_val!r} -> {call.new_value!r}) "
                    f"at model_number {call.model_number}."
                ),
                sources=srcs,
                details=details,
            )
        )
    return warnings


def _evaluate_rtw_003(
    stage: StageResolution,
    rules: ConflictRuleTable,
    ctx: RuntimeStageContext,
) -> list[ConflictWarning]:
    """Emit Class 5 ``CFG-RTW-003`` note diagnostics for internal writes."""
    from spyres.migrate.resolver import ConflictWarning, WriteKind

    if ctx.is_binary_component:
        return []
    defaults = rules.defaults
    hi_t_lim = _eff_val(stage, "controls", "max_timestep_hi_t_limit", defaults)
    if (
        not isinstance(hi_t_lim, (int, float))
        or isinstance(hi_t_lim, bool)
        or float(hi_t_lim) <= 0.0
        or not _is_explicit(stage, "controls", "hi_t_max_years_for_timestep")
    ):
        return []
    hi_t_yrs = _eff_val(
        stage, "controls", "hi_t_max_years_for_timestep", defaults
    )
    if not isinstance(hi_t_yrs, (int, float)) or isinstance(hi_t_yrs, bool):
        return []
    prior_yrs = _eff_val(stage, "controls", "max_years_for_timestep", defaults)
    if prior_yrs == hi_t_yrs:
        return []

    prior_ts = _eff_val(stage, "controls", "max_timestep", defaults)
    if prior_ts is None:
        prior_ts = 0.0
    new_ts = _JULIAN_YEAR_SEC * float(hi_t_yrs)
    src_yrs = _last_source(stage, "controls", "max_years_for_timestep")
    src_lim = _last_source(stage, "controls", "max_timestep_hi_t_limit")
    src_hi = _last_source(stage, "controls", "hi_t_max_years_for_timestep")

    if src_hi is not None:
        _append_runtime_write(
            stage,
            namelist="controls",
            key="max_years_for_timestep",
            value=float(hi_t_yrs),
            raw_token=repr(float(hi_t_yrs)),
            kind=WriteKind.MESA_INTERNAL_WRITE,
            source=src_hi,
            model_number=None,
            reason="evolve:hi_t_max_timestep",
            actor="mesa:evolve.f90:705-709",
        )
        _append_runtime_write(
            stage,
            namelist="controls",
            key="max_timestep",
            value=new_ts,
            raw_token=repr(new_ts),
            kind=WriteKind.MESA_INTERNAL_WRITE,
            source=src_hi,
            model_number=None,
            reason="evolve:hi_t_max_timestep",
            actor="mesa:evolve.f90:705-710",
        )

    site_id = "evolve:hi_t_max_timestep"
    return [
        ConflictWarning(
            warning_id=(
                "CFG-RTW-003:controls.max_years_for_timestep@evolve_hi_t_limit"
            ),
            rule="CFG-RTW-003",
            subject="controls.max_years_for_timestep@evolve_hi_t_limit",
            warning_class="runtime_write",
            severity="note",
            stage_id=stage.stage_id,
            message=(
                f"MESA internal site {site_id} updates "
                f"controls.max_years_for_timestep ({prior_yrs!r} -> "
                f"{float(hi_t_yrs)!r})."
            ),
            sources=tuple(
                s for s in (src_yrs, src_lim, src_hi) if s is not None
            ),
            details={
                "effective_value": float(hi_t_yrs),
                "prior_value": prior_yrs,
                "site_id": site_id,
                "upstream_ref": "star/private/evolve.f90:705-709",
            },
        ),
        ConflictWarning(
            warning_id="CFG-RTW-003:controls.max_timestep@evolve_hi_t_limit",
            rule="CFG-RTW-003",
            subject="controls.max_timestep@evolve_hi_t_limit",
            warning_class="runtime_write",
            severity="note",
            stage_id=stage.stage_id,
            message=(
                f"MESA internal site {site_id} updates "
                f"controls.max_timestep ({prior_ts!r} -> {new_ts!r})."
            ),
            sources=tuple(s for s in (src_lim, src_hi) if s is not None),
            details={
                "effective_value": new_ts,
                "prior_value": prior_ts,
                "site_id": site_id,
                "upstream_ref": "star/private/evolve.f90:705-710",
            },
        ),
    ]


def _canon_name(
    nl: str,
    key: str,
    ctrl: ControlProvenance | None,
    reg: Mapping[tuple[str, str], MigrationEntry],
) -> str:
    entry = reg.get((nl.lower(), key.lower()))
    if entry is not None and entry.mesa_name:
        return entry.mesa_name
    if ctrl is not None and ctrl.display_key:
        return ctrl.display_key.split("(", 1)[0]
    return key


def _canon_subject(
    nl: str,
    key: str,
    ctrl: ControlProvenance | None,
    reg: Mapping[tuple[str, str], MigrationEntry],
    *,
    slot: str | None = None,
    prefix: str = "",
) -> str:
    name = _canon_name(nl, key, ctrl, reg)
    base = f"{nl}.{name}"
    if slot is not None and slot != "":
        base = f"{base}({slot})"
    return f"{prefix}{base}" if prefix else base


def _eff_val(
    stage: StageResolution,
    nl: str,
    key: str,
    defaults: Mapping[tuple[str, str], Any],
) -> Any:
    ctrl = stage.resolved.get((nl.lower(), key.lower()))
    if ctrl is not None:
        return ctrl.effective_value
    return defaults.get((nl.lower(), key.lower()))


def _is_explicit(stage: StageResolution, nl: str, key: str) -> bool:
    ctrl = stage.resolved.get((nl.lower(), key.lower()))
    if ctrl is None:
        return False
    return not ctrl.is_default_only


def _last_source(
    stage: StageResolution,
    nl: str,
    key: str,
    *,
    slot: str | None = None,
) -> SourceLocation | None:
    ctrl = stage.resolved.get((nl.lower(), key.lower()))
    if ctrl is None or not ctrl.history:
        return None
    if slot is not None:
        for ev in reversed(ctrl.history):
            if ev.subscript == slot and str(ev.kind) != "MesaDefault":
                return ev.source
    for ev in reversed(ctrl.history):
        if str(ev.kind) != "MesaDefault":
            return ev.source
    return ctrl.history[-1].source


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    return None


def _rel_differs(lhs: float, rhs: float, tol: float) -> bool:
    scale = max(abs(lhs), abs(rhs), _VALID_Z_TOL_ENV)
    return abs(lhs - rhs) > tol * scale


def _rotation_flag_active(
    stage: StageResolution,
    defaults: Mapping[tuple[str, str], Any],
    mod_hdr: ModModelHeader | None,
) -> tuple[bool, Any, SourceLocation | None]:
    """Compute effective ``rotation_flag`` from star_job actions & .mod bits."""
    chg = bool(_eff_val(stage, "star_job", "change_rotation_flag", defaults))
    chg_i = bool(
        _eff_val(stage, "star_job", "change_initial_rotation_flag", defaults)
    )
    if chg or chg_i:
        new_rot = bool(
            _eff_val(stage, "star_job", "new_rotation_flag", defaults)
        )
        src = _last_source(stage, "star_job", "new_rotation_flag") or (
            _last_source(stage, "star_job", "change_rotation_flag")
            or _last_source(stage, "star_job", "change_initial_rotation_flag")
        )
        return new_rot, new_rot, src

    # do_rotation_near_zams automatically sets rotation_flag = .true.
    near_zams_triggers = [
        ("set_near_zams_surface_rotation_v_steps", "new_surface_rotation_v"),
        ("set_near_zams_omega_steps", "new_omega"),
        (
            "set_near_zams_omega_div_omega_crit_steps",
            "new_omega_div_omega_crit",
        ),
    ]
    for step_k, val_k in near_zams_triggers:
        steps = _as_float(_eff_val(stage, "star_job", step_k, defaults))
        targ = _as_float(_eff_val(stage, "star_job", val_k, defaults))
        if steps is not None and steps > 0 and (targ is None or targ != 0.0):
            return True, True, _last_source(stage, "star_job", step_k)

    relax_nz = [
        ("near_zams_relax_omega", "new_omega"),
        ("near_zams_relax_omega_div_omega_crit", "new_omega_div_omega_crit"),
        (
            "near_zams_relax_initial_surface_rotation_v",
            "new_surface_rotation_v",
        ),
    ]
    for flag_k, val_k in relax_nz:
        if bool(_eff_val(stage, "star_job", flag_k, defaults)):
            targ = _as_float(_eff_val(stage, "star_job", val_k, defaults))
            if targ is None or targ != 0.0:
                return True, True, _last_source(stage, "star_job", flag_k)

    if (
        bool(_eff_val(stage, "star_job", "load_saved_model", defaults))
        and mod_hdr is not None
        and mod_hdr.has_rotation
    ):
        return True, True, None

    return (
        False,
        False,
        _last_source(stage, "star_job", "change_rotation_flag"),
    )


def _runtime_bool_flag_active(
    stage: StageResolution,
    defaults: Mapping[tuple[str, str], Any],
    mod_hdr: ModModelHeader | None,
    *,
    create_key: str,
    change_keys: Sequence[str],
    new_key: str,
    mod_has_bit: bool,
) -> tuple[bool, Any, SourceLocation | None]:
    if bool(_eff_val(stage, "star_job", create_key, defaults)):
        return True, True, _last_source(stage, "star_job", create_key)
    for ck in change_keys:
        if bool(_eff_val(stage, "star_job", ck, defaults)):
            val = bool(_eff_val(stage, "star_job", new_key, defaults))
            src = _last_source(stage, "star_job", new_key) or _last_source(
                stage, "star_job", ck
            )
            return val, val, src
    if (
        bool(_eff_val(stage, "star_job", "load_saved_model", defaults))
        and mod_hdr is not None
        and mod_has_bit
    ):
        return True, True, None
    return False, False, _last_source(stage, "star_job", change_keys[0])


def _kap_zbase_active(
    stage: StageResolution, defaults: Mapping[tuple[str, str], Any]
) -> tuple[bool, Any, SourceLocation | None]:
    type2 = bool(_eff_val(stage, "kap", "use_Type2_opacities", defaults))
    lowt = str(_eff_val(stage, "kap", "kap_lowT_prefix", defaults) or "")
    winds = (
        str(
            _eff_val(stage, "controls", "cool_wind_RGB_scheme", defaults) or ""
        ),
        str(
            _eff_val(stage, "controls", "cool_wind_AGB_scheme", defaults) or ""
        ),
        str(_eff_val(stage, "controls", "hot_wind_scheme", defaults) or ""),
    )
    use_other_w = bool(_eff_val(stage, "controls", "use_other_wind", defaults))
    active = (
        type2
        or lowt.lower() in ("kapcn", "aesopus")
        or any(bool(w.strip()) for w in winds)
        or use_other_w
    )
    return active, type2, _last_source(stage, "kap", "use_Type2_opacities")


def _evaluate_gate_predicate(
    pred_spec: Mapping[str, Any],
    stage: StageResolution,
    ctrl: ControlProvenance,
    ctx: RuntimeStageContext,
    defaults: Mapping[tuple[str, str], Any],
) -> tuple[bool, str, Any, SourceLocation | None]:
    """Evaluate one declarative gate predicate for a control.

    Returns ``(is_active, gate_control_label, gate_value, gate_source)``.
    """
    kind = str(pred_spec.get("kind", ""))
    gate_ctl = str(pred_spec.get("gate_control", ""))

    if kind == "runtime_dynamic":
        return True, gate_ctl, True, None
    if kind == "kap_zbase_active":
        act, gval, gsrc = _kap_zbase_active(stage, defaults)
        return act, gate_ctl, gval, gsrc
    if kind == "all_true":
        ctls = [str(c) for c in pred_spec.get("controls", ())]
        for c in ctls:
            nl_c, k_c = c.split(".", 1)
            val = bool(_eff_val(stage, nl_c, k_c, defaults))
            if not val:
                return False, c, val, _last_source(stage, nl_c, k_c)
        return True, gate_ctl, True, None
    if kind == "any_true":
        ctls = [str(c) for c in pred_spec.get("controls", ())]
        first_src: SourceLocation | None = None
        for c in ctls:
            nl_c, k_c = c.split(".", 1)
            if first_src is None:
                first_src = _last_source(stage, nl_c, k_c)
            if bool(_eff_val(stage, nl_c, k_c, defaults)):
                return True, c, True, None
        return False, gate_ctl, False, first_src
    if kind == "eq_str":
        c = str(pred_spec.get("control", ""))
        nl_c, k_c = c.split(".", 1)
        sval = str(_eff_val(stage, nl_c, k_c, defaults) or "")
        exp = str(pred_spec.get("expected", ""))
        return (
            sval.lower() == exp.lower(),
            c,
            sval,
            _last_source(stage, nl_c, k_c),
        )
    if kind == "ne_str":
        c = str(pred_spec.get("control", ""))
        nl_c, k_c = c.split(".", 1)
        sval = str(_eff_val(stage, nl_c, k_c, defaults) or "")
        forb = str(pred_spec.get("forbidden", ""))
        return (
            sval.lower() != forb.lower(),
            c,
            sval,
            _last_source(stage, nl_c, k_c),
        )
    if kind == "user_kap_co":
        t2 = bool(_eff_val(stage, "kap", "use_Type2_opacities", defaults))
        if not t2:
            return (
                False,
                "kap.use_Type2_opacities",
                False,
                _last_source(stage, "kap", "use_Type2_opacities"),
            )
        co = str(_eff_val(stage, "kap", "kap_CO_prefix", defaults) or "")
        return (
            co.lower() == "user",
            "kap.kap_CO_prefix",
            co,
            _last_source(stage, "kap", "kap_CO_prefix"),
        )
    if kind == "op_mono_or_diffusion":
        diff = bool(
            _eff_val(stage, "controls", "do_element_diffusion", defaults)
        )
        op_m = _as_float(
            _eff_val(stage, "controls", "high_logT_op_mono_full_on", defaults)
        )
        if diff or (op_m is not None and op_m > 0.0):
            return True, gate_ctl, True, None
        return (
            False,
            "controls.do_element_diffusion",
            False,
            _last_source(stage, "controls", "do_element_diffusion"),
        )
    if kind == "irradiation_nonzero":
        flux = _as_float(
            _eff_val(stage, "controls", "irradiation_flux", defaults)
        )
        sj_set = bool(
            _eff_val(stage, "star_job", "set_irradiation", defaults)
            or _eff_val(stage, "star_job", "set_initial_irradiation", defaults)
            or _eff_val(stage, "star_job", "relax_irradiation", defaults)
            or _eff_val(
                stage, "star_job", "relax_initial_irradiation", defaults
            )
        )
        if sj_set or (flux is not None and flux != 0.0):
            return True, gate_ctl, flux, None
        return (
            False,
            "controls.irradiation_flux",
            0.0 if flux is None else flux,
            _last_source(stage, "controls", "irradiation_flux"),
        )
    if kind == "runtime_rotation_flag":
        act, gval, gsrc = _rotation_flag_active(stage, defaults, ctx.loaded_mod)
        return act, gate_ctl, gval, gsrc
    if kind == "runtime_rsp_flag":
        has_rsp = (
            ctx.loaded_mod.has_rsp if ctx.loaded_mod is not None else False
        )
        act, gval, gsrc = _runtime_bool_flag_active(
            stage,
            defaults,
            ctx.loaded_mod,
            create_key="create_rsp_model",
            change_keys=("change_rsp_flag", "change_initial_rsp_flag"),
            new_key="new_rsp_flag",
            mod_has_bit=has_rsp,
        )
        return act, gate_ctl, gval, gsrc
    if kind == "runtime_rsp2_flag":
        has_rsp2 = (
            ctx.loaded_mod.has_rsp2 if ctx.loaded_mod is not None else False
        )
        act, gval, gsrc = _runtime_bool_flag_active(
            stage,
            defaults,
            ctx.loaded_mod,
            create_key="create_rsp2_model",
            change_keys=("change_rsp2_flag", "change_initial_rsp2_flag"),
            new_key="new_rsp2_flag",
            mod_has_bit=has_rsp2,
        )
        return act, gate_ctl, gval, gsrc
    if kind == "relaxation_phase":
        if any(
            bool(_eff_val(stage, "star_job", f, defaults))
            for f in _RELAX_PHASE_BOOL_FLAGS
        ):
            return True, gate_ctl, True, None
        for pf in _RELAX_PHASE_POS_FLAGS:
            pval = _as_float(_eff_val(stage, "star_job", pf, defaults))
            if pval is not None and pval > 0.0:
                return True, f"star_job.{pf}", pval, None
        return (
            False,
            gate_ctl,
            False,
            _last_source(stage, "star_job", "create_pre_main_sequence_model"),
        )
    if kind == "wind_match":
        schemes = [str(s) for s in pred_spec.get("scheme_controls", ())]
        allowed = {str(a).lower() for a in pred_spec.get("allowed", ())}
        for sc in schemes:
            nl_s, k_s = sc.split(".", 1)
            wval = str(_eff_val(stage, nl_s, k_s, defaults) or "").strip()
            if wval.lower() in allowed:
                return True, sc, wval, None
        first_nl, first_k = schemes[0].split(".", 1)
        val0 = str(_eff_val(stage, first_nl, first_k, defaults) or "")
        return False, schemes[0], val0, _last_source(stage, first_nl, first_k)

    # Handled per-slot in _evaluate_inert_001.
    return True, gate_ctl, True, None


def _evaluate_slot_gate(
    kind: str,
    stage: StageResolution,
    ctrl: ControlProvenance,
    gate_nl: str,
    gate_key: str,
    defaults: Mapping[tuple[str, str], Any],
) -> list[tuple[str, Any, Any, SourceLocation | None]]:
    """Evaluate per-slot array gates and return inactive slots."""
    inactive: list[tuple[str, Any, Any, SourceLocation | None]] = []
    gate_ctrl = stage.resolved.get((gate_nl.lower(), gate_key.lower()))

    def _slot_is_enabled(slot: str) -> tuple[bool, Any]:
        val: Any = None
        if gate_ctrl is not None:
            if slot in gate_ctrl.element_values:
                val = gate_ctrl.element_values[slot]
            elif isinstance(gate_ctrl.effective_value, Mapping):
                val = gate_ctrl.effective_value.get(slot)
            else:
                val = gate_ctrl.effective_value
        if val is None:
            val = defaults.get((gate_nl.lower(), gate_key.lower()))
        if kind == "per_slot_overshoot":
            s = str(val or "").strip().lower()
            return bool(s and s != "none"), "" if val is None else val
        return bool(val), bool(val)

    explicit_slots = [
        ev.subscript
        for ev in ctrl.history
        if ev.subscript and str(ev.kind) != "MesaDefault"
    ]
    if explicit_slots:
        seen: set[str] = set()
        for slot in explicit_slots:
            if slot in seen:
                continue
            seen.add(slot)
            ok, gval = _slot_is_enabled(slot)
            if not ok:
                target_val = ctrl.element_values.get(slot, ctrl.effective_value)
                inactive.append(
                    (
                        slot,
                        target_val,
                        gval,
                        _last_source(stage, gate_nl, gate_key, slot=slot),
                    )
                )
        return inactive

    # Whole-array slice (e.g. overshoot_f(:)): inert only if zero slots active.
    if ctrl.is_array and not ctrl.is_default_only:
        known_slots = (
            set(gate_ctrl.element_values.keys())
            if gate_ctrl is not None
            else set()
        )
        if not any(_slot_is_enabled(s)[0] for s in known_slots):
            inactive.append(
                (
                    "",
                    ctrl.effective_value,
                    "" if kind == "per_slot_overshoot" else False,
                    _last_source(stage, gate_nl, gate_key),
                )
            )
    return inactive


def _evaluate_inert_004(
    stage: StageResolution,
    reg: Mapping[tuple[str, str], MigrationEntry],
) -> tuple[list[ConflictWarning], set[tuple[str, str]]]:
    from spyres.migrate.resolver import ConflictWarning

    warnings: list[ConflictWarning] = []
    consumed: set[tuple[str, str]] = set()
    pgstar_src = _last_source(stage, "star_job", "pgstar_flag")
    pgbin_src = _last_source(stage, "binary_job", "pgbinary_flag")

    for (nl_l, key_l), ctrl in sorted(stage.resolved.items()):
        if ctrl.is_default_only:
            continue
        entry = reg.get((nl_l, key_l))
        status = entry.status if entry is not None else None
        is_gui_nl = nl_l in ("pgstar", "pgbinary", "astero_pgstar_controls")

        if (nl_l, key_l) in (
            ("star_job", "pgstar_flag"),
            ("binary_job", "pgbinary_flag"),
        ):
            if bool(ctrl.effective_value):
                inv_status = (
                    status.value
                    if status is not None
                    else MigrationStatus.HEADLESS_PLOTTING.value
                )
                ref = (
                    "binary/private/run_binary_support.f90:707-722"
                    if nl_l == "binary_job"
                    else "star/job/run_star_support.f90:718-729"
                )
                subj = _canon_subject(nl_l, key_l, ctrl, reg)
                src = _last_source(stage, nl_l, key_l)
                warnings.append(
                    ConflictWarning(
                        warning_id=f"CFG-INERT-004:{subj}",
                        rule="CFG-INERT-004",
                        subject=subj,
                        warning_class="inert",
                        severity="warn",
                        stage_id=stage.stage_id,
                        message=(
                            f"Headless plotting toggle {subj} is enabled "
                            "in headless SPYRES execution."
                        ),
                        sources=(src,) if src is not None else (),
                        details={
                            "effective_value": ctrl.effective_value,
                            "inventory_status": inv_status,
                            "upstream_ref": ref,
                        },
                    )
                )
                consumed.add((nl_l, key_l))
            continue

        if is_gui_nl or status in (
            MigrationStatus.HEADLESS_PLOTTING,
            MigrationStatus.UNUSED,
            MigrationStatus.UNIMPLEMENTED,
        ):
            inv_status = (
                status.value
                if status is not None
                else MigrationStatus.HEADLESS_PLOTTING.value
            )
            if nl_l in ("pgbinary",) or (
                status == MigrationStatus.HEADLESS_PLOTTING
                and nl_l.startswith("binary")
            ):
                ref = "binary/private/run_binary_support.f90:707-722"
                extra_src = pgbin_src
            elif is_gui_nl or status == MigrationStatus.HEADLESS_PLOTTING:
                ref = "star/job/run_star_support.f90:718-729"
                extra_src = pgstar_src
            else:
                ref = (
                    entry.mesa_source
                    if entry is not None and entry.mesa_source
                    else "star/private/ctrls_io.f90:677"
                )
                extra_src = None

            subj = _canon_subject(nl_l, key_l, ctrl, reg)
            src = _last_source(stage, nl_l, key_l)
            srcs = [s for s in (extra_src, src) if s is not None]
            warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-INERT-004:{subj}",
                    rule="CFG-INERT-004",
                    subject=subj,
                    warning_class="inert",
                    severity="warn",
                    stage_id=stage.stage_id,
                    message=(
                        f"Control {subj} ({inv_status}) is unread or inert "
                        "during execution."
                    ),
                    sources=tuple(srcs),
                    details={
                        "effective_value": ctrl.effective_value,
                        "inventory_status": inv_status,
                        "upstream_ref": ref,
                    },
                )
            )
            consumed.add((nl_l, key_l))

    return warnings, consumed


def _evaluate_inert_002(
    stage: StageResolution,
    rules: ConflictRuleTable,
    ctx: RuntimeStageContext,
    reg: Mapping[tuple[str, str], MigrationEntry],
) -> tuple[list[ConflictWarning], set[tuple[str, str]]]:
    from spyres.migrate.resolver import ConflictWarning

    warnings: list[ConflictWarning] = []
    consumed: set[tuple[str, str]] = set()
    defaults = rules.defaults

    for rule in rules.inert_mode_rules:
        if ctx.is_binary_component and rule.get("skip_in_binary_component"):
            continue
        req_t = rule.get("require_true")
        if isinstance(req_t, str) and "." in req_t:
            r_nl, r_k = req_t.split(".", 1)
            if not bool(_eff_val(stage, r_nl, r_k, defaults)):
                continue
        req_f = rule.get("require_false")
        if isinstance(req_f, str) and "." in req_f:
            r_nl, r_k = req_f.split(".", 1)
            if bool(_eff_val(stage, r_nl, r_k, defaults)):
                continue

        selector = str(rule["selector"])
        s_nl, s_k = selector.split(".", 1)
        s_val = _eff_val(stage, s_nl, s_k, defaults)
        if bool(s_val) != bool(rule["selector_equals"]):
            continue

        s_src = _last_source(stage, s_nl, s_k)
        s_canon = _canon_subject(
            s_nl,
            s_k,
            stage.resolved.get((s_nl.lower(), s_k.lower())),
            reg,
        )
        ref = str(rule.get("upstream_ref", ""))
        for target_qual in rule.get("shadowed", ()):
            t_nl, t_k = str(target_qual).split(".", 1)
            t_tup = (t_nl.lower(), t_k.lower())
            if not _is_explicit(stage, t_nl, t_k):
                continue
            ctrl = stage.resolved[t_tup]
            t_subj = _canon_subject(t_nl, t_k, ctrl, reg)
            t_src = _last_source(stage, t_nl, t_k)
            srcs = [s for s in (s_src, t_src) if s is not None]
            warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-INERT-002:{t_subj}",
                    rule="CFG-INERT-002",
                    subject=t_subj,
                    warning_class="inert",
                    severity="warn",
                    stage_id=stage.stage_id,
                    message=(
                        f"{t_subj} is shadowed because active selector "
                        f"{s_canon} is {s_val!r}."
                    ),
                    sources=tuple(srcs),
                    details={
                        "effective_value": ctrl.effective_value,
                        "active_selector": s_canon,
                        "active_selector_value": s_val,
                        "upstream_ref": ref,
                    },
                )
            )
            consumed.add(t_tup)

    return warnings, consumed


def _evaluate_inert_003(
    stage: StageResolution,
    rules: ConflictRuleTable,
    ctx: RuntimeStageContext,
    reg: Mapping[tuple[str, str], MigrationEntry],
) -> tuple[list[ConflictWarning], set[tuple[str, str]]]:
    from spyres.migrate.resolver import ConflictWarning, SourceLocation

    warnings: list[ConflictWarning] = []
    consumed: set[tuple[str, str]] = set()
    defaults = rules.defaults
    mod_hdr = ctx.loaded_mod

    for rule in rules.inert_ignored_rules:
        kind = str(rule.get("kind", ""))
        ref = str(rule.get("upstream_ref", ""))

        if kind == "initial_z_on_mod_load":
            load_mod = bool(
                _eff_val(stage, "star_job", "load_saved_model", defaults)
            )
            load_photo = bool(
                _eff_val(stage, "star_job", "load_saved_photo", defaults)
            )
            relax_z = any(
                bool(_eff_val(stage, "star_job", k, defaults))
                for k in (
                    "relax_z",
                    "relax_initial_z",
                    "change_z",
                    "change_initial_z",
                )
            )
            if (
                (load_mod or load_photo)
                and not relax_z
                and _is_explicit(stage, "controls", "initial_z")
            ):
                ctrl = stage.resolved[("controls", "initial_z")]
                inlist_z = _as_float(ctrl.effective_value)
                eff_z: Any = ctrl.effective_value
                srcs: list[SourceLocation] = []
                l_src = _last_source(
                    stage,
                    "star_job",
                    "load_saved_model" if load_mod else "load_saved_photo",
                )
                i_src = _last_source(stage, "controls", "initial_z")
                if l_src is not None:
                    srcs.append(l_src)
                if i_src is not None:
                    srcs.append(i_src)
                if (
                    mod_hdr is not None
                    and mod_hdr.initial_z is not None
                    and inlist_z is not None
                ):
                    eff_z = mod_hdr.initial_z
                    srcs.append(
                        SourceLocation(
                            file=mod_hdr.rel_path,
                            line=mod_hdr.lines_by_key.get("initial_z"),
                            namelist="mod",
                        )
                    )
                subj = _canon_subject("controls", "initial_z", ctrl, reg)
                warnings.append(
                    ConflictWarning(
                        warning_id=f"CFG-INERT-003:{subj}",
                        rule="CFG-INERT-003",
                        subject=subj,
                        warning_class="inert",
                        severity="warn",
                        stage_id=stage.stage_id,
                        message=(
                            f"Inlist {subj} is ignored when loading a saved "
                            "model/photo; MESA retains the saved initial_z."
                        ),
                        sources=tuple(srcs),
                        details={
                            "effective_value": eff_z,
                            "used_quantity": str(
                                rule.get(
                                    "used_quantity", "saved model initial_z"
                                )
                            ),
                            "upstream_ref": ref,
                        },
                    )
                )
                consumed.add(("controls", "initial_z"))

        elif kind == "zams_filename_superseded":
            if _is_explicit(stage, "controls", "zams_filename"):
                builders = (
                    "load_saved_model",
                    "load_saved_photo",
                    "create_pre_main_sequence_model",
                    "create_initial_model",
                    "create_rsp_model",
                    "create_rsp2_model",
                    "create_merger_model",
                )
                active_b = next(
                    (
                        b
                        for b in builders
                        if bool(_eff_val(stage, "star_job", b, defaults))
                    ),
                    None,
                )
                if active_b is not None:
                    ctrl = stage.resolved[("controls", "zams_filename")]
                    subj = _canon_subject(
                        "controls", "zams_filename", ctrl, reg
                    )
                    srcs = [
                        s
                        for s in (
                            _last_source(stage, "star_job", active_b),
                            _last_source(stage, "controls", "zams_filename"),
                        )
                        if s is not None
                    ]
                    warnings.append(
                        ConflictWarning(
                            warning_id=f"CFG-INERT-003:{subj}",
                            rule="CFG-INERT-003",
                            subject=subj,
                            warning_class="inert",
                            severity="warn",
                            stage_id=stage.stage_id,
                            message=(
                                f"{subj} is ignored because "
                                f"star_job.{active_b} builds or loads the "
                                "starting model."
                            ),
                            sources=tuple(srcs),
                            details={
                                "effective_value": ctrl.effective_value,
                                "used_quantity": f"star_job.{active_b}",
                                "upstream_ref": ref,
                            },
                        )
                    )
                    consumed.add(("controls", "zams_filename"))

        elif kind == "new_omega_overwritten_by_rotation_target":
            rot_on, _, _ = _rotation_flag_active(stage, defaults, mod_hdr)
            omega_on = any(
                bool(_eff_val(stage, "star_job", k, defaults))
                for k in (
                    "set_omega",
                    "set_initial_omega",
                    "relax_omega",
                    "relax_initial_omega",
                    "near_zams_relax_omega",
                )
            ) or (
                (
                    _as_float(
                        _eff_val(
                            stage,
                            "star_job",
                            "set_near_zams_omega_steps",
                            defaults,
                        )
                    )
                    or 0.0
                )
                > 0.0
            )
            override_flags = (
                "set_surface_rotation_v",
                "set_initial_surface_rotation_v",
                "set_omega_div_omega_crit",
                "set_initial_omega_div_omega_crit",
            )
            active_ov = next(
                (
                    k
                    for k in override_flags
                    if bool(_eff_val(stage, "star_job", k, defaults))
                ),
                None,
            )
            if (
                rot_on
                and active_ov is not None
                and _is_explicit(stage, "star_job", "new_omega")
            ):
                ctrl = stage.resolved[("star_job", "new_omega")]
                subj = _canon_subject("star_job", "new_omega", ctrl, reg)
                if omega_on and active_ov in (
                    "set_surface_rotation_v",
                    "set_initial_surface_rotation_v",
                ):
                    surf_v = _eff_val(
                        stage, "star_job", "new_surface_rotation_v", defaults
                    )
                    srcs = [
                        s
                        for s in (
                            _last_source(stage, "star_job", "set_omega"),
                            _last_source(
                                stage, "star_job", "set_initial_omega"
                            ),
                            _last_source(stage, "star_job", "new_omega"),
                            _last_source(stage, "star_job", active_ov),
                            _last_source(
                                stage, "star_job", "new_surface_rotation_v"
                            ),
                        )
                        if s is not None
                    ]
                    used_qty = "star_job.new_surface_rotation_v"
                    eff_val: Any = {
                        "star_job.new_omega": ctrl.effective_value,
                        "star_job.new_surface_rotation_v": surf_v,
                        "derived_expr": "new_surface_rotation_v*1e5/r(1)",
                    }
                    use_ref = str(
                        rules.incon_refs.get(
                            "CFG_INERT_003_new_omega_competing", ref
                        )
                    )
                else:
                    srcs = [
                        s
                        for s in (
                            _last_source(stage, "star_job", active_ov),
                            _last_source(stage, "star_job", "new_omega"),
                        )
                        if s is not None
                    ]
                    used_qty = f"star_job.{active_ov}"
                    eff_val = ctrl.effective_value
                    use_ref = ref
                warnings.append(
                    ConflictWarning(
                        warning_id=f"CFG-INERT-003:{subj}",
                        rule="CFG-INERT-003",
                        subject=subj,
                        warning_class="inert",
                        severity="warn",
                        stage_id=stage.stage_id,
                        message=(
                            f"{subj} is overwritten at startup by "
                            f"star_job.{active_ov}."
                        ),
                        sources=tuple(srcs),
                        details={
                            "effective_value": eff_val,
                            "used_quantity": used_qty,
                            "upstream_ref": use_ref,
                        },
                    )
                )
                consumed.add(("star_job", "new_omega"))

        elif kind == "point_mass_change_m_ignored":
            evolve_both = bool(
                _eff_val(stage, "binary_job", "evolve_both_stars", defaults)
            )
            pm_i = 0 if evolve_both else 2
            if bool(
                _eff_val(stage, "binary_job", "change_point_mass_i", defaults)
                or _eff_val(
                    stage, "binary_job", "change_initial_point_mass_i", defaults
                )
            ):
                pm_raw = _eff_val(
                    stage, "binary_job", "new_point_mass_i", defaults
                )
                if isinstance(pm_raw, int):
                    pm_i = pm_raw
            for idx_star in (1, 2):
                if pm_i == idx_star:
                    continue
                chg_keys = (
                    f"change_m{idx_star}",
                    f"change_initial_m{idx_star}",
                )
                for ck in chg_keys:
                    if _is_explicit(stage, "binary_job", ck) and bool(
                        _eff_val(stage, "binary_job", ck, defaults)
                    ):
                        ctrl = stage.resolved[("binary_job", ck)]
                        subj = _canon_subject("binary_job", ck, ctrl, reg)
                        src = _last_source(stage, "binary_job", ck)
                        warnings.append(
                            ConflictWarning(
                                warning_id=f"CFG-INERT-003:{subj}",
                                rule="CFG-INERT-003",
                                subject=subj,
                                warning_class="inert",
                                severity="warn",
                                stage_id=stage.stage_id,
                                message=(
                                    f"{subj} is ignored because point_mass_i "
                                    f"is {pm_i}, not {idx_star}."
                                ),
                                sources=(src,) if src is not None else (),
                                details={
                                    "effective_value": ctrl.effective_value,
                                    "used_quantity": (
                                        f"stellar model m{idx_star}"
                                    ),
                                    "upstream_ref": ref,
                                },
                            )
                        )
                        consumed.add(("binary_job", ck))

        elif kind == "accretion_controls_with_negative_mass_change":
            mc = _as_float(_eff_val(stage, "controls", "mass_change", defaults))
            if mc is not None and mc < 0.0 and not ctx.is_binary_component:
                acc_keys = (
                    "accrete_given_mass_fractions",
                    "num_accretion_species",
                    "accretion_species_id",
                    "accretion_species_xa",
                    "accretion_h1",
                    "accretion_h2",
                    "accretion_he3",
                    "accretion_he4",
                    "accretion_zfracs",
                )
                mc_src = _last_source(stage, "controls", "mass_change")
                for ak in acc_keys:
                    if not _is_explicit(stage, "controls", ak):
                        continue
                    ctrl = stage.resolved[("controls", ak)]
                    subj = _canon_subject("controls", ak, ctrl, reg)
                    src = _last_source(stage, "controls", ak)
                    srcs = [s for s in (mc_src, src) if s is not None]
                    warnings.append(
                        ConflictWarning(
                            warning_id=f"CFG-INERT-003:{subj}",
                            rule="CFG-INERT-003",
                            subject=subj,
                            warning_class="inert",
                            severity="warn",
                            stage_id=stage.stage_id,
                            message=(
                                f"{subj} is ignored because "
                                f"controls.mass_change ({mc}) < 0 (mass loss)."
                            ),
                            sources=tuple(srcs),
                            details={
                                "effective_value": ctrl.effective_value,
                                "used_quantity": "stellar surface composition",
                                "upstream_ref": ref,
                            },
                        )
                    )
                    consumed.add(("controls", ak))

    return warnings, consumed


def _match_gate_predicate(
    read_when: str, predicates: Sequence[Mapping[str, Any]]
) -> Mapping[str, Any] | None:
    for spec in predicates:
        prefix = str(spec.get("prefix", ""))
        if prefix and read_when.startswith(prefix):
            return spec
    return None


def _evaluate_inert_001(
    stage: StageResolution,
    rules: ConflictRuleTable,
    ctx: RuntimeStageContext,
    reg: Mapping[tuple[str, str], MigrationEntry],
    already_consumed: set[tuple[str, str]],
) -> tuple[list[ConflictWarning], set[tuple[str, str]]]:
    from spyres.migrate.resolver import ConflictWarning

    warnings: list[ConflictWarning] = []
    inert_keys: set[tuple[str, str]] = set()
    defaults = rules.defaults

    for (nl_l, key_l), ctrl in sorted(stage.resolved.items()):
        if ctrl.is_default_only or (nl_l, key_l) in already_consumed:
            continue

        override = rules.inert_key_overrides.get((nl_l, key_l))
        entry = reg.get((nl_l, key_l))
        pred_spec: Mapping[str, Any] | None = None
        custom_ref = ""

        if override is not None:
            pred_name = str(override.get("predicate", ""))
            custom_ref = str(override.get("upstream_ref", ""))
            if pred_name.startswith("bool:"):
                b_ctl = pred_name[5:]
                pred_spec = {
                    "kind": "all_true",
                    "controls": [b_ctl],
                    "gate_control": str(override.get("gate_control", b_ctl)),
                    "upstream_ref": custom_ref,
                }
            else:
                pred_spec = {
                    "kind": pred_name,
                    "gate_control": str(override.get("gate_control", "")),
                    "upstream_ref": custom_ref,
                }
        elif entry is not None and (
            entry.status == MigrationStatus.INERT_UNLESS_ENABLED
            or (
                entry.status == MigrationStatus.PARTIAL
                and bool(entry.read_when)
            )
        ):
            pred_spec = _match_gate_predicate(
                entry.read_when, rules.inert_gate_predicates
            )

        if pred_spec is None:
            continue

        kind = str(pred_spec.get("kind", ""))
        ref = custom_ref or str(pred_spec.get("upstream_ref", ""))

        if kind in (
            "per_slot_overshoot",
            "per_slot_predictive",
            "per_slot_extra_inlist",
        ):
            if kind == "per_slot_overshoot":
                g_nl, g_key = "controls", "overshoot_scheme"
            elif kind == "per_slot_predictive":
                g_nl, g_key = "controls", "predictive_mix"
            else:
                g_nl = str(pred_spec.get("gate_namelist", nl_l))
                g_key = str(pred_spec.get("gate_key", ""))
            inactive_slots = _evaluate_slot_gate(
                kind, stage, ctrl, g_nl, g_key, defaults
            )
            for slot, s_val, g_val, g_src in inactive_slots:
                subj = _canon_subject(nl_l, key_l, ctrl, reg, slot=slot or None)
                g_lbl = f"{g_nl}.{g_key}({slot})" if slot else f"{g_nl}.{g_key}"
                t_src = _last_source(stage, nl_l, key_l, slot=slot or None)
                srcs = [s for s in (g_src, t_src) if s is not None]
                warnings.append(
                    ConflictWarning(
                        warning_id=f"CFG-INERT-001:{subj}",
                        rule="CFG-INERT-001",
                        subject=subj,
                        warning_class="inert",
                        severity="warn",
                        stage_id=stage.stage_id,
                        message=(
                            f"{subj} is gated off because {g_lbl} is {g_val!r}."
                        ),
                        sources=tuple(srcs),
                        details={
                            "effective_value": s_val,
                            "gate_control": g_lbl,
                            "gate_value": g_val,
                            "upstream_ref": ref,
                        },
                    )
                )
                inert_keys.add((nl_l, key_l))
            continue

        is_active, gate_ctl, gate_val, gate_src = _evaluate_gate_predicate(
            pred_spec, stage, ctrl, ctx, defaults
        )
        # Never treat disabling a self-gated switch (e.g. eos.use_PC=.false.)
        # as an inert parameter warning.
        if (
            f"{nl_l}.{key_l}".lower() == gate_ctl.lower()
            or key_l == "high_logt_op_mono_full_on"
        ):
            continue
        if not is_active:
            from spyres.migrate.resolver import SourceLocation

            subj = _canon_subject(nl_l, key_l, ctrl, reg)
            t_src = _last_source(stage, nl_l, key_l)
            srcs = [s for s in (gate_src, t_src) if s is not None]
            severity = "warn"
            msg = f"{subj} is gated off when {gate_ctl} is {gate_val!r}."
            details: dict[str, Any] = {
                "effective_value": ctrl.effective_value,
                "gate_control": gate_ctl,
                "gate_value": gate_val,
                "upstream_ref": ref,
            }
            if kind == "relaxation_phase":
                extras_calls = _find_extras_relax_calls(
                    str(ctx.base_dir.resolve())
                )
                if extras_calls:
                    severity = "note"
                    call_labels = [
                        f"{rel}:{ln}:{name}" for rel, ln, name in extras_calls
                    ]
                    unique_names = sorted({name for _, _, name in extras_calls})
                    msg = (
                        f"{subj} is inactive for inlist setup flags, but "
                        f"run_star_extras calls {', '.join(unique_names)} "
                        "so relaxation may run dynamically."
                    )
                    details["extras_relax_calls"] = call_labels
                    rel0, ln0, _ = extras_calls[0]
                    srcs.append(
                        SourceLocation(file=rel0, line=ln0, namelist="extras")
                    )
            warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-INERT-001:{subj}",
                    rule="CFG-INERT-001",
                    subject=subj,
                    warning_class="inert",
                    severity=severity,
                    stage_id=stage.stage_id,
                    message=msg,
                    sources=tuple(srcs),
                    details=details,
                )
            )
            inert_keys.add((nl_l, key_l))

    return warnings, inert_keys


def _evaluate_incon_001(
    stage: StageResolution,
    rules: ConflictRuleTable,
    ctx: RuntimeStageContext,
    reg: Mapping[tuple[str, str], MigrationEntry],
    inert_keys: set[tuple[str, str]],
) -> list[ConflictWarning]:
    from spyres.migrate.resolver import ConflictWarning, SourceLocation

    warnings: list[ConflictWarning] = []
    defaults = rules.defaults
    refs = rules.incon_refs
    pfx = f"{ctx.component_label}." if ctx.component_label else ""
    tol = float(refs.get("z_mismatch_rel_tol", DEFAULT_Z_TOL))
    mod_hdr = ctx.loaded_mod

    load_mod = bool(_eff_val(stage, "star_job", "load_saved_model", defaults))
    load_photo = bool(_eff_val(stage, "star_job", "load_saved_photo", defaults))
    create_rsp = bool(
        _eff_val(stage, "star_job", "create_rsp_model", defaults)
        or _eff_val(stage, "star_job", "create_rsp2_model", defaults)
    )
    set_unif = bool(
        _eff_val(stage, "star_job", "set_uniform_initial_composition", defaults)
        or _eff_val(
            stage, "star_job", "set_uniform_initial_xa_from_file", defaults
        )
        or _eff_val(stage, "star_job", "set_uniform_xa_from_file", defaults)
        or _eff_val(stage, "star_job", "relax_initial_composition", defaults)
        or _eff_val(stage, "star_job", "create_merger_model", defaults)
        or _eff_val(
            stage, "controls", "use_other_build_initial_model", defaults
        )
    )
    relax_z = any(
        bool(_eff_val(stage, "star_job", k, defaults))
        for k in ("relax_z", "relax_initial_z", "change_z", "change_initial_z")
    )

    zbase = _as_float(_eff_val(stage, "kap", "zbase", defaults))
    zbase_explicit = _is_explicit(stage, "kap", "zbase")
    zbase_inert = ("kap", "zbase") in inert_keys

    # Rule 1a: active stellar initial Z vs explicit non-inert kap.Zbase >= 0.
    if (
        zbase_explicit
        and not zbase_inert
        and zbase is not None
        and zbase >= 0.0
    ):
        z_star: float | None = None
        z_key_label = ""
        z_src: SourceLocation | None = None
        z_ref_key = "CFG_INCON_001_zbase"

        if relax_z:
            nz_val = _as_float(_eff_val(stage, "star_job", "new_z", defaults))
            if nz_val is not None and nz_val >= 0.0:
                z_star = nz_val
                z_key_label = f"{pfx}star_job.new_Z"
                z_src = _last_source(stage, "star_job", "new_z")
        elif load_mod and mod_hdr is not None and mod_hdr.initial_z is not None:
            z_star = mod_hdr.initial_z
            z_key_label = f"{pfx}mod.initial_z"
            z_src = SourceLocation(
                file=mod_hdr.rel_path,
                line=mod_hdr.lines_by_key.get("initial_z"),
                namelist="mod",
            )
        elif create_rsp:
            rsp_z = _as_float(_eff_val(stage, "controls", "rsp_z", defaults))
            if rsp_z is not None and rsp_z >= 0.0:
                z_star = rsp_z
                z_key_label = f"{pfx}controls.RSP_Z"
                z_src = _last_source(stage, "controls", "rsp_z")
                z_ref_key = "CFG_INCON_001_rsp_z"
        elif not load_mod and not load_photo and not set_unif:
            z_star = _as_float(
                _eff_val(stage, "controls", "initial_z", defaults)
            )
            z_key_label = f"{pfx}controls.initial_z"
            z_src = _last_source(stage, "controls", "initial_z")

        if z_star is not None and _rel_differs(z_star, zbase, tol):
            zb_key = f"{pfx}kap.Zbase"
            zb_src = _last_source(stage, "kap", "zbase")
            subj = f"{z_key_label}+{zb_key}"
            srcs = [s for s in (z_src, zb_src) if s is not None]
            warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-INCON-001:{subj}",
                    rule="CFG-INCON-001",
                    subject=subj,
                    warning_class="inconsistent",
                    severity="warn",
                    stage_id=stage.stage_id,
                    message=(
                        f"{z_key_label} ({z_star}) disagrees with {zb_key} "
                        f"({zbase}) beyond {tol:.0e} relative tolerance."
                    ),
                    sources=tuple(srcs),
                    details={
                        "effective_value": {z_key_label: z_star, zb_key: zbase},
                        "upstream_ref": str(refs.get(z_ref_key, "")),
                    },
                )
            )

    # Rule 1b: explicit initial_zfracs vs explicit kap abundance family.
    if (
        set_unif
        or bool(
            _eff_val(
                stage, "star_job", "create_pre_main_sequence_model", defaults
            )
        )
    ) and _is_explicit(stage, "star_job", "initial_zfracs"):
        zf_val = _eff_val(stage, "star_job", "initial_zfracs", defaults)
        if isinstance(zf_val, int):
            zf_fam = _ZFRACS_SCALE_MAP.get(zf_val)
            for kap_key in ("kap_file_prefix", "kap_lowt_prefix"):
                if not _is_explicit(stage, "kap", kap_key):
                    continue
                kp_val = str(
                    _eff_val(stage, "kap", kap_key, defaults) or ""
                ).strip()
                kp_fam = _KAP_PREFIX_ABUND_FAMILIES.get(kp_val.lower())
                if (
                    zf_fam is not None
                    and kp_fam is not None
                    and zf_fam != kp_fam
                ):
                    k_canon = _canon_subject(
                        "kap",
                        kap_key,
                        stage.resolved.get(("kap", kap_key)),
                        reg,
                        prefix=pfx,
                    )
                    z_subj = f"{pfx}star_job.initial_zfracs+{k_canon}"
                    srcs = [
                        s
                        for s in (
                            _last_source(stage, "star_job", "initial_zfracs"),
                            _last_source(stage, "kap", kap_key),
                        )
                        if s is not None
                    ]
                    warnings.append(
                        ConflictWarning(
                            warning_id=f"CFG-INCON-001:{z_subj}",
                            rule="CFG-INCON-001",
                            subject=z_subj,
                            warning_class="inconsistent",
                            severity="warn",
                            stage_id=stage.stage_id,
                            message=(
                                f"star_job.initial_zfracs ({zf_fam}) "
                                f"mismatches opacity mixture {k_canon} "
                                f"({kp_val})."
                            ),
                            sources=tuple(srcs),
                            details={
                                "effective_value": {
                                    f"{pfx}star_job.initial_zfracs": zf_val,
                                    k_canon: kp_val,
                                },
                                "upstream_ref": str(
                                    refs.get("CFG_INCON_001_zfracs", "")
                                ),
                            },
                        )
                    )

    # Rule 1c: metal-free net combined with nonzero initial_z or Zbase.
    chg_net = bool(
        _eff_val(stage, "star_job", "change_net", defaults)
        or _eff_val(stage, "star_job", "change_initial_net", defaults)
    )
    net_name = (
        str(_eff_val(stage, "star_job", "new_net_name", defaults) or "")
        if chg_net
        else (mod_hdr.net_name if load_mod and mod_hdr is not None else "")
    )
    net_isos: frozenset[str] | None = None
    if net_name:
        net_isos = load_net_isotopes(
            net_name, ctx.mesa_dir, base_dir=ctx.base_dir
        )
    if (
        net_isos is None
        and load_mod
        and mod_hdr is not None
        and mod_hdr.isotope_names
        and not chg_net
    ):
        net_isos = frozenset(mod_hdr.isotope_names)
    if net_isos is not None and not (net_isos - _NON_METAL_ISOS):
        z_eff = _as_float(_eff_val(stage, "controls", "initial_z", defaults))
        if (z_eff is not None and z_eff > 0.0 and not load_mod) or (
            zbase_explicit and zbase is not None and zbase > 0.0
        ):
            target_z = (
                f"{pfx}kap.Zbase"
                if (zbase_explicit and zbase is not None and zbase > 0.0)
                else f"{pfx}controls.initial_z"
            )
            net_subj = f"{pfx}star_job.new_net_name+{target_z}"
            srcs = [
                s
                for s in (
                    _last_source(stage, "star_job", "new_net_name"),
                    _last_source(
                        stage,
                        "kap" if "kap." in target_z else "controls",
                        "zbase" if "kap." in target_z else "initial_z",
                    ),
                )
                if s is not None
            ]
            warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-INCON-001:{net_subj}",
                    rule="CFG-INCON-001",
                    subject=net_subj,
                    warning_class="inconsistent",
                    severity="warn",
                    stage_id=stage.stage_id,
                    message=(
                        f"Nuclear net '{net_name}' contains no metal isotopes "
                        f"while {target_z} > 0."
                    ),
                    sources=tuple(srcs),
                    details={
                        "effective_value": {
                            "net_name": net_name,
                            target_z: zbase if "kap." in target_z else z_eff,
                        },
                        "upstream_ref": str(
                            refs.get("CFG_INCON_001_net_metals", "")
                        ),
                    },
                )
            )

    return warnings


def _evaluate_incon_002(
    stage: StageResolution,
    rules: ConflictRuleTable,
    ctx: RuntimeStageContext,
    _reg: Mapping[tuple[str, str], MigrationEntry],
) -> list[ConflictWarning]:
    from spyres.migrate.resolver import ConflictWarning, SourceLocation

    warnings: list[ConflictWarning] = []
    defaults = rules.defaults
    refs = rules.incon_refs
    pfx = f"{ctx.component_label}." if ctx.component_label else ""
    tol = float(refs.get("mass_mismatch_rel_tol", DEFAULT_MASS_TOL))
    mod_hdr = ctx.loaded_mod

    load_mod = bool(_eff_val(stage, "star_job", "load_saved_model", defaults))
    relax_m = any(
        bool(_eff_val(stage, "star_job", k, defaults))
        for k in (
            "relax_mass",
            "relax_initial_mass",
            "relax_mass_scale",
            "relax_initial_mass_scale",
        )
    )
    if (
        load_mod
        and mod_hdr is not None
        and mod_hdr.m_msun is not None
        and not relax_m
        and _is_explicit(stage, "controls", "initial_mass")
    ):
        ctrl_m = _as_float(
            _eff_val(stage, "controls", "initial_mass", defaults)
        )
        if ctrl_m is not None and _rel_differs(ctrl_m, mod_hdr.m_msun, tol):
            subj = f"{pfx}controls.initial_mass+{pfx}mod.M/Msun"
            srcs: list[SourceLocation] = []
            c_src = _last_source(stage, "controls", "initial_mass")
            if c_src is not None:
                srcs.append(c_src)
            srcs.append(
                SourceLocation(
                    file=mod_hdr.rel_path,
                    line=mod_hdr.lines_by_key.get("M/Msun"),
                    namelist="mod",
                )
            )
            warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-INCON-002:{subj}",
                    rule="CFG-INCON-002",
                    subject=subj,
                    warning_class="inconsistent",
                    severity="warn",
                    stage_id=stage.stage_id,
                    message=(
                        f"{pfx}controls.initial_mass ({ctrl_m} Msun) conflicts "
                        f"with loaded {mod_hdr.rel_path} M/Msun "
                        f"({mod_hdr.m_msun} Msun) without a relax_mass action."
                    ),
                    sources=tuple(srcs),
                    details={
                        "effective_value": {
                            f"{pfx}controls.initial_mass": ctrl_m,
                            f"{pfx}mod.M/Msun": mod_hdr.m_msun,
                            "active_mstar_msun": mod_hdr.m_msun,
                        },
                        "upstream_ref": str(
                            refs.get("CFG_INCON_002_mod_mass", "")
                        ),
                    },
                )
            )

    # Mutually exclusive starting-model creation/load selectors.
    exclusive_pairs = (
        ("load_saved_model", "create_merger_model"),
        ("load_saved_model", "create_pre_main_sequence_model"),
        ("load_saved_model", "create_initial_model"),
        ("create_pre_main_sequence_model", "create_initial_model"),
    )
    for f1, f2 in exclusive_pairs:
        if bool(_eff_val(stage, "star_job", f1, defaults)) and bool(
            _eff_val(stage, "star_job", f2, defaults)
        ):
            subj = f"{pfx}star_job.{f1}+{pfx}star_job.{f2}"
            srcs = [
                s
                for s in (
                    _last_source(stage, "star_job", f1),
                    _last_source(stage, "star_job", f2),
                )
                if s is not None
            ]
            warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-INCON-002:{subj}",
                    rule="CFG-INCON-002",
                    subject=subj,
                    warning_class="inconsistent",
                    severity="warn",
                    stage_id=stage.stage_id,
                    message=(
                        f"Mutually exclusive starting model selectors "
                        f"star_job.{f1} and star_job.{f2} are both enabled."
                    ),
                    sources=tuple(srcs),
                    details={
                        "effective_value": {
                            f"{pfx}star_job.{f1}": True,
                            f"{pfx}star_job.{f2}": True,
                        },
                        "upstream_ref": str(
                            refs.get("CFG_INCON_002_start_mode", "")
                        ),
                    },
                )
            )

    return warnings


def _evaluate_incon_003(
    stage: StageResolution,
    rules: ConflictRuleTable,
    ctx: RuntimeStageContext,
    _reg: Mapping[tuple[str, str], MigrationEntry],
) -> list[ConflictWarning]:
    from spyres.migrate.resolver import ConflictWarning

    warnings: list[ConflictWarning] = []
    defaults = rules.defaults
    refs = rules.incon_refs
    pfx = f"{ctx.component_label}." if ctx.component_label else ""
    rot_on, _, _ = _rotation_flag_active(stage, defaults, ctx.loaded_mod)

    groups: list[tuple[str, str, tuple[str, ...]]] = [
        (
            "new_omega",
            "new_omega",
            (
                "set_omega",
                "set_initial_omega",
                "relax_omega",
                "relax_initial_omega",
                "near_zams_relax_omega",
            ),
        ),
        (
            "new_omega_div_omega_crit",
            "new_omega_div_omega_crit",
            (
                "set_omega_div_omega_crit",
                "set_initial_omega_div_omega_crit",
                "relax_omega_div_omega_crit",
                "relax_initial_omega_div_omega_crit",
                "near_zams_relax_omega_div_omega_crit",
            ),
        ),
        (
            "new_surface_rotation_v",
            "new_surface_rotation_v",
            (
                "set_surface_rotation_v",
                "set_initial_surface_rotation_v",
                "relax_surface_rotation_v",
                "relax_initial_surface_rotation_v",
                "near_zams_relax_initial_surface_rotation_v",
            ),
        ),
    ]
    step_groups = {
        "new_omega": "set_near_zams_omega_steps",
        "new_omega_div_omega_crit": "set_near_zams_omega_div_omega_crit_steps",
        "new_surface_rotation_v": "set_near_zams_surface_rotation_v_steps",
    }

    active_targets: list[tuple[str, Any, SourceLocation | None]] = []
    for target_key, val_key, flags in groups:
        triggered = any(
            bool(_eff_val(stage, "star_job", fl, defaults)) for fl in flags
        )
        if not triggered:
            step_val = _as_float(
                _eff_val(stage, "star_job", step_groups[target_key], defaults)
            )
            targ_v = _as_float(_eff_val(stage, "star_job", val_key, defaults))
            if (
                step_val is not None
                and step_val > 0.0
                and targ_v is not None
                and targ_v != 0.0
            ):
                triggered = True
        if triggered:
            t_val = _eff_val(stage, "star_job", val_key, defaults)
            t_src = _last_source(stage, "star_job", val_key)
            active_targets.append((target_key, t_val, t_src))

    if len(active_targets) >= 2:
        for i in range(len(active_targets)):
            for j in range(i + 1, len(active_targets)):
                k1, v1, s1 = active_targets[i]
                k2, v2, s2 = active_targets[j]
                q1 = f"{pfx}star_job.{k1}"
                q2 = f"{pfx}star_job.{k2}"
                subj = f"{q1}+{q2}"
                srcs = [s for s in (s1, s2) if s is not None]
                warnings.append(
                    ConflictWarning(
                        warning_id=f"CFG-INCON-003:{subj}",
                        rule="CFG-INCON-003",
                        subject=subj,
                        warning_class="inconsistent",
                        severity="warn",
                        stage_id=stage.stage_id,
                        message=(
                            f"Competing star_job rotation targets {q1} "
                            f"({v1!r}) and {q2} ({v2!r}) are active "
                            "simultaneously."
                        ),
                        sources=tuple(srcs),
                        details={
                            "effective_value": {q1: v1, q2: v2},
                            "upstream_ref": str(
                                refs.get("CFG_INCON_003_competing", "")
                            ),
                        },
                    )
                )

    # Non-near-ZAMS rotation actions while rotation_flag remains False.
    immediate_flags = (
        "set_omega",
        "set_initial_omega",
        "set_surface_rotation_v",
        "set_initial_surface_rotation_v",
        "set_omega_div_omega_crit",
        "set_initial_omega_div_omega_crit",
        "relax_omega",
        "relax_initial_omega",
        "relax_surface_rotation_v",
        "relax_initial_surface_rotation_v",
        "relax_omega_div_omega_crit",
        "relax_initial_omega_div_omega_crit",
    )
    if not rot_on:
        for fl in immediate_flags:
            if bool(_eff_val(stage, "star_job", fl, defaults)):
                subj = f"{pfx}star_job.{fl}+{pfx}star_job.change_rotation_flag"
                srcs = [
                    s
                    for s in (
                        _last_source(stage, "star_job", fl),
                        _last_source(stage, "star_job", "change_rotation_flag"),
                    )
                    if s is not None
                ]
                warnings.append(
                    ConflictWarning(
                        warning_id=f"CFG-INCON-003:{subj}",
                        rule="CFG-INCON-003",
                        subject=subj,
                        warning_class="inconsistent",
                        severity="warn",
                        stage_id=stage.stage_id,
                        message=(
                            f"star_job.{fl} is enabled while rotation_flag "
                            "remains .false."
                        ),
                        sources=tuple(srcs),
                        details={
                            "effective_value": {
                                f"{pfx}star_job.{fl}": True,
                                "rotation_flag": False,
                            },
                            "upstream_ref": str(
                                refs.get("CFG_INCON_003_inactive_rot", "")
                            ),
                        },
                    )
                )
                break

    return warnings


def _evaluate_incon_004(
    stage: StageResolution,
    rules: ConflictRuleTable,
    ctx: RuntimeStageContext,
    _reg: Mapping[tuple[str, str], MigrationEntry],
) -> list[ConflictWarning]:
    from spyres.migrate.resolver import ConflictWarning, SourceLocation

    warnings: list[ConflictWarning] = []
    defaults = rules.defaults
    refs = rules.incon_refs
    pfx = f"{ctx.component_label}." if ctx.component_label else ""
    tol = float(refs.get("y_mismatch_rel_tol", DEFAULT_Y_TOL))
    mod_hdr = ctx.loaded_mod

    load_mod = bool(_eff_val(stage, "star_job", "load_saved_model", defaults))
    relax_y = any(
        bool(_eff_val(stage, "star_job", k, defaults))
        for k in ("relax_y", "relax_initial_y", "change_y", "change_initial_y")
    )

    y_val = _as_float(_eff_val(stage, "controls", "initial_y", defaults))
    z_val = _as_float(_eff_val(stage, "controls", "initial_z", defaults))
    he3_val = _as_float(_eff_val(stage, "controls", "initial_he3", defaults))

    if (
        load_mod
        and mod_hdr is not None
        and mod_hdr.initial_y is not None
        and not relax_y
        and _is_explicit(stage, "controls", "initial_y")
        and y_val is not None
        and y_val >= 0.0
        and _rel_differs(y_val, mod_hdr.initial_y, tol)
    ):
        subj = f"{pfx}controls.initial_y+{pfx}mod.initial_y"
        srcs: list[SourceLocation] = []
        y_src = _last_source(stage, "controls", "initial_y")
        if y_src is not None:
            srcs.append(y_src)
        srcs.append(
            SourceLocation(
                file=mod_hdr.rel_path,
                line=mod_hdr.lines_by_key.get("initial_y"),
                namelist="mod",
            )
        )
        warnings.append(
            ConflictWarning(
                warning_id=f"CFG-INCON-004:{subj}",
                rule="CFG-INCON-004",
                subject=subj,
                warning_class="inconsistent",
                severity="warn",
                stage_id=stage.stage_id,
                message=(
                    f"{pfx}controls.initial_y ({y_val}) clashes with loaded "
                    f"{mod_hdr.rel_path} initial_y ({mod_hdr.initial_y})."
                ),
                sources=tuple(srcs),
                details={
                    "effective_value": {
                        f"{pfx}controls.initial_y": y_val,
                        f"{pfx}mod.initial_y": mod_hdr.initial_y,
                    },
                    "upstream_ref": str(refs.get("CFG_INCON_004_y_mod", "")),
                },
            )
        )

    if (
        not load_mod
        and _is_explicit(stage, "controls", "initial_y")
        and y_val is not None
        and y_val >= 0.0
        and z_val is not None
        and z_val >= 0.0
        and (y_val + z_val) > 1.0 + 1.0e-9
    ):
        subj = f"{pfx}controls.initial_y+{pfx}controls.initial_z"
        srcs = [
            s
            for s in (
                _last_source(stage, "controls", "initial_y"),
                _last_source(stage, "controls", "initial_z"),
            )
            if s is not None
        ]
        warnings.append(
            ConflictWarning(
                warning_id=f"CFG-INCON-004:{subj}",
                rule="CFG-INCON-004",
                subject=subj,
                warning_class="inconsistent",
                severity="warn",
                stage_id=stage.stage_id,
                message=(
                    f"Initial mass fractions Y ({y_val}) + Z ({z_val}) > 1.0."
                ),
                sources=tuple(srcs),
                details={
                    "effective_value": {
                        f"{pfx}controls.initial_y": y_val,
                        f"{pfx}controls.initial_z": z_val,
                    },
                    "upstream_ref": str(refs.get("CFG_INCON_004_comp_sum", "")),
                },
            )
        )

    if (
        not load_mod
        and _is_explicit(stage, "controls", "initial_he3")
        and he3_val is not None
        and he3_val > 0.0
        and y_val is not None
        and y_val >= 0.0
        and he3_val > y_val
    ):
        subj = f"{pfx}controls.initial_he3+{pfx}controls.initial_y"
        srcs = [
            s
            for s in (
                _last_source(stage, "controls", "initial_he3"),
                _last_source(stage, "controls", "initial_y"),
            )
            if s is not None
        ]
        warnings.append(
            ConflictWarning(
                warning_id=f"CFG-INCON-004:{subj}",
                rule="CFG-INCON-004",
                subject=subj,
                warning_class="inconsistent",
                severity="warn",
                stage_id=stage.stage_id,
                message=(
                    f"controls.initial_he3 ({he3_val}) exceeds "
                    f"controls.initial_y ({y_val})."
                ),
                sources=tuple(srcs),
                details={
                    "effective_value": {
                        f"{pfx}controls.initial_he3": he3_val,
                        f"{pfx}controls.initial_y": y_val,
                    },
                    "upstream_ref": str(refs.get("CFG_INCON_004_comp_sum", "")),
                },
            )
        )

    # Check diffusion requirement (h1 and he4 present in active net).
    chg_net = bool(
        _eff_val(stage, "star_job", "change_net", defaults)
        or _eff_val(stage, "star_job", "change_initial_net", defaults)
    )
    net_name = (
        str(_eff_val(stage, "star_job", "new_net_name", defaults) or "")
        if chg_net
        else (
            mod_hdr.net_name
            if load_mod and mod_hdr is not None
            else "basic.net"
        )
    )
    net_isos = load_net_isotopes(net_name, ctx.mesa_dir, base_dir=ctx.base_dir)
    if (
        net_isos is None
        and load_mod
        and mod_hdr is not None
        and mod_hdr.isotope_names
        and not chg_net
    ):
        net_isos = frozenset(mod_hdr.isotope_names)

    if (
        bool(_eff_val(stage, "controls", "do_element_diffusion", defaults))
        and net_isos is not None
        and ("h1" not in net_isos or "he4" not in net_isos)
    ):
        subj = f"{pfx}controls.do_element_diffusion+{pfx}star_job.new_net_name"
        srcs = [
            s
            for s in (
                _last_source(stage, "controls", "do_element_diffusion"),
                _last_source(stage, "star_job", "new_net_name"),
            )
            if s is not None
        ]
        warnings.append(
            ConflictWarning(
                warning_id=f"CFG-INCON-004:{subj}",
                rule="CFG-INCON-004",
                subject=subj,
                warning_class="inconsistent",
                severity="warn",
                stage_id=stage.stage_id,
                message=(
                    f"Element diffusion requires h1 and he4 in active net "
                    f"'{net_name}'."
                ),
                sources=tuple(srcs),
                details={
                    "effective_value": {
                        f"{pfx}controls.do_element_diffusion": True,
                        "net_name": net_name,
                    },
                    "upstream_ref": str(
                        refs.get("CFG_INCON_004_net_compat", "")
                    ),
                },
            )
        )

    return warnings


def _guard_holds(
    guard: str,
    stage: StageResolution,
    defaults: Mapping[tuple[str, str], Any],
) -> bool:
    if not guard:
        return True
    for clause in [c.strip() for c in guard.split(" and ") if c.strip()]:
        neg = False
        if clause.startswith("not "):
            neg = True
            clause = clause[4:].strip()
        nl_g, k_g = clause.split(".", 1)
        val = bool(_eff_val(stage, nl_g, k_g, defaults))
        if neg:
            val = not val
        if not val:
            return False
    return True


def _evaluate_incon_005(
    stage: StageResolution,
    rules: ConflictRuleTable,
    ctx: RuntimeStageContext,
    reg: Mapping[tuple[str, str], MigrationEntry],
) -> list[ConflictWarning]:
    from spyres.migrate.resolver import ConflictWarning

    warnings: list[ConflictWarning] = []
    defaults = rules.defaults
    pfx = f"{ctx.component_label}." if ctx.component_label else ""

    for rule in rules.blend_ordering_rules:
        guard = str(rule.get("guard", ""))
        if not _guard_holds(guard, stage, defaults):
            continue
        nl = str(rule["namelist"])
        left_k = str(rule["left"])
        left_val = _as_float(_eff_val(stage, nl, left_k, defaults))
        if left_val is None:
            continue
        skip_neg = bool(rule.get("skip_if_negative", False))
        if skip_neg and left_val < 0.0:
            continue

        left_canon = _canon_subject(
            nl,
            left_k,
            stage.resolved.get((nl.lower(), left_k.lower())),
            reg,
            prefix=pfx,
        )
        left_name = _canon_name(
            nl, left_k, stage.resolved.get((nl.lower(), left_k.lower())), reg
        )
        left_raw_qual = f"{nl}.{left_name}"
        ref = str(rule.get("upstream_ref", ""))
        msg = str(rule.get("message", ""))
        sev = str(rule.get("severity", "warn"))

        if "threshold" in rule:
            thresh = float(rule["threshold"])
            op = str(rule.get("op", "le"))
            violated = left_val > thresh if op == "le" else left_val >= thresh
            if violated and _is_explicit(stage, nl, left_k):
                src_l = _last_source(stage, nl, left_k)
                warnings.append(
                    ConflictWarning(
                        warning_id=f"CFG-INCON-005:{left_canon}",
                        rule="CFG-INCON-005",
                        subject=left_canon,
                        warning_class="inconsistent",
                        severity=sev,
                        stage_id=stage.stage_id,
                        message=msg or f"{left_canon} violates bound {thresh}.",
                        sources=(src_l,) if src_l is not None else (),
                        details={
                            "effective_value": {left_raw_qual: left_val},
                            "upstream_ref": ref,
                        },
                    )
                )
            continue

        right_k = str(rule["right"])
        right_val = _as_float(_eff_val(stage, nl, right_k, defaults))
        if right_val is None:
            continue
        if skip_neg and right_val < 0.0:
            continue
        if (
            nl == "kap"
            and left_k.startswith("kap_blend_logT")
            and (left_val <= 0.0 or right_val <= 0.0)
        ):
            continue

        # Only trigger when at least one side was explicitly configured.
        if not (
            _is_explicit(stage, nl, left_k) or _is_explicit(stage, nl, right_k)
        ):
            continue

        require_ge = bool(rule.get("require_ge", False))
        violated = left_val < right_val if require_ge else left_val > right_val
        if violated:
            right_canon = _canon_subject(
                nl,
                right_k,
                stage.resolved.get((nl.lower(), right_k.lower())),
                reg,
                prefix=pfx,
            )
            right_name = _canon_name(
                nl,
                right_k,
                stage.resolved.get((nl.lower(), right_k.lower())),
                reg,
            )
            right_raw_qual = f"{nl}.{right_name}"
            subj = f"{left_canon}+{right_canon}"
            srcs = [
                s
                for s in (
                    _last_source(stage, nl, left_k),
                    _last_source(stage, nl, right_k),
                )
                if s is not None
            ]
            warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-INCON-005:{subj}",
                    rule="CFG-INCON-005",
                    subject=subj,
                    warning_class="inconsistent",
                    severity=sev,
                    stage_id=stage.stage_id,
                    message=msg
                    or (
                        f"Inverted blend bounds between {left_canon} and "
                        f"{right_canon}."
                    ),
                    sources=tuple(srcs),
                    details={
                        "effective_value": {
                            left_raw_qual: left_val,
                            right_raw_qual: right_val,
                        },
                        "upstream_ref": ref,
                    },
                )
            )

    return warnings


def _component_label(comp_key: str, comp_stage: StageResolution) -> str:
    if comp_stage.entry_inlist:
        return Path(comp_stage.entry_inlist).name
    return comp_key


def _evaluate_binary_cross_component(
    stage: StageResolution,
    rules: ConflictRuleTable,
) -> list[ConflictWarning]:
    from spyres.migrate.resolver import ConflictWarning

    if len(stage.components) < 2:
        return []
    defaults = rules.defaults
    refs = rules.incon_refs

    evolve_both = bool(
        _eff_val(stage, "binary_job", "evolve_both_stars", defaults)
    )
    pm_i = 0 if evolve_both else 2
    if bool(
        _eff_val(stage, "binary_job", "change_point_mass_i", defaults)
        or _eff_val(
            stage, "binary_job", "change_initial_point_mass_i", defaults
        )
    ):
        pm_raw = _eff_val(stage, "binary_job", "new_point_mass_i", defaults)
        if isinstance(pm_raw, int):
            pm_i = pm_raw
    if pm_i != 0:
        return []

    items = sorted(stage.components.items())
    k1, c1 = items[0]
    k2, c2 = items[1]
    lbl1 = _component_label(k1, c1)
    lbl2 = _component_label(k2, c2)
    warnings: list[ConflictWarning] = []

    if _is_explicit(c1, "kap", "zbase") and _is_explicit(c2, "kap", "zbase"):
        z1 = _as_float(_eff_val(c1, "kap", "zbase", defaults))
        z2 = _as_float(_eff_val(c2, "kap", "zbase", defaults))
        tol = float(refs.get("z_mismatch_rel_tol", DEFAULT_Z_TOL))
        if (
            z1 is not None
            and z2 is not None
            and z1 >= 0.0
            and z2 >= 0.0
            and _rel_differs(z1, z2, tol)
        ):
            subj = f"{lbl1}.kap.Zbase+{lbl2}.kap.Zbase"
            srcs = [
                s
                for s in (
                    _last_source(c1, "kap", "zbase"),
                    _last_source(c2, "kap", "zbase"),
                )
                if s is not None
            ]
            warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-INCON-005:{subj}",
                    rule="CFG-INCON-005",
                    subject=subj,
                    warning_class="inconsistent",
                    severity="warn",
                    stage_id=stage.stage_id,
                    message=(
                        f"Binary components disagree on kap.Zbase: "
                        f"{lbl1}={z1} vs {lbl2}={z2}."
                    ),
                    sources=tuple(srcs),
                    details={
                        "effective_value": {
                            f"{lbl1}.kap.Zbase": z1,
                            f"{lbl2}.kap.Zbase": z2,
                        },
                        "upstream_ref": str(
                            refs.get("CFG_INCON_005_binary_zbase", "")
                        ),
                    },
                )
            )

    save1 = bool(
        _eff_val(c1, "star_job", "save_model_when_terminate", defaults)
    )
    save2 = bool(
        _eff_val(c2, "star_job", "save_model_when_terminate", defaults)
    )
    if save1 and save2:
        fn1 = str(
            _eff_val(c1, "star_job", "save_model_filename", defaults) or ""
        )
        fn2 = str(
            _eff_val(c2, "star_job", "save_model_filename", defaults) or ""
        )
        if fn1 and fn1 == fn2:
            subj = (
                f"binary.{lbl1}.star_job.save_model_filename+"
                f"{lbl2}.star_job.save_model_filename"
            )
            srcs = [
                s
                for s in (
                    _last_source(c1, "star_job", "save_model_filename"),
                    _last_source(c2, "star_job", "save_model_filename"),
                )
                if s is not None
            ]
            warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-INCON-005:{subj}",
                    rule="CFG-INCON-005",
                    subject=subj,
                    warning_class="inconsistent",
                    severity="warn",
                    stage_id=stage.stage_id,
                    message=(
                        f"Both binary stars save models to identical file "
                        f"{fn1!r}."
                    ),
                    sources=tuple(srcs),
                    details={
                        "effective_value": {
                            f"{lbl1}.star_job.save_model_filename": fn1,
                            f"{lbl2}.star_job.save_model_filename": fn2,
                        },
                        "upstream_ref": str(
                            refs.get("CFG_INCON_005_binary_save", "")
                        ),
                    },
                )
            )

    return warnings


def _resolve_loaded_mod_header(
    stage: StageResolution,
    *,
    base_dir: Path,
    prior_mods: Mapping[str, ModModelHeader],
    defaults: Mapping[tuple[str, str], Any],
) -> ModModelHeader | None:
    if not bool(_eff_val(stage, "star_job", "load_saved_model", defaults)):
        return None
    filename = str(
        _eff_val(stage, "star_job", "load_model_filename", defaults) or ""
    ).strip()
    if not filename or filename == "undefined":
        return None
    if filename in prior_mods:
        return prior_mods[filename]
    mod_path = Path(filename)
    if not mod_path.is_absolute():
        mod_path = base_dir / filename
    return parse_mod_header(mod_path, base_dir=base_dir)


def infer_saved_mod_header(
    stage: StageResolution,
    *,
    loaded_mod: ModModelHeader | None,
    rules: ConflictRuleTable,
) -> ModModelHeader | None:
    """Infer lightweight ``.mod`` metadata produced by a stage."""
    out_name = stage.spec.output_mod or str(
        _eff_val(stage, "star_job", "save_model_filename", rules.defaults) or ""
    )
    if not out_name:
        return None

    defaults = rules.defaults
    rot_on, _, _ = _rotation_flag_active(stage, defaults, loaded_mod)
    has_rsp, _, _ = _runtime_bool_flag_active(
        stage,
        defaults,
        loaded_mod,
        create_key="create_rsp_model",
        change_keys=("change_rsp_flag", "change_initial_rsp_flag"),
        new_key="new_rsp_flag",
        mod_has_bit=loaded_mod.has_rsp if loaded_mod is not None else False,
    )
    has_rsp2, _, _ = _runtime_bool_flag_active(
        stage,
        defaults,
        loaded_mod,
        create_key="create_rsp2_model",
        change_keys=("change_rsp2_flag", "change_initial_rsp2_flag"),
        new_key="new_rsp2_flag",
        mod_has_bit=loaded_mod.has_rsp2 if loaded_mod is not None else False,
    )
    file_type = 0
    if rot_on:
        file_type |= 1 << _BIT_ROTATION
    if has_rsp:
        file_type |= 1 << _BIT_RSP
    if has_rsp2:
        file_type |= 1 << _BIT_RSP2

    load_mod = bool(_eff_val(stage, "star_job", "load_saved_model", defaults))
    create_rsp = bool(
        _eff_val(stage, "star_job", "create_rsp_model", defaults)
        or _eff_val(stage, "star_job", "create_rsp2_model", defaults)
    )
    m_msun = (
        loaded_mod.m_msun
        if (
            load_mod
            and loaded_mod is not None
            and loaded_mod.m_msun is not None
        )
        else _as_float(_eff_val(stage, "controls", "initial_mass", defaults))
    )
    if create_rsp:
        rsp_m = _as_float(_eff_val(stage, "controls", "rsp_mass", defaults))
        if rsp_m is not None and rsp_m > 0.0:
            m_msun = rsp_m
    if bool(
        _eff_val(stage, "star_job", "relax_mass", defaults)
        or _eff_val(stage, "star_job", "relax_initial_mass", defaults)
    ):
        nm = _as_float(_eff_val(stage, "star_job", "new_mass", defaults))
        if nm is not None and nm > 0.0:
            m_msun = nm

    init_z = (
        loaded_mod.initial_z
        if (
            load_mod
            and loaded_mod is not None
            and loaded_mod.initial_z is not None
        )
        else _as_float(_eff_val(stage, "controls", "initial_z", defaults))
    )
    if create_rsp:
        rsp_z = _as_float(_eff_val(stage, "controls", "rsp_z", defaults))
        if rsp_z is not None and rsp_z >= 0.0:
            init_z = rsp_z
    for zf in ("relax_z", "relax_initial_z", "change_z", "change_initial_z"):
        if bool(_eff_val(stage, "star_job", zf, defaults)):
            nz = _as_float(_eff_val(stage, "star_job", "new_z", defaults))
            if nz is not None and nz >= 0.0:
                init_z = nz
                break

    init_y = (
        loaded_mod.initial_y
        if (
            load_mod
            and loaded_mod is not None
            and loaded_mod.initial_y is not None
        )
        else _as_float(_eff_val(stage, "controls", "initial_y", defaults))
    )
    for yf in ("relax_y", "relax_initial_y", "change_y", "change_initial_y"):
        if bool(_eff_val(stage, "star_job", yf, defaults)):
            ny = _as_float(_eff_val(stage, "star_job", "new_y", defaults))
            if ny is not None and ny >= 0.0:
                init_y = ny
                break

    chg_net = bool(
        _eff_val(stage, "star_job", "change_net", defaults)
        or _eff_val(stage, "star_job", "change_initial_net", defaults)
    )
    net_name = (
        str(_eff_val(stage, "star_job", "new_net_name", defaults) or "")
        if chg_net
        else (
            loaded_mod.net_name
            if (load_mod and loaded_mod is not None and loaded_mod.net_name)
            else "basic.net"
        )
    )

    return ModModelHeader(
        path=out_name,
        rel_path=out_name,
        file_type=file_type,
        m_msun=m_msun,
        initial_z=init_z,
        initial_y=init_y,
        net_name=net_name,
    )


def _evaluate_stage_conflicts_impl(
    stage: StageResolution,
    *,
    base_dir: Path,
    mesa_dir: Path | None,
    prior_mods: Mapping[str, ModModelHeader] | None,
    is_binary_component: bool,
    component_label: str,
    rules: ConflictRuleTable,
) -> tuple[list[ConflictWarning], ModModelHeader | None]:
    reg = _load_migration_controls()
    pmods = dict(prior_mods) if prior_mods is not None else {}

    mod_hdr = _resolve_loaded_mod_header(
        stage, base_dir=base_dir, prior_mods=pmods, defaults=rules.defaults
    )
    ctx = RuntimeStageContext(
        base_dir=base_dir,
        mesa_dir=mesa_dir,
        loaded_mod=mod_hdr,
        is_binary_component=is_binary_component,
        component_label=component_label,
    )

    warnings: list[ConflictWarning] = []
    consumed: set[tuple[str, str]] = set()

    w4, c4 = _evaluate_inert_004(stage, reg)
    warnings.extend(w4)
    consumed.update(c4)

    w2, c2 = _evaluate_inert_002(stage, rules, ctx, reg)
    warnings.extend(w2)
    consumed.update(c2)

    w3, c3 = _evaluate_inert_003(stage, rules, ctx, reg)
    warnings.extend(w3)
    consumed.update(c3)

    w1, c1 = _evaluate_inert_001(stage, rules, ctx, reg, consumed)
    warnings.extend(w1)

    inert_set = consumed | c1
    warnings.extend(_evaluate_incon_001(stage, rules, ctx, reg, inert_set))
    warnings.extend(_evaluate_incon_002(stage, rules, ctx, reg))
    warnings.extend(_evaluate_incon_003(stage, rules, ctx, reg))
    warnings.extend(_evaluate_incon_004(stage, rules, ctx, reg))
    warnings.extend(_evaluate_incon_005(stage, rules, ctx, reg))
    warnings.extend(_evaluate_rtw_001(stage, rules, ctx, reg))
    warnings.extend(_evaluate_rtw_002(stage, rules, ctx))
    warnings.extend(_evaluate_rtw_003(stage, rules, ctx))

    for comp_key, comp_stage in sorted(stage.components.items()):
        comp_lbl = _component_label(comp_key, comp_stage)
        comp_warnings, _ = _evaluate_stage_conflicts_impl(
            comp_stage,
            base_dir=base_dir,
            mesa_dir=mesa_dir,
            prior_mods=pmods,
            is_binary_component=(comp_key != "astero"),
            component_label=comp_lbl if comp_key != "astero" else "",
            rules=rules,
        )
        warnings.extend(comp_warnings)

    if stage.components and "astero" not in stage.components:
        warnings.extend(_evaluate_binary_cross_component(stage, rules))

    for sw in stage.warnings:
        if sw.rule == "CFG-STAGE-001":
            sw_key = str(sw.details.get("key", ""))
            ref_key = f"CFG_STAGE_001_{sw_key.replace('.', '_')}"
            if ref_key in rules.incon_refs:
                sw.details["upstream_ref"] = str(rules.incon_refs[ref_key])

    produced = infer_saved_mod_header(stage, loaded_mod=mod_hdr, rules=rules)
    return warnings, produced


def evaluate_stage_conflicts(
    stage: StageResolution,
    *,
    base_dir: Path,
    mesa_dir: Path | None = None,
    prior_mods: Mapping[str, ModModelHeader] | None = None,
    is_binary_component: bool = False,
    component_label: str = "",
    rules: ConflictRuleTable | None = None,
) -> tuple[list[ConflictWarning], ModModelHeader | None]:
    """Evaluate all Class 2 & Class 3 rules for a single ``StageResolution``."""
    base_tbl = load_conflict_rules() if rules is None else rules
    tbl = _apply_mesa_defaults(base_tbl, mesa_dir)
    return _evaluate_stage_conflicts_impl(
        stage,
        base_dir=base_dir,
        mesa_dir=mesa_dir,
        prior_mods=prior_mods,
        is_binary_component=is_binary_component,
        component_label=component_label,
        rules=tbl,
    )


def evaluate_policy(
    warnings: Sequence[ConflictWarning],
    *,
    acknowledged: Sequence[str] = (),
    policy_source: SourceLocation | None = None,
    rules: ConflictRuleTable | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[str],
    list[ConflictWarning],
]:
    """Classify warnings vs acknowledgements and emit stale warns."""
    from spyres.migrate.resolver import ConflictWarning, _match_acknowledgement

    tbl = load_conflict_rules() if rules is None else rules
    ack_list = validate_acknowledgements(acknowledged)
    ack_set = set(ack_list)

    emitted: list[dict[str, Any]] = []
    acked: list[dict[str, Any]] = []
    matched_acks: set[str] = set()

    for w in warnings:
        matched_id = _match_acknowledgement(w, ack_set)
        if matched_id is not None:
            matched_acks.add(matched_id)
            acked.append(
                {
                    "id": w.warning_id,
                    "rule": w.rule,
                    "class": w.warning_class,
                    "severity": w.severity,
                    "acknowledged_by": matched_id,
                }
            )
        else:
            entry = w.to_dict()
            entry["acknowledged"] = False
            emitted.append(entry)

    stale = sorted(ack_set - matched_acks)
    policy_warnings: list[ConflictWarning] = []
    ref = str(
        tbl.incon_refs.get(
            "CFG_POLICY_001", "docs/design/settings-contract.md:205,313"
        )
    )
    for stale_id in stale:
        pw = ConflictWarning(
            warning_id=f"CFG-POLICY-001:{stale_id}",
            rule="CFG-POLICY-001",
            subject=stale_id,
            warning_class="policy",
            severity="warn",
            stage_id="policy",
            message=(
                f"Stale acknowledgement {stale_id!r} did not match any "
                "emitted warning."
            ),
            sources=(policy_source,) if policy_source is not None else (),
            details={
                "effective_value": stale_id,
                "upstream_ref": ref,
            },
        )
        policy_warnings.append(pw)
        p_dict = pw.to_dict()
        p_dict["acknowledged"] = False
        emitted.append(p_dict)

    return emitted, acked, stale, policy_warnings


def evaluate_result_conflicts(
    result: ResolutionResult,
    *,
    mesa_dir: Path | None = None,
    rules: ConflictRuleTable | None = None,
) -> list[ConflictWarning]:
    """Evaluate Class 2 & Class 3 rules sequentially across all stages."""
    base_tbl = load_conflict_rules() if rules is None else rules
    tbl = _apply_mesa_defaults(base_tbl, mesa_dir)
    base_dir = Path(result.root)
    if base_dir.is_file():
        base_dir = base_dir.parent

    prior_mods: dict[str, ModModelHeader] = {}
    all_new: list[ConflictWarning] = []

    for st in result.stages:
        if st.spec.op == "cp" and st.spec.cp_src and st.spec.cp_dst:
            src_path = Path(st.spec.cp_src)
            if not src_path.is_absolute():
                src_path = base_dir / st.spec.cp_src
            if st.spec.cp_src in prior_mods:
                prior_mods[st.spec.cp_dst] = prior_mods[st.spec.cp_src]
            else:
                parsed = parse_mod_header(src_path, base_dir=base_dir)
                if parsed is not None:
                    prior_mods[st.spec.cp_dst] = parsed
            continue

        if st.spec.op != "do_one":
            continue

        st_warnings, produced = _evaluate_stage_conflicts_impl(
            st,
            base_dir=base_dir,
            mesa_dir=mesa_dir,
            prior_mods=prior_mods,
            is_binary_component=False,
            component_label="",
            rules=tbl,
        )
        st.warnings.extend(st_warnings)
        all_new.extend(st_warnings)
        if produced is not None:
            prior_mods[produced.rel_path] = produced
            if st.spec.output_mod:
                prior_mods[st.spec.output_mod] = produced

    return all_new
