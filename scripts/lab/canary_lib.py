# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure helpers for the canary feature inventory and held-out seal (#2213).

This module holds everything in ``build_canary_inventory.py`` that does not
touch real data: feature derivation from resolved control values, parsers
for the stored MESA reference files (``.mod`` headers, ``testhub.yml``,
history headers, terminal output), the coverage matrix and the wave strata.
The TOML writer is in ``lab_toml.py`` and the held-out seal in
``heldout_seal.py``.

Resolved control values arrive as a flat mapping from ``(namelist, key)``
(both lower case) to the effective value: a scalar, or a dict from slot
string to scalar for array controls. ``explicit`` is the subset of keys an
inlist sets (the rest hold MESA ``26.4.1`` defaults).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

type Scalar = str | int | float | bool | None
type Value = Scalar | dict[str, Scalar]
type Controls = Mapping[tuple[str, str], Value]


# Namelists that only drive plotting or output layout.
_SKIP_NAMELISTS = frozenset({"pgstar", "pgbinary", "astero_pgstar_controls"})

# Keys that are bookkeeping (output cadence, file names, terminal layout,
# test-harness checks).
_BOOKKEEPING = re.compile(
    r"(_interval$|^extra_.*inlist|^read_extra|inlist_name|^history_|"
    r"^profile_|^photo_|^log_directory|^terminal|terminal_output|"
    r"^num_trace|^trace_|filename|_dir$|_directory$|^write_|^save_|"
    r"^pause|^report_|^show_|^pgstar_flag|^pgbinary_flag|^disable_pgstar|"
    r"^echo_|^do_history_file|^star_history_|^binary_history_|^append_|"
    r"^warn_|^initial_model_number|^set_initial_model_number|"
    r"^required_termination_code|^first_model_for_timing|"
    r"^max_num_profile_models|^steps_to_take_before)"
)

# Ordered key-family rules for explicitly set controls; the first match
# wins, so specific stopping conditions precede the generic ``_limit``.
_FAMILY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "hooks",
        re.compile(
            r"^use_other_|^x_(ctrl|integer_ctrl|logical_ctrl|"
            r"character_ctrl)$"
        ),
    ),
    ("rsp", re.compile(r"^rsp_")),
    ("output", re.compile(r"pulse_data|^fgong_|^surf_avg_|^fill_arrays")),
    ("kap", re.compile(r"op_mono|_for_kap$")),
    ("eos", re.compile(r"coulomb_corrections")),
    (
        "hydro_bc",
        re.compile(
            r"outer_bc|vsurf|^velocity_logt|drag|"
            r"k_const_mass|k_below_const_q|^d_visc"
        ),
    ),
    ("wd_physics", re.compile(r"phase_separation|sedimentation")),
    ("energy_injection", re.compile(r"inject_extra_ergs|^inject_")),
    (
        "termination",
        re.compile(
            r"^max_age|^max_model_number|^stop_|^when_to_stop|"
            r"_(upper|lower)_limit$|^xa_central_|^fe_core_infall|"
            r"_core_mass_limit$|^star_mass_(max|min)_limit|"
            r"^log_center_.*_limit|^center_.*_limit|^surface_accel_div_grav|"
            r"^omega_div_omega_crit_limit|^min_timestep_limit|"
            r"^gamma_center_limit|^eta_center_limit|^envelope_mass_limit|"
            r"^retry_limit|^max_number_retries|^accretor_overflow_terminate|"
            r"^max_period_|^min_period_|^termination_|_boundary_.*_fraction$"
        ),
    ),
    (
        "timestep",
        re.compile(
            r"^delta_|^dx_|^dt_|timestep|^varcontrol|^time_delta|^dlog|_dt_|"
            r"^min_dt|^max_dt|^max_years_for|^dh_|^dxdt_nuc_|^dlg|^lgl_|"
            r"_drop_factor$|^never_skip_hard_limits|initial_dt|"
            r"limit_for_rel_error_in_energy_conservation"
        ),
    ),
    (
        "solver",
        re.compile(
            r"^solver|^tol_|^iter_for|gold|^newton|^corr_|"
            r"^scale_max_correction|^max_tries|retr|^redo|convergence|"
            r"^min_xa_hard|^sum_xa|run_e_err|energy_eqn|^use_dedt|eps_grav|"
            r"^include_.*_in_energy|^ignore_|^max_abs_rel|^xa_scale|"
            r"^make_gradr_sticky|^max_num_.*iters|^max_iter"
        ),
    ),
    (
        "mixing",
        re.compile(
            r"mlt|mixing_length|ledoux|semiconvection|thermohaline|overshoot|"
            r"predictive|premix|gradt_excess|superad|^min_d_mix|^set_min_d_mix|"
            r"^mix_factor|tdc|rti|^d_omega|^remove_small_d|^remove_embedded|"
            r"^remove_mixing|^conv_|conv_timescale|^sig_|_sig_|brunt|gradl|"
            r"convecti|conv_vel|dropout|^prune_bad_cz|mixing_singleton"
        ),
    ),
    (
        "rotation",
        re.compile(
            r"rotation|omega|^am_|^d_(dsi|sh|ssi|es|gsf|st)_factor|w_div_wc|"
            r"j_rot|angular|^near_zams_relax|_st$|^smooth_(d|nu|am)_"
        ),
    ),
    ("diffusion", re.compile(r"diffusion|radaccel|levitation")),
    (
        "winds_mass",
        re.compile(
            r"wind|reimers|blocker|dutch|de_jager|vink|van_loon|"
            r"nieuwenhuijzen|mdot|mass_change|accret|^relax_mass|mass_loss"
        ),
    ),
    (
        "mesh",
        re.compile(
            r"mesh|^max_dq|^min_dq|^xtra_|split_merge|remesh|^max_allowed_nz|"
            r"^max_center_cell_dq|^max_surface_cell_dq|_function_weight|"
            r"^merge_|^split_|xa_function|^min_surface_cell_dq|^max_num_merge|"
            r"^t_function|^center_avg_value_dq"
        ),
    ),
    (
        "atmosphere",
        re.compile(
            r"^atm_|tau_factor|irrad|tsurf|^which_atm|pextra|spot|t_tau"
        ),
    ),
    (
        "network_burn",
        re.compile(
            r"net|burn|rate|screen|^eps_nuc|nuc_|reaction|weak|ecapture|"
            r"^adjust_abundances|^auto_extend|^new_frac|abundance|^ye_|metals|"
            r"zfracs|^min_x_for_|3a_"
        ),
    ),
    ("timestep", re.compile(r"_limit$|_limit_")),
    (
        "setup",
        re.compile(
            r"relax|^create_|^load_|^set_initial|^change_|^new_|^initial_|"
            r"zams|^set_|^remove_|fallback|^pre_ms_|^core_avg_|"
            r"_for_create_initial_model"
        ),
    ),
)

# Columns of a ``.mod`` file that are structure-solver variables.
_SOLVER_MOD_COLUMNS = (
    "lnd",
    "lnt",
    "lnr",
    "l",
    "et",
    "v",
    "u",
    "alpha_rti",
    "w",
    "ln_cvpv0",
    "lnpgas",
)
_NON_SPECIES_MOD_COLUMNS = frozenset(
    {"dq", "omega", "j_rot", "mlt_vc", "conv_vel", "lnpgas"}
) | frozenset(_SOLVER_MOD_COLUMNS)


# ---------------------------------------------------------------------------
# Feature derivation
# ---------------------------------------------------------------------------


def family_of(namelist: str, key: str) -> str:
    """Return the feature family of an explicitly set control.

    Args:
        namelist: Lower-case namelist name (``"controls"``, ``"eos"``, ...).
        key: Lower-case control name without subscript.

    Returns:
        Family label such as ``"mixing"``, ``"eos"`` or ``"binary"``.
    """
    if namelist in ("eos", "kap", "colors"):
        return namelist
    if namelist.startswith("binary"):
        return "binary"
    if namelist.startswith("astero"):
        return "astero"
    for fam, pat in _FAMILY_RULES:
        if pat.search(key):
            return fam
    return "other"


def _fmt(value: Scalar) -> str:
    """Render a scalar control value as a short stable string."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "none"
    if isinstance(value, float):
        return repr(value)
    return str(value).strip()


def explicit_features(
    controls: Controls, explicit: Iterable[tuple[str, str]]
) -> set[str]:
    """Derive features from the controls an inlist sets explicitly.

    String and logical controls give ``family:nl.key=value`` (one feature
    per distinct value for arrays); numeric controls give
    ``family:nl.key:set``. Plot namelists and bookkeeping keys are skipped.

    Args:
        controls: Effective values keyed by ``(namelist, key)``.
        explicit: Keys set explicitly by the case's inlists.

    Returns:
        Set of feature identifiers.
    """
    out: set[str] = set()
    for nl, key in explicit:
        if nl in _SKIP_NAMELISTS or _BOOKKEEPING.search(key):
            continue
        fam = family_of(nl, key)
        val = controls.get((nl, key))
        vals: list[Scalar] = (
            list(val.values()) if isinstance(val, dict) else [val]
        )
        textual = [v for v in vals if isinstance(v, (str, bool))]
        if textual and len(textual) == len(vals):
            for v in sorted({_fmt(v) for v in textual}):
                if v:
                    out.add(f"{fam}:{nl}.{key}={v}")
        else:
            out.add(f"{fam}:{nl}.{key}:set")
    return out


def _get(c: Controls, nl: str, key: str) -> Value:
    return c.get((nl, key))


def _truthy(v: Value) -> bool:
    if isinstance(v, dict):
        return any(_truthy(x) for x in v.values())
    return bool(v) and v != "" and v != 0


def _pos(v: Value) -> bool:
    if isinstance(v, dict):
        return any(_pos(x) for x in v.values())
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0


def _strs(v: Value) -> list[str]:
    if isinstance(v, dict):
        return sorted({_fmt(x) for x in v.values() if _fmt(x)})
    s = _fmt(v) if v is not None else ""
    return [s] if s else []


def _flag(c: Controls, name: str) -> bool:
    """Return whether a star_job ``change_*_flag`` turns ``name`` on."""
    sj = "star_job"
    return _truthy(_get(c, sj, f"new_{name}_flag")) and (
        _truthy(_get(c, sj, f"change_{name}_flag"))
        or _truthy(_get(c, sj, f"change_initial_{name}_flag"))
    )


_WIND_FACTOR = {
    "dutch": "dutch_scaling_factor",
    "reimers": "reimers_scaling_factor",
    "blocker": "blocker_scaling_factor",
    "de jager": "de_jager_scaling_factor",
    "van loon": "van_loon_scaling_factor",
    "nieuwenhuijzen": "nieuwenhuijzen_scaling_factor",
}


def module_features(
    c: Controls,
    suite: str,
    *,
    binary_parent: bool = False,
    structure: Collection[str] = (),
) -> set[str]:
    """Derive live physics and numerics modules from effective values.

    Unlike :func:`explicit_features`, these include modules that are on by
    MESA default (for example FreeEOS or Type 2 opacities).

    Args:
        c: Effective values (defaults included) keyed by
            ``(namelist, key)``.
        suite: ``"star"``, ``"binary"`` or ``"astero"``.
        binary_parent: The values are a binary run's top-level stage; only
            binary modules are derived from it (each star is a component).
        structure: Lower-case ``.mod`` columns of the reference model; an
            ``omega``, ``v``, ``u`` or ``alpha_rti`` column marks rotation,
            ``v_flag``, ``u_flag`` or RTI as live even when a loaded model,
            not the inlist, carries the flag.

    Returns:
        Set of ``module:...`` feature identifiers.
    """
    if binary_parent:
        return _binary_modules(c)
    f: set[str] = set()
    ct, sj = "controls", "star_job"
    for key in (
        "use_freeeos",
        "use_opal_scvh",
        "use_skye",
        "use_pc",
        "use_cms",
    ):
        if _truthy(_get(c, "eos", key)):
            f.add(f"module:eos.{key[4:]}")
    if _truthy(_get(c, "kap", "use_type2_opacities")):
        f.add("module:kap.type2")
    for key in ("kap_file_prefix", "kap_lowt_prefix"):
        for s in _strs(_get(c, "kap", key)):
            f.add(f"module:kap.{key}={s}")
    if _strs(_get(c, "kap", "aesopus_filename")):
        f.add("module:kap.aesopus")
    if _truthy(_get(c, ct, "use_op_mono_alt_get_kap")):
        f.add("module:kap.op_mono")
    for s in _strs(_get(c, ct, "mlt_option")):
        f.add(f"module:mix.mlt_option={s}")
    ledoux = _truthy(_get(c, ct, "use_ledoux_criterion"))
    if ledoux:
        f.add("module:mix.ledoux")
    if ledoux and _pos(_get(c, ct, "alpha_semiconvection")):
        opt = "".join(_strs(_get(c, ct, "semiconvection_option")))
        f.add(f"module:mix.semiconvection={opt}")
    if _pos(_get(c, ct, "thermohaline_coeff")):
        opt = "".join(_strs(_get(c, ct, "thermohaline_option")))
        f.add(f"module:mix.thermohaline={opt}")
    for s in _strs(_get(c, ct, "overshoot_scheme")):
        if s != "none":
            f.add(f"module:mix.overshoot={s}")
    if _truthy(_get(c, ct, "predictive_mix")):
        f.add("module:mix.predictive_mix")
    if _truthy(_get(c, ct, "do_conv_premix")):
        f.add("module:mix.conv_premix")
    if _truthy(_get(c, ct, "okay_to_reduce_gradt_excess")):
        f.add("module:mix.gradt_excess")
    if _truthy(_get(c, ct, "use_superad_reduction")):
        f.add("module:mix.superad_reduction")
    if _flag(c, "rti") or "alpha_rti" in structure:
        f.add("module:mix.rti")
    if _flag(c, "rotation") or "omega" in structure:
        f.add("module:rot.rotation")
        for d in ("dsi", "sh", "ssi", "es", "gsf", "st"):
            if _pos(_get(c, ct, f"d_{d}_factor")):
                f.add(f"module:rot.d_{d}")
    if _truthy(_get(c, ct, "do_element_diffusion")):
        f.add("module:diff.element_diffusion")
    for slot in (
        "hot_wind_scheme",
        "cool_wind_rgb_scheme",
        "cool_wind_agb_scheme",
    ):
        for s in _strs(_get(c, ct, slot)):
            fac = _WIND_FACTOR.get(s.lower())
            if fac is None or _pos(_get(c, ct, fac)):
                f.add(f"module:wind.{slot}={s}")
    mc = _get(c, ct, "mass_change")
    if isinstance(mc, (int, float)) and not isinstance(mc, bool) and mc:
        f.add("module:mass.mass_change")
    for s in _strs(_get(c, ct, "atm_option")):
        f.add(f"module:atm.option={s}")
        if s == "T_tau":
            for r in _strs(_get(c, ct, "atm_t_tau_relation")):
                f.add(f"module:atm.t_tau_relation={r}")
        if s == "table":
            for r in _strs(_get(c, ct, "atm_table")):
                f.add(f"module:atm.table={r}")
    for s in _strs(_get(c, ct, "energy_eqn_option")):
        f.add(f"module:num.energy_eqn={s}")
    if _truthy(_get(c, ct, "use_gold2_tolerances")):
        f.add("module:num.gold2_tolerances")
    elif _truthy(_get(c, ct, "use_gold_tolerances")):
        f.add("module:num.gold_tolerances")
    for name in ("v", "u", "rsp"):
        if _flag(c, name):
            f.add(f"module:hydro.{name}_flag_set")
        if _flag(c, name) or name in structure:
            f.add(f"module:hydro.{name}_flag")
    if _truthy(_get(c, ct, "op_split_burn")):
        f.add("module:burn.op_split_burn")
    if _truthy(_get(c, ct, "use_split_merge_amr")):
        f.add("module:mesh.split_merge_amr")
    if not _truthy(_get(c, ct, "okay_to_remesh")):
        f.add("module:mesh.no_remesh")
    for key in (
        "create_pre_main_sequence_model",
        "load_saved_model",
        "create_initial_model",
        "create_rsp_model",
    ):
        if _truthy(_get(c, sj, key)):
            f.add(f"module:init.{key}")
    if _truthy(_get(c, "colors", "use_colors")):
        f.add("module:out.colors")
    if _truthy(_get(c, ct, "write_pulse_data_with_profile")):
        for s in _strs(_get(c, ct, "pulse_data_format")):
            f.add(f"module:out.pulse_data={s}")
    if suite == "astero":
        for key in ("search_type", "oscillation_code"):
            for s in _strs(_get(c, "astero_search_controls", key)):
                f.add(f"module:astero.{key}={s}")
    return f


def _binary_modules(c: Controls) -> set[str]:
    f: set[str] = set()
    bc, bj = "binary_controls", "binary_job"
    if _truthy(_get(c, bj, "evolve_both_stars")):
        f.add("module:bin.evolve_both_stars")
    else:
        f.add("module:bin.point_mass")
    for s in _strs(_get(c, bc, "mdot_scheme")):
        f.add(f"module:bin.mdot_scheme={s}")
    for key in (
        "do_jdot_gr",
        "do_jdot_ml",
        "do_jdot_ls",
        "do_jdot_mb",
        "do_jdot_missing_wind",
        "do_tidal_sync",
        "do_tidal_circ",
        "do_j_accretion",
        "limit_retention_by_mdot_edd",
        "do_wind_mass_transfer_1",
        "do_wind_mass_transfer_2",
    ):
        if _truthy(_get(c, bc, key)):
            f.add(f"module:bin.{key}")
    if _pos(_get(c, bc, "initial_eccentricity")):
        f.add("module:bin.eccentric")
    return f


def network_features(net_name: str, species: int | None) -> set[str]:
    """Return network features from a ``.mod`` header.

    Args:
        net_name: Network file name from the ``.mod`` header.
        species: Species count from the header, or ``None`` when absent.

    Returns:
        ``network:name=...`` and a species-count bucket feature.
    """
    f = {f"network:name={net_name}"} if net_name else set()
    if species is not None:
        lo_hi = ((1, 10), (11, 30), (31, 100), (101, 10**6))
        for lo, hi in lo_hi:
            if lo <= species <= hi:
                label = f"{lo}+" if hi == 10**6 else f"{lo}-{hi}"
                f.add(f"network:species={label}")
    return f


def extras_features(
    lifecycle: Iterable[str], other_hooks: Iterable[str], source_text: str
) -> set[str]:
    """Return features from a case's ``run_*_extras`` analysis.

    Args:
        lifecycle: Upstream extras routines the case overrides.
        other_hooks: ``other_*`` hook pointers the case assigns.
        source_text: Concatenated extras Fortran source (lower-cased here).

    Returns:
        ``extras:...`` and ``hook:...`` features.
    """
    f = {f"extras:{r}" for r in lifecycle}
    f |= {f"hook:{h}" for h in other_hooks}
    low = source_text.lower()
    if re.search(r"\buse\s+gyre_(lib|mesa_m)\b", low):
        f.add("extras:calls_gyre")
    if re.search(r"\badipls\b", low):
        f.add("extras:calls_adipls")
    return f


_STELLA = re.compile(r"^\s*&stella\b", re.IGNORECASE | re.MULTILINE)


def inlist_text_features(texts: Iterable[str]) -> set[str]:
    """Return features read directly from inlist text.

    The resolver covers the MESA namelists; the ``&stella`` export
    namelist is read by the STELLA hand-off and is detected here.

    Args:
        texts: Contents of the case's inlist files.

    Returns:
        ``{"module:out.stella_export"}`` when a ``&stella`` block exists.
    """
    if any(_STELLA.search(t) for t in texts):
        return {"module:out.stella_export"}
    return set()


# ---------------------------------------------------------------------------
# Reference-file parsers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModHeader:
    """Header facts of a MESA ``.mod`` file.

    Attributes:
        net_name: Network file name.
        species: Number of species.
        mass_msun: Stellar mass in solar masses.
        n_shells: Number of zones.
        columns: Lower-case per-zone column names, in file order.
    """

    net_name: str
    species: int | None
    mass_msun: float | None
    n_shells: int | None
    columns: tuple[str, ...]

    @property
    def solver_columns(self) -> tuple[str, ...]:
        """Structure-solver columns present (``lnd``, ``lnT``, ``v``, ...)."""
        return tuple(c for c in _SOLVER_MOD_COLUMNS if c in self.columns)

    @property
    def nvar(self) -> int | None:
        """Solver variables per zone: structure columns plus species."""
        if self.species is None:
            return None
        return len(self.solver_columns) + self.species


def _fnum(tok: str) -> float:
    return float(tok.replace("D", "E").replace("d", "e"))


def parse_mod_header(text: str) -> ModHeader:
    """Parse the header of a ``.mod`` file.

    Args:
        text: File contents (only the lines before the first zone are read).

    Returns:
        Parsed :class:`ModHeader`.
    """
    vals: dict[str, str] = {}
    columns: tuple[str, ...] = ()
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("!") or "-- model for" in s:
            continue
        toks = s.split()
        if toks[0] == "lnd":
            columns = tuple(t.lower() for t in toks)
            break
        vals[toks[0].lower()] = toks[1] if len(toks) > 1 else ""
    net = vals.get("net_name", "").strip("'\"")
    sp = vals.get("species")
    m = vals.get("m/msun")
    nz = vals.get("n_shells")
    return ModHeader(
        net_name=net,
        species=int(sp) if sp else None,
        mass_msun=_fnum(m) if m else None,
        n_shells=int(nz) if nz else None,
        columns=columns,
    )


def parse_testhub(text: str) -> list[dict[str, str]]:
    """Parse the per-stage blocks of a MESA ``testhub.yml`` file.

    Args:
        text: File contents.

    Returns:
        One dict per ``- inlist:`` block with scalar fields as strings
        (list-valued fields such as ``extra_testhub_names`` are dropped).
    """
    blocks: list[dict[str, str]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("- inlist:"):
            blocks.append({"inlist": s.split(":", 1)[1].strip()})
        elif blocks and ":" in s and not s.startswith("-"):
            key, _, val = s.partition(":")
            if val.strip():
                blocks[-1][key.strip()] = val.strip()
    return blocks


def parse_history_columns(text: str) -> list[str]:
    """Return the column names of a MESA history file.

    Args:
        text: History file contents (header plus data).

    Returns:
        Column names from line 6 (MESA's column-name row).
    """
    lines = text.splitlines()
    return lines[5].split() if len(lines) > 5 else []


def history_column_values(text: str, column: str) -> list[str]:
    """Return one column of a MESA history file as raw tokens.

    Args:
        text: History file contents.
        column: Column name.

    Returns:
        Tokens of that column for every data row, or ``[]`` if absent.
    """
    cols = parse_history_columns(text)
    if column not in cols:
        return []
    idx = cols.index(column)
    out = []
    for line in text.splitlines()[6:]:
        toks = line.split()
        if len(toks) == len(cols):
            out.append(toks[idx])
    return out


_NUM = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][-+]?\d+)?"
_TERM3 = re.compile(rf"^\s*(?:{_NUM}\s+){{11}}(?P<lim>\D.*?)\s*$")
_TERM1 = re.compile(rf"^\s*\d+(?:\s+{_NUM}){{10,}}\s*$")


def dt_limit_tally(text: str) -> dict[str, int]:
    """Tally the ``dt_limit`` reasons in MESA terminal output.

    MESA prints a three-line summary every ``terminal_interval`` steps;
    the third line ends with the reason the time step was limited. The
    tally is therefore a sample at the terminal cadence.

    Args:
        text: Captured terminal output.

    Returns:
        Mapping from reason to count.
    """
    lines = text.splitlines()
    tally: dict[str, int] = {}
    for i in range(len(lines) - 2):
        if not _TERM1.match(lines[i]):
            continue
        m = _TERM3.match(lines[i + 2])
        if m:
            reason = " ".join(m.group("lim").split())
            tally[reason] = tally.get(reason, 0) + 1
    return dict(sorted(tally.items()))


def histogram(tokens: Sequence[str]) -> dict[str, int]:
    """Count integer-valued tokens, keyed by their decimal string.

    Args:
        tokens: Raw history tokens such as ``num_iters`` values.

    Returns:
        Mapping from value (as a string) to count, sorted numerically.
    """
    counts: dict[int, int] = {}
    for t in tokens:
        try:
            v = int(_fnum(t))
        except ValueError:
            continue
        counts[v] = counts.get(v, 0) + 1
    return {str(k): counts[k] for k in sorted(counts)}


# ---------------------------------------------------------------------------
# Waves (strata) and coverage
# ---------------------------------------------------------------------------

WAVES = {
    "W1": "low and intermediate mass",
    "W2": "massive, rotation, mass loss, accretion",
    "W3": "hydrodynamics and late stages",
    "W4": "RSP",
    "W5": "binary",
    "W6": "astero and seismology",
    "W7": "STELLA and remaining",
}


# Explicit controls that mark genuinely dynamical hydrodynamics: core
# collapse, artificial viscosity and shock-capturing boundary conditions,
# split/merge AMR, RTI, explosion energy injection, and convection cut off
# by flow speed.
_DYNAMICAL = re.compile(
    r"^termination:controls\.fe_core_infall_limit:|"
    r"^module:mix\.rti$|^module:mesh\.split_merge_amr$|"
    r"^energy_injection:|"
    r"^hydro_bc:controls\.(d_visc_factor|drag_coefficient|"
    r"use_compression_outer_bc|use_momentum_outer_bc|"
    r"use_fixed_vsurf_outer_bc|\w*k_const_mass|\w*k_below_const_q)|"
    r"^mixing:controls\.(max_v_for_convection|"
    r"max_abs_du_div_cs_for_convection):"
)


def dynamical_markers(features: Iterable[str]) -> list[str]:
    """Return the features that mark genuinely dynamical hydrodynamics.

    Args:
        features: Features of a case.

    Returns:
        Sorted matching features.
    """
    return sorted(f for f in features if _DYNAMICAL.search(f))


def assign_wave(suite: str, features: set[str], mass_msun: float | None) -> str:
    """Assign a case to a coverage wave of the v0.3.0 design (section 5.4).

    The rule is applied in order: binary suite (W5); RSP (W4); astero suite
    or GYRE/ADIPLS calls in the extras (W6); a ``&stella`` export namelist
    (W7); hydrodynamics and late stages (W3); mass of at least 8 solar
    masses, rotation, a hot wind or a mass change (W2); everything else
    (W1).

    W3 needs a hydrodynamic flag that the inlists of a reference-covered
    stage turn on (``*_flag_set``, never a column inherited in a loaded
    model): ``u_flag`` alone, or ``v_flag`` together with a dynamical
    marker (:func:`dynamical_markers`).

    Args:
        suite: Case suite.
        features: All features of the case.
        mass_msun: Initial or loaded-model mass in solar masses, if known.

    Returns:
        Wave label ``"W1"`` to ``"W7"``.
    """
    if suite == "binary":
        return "W5"
    if any(
        x in features
        for x in ("module:hydro.rsp_flag", "module:init.create_rsp_model")
    ):
        return "W4"
    if suite == "astero" or any(
        x in features for x in ("extras:calls_gyre", "extras:calls_adipls")
    ):
        return "W6"
    if "module:out.stella_export" in features:
        return "W7"
    if "module:hydro.u_flag_set" in features or (
        "module:hydro.v_flag_set" in features and dynamical_markers(features)
    ):
        return "W3"
    if (
        (mass_msun is not None and mass_msun >= 8.0)
        or "module:rot.rotation" in features
        or any(x.startswith("module:wind.hot_wind") for x in features)
        or "module:mass.mass_change" in features
    ):
        return "W2"
    return "W1"


@dataclass
class CoverageRow:
    """One feature row of the coverage matrix.

    Attributes:
        feature: Feature identifier.
        canaries: Canary case ids that exercise it.
        others: Non-canary case ids that exercise it.
    """

    feature: str
    canaries: list[str] = field(default_factory=list)
    others: list[str] = field(default_factory=list)

    @property
    def family(self) -> str:
        """Feature family (text before the first colon)."""
        return self.feature.split(":", 1)[0]


def coverage_matrix(
    case_features: Mapping[str, set[str]], canary_ids: Sequence[str]
) -> list[CoverageRow]:
    """Build the feature-by-case coverage matrix.

    Args:
        case_features: Feature sets keyed by case id (``suite/case``).
        canary_ids: Case ids that are canaries.

    Returns:
        Rows sorted by feature, each listing canary and other cases.
    """
    canary_set = set(canary_ids)
    rows: dict[str, CoverageRow] = {}
    for cid in sorted(case_features):
        for feat in case_features[cid]:
            row = rows.setdefault(feat, CoverageRow(feat))
            (row.canaries if cid in canary_set else row.others).append(cid)
    return [rows[k] for k in sorted(rows)]


def uncovered(rows: Iterable[CoverageRow]) -> list[CoverageRow]:
    """Return features no canary exercises, most widely used first.

    Args:
        rows: Coverage rows.

    Returns:
        Rows with no canary, sorted by descending case count then name.
    """
    gaps = [r for r in rows if not r.canaries]
    return sorted(gaps, key=lambda r: (-len(r.others), r.feature))
