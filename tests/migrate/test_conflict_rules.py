# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit, corpus, and 106-case MESA tests for Class 2 & Class 3 rules."""

from __future__ import annotations

import re
import subprocess
import sys
import textwrap
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from spyres import cli as root_cli
from spyres.migrate import conflict_rules, resolver
from spyres.testing.harness import gap_markers

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO_ROOT / "tests" / "fixtures" / "settings_conflict_corpus"
_UPSTREAM_SITE_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:f90|defaults|md)):(\d+)")
_SYNTH_EXTRAS_REL = "src/run_star_extras.f90"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")
    return path


def _resolve_text(
    tmp_path: Path,
    inlist_text: str,
    *,
    filename: str = "inlist",
    extra_files: dict[str, str] | None = None,
) -> resolver.ResolutionResult:
    if extra_files:
        for rel, body in extra_files.items():
            _write(tmp_path / rel, body)
    p = _write(tmp_path / filename, inlist_text)
    return resolver.resolve_inlist(p, base_dir=tmp_path)


def test_declarative_conflict_rules_table_and_upstream_refs() -> None:
    """Validate declarative TOML schema and cited MESA 26.4.1 file:lines."""
    tbl = conflict_rules.load_conflict_rules()
    assert tbl.defaults[("kap", "use_type2_opacities")] is True
    assert tbl.defaults[("controls", "accrete_same_as_surface")] is True
    assert len(tbl.inert_gate_predicates) >= 40
    assert len(tbl.inert_mode_rules) >= 6
    assert len(tbl.inert_ignored_rules) >= 5
    assert len(tbl.blend_ordering_rules) >= 18

    raw_refs: list[str] = []
    for entry in tbl.inert_key_overrides.values():
        raw_refs.append(str(entry.get("upstream_ref", "")))
    for group in (
        tbl.inert_gate_predicates,
        tbl.inert_mode_rules,
        tbl.inert_ignored_rules,
        tbl.blend_ordering_rules,
    ):
        for entry in group:
            raw_refs.append(str(entry.get("upstream_ref", "")))
    for val in tbl.incon_refs.values():
        if isinstance(val, str):
            raw_refs.append(val)

    for ref in raw_refs:
        assert ref and _UPSTREAM_SITE_RE.search(ref), f"Missing ref: {ref!r}"

    pred_by_kind = {
        str(entry.get("kind", "")): str(entry.get("upstream_ref", ""))
        for entry in tbl.inert_gate_predicates
    }
    assert pred_by_kind["op_mono_or_diffusion"] == (
        "star/private/kap_support.f90:153"
    )
    assert pred_by_kind["relaxation_phase"] == "star/private/relax.f90:3991"
    pred_by_prefix = {
        str(entry.get("prefix", "")): str(entry.get("upstream_ref", ""))
        for entry in tbl.inert_gate_predicates
    }
    assert pred_by_prefix["change_u_flag or change_initial_u_flag"] == (
        "star/job/run_star_support.f90:2058-2059"
    )
    assert pred_by_prefix["change_v_flag or change_initial_v_flag"] == (
        "star/job/run_star_support.f90:2056-2057"
    )

    # When $MESA_DIR is configured, verify every cited file:line exists on disk.
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    if mesa_dir is None:
        return

    for ref in raw_refs:
        for rel_file, line_str in _UPSTREAM_SITE_RE.findall(ref):
            if rel_file.startswith("docs/"):
                fpath = REPO_ROOT / rel_file
            else:
                fpath = mesa_dir / rel_file
            assert fpath.is_file(), f"Missing cited source {fpath}"
            n_lines = len(
                fpath.read_text(encoding="utf-8", errors="replace").splitlines()
            )
            assert 1 <= int(line_str) <= n_lines, (
                f"Line {line_str} out of range (1..{n_lines}) in {rel_file}"
            )


def test_conflict_rules_pure_python_without_rust() -> None:
    """Verify conflict evaluation runs with spyres._rust blocked."""
    cpath = str(CORPUS_DIR / "cfg_incon_001_initial_z_vs_zbase")
    code = (
        "import sys; sys.modules['spyres._rust'] = None; "
        "from pathlib import Path; "
        "from spyres.migrate import resolve_case; "
        f"res = resolve_case(Path({cpath!r})); "
        "assert any(w.rule == 'CFG-INCON-001' for w in res.warnings)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


def test_cfg_inert_001_all_gate_families(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CFG-INERT-001 positive triggers and clean gates."""
    monkeypatch.delenv("MESA_DIR", raising=False)

    # 1. Parent bool off + kap.Zbase without Type2/kapCN/wind -> inert.
    res = _resolve_text(
        tmp_path / "case1",
        """
        &kap
          use_Type2_opacities = .false.
          kap_CO_prefix = 'a09_co'
          Zbase = 0.02d0
        /
        &controls
          do_element_diffusion = .false.
          diffusion_dt_limit = 3.15d7
          use_PC = .false.
        /
        &eos
          use_PC = .false.
          logRho1_PC_limit = 3.0d0
        /
        """,
    )
    wids = {w.warning_id for w in res.warnings if w.rule == "CFG-INERT-001"}
    assert "CFG-INERT-001:kap.kap_CO_prefix" in wids
    assert "CFG-INERT-001:kap.Zbase" in wids
    assert "CFG-INERT-001:controls.diffusion_dt_limit" in wids
    assert "CFG-INERT-001:eos.logRho1_PC_limit" in wids
    # Self-gated toggle eos.use_PC = .false. must NOT warn as inert.
    assert "CFG-INERT-001:eos.use_PC" not in wids

    # 2. Wind activates kap.Zbase even when use_Type2_opacities = .false.
    res_wind = _resolve_text(
        tmp_path / "case2",
        """
        &kap
          use_Type2_opacities = .false.
          Zbase = 0.02d0
        /
        &controls
          hot_wind_scheme = 'Vink'
          Vink_scaling_factor = 1.0d0
        /
        """,
    )
    assert not [w for w in res_wind.warnings if w.rule == "CFG-INERT-001"]

    # 3. Runtime flags: rotation_flag via .mod bitmask (bit 4 -> 16) vs off.
    mod_rot = (
        "                  16 -- model for mesa/star\n"
        "              M/Msun      1.0D0\n"
        "           initial_z      2.0D-2\n\n"
        "                 lnd  lnT  lnR  L  dq  h1\n"
        "    1  0.0  0.0  0.0  0.0  1.0  0.7\n"
    )
    res_rot_on = _resolve_text(
        tmp_path / "case3",
        """
        &star_job
          load_saved_model = .true.
          load_model_filename = 'rot.mod'
        /
        &controls
          am_D_mix_factor = 0.033d0
        /
        """,
        extra_files={"rot.mod": mod_rot},
    )
    assert not any(w.rule == "CFG-INERT-001" for w in res_rot_on.warnings)

    res_rot_off = _resolve_text(
        tmp_path / "case4",
        """
        &star_job
          create_pre_main_sequence_model = .true.
        /
        &controls
          am_D_mix_factor = 0.033d0
          overshoot_scheme(1) = 'exponential'
          overshoot_f(1) = 0.015d0
          overshoot_f(2) = 0.020d0
          predictive_mix(1) = .false.
          predictive_superad_thresh(1) = 0.01d0
          read_extra_controls_inlist(1) = .false.
          extra_controls_inlist_name(1) = 'unused_extra'
        /
        """,
    )
    off_ids = {
        w.warning_id for w in res_rot_off.warnings if w.rule == "CFG-INERT-001"
    }
    assert "CFG-INERT-001:controls.am_D_mix_factor" in off_ids
    assert "CFG-INERT-001:controls.overshoot_f(1)" not in off_ids
    assert "CFG-INERT-001:controls.overshoot_f(2)" in off_ids
    assert "CFG-INERT-001:controls.predictive_superad_thresh(1)" in off_ids
    assert "CFG-INERT-001:controls.extra_controls_inlist_name(1)" in off_ids


def test_cfg_inert_002_003_004_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CFG-INERT-002 (shadowed), 003 (ignored), and 004 (inventory)."""
    monkeypatch.delenv("MESA_DIR", raising=False)

    # CFG-INERT-002: shadowed accretion, PC T/Gamma, and Skye blend limits.
    res2 = _resolve_text(
        tmp_path / "inert2",
        """
        &eos
          use_PC = .true.
          PC_use_Gamma_limit_instead_of_T = .true.
          logT1_PC_limit = 7.5d0
          use_Skye = .true.
          use_simple_Skye_blends = .false.
          logRho_min_for_any_Skye = 2.1d0
        /
        &controls
          accrete_same_as_surface = .false.
          accrete_given_mass_fractions = .true.
          accretion_h1 = 0.7d0
        /
        """,
    )
    ids2 = {w.warning_id for w in res2.warnings if w.rule == "CFG-INERT-002"}
    assert "CFG-INERT-002:eos.logT1_PC_limit" in ids2
    assert "CFG-INERT-002:eos.logRho_min_for_any_Skye" in ids2
    assert "CFG-INERT-002:controls.accretion_h1" in ids2

    # CFG-INERT-003: ignored zams_filename, new_omega, change_m1, accrete.
    res3 = _resolve_text(
        tmp_path / "inert3",
        """
        &star_job
          create_pre_main_sequence_model = .true.
          change_rotation_flag = .true.
          new_rotation_flag = .true.
          new_omega = 1.0d-4
          set_surface_rotation_v = .true.
          new_surface_rotation_v = 25.0d0
        /
        &controls
          zams_filename = 'custom_zams.data'
          mass_change = -1.0d-8
          accretion_h1 = 0.7d0
        /
        &binary_job
          evolve_both_stars = .true.
          change_m1 = .true.
        /
        """,
    )
    ids3 = {w.warning_id for w in res3.warnings if w.rule == "CFG-INERT-003"}
    assert "CFG-INERT-003:controls.zams_filename" in ids3
    assert "CFG-INERT-003:star_job.new_omega" in ids3
    assert "CFG-INERT-003:controls.accretion_h1" in ids3
    assert "CFG-INERT-003:binary_job.change_m1" in ids3

    # CFG-INERT-004: pgstar_flag=.true. vs .false., unused/unimplemented keys.
    res4 = _resolve_text(
        tmp_path / "inert4",
        """
        &star_job
          pgstar_flag = .true.
        /
        &controls
          use_other_mesh_functions = .false.
        /
        &pgstar
          Grid1_win_flag = .true.
        /
        """,
    )
    ids4 = {w.warning_id for w in res4.warnings if w.rule == "CFG-INERT-004"}
    assert "CFG-INERT-004:star_job.pgstar_flag" in ids4
    assert "CFG-INERT-004:pgstar.Grid1_win_flag" in ids4


def test_cfg_incon_001_to_005_positive_and_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CFG-INCON-001..005 trigger on conflicts and pass clean inputs."""
    monkeypatch.delenv("MESA_DIR", raising=False)

    # CFG-INCON-001: metal-free net + initial_z > 0, zfracs vs kap_file_prefix.
    res_net = _resolve_text(
        tmp_path / "incon1",
        """
        &star_job
          create_pre_main_sequence_model = .true.
          set_uniform_initial_composition = .true.
          initial_zfracs = 3
          change_net = .true.
          new_net_name = 'no_metals.net'
        /
        &kap
          kap_file_prefix = 'a09'
          Zbase = 0.02d0
        /
        &controls
          initial_z = 0.02d0
        /
        """,
        extra_files={
            "no_metals.net": "add_isos(h1, he3, he4)\n",
        },
    )
    ids_i1 = {
        w.warning_id for w in res_net.warnings if w.rule == "CFG-INCON-001"
    }
    assert "CFG-INCON-001:star_job.initial_zfracs+kap.kap_file_prefix" in ids_i1
    assert "CFG-INCON-001:star_job.new_net_name+kap.Zbase" in ids_i1

    # CFG-INCON-002: relax_mass clears M/Msun conflict; mutual build errors.
    mod_2m = (
        "                  0 -- model for mesa/star\n"
        "              M/Msun      2.0D0\n"
        "           initial_z      2.0D-2\n"
        "           initial_y      2.8D-1\n\n"
        "                 lnd  lnT  lnR  L  dq  h1  he4\n"
        "    1  0.0  0.0  0.0  0.0  1.0  0.7  0.28\n"
    )
    res_relax = _resolve_text(
        tmp_path / "incon2_clean",
        """
        &star_job
          load_saved_model = .true.
          load_model_filename = 'm2.mod'
          relax_mass = .true.
          new_mass = 1.5d0
        /
        &kap
          Zbase = 0.02d0
        /
        &controls
          initial_mass = 1.0d0
        /
        """,
        extra_files={"m2.mod": mod_2m},
    )
    assert not any(w.rule == "CFG-INCON-002" for w in res_relax.warnings)

    res_dual = _resolve_text(
        tmp_path / "incon2_dual",
        """
        &star_job
          load_saved_model = .true.
          load_model_filename = 'm2.mod'
          create_pre_main_sequence_model = .true.
        /
        """,
        extra_files={"m2.mod": mod_2m},
    )
    expected_dual = (
        "CFG-INCON-002:"
        "star_job.load_saved_model+star_job.create_pre_main_sequence_model"
    )
    assert any(w.warning_id == expected_dual for w in res_dual.warnings)

    # CFG-INCON-003: rotation action without rotation_flag.
    res_rot = _resolve_text(
        tmp_path / "incon3_noflag",
        """
        &star_job
          create_pre_main_sequence_model = .true.
          set_omega = .true.
          new_omega = 1.0d-4
        /
        """,
    )
    assert any(
        w.warning_id
        == "CFG-INCON-003:star_job.set_omega+star_job.change_rotation_flag"
        for w in res_rot.warnings
    )

    # CFG-INCON-004: Y+Z>1, he3>Y, and diffusion missing he4.
    res_comp = _resolve_text(
        tmp_path / "incon4",
        """
        &star_job
          create_pre_main_sequence_model = .true.
          change_net = .true.
          new_net_name = 'h_only.net'
        /
        &controls
          initial_y = 0.85d0
          initial_z = 0.25d0
          initial_he3 = 0.90d0
          do_element_diffusion = .true.
        /
        """,
        extra_files={"h_only.net": "add_isos(h1)\n"},
    )
    ids_i4 = {
        w.warning_id for w in res_comp.warnings if w.rule == "CFG-INCON-004"
    }
    assert "CFG-INCON-004:controls.initial_y+controls.initial_z" in ids_i4
    assert "CFG-INCON-004:controls.initial_he3+controls.initial_y" in ids_i4
    assert (
        "CFG-INCON-004:controls.do_element_diffusion+star_job.new_net_name"
        in ids_i4
    )

    # CFG-INCON-005: EOS/kap blend ordering and binary duplicate save file.
    res_blend = _resolve_text(
        tmp_path / "incon5_eos",
        """
        &eos
          use_PC = .true.
          PC_use_Gamma_limit_instead_of_T = .false.
          logRho2_PC_limit = 3.5d0
          logRho1_PC_limit = 2.5d0
          logT1_PC_limit = 7.9d0
          logT2_PC_limit = 7.6d0
          use_Skye = .true.
          use_simple_Skye_blends = .true.
          logRho_min_for_any_Skye = 2.8d0
          logRho_min_for_all_Skye = 2.2d0
          use_CMS = .true.
          logT_min_for_any_CMS = 4.0d0
          logT_min_for_all_CMS = 3.5d0
        /
        &kap
          use_Type2_opacities = .true.
          kap_Type2_full_off_X = 0.80d0
          kap_blend_logT_lower_bdy = 4.0d0
          kap_blend_logT_upper_bdy = 3.7d0
        /
        """,
    )
    ids_i5 = {
        w.warning_id for w in res_blend.warnings if w.rule == "CFG-INCON-005"
    }
    assert "CFG-INCON-005:eos.logRho2_PC_limit+eos.logRho1_PC_limit" in ids_i5
    assert "CFG-INCON-005:eos.logT1_PC_limit+eos.logT2_PC_limit" in ids_i5
    assert (
        "CFG-INCON-005:eos.logRho_min_for_any_Skye+eos.logRho_min_for_all_Skye"
        in ids_i5
    )
    assert (
        "CFG-INCON-005:eos.logT_min_for_any_CMS+eos.logT_min_for_all_CMS"
        in ids_i5
    )
    assert "CFG-INCON-005:kap.kap_Type2_full_off_X" in ids_i5
    assert (
        "CFG-INCON-005:kap.kap_blend_logT_lower_bdy+"
        "kap.kap_blend_logT_upper_bdy" in ids_i5
    )

    # Binary duplicate save_model_filename across both active stars.
    bin_dir = tmp_path / "incon5_bin_save"
    _write(
        bin_dir / "inlist",
        """
        &binary_job
          inlist_names(1) = 'inlist1'
          inlist_names(2) = 'inlist2'
          evolve_both_stars = .true.
        /
        """,
    )
    for fn in ("inlist1", "inlist2"):
        _write(
            bin_dir / fn,
            """
            &star_job
              create_pre_main_sequence_model = .true.
              save_model_when_terminate = .true.
              save_model_filename = 'same_out.mod'
            /
            """,
        )
    res_bin = resolver.resolve_case(bin_dir)
    assert any(
        w.warning_id
        == "CFG-INCON-005:binary.inlist1.star_job.save_model_filename+"
        "inlist2.star_job.save_model_filename"
        for w in res_bin.warnings
    )


def test_policy_wildcards_case_insensitivity_and_notes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify wildcard rejection, case-insensitive acks, and notes."""
    inl = _write(
        tmp_path / "inlist",
        """
        &kap
          use_Type2_opacities = .false.
          kap_CO_prefix = 'a09_co'
          Zbase = 0.02d0
        /
        """,
    )

    for bad_ack in ("*", "CFG-*", "CFG-INERT-001"):
        with pytest.raises(conflict_rules.AcknowledgementValidationError):
            conflict_rules.validate_acknowledgements([bad_ack])
        assert (
            root_cli.main(
                [
                    "map",
                    "resolve",
                    str(inl),
                    "--strict-config",
                    "--acknowledge",
                    bad_ack,
                ]
            )
            == 1
        )
        capsys.readouterr()

    # Case-insensitive subject acknowledgement clears strict check cleanly.
    assert (
        root_cli.main(
            [
                "map",
                "resolve",
                str(inl),
                "--strict-config",
                "--acknowledge",
                "CFG-INERT-001:kap.kap_co_prefix",
                "--acknowledge",
                "CFG-INERT-001:kap.zbase",
                "--quiet",
            ]
        )
        == 0
    )

    # Note-severity warning must not fail evaluate_policy or strict CLI check.
    note_warn = resolver.ConflictWarning(
        warning_id="CFG-RTW-003:controls.max_timestep@evolve_hi_t_limit",
        rule="CFG-RTW-003",
        subject="controls.max_timestep@evolve_hi_t_limit",
        warning_class="runtime_write",
        severity="note",
        stage_id="stage_1",
        message="internal write note",
    )
    emitted, acked, stale, pwarns = conflict_rules.evaluate_policy([note_warn])
    assert len(emitted) == 1
    assert emitted[0]["severity"] == "note"
    assert not acked
    assert not stale
    assert not pwarns


def test_conflict_rules_defaults_match_mesa_defaults() -> None:
    """Validate [defaults.*] against MESA .defaults via resolver reader."""
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    if mesa_dir is None:
        return

    raw = tomllib.loads(
        conflict_rules.DEFAULT_CONFLICT_RULES_PATH.read_text(encoding="utf-8")
    )
    defaults_tbl = raw["defaults"]
    bundle = resolver.load_mesa_defaults_bundle(mesa_dir)
    flat: dict[tuple[str, str], Any] = {}
    for nl, chunks in bundle.items():
        for _label, assigns in chunks:
            for a in assigns:
                if a.subscript is None and not a.is_slice:
                    flat[(nl.lower(), a.key.lower())] = a.value

    mismatches: list[tuple[str, str, Any, Any]] = []
    missing: list[tuple[str, str]] = []
    for nl, entries in sorted(defaults_tbl.items()):
        for key, toml_val in sorted(entries.items()):
            pair = (nl.lower(), key.lower())
            if pair not in flat:
                missing.append((nl, key))
                continue
            bval = flat[pair]
            if isinstance(toml_val, bool) and isinstance(bval, bool):
                ok = toml_val == bval
            elif (
                isinstance(toml_val, (int, float))
                and not isinstance(toml_val, bool)
                and isinstance(bval, (int, float))
                and not isinstance(bval, bool)
            ):
                ok = float(toml_val) == float(bval)
            elif isinstance(toml_val, str) and isinstance(bval, str):
                ok = toml_val == bval
            else:
                ok = False
            if not ok:
                mismatches.append((nl, key, toml_val, bval))

    assert not missing, f"Missing defaults in MESA bundle: {missing}"
    assert not mismatches, f"TOML defaults drift vs MESA: {mismatches}"

    # Verify runtime derivation overrides stale TOML table when mesa_dir given.
    stale_tbl = conflict_rules.ConflictRuleTable(
        defaults={
            **conflict_rules.load_conflict_rules().defaults,
            ("star_job", "new_mass"): 999.0,
        },
        inert_key_overrides={},
        inert_gate_predicates=(),
        inert_mode_rules=(),
        inert_ignored_rules=(),
        blend_ordering_rules=(),
        incon_refs={},
    )
    derived = conflict_rules._apply_mesa_defaults(stale_tbl, mesa_dir)
    assert float(derived.defaults[("star_job", "new_mass")]) == -1.0


def test_kap_type2_rules_error_without_use_type2_flag(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All four kap_Type2 checks fail unconditionally with error/exit 1."""
    monkeypatch.delenv("MESA_DIR", raising=False)
    cases = [
        (
            "off_x_hi",
            "kap_Type2_full_off_X = 0.75d0",
            "CFG-INCON-005:kap.kap_Type2_full_off_X",
        ),
        (
            "on_x_hi",
            "kap_Type2_full_on_X = 0.75d0",
            "CFG-INCON-005:kap.kap_Type2_full_on_X",
        ),
        (
            "x_inverted",
            "kap_Type2_full_off_X = 0.1d0\n  kap_Type2_full_on_X = 0.2d0",
            "CFG-INCON-005:kap.kap_Type2_full_off_X+kap.kap_Type2_full_on_X",
        ),
        (
            "dz_inverted",
            "kap_Type2_full_off_dZ = 0.05d0\n  kap_Type2_full_on_dZ = 0.01d0",
            "CFG-INCON-005:kap.kap_Type2_full_off_dZ+kap.kap_Type2_full_on_dZ",
        ),
    ]
    for name, body, expected_wid in cases:
        inl = _write(
            tmp_path / name / "inlist",
            f"""
            &kap
              use_Type2_opacities = .false.
              {body}
            /
            """,
        )
        res = resolver.resolve_inlist(inl, base_dir=tmp_path / name)
        matched = [w for w in res.warnings if w.warning_id == expected_wid]
        assert matched, f"{name}: missing {expected_wid} in {res.warnings}"
        assert matched[0].severity == "error"
        rc = root_cli.main(["map", "resolve", str(inl), "--quiet"])
        assert rc == 1, f"{name}: expected exit 1, got {rc}"
        capsys.readouterr()


def test_relax_use_gold_tolerances_triggers_and_extras_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify relaxation_phase triggers, relax.f90:3991 ref, and notes."""
    monkeypatch.delenv("MESA_DIR", raising=False)

    # No inlist trigger and no extras call -> warn citing relax.f90:3991.
    res_warn = _resolve_text(
        tmp_path / "plain",
        """
        &controls
          relax_use_gold_tolerances = .false.
        /
        """,
    )
    w_plain = [
        w
        for w in res_warn.warnings
        if w.warning_id == "CFG-INERT-001:controls.relax_use_gold_tolerances"
    ]
    assert len(w_plain) == 1
    assert w_plain[0].severity == "warn"
    assert w_plain[0].details["upstream_ref"] == "star/private/relax.f90:3991"

    # Commented-out star_relax_* call must NOT demote warn to note.
    res_cmt = _resolve_text(
        tmp_path / "commented",
        """
        &controls
          relax_use_gold_tolerances = .false.
        /
        """,
        extra_files={
            "src/run_star_extras.f90": (
                "subroutine extras_start_step(id, ierr)\n"
                "  ! call star_relax_to_star_cut("
                "id, 1, .false., .true., .true., ierr)\n"
                "end subroutine\n"
            ),
        },
    )
    w_cmt = [
        w
        for w in res_cmt.warnings
        if w.warning_id == "CFG-INERT-001:controls.relax_use_gold_tolerances"
    ]
    assert len(w_cmt) == 1
    assert w_cmt[0].severity == "warn"

    # Active star_relax_* call demotes finding to note with call metadata.
    res_note = _resolve_text(
        tmp_path / "extras_call",
        """
        &controls
          relax_use_gold_tolerances = .false.
        /
        """,
        extra_files={
            "src/run_star_extras.f90": (
                "subroutine extras_start_step(id, ierr)\n"
                "  call star_relax_uniform_omega(id, 1, 0.2d0, 10, 1d0, ierr)\n"
                "end subroutine\n"
            ),
        },
    )
    w_note = [
        w
        for w in res_note.warnings
        if w.warning_id == "CFG-INERT-001:controls.relax_use_gold_tolerances"
    ]
    assert len(w_note) == 1
    assert w_note[0].severity == "note"
    assert w_note[0].details["upstream_ref"] == "star/private/relax.f90:3991"
    assert w_note[0].details["extras_relax_calls"] == [
        f"{_SYNTH_EXTRAS_REL}:2:star_relax_uniform_omega"
    ]

    # Newly added relaxation triggers keep relax_use_gold_tolerances active.
    for idx, sj_line in enumerate(
        (
            "relax_omega = .true.",
            "relax_initial_omega_div_omega_crit = .true.",
            "relax_surface_rotation_v = .true.",
            "near_zams_relax_omega = .true.",
            "relax_initial_to_xaccrete = .true.",
            "relax_opacity_factor = .true.",
            "relax_Tsurf_factor = .true.",
            "relax_mass_change = .true.",
            "relax_M_center = .true.",
            "relax_initial_R_center = .true.",
            "relax_v_center = .true.",
            "relax_L_center = .true.",
            "relax_tau_factor_after_core_He_burn = 1.0d0",
            "create_merger_model = .true.",
            "remove_surface_by_relax_to_star_cut = .true.",
        )
    ):
        res_act = _resolve_text(
            tmp_path / f"active_{idx}",
            f"""
            &star_job
              {sj_line}
            /
            &controls
              relax_use_gold_tolerances = .false.
            /
            """,
        )
        assert not any(
            w.warning_id == "CFG-INERT-001:controls.relax_use_gold_tolerances"
            for w in res_act.warnings
        ), f"Expected active for {sj_line}"


def _canonical_corpus_subject(
    rule: str, subject: str, details: Mapping[str, Any]
) -> str:
    if rule == "CFG-STAGE-001":
        return subject.replace("+", "->")
    if (
        rule == "CFG-STAGE-002"
        and "actual_path" in details
        and "expected_path" in details
    ):
        s_from = details.get("stage_from", "")
        s_to = details.get("stage_to", "")
        if s_from and s_to:
            return f"{s_from}->{s_to}:star_job.load_model_filename"
    return subject


def _run_corpus_check(mesa_dir: Path | None) -> None:
    manifest = tomllib.loads((CORPUS_DIR / "manifest.toml").read_text())
    for item in manifest["cases"]:
        wcls = item["warning_class"]
        if wcls == "runtime_write":
            continue
        cdir = CORPUS_DIR / item["path"]
        exp = tomllib.loads((CORPUS_DIR / item["expected_file"]).read_text())

        res = resolver.resolve_case(cdir, mesa_dir=mesa_dir)
        rec = res.to_run_record_dict()

        argv = ["map", "resolve", str(cdir), "--json"]
        if mesa_dir is not None:
            argv.extend(["--mesa-dir", str(mesa_dir)])
        if exp["strict_config"]:
            argv.append("--strict-config")
        rc = root_cli.main(argv)
        assert rc == exp["expected_exit_code"], (
            f"{item['id']} ({mesa_dir=}): rc={rc}"
        )

        emitted = rec["warnings_emitted"]
        exp_warnings = [
            e
            for e in exp.get("expected_warnings", [])
            if not e["id"].startswith("CFG-RTW-")
        ]
        if item["id"] == "clean_strict_pass":
            assert emitted == []
            continue

        by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for w in emitted:
            canon = _canonical_corpus_subject(
                w["rule"], w["subject"], w["details"]
            )
            by_pair.setdefault((w["rule"], canon), []).append(w)

        exp_pairs = {(e["id"], e["subject"]) for e in exp_warnings}
        expected_mode_extras: set[tuple[str, str]] = set()
        if mesa_dir is None and item["id"] in (
            "cfg_stage_001_control_change_across_stages",
            "cfg_stage_002_stage_model_handoff_ambiguity",
        ):
            # Without .defaults, stage_2 omits initial_mass/initial_z that
            # match controls.defaults in stage_1.
            expected_mode_extras = {
                ("CFG-STAGE-001", "stage_1->stage_2:controls.initial_mass"),
                ("CFG-STAGE-001", "stage_1->stage_2:controls.initial_z"),
            }
        elif mesa_dir is not None and (
            item["id"] == "cfg_ovr_003_array_slice_override"
        ):
            # With .defaults, controls.defaults:2714 overshoot_f0(:) = 0.0 is
            # overridden by overshoot_f0(1) = 0.004d0.
            expected_mode_extras = {
                ("CFG-OVR-003", "controls.overshoot_f0(1)"),
            }

        act_pairs = set(by_pair.keys())
        assert act_pairs == (exp_pairs | expected_mode_extras), (
            f"{item['id']} ({mesa_dir=}): warning mismatch "
            f"exp={sorted(exp_pairs | expected_mode_extras)} "
            f"act={sorted(act_pairs)}"
        )

        for ew in exp_warnings:
            ew_id = ew["id"]
            ew_subj = ew["subject"]
            ew_sev = ew["severity"]
            ew_ref = ew["upstream_ref"]
            w0 = by_pair[(ew_id, ew_subj)][0]
            assert w0["severity"] == ew_sev
            det = w0["details"]
            assert det.get("upstream_ref") == ew_ref
            if ew_id == "CFG-INERT-001":
                assert det.get("gate_control") == ew["gate_control"]
                assert det.get("gate_value") == ew["gate_value"]
                assert det.get("effective_value") == ew["effective_value"]
            elif ew_id == "CFG-INERT-002":
                assert det.get("active_selector") == ew["active_selector"]
                assert (
                    det.get("active_selector_value")
                    == ew["active_selector_value"]
                )
            elif ew_id == "CFG-INERT-003":
                assert det.get("used_quantity") == ew["used_quantity"]
                assert det.get("effective_value") == ew["effective_value"]
            elif ew_id == "CFG-INERT-004":
                assert det.get("inventory_status") == ew["inventory_status"]
                assert det.get("effective_value") == ew["effective_value"]
            elif ew_id in (
                "CFG-INCON-001",
                "CFG-INCON-002",
                "CFG-INCON-003",
                "CFG-INCON-004",
                "CFG-INCON-005",
            ):
                assert det.get("effective_value") == ew["effective_value"]

        if (
            mesa_dir is None
            and item["id"] == "cfg_ovr_003_array_slice_override"
        ):
            assert len(emitted) == 1


def test_settings_conflict_corpus_offline(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Execute Classes 1-4 + clean/policy corpus without $MESA_DIR."""
    monkeypatch.delenv("MESA_DIR", raising=False)
    _run_corpus_check(None)
    capsys.readouterr()


def test_settings_conflict_corpus_with_mesa(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Execute Classes 1-4 + clean/policy corpus against MESA 26.4.1."""
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    if mesa_dir is None:
        return
    _run_corpus_check(mesa_dir)
    capsys.readouterr()


def test_mesa_test_suite_106_cases_conflict_rules() -> None:
    """Run Class 2 & 3 rules across all 106 MESA 26.4.1 test-suite cases."""
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    if mesa_dir is None:
        return

    cases = list(resolver.iter_case_manifest_dirs(REPO_ROOT, mesa_dir))
    assert len(cases) == 106

    incon1_cases: set[str] = set()
    inert_count = 0
    incon_count = 0
    ppisn_gold_note = False
    for suite, case_name, cdir in cases:
        res = resolver.resolve_case(cdir, mesa_dir=mesa_dir)
        assert not res.errors, f"{suite}/{case_name} errors: {res.errors}"
        for w in res.warnings:
            if w.warning_class == "inert":
                inert_count += 1
                assert w.severity in ("warn", "note")
                assert w.details.get("upstream_ref")
                if (
                    suite == "star"
                    and case_name == "ppisn"
                    and w.warning_id
                    == "CFG-INERT-001:controls.relax_use_gold_tolerances"
                ):
                    assert w.severity == "note"
                    calls = w.details.get("extras_relax_calls", [])
                    assert any(
                        "star_relax_uniform_omega" in str(c) for c in calls
                    )
                    ppisn_gold_note = True
                if w.rule == "CFG-INERT-001":
                    assert "gate_control" in w.details
                    assert "gate_value" in w.details
                elif w.rule == "CFG-INERT-002":
                    assert "active_selector" in w.details
                elif w.rule == "CFG-INERT-003":
                    assert "used_quantity" in w.details
                elif w.rule == "CFG-INERT-004":
                    assert "inventory_status" in w.details
            elif w.warning_class == "inconsistent":
                incon_count += 1
                assert w.severity == "warn"
                assert w.details.get("upstream_ref")
                assert w.rule in ("CFG-INCON-001", "CFG-INCON-002")
                if w.rule == "CFG-INCON-001":
                    incon1_cases.add(f"{suite}/{case_name}")

    assert inert_count > 0
    assert incon_count > 0
    assert ppisn_gold_note
    assert incon1_cases == {"star/high_mass", "star/wd_aic"}
