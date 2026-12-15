# SPDX-License-Identifier: GPL-3.0-or-later
"""Subcommand execution handlers and CLI dispatch for ``spyres plot``."""

from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt

from spyres.plotting import compare, kippenhahn, live
from spyres.plotting.cli._parser import _build_plot_parser
from spyres.plotting.pgbinary import orbit_summary as pgbinary_orbit
from spyres.plotting.pgbinary import panels as pgbinary_panels
from spyres.plotting.pgstar import abundance_mixing as pgstar_abun
from spyres.plotting.pgstar import cmd as pgstar_cmd
from spyres.plotting.pgstar import dynamo_astero as pgstar_dyn
from spyres.plotting.pgstar import grid as pgstar_grid
from spyres.plotting.pgstar import nucleosyn as pgstar_nucleosyn
from spyres.plotting.pgstar import rti as pgstar_rti
from spyres.plotting.pgstar import summary as pgstar_summary
from spyres.plotting.pgstar import text as pgstar_text
from spyres.plotting.pgstar import tracks as pgstar_tracks
from spyres.plotting.pgstar import trho_power as pgstar_trho
from spyres.testing.compare import history_compare

if TYPE_CHECKING:
    from spyres.testing.harness import case_manifest


def _render_profile(
    profile_path: pathlib.Path | str,
    ref_profile_path: pathlib.Path | str | None,
    out_path: pathlib.Path | str,
    *,
    panel: str = "summary4",
    xaxis: str | None = None,
) -> None:
    if panel == "summary4":
        fig, _ = compare.plot_profile_panels(
            profile_path,
            ref_profile_path=ref_profile_path,
            save_path=out_path,
        )
    elif panel == "trho":
        trho_x = (
            xaxis if xaxis in ("logRho", "column_depth", "logxm") else "logRho"
        )
        fig, _ = pgstar_trho.plot_trho_profile(
            profile_path,
            ref_profile_path=ref_profile_path,
            xaxis=trho_x,  # type: ignore[arg-type]
            save_path=out_path,
        )
    elif panel == "power":
        fig, _ = pgstar_trho.plot_power_profile(
            profile_path,
            ref_profile_path=ref_profile_path,
            xaxis=xaxis or "mass",
            save_path=out_path,
        )
    elif panel == "abundance":
        fig, _ = pgstar_abun.plot_abundance_profile(
            profile_path,
            ref_profile_path=ref_profile_path,
            xaxis=xaxis or "mass",
            save_path=out_path,
        )
    elif panel == "mixing":
        fig, _ = pgstar_abun.plot_mixing_profile(
            profile_path,
            ref_profile_path=ref_profile_path,
            xaxis=xaxis or "mass",
            save_path=out_path,
        )
    elif panel == "dynamo":
        fig, _ = pgstar_dyn.plot_dynamo_profile(
            profile_path,
            ref_profile_path=ref_profile_path,
            xaxis=xaxis or "mass",
            save_path=out_path,
        )
    elif panel == "network":
        fig, _ = pgstar_nucleosyn.plot_network_chart(
            profile_path,
            save_path=out_path,
        )
    elif panel == "production":
        fig, _ = pgstar_nucleosyn.plot_production_profile(
            profile_path,
            ref_profile_path=ref_profile_path,
            save_path=out_path,
        )
    elif panel == "summary":
        fig, _ = pgstar_summary.plot_summary_profile(
            profile_path,
            ref_profile_path=ref_profile_path,
            xaxis=xaxis or "mass",
            save_path=out_path,
        )
    else:
        fig, _ = pgstar_summary.plot_summary_burn_profile(
            profile_path,
            ref_profile_path=ref_profile_path,
            xaxis=xaxis or "mass",
            save_path=out_path,
        )
    plt.close(fig)
    print(f"Wrote profile figure: {out_path}")


def _render_comparison(
    entry: (
        history_compare.TrackToleranceSpec | case_manifest.CaseManifestEntry
    ),
    ns: argparse.Namespace,
    out_path: pathlib.Path,
    *,
    flex_hist: pathlib.Path | str | None,
    flex_dir: pathlib.Path | str | None,
    term_code: str,
    eff_mode: str,
    ctrl_ignored: bool,
    n_ctrl_ignored: int = 0,
) -> None:
    fig, _ = compare.plot_case_comparison(
        entry.case,
        suite=entry.suite,
        spyres_history=flex_hist,
        spyres_dir=flex_dir,
        mesa_history=ns.mesa_history,
        manifest_path=ns.manifest,
        save_path=out_path,
        termination_code=term_code,
        numerics_mode=eff_mode,
        controls_ignored=ctrl_ignored,
        n_controls_ignored=n_ctrl_ignored,
        max_steps=ns.max_steps,
        case_entry=entry,
    )
    plt.close(fig)
    print(f"Wrote comparison figure: {out_path}")


def _handle_compare(ns: argparse.Namespace) -> int:
    entry: history_compare.TrackToleranceSpec | case_manifest.CaseManifestEntry
    if (
        ns.mesa_history is not None
        and (ns.spyres_history is not None or ns.spyres_dir is not None)
        and ns.manifest is None
    ):
        try:
            entry = compare.resolve_case_entry(ns.case, suite=ns.suite)
        except (FileNotFoundError, ValueError):
            entry = history_compare.TrackToleranceSpec(
                suite=ns.suite or "star",
                case=ns.case,
            )
    else:
        entry = compare.resolve_case_entry(
            ns.case, suite=ns.suite, manifest_path=ns.manifest
        )
    if ns.mesa_history is None and not entry.reference_path:
        print(
            f"error: {entry.suite}/{entry.case} has reference_status="
            f"{entry.reference_status!r} and no stored reference_path "
            "(pass --mesa-history to override)",
            file=sys.stderr,
        )
        return 2

    out_path = pathlib.Path(ns.out or f"{entry.case}_compare.png")
    if ns.spyres_history is None and ns.spyres_dir is None:
        from spyres.testing.harness import harness_runner, runner_paths

        eff_mode = runner_paths.resolve_effective_numerics_mode(
            ns.numerics_mode
        )
        case_dir = runner_paths.resolve_case_dir(
            entry.suite, entry.case, mesa_dir=ns.mesa_dir
        )
        with tempfile.TemporaryDirectory(prefix="spyres_plot_") as tmp_dir:
            outcome = harness_runner.run_case_with_diagnostic(
                entry.suite,
                case_dir,
                pathlib.Path(tmp_dir),
                max_steps=ns.max_steps,
                numerics_mode=eff_mode,
                allow_unsupported_controls=bool(ns.allow_unsupported_controls),
                timeout_sec=ns.timeout_sec,
                max_rss_gb=ns.max_rss_gb,
            )
            if outcome.history_path is None:
                print(
                    f"error: no history written for {entry.suite}/{entry.case} "
                    f"({outcome.error_message or outcome.status})",
                    file=sys.stderr,
                )
                return 1
            _render_comparison(
                entry,
                ns,
                out_path,
                flex_hist=outcome.history_path,
                flex_dir=None,
                term_code=outcome.termination_code,
                eff_mode=eff_mode,
                ctrl_ignored=outcome.controls_ignored,
                n_ctrl_ignored=outcome.n_controls_ignored,
            )
    else:
        _render_comparison(
            entry,
            ns,
            out_path,
            flex_hist=ns.spyres_history,
            flex_dir=ns.spyres_dir,
            term_code="",
            eff_mode="",
            ctrl_ignored=False,
        )

    if ns.profile is not None:
        _render_profile(
            ns.profile,
            ns.mesa_profile,
            pathlib.Path(ns.profile_out or f"{entry.case}_profile.png"),
        )
    return 0


def _handle_profile(ns: argparse.Namespace) -> int:
    _render_profile(
        ns.profile_path,
        ns.mesa_profile,
        ns.out,
        panel=ns.panel,
        xaxis=ns.xaxis,
    )
    return 0


def _handle_kipp(ns: argparse.Namespace) -> int:
    fig, _ = kippenhahn.plot_history_kippenhahn(
        history_path=ns.history,
        profile_paths=ns.profiles,
        xaxis=ns.xaxis,
        yaxis=ns.yaxis,
        show_luminosities=bool(ns.show_luminosities),
        save_path=ns.out,
    )
    plt.close(fig)
    print(f"Wrote Kippenhahn figure: {ns.out}")
    return 0


def _handle_binary(ns: argparse.Namespace) -> int:
    if ns.orbit_only:
        if ns.binary_history is None:
            print(
                "error: --orbit-only requires --binary-history", file=sys.stderr
            )
            return 2
        fig, _ = pgbinary_orbit.plot_pgbinary_orbit(
            ns.binary_history,
            model_number=ns.model_number,
            mesa_binary_history=ns.mesa_history,
            save_path=ns.out,
        )
    else:
        fig, _ = pgbinary_panels.plot_pgbinary_panels(
            binary_history=ns.binary_history,
            case=ns.case,
            spyres_dir=ns.spyres_dir,
            mesa_binary_history=ns.mesa_history,
            star1_history=ns.star1_history,
            star2_history=ns.star2_history,
            mesa_star1_history=ns.mesa_star1_history,
            mesa_star2_history=ns.mesa_star2_history,
            orbit_model_number=ns.model_number,
            save_path=ns.out,
        )
    plt.close(fig)
    print(f"Wrote binary figure: {ns.out}")
    return 0


def _handle_track(ns: argparse.Namespace) -> int:
    fig, _ = pgstar_tracks.plot_history_track(
        ns.history_path,
        ns.x,
        ns.y,
        preset=ns.preset,
        ref_history_path=ns.mesa_history,
        save_path=ns.out,
    )
    plt.close(fig)
    print(f"Wrote track figure: {ns.out}")
    return 0


def _handle_grid(ns: argparse.Namespace) -> int:
    panel_list = (
        [p.strip() for p in ns.panels.split(",") if p.strip()]
        if ns.panels is not None
        else None
    )
    fig, _ = pgstar_grid.plot_pgstar_grid(
        panels=panel_list,
        num_rows=ns.rows,
        num_cols=ns.cols,
        inlist_path=ns.inlist,
        grid_index=ns.grid_index,
        namelist_name=ns.namelist,
        history_path=ns.history,
        ref_history_path=ns.mesa_history,
        profile_path=ns.profile,
        ref_profile_path=ns.mesa_profile,
        profile_paths=ns.profiles,
        binary_history_path=ns.binary_history,
        ref_binary_history_path=ns.mesa_binary_history,
        star1_history_path=ns.star1_history,
        star2_history_path=ns.star2_history,
        star1_profile_path=ns.star1_profile,
        star2_profile_path=ns.star2_profile,
        title=ns.title,
        save_path=ns.out,
    )
    plt.close(fig)
    print(f"Wrote grid figure: {ns.out}")
    return 0


def _handle_rti(ns: argparse.Namespace) -> int:
    fig, _ = pgstar_rti.plot_rti_history(
        history_path=ns.history,
        profile_paths=ns.profiles,
        ref_history_path=ns.mesa_history,
        xaxis=ns.xaxis,
        age_units=ns.age_units,
        log_xaxis=bool(ns.log_xaxis),
        time_from_present=bool(ns.time_from_present),
        save_path=ns.out,
    )
    plt.close(fig)
    print(f"Wrote RTI figure: {ns.out}")
    return 0


def _handle_cmd(ns: argparse.Namespace) -> int:
    panels_arg: list[tuple[str, str | None]] | None = None
    if ns.y is not None:
        panels_arg = []
        for tok in str(ns.y).split(","):
            clean = tok.strip()
            if not clean:
                continue
            parts = [p.strip() for p in clean.split("-", 1)]
            panels_arg.append(
                (parts[0], parts[1] if len(parts) == 2 and parts[1] else None)
            )
    fig, _ = pgstar_cmd.plot_color_magnitude(
        ns.history_path,
        xaxis1=ns.x1,
        xaxis2=ns.x2,
        panels=panels_arg,
        ref_history_path=ns.mesa_history,
        inlist_path=ns.inlist,
        panel_index=ns.panel_index,
        save_path=ns.out,
    )
    plt.close(fig)
    print(f"Wrote Color-Magnitude figure: {ns.out}")
    return 0


def _handle_text_summary(ns: argparse.Namespace) -> int:
    layout = None
    eff_title = ns.title
    if ns.inlist is not None:
        spec = pgstar_text.parse_inlist_text_summary_spec(
            ns.inlist,
            summary_index=ns.summary_index,
            namelist_name="pgbinary" if ns.binary else None,
        )
        layout = spec.layout
        eff_title = eff_title or spec.title
    fig, _ = pgstar_text.plot_text_summary(
        ns.history_path,
        layout=layout,
        is_binary=bool(ns.binary),
        ref_history_path=ns.mesa_history,
        title=eff_title,
        save_path=ns.out,
    )
    plt.close(fig)
    print(f"Wrote Text_Summary figure: {ns.out}")
    return 0


def _handle_watch(ns: argparse.Namespace) -> int:
    panel_list = (
        None
        if ns.inlist is not None
        else [p.strip() for p in str(ns.panels).split(",") if p.strip()]
    )
    frames = live.watch_logs(
        ns.logs_dir,
        ns.out_dir,
        panels=panel_list,
        inlist_path=ns.inlist,
        grid_index=ns.grid_index,
        is_binary=bool(ns.binary),
        poll_interval_sec=float(ns.poll_interval),
        max_frames=ns.max_frames,
        max_wait_sec=ns.max_wait,
        file_prefix=ns.prefix,
        dpi=int(ns.dpi),
        title=ns.title,
    )
    print(f"Wrote {len(frames)} live frame(s) to: {ns.out_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Execute ``spyres plot`` CLI subcommands.

    Args:
        argv: Arguments following ``spyres plot`` (default ``sys.argv[1:]``).

    Returns:
        Exit status code (``0`` on success, non-zero on missing inputs/error).
    """
    cli_args = list(sys.argv[1:] if argv is None else argv)
    ns = _build_plot_parser().parse_args(cli_args)
    handlers = {
        "compare": _handle_compare,
        "profile": _handle_profile,
        "kipp": _handle_kipp,
        "binary": _handle_binary,
        "track": _handle_track,
        "grid": _handle_grid,
        "rti": _handle_rti,
        "cmd": _handle_cmd,
        "text-summary": _handle_text_summary,
        "watch": _handle_watch,
    }
    return handlers[str(ns.subcommand)](ns)
