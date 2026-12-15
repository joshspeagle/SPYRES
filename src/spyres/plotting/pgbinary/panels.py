# SPDX-License-Identifier: GPL-3.0-or-later
r"""Binary ``pgbinary`` 6-panel comparison and component HR builders (`#173`).

Ports donor/accretor HR and orbital/mass-transfer evolution panels strictly
from saved ``binary_history.data`` and component ``LOGS1``/``LOGS2``
``history.data`` files, with optional MESA ``26.4.1`` reference overplotting
and provenance subtitles.
"""

from __future__ import annotations

import pathlib
import textwrap
from typing import Any

import matplotlib.axes as mpl_axes
import matplotlib.figure as mpl_figure
import matplotlib.pyplot as plt
import numpy as np

from spyres.plotting import _plot_support, compare, style
from spyres.plotting.compare import _panels as _compare_panels
from spyres.plotting.pgbinary import _roche_orbit, orbit_summary
from spyres.testing.compare import history_compare, history_types
from spyres.testing.harness import runner_paths


def _plot_donor_accretor_hr(
    ax: mpl_axes.Axes,
    run_tbl: history_types.HistoryTable,
    ref_tbl: history_types.HistoryTable | None,
    *,
    star1_hist: pathlib.Path | None,
    star2_hist: pathlib.Path | None,
    mesa_s1_hist: pathlib.Path | None,
    mesa_s2_hist: pathlib.Path | None,
) -> None:
    """Render Donor/Accretor HR tracks (`pgbinary_star.f90:167-221`)."""
    drawn = False
    colors_pair = (style.OKABE_ITO["blue"], style.OKABE_ITO["vermilion"])
    pm_idx = (
        round(float(run_tbl.columns["point_mass_index"][-1]))
        if "point_mass_index" in run_tbl.columns
        else 0
    )
    notes: list[str] = []

    for s_idx, s_path, m_path, c_hex in (
        (1, star1_hist, mesa_s1_hist, colors_pair[0]),
        (2, star2_hist, mesa_s2_hist, colors_pair[1]),
    ):
        role = orbit_summary._role_tag(run_tbl, s_idx)
        if pm_idx == s_idx:
            m_col = f"star_{s_idx}_mass"
            m_val = (
                float(run_tbl.columns[m_col][-1])
                if m_col in run_tbl.columns
                else float("nan")
            )
            notes.append(f"Star {s_idx}: point mass ({m_val:.2f} $M_\\odot$)")
            continue
        if m_path is not None:
            mt = history_types.load_history_file(m_path)
            if "log_Teff" in mt.columns and "log_L" in mt.columns:
                drawn |= _compare_panels._plot_series(
                    ax,
                    mt.columns["log_Teff"],
                    mt.columns["log_L"],
                    label=f"Star {s_idx} MESA",
                    color=c_hex,
                    ls="--",
                    lw=1.1,
                    alpha=0.72,
                )
        if s_path is not None:
            st = history_types.load_history_file(s_path)
            if "log_Teff" in st.columns and "log_L" in st.columns:
                drawn |= _compare_panels._plot_series(
                    ax,
                    st.columns["log_Teff"],
                    st.columns["log_L"],
                    label=f"Star {s_idx} ({role})",
                    color=c_hex,
                    lw=1.6,
                )
                continue

        t_col, l_col = f"log_Teff_{s_idx}", f"log_L_{s_idx}"
        if (
            ref_tbl is not None
            and t_col in ref_tbl.columns
            and l_col in ref_tbl.columns
        ):
            drawn |= _compare_panels._plot_series(
                ax,
                ref_tbl.columns[t_col],
                ref_tbl.columns[l_col],
                label=f"Star {s_idx} MESA",
                color=c_hex,
                ls="--",
                lw=1.1,
                alpha=0.72,
            )
        if t_col in run_tbl.columns and l_col in run_tbl.columns:
            drawn |= _compare_panels._plot_series(
                ax,
                run_tbl.columns[t_col],
                run_tbl.columns[l_col],
                label=f"Star {s_idx} ({role})",
                color=c_hex,
                lw=1.6,
            )

    if drawn:
        if not ax.xaxis_inverted():
            ax.invert_xaxis()
        if notes:
            ax.text(
                0.04,
                0.06,
                "\n".join(notes),
                transform=ax.transAxes,
                fontsize=7.2,
                va="bottom",
            )
        ax.legend(loc="best", frameon=False, fontsize=6.8)
    else:
        msg = (
            "\n".join(notes)
            if notes
            else "Component LOGS1/LOGS2 HR histories\nnot supplied for this run"
        )
        ax.text(
            0.5,
            0.5,
            msg,
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=8.0,
        )
    ax.set_xlabel(r"$\log_{10}(T_{\mathrm{eff}} / \mathrm{K})$")
    ax.set_ylabel(r"$\log_{10}(L / L_\odot)$")
    ax.set_title("Donor & Accretor HR Tracks")


def _plot_paired_hist(
    ax: mpl_axes.Axes,
    run_x: np.ndarray,
    run_tbl: history_types.HistoryTable,
    ref_x: np.ndarray | None,
    ref_tbl: history_types.HistoryTable | None,
    col: str,
    *,
    label: str,
    color: str,
    offset: float = 0.0,
) -> None:
    if ref_tbl is not None and ref_x is not None and col in ref_tbl.columns:
        _compare_panels._plot_series(
            ax,
            ref_x,
            ref_tbl.columns[col] + offset,
            label=f"{label} MESA",
            color=color,
            ls="--",
            lw=1.1,
            alpha=0.74,
        )
    if col in run_tbl.columns:
        _compare_panels._plot_series(
            ax,
            run_x,
            run_tbl.columns[col] + offset,
            label=label,
            color=color,
            lw=1.55,
        )


def plot_pgbinary_panels(
    binary_history: pathlib.Path | str | None = None,
    *,
    case: str | None = None,
    spyres_dir: pathlib.Path | str | None = None,
    mesa_binary_history: pathlib.Path | str | None = None,
    star1_history: pathlib.Path | str | None = None,
    star2_history: pathlib.Path | str | None = None,
    mesa_star1_history: pathlib.Path | str | None = None,
    mesa_star2_history: pathlib.Path | str | None = None,
    manifest_path: pathlib.Path | str | None = None,
    orbit_model_number: int | None = None,
    numerics_mode: str = "",
    termination_code: str = "",
    controls_ignored: bool = False,
    n_controls_ignored: int = 0,
    max_steps: int | None = None,
    save_path: pathlib.Path | str | None = None,
) -> tuple[mpl_figure.Figure, np.ndarray]:
    r"""Plot the 6-panel ``pgbinary`` diagnostic and MESA ``26.4.1`` figure.

    Combines 2D ``Orbit`` Roche geometry, Donor + Accretor HR tracks, Roche-lobe
    filling factor $R / R_{\mathrm{RL}}$, ``lg_mtransfer_rate``, orbital period
    and separation, and component masses / residuals strictly from stored
    outputs.

    Args:
        binary_history: Direct path to ``binary_history.data``.
        case: Optional manifest ``binary`` case name for resolving stored
            MESA ``26.4.1`` reference history and tolerances.
        spyres_dir: Optional run directory containing ``binary_history.data``
            and optional ``LOGS1/``, ``LOGS2/`` component histories.
        mesa_binary_history: Optional reference MESA ``binary_history.data``.
        star1_history: Optional path to Star 1 ``history.data``.
        star2_history: Optional path to Star 2 ``history.data``.
        mesa_star1_history: Optional reference Star 1 ``history.data``.
        mesa_star2_history: Optional reference Star 2 ``history.data``.
        manifest_path: Optional override path to ``case_manifest.toml``.
        orbit_model_number: Optional ``model_number`` for the `(0, 0)` orbit
            snapshot (defaults to terminal model).
        numerics_mode: Optional arithmetic mode label for provenance banner.
        termination_code: Optional termination code for provenance banner.
        controls_ignored: Whether unsupported controls were bypassed.
        n_controls_ignored: Count of bypassed controls.
        max_steps: Optional step cap used during a smoke trace.
        save_path: Optional output image path (`300 dpi`).

    Returns:
        Tuple ``(fig, axes)`` with ``axes`` of shape ``(3, 2)``.
    """
    spec = (
        compare.resolve_case_entry(
            case, suite="binary", manifest_path=manifest_path
        )
        if case is not None
        else None
    )
    base_dir = pathlib.Path(spyres_dir) if spyres_dir is not None else None
    if binary_history is not None:
        run_path = pathlib.Path(binary_history)
        base_dir = base_dir or run_path.parent
    elif base_dir is not None:
        located = runner_paths.locate_written_history("binary", base_dir, True)
        if located is None:
            raise FileNotFoundError(
                f"no binary_history.data found under {base_dir}"
            )
        run_path = located
    else:
        raise FileNotFoundError(
            "provide binary_history or spyres_dir for plot_pgbinary_panels"
        )

    ref_path: pathlib.Path | None = None
    if mesa_binary_history is not None:
        ref_path = pathlib.Path(mesa_binary_history)
    elif spec is not None and spec.reference_path:
        from spyres.testing.harness import _reference_paths

        m_root = (
            pathlib.Path(manifest_path).parent
            if manifest_path is not None
            else None
        )
        ref_path = _reference_paths.resolve_reference_history_path(
            spec.reference_path, root_dir=m_root
        )

    run_tbl, run_hdr = _plot_support.load_history_with_header(run_path)
    ref_tbl: history_types.HistoryTable | None = None
    ref_hdr: dict[str, Any] = {}
    if ref_path is not None:
        ref_tbl, ref_hdr = _plot_support.load_history_with_header(ref_path)

    style.use_mesa_plot_style()
    fig, axes = plt.subplots(
        3,
        2,
        figsize=style.figsize("double", 1.16),
        constrained_layout=True,
    )
    try:
        orbit_summary.plot_pgbinary_orbit(
            run_path,
            model_number=orbit_model_number,
            mesa_binary_history=ref_path,
            ax=axes[0, 0],
        )
    except _roche_orbit.MissingOrbitColumnsError as exc:
        # The other five panels still carry information, so the orbit cell
        # states why it is empty instead of drawing an assumed orbit.
        axes[0, 0].clear()
        axes[0, 0].set_axis_off()
        axes[0, 0].text(
            0.5,
            0.5,
            "Orbit not drawn:\n" + textwrap.fill(str(exc), 44),
            ha="center",
            va="center",
            fontsize=6.5,
            transform=axes[0, 0].transAxes,
        )
    ref_base = ref_path.parent if ref_path is not None else None
    _plot_donor_accretor_hr(
        axes[0, 1],
        run_tbl,
        ref_tbl,
        star1_hist=orbit_summary._discover_component_history(
            star1_history, base_dir, 1
        ),
        star2_hist=orbit_summary._discover_component_history(
            star2_history, base_dir, 2
        ),
        mesa_s1_hist=orbit_summary._discover_component_history(
            mesa_star1_history, ref_base, 1
        ),
        mesa_s2_hist=orbit_summary._discover_component_history(
            mesa_star2_history, ref_base, 2
        ),
    )

    x_col = (
        spec.independent_var
        if spec is not None and spec.independent_var in run_tbl.columns
        else ("age" if "age" in run_tbl.columns else "model_number")
    )
    run_raw_x = run_tbl.columns.get(
        x_col, np.arange(1, run_tbl.num_rows + 1, dtype=np.float64)
    )
    ref_raw_x = (
        ref_tbl.columns.get(
            x_col, np.arange(1, ref_tbl.num_rows + 1, dtype=np.float64)
        )
        if ref_tbl is not None
        else None
    )
    max_x = style.max_finite_abs(run_raw_x)
    if ref_raw_x is not None:
        max_x = max(max_x, style.max_finite_abs(ref_raw_x))
    x_scale, x_label = style.age_scale_and_label(x_col, max_x)
    run_x = run_raw_x * x_scale
    ref_x = ref_raw_x * x_scale if ref_raw_x is not None else None

    # (1, 0) Roche-Lobe Filling Factor R / R_RL = 1 + rl_relative_overflow
    ax = axes[1, 0]
    ax.axhline(
        1.0, color=style.OKABE_ITO["grey"], ls=":", lw=0.9, label="RLOF=1"
    )
    for s_idx, c_hex in (
        (1, style.OKABE_ITO["blue"]),
        (2, style.OKABE_ITO["orange"]),
    ):
        _plot_paired_hist(
            ax,
            run_x,
            run_tbl,
            ref_x,
            ref_tbl,
            f"rl_relative_overflow_{s_idx}",
            label=f"$R_{s_idx}/R_{{\\mathrm{{RL}},{s_idx}}}$",
            color=c_hex,
            offset=1.0,
        )
    ax.set_xlabel(x_label)
    ax.set_ylabel(r"Filling Factor [$R_i / R_{\mathrm{RL},i}$]")
    ax.set_title("Roche-Lobe Filling Factor")
    ax.legend(loc="best", frameon=False, fontsize=6.8, ncol=2)

    # (1, 1) Mass-Transfer Rate lg_mtransfer_rate
    ax = axes[1, 1]
    active_vals: list[np.ndarray] = []
    for col, tag, c_hex in (
        (
            "lg_mtransfer_rate",
            r"$\dot{M}_{\mathrm{RLOF}}$",
            style.OKABE_ITO["vermilion"],
        ),
        ("lg_mstar_dot_1", r"$\dot{M}_1$", style.OKABE_ITO["blue"]),
        ("lg_mstar_dot_2", r"$\dot{M}_2$", style.OKABE_ITO["bluish_green"]),
        ("lg_mdot_edd", r"$\dot{M}_{\mathrm{Edd}}$", style.OKABE_ITO["grey"]),
    ):
        _plot_paired_hist(
            ax, run_x, run_tbl, ref_x, ref_tbl, col, label=tag, color=c_hex
        )
        for tbl_i in (ref_tbl, run_tbl):
            if tbl_i is not None and col in tbl_i.columns:
                yv = tbl_i.columns[col]
                act = yv[style.finite_mask(yv) & (yv > -90.0)]
                if act.size > 0:
                    active_vals.append(act)
    if active_vals:
        cat_act = np.concatenate(active_vals)
        y_lo, y_hi = float(np.min(cat_act)) - 0.8, float(np.max(cat_act)) + 0.8
        ax.set_ylim(min(y_lo, y_hi - 1.5), max(y_hi, y_lo + 1.5))
    ax.set_xlabel(x_label)
    ax.set_ylabel(r"$\log_{10}(|\dot{M}| / M_\odot\,\mathrm{yr}^{-1})$")
    ax.set_title("Mass-Transfer & Component Rates")
    ax.legend(loc="best", frameon=False, fontsize=6.6, ncol=2)

    # (2, 0) Orbital Period & Binary Separation
    ax = axes[2, 0]
    p_col = "period_days" if "period_days" in run_tbl.columns else "period_hr"
    _plot_paired_hist(
        ax,
        run_x,
        run_tbl,
        ref_x,
        ref_tbl,
        p_col,
        label="$P$",
        color=style.OKABE_ITO["blue"],
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel(
        r"Period [$\mathrm{d}$]"
        if p_col == "period_days"
        else r"Period [$\mathrm{hr}$]"
    )
    ax.set_title("Orbital Period & Separation")
    ax_sep = ax.twinx()
    _plot_paired_hist(
        ax_sep,
        run_x,
        run_tbl,
        ref_x,
        ref_tbl,
        "binary_separation",
        label="$a$",
        color=style.OKABE_ITO["bluish_green"],
    )
    ax_sep.set_ylabel(r"Separation [$R_\odot$]")
    style.merge_twinx_legend(ax, ax_sep, loc="best", fontsize=6.6, ncol=2)

    # (2, 1) Residuals when comparing a manifest case, else Component Masses
    comp: history_types.HistoryComparison | None = None
    if spec is not None and ref_tbl is not None:
        if (
            spec.independent_var in ref_tbl.columns
            and spec.independent_var in run_tbl.columns
        ):
            try:
                comp = history_compare.compare_histories(ref_tbl, run_tbl, spec)
            except (ValueError, KeyError):
                comp = None
        _compare_panels._plot_residual_panel(
            axes[2, 1], ref_tbl, run_tbl, spec, comp
        )
    else:
        ax_m = axes[2, 1]
        for col, tag, c_hex in (
            ("star_1_mass", "$M_1$", style.OKABE_ITO["blue"]),
            ("star_2_mass", "$M_2$", style.OKABE_ITO["bluish_green"]),
        ):
            _plot_paired_hist(
                ax_m,
                run_x,
                run_tbl,
                ref_x,
                ref_tbl,
                col,
                label=tag,
                color=c_hex,
            )
        ax_m.set_xlabel(x_label)
        ax_m.set_ylabel(r"Component Mass [$M_\odot$]")
        ax_m.set_title("Component Masses")
        ax_m.legend(loc="best", frameon=False, fontsize=7.0, ncol=2)

    if spec is not None and ref_tbl is not None:
        suptitle = style.format_provenance_title(
            spec,
            ref_tbl,
            run_tbl,
            comp,
            termination_code=termination_code,
            numerics_mode=numerics_mode,
            controls_ignored=controls_ignored,
            n_controls_ignored=n_controls_ignored,
            max_steps=max_steps,
        )
    elif ref_tbl is not None:
        ref_ver = ref_tbl.mesa_version_number or str(
            ref_hdr.get("version_number", "MESA ref")
        ).strip('"')
        ref_sdk = str(ref_hdr.get("MESA_SDK_version", "")).strip('"')
        sdk_note = f", SDK {ref_sdk}" if ref_sdk else ""
        suptitle = (
            f"pgbinary Comparison: {run_path.name}\n"
            f"Ref: MESA {ref_ver}{sdk_note} ({ref_tbl.num_rows} rows) | "
            f"Candidate: {run_tbl.num_rows} rows"
        )
    else:
        ver = str(run_hdr.get("version_number", "SPYRES")).strip('"')
        suptitle = (
            f"pgbinary Summary: {run_path.name} "
            f"({ver}, {run_tbl.num_rows} rows)"
        )
    fig.suptitle(suptitle, fontsize=9.0)
    style.save_figure(fig, save_path)
    return fig, axes
