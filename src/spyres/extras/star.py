# SPDX-License-Identifier: GPL-3.0-or-later
"""Public ``StarExtras`` base class for single-star Python hooks (``#2003``).

Each method corresponds to one user-facing MESA ``26.4.1`` ``star`` hook row
in ``benchmarks/migration_map/hooks.toml`` (78 methods covering 84 rows; 7
internal binary-to-star bridge rows are intentionally excluded).

Aligned with the frozen ``StarExtras`` Rust trait (``#1833``, ``c197de63c``)
and ``spyres-config/1`` intake (``#1827``, ``ca227656d``). Runtime wiring in
``spyres run`` follows in ``#1828``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from spyres.extras.types import (
    AdjustMdotResult,
    AfterEvolveResult,
    ControlUpdates,
    FieldReadable,
    HistoryColumn,
    PhotoRecords,
    ProfileColumn,
    RateFactorResult,
    RspBuildResult,
    RspLinearResult,
    StarDirective,
    TimestepLimitResult,
)


class StarExtras:
    """Base class for user-defined Python single-star extras callbacks.

    Subclass ``StarExtras`` and override only the hooks you need. Unoverridden
    hooks behave as stock no-ops (matching MESA's
    ``standard_run_star_extras.inc``). Read state via ``model.get(name)`` on
    the read-only :class:`~spyres.extras.types.FieldReadable` view; return
    explicit update dictionaries for control or parameter writes so every
    mutation stays recorded.
    """

    def extras_controls(self, model: FieldReadable) -> ControlUpdates:
        """Apply control setup after inlist loading, before startup relaxations.

        Args:
            model: Read-only star field view (``s%`` fields via ``get(name)``).

        Returns:
            Optional mapping of control updates, or ``None`` for no changes.
        """
        del model
        return None

    def extras_startup(
        self, model: FieldReadable, restart: bool
    ) -> ControlUpdates:
        """Run once at stage start after model or photo loading.

        Args:
            model: Read-only star field view.
            restart: ``True`` when starting from a restart photo.

        Returns:
            Optional mapping of startup updates, or ``None`` for no changes.
        """
        del model, restart
        return None

    def set_rate_factors(
        self, model: FieldReadable, net_info: object
    ) -> RateFactorResult:
        """Return nuclear reaction rate multipliers when setting the network.

        Args:
            model: Read-only star field view.
            net_info: Read-only network metadata object.

        Returns:
            Dimensionless multiplier mapping by reaction handle or 1D sequence
            of length ``num_reactions``, or ``None`` for stock unit factors.
        """
        del model, net_info
        return None

    def extras_start_step(self, model: FieldReadable) -> StarDirective:
        """Run at the beginning of each evolutionary step attempt.

        Args:
            model: Read-only star field view.

        Returns:
            Directive (``"keep_going"``, ``"redo"``, ``"retry"``,
            ``"terminate"``, mapping/tuple with reason), or ``None`` to keep
            going.
        """
        del model
        return None

    def extras_check_model(self, model: FieldReadable) -> StarDirective:
        """Inspect a trial converged model before accepting the step.

        Args:
            model: Read-only star field view.

        Returns:
            Step directive, or ``None`` to keep going.
        """
        del model
        return None

    def extras_finish_step(self, model: FieldReadable) -> StarDirective:
        """Inspect an accepted step after history/profile state updates.

        Args:
            model: Read-only star field view.

        Returns:
            Step directive, or ``None`` to keep going.
        """
        del model
        return None

    def extras_after_evolve(self, model: FieldReadable) -> AfterEvolveResult:
        """Run once after the stage evolution loop terminates.

        Single-star runners ignore the return value; :class:`AsteroExtras`
        search runners accept optional termination directives.

        Args:
            model: Read-only star field view.

        Returns:
            Optional termination directive for astero search tracks, or
            ``None``.
        """
        del model
        return None

    def finish_relax_step(self, model: FieldReadable) -> StarDirective:
        """Inspect each step of a ``star_job`` relaxation phase.

        Args:
            model: Read-only star field view.

        Returns:
            Step directive, or ``None`` to keep going.
        """
        del model
        return None

    def finished_relax(self, model: FieldReadable) -> None:
        """Run once after a ``star_job`` relaxation phase finishes.

        Args:
            model: Read-only star field view.
        """
        del model

    def extra_history_columns(
        self, model: FieldReadable
    ) -> list[HistoryColumn]:
        """Return custom scalar history columns for the current step.

        Combines MESA ``how_many_extra_history_columns`` and
        ``data_for_extra_history_columns``.

        Args:
            model: Read-only star field view.

        Returns:
            List of ``(column_name, value)`` pairs (units defined by user).
        """
        del model
        return []

    def extra_history_header_items(
        self, model: FieldReadable
    ) -> list[HistoryColumn] | None:
        """Return custom scalar header items for ``history.data``.

        Combines MESA ``how_many_extra_history_header_items`` and
        ``data_for_extra_history_header_items``.

        Args:
            model: Read-only star field view.

        Returns:
            List of ``(header_name, value)`` pairs, or ``None`` for none.
        """
        del model
        return None

    def extra_profile_columns(
        self, model: FieldReadable
    ) -> list[ProfileColumn] | None:
        """Return custom per-zone profile columns when writing a profile.

        Combines MESA ``how_many_extra_profile_columns`` and
        ``data_for_extra_profile_columns``.

        Args:
            model: Read-only star field view.

        Returns:
            List of ``(column_name, values)`` pairs with ``len(values) == nz``,
            or ``None`` for none.
        """
        del model
        return None

    def extra_profile_header_items(
        self, model: FieldReadable
    ) -> list[HistoryColumn] | None:
        """Return custom scalar header items for ``profileN.data``.

        Combines MESA ``how_many_extra_profile_header_items`` and
        ``data_for_extra_profile_header_items``.

        Args:
            model: Read-only star field view.

        Returns:
            List of ``(header_name, value)`` pairs, or ``None`` for none.
        """
        del model
        return None

    def other_new_generation(self, model: FieldReadable) -> None:
        """Run after advancing star generations at the start of a new step.

        Args:
            model: Read-only star field view.
        """
        del model

    def other_set_current_to_old(self, model: FieldReadable) -> None:
        """Copy any user-tracked custom state when saving current to old.

        Args:
            model: Read-only star field view.
        """
        del model

    def other_timestep_limit(
        self, model: FieldReadable, skip_hard_limit: bool, dt: float
    ) -> TimestepLimitResult:
        """Apply a custom upper limit to the next timestep.

        Args:
            model: Read-only star field view.
            skip_hard_limit: ``True`` if hard timestep limits are skipped.
            dt: Current candidate timestep [s].

        Returns:
            Proposed timestep limit [s], directive string/mapping/tuple, or
            ``None`` to keep going without altering ``dt``.
        """
        del model, skip_hard_limit, dt
        return None

    def other_wind(
        self,
        model: FieldReadable,
        l_surf: float,
        m_surf: float,
        r_surf: float,
        t_surf: float,
    ) -> float | None:
        """Return a custom stellar wind mass-loss rate.

        Args:
            model: Read-only star field view.
            l_surf: Surface luminosity [erg s^-1 or Lsun per caller contract].
            m_surf: Surface mass [g or Msun per caller contract].
            r_surf: Surface radius [cm or Rsun per caller contract].
            t_surf: Surface effective temperature [K].

        Returns:
            Mass-loss rate ``w`` [Msun yr^-1] (negative for mass loss), or
            ``None`` for stock ``null_other_wind``.
        """
        del model, l_surf, m_surf, r_surf, t_surf
        return None

    def other_adjust_mdot(
        self, model: FieldReadable, current_mdot: float
    ) -> AdjustMdotResult:
        """Adjust the active mass-change rate before mass addition/removal.

        Args:
            model: Read-only star field view.
            current_mdot: Proposed mass-change rate [g s^-1].

        Returns:
            Updated ``mdot`` [g s^-1], update dict, or ``None`` for no change.
        """
        del model, current_mdot
        return None

    def other_torque(self, model: FieldReadable) -> list[float] | None:
        """Return explicit specific angular-momentum torque per zone.

        Args:
            model: Read-only star field view.

        Returns:
            Zone-length list ``extra_jdot`` [cm^2 s^-2], or ``None`` for zero.
        """
        del model
        return None

    def other_torque_implicit(self, model: FieldReadable) -> None:
        """Apply implicit rotational torque contributions in-engine.

        Args:
            model: Read-only star field view.
        """
        del model

    def other_remove_surface(self, model: FieldReadable) -> int | None:
        """Return the number of outer zones to strip before a step.

        Args:
            model: Read-only star field view.

        Returns:
            Non-negative count of outer zones to remove.
        """
        del model
        return 0

    def other_pressure(self, model: FieldReadable) -> None:
        """Supply custom extra pressure contributions (pending Python bridge).

        Args:
            model: Read-only star field view.
        """
        del model

    def other_energy(self, model: FieldReadable) -> list[float] | None:
        """Return extra specific heating/cooling rate per zone.

        Args:
            model: Read-only star field view.

        Returns:
            Zone-length list ``extra_heat`` [erg g^-1 s^-1], or ``None``.
        """
        del model
        return None

    def other_build_initial_model(self, context: object) -> object | None:
        """Build a custom initial stellar model.

        Args:
            context: ``PyRspBuildContext`` carrying the model and inlist
                bundle (matching ``PyStarExtrasAdapter``).

        Returns:
            Built star model handle, or ``None`` to fall back to stock build.
        """
        del context
        return None

    def other_rsp_build_model(self, context: object) -> RspBuildResult:
        """Construct a custom RSP envelope or terminate pre-evolution.

        Args:
            context: RSP build context carrying model and inlist bundle.

        Returns:
            Outcome code/string/tuple, or ``None`` for stock build.
        """
        del context
        return None

    def other_rsp_linear_analysis(
        self,
        model: FieldReadable,
        gyre_input: object,
        case_dir: object,
        log_dir: object,
    ) -> RspLinearResult:
        """Run custom linear pulsation analysis for RSP initialization.

        Args:
            model: Read-only star field view.
            gyre_input: Linear-analysis input payload or filename.
            case_dir: Staged working directory path.
            log_dir: Optional output log directory path.

        Returns:
            Boolean handled flag, dict of results, or ``None``.
        """
        del model, gyre_input, case_dir, log_dir
        return None

    def other_photo_write(self, model: FieldReadable) -> PhotoRecords | None:
        """Serialize custom binary records into a restart photo.

        Args:
            model: Read-only star field view.

        Returns:
            List of opaque byte records to embed, or ``None`` for none.
        """
        del model
        return None

    def other_photo_read(
        self, model: FieldReadable, records: PhotoRecords
    ) -> ControlUpdates:
        """Restore custom state from embedded restart-photo byte records.

        Args:
            model: Read-only star field view.
            records: Byte records written by :meth:`other_photo_write`.

        Returns:
            Optional control/state update mapping, or ``None``.
        """
        del model, records
        return None

    def other_accreting_state(self, model: FieldReadable) -> object | None:
        """Override thermodynamic state of newly accreted material."""
        del model
        return None

    def other_adjust_mlt_gradt_fraction(
        self, model: FieldReadable
    ) -> object | None:
        """Adjust the MLT ``gradT_fraction`` blend weight per face."""
        del model
        return None

    def other_after_set_mixing_info(
        self, model: FieldReadable
    ) -> object | None:
        """Run after convective boundaries and mixing types are set."""
        del model
        return None

    def other_after_solver_setmatrix(
        self, model: FieldReadable
    ) -> object | None:
        """Inspect or modify solver state after Jacobian matrix assembly."""
        del model
        return None

    def other_after_struct_burn_mix(
        self, model: FieldReadable
    ) -> object | None:
        """Run immediately after ``do_struct_burn_mix`` finishes a call."""
        del model
        return None

    def other_alpha_mlt(self, model: FieldReadable) -> object | None:
        """Return custom per-zone mixing-length parameter ``alpha_MLT``."""
        del model
        return None

    def other_am_mixing(self, model: FieldReadable) -> object | None:
        """Supply custom angular-momentum diffusion coefficients (partial)."""
        del model
        return None

    def other_astero_freq_corr(
        self, model: FieldReadable, args: Mapping[str, object]
    ) -> Mapping[str, object]:
        """Override asteroseismic surface-effect frequency corrections.

        Args:
            model: Read-only star snapshot dictionary.
            args: Dict containing ``radial_only``, ``model_freqs``,
                ``model_inertias``, ``freq_target``, ``freq_sigma``,
                ``dnu_obs``, ``numax_obs``, ``nu_max_uhz``, and
                ``delta_nu_uhz`` (all frequencies in [uHz]).

        Returns:
            Mapping with ``corrected`` (sequence matching
            ``len(args["model_freqs"])``), ``a_div_r``, ``correction_r``,
            ``surf_coef1``, ``surf_coef2``, and ``delta_nu_uhz``.
        """
        del model, args
        raise NotImplementedError(
            "override other_astero_freq_corr to return corrected frequencies"
        )

    def other_before_struct_burn_mix(
        self, model: FieldReadable, dt: float
    ) -> object | None:
        """Run immediately before ``do_struct_burn_mix`` (``dt`` in [s])."""
        del model, dt
        return None

    def other_brunt(self, model: FieldReadable) -> object | None:
        """Override Brunt-Vaisala buoyancy frequency profile."""
        del model
        return None

    def other_brunt_smoothing(self, model: FieldReadable) -> object | None:
        """Override smoothing applied to the Brunt-Vaisala profile."""
        del model
        return None

    def other_cgrav(self, model: FieldReadable) -> object | None:
        """Return custom per-face gravitational constant [cm^3 g^-1 s^-2]."""
        del model
        return None

    def other_close_gaps(self, model: FieldReadable) -> object | None:
        """Override gap-closing logic between neighboring convective zones."""
        del model
        return None

    def other_compton_opacity(self, model: FieldReadable) -> object | None:
        """Override Compton electron-scattering opacity (partial, ``#2010``)."""
        del model
        return None

    def other_d_mix(self, model: FieldReadable) -> object | None:
        """Override chemical mixing diffusion ``D_mix`` [cm^2 s^-1]."""
        del model
        return None

    def other_diffusion(
        self, model: FieldReadable, dt: float
    ) -> Mapping[str, Sequence[float]] | None:
        """Replace element diffusion velocity calculation.

        Args:
            model: Read-only star snapshot dictionary.
            dt: Timestep [s].

        Returns:
            ``None`` to leave ``edv`` unchanged, or ``{"edv": values}`` with
            length ``nz * species`` [cm s^-1].
        """
        del model, dt
        return None

    def other_diffusion_coefficients(
        self,
        args: Mapping[str, object],
        state: Mapping[str, Sequence[float]],
    ) -> Mapping[str, Sequence[float]] | None:
        """Adjust Burgers element-diffusion collision coefficients.

        Args:
            args: Dict containing ``k``, ``nc``, ``m``, ``rho`` [g cm^-3],
                ``t`` [K], ``a``, ``x``, ``z``, ``c``, ``charge``, and ``na``
                [cm^-3].
            state: Dict holding current row-major ``(m, m)`` arrays ``d_diff``,
                ``k_diff``, ``z_diff``, ``z_diff1``, ``z_diff2``, and ``ath``.

        Returns:
            ``None`` to leave arrays unchanged, or a dict mapping any subset of
            those six keys to replacement finite float sequences of equal
            length.
        """
        del args, state
        return None

    def other_diffusion_factor(
        self, model: FieldReadable, current: Sequence[float]
    ) -> Sequence[float] | None:
        """Supply per-zone extra element-diffusion scaling factors.

        Args:
            model: Read-only star snapshot dictionary.
            current: Current ``extra_diffusion_factor`` buffer.

        Returns:
            ``None`` to leave ``current`` unchanged, or a finite float sequence
            of length ``len(current)``.
        """
        del model, current
        return None

    def other_edit_pulse_data(self, model: FieldReadable) -> object | None:
        """Modify exported pulsation model arrays (partial, ``#2010``)."""
        del model
        return None

    def other_elect_cond_opacity(self, model: FieldReadable) -> object | None:
        """Override electron conduction opacity (partial, ``#2010``)."""
        del model
        return None

    def other_energy_implicit(self, model: FieldReadable) -> object | None:
        """Supply implicit extra specific energy terms [erg g^-1 s^-1]."""
        del model
        return None

    def other_eos_component(self, model: FieldReadable) -> object | None:
        """Evaluate a custom EOS component (partial, ``#2010``)."""
        del model
        return None

    def other_eos_frac(self, model: FieldReadable) -> object | None:
        """Evaluate custom EOS blend weights (partial, ``#2010``)."""
        del model
        return None

    def other_eos_results(self, model: FieldReadable) -> object | None:
        """Post-process EOS output arrays (partial, ``#2010``)."""
        del model
        return None

    def other_eps_grav(
        self, model: FieldReadable, k: int, dt: float
    ) -> float | Mapping[str, object] | None:
        """Adjust gravitational energy generation rate [erg g^-1 s^-1].

        Args:
            model: Read-only star snapshot dictionary (includes
                ``eps_grav_ad_k`` for the current cell value).
            k: Zero-based zone index.
            dt: Timestep [s].

        Returns:
            ``None`` to keep the current value, a finite float to set
            ``eps_grav_ad[k]`` as a constant, or ``{"val": float}`` (with
            optional ``"d1"`` length-27 AD partial vector).
        """
        del model, k, dt
        return None

    def other_eval_fp_ft(self, model: FieldReadable) -> object | None:
        """Evaluate rotational distortion factors ``(f_P, f_T)`` (partial)."""
        del model
        return None

    def other_eval_i_rot(self, model: FieldReadable) -> object | None:
        """Evaluate specific moment of inertia ``i_rot`` (partial)."""
        del model
        return None

    def other_export_pulse_data(self, model: FieldReadable) -> object | None:
        """Export custom pulsation model file format (partial, ``#2010``)."""
        del model
        return None

    def other_get_pulse_data(self, model: FieldReadable) -> object | None:
        """Build custom pulsation model arrays (partial, ``#2010``)."""
        del model
        return None

    def other_gradr_factor(self, model: FieldReadable) -> object | None:
        """Return dimensionless multiplicative factor on ``gradr``."""
        del model
        return None

    def other_j_for_adjust_j_lost(self, model: FieldReadable) -> object | None:
        """Override specific angular momentum lost during mass loss."""
        del model
        return None

    def other_kap_get(self, call: object) -> object | None:
        """Evaluate custom Rosseland mean opacity [cm^2 g^-1]."""
        del call
        return None

    def other_kap_get_op_mono(
        self, call: Mapping[str, object]
    ) -> (
        tuple[float, float, float]
        | tuple[float, float, float, int]
        | Mapping[str, float | int]
    ):
        """Evaluate custom OP monochromatic opacity [cm^2 g^-1].

        Args:
            call: Dict containing ``zbar``, ``log10_rho``, ``log10_t``,
                ``use_op_mono_alt_get_kap``, ``nel``, ``izzp``, ``fap``,
                ``fac``, and ``screening``.

        Returns:
            ``(kap, dlnkap_dlnrho, dlnkap_dlnt)``, a 4-tuple adding ``ierr``, or
            a dict with those keys (``ierr`` defaults to ``0``).
        """
        del call
        raise NotImplementedError(
            "override other_kap_get_op_mono to return monochromatic opacity"
        )

    def other_mesh_delta_coeff_factor(
        self, model: FieldReadable, current: Sequence[float] | None
    ) -> object | None:
        """Scale ``mesh_delta_coeff`` per cell (dimensionless factor)."""
        del model, current
        return None

    def other_mesh_functions(self, model: FieldReadable) -> object | None:
        """Return custom mesh refinement weight functions.

        Combines MESA ``how_many_other_mesh_fcns`` and ``other_mesh_fcn_data``.
        """
        del model
        return None

    def other_mlt_results(self, model: FieldReadable) -> object | None:
        """Post-process MLT/TDC convection output variables."""
        del model
        return None

    def other_momentum(self, model: FieldReadable) -> object | None:
        """Supply explicit extra momentum-equation term [cm s^-2]."""
        del model
        return None

    def other_momentum_implicit(self, model: FieldReadable) -> object | None:
        """Supply implicit extra momentum-equation term [cm s^-2]."""
        del model
        return None

    def other_net_derivs(
        self,
        args: Mapping[str, object],
        dydt: Sequence[Sequence[float]],
        eps_nuc_mev: Sequence[float],
    ) -> Mapping[str, object] | None:
        """Adjust molar network derivatives and energy generation terms.

        Args:
            args: Dict containing ``net_name``, ``num_isos``,
                ``num_reactions``, ``eta``, ``ye``, ``logtemp``, ``temp`` [K],
                ``den`` [g cm^-3], ``abar``, ``zbar``, ``rate_factors``,
                ``symbolic``, and ``just_dydt``.
            dydt: Current ``(num_isos, 3)`` molar rate-derivative rows.
            eps_nuc_mev: Current 3-element ``[val, d_dT, d_dRho]`` energy
                vector [MeV g^-1 s^-1].

        Returns:
            ``None`` to leave arrays unchanged, or a dict with optional keys
            ``"dydt"`` and ``"eps_nuc_mev"``.
        """
        del args, dydt, eps_nuc_mev
        return None

    def other_net_get(
        self, call: object
    ) -> tuple[float, float | None, float | None, float] | Mapping[str, object]:
        """Replace single-cell nuclear reaction network evaluation.

        Args:
            call: Frozen ``NetGetCall`` object exposing cell inputs and
                ``call.net_get()`` to populate the network work state and
                return ``(eps_nuc, d_eps_nuc_dt, d_eps_nuc_drho,
                eps_nuc_neu_total)`` [erg g^-1 s^-1].

        Returns:
            A 4-tuple ``(eps_nuc, d_eps_nuc_dt, d_eps_nuc_drho,
            eps_nuc_neu_total)`` or a dict with those keys plus optional
            ``"dydt"``. ``call.net_get()`` must be invoked before returning.
        """
        del call
        raise NotImplementedError(
            "override other_net_get to call call.net_get() and return outputs"
        )

    def other_neu(self, model: FieldReadable) -> object | None:
        """Override thermal neutrino energy-loss rate [erg g^-1 s^-1]."""
        del model
        return None

    def other_opacity_factor(self, model: FieldReadable) -> object | None:
        """Return dimensionless multiplicative factor on opacity ``kap``."""
        del model
        return None

    def other_overshooting_scheme(
        self, model: FieldReadable, i: int, j: int
    ) -> object | None:
        """Return custom convective overshoot diffusivity for boundary ``j``."""
        del model, i, j
        return None

    def other_radiative_opacity(self, model: FieldReadable) -> object | None:
        """Override radiative opacity evaluation (partial, ``#2010``)."""
        del model
        return None

    def other_rate_get(
        self, ir: int, name: str, temp: float, raw_rate: float
    ) -> float:
        """Override a single nuclear reaction rate at temperature ``temp`` [K].

        Args:
            ir: 1-based reaction index in the active network.
            name: Reaction handle name.
            temp: Temperature [K].
            raw_rate: Stock raw reaction rate.

        Returns:
            Replacement raw reaction rate.
        """
        del ir, name, temp
        return raw_rate

    def other_screening(
        self, info: object, z1: float, z2: float, a1: float, a2: float
    ) -> object | None:
        """Override nuclear plasma screening enhancement factor."""
        del info, z1, z2, a1, a2
        return None

    def other_solver_monitor(self, model: FieldReadable) -> object | None:
        """Observe Newton-Raphson solver iteration diagnostics."""
        del model
        return None

    def other_split_burn(self, model: FieldReadable) -> object | None:
        """Override operator-split nuclear burning step."""
        del model
        return None

    def other_surface_pt(
        self, model: FieldReadable, skip_partials: bool
    ) -> object | None:
        """Override surface ``(lnT, lnP)`` boundary values [K, dyn cm^-2]."""
        del model, skip_partials
        return None

    def set_op_mono_factors(self, state: object) -> object | None:
        """Return per-species OP monochromatic opacity scale factors."""
        del state
        return None
