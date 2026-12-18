# SPDX-License-Identifier: GPL-3.0-or-later
"""Python and JAX hybrid stellar structure model (`StarModel`).

Wraps `spyres._rust.RustStarModel` (Tier A/B Safe Rust engine) and exposes
both zero-copy NumPy arrays and pure `@jax.jit` staggered-grid, face-gradient,
Henyey residual, diffusive mixing, and stellar wind kernels.
"""

from __future__ import annotations

import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from spyres import _rust
from spyres.star import _arrays, jax_evolve, jax_kernels, jax_winds_mix

type _ArrF64 = npt.NDArray[np.float64]

JaxStarState = _arrays.JaxStarState
HenyeySystemResult = _arrays.HenyeySystemResult
HenyeySolverReport = _arrays.HenyeySolverReport
EvolveStepReport = _arrays.EvolveStepReport
HistoryRow = _arrays.HistoryRow


class StarModel(_arrays.StarModelArrays):
    """1D Lagrangian stellar structure and evolution model (`Star_Info`).

    Provides a unified Python/JAX interface backed by `RustStarModel`
    (`spyres-star`) for ZAMS interpolation, $n=1.5$ pre-MS polytrope
    construction, ASCII `.mod` and binary `.photo` I/O, parallelized zone/face
    microphysics evaluation, convective boundary overshooting, operator-split
    and coupled structure-burn-mix solves, and stellar winds.
    """

    def __init__(self, rust_model: _rust.RustStarModel) -> None:
        """Initialize a `StarModel` from a `RustStarModel` instance."""
        self._rust_model = rust_model

    def copy(self) -> StarModel:
        """Return an independent copy of the full model state.

        Unlike `set_primary_state`, the copy also carries the start-of-step,
        solver and mixing state (for example the TDC `mlt_vc` that a step
        starts from), so a step taken on each copy starts from the same state.
        """
        return type(self)(self._rust_model.copy())

    @classmethod
    def from_zams(
        cls,
        initial_mass: float = 1.0,
        initial_z: float = 0.02,
        initial_y: float = -1.0,
        eval_hydro: bool = True,
    ) -> StarModel:
        """Load a Zero-Age Main Sequence (ZAMS) model (`get_zams_model`)."""
        rm = _rust.RustStarModel.from_zams(
            float(initial_mass), float(initial_z), float(initial_y)
        )
        inst = cls(rm)
        if eval_hydro:
            inst._finish_load_model()
        return inst

    @classmethod
    def from_pre_ms(
        cls,
        initial_mass: float = 1.0,
        initial_z: float = 0.02,
        initial_y: float = -1.0,
        t_c: float = 3.0e5,
        d_log10_p: float = 0.0,
        eval_hydro: bool = True,
    ) -> StarModel:
        """Construct an $n = 1.5$ pre-main-sequence polytrope model."""
        rm = _rust.RustStarModel.from_pre_ms(
            float(initial_mass),
            float(initial_z),
            float(initial_y),
            float(t_c),
            float(d_log10_p),
        )
        inst = cls(rm)
        if eval_hydro:
            inst._finish_load_model(skip_net=True, skip_net_jacobian=True)
        return inst

    @classmethod
    def from_mod_str(
        cls,
        text: str,
        eval_hydro: bool = False,
        search_dir: str | pathlib.Path | None = None,
        zbase: float | None = None,
    ) -> StarModel:
        """Parse an upstream MESA ASCII `.mod` string into a `StarModel`.

        Args:
            text: Contents of the `.mod` file.
            eval_hydro: Run full `finish_load_model` (`restart=False`) after
                loading.
            search_dir: Directory searched first for the model's network
                file (for example a test case's own `.net`), before the
                built-in network bundle.
            zbase: Optional base metallicity overriding the `&kap` `-1.0`
                default when set.

        Returns:
            The loaded `StarModel`.
        """
        sdir = None if search_dir is None else str(search_dir)
        zb = None if zbase is None else float(zbase)
        return cls(
            _rust.RustStarModel.from_mod_str(text, sdir, bool(eval_hydro), zb)
        )

    @classmethod
    def from_mod_file(
        cls,
        path: str | pathlib.Path,
        eval_hydro: bool = False,
        zbase: float | None = None,
    ) -> StarModel:
        """Read an ASCII `.mod` file from disk into a `StarModel`.

        The model's network is looked up first in the file's own directory,
        then in the built-in network bundle.

        Args:
            path: Path to the `.mod` file.
            eval_hydro: Run full `finish_load_model` (`restart=False`) after
                loading.
            zbase: Optional base metallicity overriding the `&kap` `-1.0`
                default when set.

        Returns:
            The loaded `StarModel`.
        """
        path = pathlib.Path(path)
        text = path.read_text(encoding="utf-8")
        return cls.from_mod_str(
            text, eval_hydro=eval_hydro, search_dir=path.parent, zbase=zbase
        )

    @classmethod
    def from_photo_bytes(
        cls, data: bytes, eval_hydro: bool = False
    ) -> StarModel:
        """Restore a `StarModel` from binary `.photo` restart bytes.

        With `eval_hydro=False` (default), preserves the decoded snapshot
        flags and state verbatim for bit-exact continuation. With
        `eval_hydro=True`, applies MESA restart semantics
        (`doing_first_model_after_restart=True`,
        `finish_load_model(restart=True)`, and the `max_years_for_timestep`
        cap on `dt_next`).

        Args:
            data: Serialized `.photo` bytes.
            eval_hydro: Run full MESA restart `finish_load_model` after
                decoding (`restart=True`).

        Returns:
            The restored `StarModel`.
        """
        return cls(_rust.RustStarModel.from_photo_bytes(data, bool(eval_hydro)))

    def to_mod_str(self) -> str:
        """Serialize the model to an ASCII `.mod` string."""
        return self._rust_model.to_mod_str()

    def write_mod_file(self, path: str | pathlib.Path) -> None:
        """Write the model to an ASCII `.mod` file on disk."""
        pathlib.Path(path).write_text(self.to_mod_str(), encoding="utf-8")

    def to_photo_bytes(self) -> bytes:
        """Serialize the model to binary `.photo` checkpoint bytes."""
        return self._rust_model.to_photo_bytes()

    def eval_hydro_vars(
        self, skip_net: bool = False, skip_net_jacobian: bool = False
    ) -> None:
        """Evaluate zone and face microphysics (`set_hydro_vars`)."""
        self._rust_model.eval_hydro_vars(
            bool(skip_net), bool(skip_net_jacobian)
        )

    def set_phot_info(self) -> float:
        """Set and return `teff` (K) from the photosphere (`set_phot_info`).

        `eval_hydro_vars` does not set `teff`: upstream sets it in
        `set_phot_info` (`star/private/star_utils.f90:1094-1125`), called from
        `do_report` (`star/private/report.f90:327`).
        """
        return float(self._rust_model.set_phot_info())

    def _finish_load_model(
        self, skip_net: bool = False, skip_net_jacobian: bool = False
    ) -> None:
        """Evaluate a newly loaded model as `finish_load_model` does.

        Upstream ends every model load (ZAMS, pre-MS, saved model, photo) in
        `finish_load_model` (`star/private/init.f90:909, 1046`): `set_vars`,
        then `do_report` (`star/private/read_model.f90:161-198`), which sets
        `teff` in `set_phot_info` (`star/private/report.f90:327`).
        """
        self.eval_hydro_vars(
            skip_net=skip_net, skip_net_jacobian=skip_net_jacobian
        )
        self.set_phot_info()

    def set_primary_state(
        self,
        lnd: _ArrF64,
        ln_t: _ArrF64,
        ln_r: _ArrF64,
        lum: _ArrF64,
        dq: _ArrF64,
        xa: _ArrF64,
    ) -> None:
        """Replace primary state arrays and synchronize staggered geometry."""
        self._rust_model.set_primary_state(
            np.ascontiguousarray(lnd, dtype=np.float64),
            np.ascontiguousarray(ln_t, dtype=np.float64),
            np.ascontiguousarray(ln_r, dtype=np.float64),
            np.ascontiguousarray(lum, dtype=np.float64),
            np.ascontiguousarray(dq, dtype=np.float64),
            np.ascontiguousarray(xa, dtype=np.float64),
        )

    def save_start_values(self) -> None:
        """Snapshot current state arrays as start-of-step `*_start` values."""
        self._rust_model.save_start_values()

    def record_start_of_step_energy_integrals(self) -> None:
        """Record the start-of-step energy integrals for a standalone solve.

        The step driver records them after ``set_mdot``
        (``star/private/evolve.f90:427-453``); call this after
        :meth:`save_start_values` and before :meth:`eval_equations` or
        :meth:`solve_henyey` outside the step driver.
        """
        self._rust_model.record_start_of_step_energy_integrals()

    def save_old_values(self) -> None:
        """Snapshot current state arrays as previous-step `*_old` values."""
        self._rust_model.save_old_values()

    def set_evolve_controls(
        self,
        mesh_delta_coeff: float = 1.0,
        varcontrol_target: float = 1.0e-3,
    ) -> None:
        """Set `mesh_delta_coeff` and `varcontrol_target` on `controls`."""
        self._rust_model.set_evolve_controls(
            float(mesh_delta_coeff), float(varcontrol_target)
        )

    def eval_equations(self, include_chem: bool = False) -> HenyeySystemResult:
        """Evaluate 1D Henyey residuals and block-tridiagonal Jacobian."""
        return HenyeySystemResult(
            *self._rust_model.eval_equations(include_chem=bool(include_chem))
        )

    def solve_henyey(
        self, include_chem: bool = False, use_bcyclic: bool = True
    ) -> HenyeySolverReport:
        """Execute a damped Newton-Raphson Henyey step for the current `dt`."""
        return HenyeySolverReport(
            *self._rust_model.solve_henyey(
                include_chem=bool(include_chem),
                use_bcyclic=bool(use_bcyclic),
            )
        )

    def update_mixing(
        self,
        dt: float,
        overshoot_f: float = 0.0,
        overshoot_f0: float = 0.004,
        scheme: str = "exponential",
    ) -> int:
        """Clean mixing glitches, locate boundaries, and apply overshooting.

        Args:
            dt: Timestep in seconds (`s`).
            overshoot_f: Overshoot decay scale `f` in units of `H_P`.
            overshoot_f0: Anchor step distance `f_0` into CZ in units of `H_P`.
            scheme: `"exponential"` or `"step"`.

        Returns:
            Number of detected convective boundaries (`num_conv_boundaries`).
        """
        return int(
            self._rust_model.update_mixing(
                float(dt), float(overshoot_f), float(overshoot_f0), str(scheme)
            )
        )

    def eval_dxdt_mix(self) -> _ArrF64:
        """Evaluate mass-conserving species diffusion rate `(nz, species)`."""
        return self._rust_model.eval_dxdt_mix()

    def solve_diffusion(self, dt: float) -> None:
        """Solve implicit backward-Euler species diffusion over `dt` (`s`)."""
        self._rust_model.solve_diffusion(float(dt))

    def run_omega_mix(
        self,
        dt: float,
        omega: _ArrF64,
        nu_omega: _ArrF64,
    ) -> None:
        """Solve rotational angular momentum diffusion."""
        self._rust_model.run_omega_mix(
            float(dt),
            np.ascontiguousarray(omega, dtype=np.float64),
            np.ascontiguousarray(nu_omega, dtype=np.float64),
        )

    def step_struct_burn_mix(
        self,
        dt: float,
        op_split_burn: bool = False,
        use_bcyclic: bool = True,
        overshoot_f: float = 0.0,
        overshoot_f0: float = 0.004,
    ) -> HenyeySolverReport:
        """Execute a `do_struct_burn_mix` step (coupled or operator-split)."""
        return HenyeySolverReport(
            *self._rust_model.step_struct_burn_mix(
                float(dt),
                bool(op_split_burn),
                bool(use_bcyclic),
                float(overshoot_f),
                float(overshoot_f0),
            )
        )

    def apply_wind_and_adjust_mass(
        self,
        scheme: str = "Dutch",
        eta: float = 1.0,
        dt: float = 0.0,
    ) -> float:
        """Evaluate wind mass-loss rate and optionally adjust 3-region mass."""
        return float(
            self._rust_model.apply_wind_and_adjust_mass(
                str(scheme), float(eta), float(dt)
            )
        )

    def adjust_mesh(self) -> tuple[int, int]:
        """Run adaptive remeshing (`do_adjust_mesh`) -> `(splits, merges)`."""
        s, m = self._rust_model.adjust_mesh()
        return int(s), int(m)

    def pick_next_timestep(
        self,
        max_timestep_factor: float = 1.2,
        min_timestep_factor: float = 0.5,
    ) -> tuple[float, float, float]:
        """Compute `(dt_next, varcontrol, dt_limit_ratio)` via H211 filter."""
        dt_n, vc, ratio = self._rust_model.pick_next_timestep(
            float(max_timestep_factor),
            float(min_timestep_factor),
        )
        return float(dt_n), float(vc), float(ratio)

    def evolve_step(
        self,
        do_remesh: bool = False,
        op_split_burn: bool = False,
        use_bcyclic: bool = True,
    ) -> EvolveStepReport:
        """Execute a single evolutionary step (`star_evolve_step`)."""
        return EvolveStepReport(
            *self._rust_model.evolve_step(
                bool(do_remesh), bool(op_split_burn), bool(use_bcyclic)
            )
        )

    def evolve(
        self,
        max_steps: int,
        do_remesh: bool = False,
        op_split_burn: bool = False,
        use_bcyclic: bool = True,
        max_age: float | None = None,
    ) -> list[EvolveStepReport]:
        """Evolve the model for up to `max_steps` steps (`star_evolve`)."""
        return [
            EvolveStepReport(*t)
            for t in self._rust_model.evolve(
                int(max_steps),
                bool(do_remesh),
                bool(op_split_burn),
                bool(use_bcyclic),
                None if max_age is None else float(max_age),
            )
        ]

    def history_row(self) -> HistoryRow:
        """Extract the current `HistoryRow` summary (`history.data`)."""
        (m_num, n_z, n_ret, n_it), vals = self._rust_model.history_tuple()
        return HistoryRow(
            model_number=int(m_num),
            star_age=float(vals[0]),
            star_mass=float(vals[1]),
            log_dt=float(vals[2]),
            log_lh=float(vals[3]),
            log_l=float(vals[4]),
            log_teff=float(vals[5]),
            log_r=float(vals[6]),
            log_g=float(vals[7]),
            log_center_t=float(vals[8]),
            log_center_rho=float(vals[9]),
            center_h1=float(vals[10]),
            center_he4=float(vals[11]),
            he_core_mass=float(vals[12]),
            num_zones=int(n_z),
            num_retries=int(n_ret),
            total_num_solver_iterations=int(n_it),
        )

    def to_history_line(self) -> str:
        """Format the current state as a fixed-width `history.data` line."""
        return self._rust_model.to_history_line()

    def to_profile_str(self) -> str:
        """Format the current radial structure as a `profile.data` table."""
        return self._rust_model.to_profile_str()

    def eval_mesh_gval_jax(self, mesh_delta_coeff: float = 1.0) -> jax.Array:
        """Evaluate dimensionless mesh spacing variation `g_k` via JAX."""
        return jnp.asarray(
            jax_evolve.eval_mesh_gval_jax(
                jnp.asarray(self.ln_peos),
                jnp.asarray(self.ln_t),
                mesh_delta_coeff=float(mesh_delta_coeff),
            )
        )

    def to_jax_state(self) -> JaxStarState:
        """Export primary structure variables as an immutable `JaxStarState`."""
        return JaxStarState(
            lnd=jnp.asarray(self.lnd),
            ln_t=jnp.asarray(self.ln_t),
            ln_r=jnp.asarray(self.ln_r),
            lum=jnp.asarray(self.lum),
            dq=jnp.asarray(self.dq),
            xa=jnp.asarray(self.xa),
            mstar=float(self.mstar),
        )

    def eval_face_mlt_jax(self) -> dict[str, jax.Array]:
        """Evaluate face temperature gradients, MLT, and Brunt `N^2` via JAX."""
        return dict(
            jax_kernels.eval_face_mlt_and_brunt_jax(
                jnp.asarray(self.dq),
                jnp.asarray(self.ln_r),
                jnp.asarray(self.lum),
                jnp.asarray(self.m),
                jnp.asarray(self.rho),
                jnp.asarray(self.t),
                jnp.asarray(self.peos),
                jnp.asarray(self.ln_peos),
                jnp.asarray(self.grada),
                jnp.asarray(self.cp),
                jnp.asarray(self.chi_rho),
                jnp.asarray(self.chi_t),
                jnp.asarray(self.mu),
                jnp.asarray(self.opacity),
                tau_0=float(self.tau[0]),
                brunt_b=jnp.asarray(self.brunt_b),
            )
        )

    def eval_hydro_residuals_jax(self) -> jax.Array:
        """Evaluate the 4-equation hydrostatic residual array `(nz, 4)`."""
        return jnp.asarray(
            jax_kernels.eval_hydro_residuals_jax(
                jnp.asarray(self.dq),
                jnp.asarray(self.dm),
                jnp.asarray(self.dm_bar),
                jnp.asarray(self.m),
                jnp.asarray(self.lnd),
                jnp.asarray(self.ln_t),
                jnp.asarray(self.ln_r),
                jnp.asarray(self.lum),
                jnp.asarray(self.lnd_start),
                jnp.asarray(self.ln_peos),
                jnp.log(jnp.asarray(self.energy)),
                jnp.asarray(self.energy_start),
                jnp.asarray(self.gradt),
                jnp.asarray(self.eps_nuc),
                jnp.asarray(self.non_nuc_neu),
                jnp.asarray(self.eps_mdot),
                float(self.ln_peos_surf),
                float(self.ln_t_surf),
                float(self.dt),
                r_center=float(self.r_center),
                l_center=float(self.l_center),
                non_nuc_neu_start=jnp.asarray(self.non_nuc_neu_start),
                ln_r_start=jnp.asarray(self.ln_r_start),
                m_center=float(self.m_center),
                v_center=float(self.v_center),
                peos_start=jnp.asarray(self.peos_start),
            )
        )

    def eval_winds_jax(self, eta: float = 1.0) -> dict[str, jax.Array]:
        """Evaluate differentiable wind mass-loss rates via JAX."""
        x_s = float(self.xh_mass[0])
        y_s = float(self.yhe_mass[0])
        zbase = float(self._rust_model.zbase)
        z_s = zbase if zbase >= 0.0 else float(max(0.0, 1.0 - x_s - y_s))
        return dict(
            jax_winds_mix.eval_winds_jax(
                float(self.lum[0]),
                float(self.mstar),
                float(self.teff),
                x_s,
                y_s,
                z_s,
                eta=float(eta),
            )
        )

    def do_element_diffusion(
        self, dt: float, scheme: str = "stanton_murillo"
    ) -> tuple[_ArrF64, _ArrF64]:
        """Run multi-species Burgers element diffusion over `dt` (`s`)."""
        return _rust.star_do_element_diffusion(
            self._rust_model, float(dt), str(scheme)
        )

    def set_rotation_mixing_info(self) -> _ArrF64:
        """Run MESA's `set_rotation_mixing_info` on the current model.

        Returns:
            `(nz, 9)` face values `(D_DSI, D_SH, D_SSI, D_ES, D_GSF, D_ST,
            nu_ST, B_phi, B_r)`: diffusivities in `cm^2 s^-1`, dynamo fields
            in Gauss. All zero when `omega` is zero everywhere.

        Raises:
            ValueError: On the explicit-error paths of the Rust routine.
        """
        return _rust.star_set_rotation_mixing_info(self._rust_model)

    def do_conv_premix(
        self, max_iters: int = 10, avoid_fuel_increase: bool = True
    ) -> int:
        """Run iterative convective premixing (`do_conv_premix`)."""
        return int(
            _rust.star_do_conv_premix(
                self._rust_model, int(max_iters), bool(avoid_fuel_increase)
            )
        )

    def add_predictive_mixing(
        self,
        ingested_mass_limit_coeff: float = 0.1,
        superad_thresh: float = 0.005,
    ) -> int:
        """Apply predictive mixing at convective boundaries."""
        return int(
            _rust.star_add_predictive_mixing(
                self._rust_model,
                float(ingested_mass_limit_coeff),
                float(superad_thresh),
            )
        )

    def do_phase_separation(
        self,
        dt: float,
        gamma_crystallization: float = 175.0,
        is_one_mixture: bool = False,
    ) -> _ArrF64:
        """Execute white-dwarf crystallization phase separation over `dt`."""
        return _rust.star_do_phase_separation(
            self._rust_model,
            float(dt),
            float(gamma_crystallization),
            bool(is_one_mixture),
        )

    def eval_riemann_profile(
        self,
        u_cell: _ArrF64 | None = None,
        u_old_cell: _ArrF64 | None = None,
        p_surf_bc: float = 0.0,
        parallel: bool = True,
    ) -> tuple[_ArrF64, _ArrF64]:
        """Evaluate HLLC Riemann face states `(nz, 7)` and residuals `(nz,)`."""
        nz = self.nz
        u_arr = (
            np.zeros(nz, dtype=np.float64)
            if u_cell is None
            else np.ascontiguousarray(u_cell, dtype=np.float64)
        )
        u_old_arr = (
            u_arr
            if u_old_cell is None
            else np.ascontiguousarray(u_old_cell, dtype=np.float64)
        )
        return _rust.star_eval_riemann_profile(
            self._rust_model,
            u_arr,
            u_old_arr,
            float(p_surf_bc),
            bool(parallel),
        )

    def build_pulse_points(
        self,
        add_center_point: bool = True,
        add_double_points: bool = False,
        grad_mu_threshold: float = 1.0e99,
    ) -> _ArrF64:
        """Build the `(n_pts, 26)` pulsation structure matrix."""
        return _rust.star_build_pulse_points(
            self._rust_model,
            bool(add_center_point),
            bool(add_double_points),
            float(grad_mu_threshold),
        )

    def to_gyre_str(
        self,
        add_center_point: bool = True,
        keep_surface_point: bool = False,
        add_atmosphere: bool = False,
    ) -> str:
        """Export the model as `GYRE` text (`star_export_pulse_data`).

        Args:
            add_center_point: Add a point at the centre.
            keep_surface_point: Keep the outermost face.
            add_atmosphere: Attach an atmosphere (not ported; raises).

        Returns:
            The file text, as MESA 26.4.1's `pulse_gyre.f90` writes it.

        Raises:
            ValueError: Where upstream stops, or for a path not ported.
        """
        return _rust.star_export_gyre(
            self._rust_model,
            bool(add_center_point),
            bool(keep_surface_point),
            bool(add_atmosphere),
        )

    def to_fgong_str(
        self,
        add_center_point: bool = True,
        keep_surface_point: bool = False,
        add_atmosphere: bool = False,
    ) -> str:
        """Export the model as `FGONG` text (`star_export_pulse_data`).

        Args:
            add_center_point: Add a point at the centre.
            keep_surface_point: Keep the outermost face.
            add_atmosphere: Attach an atmosphere (not ported; raises).

        Returns:
            The file text, as MESA 26.4.1's `pulse_fgong.f90` writes it.

        Raises:
            ValueError: Where upstream stops, or for a path not ported.
        """
        return _rust.star_export_fgong(
            self._rust_model,
            bool(add_center_point),
            bool(keep_surface_point),
            bool(add_atmosphere),
        )

    def to_osc_str(
        self,
        add_center_point: bool = True,
        keep_surface_point: bool = False,
        add_atmosphere: bool = False,
    ) -> str:
        """Export the model as `OSC` text (`star_export_pulse_data`).

        Args:
            add_center_point: Add a point at the centre.
            keep_surface_point: Keep the outermost face.
            add_atmosphere: Attach an atmosphere (not ported; raises).

        Returns:
            The file text, as MESA 26.4.1's `pulse_osc.f90` writes it.

        Raises:
            ValueError: Where upstream stops, or for a path not ported.
        """
        return _rust.star_export_osc(
            self._rust_model,
            bool(add_center_point),
            bool(keep_surface_point),
            bool(add_atmosphere),
        )

    def to_gsm_bytes(self, add_center_point: bool = True) -> bytes:
        """Export the model in `GYRE` `GSM` v110 format (`pulse_gsm.f90`)."""
        return bytes(
            _rust.star_export_gsm(self._rust_model, bool(add_center_point))
        )

    def to_saio_str(
        self, keep_surface_point: bool = False, add_atmosphere: bool = False
    ) -> str:
        """Export the model in `SAIO` ASCII format (`pulse_saio.f90`).

        Raises:
            ValueError: Where upstream reads the unset `kap`
                (`pulse_saio.f90:246`, #169).
        """
        return _rust.star_export_saio(
            self._rust_model, bool(keep_surface_point), bool(add_atmosphere)
        )

    def to_cafein_str(self, add_center_point: bool = True) -> str:
        """Export the model in `CAFEIN` ASCII format (`pulse_cafein.f90`)."""
        return _rust.star_export_cafein(
            self._rust_model, bool(add_center_point)
        )

    def to_gr1d_str(self) -> str:
        """Export the model in `GR1D` ASCII format (`pulse_gr1d.f90`).

        Raises:
            ValueError: Where upstream reads `point_data(8:20, :)` out of
                bounds (`pulse.f90:174-175`, #169).
        """
        return _rust.star_export_gr1d(self._rust_model)

    def to_pulse_str(
        self,
        fmt: str,
        add_center_point: bool = True,
        keep_surface_point: bool = False,
        add_atmosphere: bool = False,
    ) -> str:
        """Export the model as `export_pulse_data` text (`pulse.f90:43-86`).

        Args:
            fmt: `gyre`, `fgong` or `osc`.
            add_center_point: Prepend the central point.
            keep_surface_point: Keep the surface point.
            add_atmosphere: Append the atmosphere points.

        Returns:
            The file text.
        """
        return _rust.star_export_pulse_by_format(
            self._rust_model,
            str(fmt),
            bool(add_center_point),
            bool(keep_surface_point),
            bool(add_atmosphere),
        )

    def to_stella_pair(self) -> tuple[str, str]:
        """Export the model as a `STELLA` `(hyd, abn)` pair (`stella_io`)."""
        return _rust.star_export_stella_pair(self._rust_model)

    def verify_photo_restart(self, n_steps: int = 1) -> tuple[int, int]:
        """Verify bit-identical `.photo` restart parity over `n_steps` steps."""
        c1, c2 = _rust.star_verify_photo_restart(self._rust_model, int(n_steps))
        return int(c1), int(c2)


def yrs_for_init_timestep(m_msun: float) -> float:
    """Compute the initial ZAMS timestep in years (`yrs_for_init_timestep`)."""
    return float(_rust.star_yrs_for_init_timestep(float(m_msun)))


def interp_q(dq1: _ArrF64, v1: _ArrF64, dq2: _ArrF64) -> _ArrF64:
    """Interpolate profile `v1` from Lagrangian grid `dq1` onto `dq2`."""
    return _rust.star_interp_q(
        np.ascontiguousarray(dq1, dtype=np.float64),
        np.ascontiguousarray(v1, dtype=np.float64),
        np.ascontiguousarray(dq2, dtype=np.float64),
    )
