// SPDX-License-Identifier: GPL-3.0-or-later
//! `relax_core` (`star/private/relax.f90:1999-2192`): a solid core of
//! mass `M_center`, mean density `core_avg_rho` and specific power
//! `core_avg_eps` grown under the envelope in steps of
//! `dlg_core_mass_per_step` in `log10` mass, for planets with a rocky
//! core and envelopes over a compact object.
//!
//! Each change ([`with_core`], MESA's `do1_relax_core`) holds the star's
//! mass, so the envelope's mass is `mstar - M_center` with every cell's
//! fraction `q` held; puts the inner face at
//! `R_center = (M_center / (4/3 pi core_avg_rho))^(1/3)` and moves every
//! face out to keep each cell's volume `dm / rho` from before the change
//! (`do1_relax_R_center`, `:2616-2636`, which reads the cell masses
//! before `xmstar` is applied); and sets `L_center = M_center
//! core_avg_eps`, adding the change to the luminosity of every face
//! (`do1_relax_L_center`, `:2871-2888`).

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};

use crate::consts::{M_SUN, PI, YEAR};
use crate::recipe::StarConfig;
use crate::relax::{RelaxAction, RelaxControls, RelaxEdit, RelaxOp, RelaxView};

/// `relax_core` to `new_core_mass` (Msun).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxCore {
    /// `new_core_mass` (Msun).
    pub new_core_mass: f64,
    /// `dlg_core_mass_per_step` (`star_job.defaults`, `1d-3`).
    pub dlg_core_mass_per_step: f64,
    /// `relax_core_years_for_dt` (yr; default `1`).
    pub relax_core_years_for_dt: f64,
    /// `core_avg_rho` (g cm^-3; default `10`).
    pub core_avg_rho: f64,
    /// `core_avg_eps` (erg g^-1 s^-1; default `1d-6`).
    pub core_avg_eps: f64,
    /// `set_rho_to_dm_div_dV` (`&controls`, default `.true.`): MESA sets
    /// every cell's density to `dm / dV` at the start of each step
    /// (`evolve.f90:1854-1857`, `use_xh_to_set_rho_to_dm_div_dV`,
    /// `star_utils.f90:606-632`), after the change has scaled `dm` and moved
    /// the faces; see [`with_core`].
    pub rho_from_volume: bool,
}

/// `state` with the core at `m_center` (g), mean density `avg_rho`
/// (g cm^-3) and specific power `avg_eps` (erg g^-1 s^-1), the star's mass
/// held (MESA's `do1_relax_core`, `relax.f90:2176-2192`).
///
/// With `rho_from_volume` (MESA's default `set_rho_to_dm_div_dV`), each
/// cell's density is then `dm / dV` from the moved faces and the new cell
/// masses, as MESA sets it at the start of the next step
/// (`star_utils.f90:606-632`): the faces keep each cell's old volume while
/// its mass is scaled by `(mstar - M_center) / xmstar`, so the density
/// falls by that factor at fixed `T`, and the cell's entropy rises (about
/// 0.4 % over `make_planets`' core relax). Without it each cell keeps its
/// density and the faces are left one cell-mass factor off it, for the
/// solve to close.
#[must_use]
pub fn with_core(
    state: &State,
    m_center: f64,
    avg_rho: f64,
    avg_eps: f64,
    rho_from_volume: bool,
) -> State {
    let mut s = state.clone();
    let xmstar_old: f64 = state.dm.iter().sum();
    let mstar = state.inner.m + xmstar_old;
    // `xmstar = mstar - M_center` with `q` held.
    let f = (mstar - m_center) / xmstar_old;
    for dm in &mut s.dm {
        *dm *= f;
    }
    s.inner.m = m_center;
    // `pow(M_center/(core_avg_rho*four_thirds_pi), one_third)`.
    let four_thirds_pi = 4.0 / 3.0 * PI;
    let r_center = Exact::pow(m_center / (avg_rho * four_thirds_pi), 1.0 / 3.0);
    s.inner.r = r_center;
    // `do1_relax_R_center`: faces outward from the new centre, each cell
    // keeping the volume of its old mass at its density.
    let mut rp13 = r_center * r_center * r_center;
    for k in (0..s.n_zones()).rev() {
        let rho = Exact::exp(state.ln_rho[k]);
        let dr3 = state.dm[k] / (rho * four_thirds_pi);
        s.ln_r[k] = Exact::ln(rp13 + dr3) * (1.0 / 3.0);
        rp13 += dr3;
    }
    if rho_from_volume {
        set_rho_to_dm_div_dv(&mut s);
    }
    // `do1_relax_L_center`.
    let l_center = m_center * avg_eps;
    let dl = l_center - state.inner.l;
    s.inner.l = l_center;
    for l in &mut s.lum {
        *l += dl;
    }
    s
}

/// MESA's `use_xh_to_set_rho_to_dm_div_dV` (`star_utils.f90:606-632`),
/// run at the start of every step when `set_rho_to_dm_div_dV` is on
/// (`evolve.f90:1854-1857`): each cell's density set to its mass over the
/// volume between its faces, `rL = R_center`, `rR = r(k)` from the stored
/// `lnR`, `rho = dm/dV`, `lnd = log(rho)`.
pub(crate) fn set_rho_to_dm_div_dv(s: &mut State) {
    let four_thirds_pi = 4.0 / 3.0 * PI;
    let mut r_r = s.inner.r;
    for k in (0..s.n_zones()).rev() {
        let r_l = r_r;
        r_r = Exact::exp(s.ln_r[k]);
        let dv = four_thirds_pi * (r_r * r_r * r_r - r_l * r_l * r_l);
        s.ln_rho[k] = Exact::ln(s.dm[k] / dv);
    }
}

impl RelaxCore {
    fn core(&self, state: &State, next_msun: f64) -> State {
        with_core(
            state,
            next_msun * M_SUN,
            self.core_avg_rho,
            self.core_avg_eps,
            self.rho_from_volume,
        )
    }

    fn reached(&self, state: &State) -> bool {
        let current = state.inner.m / M_SUN;
        (self.new_core_mass - current).abs() <= 1e-12 * self.new_core_mass
    }

    /// Records the core-relax settings consumed by this operation on `rc`
    /// (called against the run's live handle, not `relax`'s fork).
    pub fn record_receipts(&self, rc: &crate::receipts::ReceiptHandle) {
        use crate::receipts::ReceiptValue;
        let at = "crates/spyres-next-star/src/relax_core.rs:133";
        rc.take("relax_core", ReceiptValue::Bool(true), "RelaxCore", at);
        rc.take(
            "relax_initial_core",
            ReceiptValue::Bool(true),
            "RelaxCore",
            at,
        );
        rc.take(
            "new_core_mass",
            ReceiptValue::Float(self.new_core_mass),
            "RelaxCore",
            at,
        );
        rc.take(
            "relax_core_years_for_dt",
            ReceiptValue::Float(self.relax_core_years_for_dt),
            "RelaxCore",
            at,
        );
    }
}

impl RelaxOp for RelaxCore {
    fn name(&self) -> &'static str {
        "relax_core"
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        // `:2023-2027`.
        if self.new_core_mass <= 0.0 {
            return Err(format!(
                "invalid new_core_mass {}",
                self.new_core_mass
            ));
        }
        if !(self.core_avg_rho > 0.0 && self.relax_core_years_for_dt > 0.0) {
            return Err(format!(
                "core_avg_rho {} and relax_core_years_for_dt {} must be positive",
                self.core_avg_rho, self.relax_core_years_for_dt
            ));
        }
        let _ = start;
        // `max_years_for_timestep = relax_core_years_for_dt` (`:2051-2052`)
        // and `dt_next` (`before_evolve_relax_core`, `:2073-2074`).
        cfg.mesa_controls.max_years_for_timestep = self.relax_core_years_for_dt;
        cfg.max_dt_yr = self.relax_core_years_for_dt;
        ctl.dt_next = Some(YEAR * self.relax_core_years_for_dt);
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        // `relax_core_check_model` (`:2085-2172`).
        if self.reached(view.state) {
            edit.state = Some(self.core(view.state, self.new_core_mass));
            return Ok(RelaxAction::Finished);
        }
        let current = view.state.inner.m / M_SUN;
        // `s% dt < relax_core_dt*0.9d0`: wait for the step (`:2124-2130`).
        if view.row.dt < YEAR * self.relax_core_years_for_dt * 0.9 {
            return Ok(RelaxAction::KeepGoing);
        }
        let (next, end_now) = if self.new_core_mass < current {
            // `safe_log10`: `log10(max(1d-99, x))`.
            let n = Exact::exp10(
                Exact::log10(current.max(1e-99)) - self.dlg_core_mass_per_step,
            );
            if n < self.new_core_mass {
                (self.new_core_mass, true)
            } else {
                (n, false)
            }
        } else {
            let n = Exact::exp10(
                Exact::log10(current.max(1e-8)) + self.dlg_core_mass_per_step,
            );
            if n > self.new_core_mass {
                (self.new_core_mass, true)
            } else {
                (n, false)
            }
        };
        edit.state = Some(self.core(view.state, next));
        Ok(if end_now {
            RelaxAction::Finished
        } else {
            RelaxAction::KeepGoing
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{set_rho_to_dm_div_dv, with_core};
    use crate::consts::PI;
    use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
    use spyres_next_num::{Exact, MathPolicy};

    /// A three-cell state with no core (dm surface first, g; radii cm).
    fn state() -> State {
        State {
            dm: vec![1e27, 2e27, 4e27],
            ln_rho: vec![Exact::ln(0.1), Exact::ln(0.5), Exact::ln(2.0)],
            ln_t: vec![8.0, 9.0, 10.0],
            ln_r: vec![Exact::ln(3e9), Exact::ln(2e9), Exact::ln(1e9)],
            lum: vec![5e26, 4e26, 3e26],
            vel: None,
            u: None,
            j_rot: None,
            x: SpeciesMajor::zeros(1, 3),
            age: 0.0,
            dt: 0.0,
            model_number: 0,
            inner: InnerBoundary {
                m: 0.0,
                r: 0.0,
                l: 0.0,
            },
            fields: Vec::new(),
        }
    }

    #[test]
    fn the_core_takes_its_mass_from_the_envelope_and_holds_the_star_mass() {
        let s0 = state();
        let mstar = s0.dm.iter().sum::<f64>();
        let mc = 1e27;
        let s = with_core(&s0, mc, 10.0, 0.0, false);
        let total = s.inner.m + s.dm.iter().sum::<f64>();
        assert!((total - mstar).abs() <= 4.0 * f64::EPSILON * mstar);
        // Each cell keeps its fraction of the envelope.
        for k in 0..3 {
            let q0 = s0.dm[k] / mstar;
            let q = s.dm[k] / (mstar - mc);
            assert!((q - q0).abs() <= 4.0 * f64::EPSILON * q0);
        }
    }

    #[test]
    fn the_inner_face_is_at_the_core_radius_and_cells_keep_their_old_volume() {
        let s0 = state();
        let (mc, rho_c) = (1e27, 10.0);
        let s = with_core(&s0, mc, rho_c, 0.0, false);
        let rc3 = mc / (rho_c * 4.0 / 3.0 * PI);
        assert!((s.inner.r * s.inner.r * s.inner.r - rc3).abs() <= 1e-12 * rc3);
        // Volume of cell k between faces k and k+1 equals old dm / rho.
        let mut r_in3 = rc3;
        for k in (0..3).rev() {
            let r3 = Exact::exp(3.0 * s.ln_r[k]);
            let vol = 4.0 / 3.0 * PI * (r3 - r_in3);
            let want = s0.dm[k] / Exact::exp(s0.ln_rho[k]);
            assert!((vol - want).abs() <= 1e-12 * want, "cell {k}");
            r_in3 = r3;
        }
    }

    #[test]
    fn the_core_power_shifts_every_face_luminosity_by_the_same_amount() {
        let mut s0 = state();
        s0.inner.l = 1e20;
        let (mc, eps) = (1e27, 1e-6);
        let s = with_core(&s0, mc, 10.0, eps, false);
        assert_eq!(s.inner.l, mc * eps);
        let dl = mc * eps - 1e20;
        for k in 0..3 {
            assert_eq!(s.lum[k], s0.lum[k] + dl);
        }
    }

    #[test]
    fn with_rho_from_volume_each_cell_density_is_its_new_mass_over_its_old_volume(
    ) {
        // `rho = dm_new / (dm_old / rho_old) = rho_old (mstar - M_center)
        // / xmstar`, the same factor for every cell.
        let s0 = state();
        let mstar = s0.dm.iter().sum::<f64>();
        let mc = 1e27;
        let s = with_core(&s0, mc, 10.0, 0.0, true);
        let f = (mstar - mc) / mstar;
        for k in 0..3 {
            let want = Exact::exp(s0.ln_rho[k]) * f;
            let got = Exact::exp(s.ln_rho[k]);
            assert!((got - want).abs() <= 1e-12 * want, "cell {k}");
        }
        assert_eq!(s.ln_r, with_core(&s0, mc, 10.0, 0.0, false).ln_r);
    }

    #[test]
    fn set_rho_to_dm_div_dv_gives_each_cell_its_mass_over_its_shell_volume() {
        // Direct solve: `rho_k = dm_k / (4/3 pi (r_k^3 - r_{k+1}^3))`,
        // `r_{nz+1} = R_center = 0`.
        let mut s = state();
        set_rho_to_dm_div_dv(&mut s);
        let r = [3e9_f64, 2e9, 1e9, 0.0];
        for k in 0..3 {
            let (ro, ri) = (r[k], r[k + 1]);
            let dv = 4.0 / 3.0 * PI * (ro * ro * ro - ri * ri * ri);
            let want = s.dm[k] / dv;
            let got = Exact::exp(s.ln_rho[k]);
            assert!((got - want).abs() <= 1e-14 * want, "cell {k}");
        }
    }
}
