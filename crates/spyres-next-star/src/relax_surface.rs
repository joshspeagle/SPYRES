// SPDX-License-Identifier: GPL-3.0-or-later
//! Two relax operations that change a control between models (`#2225`):
//! MESA `26.4.1`'s `relax_tau_factor` (`star/private/relax.f90:1394-1502`)
//! and `relax_irradiation` (`:1743-1873`).
//!
//! Each changes its control in its `check_model`, for the next model; the
//! run's [`crate::irradiation::LiveControls`] carry the change to the
//! structure and the energy books at the next step's start
//! ([`crate::relax::RelaxEdit::live`]). Neither control is put back at the
//! end: `relax_tau_factor` ends on its target and sets `force_tau_factor`
//! to it (`:1436`), and `relax_irradiation` sets the new flux and column
//! depth on its last model (`:1850-1851`), so the run goes on with them.

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};

use crate::consts::YEAR;
use crate::irradiation::{Irradiation, LiveControls, LiveValues};
use crate::recipe::StarConfig;
use crate::relax::{RelaxAction, RelaxControls, RelaxEdit, RelaxOp, RelaxView};
use crate::surface::Surface;

/// The `tau_factor` of a `T_tau` boundary, or why a relax that changes
/// it cannot run on `surface`.
///
/// # Errors
/// For the grey boundary (no `tau_factor`) and a table boundary, which
/// MESA stops with `tau_factor /= 1` (`atm_support.f90:487-490`).
pub fn t_tau_factor(surface: &Surface) -> Result<f64, String> {
    match surface {
        Surface::TTau(t) => Ok(t.tau_factor),
        Surface::Table(_) => Err("a table atmosphere with tau_factor /= 1 \
             is stopped by MESA (atm_support.f90:487-490)"
            .to_owned()),
        Surface::Grey => Err("the grey boundary has no tau_factor".to_owned()),
        Surface::Irradiated(_) => Err("the irradiated atmosphere sets \
             tau_factor itself (atm_support.f90:839)"
            .to_owned()),
        Surface::ConstantPt { .. } => {
            Err("a constant PT boundary has no tau_factor".to_owned())
        }
    }
}

/// The live values of the relax run, starting from `cfg`'s.
pub(crate) fn live_from(cfg: &StarConfig) -> LiveValues {
    let tau_factor = match &cfg.surface {
        Surface::TTau(t) => t.tau_factor,
        Surface::Table(t) => t.off_table.tau_factor,
        Surface::Grey | Surface::ConstantPt { .. } => 1.0,
        Surface::Irradiated(t) => t.base.tau_factor,
    };
    LiveValues {
        tau_factor,
        irradiation: cfg.irradiation,
        t_tau_relation: None,
        t_tau_opacity: None,
    }
}

/// The relax run's live controls: `cfg`'s own when it has them, else new
/// ones from its values (set on `cfg`).
fn live_of(cfg: &mut StarConfig) -> LiveControls {
    let v = live_from(cfg);
    cfg.live.get_or_insert_with(|| LiveControls::new(v)).clone()
}

/// `relax_tau_factor` (`relax.f90:1394-1502`): `tau_factor` steps by
/// `dlogtau_factor` in `log10` per model towards its target, the step held
/// at the last one.
#[derive(Debug, Clone)]
pub struct RelaxTauFactor {
    /// `relax_to_this_tau_factor`.
    pub target: f64,
    /// `dlogtau_factor`.
    pub dlogtau_factor: f64,
    /// `tau_factor` before the relax.
    pub current: f64,
    live: Option<LiveControls>,
}

impl RelaxTauFactor {
    /// From `current` (the start's `tau_factor`) to `target` by
    /// `dlogtau_factor`.
    ///
    /// # Errors
    /// For `target <= 0` (`relax.f90:1410-1414`).
    pub fn new(
        current: f64,
        target: f64,
        dlogtau_factor: f64,
    ) -> Result<Self, String> {
        if target <= 0.0 || target.is_nan() {
            return Err(format!("invalid new_tau_factor {target}"));
        }
        Ok(Self {
            target,
            dlogtau_factor,
            current,
            live: None,
        })
    }

    /// MESA's next `tau_factor` from `current` (`relax.f90:1488-1494`).
    #[must_use]
    pub fn next(&self, current: f64) -> f64 {
        // `safe_log10` of a positive value is `log10`.
        if self.target < current {
            let next =
                Exact::exp10(Exact::log10(current) - self.dlogtau_factor);
            if next < self.target {
                self.target
            } else {
                next
            }
        } else {
            let next =
                Exact::exp10(Exact::log10(current) + self.dlogtau_factor);
            if next > self.target {
                self.target
            } else {
                next
            }
        }
    }

    /// Records the `tau_factor` relax settings consumed by this operation on
    /// `rc` (called against the run's live handle, not `relax`'s fork).
    pub fn record_receipts(&self, rc: &crate::receipts::ReceiptHandle) {
        use crate::receipts::ReceiptValue;
        let at = "crates/spyres-next-star/src/relax_surface.rs:124";
        rc.take(
            "relax_initial_tau_factor",
            ReceiptValue::Bool(true),
            "RelaxTauFactor",
            at,
        );
        rc.take(
            "relax_to_this_tau_factor",
            ReceiptValue::Float(self.target),
            "RelaxTauFactor",
            at,
        );
    }
}

impl RelaxOp for RelaxTauFactor {
    fn name(&self) -> &'static str {
        "relax_tau_factor"
    }

    fn skip(&self, start: &State) -> Option<String> {
        let _ = start;
        // `abs(new_tau_factor - tau_factor) <= 1d-6`: MESA sets the new
        // value and returns (`relax.f90:1417-1421`); the run's controls
        // already hold it.
        ((self.target - self.current).abs() <= 1e-6)
            .then(|| "tau_factor already within 1e-6 of its target".into())
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        let _ = start;
        // `before_evolve_relax_tau_factor` (`relax.f90:1442-1451`) does not
        // call `setup_before_relax`.
        ctl.setup_before_relax = false;
        t_tau_factor(&cfg.surface)?;
        if let Surface::TTau(t) = &mut cfg.surface {
            t.tau_factor = self.current;
        }
        let live = live_of(cfg);
        live.update(|v| v.tau_factor = self.current);
        // `before_evolve_relax_tau_factor` (`:1442-1451`): winds off, as
        // every relax ([`RelaxControls`]).
        self.live = Some(live);
        Ok(())
    }

    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        let live = self
            .live
            .as_ref()
            .ok_or("relax_tau_factor checked before it was configured")?;
        let mut v = live.get();
        // `relax_tau_factor_check_model` (`:1461-1502`).
        if (v.tau_factor - self.target).abs() < 1e-15 {
            v.tau_factor = self.target;
            edit.live = Some(v);
            return Ok(RelaxAction::Finished);
        }
        v.tau_factor = self.next(v.tau_factor);
        edit.live = Some(v);
        // `s% max_timestep = secyer*s% time_step` (`:1499`), with
        // `time_step` the step just taken in years.
        edit.max_dt = Some(YEAR * (view.row.dt / YEAR));
        Ok(RelaxAction::KeepGoing)
    }

    fn finish(&mut self, cfg: &mut StarConfig) -> Result<(), String> {
        // `force_tau_factor = tau_factor` (`:1436`): the run keeps the
        // target.
        match &mut cfg.surface {
            Surface::TTau(t) => {
                t.tau_factor = self.target;
                Ok(())
            }
            s => t_tau_factor(s).map(|_| ()),
        }
    }
}

/// `relax_irradiation` (`relax.f90:1743-1873`): the flux and column depth
/// move linearly from their start values to the new ones over
/// `min_steps` models taken at `relax_irradiation_max_yrs_dt`.
#[derive(Debug, Clone)]
pub struct RelaxIrradiation {
    /// `relax_irradiation_min_steps`.
    pub min_steps: u64,
    /// `relax_to_this_irrad_flux` and `irrad_col_depth`.
    pub target: Irradiation,
    /// `relax_irradiation_max_yrs_dt` (yr).
    pub max_yrs_dt: f64,
    /// The irradiation before the relax.
    pub old: Irradiation,
    /// `ipar(1)`: the model the step count starts from, moved on while
    /// the step waits to reach its limit (`:1844-1848`).
    adjust_model: u64,
    live: Option<LiveControls>,
}

impl RelaxIrradiation {
    /// From `old` to `target` over `min_steps` models of
    /// `max_yrs_dt` years.
    ///
    /// # Errors
    /// For `min_steps == 0`, where MESA's fraction divides by zero.
    pub fn new(
        old: Irradiation,
        target: Irradiation,
        min_steps: u64,
        max_yrs_dt: f64,
    ) -> Result<Self, String> {
        if min_steps == 0 {
            return Err("relax_irradiation_min_steps must be positive (MESA divides by it, relax.f90:1842)".to_owned());
        }
        Ok(Self {
            min_steps,
            target,
            max_yrs_dt,
            old,
            adjust_model: 0,
            live: None,
        })
    }

    /// Records the irradiation relax settings consumed by this operation on
    /// `rc` (called against the run's live handle, not `relax`'s fork).
    pub fn record_receipts(&self, rc: &crate::receipts::ReceiptHandle) {
        use crate::receipts::ReceiptValue;
        let at = "crates/spyres-next-star/src/relax_surface.rs:240";
        rc.take(
            "relax_initial_irradiation",
            ReceiptValue::Bool(true),
            "RelaxIrradiation",
            at,
        );
        #[allow(clippy::cast_possible_wrap)]
        rc.take(
            "relax_irradiation_min_steps",
            ReceiptValue::Int(self.min_steps as i64),
            "RelaxIrradiation",
            at,
        );
        rc.take(
            "relax_irradiation_max_yrs_dt",
            ReceiptValue::Float(self.max_yrs_dt),
            "RelaxIrradiation",
            at,
        );
        rc.take(
            "relax_to_this_irrad_flux",
            ReceiptValue::Float(self.target.flux),
            "RelaxIrradiation",
            at,
        );
    }
}

impl RelaxOp for RelaxIrradiation {
    fn name(&self) -> &'static str {
        "relax_irradiation"
    }

    fn skip(&self, start: &State) -> Option<String> {
        let _ = start;
        // `all_same` (`:1773-1780`).
        let same = (self.target.flux - self.old.flux).abs() <= 1e-10
            && (self.target.column_depth - self.old.column_depth).abs()
                <= 1e-10;
        same.then(|| "the irradiation is already at its target".to_owned())
    }

    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String> {
        let _ = start;
        // `before_evolve_relax_irradiation` (`relax.f90:1800-1809`) does
        // not call `setup_before_relax`.
        ctl.setup_before_relax = false;
        // `s% max_years_for_timestep = relax_irradiation_max_yrs_dt`
        // (`:1789`); MESA applies it only when `> 0` (`evolve.f90:2062,
        // 2250`, `init.f90:910, 1052`), so keep `cfg.max_dt_yr` when unset
        // (`<= 0`, default `-1`, `star_job.defaults:1436`), as
        // `relax_omega.rs` does. `max_timestep` is left as it is.
        cfg.mesa_controls.max_years_for_timestep = self.max_yrs_dt;
        if self.max_yrs_dt > 0.0 {
            cfg.max_dt_yr = self.max_yrs_dt;
        }
        cfg.irradiation = self.old;
        let live = live_of(cfg);
        live.update(|v| v.irradiation = self.old);
        // `ipar(1) = s% model_number` (`:1765`): the relax counts its
        // models from 0.
        self.adjust_model = 0;
        self.live = Some(live);
        Ok(())
    }

    #[allow(clippy::cast_precision_loss)]
    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String> {
        let live = self
            .live
            .as_ref()
            .ok_or("relax_irradiation checked before it was configured")?;
        // `relax_irradiation_check_model` (`:1819-1873`).
        let model = view.state.model_number;
        let num_steps = model.saturating_sub(self.adjust_model);
        let frac = num_steps as f64 / self.min_steps as f64;
        if view.row.dt < self.max_yrs_dt * YEAR {
            self.adjust_model += 1;
            return Ok(RelaxAction::KeepGoing);
        }
        let mut v = live.get();
        if frac >= 1.0 {
            v.irradiation = self.target;
            edit.live = Some(v);
            return Ok(RelaxAction::Finished);
        }
        // MESA bug reproduced (#2381): the column depth is interpolated
        // from its start value, MESA's unset `-1` when the inlist sets
        // none, so the first part of the relax heats no mass.
        v.irradiation = Irradiation {
            flux: frac * self.target.flux + (1.0 - frac) * self.old.flux,
            column_depth: frac * self.target.column_depth
                + (1.0 - frac) * self.old.column_depth,
        };
        edit.live = Some(v);
        Ok(RelaxAction::KeepGoing)
    }

    fn finish(&mut self, cfg: &mut StarConfig) -> Result<(), String> {
        // The run goes on with the new irradiation (`:1850-1851`).
        cfg.irradiation = self.target;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Steps of `0.01` in `log10` from 1 reach 10 in 100 models, the last
    /// one landing on the target (`relax.f90:1491-1493`).
    #[test]
    fn tau_factor_steps_reach_target_on_last_model() {
        let op = RelaxTauFactor::new(1.0, 10.0, 0.01).unwrap();
        let mut t = 1.0;
        let mut n = 0;
        while (t - 10.0_f64).abs() >= 1e-15 {
            t = op.next(t);
            n += 1;
            assert!(n < 1000);
        }
        assert_eq!(t, 10.0);
        assert!((99..=101).contains(&n), "{n} steps");
    }

    #[test]
    fn tau_factor_steps_down_to_a_smaller_target() {
        let op = RelaxTauFactor::new(10.0, 2.0, 0.5).unwrap();
        let t = op.next(10.0);
        assert_eq!(t, Exact::exp10(Exact::log10(10.0) - 0.5));
        assert_eq!(op.next(t), 2.0);
    }

    #[test]
    fn tau_factor_target_not_positive_refused() {
        assert!(RelaxTauFactor::new(1.0, 0.0, 0.01).is_err());
    }

    #[test]
    fn irradiation_min_steps_zero_refused() {
        let i = Irradiation::default();
        assert!(RelaxIrradiation::new(i, i, 0, 0.1).is_err());
    }

    #[test]
    fn irradiation_non_positive_max_yrs_dt_leaves_max_dt_yr_unset() {
        let i = Irradiation::default();
        let start = State::default();
        for max_yrs_dt in [-1.0, 0.0] {
            let mut op = RelaxIrradiation::new(i, i, 5, max_yrs_dt).unwrap();
            let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
            cfg.max_dt_yr = 1.0e6;
            let mut ctl = RelaxControls::mesa();
            op.configure(&mut cfg, &mut ctl, &start).unwrap();
            assert_eq!(cfg.mesa_controls.max_years_for_timestep, max_yrs_dt);
            assert_eq!(cfg.max_dt_yr, 1.0e6);
        }
        let mut op = RelaxIrradiation::new(i, i, 5, 0.5).unwrap();
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        cfg.max_dt_yr = 1.0e6;
        let mut ctl = RelaxControls::mesa();
        op.configure(&mut cfg, &mut ctl, &start).unwrap();
        assert_eq!(cfg.mesa_controls.max_years_for_timestep, 0.5);
        assert_eq!(cfg.max_dt_yr, 0.5);
    }
}
