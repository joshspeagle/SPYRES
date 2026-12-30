// SPDX-License-Identifier: GPL-3.0-or-later
//! Case helper for `other_physics_hooks`'s `other_timestep_limit`
//! (`src/timestep_limit/timestep_limit.inc:1-184`):
//! `check_rotation_steps_limit` (including forced retry when
//! `num_retries == 0`), `check_delta_mdot`, and `check_dlgT_change` reading
//! `ln_t_start`.

use spyres_const::M_SUN;
use spyres_next_star::consts::YEAR;
use spyres_next_star::hooks::{OtherTimestepDecision, OtherTimestepView};

const LN10: f64 = spyres_next_star::consts::LN10;

/// Controls parsed from `inlist_other_timestep_limit` (`&other_timestep_limit`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OtherTimestepLimitControls {
    /// `delta_lgT_limit` (default `0.5`).
    pub delta_lgt_limit: f64,
    /// `delta_lgT_hard_limit` (default `-1.0`, off when `<= 0`).
    pub delta_lgt_hard_limit: f64,
    /// `delta_lgT_limit_min_lgT` (default `1e99`).
    pub delta_lgt_limit_min_lgt: f64,
    /// `rotation_steps_limit` (default `500`).
    pub rotation_steps_limit: u64,
    /// `rotation_steps_hard_limit` (default `700`).
    pub rotation_steps_hard_limit: u64,
    /// `delta_mdot_atol` (`Msun yr^-1`, default `1e-3`).
    pub delta_mdot_atol: f64,
    /// `delta_mdot_rtol` (default `0.5`).
    pub delta_mdot_rtol: f64,
    /// `delta_mdot_limit` (default `-1.0`, off when `<= 0`).
    pub delta_mdot_limit: f64,
    /// `delta_mdot_hard_limit` (default `-1.0`, off when `<= 0`).
    pub delta_mdot_hard_limit: f64,
}

impl Default for OtherTimestepLimitControls {
    fn default() -> Self {
        Self {
            delta_lgt_limit: 0.5,
            delta_lgt_hard_limit: -1.0,
            delta_lgt_limit_min_lgt: 1.0e99,
            rotation_steps_limit: 500,
            rotation_steps_hard_limit: 700,
            delta_mdot_atol: 1.0e-3,
            delta_mdot_rtol: 0.5,
            delta_mdot_limit: -1.0,
            delta_mdot_hard_limit: -1.0,
        }
    }
}

/// Evaluates `set_other_timestep_limit` (`timestep_limit.inc:43-184`).
/// Active for `model_number` in `29..=42`.
///
/// # Errors
/// Returns an error when `view.ln_t_start` and `view.state.ln_t` differ in
/// length.
pub fn eval_other_timestep_limit(
    ctl: &OtherTimestepLimitControls,
    view: &OtherTimestepView<'_>,
) -> Result<OtherTimestepDecision, String> {
    let m = view.state.model_number;
    if !(29..=42).contains(&m) {
        return Ok(OtherTimestepDecision::KeepGoing);
    }
    // 1. check_rotation_steps_limit (timestep_limit.inc:134-152)
    if view.num_retries == 0 {
        return Ok(OtherTimestepDecision::Retry(format!(
            "check_rotation_steps_limit forced retry at model {m}"
        )));
    }
    if view.state.j_rot.is_some() {
        if !view.skip_hard_limit
            && view.num_rotation_solver_steps > ctl.rotation_steps_hard_limit
        {
            return Ok(OtherTimestepDecision::Retry(format!(
                "num_rotation_solver_steps {} > hard limit {}",
                view.num_rotation_solver_steps, ctl.rotation_steps_hard_limit
            )));
        }
        if ctl.rotation_steps_limit > 0
            && view.num_rotation_solver_steps > ctl.rotation_steps_limit
        {
            let ratio = view.num_rotation_solver_steps as f64
                / ctl.rotation_steps_limit as f64;
            return Ok(OtherTimestepDecision::Cap(view.dt / ratio));
        }
    }
    // 2. check_delta_mdot (timestep_limit.inc:155-183)
    let denom = ctl.delta_mdot_atol * (M_SUN / YEAR)
        + ctl.delta_mdot_rtol * view.mdot.abs().max(view.mdot_old.abs());
    if denom > 0.0 {
        let delta_mdot = (view.mdot - view.mdot_old).abs() / denom;
        if delta_mdot > 0.0 {
            if ctl.delta_mdot_hard_limit > 0.0
                && !view.skip_hard_limit
                && delta_mdot > ctl.delta_mdot_hard_limit
            {
                return Ok(OtherTimestepDecision::Retry(format!(
                    "delta_mdot_hard_limit {delta_mdot:.3e} > {:.3e}",
                    ctl.delta_mdot_hard_limit
                )));
            }
            if ctl.delta_mdot_limit > 0.0 && delta_mdot > ctl.delta_mdot_limit {
                let ratio = delta_mdot / ctl.delta_mdot_limit;
                return Ok(OtherTimestepDecision::Cap(view.dt / ratio));
            }
        }
    }
    // 3. check_dlgT_change (timestep_limit.inc:96-131)
    if view.ln_t_start.len() != view.state.ln_t.len() {
        return Err(format!(
            "check_dlgT_change: ln_t_start len {} != state.ln_t len {}",
            view.ln_t_start.len(),
            view.state.ln_t.len()
        ));
    }
    let lim = LN10 * ctl.delta_lgt_limit_min_lgt;
    let mut max_dlnt = 0.0_f64;
    let mut worst_k: Option<usize> = None;
    for (k, (&lt, &lt0)) in view
        .state
        .ln_t
        .iter()
        .zip(view.ln_t_start.iter())
        .enumerate()
    {
        if lt < lim {
            continue;
        }
        let d = (lt - lt0).abs();
        if d > max_dlnt {
            max_dlnt = d;
            worst_k = Some(k);
        }
    }
    if let Some(k) = worst_k {
        let dlgt = max_dlnt / LN10;
        if ctl.delta_lgt_hard_limit > 0.0
            && !view.skip_hard_limit
            && dlgt > ctl.delta_lgt_hard_limit
        {
            return Ok(OtherTimestepDecision::Retry(format!(
                "check_dlgT_change hard limit cell {k}: {dlgt:.3e} > {:.3e}",
                ctl.delta_lgt_hard_limit
            )));
        }
        if ctl.delta_lgt_limit > 0.0 && dlgt > ctl.delta_lgt_limit {
            let ratio = dlgt / ctl.delta_lgt_limit;
            return Ok(OtherTimestepDecision::Cap(view.dt / ratio));
        }
    }
    Ok(OtherTimestepDecision::KeepGoing)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
    use spyres_next_star::species::Species;

    fn test_state(model_number: u64, ln_t: Vec<f64>) -> State {
        let nz = ln_t.len();
        State {
            model_number,
            age: 0.0,
            dt: 1.0e5,
            dm: vec![1.0; nz],
            ln_rho: vec![0.0; nz],
            ln_t,
            ln_r: vec![10.0; nz],
            lum: vec![1.0; nz],
            x: SpeciesMajor::zeros(2, nz),
            vel: None,
            u: None,
            j_rot: None,
            inner: InnerBoundary {
                m: 0.0,
                r: 0.0,
                l: 0.0,
            },
            fields: Vec::new(),
        }
    }

    fn base_view<'a>(
        state: &'a State,
        species: &'a Species,
        ln_t_start: &'a [f64],
        num_retries: u64,
    ) -> OtherTimestepView<'a> {
        OtherTimestepView {
            state,
            species,
            ln_t_start,
            dt: 1.0e5,
            dt_next: 1.0e5,
            num_retries,
            mdot: 0.0,
            mdot_old: 0.0,
            num_rotation_solver_steps: 0,
            skip_hard_limit: false,
            v_rot_avg_surf: None,
        }
    }

    #[test]
    fn forced_retry_fires_only_for_models_29_to_42_with_zero_retries() {
        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let ctl = OtherTimestepLimitControls::default();
        let lt0 = [10.0];
        let s28 = test_state(28, vec![10.0]);
        assert_eq!(
            eval_other_timestep_limit(&ctl, &base_view(&s28, &sp, &lt0, 0))
                .expect("m28"),
            OtherTimestepDecision::KeepGoing
        );
        let s29 = test_state(29, vec![10.0]);
        assert!(matches!(
            eval_other_timestep_limit(&ctl, &base_view(&s29, &sp, &lt0, 0))
                .expect("m29"),
            OtherTimestepDecision::Retry(msg) if msg.contains("forced retry")
        ));
        assert_eq!(
            eval_other_timestep_limit(&ctl, &base_view(&s29, &sp, &lt0, 1))
                .expect("m29 retry"),
            OtherTimestepDecision::KeepGoing
        );
    }

    #[test]
    fn check_dlgt_change_caps_and_retries_against_ln_t_start() {
        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let ctl = OtherTimestepLimitControls {
            delta_lgt_limit: 1.0e-5,
            delta_lgt_hard_limit: 1.0e-4,
            delta_lgt_limit_min_lgt: 3.0,
            ..OtherTimestepLimitControls::default()
        };
        let lt0 = [4.0 * LN10];
        let s_cap = test_state(30, vec![(4.0 + 2.0e-5) * LN10]);
        match eval_other_timestep_limit(&ctl, &base_view(&s_cap, &sp, &lt0, 1))
            .expect("cap")
        {
            OtherTimestepDecision::Cap(cap) => {
                assert!((cap - 5.0e4).abs() <= 1.0e-6, "cap={cap}");
            }
            other => panic!("expected Cap, got {other:?}"),
        }
        let s_hard = test_state(30, vec![(4.0 + 2.0e-4) * LN10]);
        assert!(matches!(
            eval_other_timestep_limit(&ctl, &base_view(&s_hard, &sp, &lt0, 1))
                .expect("hard"),
            OtherTimestepDecision::Retry(msg) if msg.contains("check_dlgT_change")
        ));
        // Mismatched ln_t_start length must error loudly instead of skipping.
        let lt0_short = [4.0 * LN10, 4.0 * LN10];
        assert!(eval_other_timestep_limit(
            &ctl,
            &base_view(&s_hard, &sp, &lt0_short, 1)
        )
        .is_err());
    }

    #[test]
    fn check_delta_mdot_caps_and_retries() {
        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let ctl = OtherTimestepLimitControls {
            delta_mdot_limit: 1.0,
            delta_mdot_hard_limit: 5.0,
            ..OtherTimestepLimitControls::default()
        };
        let lt0 = [10.0];
        let s = test_state(35, vec![10.0]);
        let mut v = base_view(&s, &sp, &lt0, 1);
        v.mdot = 2.0e-3 * (M_SUN / YEAR);
        v.mdot_old = 0.0;
        // delta_mdot = 2e-3 / (1e-3 + 0.5 * 2e-3) = 1.0 -> KeepGoing
        assert_eq!(
            eval_other_timestep_limit(&ctl, &v).expect("keep"),
            OtherTimestepDecision::KeepGoing
        );
        v.mdot = 1.0e-2 * (M_SUN / YEAR);
        // delta_mdot = 1e-2 / (1e-3 + 0.5 * 1e-2) = 1.6667 -> Cap(6.0e4)
        match eval_other_timestep_limit(&ctl, &v).expect("cap") {
            OtherTimestepDecision::Cap(cap) => {
                assert!((cap - 6.0e4).abs() <= 1.0, "cap={cap}");
            }
            other => panic!("expected Cap, got {other:?}"),
        }
        let mut ctl_hard = ctl;
        ctl_hard.delta_mdot_hard_limit = 1.2;
        assert!(matches!(
            eval_other_timestep_limit(&ctl_hard, &v).expect("hard"),
            OtherTimestepDecision::Retry(msg) if msg.contains("delta_mdot_hard_limit")
        ));
    }
}
