// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's automatic network extension (`&star_job auto_extend_net`,
//! default `.true.`; `star/job/run_star_support.f90:579-582, 1804-1886`).
//!
//! Before each step MESA's `before_step_loop` calls `extend_net`, which
//! changes a run on `h_he_net` to `co_net` once the centre has run out of
//! hydrogen and helium and is hot or dense, and a run on `co_net` to
//! `adv_net` once it is hotter or denser still. [`ExtendNet::next_net`]
//! is that decision, on the state of the last accepted step (the state
//! MESA's `before_step_loop` sees).

use spyres_next_engine::state::State;

use crate::consts::LN10;
use crate::report::{Report, ReportControls};
use crate::species::Species;

/// The three networks of `extend_net` (`&star_job h_he_net`, `co_net`,
/// `adv_net`; `star_job.defaults:2491-2494`: `'basic.net'`,
/// `'co_burn.net'`, `'approx21.net'`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtendNet {
    /// `h_he_net`.
    pub h_he_net: String,
    /// `co_net`.
    pub co_net: String,
    /// `adv_net`.
    pub adv_net: String,
}

/// `tiny` and `small` of `extend_net` (`run_star_support.f90:1808`): the
/// largest central X(h1) and X(he4) at which `h_he_net` is extended.
const TINY: f64 = 1e-10;
const SMALL: f64 = 1e-2;

impl ExtendNet {
    /// The network `extend_net` changes a run on network `net` to, before
    /// the step that follows `state` (species `species`; `ctl` gives
    /// `center_avg_value_dq`), or `None` when it keeps `net`
    /// (`run_star_support.f90:1817-1846`):
    ///
    /// - on `adv_net`, or a network that is none of the three: `None`;
    /// - on `co_net`: `adv_net` when `log_max_temperature > 9` or
    ///   `log_center_density > 9`;
    /// - on `h_he_net`: `co_net` when the central cell has X(h1) <= 1e-10
    ///   and X(he4) <= 1e-2 (`current_abundance_at_point(.., nz, ..)`,
    ///   `star_lib.f90:1935-1943`) and `log_max_temperature > 8.3` or
    ///   `log_center_density > 8.5`.
    ///
    /// `log_max_temperature` is `maxval(lnT)/ln10` and
    /// `log_center_density` is `center_value(lnd)/ln10`
    /// (`report.f90:173-174`).
    #[must_use]
    pub fn next_net(
        &self,
        net: &str,
        state: &State,
        species: &Species,
        ctl: ReportControls,
    ) -> Option<&str> {
        if net == self.adv_net {
            return None;
        }
        let hot_or_dense = |log_t: f64, log_rho: f64| {
            let log_t_max =
                state.ln_t.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                    / LN10;
            let log_rho_c =
                Report::new(state, species, &[], ctl).log_center_density();
            log_t_max > log_t || log_rho_c > log_rho
        };
        if net == self.co_net {
            return hot_or_dense(9.0, 9.0).then_some(self.adv_net.as_str());
        }
        if net == self.h_he_net {
            // `eval_current_abundance` over the one cell `nz`
            // (`star_utils.f90:264-287`): `dm x / dm`.
            let c = state.n_zones() - 1;
            let at_centre = |j: usize| {
                let dm = state.dm[c];
                dm * state.x.get(j, c) / dm
            };
            if at_centre(species.h1) > TINY || at_centre(species.he4) > SMALL {
                return None;
            }
            return hot_or_dense(8.3, 8.5).then_some(self.co_net.as_str());
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_next_engine::state::SpeciesMajor;

    fn nets() -> ExtendNet {
        ExtendNet {
            h_he_net: "basic.net".to_owned(),
            co_net: "co_burn.net".to_owned(),
            adv_net: "approx21.net".to_owned(),
        }
    }

    /// Two cells (surface first), species h1, he4, c12; `xc` the central
    /// mass fractions, `log_t` and `log_rho` per cell.
    fn star(
        xc: [f64; 3],
        log_t: [f64; 2],
        log_rho: [f64; 2],
    ) -> (State, Species) {
        let sp = Species::new(
            vec!["h1".into(), "he4".into(), "c12".into()],
            vec![1.0, 4.0, 12.0],
            vec![1.0, 2.0, 6.0],
        )
        .unwrap();
        let mut x = SpeciesMajor::zeros(3, 2);
        for (j, v) in [0.7, 0.28, 0.02].into_iter().enumerate() {
            x.set(j, 0, v);
        }
        for (j, v) in xc.into_iter().enumerate() {
            x.set(j, 1, v);
        }
        let s = State {
            dm: vec![1e33, 1e30],
            ln_t: log_t.iter().map(|v| v * LN10).collect(),
            ln_rho: log_rho.iter().map(|v| v * LN10).collect(),
            ln_r: vec![25.0, 20.0],
            lum: vec![1e33, 1e30],
            x,
            ..State::default()
        };
        (s, sp)
    }

    #[test]
    fn h_he_net_extends_to_co_net_only_without_central_h_and_he_and_when_hot_or_dense(
    ) {
        let n = nets();
        let ctl = ReportControls::default();
        // Hot centre, h1 and he4 gone: extended.
        let (s, sp) = star([0.0, 1e-2, 0.99], [7.0, 8.31], [1.0, 6.0]);
        assert_eq!(n.next_net("basic.net", &s, &sp, ctl), Some("co_burn.net"));
        // Dense but cool centre: extended (`log_center_density > 8.5`).
        let (s, sp) = star([0.0, 0.0, 1.0], [7.0, 8.0], [1.0, 8.51]);
        assert_eq!(n.next_net("basic.net", &s, &sp, ctl), Some("co_burn.net"));
        // Neither hot nor dense enough: kept.
        let (s, sp) = star([0.0, 0.0, 1.0], [7.0, 8.29], [1.0, 8.49]);
        assert_eq!(n.next_net("basic.net", &s, &sp, ctl), None);
        // Helium left at the centre (X(he4) > 1e-2): kept.
        let (s, sp) = star([0.0, 0.011, 0.989], [7.0, 8.5], [1.0, 9.0]);
        assert_eq!(n.next_net("basic.net", &s, &sp, ctl), None);
        // Hydrogen left at the centre (X(h1) > 1e-10): kept.
        let (s, sp) = star([2e-10, 0.0, 1.0], [7.0, 8.5], [1.0, 9.0]);
        assert_eq!(n.next_net("basic.net", &s, &sp, ctl), None);
    }

    #[test]
    fn co_net_extends_to_adv_net_above_1e9_k_or_1e9_g_cm3_and_adv_net_never_extends(
    ) {
        let n = nets();
        let ctl = ReportControls::default();
        // The hottest cell need not be the centre (`maxval(lnT)`).
        let (s, sp) = star([0.7, 0.28, 0.02], [9.01, 8.0], [1.0, 6.0]);
        assert_eq!(
            n.next_net("co_burn.net", &s, &sp, ctl),
            Some("approx21.net")
        );
        let (s, sp) = star([0.7, 0.28, 0.02], [8.0, 8.0], [1.0, 9.01]);
        assert_eq!(
            n.next_net("co_burn.net", &s, &sp, ctl),
            Some("approx21.net")
        );
        let (s, sp) = star([0.7, 0.28, 0.02], [8.0, 8.99], [1.0, 8.99]);
        assert_eq!(n.next_net("co_burn.net", &s, &sp, ctl), None);
        let (s, sp) = star([0.0, 0.0, 1.0], [9.5, 9.5], [1.0, 10.0]);
        assert_eq!(n.next_net("approx21.net", &s, &sp, ctl), None);
        assert_eq!(n.next_net("mesa_49.net", &s, &sp, ctl), None);
    }
}
