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

use spyres_next_engine::state::{SpeciesMajor, State};

use crate::consts::LN10;
use crate::error::ToyError as StarError;
use crate::init_mod::StartOverrides;
use crate::report::{Report, ReportControls};
use crate::species::Species;

/// What a run needs to extend its network as MESA's `extend_net` does
/// ([`crate::StarConfig::extend_net`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AutoExtend {
    /// The three networks.
    pub nets: ExtendNet,
    /// MESA's `s% initial_z`: the metals of the abundances given to added
    /// species with `Z > 5` (`zfrac = initial_z / zsol`,
    /// `adjust_xyz.f90:281`).
    pub initial_z: f64,
    /// `&star_job adjust_abundances_for_new_isos` (`None`: MESA's default
    /// `.true.`): added species get solar-scaled abundances; otherwise zero
    /// (`adjust_xyz.f90:362-389`).
    pub adjust_abundances_for_new_isos: Option<bool>,
    /// `lgT_lo_for_set_new_abundances` and `lgT_hi_for_set_new_abundances`
    /// (`None`: MESA's defaults `5.2` and `5.5`): added light species
    /// (`Z <= 5`) are solar below the first and absent above the second.
    pub lgt_lo_hi: (Option<f64>, Option<f64>),
}

/// A network change made during a run.
#[derive(Debug, Clone, PartialEq)]
pub struct NetChange {
    /// The model after which the network changed.
    pub after_model: u64,
    /// Stellar age (`yr`) at the model where the network changed.
    pub star_age_yr: f64,
    /// The network before.
    pub from: String,
    /// The network after.
    pub to: String,
    /// The largest change, over cells and the element groups of
    /// `set_new_abundances` (`adjust_xyz.f90:296-341, 391-430`), of the
    /// group's summed mass fraction.
    pub max_group_change: f64,
    /// The next step before and after MESA's `dt_next / 5` (s).
    pub dt_next: (f64, f64),
    /// Wall time of the change (s): the new network's microphysics, the
    /// abundances and the new engine.
    pub wall_s: f64,
}

/// The mass fractions of `state` (species `source` of network
/// `source_net`) on the species `target`, as MESA's `change_net` gives
/// them (`star_change_to_new_net`, `adjust_xyz.f90:73-243`): species of
/// both networks keep their mass fractions, added ones get those of
/// `set_new_abundances` with its light-element ramp on `mlt_d`
/// ([`crate::init_mod::net_change_mlt_d`]), every element group keeps its
/// summed mass fraction, and `clean1` tidies each cell. The same code as
/// the change at the start of a run
/// ([`crate::init_mod::apply_net_change`]).
///
/// # Errors
///
/// As [`crate::init_mod::apply_net_change`].
pub fn change_net_abundances(
    state: &State,
    source: &Species,
    source_net: &str,
    target: &Species,
    mlt_d: &[f64],
    ax: &AutoExtend,
) -> Result<SpeciesMajor, StarError> {
    let ov = StartOverrides {
        net_change: true,
        adjust_abundances_for_new_isos: ax.adjust_abundances_for_new_isos,
        lgt_lo_for_set_new_abundances: ax.lgt_lo_hi.0,
        lgt_hi_for_set_new_abundances: ax.lgt_lo_hi.1,
        ..StartOverrides::default()
    };
    crate::init_mod::remap_species_major_for_net(
        &state.x,
        source.names(),
        source_net,
        target,
        &state.ln_t,
        mlt_d,
        ax.initial_z,
        &ov,
    )
}

/// The largest change over cells and element groups of the summed mass
/// fraction of each group between `old` (species `source`) and `new`
/// (species `target`); the groups are the charge numbers 0, 1, 2, 6, 7, 8,
/// 10, 12, 14, 16, 18, 20, 26 with 28, 27 and the rest, as in
/// `set_new_abundances`.
#[must_use]
pub fn max_group_change(
    old: &SpeciesMajor,
    source: &Species,
    new: &SpeciesMajor,
    target: &Species,
) -> f64 {
    let group = |z: f64| -> usize {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        match z.round() as u32 {
            0 => 0,
            1 => 1,
            2 => 2,
            6 => 3,
            7 => 4,
            8 => 5,
            10 => 6,
            12 => 7,
            14 => 8,
            16 => 9,
            18 => 10,
            20 => 11,
            26 | 28 => 12,
            27 => 13,
            _ => 14,
        }
    };
    let mut worst = 0.0_f64;
    for k in 0..old.n_zones() {
        let mut d = [0.0_f64; 15];
        for (j, &z) in source.z().iter().enumerate() {
            d[group(z)] -= old.get(j, k);
        }
        for (j, &z) in target.z().iter().enumerate() {
            d[group(z)] += new.get(j, k);
        }
        worst = d.iter().fold(worst, |w, v| w.max(v.abs()));
    }
    worst
}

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

impl Default for ExtendNet {
    fn default() -> Self {
        Self {
            h_he_net: "basic.net".to_owned(),
            co_net: "co_burn.net".to_owned(),
            adv_net: "approx21.net".to_owned(),
        }
    }
}

/// Once-per-star latch that emits a loud `NOT WIRED` warning on the first
/// accepted step where [`ExtendNet::next_net`] would switch networks.
#[derive(Debug, Clone)]
pub struct ExtendNetWarn {
    nets: ExtendNet,
    runner: &'static str,
    label: String,
    emitted: bool,
    message: Option<String>,
}

impl ExtendNetWarn {
    /// Creates a latched warning helper for `runner` and optional star `label`.
    #[must_use]
    pub fn new(
        nets: ExtendNet,
        runner: &'static str,
        label: impl Into<String>,
    ) -> Self {
        Self {
            nets,
            runner,
            label: label.into(),
            emitted: false,
            message: None,
        }
    }

    /// Evaluates [`ExtendNet::next_net`]; on the first trigger prints the
    /// warning line to `stderr`, retains it for `run.txt`, and returns it.
    pub fn check(
        &mut self,
        net: &str,
        state: &State,
        species: &Species,
        ctl: ReportControls,
        model: u64,
    ) -> Option<&str> {
        if self.emitted {
            return None;
        }
        let to = self.nets.next_net(net, state, species, ctl)?;
        let msg = if self.label.is_empty() {
            format!(
                "WARNING: model {model}: net would extend to {to}: NOT WIRED in {}",
                self.runner
            )
        } else {
            format!(
                "WARNING: {} model {model}: net would extend to {to}: NOT WIRED in {}",
                self.label, self.runner
            )
        };
        eprintln!("{msg}");
        self.emitted = true;
        self.message = Some(msg);
        self.message.as_deref()
    }

    /// The emitted warning line, if triggered (for `run.txt`).
    #[must_use]
    pub fn message(&self) -> Option<&str> {
        self.message.as_deref()
    }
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
        let to = self.successor(net)?;
        let hot_or_dense = |log_t: f64, log_rho: f64| {
            let log_t_max =
                state.ln_t.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                    / LN10;
            let log_rho_c =
                Report::new(state, species, &[], ctl).log_center_density();
            log_t_max > log_t || log_rho_c > log_rho
        };
        if net == self.co_net {
            return hot_or_dense(9.0, 9.0).then_some(to);
        }
        // On `h_he_net`: `eval_current_abundance` over the one cell `nz`
        // (`star_utils.f90:264-287`), `dm x / dm`.
        let c = state.n_zones() - 1;
        let at_centre = |j: usize| {
            let dm = state.dm[c];
            dm * state.x.get(j, c) / dm
        };
        if at_centre(species.h1) > TINY || at_centre(species.he4) > SMALL {
            return None;
        }
        hot_or_dense(8.3, 8.5).then_some(to)
    }

    /// The network `extend_net` would change `net` to: `co_net` after
    /// `h_he_net`, `adv_net` after `co_net`, none after `adv_net` or a
    /// network that is none of the three (`run_star_support.f90:1817-1846`;
    /// `adv_net` is tested first, so a network named twice takes the
    /// later role).
    #[must_use]
    pub fn successor(&self, net: &str) -> Option<&str> {
        if net == self.adv_net {
            None
        } else if net == self.co_net {
            Some(&self.adv_net)
        } else if net == self.h_he_net {
            Some(&self.co_net)
        } else {
            None
        }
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

    fn ax() -> AutoExtend {
        AutoExtend {
            nets: nets(),
            initial_z: 0.02,
            adjust_abundances_for_new_isos: None,
            lgt_lo_hi: (None, None),
        }
    }

    /// `n` cells with mass fractions `x` (by name) on `sp`, at `log T` 8.
    fn on(sp: &Species, x: &[(&str, f64)], n: usize) -> State {
        let mut xa = SpeciesMajor::zeros(sp.n(), n);
        for &(name, v) in x {
            let j = sp.index(name).unwrap();
            for k in 0..n {
                xa.set(j, k, v);
            }
        }
        State {
            dm: vec![1e30; n],
            ln_t: vec![8.0 * LN10; n],
            ln_rho: vec![0.0; n],
            ln_r: vec![20.0; n],
            lum: vec![1e33; n],
            x: xa,
            ..State::default()
        }
    }

    #[test]
    fn basic_to_co_burn_keeps_shared_species_and_gives_si28_the_clean1_floor() {
        // Dyadic mass fractions summing to 1 exactly, so `clean1`'s
        // division by the sum (1 + 3e-99 = 1 in f64) leaves them bit for
        // bit. si28 is added to an element group basic.net lacks: MESA
        // scales the group to its old total, zero (`adjust_xyz.f90:
        // 432-470`), and `clean1` raises it to 1e-99 (`net_eval.f90:
        // 840-842`), as it does h1 and he3 at zero.
        let basic = Species::of_net_name("basic.net").unwrap();
        let co = Species::of_net_name("co_burn.net").unwrap();
        let x = [
            ("he4", 0.5),
            ("c12", 0.25),
            ("o16", 0.125),
            ("n14", 0.0625),
            ("ne20", 0.031_25),
            ("mg24", 0.031_25),
        ];
        let st = on(&basic, &x, 3);
        let mlt_d = vec![0.0; 3];
        let new =
            change_net_abundances(&st, &basic, "basic.net", &co, &mlt_d, &ax())
                .unwrap();
        assert_eq!(new.n_species(), co.n());
        for k in 0..3 {
            for &(name, v) in &x {
                assert_eq!(
                    new.get(co.index(name).unwrap(), k).to_bits(),
                    v.to_bits()
                );
            }
            for name in ["h1", "he3", "si28"] {
                assert_eq!(
                    new.get(co.index(name).unwrap(), k),
                    1e-99,
                    "{name}"
                );
            }
        }
        assert!(max_group_change(&st.x, &basic, &new, &co) <= 1e-98);
    }

    #[test]
    fn co_burn_to_approx21_keeps_every_element_group_to_1e_12() {
        let co = Species::of_net_name("co_burn.net").unwrap();
        let a21 = Species::of_net_name("approx21.net").unwrap();
        let x = [
            ("c12", 0.4),
            ("o16", 0.55),
            ("ne20", 0.03),
            ("mg24", 0.01),
            ("si28", 0.009),
            ("he4", 0.001),
        ];
        let st = on(&co, &x, 4);
        let new = change_net_abundances(
            &st,
            &co,
            "co_burn.net",
            &a21,
            &[1e3; 4],
            &ax(),
        )
        .unwrap();
        assert_eq!(new.n_species(), a21.n());
        assert!(max_group_change(&st.x, &co, &new, &a21) <= 1e-12);
        for k in 0..4 {
            let sum: f64 = (0..a21.n()).map(|j| new.get(j, k)).sum();
            assert!((sum - 1.0).abs() <= 1e-15, "{sum}");
        }
    }

    #[test]
    fn extend_net_warn_fires_once_on_double_bh_trigger_and_stays_silent_below()
    {
        let ctl = ReportControls::default();
        // He-depleted hot-core state: log_center_T = 8.58, h1 = 0, he4 = 2e-5.
        let (st_hot, sp) =
            star([0.0, 2.0e-5, 1.0 - 2.0e-5], [6.0, 8.58], [2.0, 6.0]);
        let mut w_bin =
            ExtendNetWarn::new(ExtendNet::default(), "binary_run", "star 1");
        let first = w_bin
            .check("basic.net", &st_hot, &sp, ctl, 42)
            .expect("should fire on He-depleted hot-core trigger")
            .to_owned();
        assert!(
            first.contains(
                "net would extend to co_burn.net: NOT WIRED in binary_run"
            ),
            "unexpected message: {first}"
        );
        assert!(first.contains("star 1"), "missing label: {first}");
        // Once-per-star latch: second call must return None.
        assert!(w_bin.check("basic.net", &st_hot, &sp, ctl, 43).is_none());
        assert_eq!(w_bin.message(), Some(first.as_str()));

        // astero_run (empty label) format check.
        let mut w_ast =
            ExtendNetWarn::new(ExtendNet::default(), "astero_run", "");
        let msg_ast = w_ast
            .check("basic.net", &st_hot, &sp, ctl, 7)
            .expect("astero trigger")
            .to_owned();
        assert!(
            msg_ast.contains(
                "net would extend to co_burn.net: NOT WIRED in astero_run"
            ),
            "unexpected astero message: {msg_ast}"
        );

        // Non-trigger state (log_center_T = 7.6): must stay silent.
        let (st_cool, _) =
            star([0.0, 2.0e-5, 1.0 - 2.0e-5], [6.0, 7.6], [2.0, 6.0]);
        let mut w_silent =
            ExtendNetWarn::new(ExtendNet::default(), "binary_run", "star 2");
        assert!(w_silent.check("basic.net", &st_cool, &sp, ctl, 1).is_none());
        assert!(w_silent.message().is_none());
    }
}
