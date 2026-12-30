// SPDX-License-Identifier: GPL-3.0-or-later
//! The screening stage of a network, compiled: which reactions use which
//! unique charge pairs, the branch combinations by index, and the
//! low-temperature cut. Replaces the frozen `screen_net` (with
//! `set_combo_screen_rates`) for any network, `approx21` included.

use spyres_chem::NuclideCatalog;
use spyres_const::{LN10, PI};
use spyres_math::{cospi, sinpi};
use spyres_net::types::{ICO55, ICO57, IH2};
use spyres_net::NetGeneralInfo;

use crate::math::NetMath;
use crate::net::CompileError;
use crate::screen::{
    chugunov_h0, chugunov_pair, extended_h0, extended_pair, PairConst,
    PairScreen, ZonePlasma,
};

const IH1: usize = 2;

/// Which derivatives the compiled network returns (#2228).
///
/// `Consistent` (the default) returns the derivatives of the computed
/// values. `Frozen` reproduces the frozen engine and MESA `26.4.1`, and
/// exists only for the comparison tests: it leaves out the derivative of
/// the pp-chain branching fraction (`net/private/net_screen.f90:359-365`)
/// and keeps the inconsistent T derivative of the low-T cut blend
/// (`net/private/net_screen.f90:142-143`, deferred #1228). Both
/// differences are departures from MESA for the project lead's list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Semantics {
    /// Derivatives of the computed values.
    #[default]
    Consistent,
    /// MESA `26.4.1` derivatives, for comparison tests only.
    Frozen,
}

/// How a reaction is screened.
#[derive(Debug, Clone, Copy)]
enum Spec {
    /// No screening isotopes: the raw rate is copied, never cut.
    Copy,
    /// Product of `n` pair factors (`n = 0` means unscreened); `cut` when the
    /// frozen code would return zero below `log_tcut_lo`.
    Pairs { p: [usize; 2], n: usize, cut: bool },
}

#[derive(Debug, Clone, Copy)]
struct Branch {
    start: usize,
    pg: usize,
    pa: usize,
    with_pg: Option<usize>,
    with_pa: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct PpSplit {
    pp2: usize,
    pp3: usize,
    rate_ii: usize,
    rate_iii: usize,
    ih1: usize,
}

/// Compiled screening stage.
#[derive(Debug, Clone)]
pub struct ScreenPlan {
    nr: usize,
    pairs: Vec<PairConst>,
    spec: Vec<Spec>,
    pp: Option<PpSplit>,
    branches: Vec<Branch>,
    tcut_active: bool,
    nonweak: Vec<bool>,
    log_tcut_lo: f64,
    log_tcut_lim: f64,
    /// `max_safe_logT_for_rates`: rates are taken at this `log10 T` above
    /// it, with no temperature derivative
    /// (`rates/private/rates_support.f90:96-100, 135-137`).
    max_safe_logt: f64,
    semantics: Semantics,
    /// Reactions with at least one pair factor.
    pub n_screened: usize,
    /// The reactions that read each pair (#2228).
    pair_users: Vec<Vec<usize>>,
    /// Pairs read only by zero rates are left unevaluated (#2228).
    skip_zero_pairs: bool,
    /// When `true`, skips plasma screening (`F_sc = 1`, zero derivatives;
    /// matches `other_screening` returning `screen = 1`).
    no_screening: bool,
    /// Screening prescription evaluated by this plan.
    screening_mode: spyres_rates::ScreeningMode,
}

/// Buffers of the screening stage.
#[derive(Debug, Clone)]
pub struct ScreenBuf {
    /// Screened rates and their T and rho partials.
    pub rs: Vec<f64>,
    /// d rs / dT.
    pub rs_t: Vec<f64>,
    /// d rs / drho.
    pub rs_r: Vec<f64>,
    /// `d rs[pp2] / d Y_h1` from the pp-chain branching fraction (`Consistent`
    /// only; `rs[pp3]` has the opposite derivative). Zero without the split.
    pub pp_dy: f64,
    ps: Vec<PairScreen>,
    pexp: Vec<f64>,
}

fn err<T>(s: impl Into<String>) -> Result<T, CompileError> {
    Err(CompileError(s.into()))
}

impl ScreenPlan {
    /// Screening prescription actually compiled and evaluated by this plan
    /// (`screen_plan.rs` evaluates `screening_mode` unless
    /// `set_no_screening(true)`).
    #[must_use]
    pub const fn screening_mode(&self) -> spyres_rates::ScreeningMode {
        if self.no_screening {
            spyres_rates::ScreeningMode::NoScreening
        } else {
            self.screening_mode
        }
    }

    /// Compiles the screening of the first `g.num_reactions` reactions.
    ///
    /// # Errors
    /// Where the frozen stage itself stops (unknown isotopes, `n + n + A`,
    /// missing branch reactions).
    #[allow(clippy::too_many_lines)]
    pub fn compile<P: NetMath>(
        g: &NetGeneralInfo,
    ) -> Result<Self, CompileError> {
        Self::compile_with::<P>(g, Semantics::Consistent)
    }

    /// As [`ScreenPlan::compile`] with the given derivative semantics.
    ///
    /// # Errors
    /// As [`ScreenPlan::compile`].
    pub fn compile_with<P: NetMath>(
        g: &NetGeneralInfo,
        semantics: Semantics,
    ) -> Result<Self, CompileError> {
        Self::compile_with_mode::<P>(
            g,
            semantics,
            spyres_rates::ScreeningMode::Chugunov,
        )
    }

    /// As [`ScreenPlan::compile_with`] for the given screening mode
    /// (`Chugunov` or `Extended`).
    ///
    /// # Errors
    /// On an unsupported screening mode or where [`ScreenPlan::compile`] fails.
    #[allow(clippy::too_many_lines)]
    pub fn compile_with_mode<P: NetMath>(
        g: &NetGeneralInfo,
        semantics: Semantics,
        screening_mode: spyres_rates::ScreeningMode,
    ) -> Result<Self, CompileError> {
        if !matches!(
            screening_mode,
            spyres_rates::ScreeningMode::Chugunov
                | spyres_rates::ScreeningMode::Extended
        ) {
            return err(format!(
                "unsupported screening mode {screening_mode:?} in ScreenPlan \
                 (supported: Chugunov, Extended)"
            ));
        }
        let cat = NuclideCatalog::builtin_ref();
        let nr = g.num_reactions;
        let za_of = |cid: usize| -> Result<(f64, f64), CompileError> {
            let e = cat
                .get_by_id(cid)
                .ok_or_else(|| CompileError(format!("cid {cid}")))?;
            Ok((e.z as f64, e.z_plus_n as f64))
        };
        let net_iso = |cid: usize| g.net_iso.get(cid).copied().unwrap_or(0);
        // `net_screen.f90:181-190`: approx21 leaves pairs with an isotope
        // outside the net unscreened, except the listed ones.
        let skip21 = |c1: usize, c2: usize| -> bool {
            c1 > 0
                && c2 > 0
                && (net_iso(c1) == 0 || net_iso(c2) == 0)
                && g.doing_approx21
                && !(c1 == ICO55
                    || c1 == ICO57
                    || c2 == ICO55
                    || c2 == ICO57
                    || c2 == IH2)
        };
        let is_ext = screening_mode == spyres_rates::ScreeningMode::Extended;
        let mut pairs: Vec<PairConst> = Vec::new();
        let mut pair_id = |a1: f64, z1: f64, a2: f64, z2: f64| -> usize {
            let (ma, za, mb, zb) = if z1 < z2 || (z1 == z2 && a1 <= a2) {
                (a1, z1, a2, z2)
            } else {
                (a2, z2, a1, z1)
            };
            if is_ext {
                if let Some(k) = pairs.iter().position(|p| {
                    p.z1 == za && p.z2 == zb && p.a1 == ma && p.a2 == mb
                }) {
                    return k;
                }
                pairs.push(PairConst::new_extended::<P>(ma, za, mb, zb));
            } else {
                if let Some(k) =
                    pairs.iter().position(|p| p.z1 == za && p.z2 == zb)
                {
                    return k;
                }
                pairs.push(PairConst::new::<P>(za, zb));
            }
            pairs.len() - 1
        };
        // One pair call: (factor id if screened, contributes-cut flag).
        let mut factor = |c1: usize,
                          a1: f64,
                          z1: f64,
                          c2: usize,
                          a2: f64,
                          z2: f64|
         -> (Option<usize>, bool) {
            if skip21(c1, c2) {
                (None, false)
            } else if z1 <= 0.0 || z2 <= 0.0 {
                (None, true)
            } else {
                (Some(pair_id(a1, z1, a2, z2)), true)
            }
        };
        let mut spec = Vec::with_capacity(nr);
        let mut n_screened = 0;
        for i in 0..nr {
            let rx = &g.reactions[i];
            if rx.id == 0 {
                return err(format!("reaction {} has id 0", rx.name));
            }
            let s = rx.screening_isos;
            let mut fs: Vec<(Option<usize>, bool)> = Vec::new();
            let sp = if s[2] > 0 {
                let (mut i1, mut i2, mut i3) =
                    (s[0] as usize, s[1] as usize, s[2] as usize);
                let (mut z1, mut a1) = za_of(i1)?;
                let (mut z2, mut a2) = za_of(i2)?;
                let (mut z3, mut a3) = za_of(i3)?;
                if z2 == 0.0 {
                    if z1 == 0.0 {
                        return err(format!(
                            "n + n + A screening in {} leaves the rate unset",
                            rx.name
                        ));
                    }
                    std::mem::swap(&mut i1, &mut i2);
                    std::mem::swap(&mut z1, &mut z2);
                    std::mem::swap(&mut a1, &mut a2);
                }
                if z3 == 0.0 {
                    std::mem::swap(&mut i1, &mut i3);
                    std::mem::swap(&mut z1, &mut z3);
                    std::mem::swap(&mut a1, &mut a3);
                }
                let _ = i1;
                fs.push(factor(i2, a2, z2, i3, a3, z3));
                if z1 != 0.0 {
                    fs.push(factor(i1, a1, z1, 0, a2 + a3, z2 + z3));
                }
                true
            } else if s[1] > 0 {
                let (z1, a1) = za_of(s[0] as usize)?;
                let (z2, a2) = za_of(s[1] as usize)?;
                fs.push(factor(s[0] as usize, a1, z1, s[1] as usize, a2, z2));
                true
            } else {
                false
            };
            if !sp {
                spec.push(Spec::Copy);
                continue;
            }
            let mut p = [0usize; 2];
            let mut n = 0;
            let mut cut = false;
            // Frozen product order: sc1 * sc2 (outer pair first) — values
            // commute; order only affects rounding.
            for (f, c) in fs.iter().rev() {
                cut |= *c;
                if let Some(k) = f {
                    p[n] = *k;
                    n += 1;
                }
            }
            if n > 0 {
                n_screened += 1;
            }
            spec.push(Spec::Pairs { p, n, cut });
        }

        let rtab = |name: &str| g.reaction_index_by_name(name).unwrap_or(0);
        let mut pp = None;
        let (i_pp2, i_pp3) = (rtab("r34_pp2"), rtab("r34_pp3"));
        if i_pp2 != 0 && i_pp3 != 0 {
            let rate_ii = [rtab("r_be7_wk_li7"), rtab("rbe7ec_li7_aux")]
                .into_iter()
                .find(|&k| k != 0);
            let rate_iii = [rtab("r_be7_pg_b8"), rtab("rbe7pg_b8_aux")]
                .into_iter()
                .find(|&k| k != 0);
            let (Some(rate_ii), Some(rate_iii)) = (rate_ii, rate_iii) else {
                return err("pp split without its be7 rates");
            };
            let ih1 = net_iso(IH1);
            if ih1 == 0 {
                return err("pp split without h1");
            }
            pp = Some(PpSplit {
                pp2: i_pp2 - 1,
                pp3: i_pp3 - 1,
                rate_ii: rate_ii - 1,
                rate_iii: rate_iii - 1,
                ih1: ih1 - 1,
            });
        }
        let mut branches = Vec::new();
        let mut add = |start: usize,
                       pg: usize,
                       pa: usize,
                       wpg: usize,
                       wpa: usize|
         -> Result<(), CompileError> {
            if start == 0 || pg == 0 || pa == 0 {
                return err("rate_for_pg_pa_branches with a missing reaction");
            }
            branches.push(Branch {
                start: start - 1,
                pg: pg - 1,
                pa: pa - 1,
                with_pg: (wpg != 0).then(|| wpg - 1),
                with_pa: (wpa != 0).then(|| wpa - 1),
            });
            Ok(())
        };
        if rtab("rn14_to_c12") != 0 {
            add(
                rtab("rn14pg_aux"),
                rtab("rn15pg_aux"),
                rtab("rn15pa_aux"),
                0,
                rtab("rn14_to_c12"),
            )?;
        }
        if rtab("rn14_to_o16") != 0 {
            add(
                rtab("rn14pg_aux"),
                rtab("rn15pg_aux"),
                rtab("rn15pa_aux"),
                rtab("rn14_to_o16"),
                0,
            )?;
        }
        if rtab("r1616ppa") != 0 {
            add(
                rtab("r1616p_aux"),
                rtab("rp31pg_aux"),
                rtab("rp31pa_aux"),
                0,
                rtab("r1616ppa"),
            )?;
        }
        if rtab("r1616ppg") != 0 {
            add(
                rtab("r1616p_aux"),
                rtab("rp31pg_aux"),
                rtab("rp31pa_aux"),
                rtab("r1616ppg"),
                0,
            )?;
        }
        let gid = |name: &str| {
            crate::store::catalog_reaction_id(g, name).unwrap_or(0)
        };
        for (start, pgn, pan, w) in ALPHA_AP {
            if gid(start) != 0 && rtab(w) != 0 {
                add(rtab(start), rtab(pgn), rtab(pan), rtab(w), 0)?;
            }
        }
        for (start, pgn, pan, w) in ALPHA_GP {
            if gid(start) != 0 && rtab(w) != 0 {
                add(rtab(start), rtab(pgn), rtab(pan), 0, rtab(w))?;
            }
        }
        let nrattab = spyres_net::rate_cache::global_logttab().len();
        let mut pair_users = vec![Vec::new(); pairs.len()];
        for (i, sp) in spec.iter().enumerate() {
            if let Spec::Pairs { p, n, .. } = *sp {
                for &k in &p[..n] {
                    pair_users[k].push(i);
                }
            }
        }
        Ok(Self {
            nr,
            pairs,
            spec,
            pp,
            branches,
            tcut_active: nrattab > 1,
            nonweak: (0..nr).map(|i| g.weak_reaction_index[i] == 0).collect(),
            log_tcut_lo: g.log_tcut_lo,
            log_tcut_lim: g.log_tcut_lim,
            max_safe_logt: g.max_safe_logt_for_rates,
            semantics,
            n_screened,
            pair_users,
            skip_zero_pairs: true,
            no_screening: false,
            screening_mode,
        })
    }

    /// Sets the strong-rate cut: strong rates are zero for `log10 T <=
    /// lo` and taper smoothly up to `lim`, MESA's `net_set_logTcut`
    /// (`net/public/net_def.f90:595-606`). A star passes its controls
    /// `net_logTcut_lo` and `net_logTcut_lim` unconditionally
    /// (`star/private/net.f90:741`); at their default `-1` no physical
    /// temperature is cut. The compiled default is the network's own,
    /// `rattab_tlo` and `rattab_tlo + 0.1` (`net_def.f90:402-403`).
    pub fn set_log_tcut(&mut self, lo: f64, lim: f64) {
        self.log_tcut_lo = lo;
        self.log_tcut_lim = lim;
    }

    /// The strong-rate cut `(lo, lim)` in `log10 T`
    /// ([`ScreenPlan::set_log_tcut`]).
    #[must_use]
    pub fn log_tcut(&self) -> (f64, f64) {
        (self.log_tcut_lo, self.log_tcut_lim)
    }

    /// Sets `max_safe_logT_for_rates`, which MESA's star sets for every
    /// rate evaluation (`star/job/run_star_support.f90:1549-1550`,
    /// `rates/public/rates_lib.f90:98-106`); the network's own value
    /// (MESA's default, 10) applies without a call.
    pub fn set_max_safe_logt(&mut self, v: f64) {
        self.max_safe_logt = v;
    }

    /// `max_safe_logT_for_rates` ([`ScreenPlan::set_max_safe_logt`]).
    #[must_use]
    pub fn max_safe_logt(&self) -> f64 {
        self.max_safe_logt
    }

    /// `(pp2, pp3, h1)` reaction and species indices of the pp-chain split.
    #[must_use]
    pub fn pp_split(&self) -> Option<(usize, usize, usize)> {
        self.pp.map(|p| (p.pp2, p.pp3, p.ih1))
    }

    /// The derivative semantics.
    #[must_use]
    pub fn semantics(&self) -> Semantics {
        self.semantics
    }

    /// Unique pairs.
    #[must_use]
    pub fn pairs(&self) -> &[PairConst] {
        &self.pairs
    }

    /// Fresh buffers.
    #[must_use]
    pub fn buf(&self) -> ScreenBuf {
        ScreenBuf {
            rs: vec![0.0; self.nr],
            rs_t: vec![0.0; self.nr],
            rs_r: vec![0.0; self.nr],
            pp_dy: 0.0,
            ps: vec![PairScreen::default(); self.pairs.len()],
            pexp: vec![0.0; self.pairs.len()],
        }
    }

    /// Leaves pairs read only by zero rates unevaluated (`true`, the
    /// default; #2228) or evaluates every pair.
    pub fn set_skip_zero_pairs(&mut self, on: bool) {
        self.skip_zero_pairs = on;
    }

    /// Disables plasma screening (`F_sc = 1`, zero partials) when `on`.
    pub fn set_no_screening(&mut self, on: bool) {
        self.no_screening = on;
    }

    /// The screened rates `b.rs` of [`ScreenPlan::apply`] alone, the same
    /// bits, for a right-hand side that reads no `T` or `rho` partial:
    /// `b.rs_t`, `b.rs_r` and `b.pp_dy` are left as they were, and `raw`
    /// is the raw rates only. Every value `apply` forms is formed here by
    /// the same operations. A pair whose users all have a `+0.0` rate is
    /// skipped where it is sure to be finite, as `apply` skips it when
    /// their partials are `+0.0` too: the screened rate is `+0.0 * sc`,
    /// `+0.0` for any finite `sc`, whichever factor `sc` holds.
    ///
    /// # Errors
    /// As [`ScreenPlan::apply`].
    #[allow(clippy::too_many_arguments)]
    pub fn apply_values<P: NetMath>(
        &self,
        b: &mut ScreenBuf,
        raw: &[f64],
        y: &[f64],
        t: f64,
        log_t: f64,
        rho: f64,
        abar: f64,
        zbar: f64,
    ) -> Result<(), CompileError> {
        self.apply_values_with_z2bar::<P>(
            b, raw, y, t, log_t, rho, abar, zbar, 0.0,
        )
    }

    /// As [`ScreenPlan::apply_values`], supplying `z2bar` for
    /// `ScreeningMode::Extended`.
    ///
    /// # Errors
    /// As [`ScreenPlan::apply`].
    #[allow(clippy::too_many_arguments)]
    pub fn apply_values_with_z2bar<P: NetMath>(
        &self,
        b: &mut ScreenBuf,
        raw: &[f64],
        y: &[f64],
        t: f64,
        log_t: f64,
        rho: f64,
        abar: f64,
        zbar: f64,
        z2bar: f64,
    ) -> Result<(), CompileError> {
        let below_lo = log_t < self.log_tcut_lo;
        if self.no_screening {
            for i in 0..self.nr {
                b.rs[i] = match self.spec[i] {
                    Spec::Pairs { cut: true, .. } if below_lo => 0.0,
                    _ => raw[i],
                };
            }
        } else {
            if !below_lo {
                if self.screening_mode == spyres_rates::ScreeningMode::Extended
                {
                    for (k, pc) in self.pairs.iter().enumerate() {
                        if self.skip_zero_pairs
                            && self.pair_users[k]
                                .iter()
                                .all(|i| raw[*i].to_bits() == 0)
                        {
                            b.pexp[k] = 1.0;
                            continue;
                        }
                        b.pexp[k] =
                            P::exp(extended_h0(t, rho, abar, zbar, z2bar, pc));
                    }
                } else {
                    let zp = ZonePlasma::new::<P>(t, rho, abar, zbar);
                    for (k, pc) in self.pairs.iter().enumerate() {
                        if self.skip_zero_pairs
                            && self.pair_users[k]
                                .iter()
                                .all(|i| raw[*i].to_bits() == 0)
                            && zp.pair_is_finite(pc)
                        {
                            b.pexp[k] = 1.0;
                            continue;
                        }
                        b.pexp[k] = P::exp(chugunov_h0::<P>(&zp, pc));
                    }
                }
            }
            for i in 0..self.nr {
                let r = raw[i];
                match self.spec[i] {
                    Spec::Pairs { cut: true, .. } if below_lo => b.rs[i] = 0.0,
                    Spec::Copy | Spec::Pairs { n: 0, .. } => b.rs[i] = r,
                    Spec::Pairs { p, n, .. } => {
                        let mut sc = b.pexp[p[0]];
                        if n == 2 {
                            sc *= b.pexp[p[1]];
                        }
                        b.rs[i] = r * sc;
                    }
                }
            }
        }
        if let Some(pp) = self.pp {
            if b.rs[pp.pp2] != b.rs[pp.pp3] {
                return err("r34_pp2 and r34_pp3 screened rates differ before branching");
            }
            let r2 = b.rs[pp.rate_ii];
            let r3 = y[pp.ih1] * b.rs[pp.rate_iii];
            let rsum = r2 + r3;
            let f2 = if rsum < 1.0e-50 { 0.5 } else { r2 / rsum };
            let f3 = 1.0 - f2;
            let r0 = b.rs[pp.pp2];
            b.rs[pp.pp2] = f2 * r0;
            b.rs[pp.pp3] = f3 * r0;
        }
        for br in &self.branches {
            let mut pg = raw[br.pg];
            let mut pa = raw[br.pa];
            if pg + pa < 1.0e-99 {
                pg = 1.0;
                pa = 1.0;
            }
            let s = pg + pa;
            let pg_frac = pg / s;
            let pa_frac = 1.0 - pg_frac;
            let r = b.rs[br.start];
            if let Some(k) = br.with_pg {
                b.rs[k] = r * pg_frac;
            }
            if let Some(k) = br.with_pa {
                b.rs[k] = r * pa_frac;
            }
        }
        if self.tcut_active
            && (log_t < self.log_tcut_lim || log_t <= self.log_tcut_lo)
        {
            if log_t <= self.log_tcut_lo {
                for i in 0..self.nr {
                    if self.nonweak[i] {
                        b.rs[i] = 0.0;
                    }
                }
            } else {
                let span = self.log_tcut_lim - self.log_tcut_lo;
                let f = (log_t - self.log_tcut_lo) / span;
                let tf = 0.5 * (1.0 - cospi(f * f));
                for i in 0..self.nr {
                    if self.nonweak[i] {
                        b.rs[i] *= tf;
                    }
                }
            }
        }
        Ok(())
    }

    /// Screens `raw` into `b` (frozen `screen_net` semantics), `y` molar
    /// abundances, `t` (K) and `log_t` after the rate-table floor.
    ///
    /// # Errors
    /// When the pp-II and pp-III rates differ before the split (as frozen).
    #[allow(clippy::too_many_arguments)]
    pub fn apply<P: NetMath>(
        &self,
        b: &mut ScreenBuf,
        raw: (&[f64], &[f64], &[f64]),
        y: &[f64],
        t: f64,
        log_t: f64,
        rho: f64,
        abar: f64,
        zbar: f64,
    ) -> Result<(), CompileError> {
        self.apply_with_z2bar::<P>(b, raw, y, t, log_t, rho, abar, zbar, 0.0)
    }

    /// As [`ScreenPlan::apply`], supplying `z2bar` for
    /// `ScreeningMode::Extended`.
    ///
    /// # Errors
    /// As [`ScreenPlan::apply`].
    #[allow(clippy::too_many_arguments)]
    pub fn apply_with_z2bar<P: NetMath>(
        &self,
        b: &mut ScreenBuf,
        raw: (&[f64], &[f64], &[f64]),
        y: &[f64],
        t: f64,
        log_t: f64,
        rho: f64,
        abar: f64,
        zbar: f64,
        z2bar: f64,
    ) -> Result<(), CompileError> {
        let (raw, raw_t, raw_r) = raw;
        let below_lo = log_t < self.log_tcut_lo;
        if self.no_screening {
            for i in 0..self.nr {
                match self.spec[i] {
                    Spec::Pairs { cut: true, .. } if below_lo => {
                        b.rs[i] = 0.0;
                        b.rs_t[i] = 0.0;
                        b.rs_r[i] = 0.0;
                    }
                    _ => {
                        b.rs[i] = raw[i];
                        b.rs_t[i] = raw_t[i];
                        b.rs_r[i] = raw_r[i];
                    }
                }
            }
        } else {
            if !below_lo {
                let zero = |i: &usize| {
                    raw[*i].to_bits() == 0
                        && raw_t[*i].to_bits() == 0
                        && raw_r[*i].to_bits() == 0
                };
                if self.screening_mode == spyres_rates::ScreeningMode::Extended
                {
                    for (k, pc) in self.pairs.iter().enumerate() {
                        if self.skip_zero_pairs
                            && self.pair_users[k].iter().all(zero)
                        {
                            b.ps[k] = PairScreen::default();
                            b.pexp[k] = 1.0;
                            continue;
                        }
                        let s = extended_pair(t, rho, abar, zbar, z2bar, pc);
                        b.ps[k] = s;
                        b.pexp[k] = P::exp(s.h0);
                    }
                } else {
                    let zp = ZonePlasma::new::<P>(t, rho, abar, zbar);
                    for (k, pc) in self.pairs.iter().enumerate() {
                        // A pair read only by rates that are `+0.0` with `+0.0`
                        // partials leaves them `+0.0` whatever its finite factor
                        // (`+0 * sc`, `+0 * sc + (+-0)`), so it is not evaluated
                        // where it is sure to be finite (#2228).
                        if self.skip_zero_pairs
                            && self.pair_users[k].iter().all(zero)
                            && zp.pair_is_finite(pc)
                        {
                            b.ps[k] = PairScreen::default();
                            b.pexp[k] = 1.0;
                            continue;
                        }
                        let s = chugunov_pair::<P>(&zp, pc);
                        b.ps[k] = s;
                        b.pexp[k] = P::exp(s.h0);
                    }
                }
            }
            let (inv_t, inv_rho) = (1.0 / t, 1.0 / rho);
            for i in 0..self.nr {
                let (r, rt, rr) = (raw[i], raw_t[i], raw_r[i]);
                match self.spec[i] {
                    Spec::Pairs { cut: true, .. } if below_lo => {
                        b.rs[i] = 0.0;
                        b.rs_t[i] = 0.0;
                        b.rs_r[i] = 0.0;
                    }
                    Spec::Copy | Spec::Pairs { n: 0, .. } => {
                        b.rs[i] = r;
                        b.rs_t[i] = rt;
                        b.rs_r[i] = rr;
                    }
                    Spec::Pairs { p, n, .. } => {
                        let (mut sc, mut dl_t, mut dl_r) =
                            (b.pexp[p[0]], b.ps[p[0]].dlnt, b.ps[p[0]].dlnrho);
                        if n == 2 {
                            sc *= b.pexp[p[1]];
                            dl_t += b.ps[p[1]].dlnt;
                            dl_r += b.ps[p[1]].dlnrho;
                        }
                        let rsc = r * sc;
                        b.rs[i] = rsc;
                        b.rs_t[i] = rt * sc + rsc * dl_t * inv_t;
                        b.rs_r[i] = rr * sc + rsc * dl_r * inv_rho;
                    }
                }
            }
        }
        if let Some(pp) = self.pp {
            if b.rs[pp.pp2] != b.rs[pp.pp3] {
                return err("r34_pp2 and r34_pp3 screened rates differ before branching");
            }
            let r2 = b.rs[pp.rate_ii];
            let r3 = y[pp.ih1] * b.rs[pp.rate_iii];
            let rsum = r2 + r3;
            let f2 = if rsum < 1.0e-50 { 0.5 } else { r2 / rsum };
            let f3 = 1.0 - f2;
            let r0 = b.rs[pp.pp2];
            let (r0t, r0r) = (b.rs_t[pp.pp2], b.rs_r[pp.pp2]);
            b.rs[pp.pp2] = f2 * r0;
            b.rs_t[pp.pp2] = f2 * r0t;
            b.rs_r[pp.pp2] = f2 * r0r;
            b.rs[pp.pp3] = f3 * r0;
            b.rs_t[pp.pp3] = f3 * r0t;
            b.rs_r[pp.pp3] = f3 * r0r;
            b.pp_dy = 0.0;
            if self.semantics == Semantics::Consistent && rsum >= 1.0e-50 {
                // f2 = r2 / (r2 + y_h1 R3): its T, rho and Y_h1 derivatives.
                let rate3 = b.rs[pp.rate_iii];
                let (r2t, r3t) =
                    (b.rs_t[pp.rate_ii], y[pp.ih1] * b.rs_t[pp.rate_iii]);
                let (r2r, r3r) =
                    (b.rs_r[pp.rate_ii], y[pp.ih1] * b.rs_r[pp.rate_iii]);
                let inv2 = 1.0 / (rsum * rsum);
                let df2t = (r2t * r3 - r2 * r3t) * inv2;
                let df2r = (r2r * r3 - r2 * r3r) * inv2;
                let df2y = -r2 * rate3 * inv2;
                b.rs_t[pp.pp2] += r0 * df2t;
                b.rs_r[pp.pp2] += r0 * df2r;
                b.rs_t[pp.pp3] -= r0 * df2t;
                b.rs_r[pp.pp3] -= r0 * df2r;
                b.pp_dy = r0 * df2y;
            }
        }
        for br in &self.branches {
            let mut pg = raw[br.pg];
            let mut pa = raw[br.pa];
            if pg + pa < 1.0e-99 {
                pg = 1.0;
                pa = 1.0;
            }
            let s = pg + pa;
            let pg_frac = pg / s;
            let pa_frac = 1.0 - pg_frac;
            let dpg_t = (pa * raw_t[br.pg] - pg * raw_t[br.pa]) / (s * s);
            let dpg_r = (pa * raw_r[br.pg] - pg * raw_r[br.pa]) / (s * s);
            let (r, rt, rr) =
                (b.rs[br.start], b.rs_t[br.start], b.rs_r[br.start]);
            if let Some(k) = br.with_pg {
                b.rs[k] = r * pg_frac;
                b.rs_t[k] = r * dpg_t + rt * pg_frac;
                b.rs_r[k] = r * dpg_r + rr * pg_frac;
            }
            if let Some(k) = br.with_pa {
                b.rs[k] = r * pa_frac;
                b.rs_t[k] = -r * dpg_t + rt * pa_frac;
                b.rs_r[k] = -r * dpg_r + rr * pa_frac;
            }
        }
        if self.tcut_active
            && (log_t < self.log_tcut_lim || log_t <= self.log_tcut_lo)
        {
            if log_t <= self.log_tcut_lo {
                for i in 0..self.nr {
                    if self.nonweak[i] {
                        b.rs[i] = 0.0;
                        b.rs_t[i] = 0.0;
                        b.rs_r[i] = 0.0;
                    }
                }
                b.pp_dy = 0.0;
            } else {
                // Value as the frozen code; the derivative is the derivative
                // of that value (the frozen one is not, deferred #1228).
                let span = self.log_tcut_lim - self.log_tcut_lo;
                let f = (log_t - self.log_tcut_lo) / span;
                let tf = 0.5 * (1.0 - cospi(f * f));
                let dtf_dt = match self.semantics {
                    Semantics::Consistent => {
                        0.5 * PI * sinpi(f * f) * 2.0 * f / (span * t * LN10)
                    }
                    // Upstream overwrites Tfactor before sinpi(Tfactor**2)
                    // and drops the inner 2 f (net_screen.f90:142-143).
                    Semantics::Frozen => {
                        0.5 * PI * sinpi(tf * tf) * 2.0 / (span * t * LN10)
                    }
                };
                for i in 0..self.nr {
                    if self.nonweak[i] {
                        b.rs_t[i] = tf * b.rs_t[i] + dtf_dt * b.rs[i];
                        b.rs_r[i] *= tf;
                        b.rs[i] *= tf;
                    }
                }
                b.pp_dy *= tf;
            }
        }
        Ok(())
    }
}

const ALPHA_AP: [(&str, &str, &str, &str); 10] = [
    ("rc12ap_aux", "rn15pg_aux", "rn15pa_aux", "rc12ap_to_o16"),
    ("ro16ap_aux", "rf19pg_aux", "rf19pa_aux", "ro16ap_to_ne20"),
    (
        "rne20ap_aux",
        "rna23pg_aux",
        "rna23pa_aux",
        "rne20ap_to_mg24",
    ),
    (
        "rmg24ap_aux",
        "ral27pg_aux",
        "ral27pa_aux",
        "rmg24ap_to_si28",
    ),
    ("rsi28ap_aux", "rp31pg_aux", "rp31pa_aux", "rsi28ap_to_s32"),
    ("rs32ap_aux", "rcl35pg_aux", "rcl35pa_aux", "rs32ap_to_ar36"),
    ("rar36ap_aux", "rk39pg_aux", "rk39pa_aux", "rar36ap_to_ca40"),
    (
        "rca40ap_aux",
        "rsc43pg_aux",
        "rsc43pa_aux",
        "rca40ap_to_ti44",
    ),
    ("rti44ap_aux", "rv47pg_aux", "rv47pa_aux", "rti44ap_to_cr48"),
    (
        "rcr48ap_aux",
        "rmn51pg_aux",
        "rmn51pa_aux",
        "rcr48ap_to_fe52",
    ),
];

const ALPHA_GP: [(&str, &str, &str, &str); 10] = [
    ("ro16gp_aux", "rn15pg_aux", "rn15pa_aux", "ro16gp_to_c12"),
    ("rne20gp_aux", "rf19pg_aux", "rf19pa_aux", "rne20gp_to_o16"),
    (
        "rmg24gp_aux",
        "rna23pg_aux",
        "rna23pa_aux",
        "rmg24gp_to_ne20",
    ),
    (
        "rsi28gp_aux",
        "ral27pg_aux",
        "ral27pa_aux",
        "rsi28gp_to_mg24",
    ),
    ("rs32gp_aux", "rp31pg_aux", "rp31pa_aux", "rs32gp_to_si28"),
    (
        "rar36gp_aux",
        "rcl35pg_aux",
        "rcl35pa_aux",
        "rar36gp_to_s32",
    ),
    ("rca40gp_aux", "rk39pg_aux", "rk39pa_aux", "rca40gp_to_ar36"),
    (
        "rti44gp_aux",
        "rsc43pg_aux",
        "rsc43pa_aux",
        "rti44gp_to_ca40",
    ),
    ("rcr48gp_aux", "rv47pg_aux", "rv47pa_aux", "rcr48gp_to_ti44"),
    (
        "rfe52gp_aux",
        "rmn51pg_aux",
        "rmn51pa_aux",
        "rfe52gp_to_cr48",
    ),
];

#[cfg(test)]
mod tests {
    use super::{ScreenPlan, Semantics, Spec};
    use spyres_next_num::Exact;

    #[test]
    fn no_screening_passes_raw_rates_and_reports_mode() {
        let mut plan = ScreenPlan {
            nr: 2,
            pairs: Vec::new(),
            spec: vec![
                Spec::Copy,
                Spec::Pairs {
                    p: [0, 0],
                    n: 1,
                    cut: false,
                },
            ],
            pp: None,
            branches: Vec::new(),
            tcut_active: false,
            nonweak: vec![false, true],
            log_tcut_lo: 5.0,
            log_tcut_lim: 5.1,
            max_safe_logt: 10.0,
            semantics: Semantics::Consistent,
            n_screened: 1,
            pair_users: Vec::new(),
            skip_zero_pairs: true,
            no_screening: false,
            screening_mode: spyres_rates::ScreeningMode::Chugunov,
        };
        assert_eq!(
            plan.screening_mode(),
            spyres_rates::ScreeningMode::Chugunov
        );
        plan.set_no_screening(true);
        assert_eq!(
            plan.screening_mode(),
            spyres_rates::ScreeningMode::NoScreening
        );
        let mut buf = plan.buf();
        let raw = [1.5, 2.5];
        let raw_t = [0.1, 0.2];
        let raw_r = [0.3, 0.4];
        plan.apply_values::<Exact>(
            &mut buf,
            &raw,
            &[],
            1.0e7,
            7.0,
            10.0,
            1.0,
            1.0,
        )
        .expect("apply_values");
        assert_eq!(buf.rs, raw);
        plan.apply::<Exact>(
            &mut buf,
            (&raw, &raw_t, &raw_r),
            &[],
            1.0e7,
            7.0,
            10.0,
            1.0,
            1.0,
        )
        .expect("apply");
        assert_eq!(buf.rs, raw);
        assert_eq!(buf.rs_t, raw_t);
        assert_eq!(buf.rs_r, raw_r);
    }
}
