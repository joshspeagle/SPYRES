// SPDX-License-Identifier: GPL-3.0-or-later
//! Composed `approx21` evaluation (#2228): frozen rate tables, weak and
//! special rates, with the compiled screening plan and the compiled flux
//! program in place of `screen_net`, the three `Quad` `approx21_dydt`
//! passes, the `Quad` energy sums and (with `Consistent` semantics) the
//! hand-written Jacobian `approx21_dfdy`.
//!
//! Semantics (#2228). `Consistent` (default) returns the derivatives of
//! the computed values. `Frozen` reproduces MESA `26.4.1` for the
//! comparison tests, which differs in four places, each a departure for the
//! project lead's list:
//! - the Jacobian is upstream's hand-written `approx21_dfdy`;
//! - fluxes with the fake Fe56 electron-capture factor have no `T` or
//!   `rho` derivative (`net/private/net_approx21.f90:951-954`);
//! - `d eps_neu/dT` and `d eps_neu/drho` substitute derivative arrays for
//!   every rate, so the `irnpg * ifa` product becomes the product of the
//!   two derivatives (`net_approx21.f90:1691` reached from
//!   `net/private/net_eval.f90:402-414`), and the PP-II fraction `fII` is
//!   held fixed (`net_eval.f90:371`);
//! - the weak rates `rpen`, `rnep` and the Ni56 and Co56 electron
//!   captures have zero `T` and `rho` derivatives
//!   (`net/private/net_approx21.f90:302-345`);
//! - `d eps_neu/dY` uses `fII = 0.5` ("fix this", `net_approx21.f90:2003`),
//!   leaves out `rate(ifa)` on `irnpg` (line 2010) and the `Y` dependence of
//!   `fII` and of the capped rates.
//!
//! Energy categories come from an `f64` port of the frozen category block
//! (`a21_cats.rs`). Not computed (frozen computes them on every call): the
//! per-reaction rate diagnostics. Also skipped: the
//! weaklib evaluation (`get_weaklib_rates`), which the frozen engine (and
//! MESA, `net_eval.f90`) runs before branching to `approx21` but whose
//! results no `approx21` output reads; its error path is therefore not
//! reproduced.

use spyres_const::{AVO, CLIGHT, QCONV};
use spyres_math::{f_max_mesa, f_min_mesa};
use spyres_net::approx21::Approx21Indices;
use spyres_net::approx21_dfdy::approx21_dfdy;
use spyres_net::approx21_dydt::eval_fe56ec_fake_factor;
use spyres_net::approx21_eps::{
    approx21_d_epsneu_dy_with_qs, approx21_eval_ppii_fraction,
};
use spyres_net::approx21_qs::{get_qs_rfe56ec, Approx21ReactionQs};
use spyres_net::approx21_rates::{
    approx21_pa_pg_fractions, approx21_weak_rates,
};
use spyres_net::approx21_special::approx21_special_reactions;
use spyres_net::{NetGeneralInfo, RATTAB_TEMP_LO, RATTAB_TLO};

use crate::a21::{A21Balance, A21Out, A21Program, A21Rates, Semantics};
use crate::math::NetMath;
use crate::net::{CompileError, GRef};
use crate::screen_plan::{ScreenBuf, ScreenPlan};
use crate::weak_plan::WeakRate;

/// A compiled `approx21` network.
#[derive(Debug)]
pub struct A21Net<'g> {
    g: GRef<'g>,
    idx: Approx21Indices,
    plan: ScreenPlan,
    /// The flux program.
    pub prog: A21Program,
    qs: Approx21ReactionQs,
    rfe56ec: (f64, f64),
    /// Fake Fe56 electron-capture factor and threshold (K): the
    /// definition's until [`A21Net::set_fe56ec`].
    fe56ec: (f64, f64),
    aion: Vec<f64>,
    zion: Vec<f64>,
    m: usize,
    nr: usize,
    conv_eps_3a: f64,
    /// MESA's `use_3a_fl87` (`star_job`, `net/private/net_eval.f90:360`):
    /// the definition's until [`A21Net::set_use_3a_fl87`].
    fl87: bool,
    sem: Semantics,
    balance: A21Balance,
    neu: Vec<NeuTerm>,
    /// The Ni56 and Co56 electron captures with their lookups done once
    /// (#2228), in the order `weak_rates` evaluates them; `None` where the
    /// frozen call is kept (special weak rates, or a pair that does not
    /// resolve).
    weak: Option<Vec<(usize, WeakRate)>>,
    /// Rate-table intervals on which a reaction is identically zero.
    zeros: crate::raw::ZeroIntervals,
    /// The bit-identical shortcuts of #2228 (resolved weak rates, zero
    /// table intervals, unevaluated zero-rate screening pairs) are taken.
    shortcuts: bool,
}

/// One term of the reaction neutrino loss:
/// `q * prod(y) * prod(rate) * g(fII) * (fake factor)`.
#[derive(Debug, Clone)]
struct NeuTerm {
    q: f64,
    ys: Vec<usize>,
    rates: Vec<usize>,
    /// `0`: no fII factor; `1`: `fII`; `-1`: `1 - fII`.
    fii: i8,
    fake: bool,
}

/// What an evaluation fills (#2228).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Want {
    /// Energy outputs only ([`A21Net::eval_eps`]).
    Eps,
    /// `eps_nuc`, `dY/dt` and the Jacobian ([`A21Net::eval_compose`]).
    Compose,
    /// Everything ([`A21Net::eval`]).
    Full,
    /// `dY/dt`, `eps_nuc` and `eps_neu` only ([`A21Net::eval_rates`]).
    Rates,
}

/// Buffers and outputs.
#[derive(Debug, Clone)]
pub struct A21Ws {
    y: Vec<f64>,
    raw: Vec<f64>,
    raw_t: Vec<f64>,
    raw_r: Vec<f64>,
    /// The raw rates of the last call, reused at the same `T` and `rho`
    /// (#2228).
    raw_cache: crate::raw::RawCache,
    sb: ScreenBuf,
    rs: Vec<f64>,
    rs_t: Vec<f64>,
    rs_r: Vec<f64>,
    dy1: Vec<f64>,
    dy2: Vec<f64>,
    dfdy: Vec<f64>,
    /// The Jacobian of the last evaluation is the flux pass's (`a.jac`,
    /// `Consistent`), not `dfdy` (#2228: read in place, not copied).
    jac_in_a: bool,
    deny: Vec<f64>,
    a: A21Out,
    /// `d eps_neu / dY_j` (Consistent semantics).
    neu_dy: Vec<f64>,
    /// Specific nuclear energy rate (erg g^-1 s^-1).
    pub eps_nuc: f64,
    /// Its `T` derivative.
    pub d_eps_nuc_dt: f64,
    /// Its `rho` derivative.
    pub d_eps_nuc_drho: f64,
    /// Reaction neutrino losses (erg g^-1 s^-1).
    pub eps_neu: f64,
    /// `d eps_neu / dY_j` (erg s^-1 mol^-1) of the last full evaluation
    /// (#2347).
    pub d_eps_neu_dy: Vec<f64>,
    /// `dX_i/dt` (s^-1).
    pub dxdt: Vec<f64>,
    /// `d(dX_i/dt)/dT`.
    pub d_dxdt_dt: Vec<f64>,
    /// `d(dX_i/dt)/drho`.
    pub d_dxdt_drho: Vec<f64>,
    /// `d(dX_i/dt)/dX_j`, row-major.
    pub d_dxdt_dx: Vec<f64>,
    /// `d eps_nuc / dX_i`.
    pub d_eps_nuc_dx: Vec<f64>,
    /// Energy by category (erg g^-1 s^-1).
    pub cats: [f64; 24],
}

impl A21Ws {
    /// Screened rates after the special reactions, with their `T` and
    /// `rho` partials, of the last evaluation.
    #[must_use]
    pub fn rates(&self) -> (&[f64], &[f64], &[f64]) {
        (&self.rs, &self.rs_t, &self.rs_r)
    }

    /// Molar outputs of the last evaluation: `dY_i/dt`, its `T` and `rho`
    /// partials, and the row-major Jacobian `d(dY_i/dt)/dY_j`. The
    /// Jacobian is the flux pass's own array (`a.jac`) under `Consistent`
    /// semantics and the hand-written `approx21_dfdy` array (`dfdy`)
    /// otherwise; all four borrow the workspace and hold until its next
    /// evaluation.
    #[must_use]
    pub fn molar(&self) -> (&[f64], &[f64], &[f64], &[f64]) {
        let jac = if self.jac_in_a {
            &self.a.jac
        } else {
            &self.dfdy
        };
        (&self.a.dydt, &self.a.dfdt, &self.a.dfdrho, jac)
    }
}

impl<'g> A21Net<'g> {
    /// Compiles an `approx21` network.
    ///
    /// # Errors
    /// When the network is not `approx21`, or uses weaklib reactions.
    pub fn compile<P: NetMath>(
        g: &'g NetGeneralInfo,
    ) -> Result<Self, CompileError> {
        Self::compile_with::<P>(
            g,
            Semantics::Consistent,
            A21Balance::Conserving,
        )
    }

    /// As [`A21Net::compile`] with the given semantics and He4 balance
    /// (`Frozen` and `AsMesa` only for comparison tests).
    ///
    /// # Errors
    /// As [`A21Net::compile`].
    pub fn compile_with<P: NetMath>(
        g: &'g NetGeneralInfo,
        sem: Semantics,
        balance: A21Balance,
    ) -> Result<Self, CompileError> {
        Self::compile_ref::<P>(GRef::Borrowed(g), sem, balance)
    }

    /// Compiles a shared network definition into an owned `A21Net`.
    ///
    /// # Errors
    /// As [`A21Net::compile`].
    pub fn compile_shared<P: NetMath>(
        g: std::sync::Arc<NetGeneralInfo>,
        sem: Semantics,
        balance: A21Balance,
    ) -> Result<A21Net<'static>, CompileError> {
        A21Net::compile_ref::<P>(GRef::Shared(g), sem, balance)
    }

    fn compile_ref<P: NetMath>(
        gref: GRef<'g>,
        sem: Semantics,
        balance: A21Balance,
    ) -> Result<Self, CompileError> {
        let g: &NetGeneralInfo = &gref;
        let prog = A21Program::compile(g, balance)?;
        let fl87 = g.use_3a_fl87;
        let idx = Approx21Indices::try_from_net(g)
            .map_err(|e| CompileError(e.to_string()))?;
        let plan = ScreenPlan::compile_with::<P>(g, sem)?;
        let qs = Approx21ReactionQs::from_caller_tables(g, &[], &[])
            .map_err(|e| CompileError(e.to_string()))?;
        let rfe56ec =
            get_qs_rfe56ec(g).map_err(|e| CompileError(e.to_string()))?;
        let cat = spyres_chem::NuclideCatalog::builtin_ref();
        #[allow(clippy::cast_precision_loss)]
        let aion = g
            .chem_id
            .iter()
            .map(|&c| cat.get_by_id(c).map_or(0.0, |n| n.z_plus_n as f64))
            .collect();
        #[allow(clippy::cast_precision_loss)]
        let zion = g
            .chem_id
            .iter()
            .map(|&c| cat.get_by_id(c).map_or(0.0, |n| n.z as f64))
            .collect();
        let nr = if idx.plus_co56 {
            spyres_net::APPROX21_CO56_NUM_REACTIONS
        } else {
            spyres_net::APPROX21_NUM_REACTIONS
        };
        let conv_eps_3a = QCONV * g.reactions[idx.ir3a].std_q;
        let i = &idx;
        let t = |q: f64, ys: &[usize], rates: &[usize], fii: i8, fake: bool| {
            NeuTerm {
                q,
                ys: ys.to_vec(),
                rates: rates.to_vec(),
                fii,
                fake,
            }
        };
        let mut neu = vec![
            t(qs.qneu_rpp * 0.5, &[i.ih1, i.ih1], &[i.irpp], 0, false),
            t(qs.qneu_rpp2, &[i.ihe3, i.ihe4], &[i.irhe3ag], 1, false),
            t(qs.qneu_rpp3, &[i.ihe3, i.ihe4], &[i.irhe3ag], -1, false),
            t(qs.qneu_rcpg, &[i.ic12, i.ih1], &[i.ircpg], 0, false),
            t(qs.qneu_rnpg, &[i.in14, i.ih1], &[i.irnpg, i.ifa], 0, false),
            t(qs.qneu_ropg, &[i.io16, i.ih1], &[i.iropg], 0, false),
            t(qs.qneu_rpen, &[i.ih1], &[i.irpen], 0, false),
            t(qs.qneu_rpen, &[i.iprot], &[i.irpen], 0, false),
            t(qs.qneu_rnep, &[i.ineut], &[i.irnep], 0, false),
            t(rfe56ec.1, &[i.ife56], &[i.irn56ec], 0, true),
        ];
        if i.plus_co56 {
            neu.push(t(qs.qneu_rni56ec, &[i.ini56], &[i.irn56ec], 0, false));
            neu.push(t(qs.qneu_rco56ec, &[i.ico56], &[i.irco56ec], 0, false));
        } else {
            neu.push(t(
                qs.qneu_rni56ec + qs.qneu_rco56ec,
                &[i.ini56],
                &[i.irn56ec],
                0,
                false,
            ));
        }
        let m = g.num_reactions;
        let zeros = crate::raw::ZeroIntervals::new(g);
        let weak = if g.special_weak_rates.is_none() {
            let id = |n: &str| {
                u16::try_from(cat.get_nuclide_index(n).unwrap_or(0))
                    .unwrap_or(0)
            };
            let (ni, co, fe) = (id("ni56"), id("co56"), id("fe56"));
            let list: &[(usize, &str, [u16; 2])] = if i.plus_co56 {
                &[
                    (i.irn56ec, "rni56ec_to_co56", [ni, co]),
                    (i.irco56ec, "rco56ec_to_fe56", [co, fe]),
                ]
            } else {
                &[(i.irn56ec, "rni56ec_to_fe56", [ni, co])]
            };
            list.iter()
                .map(|&(ir, name, pair)| {
                    WeakRate::resolve(name, pair).map(|w| (ir, w))
                })
                .collect::<Option<Vec<_>>>()
        } else {
            None
        };
        let fe56ec = (g.fe56ec_fake_factor, g.min_t_for_fe56ec_fake_factor);
        Ok(Self {
            g: gref,
            idx,
            plan,
            prog,
            qs,
            rfe56ec,
            fe56ec,
            aion,
            zion,
            m,
            nr,
            conv_eps_3a,
            sem,
            balance,
            neu,
            weak,
            zeros,
            shortcuts: true,
            fl87,
        })
    }

    /// Sets MESA's `use_3a_fl87`: triple alpha from Fushiki and Lamb (1987)
    /// in place of the network's rate (`approx21_special_reactions`,
    /// `net/private/net_approx21.f90`).
    pub fn set_use_3a_fl87(&mut self, on: bool) {
        self.fl87 = on;
    }

    /// Screening mode evaluated by this network's compiled screening plan.
    #[must_use]
    pub const fn screening_mode(&self) -> spyres_rates::ScreeningMode {
        self.plan.screening_mode()
    }

    /// Rebuilds the compiled screening plan for `mode` (`Chugunov` or
    /// `Extended`), preserving `log_tcut`, `max_safe_logt`, `skip_zero_pairs`,
    /// and `no_screening`.
    ///
    /// # Errors
    /// On an unsupported screening mode or plan compilation error.
    pub fn set_screening_mode(
        &mut self,
        mode: spyres_rates::ScreeningMode,
    ) -> Result<(), CompileError> {
        if self.plan.screening_mode() == mode {
            return Ok(());
        }
        let mut plan = ScreenPlan::compile_with_mode::<spyres_next_num::Exact>(
            &self.g, self.sem, mode,
        )?;
        let (lo, lim) = self.plan.log_tcut();
        plan.set_log_tcut(lo, lim);
        plan.set_max_safe_logt(self.plan.max_safe_logt());
        plan.set_skip_zero_pairs(self.shortcuts);
        self.plan = plan;
        Ok(())
    }

    fn z2bar(&self, y: &[f64], abar: f64) -> f64 {
        if self.plan.screening_mode() != spyres_rates::ScreeningMode::Extended {
            return 0.0;
        }
        abar * y
            .iter()
            .zip(&self.zion)
            .map(|(&yk, &zk)| yk * zk * zk)
            .sum::<f64>()
    }

    /// Disables plasma screening (`F_sc = 1`, zero partials) when `on`.
    pub fn set_no_screening(&mut self, on: bool) {
        self.plan.set_no_screening(on);
    }

    /// Takes (`true`, the default) or leaves out the bit-identical
    /// shortcuts of #2228; `false` only for the oracle tests that show
    /// they change no output bit.
    pub fn set_shortcuts(&mut self, on: bool) {
        self.shortcuts = on;
        self.plan.set_skip_zero_pairs(on);
    }

    /// The network definition.
    #[must_use]
    pub fn general_info(&self) -> &NetGeneralInfo {
        &self.g
    }

    /// Sets the fake Fe56 electron-capture factor and its threshold
    /// temperature (K), as a star sets them on its network handle
    /// (`star/private/net.f90:747-748`, from `fe56ec_fake_factor` and
    /// `min_T_for_fe56ec_fake_factor`). Without a call the definition's
    /// values apply (the net module's `1d-4`, `3d9`).
    pub fn set_fe56ec(&mut self, factor: f64, min_t: f64) {
        self.fe56ec = (factor, min_t);
        self.prog.set_fe56ec(factor, min_t);
    }

    /// The fake Fe56 electron-capture factor and threshold (K) in use.
    #[must_use]
    pub fn fe56ec(&self) -> (f64, f64) {
        self.fe56ec
    }

    /// How the He4 equation counts `he3(a,g)` (#526).
    #[must_use]
    pub fn balance(&self) -> A21Balance {
        self.balance
    }

    /// Sets the strong-rate cut ([`ScreenPlan::set_log_tcut`]).
    pub fn set_log_tcut(&mut self, lo: f64, lim: f64) {
        self.plan.set_log_tcut(lo, lim);
    }

    /// The strong-rate cut ([`ScreenPlan::log_tcut`]).
    #[must_use]
    pub fn log_tcut(&self) -> (f64, f64) {
        self.plan.log_tcut()
    }

    /// Sets `max_safe_logT_for_rates` ([`ScreenPlan::set_max_safe_logt`]).
    pub fn set_max_safe_logt(&mut self, v: f64) {
        self.plan.set_max_safe_logt(v);
    }

    /// `max_safe_logT_for_rates` ([`ScreenPlan::max_safe_logt`]).
    #[must_use]
    pub fn max_safe_logt(&self) -> f64 {
        self.plan.max_safe_logt()
    }

    /// Fresh buffers.
    #[must_use]
    pub fn workspace(&self) -> A21Ws {
        let (ns, nr) = (self.g.num_isos, self.nr);
        A21Ws {
            y: vec![0.0; ns],
            raw: vec![0.0; nr],
            raw_t: vec![0.0; nr],
            raw_r: vec![0.0; nr],
            raw_cache: crate::raw::RawCache::default(),
            sb: {
                // As long as `rs`: the two are swapped after screening.
                let mut sb = self.plan.buf();
                sb.rs.resize(nr, 0.0);
                sb.rs_t.resize(nr, 0.0);
                sb.rs_r.resize(nr, 0.0);
                sb
            },
            rs: vec![0.0; nr],
            rs_t: vec![0.0; nr],
            rs_r: vec![0.0; nr],
            dy1: vec![0.0; nr],
            dy2: vec![0.0; nr],
            dfdy: vec![0.0; ns * ns],
            jac_in_a: false,
            deny: vec![0.0; ns],
            a: self.prog.out(),
            neu_dy: vec![0.0; ns],
            d_eps_neu_dy: vec![0.0; ns],
            eps_nuc: 0.0,
            d_eps_nuc_dt: 0.0,
            d_eps_nuc_drho: 0.0,
            eps_neu: 0.0,
            dxdt: vec![0.0; ns],
            d_dxdt_dt: vec![0.0; ns],
            d_dxdt_drho: vec![0.0; ns],
            d_dxdt_dx: vec![0.0; ns * ns],
            d_eps_nuc_dx: vec![0.0; ns],
            cats: [0.0; 24],
        }
    }

    /// Reaction neutrino losses with `rate` (values or a derivative
    /// array), as the frozen `approx21_eps_info` evaluates them: in the
    /// derivative passes every rate factor, including both factors of
    /// the `irnpg * ifa` product, is replaced by its derivative.
    fn eps_neu(&self, y: &[f64], rate: &[f64], f_ii: f64, ff: f64) -> f64 {
        let (i, q) = (&self.idx, &self.qs);
        let mut e = q.qneu_rpp * 0.5 * y[i.ih1] * y[i.ih1] * rate[i.irpp]
            + q.qneu_rpp2 * y[i.ihe3] * y[i.ihe4] * rate[i.irhe3ag] * f_ii
            + q.qneu_rpp3
                * y[i.ihe3]
                * y[i.ihe4]
                * rate[i.irhe3ag]
                * (1.0 - f_ii)
            + q.qneu_rcpg * y[i.ic12] * y[i.ih1] * rate[i.ircpg]
            + q.qneu_rnpg * y[i.in14] * y[i.ih1] * rate[i.irnpg] * rate[i.ifa]
            + q.qneu_ropg * y[i.io16] * y[i.ih1] * rate[i.iropg]
            + q.qneu_rpen * y[i.ih1] * rate[i.irpen]
            + q.qneu_rpen * y[i.iprot] * rate[i.irpen]
            + q.qneu_rnep * y[i.ineut] * rate[i.irnep]
            + self.rfe56ec.1 * y[i.ife56] * ff * rate[i.irn56ec];
        if i.plus_co56 {
            e += q.qneu_rni56ec * y[i.ini56] * rate[i.irn56ec]
                + q.qneu_rco56ec * y[i.ico56] * rate[i.irco56ec];
        } else {
            e += (q.qneu_rni56ec + q.qneu_rco56ec)
                * y[i.ini56]
                * rate[i.irn56ec];
        }
        e * QCONV
    }

    /// The weak rates of `approx21_weak_rates` with the derivatives MESA
    /// sets to zero (`net/private/net_approx21.f90:302-345`): `rpen` and
    /// `rnep` from the dual-number `ecapnuc` at the degeneracy `eta`
    /// (`[eta, d/d ln rho, d/d ln T]`, line 302), and the Ni56 and Co56
    /// capture rates with the derivatives `eval1_weak_rate` returns.
    /// The rest of [`A21Net::eval_mode`] for [`Want::Rates`], after the
    /// raw and weak rates: the same operations on the values as the full
    /// path, without the partials.
    fn eval_rates_tail<P: NetMath>(
        &self,
        ws: &mut A21Ws,
        (t, log_t, rho, abar, zbar): (f64, f64, f64, f64, f64),
    ) -> Result<(), CompileError> {
        let (m, nr) = (self.m, self.nr);
        let e = |e: spyres_net::NetError| CompileError(e.to_string());
        let z2bar = self.z2bar(&ws.y, abar);
        self.plan.apply_values_with_z2bar::<P>(
            &mut ws.sb,
            &ws.raw[..m],
            &ws.y,
            t,
            log_t,
            rho,
            abar,
            zbar,
            z2bar,
        )?;
        std::mem::swap(&mut ws.rs, &mut ws.sb.rs);
        ws.rs[m..nr].copy_from_slice(&ws.raw[m..nr]);
        ws.rs_t[m..nr].copy_from_slice(&ws.raw_t[m..nr]);
        ws.rs_r[m..nr].copy_from_slice(&ws.raw_r[m..nr]);
        // The special reactions form their values from values alone; the
        // partials they write here are of no meaning.
        approx21_special_reactions(
            &self.idx,
            t,
            rho,
            abar,
            zbar,
            &ws.y,
            self.fl87,
            self.conv_eps_3a,
            &mut ws.rs,
            &mut ws.rs_t,
            &mut ws.rs_r,
            &mut ws.dy1,
            &mut ws.dy2,
        )
        .map_err(e)?;
        let rates = A21Rates {
            rs: &ws.rs,
            rs_t: &ws.rs_t,
            rs_r: &ws.rs_r,
            dy1: &ws.dy1,
            dy2: &ws.dy2,
        };
        self.prog.eval_values(&ws.y, &rates, t, &mut ws.a);
        let ff = eval_fe56ec_fake_factor(self.fe56ec.0, self.fe56ec.1, t);
        let en0 = self.eps_neu_consistent(ws, ff, None).0 * QCONV;
        ws.eps_neu = en0;
        ws.eps_nuc = ws.a.eps_total - en0;
        Ok(())
    }

    fn weak_rates(
        &self,
        ws: &mut A21Ws,
        t: f64,
        rho: f64,
        ye: f64,
        eta: [f64; 3],
        values_only: bool,
    ) -> Result<(), spyres_net::NetError> {
        let (i, g) = (&self.idx, &*self.g);
        let (rp, rn) = if values_only {
            crate::weak::ecapnuc_values(eta[0], t, rho)
        } else {
            crate::weak::ecapnuc_rates(eta, t, rho)
        };
        (ws.raw[i.irpen], ws.raw_t[i.irpen], ws.raw_r[i.irpen]) =
            (rp[0], rp[1], rp[2]);
        (ws.raw[i.irnep], ws.raw_t[i.irnep], ws.raw_r[i.irnep]) =
            (rn[0], rn[1], rn[2]);
        if let Some(weak) = self.weak.as_ref().filter(|_| self.shortcuts) {
            for (ir, w) in weak {
                let v = w.eval(g, t, ye, rho)?;
                ws.raw[*ir] = v.rate;
                ws.raw_t[*ir] = v.d_dln_t / t;
                ws.raw_r[*ir] = v.d_dln_rho / rho;
            }
            return Ok(());
        }
        let cat = spyres_chem::NuclideCatalog::builtin_ref();
        let id = |n: &str| {
            u16::try_from(cat.get_nuclide_index(n).unwrap_or(0)).unwrap_or(0)
        };
        let (ni, co, fe) = (id("ni56"), id("co56"), id("fe56"));
        let mut one = |ir: usize,
                       name: &str,
                       pair: [u16; 2]|
         -> Result<(), spyres_net::NetError> {
            let ev = spyres_net::weak_eval::eval1_weak_rate(
                1,
                name,
                pair,
                t,
                ye,
                rho,
                eta[0],
                0.0,
                1.0,
                false,
                g.user_weak_table(pair),
                g.special_weak_rates.as_deref(),
            )?;
            ws.raw[ir] = ev.rate;
            ws.raw_t[ir] = ev.d_rate_dln_t / t;
            ws.raw_r[ir] = ev.d_rate_dln_rho / rho;
            Ok(())
        };
        if i.plus_co56 {
            one(i.irn56ec, "rni56ec_to_co56", [ni, co])?;
            one(i.irco56ec, "rco56ec_to_fe56", [co, fe])?;
        } else {
            one(i.irn56ec, "rni56ec_to_fe56", [ni, co])?;
        }
        Ok(())
    }

    /// Reaction neutrino losses with consistent derivatives: value, `T`
    /// and `rho` derivatives, and `d/dY` into `dy` (all before `QCONV`).
    fn eps_neu_consistent(
        &self,
        ws: &A21Ws,
        ff: f64,
        mut dy: Option<&mut [f64]>,
    ) -> (f64, f64, f64) {
        let i = &self.idx;
        let (y, rs, rt, rr) = (&ws.y, &ws.rs, &ws.rs_t, &ws.rs_r);
        // PP-II fraction and its derivatives (net_approx21.f90:1547-1558).
        let (r2, r3) = (rs[i.ir_be7_wk_li7], rs[i.ir_be7_pg_b8]);
        let rsum = r2 + y[i.ih1] * r3;
        let (fii, fii_t, fii_r, fii_y) = if rsum < 1.0e-50 {
            (0.5, 0.0, 0.0, 0.0)
        } else {
            let inv2 = 1.0 / (rsum * rsum);
            let big3 = y[i.ih1] * r3;
            (
                r2 / rsum,
                (rt[i.ir_be7_wk_li7] * big3
                    - r2 * y[i.ih1] * rt[i.ir_be7_pg_b8])
                    * inv2,
                (rr[i.ir_be7_wk_li7] * big3
                    - r2 * y[i.ih1] * rr[i.ir_be7_pg_b8])
                    * inv2,
                -r2 * r3 * inv2,
            )
        };
        if let Some(dy) = dy.as_deref_mut() {
            dy.fill(0.0);
        }
        let (mut e0, mut et, mut er) = (0.0, 0.0, 0.0);
        for n in &self.neu {
            let mut yp = n.q;
            for &j in &n.ys {
                yp *= y[j];
            }
            // Rates and the fII factor as one product with the product rule.
            let (mut v, mut vt, mut vr) =
                (if n.fake { ff } else { 1.0 }, 0.0, 0.0);
            let mut vals = [0.0_f64; 3];
            for (k, &r) in n.rates.iter().enumerate() {
                vals[k] = rs[r];
                vt = vt * rs[r] + v * rt[r];
                vr = vr * rs[r] + v * rr[r];
                v *= rs[r];
            }
            let (g0, gt, gr) = match n.fii {
                1 => (fii, fii_t, fii_r),
                -1 => (1.0 - fii, -fii_t, -fii_r),
                _ => (1.0, 0.0, 0.0),
            };
            e0 += yp * v * g0;
            et += yp * (vt * g0 + v * gt);
            er += yp * (vr * g0 + v * gr);
            let Some(dy) = dy.as_deref_mut() else {
                continue;
            };
            // d/dY: monomial, capped rates, and fII through Y_h1.
            for p in 0..n.ys.len() {
                let mut prod = n.q * v * g0;
                for (q2, &j) in n.ys.iter().enumerate() {
                    if q2 != p {
                        prod *= y[j];
                    }
                }
                dy[n.ys[p]] += prod;
            }
            for (k, &r) in n.rates.iter().enumerate() {
                for &(j, which) in self.prog.rate_dy(r) {
                    let d = if which == 0 { ws.dy1[r] } else { ws.dy2[r] };
                    let mut prod = yp * d * g0 * if n.fake { ff } else { 1.0 };
                    for (l, &a) in vals[..n.rates.len()].iter().enumerate() {
                        if l != k {
                            prod *= a;
                        }
                    }
                    dy[j as usize] += prod;
                }
            }
            if n.fii != 0 {
                dy[i.ih1] += yp * v * f64::from(n.fii) * fii_y;
            }
        }
        (e0, et, er)
    }

    /// Evaluates one zone into `ws`. `eta` is the electron degeneracy with
    /// its partials, `[eta, d eta/d ln rho, d eta/d ln T]`, from the
    /// equation of state at the same state (MESA passes `s% eta(k)`,
    /// `star/private/net.f90:249`); it enters the weak rates
    /// (`net/private/net_approx21.f90:302`).
    ///
    /// # Errors
    /// When a frozen rate routine fails.
    #[allow(clippy::too_many_arguments)]
    pub fn eval<P: NetMath>(
        &self,
        ws: &mut A21Ws,
        x: &[f64],
        t: f64,
        log_t: f64,
        rho: f64,
        abar: f64,
        zbar: f64,
        ye: f64,
        eta: [f64; 3],
        rate_factors: &[f64],
    ) -> Result<(), CompileError> {
        self.eval_mode::<P>(
            ws,
            x,
            (t, log_t, rho, abar, zbar, ye, eta),
            rate_factors,
            Want::Full,
        )
    }

    /// As [`A21Net::eval`], but fills only what the composition solve
    /// reads (#2228): `eps_nuc`, the abundance rates `dY/dt` and the
    /// Jacobian, the same bits as [`A21Net::eval`]'s
    /// ([`crate::a21::A21Program::eval_compose`]; the neutrino sum before
    /// its `Y` derivatives). The `T` and `rho` partials, `eps_neu`, the
    /// categories, `d eps_nuc / dX` and the mass-fraction outputs of `ws`
    /// are left as they were. With semantics other than `Consistent` this
    /// is [`A21Net::eval`].
    ///
    /// # Errors
    /// As [`A21Net::eval`].
    #[allow(clippy::too_many_arguments)]
    pub fn eval_compose<P: NetMath>(
        &self,
        ws: &mut A21Ws,
        x: &[f64],
        t: f64,
        log_t: f64,
        rho: f64,
        abar: f64,
        zbar: f64,
        ye: f64,
        eta: [f64; 3],
        rate_factors: &[f64],
    ) -> Result<(), CompileError> {
        let want = if self.sem == Semantics::Consistent {
            Want::Compose
        } else {
            Want::Full
        };
        self.eval_mode::<P>(
            ws,
            x,
            (t, log_t, rho, abar, zbar, ye, eta),
            rate_factors,
            want,
        )
    }

    /// As [`A21Net::eval`], but fills only `eps_nuc`, its `T` and `rho`
    /// partials, `eps_neu` and the categories (#2228); the abundance rates,
    /// their partials, the Jacobian and `d eps_nuc / dX` of `ws` are left
    /// as they were. Those four are the same bits as [`A21Net::eval`]'s:
    /// the flux pass forms them before, and independently of, the
    /// Jacobian, and the neutrino sums before their `Y` derivatives. With
    /// `Frozen` semantics this is [`A21Net::eval`].
    ///
    /// # Errors
    /// As [`A21Net::eval`].
    #[allow(clippy::too_many_arguments)]
    pub fn eval_eps<P: NetMath>(
        &self,
        ws: &mut A21Ws,
        x: &[f64],
        t: f64,
        log_t: f64,
        rho: f64,
        abar: f64,
        zbar: f64,
        ye: f64,
        eta: [f64; 3],
        rate_factors: &[f64],
    ) -> Result<(), CompileError> {
        let want = if self.sem == Semantics::Consistent {
            Want::Eps
        } else {
            Want::Full
        };
        self.eval_mode::<P>(
            ws,
            x,
            (t, log_t, rho, abar, zbar, ye, eta),
            rate_factors,
            want,
        )
    }

    /// As [`A21Net::eval`], but fills only what an integrator's
    /// right-hand side reads: the abundance rates `dY/dt`, `eps_nuc` and
    /// `eps_neu`, the same bits as [`A21Net::eval`]'s. No `T` or `rho`
    /// partial is formed (the weak capture rates, the screening and the
    /// flux pass form values alone,
    /// [`crate::screen_plan::ScreenPlan::apply_values`],
    /// [`crate::a21::A21Program::eval_values`]); every other output of
    /// `ws` is left as it was or holds a partial of no meaning. With
    /// semantics other than `Consistent` this is [`A21Net::eval`].
    ///
    /// # Errors
    /// As [`A21Net::eval`].
    #[allow(clippy::too_many_arguments)]
    pub fn eval_rates<P: NetMath>(
        &self,
        ws: &mut A21Ws,
        x: &[f64],
        t: f64,
        log_t: f64,
        rho: f64,
        abar: f64,
        zbar: f64,
        ye: f64,
        eta: [f64; 3],
        rate_factors: &[f64],
    ) -> Result<(), CompileError> {
        let want = if self.sem == Semantics::Consistent {
            Want::Rates
        } else {
            Want::Full
        };
        self.eval_mode::<P>(
            ws,
            x,
            (t, log_t, rho, abar, zbar, ye, eta),
            rate_factors,
            want,
        )
    }

    #[allow(clippy::type_complexity)]
    fn eval_mode<P: NetMath>(
        &self,
        ws: &mut A21Ws,
        x: &[f64],
        (mut t, mut log_t, rho, abar, zbar, ye, eta): (
            f64,
            f64,
            f64,
            f64,
            f64,
            f64,
            [f64; 3],
        ),
        rate_factors: &[f64],
        want: Want,
    ) -> Result<(), CompileError> {
        let full = want == Want::Full;
        let g: &NetGeneralInfo = &self.g;
        let (ns, m, nr) = (g.num_isos, self.m, self.nr);
        let e = |e: spyres_net::NetError| CompileError(e.to_string());
        for k in 0..ns {
            ws.y[k] = f_min_mesa(f_max_mesa(0.0, x[k]), 1.0) / self.aion[k];
        }
        if log_t < RATTAB_TLO {
            log_t = RATTAB_TLO;
            t = RATTAB_TEMP_LO;
        }
        crate::raw::raw_rates(
            g,
            ye,
            log_t,
            t,
            rho,
            self.plan.max_safe_logt(),
            rate_factors,
            &mut ws.raw[..m],
            &mut ws.raw_t[..m],
            &mut ws.raw_r[..m],
            self.shortcuts.then_some(&self.zeros),
            Some(&mut ws.raw_cache),
        )
        .map_err(CompileError)?;
        approx21_pa_pg_fractions(
            &self.idx,
            &mut ws.raw,
            &mut ws.raw_t,
            &mut ws.raw_r,
        );
        if self.sem == Semantics::Consistent {
            self.weak_rates(ws, t, rho, ye, eta, want == Want::Rates)
                .map_err(e)?;
        } else {
            approx21_weak_rates(
                &self.idx,
                &mut ws.raw,
                &mut ws.raw_t,
                &mut ws.raw_r,
                t,
                rho,
                ye,
                eta[0],
                1.0,
                g.special_weak_rates.as_deref(),
                |p| g.user_weak_table(p),
            )
            .map_err(e)?;
        }
        if want == Want::Rates {
            return self.eval_rates_tail::<P>(ws, (t, log_t, rho, abar, zbar));
        }
        let z2bar = self.z2bar(&ws.y, abar);
        self.plan.apply_with_z2bar::<P>(
            &mut ws.sb,
            (&ws.raw[..m], &ws.raw_t[..m], &ws.raw_r[..m]),
            &ws.y,
            t,
            log_t,
            rho,
            abar,
            zbar,
            z2bar,
        )?;
        // The screened rates become `rs` by a swap (#2228): screening
        // writes every entry below `m` on each call and reads none it has
        // not written, so the buffer it gets back needs no clearing.
        std::mem::swap(&mut ws.rs, &mut ws.sb.rs);
        std::mem::swap(&mut ws.rs_t, &mut ws.sb.rs_t);
        std::mem::swap(&mut ws.rs_r, &mut ws.sb.rs_r);
        ws.rs[m..nr].copy_from_slice(&ws.raw[m..nr]);
        ws.rs_t[m..nr].copy_from_slice(&ws.raw_t[m..nr]);
        ws.rs_r[m..nr].copy_from_slice(&ws.raw_r[m..nr]);
        ws.dy1.fill(0.0);
        ws.dy2.fill(0.0);
        approx21_special_reactions(
            &self.idx,
            t,
            rho,
            abar,
            zbar,
            &ws.y,
            self.fl87,
            self.conv_eps_3a,
            &mut ws.rs,
            &mut ws.rs_t,
            &mut ws.rs_r,
            &mut ws.dy1,
            &mut ws.dy2,
        )
        .map_err(e)?;

        let consistent = self.sem == Semantics::Consistent;
        let rates = A21Rates {
            rs: &ws.rs,
            rs_t: &ws.rs_t,
            rs_r: &ws.rs_r,
            dy1: &ws.dy1,
            dy2: &ws.dy2,
        };
        if want == Want::Compose {
            self.prog.eval_compose(&ws.y, &rates, t, &mut ws.a);
            let ff = eval_fe56ec_fake_factor(self.fe56ec.0, self.fe56ec.1, t);
            let en0 = self.eps_neu_consistent(ws, ff, None).0 * QCONV;
            ws.eps_neu = en0;
            ws.eps_nuc = ws.a.eps_total - en0;
            ws.jac_in_a = true;
            return Ok(());
        }
        self.prog.eval(
            &ws.y,
            &rates,
            t,
            self.sem,
            consistent && full,
            &mut ws.a,
        );

        let ff = eval_fe56ec_fake_factor(self.fe56ec.0, self.fe56ec.1, t);
        let f_ii = approx21_eval_ppii_fraction(&self.idx, &ws.y, &ws.rs);
        let (en0, ent, enr) = if consistent && !full {
            let (a, b, c) = self.eps_neu_consistent(ws, ff, None);
            (a * QCONV, b * QCONV, c * QCONV)
        } else if consistent {
            let mut dy = std::mem::take(&mut ws.neu_dy);
            let (a, b, c) = self.eps_neu_consistent(ws, ff, Some(&mut dy));
            ws.neu_dy = dy;
            (a * QCONV, b * QCONV, c * QCONV)
        } else {
            (
                self.eps_neu(&ws.y, &ws.rs, f_ii, ff),
                self.eps_neu(&ws.y, &ws.rs_t, f_ii, ff),
                self.eps_neu(&ws.y, &ws.rs_r, f_ii, ff),
            )
        };
        ws.eps_neu = en0;
        crate::a21_cats::cats(
            &self.idx,
            &self.qs,
            &ws.y,
            &ws.rs,
            f_ii,
            self.rfe56ec.0,
            self.rfe56ec.1,
            ff,
            &mut ws.cats,
        );
        for c in &mut ws.cats {
            *c *= QCONV;
        }
        ws.eps_nuc = ws.a.eps_total - en0;
        ws.d_eps_nuc_dt = ws.a.deps_dt - ent;
        ws.d_eps_nuc_drho = ws.a.deps_drho - enr;
        if !full {
            return Ok(());
        }

        if consistent {
            ws.jac_in_a = true;
            for j in 0..ns {
                ws.d_eps_nuc_dx[j] =
                    (ws.a.deps_dy[j] - QCONV * ws.neu_dy[j]) / self.aion[j];
                ws.d_eps_neu_dy[j] = QCONV * ws.neu_dy[j];
            }
        } else {
            ws.jac_in_a = false;
            approx21_dfdy(
                &self.idx,
                ns,
                &ws.y,
                &ws.rs,
                &ws.dy1,
                &ws.dy2,
                self.fe56ec.0,
                self.fe56ec.1,
                g.fe56ec_n_neut,
                t,
                &mut ws.dfdy,
            );
            approx21_d_epsneu_dy_with_qs(
                &self.idx,
                &ws.y,
                &ws.rs,
                &self.qs,
                &mut ws.deny,
            );
            let conv2 = -AVO * CLIGHT * CLIGHT;
            for j in 0..ns {
                let mut xx = 0.0;
                for i in 0..ns {
                    xx += ws.dfdy[i * ns + j] * g.mion[i];
                }
                ws.d_eps_nuc_dx[j] = (xx * conv2 - ws.deny[j]) / self.aion[j];
            }
            ws.d_eps_neu_dy.copy_from_slice(&ws.deny);
        }
        let jm = if ws.jac_in_a { &ws.a.jac } else { &ws.dfdy };
        for i in 0..ns {
            let ai = self.aion[i];
            ws.dxdt[i] = ws.a.dydt[i] * ai;
            ws.d_dxdt_dt[i] = ws.a.dfdt[i] * ai;
            ws.d_dxdt_drho[i] = ws.a.dfdrho[i] * ai;
            for j in 0..ns {
                ws.d_dxdt_dx[i * ns + j] = jm[i * ns + j] * ai / self.aion[j];
            }
        }
        Ok(())
    }

    /// Gross flux per species of the last evaluation, in mass-fraction
    /// units (s^-1), and of the energy (erg g^-1 s^-1).
    #[must_use]
    pub fn gross(&self, ws: &A21Ws, t: f64) -> (Vec<f64>, f64) {
        let (mut gy, ge) = self.prog.gross(&ws.y, &ws.rs, t);
        for (v, a) in gy.iter_mut().zip(&self.aion) {
            *v *= a;
        }
        (gy, ge)
    }
}
