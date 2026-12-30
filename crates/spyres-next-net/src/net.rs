// SPDX-License-Identifier: GPL-3.0-or-later
//! A compiled network evaluation: one zone in, `eps_nuc`, `dX/dt` and every
//! partial the solver needs out, with no lookups and no allocation per call.
//!
//! [`CompiledNet::compile`] reads a frozen network definition once and
//! resolves everything that does not depend on the state: reaction indices of
//! the branch combinations, which reactions share which screening pairs,
//! and, per reaction, the monomial in the molar abundances, its partials,
//! the signed stoichiometry and the Q values. The per-call work is then a
//! flat loop. The formulas are those of the frozen `get1_derivs`,
//! `do_in_out_neu`, `screen_net` and `set_combo_screen_rates`
//! (`net/private/net_derivs.f90`, `net_derivs_support.f90`,
//! `net_screen.f90`); the raw rates come from the frozen rate tables,
//! called as a library.
//!
//! Scope: non-`approx21` networks, with `use_3a_fl87` ([`CompiledNet::set_use_3a_fl87`]) and reactions of
//! the general (`other`) reaclib kind and paired forward/reverse reactions
//! of every paired kind (`get_basic_*`, `get_general_*`, `#2205`); anything
//! else is refused at compile time with an explicit error.

use spyres_chem::NuclideCatalog;
use spyres_const::{AVO, QCONV};
use spyres_net::{
    NetGeneralInfo, NetWorkState, ReaclibKind, RATTAB_TEMP_LO, RATTAB_TLO,
};

use crate::math::NetMath;
use crate::screen::PairConst;
pub use crate::screen_plan::Semantics;
use crate::screen_plan::{ScreenBuf, ScreenPlan};

const IH1: usize = 2;
const IPROTON: usize = 3;
const IHE4: usize = 7;
const IC12: usize = spyres_net::types::IC12;
const IN14: usize = 53;
const INE20: usize = 102;
const MIN_Z_FOR_SWITCH_TO_PROT: i32 = 12;
const R_MIN: f64 = 1.0e-99;
const _: f64 = AVO;

/// `coef * y[f[0]] * ... * y[f[n-1]]`, evaluated left to right.
#[derive(Debug, Clone, Copy, Default)]
struct Mono {
    coef: f64,
    f: [u16; 6],
    n: u8,
}

impl Mono {
    fn new(coef: f64, f: &[usize]) -> Self {
        let mut m = Self {
            coef,
            f: [0; 6],
            n: f.len() as u8,
        };
        for (k, &s) in f.iter().enumerate() {
            m.f[k] = s as u16;
        }
        m
    }
    /// The product of `self` and `o`: coefficients multiplied, factors
    /// concatenated (`None` past six factors).
    fn times(&self, o: &Self) -> Option<Self> {
        let n = usize::from(self.n) + usize::from(o.n);
        if n > 6 {
            return None;
        }
        let mut m = Self {
            coef: self.coef * o.coef,
            f: [0; 6],
            n: n as u8,
        };
        m.f[..usize::from(self.n)]
            .copy_from_slice(&self.f[..usize::from(self.n)]);
        m.f[usize::from(self.n)..n].copy_from_slice(&o.f[..usize::from(o.n)]);
        Some(m)
    }
    #[inline]
    fn eval(&self, y: &[f64]) -> f64 {
        let mut v = self.coef;
        for k in 0..self.n as usize {
            v *= y[self.f[k] as usize];
        }
        v
    }
}

/// One reaction's share of `dY/dt`, the Jacobian and `eps`.
#[derive(Debug, Clone)]
struct RxProg {
    i: usize,
    r: Mono,
    /// Partials `d r / d y[idx]` (0-based species).
    dr: Vec<(usize, Mono)>,
    /// Signed stoichiometry (0-based species, coefficient).
    terms: Vec<(usize, f64)>,
    q: f64,
    qneu: f64,
    icat: usize,
    /// Weak-library slot, when the reaction takes its rate from it.
    weak: Option<usize>,
    /// Whether flux below `R_MIN` is dropped (`get1_derivs`); the paired
    /// forward/reverse kernels have no such cut.
    cutoff: bool,
}

/// The network definition a [`CompiledNet`] evaluates: borrowed, or shared
/// so that the compiled network can be owned (`CompiledNet<'static>`).
#[derive(Debug, Clone)]
pub(crate) enum GRef<'g> {
    Borrowed(&'g NetGeneralInfo),
    Shared(std::sync::Arc<NetGeneralInfo>),
}

impl std::ops::Deref for GRef<'_> {
    type Target = NetGeneralInfo;
    fn deref(&self) -> &NetGeneralInfo {
        match self {
            GRef::Borrowed(g) => g,
            GRef::Shared(g) => g,
        }
    }
}

/// A network compiled for fast evaluation.
#[derive(Debug)]
pub struct CompiledNet<'g> {
    g: GRef<'g>,
    /// Number of species.
    pub ni: usize,
    /// Number of reactions.
    pub nr: usize,
    aion: Vec<f64>,
    ratio: Vec<f64>,
    plan: ScreenPlan,
    pp: Option<(usize, usize, usize)>,
    prog: Vec<RxProg>,
    /// How many programs of `prog` lead as MESA's special reactions
    /// (`update_special_rates`), in reaction order.
    n_special: usize,
    /// With `use_3a_fl87`: the triple-alpha reaction, the He4 index
    /// (0-based) and `QCONV * Q` of the reaction.
    fl87: Option<(usize, usize, f64)>,
    need_weak: bool,
    /// The network's image, resolved once here (#2228), so that weak-rate
    /// evaluation takes no lock per zone; `None` takes the frozen path.
    image: Option<std::sync::Arc<crate::store::NetImage>>,
    /// Unique screening pairs (for reporting).
    pub n_pairs: usize,
    /// Reactions with screening (for reporting).
    pub n_screened: usize,
}

/// Per-thread buffers and the outputs of the last evaluation.
#[derive(Debug, Clone)]
pub struct Workspace {
    y: Vec<f64>,
    raw: Vec<f64>,
    raw_t: Vec<f64>,
    raw_r: Vec<f64>,
    /// The raw rates of the last call, reused at the same `T` and `rho`
    /// (#2228).
    raw_cache: crate::raw::RawCache,
    sb: ScreenBuf,
    dydt: Vec<[f64; 3]>,
    jac: Vec<f64>,
    d_eps_dy: Vec<f64>,
    /// `d eps_neu / dY_j` before `QCONV` (#2347).
    d_neu_dy: Vec<f64>,
    /// `r * rate` per reaction (for the gross-flux diagnostic).
    rv0: Vec<f64>,
    wk: Option<NetWorkState>,
    /// Outputs.
    pub out: NetOut,
}

/// Outputs of one evaluation, in the frozen `NetEvalResult` units.
#[derive(Debug, Clone, Default)]
pub struct NetOut {
    /// erg g^-1 s^-1.
    pub eps_nuc: f64,
    /// d eps / dT.
    pub d_eps_nuc_dt: f64,
    /// d eps / drho.
    pub d_eps_nuc_drho: f64,
    /// d eps / dX_i.
    pub d_eps_nuc_dx: Vec<f64>,
    /// dX_i/dt (s^-1).
    pub dxdt: Vec<f64>,
    /// d(dX_i/dt)/dT.
    pub d_dxdt_dt: Vec<f64>,
    /// d(dX_i/dt)/drho.
    pub d_dxdt_drho: Vec<f64>,
    /// d(dX_i/dt)/dX_j, row-major.
    pub d_dxdt_dx: Vec<f64>,
    /// Neutrino losses from reactions (erg g^-1 s^-1).
    pub eps_neu_total: f64,
    /// `d eps_neu_total / dY_j` (erg s^-1 mol^-1), at fixed `T` and `rho`
    /// (#2347).
    pub d_eps_neu_dy: Vec<f64>,
    /// Energy by category.
    pub cats: [f64; 24],
}

/// Error from compiling or evaluating.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileError(pub String);

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CompileError {}

fn err<T>(s: impl Into<String>) -> Result<T, CompileError> {
    Err(CompileError(s.into()))
}

impl<'g> CompiledNet<'g> {
    /// Compiles `g`.
    ///
    /// # Errors
    /// For networks outside the prototype's scope (module docs) and for the
    /// definitions on which the frozen evaluation itself stops.
    #[allow(clippy::too_many_lines)]
    pub fn compile<P: NetMath>(
        g: &'g NetGeneralInfo,
    ) -> Result<Self, CompileError> {
        Self::compile_ref::<P>(GRef::Borrowed(g), Semantics::Consistent)
    }

    /// As [`CompiledNet::compile`] with the given derivative semantics
    /// (`Semantics::Frozen` only for comparison tests).
    ///
    /// # Errors
    /// As [`CompiledNet::compile`].
    pub fn compile_with<P: NetMath>(
        g: &'g NetGeneralInfo,
        semantics: Semantics,
    ) -> Result<Self, CompileError> {
        Self::compile_ref::<P>(GRef::Borrowed(g), semantics)
    }

    /// Compiles a shared network definition into an owned compiled network.
    ///
    /// # Errors
    /// As [`CompiledNet::compile`].
    pub fn compile_shared<P: NetMath>(
        g: std::sync::Arc<NetGeneralInfo>,
    ) -> Result<CompiledNet<'static>, CompileError> {
        CompiledNet::compile_ref::<P>(GRef::Shared(g), Semantics::Consistent)
    }

    fn compile_ref<P: NetMath>(
        gref: GRef<'g>,
        semantics: Semantics,
    ) -> Result<Self, CompileError> {
        let g: &NetGeneralInfo = &gref;
        if g.doing_approx21 {
            return err("approx21 networks are not compiled by the prototype");
        }
        let cat = NuclideCatalog::builtin_ref();
        let ni = g.num_isos;
        let nr = g.num_reactions;
        let mut aion = Vec::with_capacity(ni);
        for &cid in &g.chem_id {
            let e = cat
                .get_by_id(cid)
                .ok_or_else(|| CompileError(format!("cid {cid}")))?;
            aion.push(e.z_plus_n as f64);
        }
        let mut ratio = vec![0.0; ni * ni];
        for i in 0..ni {
            for j in 0..ni {
                ratio[i * ni + j] = aion[i] / aion[j];
            }
        }
        let net_iso = |cid: usize| g.net_iso.get(cid).copied().unwrap_or(0);

        let plan = ScreenPlan::compile_with::<P>(g, semantics)?;

        // Reaction programs (`update_special_rates`, then `get1_derivs`).
        let prot = net_iso(IPROTON);
        let h1 = net_iso(IH1);
        let mut prog = Vec::new();
        let mut need_weak = false;
        for i in 0..nr {
            let rx = &g.reactions[i];
            if rx.out_num[0] == 0 || rx.name != "rn14ag_lite" {
                continue;
            }
            let (he4, n14, ne20) =
                (net_iso(IHE4), net_iso(IN14), net_iso(INE20));
            if he4 == 0 || n14 == 0 || ne20 == 0 {
                return err("rn14ag_lite needs he4, n14, ne20");
            }
            let (q, qneu) = (rx.std_q, rx.std_qneu * g.reaction_neuqs_factor);
            prog.push(RxProg {
                i,
                r: Mono::new(1.0, &[n14 - 1, he4 - 1]),
                dr: vec![
                    (he4 - 1, Mono::new(1.0, &[n14 - 1])),
                    (n14 - 1, Mono::new(1.0, &[he4 - 1])),
                ],
                terms: vec![(n14 - 1, -1.0), (he4 - 1, -1.5), (ne20 - 1, 1.0)],
                q,
                qneu,
                icat: category(rx.category, &rx.name)?,
                weak: None,
                cutoff: true,
            });
        }
        let mut reverse_of_pair = false;
        for i in 0..nr {
            // The reverse partner of a pair is evaluated with its forward
            // reaction (`net/private/net_derivs.f90:117-163`, `i += 2`).
            if std::mem::take(&mut reverse_of_pair) {
                continue;
            }
            if g.reaction_reaclib_kind[i] != ReaclibKind::Other {
                prog.extend(paired(g, i, &net_iso)?);
                reverse_of_pair = true;
                continue;
            }
            let rx = &g.reactions[i];
            if rx.out_num[0] == 0 || rx.name == "rn14ag_lite" {
                continue;
            }
            let n_in = rx.num_in;
            let n_out = rx.num_out;
            if n_out >= 4 {
                return err(format!("{}: num_reaction_outputs >= 4", rx.name));
            }
            let mut i_out = [0usize; 3];
            let mut c_out = [0.0; 3];
            for k in 0..n_out.min(3) {
                c_out[k] = f64::from(rx.out_num[k]);
                i_out[k] = net_iso(rx.out_iso[k] as usize);
                if i_out[k] == 0 {
                    return err(format!("{}: itab(out{}) = 0", rx.name, k + 1));
                }
            }
            let mut i_in = [0usize; 3];
            let mut c_in = [0.0; 3];
            let mut in1 = 0usize;
            if (1..=3).contains(&n_in) {
                for k in 0..n_in {
                    c_in[k] = f64::from(rx.in_num[k]);
                    i_in[k] = net_iso(rx.in_iso[k] as usize);
                }
                in1 = rx.in_iso[0] as usize;
            }
            if prot != 0 && g.reaction_max_z[i] >= MIN_Z_FOR_SWITCH_TO_PROT {
                if i_in[0] == h1 {
                    in1 = IPROTON;
                    i_in[0] = prot;
                } else if i_in[1] == h1 {
                    i_in[1] = prot;
                } else if i_in[2] == h1 {
                    i_in[2] = prot;
                }
                if i_out[0] == h1 {
                    i_out[0] = prot;
                } else if i_out[1] == h1 {
                    i_out[1] = prot;
                } else if i_out[2] == h1 {
                    i_out[2] = prot;
                }
            }
            let (r, mut dr): (Mono, Vec<(usize, Mono)>);
            if n_in == 1 {
                let i1 = i_in[0];
                if i1 == 0 {
                    return err(format!("{}: itab(in1) = 0", rx.name));
                }
                let a = i1 - 1;
                let cin1 = rx.in_num[0];
                if cin1 == 1 {
                    r = Mono::new(1.0, &[a]);
                    dr = vec![(a, Mono::new(1.0, &[]))];
                } else if cin1 == 3 && in1 != IH1 {
                    r = Mono::new(1.0 / 6.0, &[a, a, a]);
                    dr = vec![(a, Mono::new(0.5, &[a, a]))];
                } else {
                    r = Mono::new(0.5, &[a, a]);
                    dr = vec![(a, Mono::new(1.0, &[a]))];
                }
            } else if n_in == 2 || n_in == 3 {
                let (i1, i2) = (i_in[0], i_in[1]);
                if i1 == 0 || i2 == 0 {
                    return err(format!(
                        "{}: itab(in1) or itab(in2) = 0",
                        rx.name
                    ));
                }
                let (a, b) = (i1 - 1, i2 - 1);
                let (cin1, cin2) = (rx.in_num[0], rx.in_num[1]);
                if rx.rho_exp == 0 {
                    r = Mono::new(1.0, &[a]);
                    dr = vec![
                        (a, Mono::new(1.0, &[])),
                        (b, Mono::new(0.0, &[])),
                    ];
                } else if (cin1 == 1 && cin2 == 1) || rx.rho_exp == 1 {
                    r = Mono::new(1.0, &[a, b]);
                    dr = vec![
                        (b, Mono::new(1.0, &[a])),
                        (a, Mono::new(1.0, &[b])),
                    ];
                } else if cin1 == 2 && cin2 == 1 {
                    r = Mono::new(0.5, &[a, a, b]);
                    dr = vec![
                        (b, Mono::new(0.5, &[a, a])),
                        (a, Mono::new(1.0, &[a, b])),
                    ];
                } else if cin1 == 1 && cin2 == 2 {
                    r = Mono::new(0.5, &[a, b, b]);
                    dr = vec![
                        (b, Mono::new(1.0, &[a, b])),
                        (a, Mono::new(0.5, &[b, b])),
                    ];
                } else if cin1 == 2 && cin2 == 2 {
                    // 0.25 y1^2 y2^2: one factor too many for Mono; not in basic.net.
                    return err(format!(
                        "{}: 2+2 inputs not in the prototype",
                        rx.name
                    ));
                } else {
                    return err(format!("{}: invalid coefficient", rx.name));
                }
                if n_in == 3 && i_in[2] == 0 {
                    return err(format!("{}: itab(in3) = 0", rx.name));
                }
            } else {
                return err(format!("{}: invalid specification", rx.name));
            }
            let ok = match n_in {
                1 | 2 => (1..=3).contains(&n_out),
                _ => (1..=2).contains(&n_out),
            };
            if !ok {
                return err(format!("{}: too many outputs", rx.name));
            }
            dr.retain(|(_, m)| m.coef != 0.0);
            let mut weak = None;
            let (mut q, mut qneu) =
                (rx.std_q, rx.std_qneu * g.reaction_neuqs_factor);
            if n_in == 1 && n_out == 1 {
                let wid = g.weak_reaction_index[i];
                if wid > 0 && g.weaklib_ids[wid - 1] > 0 {
                    weak = Some(wid - 1);
                    need_weak = true;
                    q = f64::NAN;
                    qneu = f64::NAN;
                }
            }
            let mut terms = Vec::new();
            let (mut lhs, mut rhs) = (0.0, 0.0);
            for k in 0..n_in {
                terms.push((i_in[k] - 1, -c_in[k]));
                lhs += c_in[k] * aion[i_in[k] - 1];
            }
            for k in 0..n_out {
                terms.push((i_out[k] - 1, c_out[k]));
                rhs += c_out[k] * aion[i_out[k] - 1];
            }
            if f64::abs(lhs - rhs) >= 1e-6 {
                return err(format!(
                    "{}: non-conservation of nucleons",
                    rx.name
                ));
            }
            prog.push(RxProg {
                i,
                r,
                dr,
                terms,
                q,
                qneu,
                icat: category(rx.category, &rx.name)?,
                weak,
                cutoff: true,
            });
        }
        let n_special = prog
            .iter()
            .take_while(|p| g.reactions[p.i].name == "rn14ag_lite")
            .count();
        let n_pairs = plan.pairs().len();
        let n_screened = plan.n_screened;
        let fl = g.use_3a_fl87;
        let image = crate::store::image_of(&gref);
        let mut net = Self {
            g: gref,
            ni,
            nr,
            aion,
            ratio,
            pp: plan.pp_split(),
            plan,
            prog,
            n_special,
            fl87: None,
            need_weak,
            image,
            n_pairs,
            n_screened,
        };
        net.set_use_3a_fl87(fl)?;
        Ok(net)
    }

    /// Sets MESA's `use_3a_fl87` (`star_job`, `star/private/net.f90:685`):
    /// triple alpha from Fushiki and Lamb (1987,
    /// `rates/private/pycno.f90`) in place of the network's screened rate,
    /// evaluated with MESA's special reactions (`update_special_rates`,
    /// `net/private/net_derivs.f90:1749-1752`, `do_FL_3alf` at
    /// `:1785-1829`): the reaction moves to the special programs, in
    /// reaction order, and its rate and `T`, `rho` partials become
    /// `FL eps / (Y^3/6) * rate_factor / (QCONV Q)`. Its flux keeps
    /// `Y^3/6` with the partial `Y^2/2` only, as MESA's (the rate's own
    /// dependence on `Y` and `abar/zbar` is left out there too). Off, the
    /// programs are those of the network as loaded.
    ///
    /// # Errors
    /// On, a network without the triple-alpha reaction, He4 or C12
    /// (`net_derivs.f90:1792-1793`).
    pub fn set_use_3a_fl87(&mut self, on: bool) -> Result<(), CompileError> {
        let g: &NetGeneralInfo = &self.g;
        let pos = |prog: &[RxProg]| {
            prog.iter()
                .position(|p| g.reactions[p.i].name == "r_he4_he4_he4_to_c12")
        };
        if let Some((i3a, _, _)) = self.fl87.take() {
            // Back to the place of the network as loaded: among the normal
            // programs, in reaction order.
            let k = self.prog[..self.n_special]
                .iter()
                .position(|p| p.i == i3a)
                .expect("the triple-alpha program leads");
            let p = self.prog.remove(k);
            self.n_special -= 1;
            let at = self.n_special
                + self.prog[self.n_special..]
                    .iter()
                    .take_while(|q| q.i < i3a)
                    .count();
            self.prog.insert(at, p);
        }
        if !on {
            return Ok(());
        }
        let he4 = g.net_iso.get(IHE4).copied().unwrap_or(0);
        let c12 = g.net_iso.get(IC12).copied().unwrap_or(0);
        let Some(k) = pos(&self.prog) else {
            return err("use_3a_fl87: no r_he4_he4_he4_to_c12 in the network");
        };
        if he4 == 0 || c12 == 0 {
            return err("use_3a_fl87: the network lacks he4 or c12");
        }
        let p = self.prog.remove(k);
        let i3a = p.i;
        let conv = QCONV * g.reactions[i3a].std_q;
        let at = self.prog[..self.n_special]
            .iter()
            .take_while(|q| q.i < i3a)
            .count();
        self.prog.insert(at, p);
        self.n_special += 1;
        self.fl87 = Some((i3a, he4 - 1, conv));
        Ok(())
    }

    /// Whether weak rates come from the network's image (#2228).
    #[must_use]
    pub fn uses_image(&self) -> bool {
        self.image.is_some()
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

    /// Whether the weak-library rates are needed by any reaction.
    #[must_use]
    pub fn needs_weak(&self) -> bool {
        self.need_weak
    }

    /// Fresh buffers for this network.
    #[must_use]
    pub fn workspace(&self) -> Workspace {
        let (ni, nr) = (self.ni, self.nr);
        Workspace {
            y: vec![0.0; ni],
            raw: vec![0.0; nr],
            raw_t: vec![0.0; nr],
            raw_r: vec![0.0; nr],
            raw_cache: crate::raw::RawCache::default(),
            sb: self.plan.buf(),
            dydt: vec![[0.0; 3]; ni],
            jac: vec![0.0; ni * ni],
            d_eps_dy: vec![0.0; ni],
            d_neu_dy: vec![0.0; ni],
            rv0: vec![0.0; nr],
            wk: self.need_weak.then(|| NetWorkState::new(&self.g)),
            out: NetOut {
                d_eps_nuc_dx: vec![0.0; ni],
                dxdt: vec![0.0; ni],
                d_dxdt_dt: vec![0.0; ni],
                d_dxdt_drho: vec![0.0; ni],
                d_dxdt_dx: vec![0.0; ni * ni],
                d_eps_neu_dy: vec![0.0; ni],
                ..NetOut::default()
            },
        }
    }

    /// Evaluates one zone into `ws.out`.
    ///
    /// `t` in K, `log_t = log10 T`, `rho` in g cm^-3, `x` mass fractions in
    /// network order; `eta = [eta, d eta/d ln rho, d eta/d ln T]` the
    /// electron degeneracy of the equation of state (read only by special
    /// weak rates, which take the frozen route); `rate_factors` as for the
    /// frozen `net_get`.
    ///
    /// # Errors
    /// When the frozen rate tables or weak rates fail.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn eval<P: NetMath>(
        &self,
        ws: &mut Workspace,
        x: &[f64],
        t: f64,
        log_t: f64,
        rho: f64,
        log_rho: f64,
        abar: f64,
        zbar: f64,
        z2bar: f64,
        ye: f64,
        eta: [f64; 3],
        rate_factors: &[f64],
    ) -> Result<(), CompileError> {
        self.eval_prefix::<P>(
            ws,
            x,
            t,
            log_t,
            rho,
            log_rho,
            abar,
            zbar,
            z2bar,
            ye,
            eta,
            rate_factors,
            4,
        )
    }

    /// Lab profile (#2228): [`CompiledNet::eval`] stopped after stage
    /// `stop` (0 molar setup, 1 raw rates, 2 screening plan, 3 reaction
    /// programs, 4 the whole evaluation).
    ///
    /// # Errors
    /// As [`CompiledNet::eval`].
    #[allow(clippy::too_many_arguments)]
    pub fn eval_prefix<P: NetMath>(
        &self,
        ws: &mut Workspace,
        x: &[f64],
        t: f64,
        log_t: f64,
        rho: f64,
        log_rho: f64,
        abar: f64,
        zbar: f64,
        z2bar: f64,
        ye: f64,
        eta: [f64; 3],
        rate_factors: &[f64],
        stop: u8,
    ) -> Result<(), CompileError> {
        self.eval_stages::<P>(
            ws,
            x,
            (t, log_t, rho, log_rho),
            (abar, zbar, z2bar, ye),
            eta,
            rate_factors,
            stop,
            false,
        )
    }

    /// As [`CompiledNet::eval`], but forms only what an integrator's
    /// right-hand side reads (#2228): `dY/dt` ([`CompiledNet::molar`],
    /// first entry of each species), `eps_nuc`, `eps_neu_total` and the
    /// categories of the output, with the same bits as
    /// [`CompiledNet::eval`]; the Jacobian, `d eps / dY`, the `T` and
    /// `rho` partials and the mass-fraction rates are left as they were.
    /// Each of the formed sums takes the same terms in the same order as
    /// in [`CompiledNet::eval`], which forms the left-out outputs in
    /// separate accumulators.
    ///
    /// # Errors
    /// As [`CompiledNet::eval`].
    #[allow(clippy::too_many_arguments)]
    pub fn eval_rates<P: NetMath>(
        &self,
        ws: &mut Workspace,
        x: &[f64],
        t: f64,
        log_t: f64,
        rho: f64,
        log_rho: f64,
        abar: f64,
        zbar: f64,
        z2bar: f64,
        ye: f64,
        eta: [f64; 3],
        rate_factors: &[f64],
    ) -> Result<(), CompileError> {
        self.eval_stages::<P>(
            ws,
            x,
            (t, log_t, rho, log_rho),
            (abar, zbar, z2bar, ye),
            eta,
            rate_factors,
            4,
            true,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn eval_stages<P: NetMath>(
        &self,
        ws: &mut Workspace,
        x: &[f64],
        (mut t, mut log_t, rho, log_rho): (f64, f64, f64, f64),
        (abar, zbar, z2bar, ye): (f64, f64, f64, f64),
        eta: [f64; 3],
        rate_factors: &[f64],
        stop: u8,
        rates_only: bool,
    ) -> Result<(), CompileError> {
        let g: &NetGeneralInfo = &self.g;
        let ni = self.ni;
        for i in 0..ni {
            ws.y[i] = x[i].max(0.0).min(1.0) / self.aion[i];
        }
        if stop == 0 {
            return Ok(());
        }
        if log_t < RATTAB_TLO {
            log_t = RATTAB_TLO;
            t = RATTAB_TEMP_LO;
        }
        if let Some(w) = ws.wk.as_mut() {
            crate::store::weaklib_rates(
                self.image.as_deref(),
                g,
                w,
                t,
                log_t,
                rho,
                log_rho,
                ye,
                abar,
                zbar,
                z2bar,
                eta,
            )
            .map_err(CompileError)?;
        }
        crate::raw::raw_rates(
            g,
            ye,
            log_t,
            t,
            rho,
            self.plan.max_safe_logt(),
            rate_factors,
            &mut ws.raw,
            &mut ws.raw_t,
            &mut ws.raw_r,
            None,
            Some(&mut ws.raw_cache),
        )
        .map_err(CompileError)?;
        if stop == 1 {
            return Ok(());
        }

        self.plan.apply_with_z2bar::<P>(
            &mut ws.sb,
            (&ws.raw, &ws.raw_t, &ws.raw_r),
            &ws.y,
            t,
            log_t,
            rho,
            abar,
            zbar,
            z2bar,
        )?;
        if let Some((i, he4, conv)) = self.fl87 {
            // `do_FL_3alf` (`net/private/net_derivs.f90:1794-1812`).
            let y = ws.y[he4];
            if y < 1e-50 {
                ws.sb.rs[i] = 0.0;
                ws.sb.rs_t[i] = 0.0;
                ws.sb.rs_r[i] = 0.0;
            } else {
                let (e, e_t, e_r) =
                    spyres_rates::eval_fl_epsnuc_3alf_with_derivs(
                        t,
                        rho,
                        4.0 * y,
                        abar / zbar,
                    );
                let r = y * y * y / 6.0;
                let f = rate_factors.get(i).copied().unwrap_or(1.0);
                ws.sb.rs[i] = e / r * f / conv;
                ws.sb.rs_t[i] = e_t / r * f / conv;
                ws.sb.rs_r[i] = e_r / r * f / conv;
            }
        }
        if stop == 2 {
            return Ok(());
        }

        // Reaction programs.
        ws.dydt.fill([0.0; 3]);
        if !rates_only {
            ws.jac.fill(0.0);
            ws.d_eps_dy.fill(0.0);
            ws.d_neu_dy.fill(0.0);
        }
        let mut eps = [0.0; 3];
        let mut eps_neu = 0.0;
        let mut cats = [0.0; 24];
        for p in &self.prog {
            let i = p.i;
            let (rs, rs_t, rs_r, q, qneu, dqn_t, dqn_r);
            if let Some(k) = p.weak {
                let w = ws.wk.as_ref().expect("weak buffers");
                rs = w.wk_lambda[k];
                rs_t = w.wk_dlambda_dln_t[k] / t;
                rs_r = w.wk_dlambda_dln_rho[k] / rho;
                ws.sb.rs[i] = rs;
                ws.sb.rs_t[i] = rs_t;
                ws.sb.rs_r[i] = rs_r;
                q = w.wk_q[k];
                qneu = w.wk_qneu[k];
                dqn_t = w.wk_dqneu_dln_t[k] / t;
                dqn_r = w.wk_dqneu_dln_rho[k] / rho;
            } else {
                rs = ws.sb.rs[i];
                rs_t = ws.sb.rs_t[i];
                rs_r = ws.sb.rs_r[i];
                q = p.q;
                qneu = p.qneu;
                dqn_t = 0.0;
                dqn_r = 0.0;
            }
            let mut r = p.r.eval(&ws.y);
            if p.cutoff && (r < R_MIN || rs < R_MIN) {
                r = 0.0;
            }
            let rv = [r * rs, r * rs_t, r * rs_r];
            ws.rv0[i] = rv[0];
            let qn = q - qneu;
            if rates_only {
                for &(s, c) in &p.terms {
                    ws.dydt[s][0] += c * rv[0];
                }
                eps[0] += rv[0] * qn;
                cats[p.icat] += rv[0] * qn;
                eps_neu += rv[0] * qneu;
                continue;
            }
            let mut dk = [(0usize, 0.0); 4];
            for (k, (idx, m)) in p.dr.iter().enumerate() {
                dk[k] = (*idx, m.eval(&ws.y) * rs);
            }
            let mut ndr = p.dr.len();
            // Y_h1 dependence of the pp-chain split (Consistent semantics).
            if let Some((pp2, pp3, ih1)) = self.pp {
                if i == pp2 || i == pp3 {
                    let d = if i == pp2 { ws.sb.pp_dy } else { -ws.sb.pp_dy };
                    if d != 0.0 && r != 0.0 {
                        dk[ndr] = (ih1, r * d);
                        ndr += 1;
                    }
                }
            }
            for &(s, c) in &p.terms {
                let d = &mut ws.dydt[s];
                d[0] += c * rv[0];
                d[1] += c * rv[1];
                d[2] += c * rv[2];
                let row = &mut ws.jac[s * ni..(s + 1) * ni];
                for &(idx, dv) in &dk[..ndr] {
                    row[idx] += c * dv;
                }
            }
            eps[0] += rv[0] * qn;
            eps[1] += rv[1] * qn - rv[0] * dqn_t;
            eps[2] += rv[2] * qn - rv[0] * dqn_r;
            cats[p.icat] += rv[0] * qn;
            eps_neu += rv[0] * qneu;
            for &(idx, dv) in &dk[..ndr] {
                ws.d_eps_dy[idx] += dv * qn;
                ws.d_neu_dy[idx] += dv * qneu;
            }
        }

        if stop == 3 {
            ws.out.eps_nuc = eps[0] + eps_neu + cats[0];
            return Ok(());
        }
        let o = &mut ws.out;
        if rates_only {
            o.eps_nuc = eps[0] * QCONV;
            o.eps_neu_total = eps_neu * QCONV;
            for k in 0..24 {
                o.cats[k] = QCONV * cats[k];
            }
            return Ok(());
        }
        for i in 0..ni {
            let a = self.aion[i];
            o.dxdt[i] = a * ws.dydt[i][0];
            o.d_dxdt_dt[i] = a * ws.dydt[i][1];
            o.d_dxdt_drho[i] = a * ws.dydt[i][2];
            o.d_eps_nuc_dx[i] = QCONV * ws.d_eps_dy[i] / a;
            o.d_eps_neu_dy[i] = QCONV * ws.d_neu_dy[i];
            for j in 0..ni {
                o.d_dxdt_dx[i * ni + j] =
                    ws.jac[i * ni + j] * self.ratio[i * ni + j];
            }
        }
        o.eps_nuc = eps[0] * QCONV;
        o.d_eps_nuc_dt = eps[1] * QCONV;
        o.d_eps_nuc_drho = eps[2] * QCONV;
        o.eps_neu_total = eps_neu * QCONV;
        for k in 0..24 {
            o.cats[k] = QCONV * cats[k];
        }
        Ok(())
    }

    /// Gross flux `sum |c r rate|` per species (mass-fraction units, s^-1)
    /// from the last evaluation in `ws` (diagnostic, not on the timed path).
    #[must_use]
    pub fn gross_flux(&self, ws: &Workspace) -> Vec<f64> {
        let mut gsum = vec![0.0; self.ni];
        for p in &self.prog {
            for &(s, c) in &p.terms {
                gsum[s] += (c * ws.rv0[p.i]).abs() * self.aion[s];
            }
        }
        gsum
    }

    /// Summed absolute reaction heat `sum |r_i * (q_i - qneu_i)| * QCONV`
    /// (erg g^-1 s^-1) from the last evaluation in `ws`.
    #[must_use]
    pub fn gross_eps(&self, ws: &Workspace) -> f64 {
        let mut ge = 0.0;
        for p in &self.prog {
            let (q, qneu) = if let Some(k) = p.weak {
                let w = ws.wk.as_ref().expect("weak buffers");
                (w.wk_q[k], w.wk_qneu[k])
            } else {
                (p.q, p.qneu)
            };
            ge += (ws.rv0[p.i] * (q - qneu)).abs();
        }
        ge * QCONV
    }

    /// Screened rates of the last evaluation (for comparison).
    #[must_use]
    pub fn screened<'w>(&self, ws: &'w Workspace) -> &'w [f64] {
        &ws.sb.rs
    }

    /// Molar outputs of the last evaluation: per species
    /// `[dY/dt, d(dY/dt)/dT, d(dY/dt)/drho]` (mol g^-1 s^-1, per K, per
    /// g cm^-3) and the row-major Jacobian `d(dY_i/dt)/dY_j` (s^-1).
    #[must_use]
    pub fn molar<'w>(&self, ws: &'w Workspace) -> (&'w [[f64; 3]], &'w [f64]) {
        (&ws.dydt, &ws.jac)
    }

    /// The network definition.
    #[must_use]
    pub fn general_info(&self) -> &NetGeneralInfo {
        &self.g
    }

    /// Unique screening pairs.
    #[must_use]
    pub fn pair_consts(&self) -> &[PairConst] {
        self.plan.pairs()
    }

    /// Screening mode evaluated by this network's compiled screening plan.
    #[must_use]
    pub const fn screening_mode(&self) -> spyres_rates::ScreeningMode {
        self.plan.screening_mode()
    }

    /// Disables plasma screening (`F_sc = 1`, zero partials) when `on`.
    pub fn set_no_screening(&mut self, on: bool) {
        self.plan.set_no_screening(on);
    }

    /// Rebuilds the compiled screening plan for `mode` (`Chugunov` or
    /// `Extended`), preserving `log_tcut`, `max_safe_logt`, and `semantics`.
    /// Callers must allocate a fresh [`Self::workspace`] after changing modes
    /// because the unique pair count can change.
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
        let mut plan =
            ScreenPlan::compile_with_mode::<spyres_next_num::Exact>(
            &self.g,
            self.plan.semantics(),
            mode,
        )?;
        let (lo, lim) = self.plan.log_tcut();
        plan.set_log_tcut(lo, lim);
        plan.set_max_safe_logt(self.plan.max_safe_logt());
        self.plan = plan;
        Ok(())
    }
}

/// `y^c / c!` of species `a` and its derivative, as the paired kernels form
/// them (`net/private/net_derivs.f90:246-260`, counts 1 to 3).
fn power(c: u8, a: usize, name: &str) -> Result<(Mono, Mono), CompileError> {
    match c {
        1 => Ok((Mono::new(1.0, &[a]), Mono::new(1.0, &[]))),
        2 => Ok((Mono::new(0.5, &[a, a]), Mono::new(1.0, &[a]))),
        3 => Ok((Mono::new(1.0 / 6.0, &[a, a, a]), Mono::new(0.5, &[a, a]))),
        _ => err(format!("{name}: stoichiometric count {c} > 3")),
    }
}

/// One side of a pair: the product of the powers of its species, and the
/// partial of that product in each of them.
fn side(
    sp: &[(usize, u8)],
    name: &str,
) -> Result<(Mono, Vec<(usize, Mono)>), CompileError> {
    let pw: Vec<(Mono, Mono)> = sp
        .iter()
        .map(|&(a, c)| power(c, a, name))
        .collect::<Result<_, _>>()?;
    let too_many = || CompileError(format!("{name}: more than six factors"));
    let mut prod = Mono::new(1.0, &[]);
    for (m, _) in &pw {
        prod = prod.times(m).ok_or_else(too_many)?;
    }
    let mut dr = Vec::new();
    for (k, &(a, _)) in sp.iter().enumerate() {
        let mut d = Mono::new(1.0, &[]);
        for (j, (m, dm)) in pw.iter().enumerate() {
            d = d.times(if j == k { dm } else { m }).ok_or_else(too_many)?;
        }
        dr.push((a, d));
    }
    Ok((prod, dr))
}

/// The forward and reverse programs of the pair starting at reaction `i`
/// (`get_basic_2_to_1_derivs`, `get_basic_2_to_2_derivs` and
/// `get_general_{1_to_1,2_to_1,2_to_2}_derivs`,
/// `net/private/net_derivs.f90:166-1000`): the forward flux on the
/// reactants' powers and the reverse flux on the products' powers, both
/// with the forward reaction's species and `Q` (the reverse with `-Q`),
/// each in its own category, no neutrino loss and no `R_MIN` cut.
fn paired(
    g: &NetGeneralInfo,
    i: usize,
    net_iso: &dyn Fn(usize) -> usize,
) -> Result<[RxProg; 2], CompileError> {
    let rx = &g.reactions[i];
    if i + 1 >= g.num_reactions {
        return err(format!("{}: paired reaction without a reverse", rx.name));
    }
    let slot = |cid: u16| -> Result<usize, CompileError> {
        match net_iso(usize::from(cid)) {
            0 => err(format!("{}: species {cid} not in the network", rx.name)),
            s => Ok(s - 1),
        }
    };
    let basic = matches!(
        g.reaction_reaclib_kind[i],
        ReaclibKind::Ng
            | ReaclibKind::Pg
            | ReaclibKind::Ag
            | ReaclibKind::Pn
            | ReaclibKind::Ap
            | ReaclibKind::An
    );
    let (n_in, n_out) = match g.reaction_reaclib_kind[i] {
        ReaclibKind::Ng
        | ReaclibKind::Pg
        | ReaclibKind::Ag
        | ReaclibKind::GeneralTwoOne => (2, 1),
        ReaclibKind::Pn
        | ReaclibKind::Ap
        | ReaclibKind::An
        | ReaclibKind::GeneralTwoTwo => (2, 2),
        ReaclibKind::GeneralOneOne => (1, 1),
        ReaclibKind::Other => {
            return err(format!("{}: not a paired reaction", rx.name))
        }
    };
    // Basic pairs read one of each species; general pairs their counts.
    let count = |c: u8| if basic { 1 } else { c };
    let mut fwd = Vec::new();
    for k in 0..n_in {
        fwd.push((slot(rx.in_iso[k])?, count(rx.in_num[k])));
    }
    let mut rev = Vec::new();
    for k in 0..n_out {
        rev.push((slot(rx.out_iso[k])?, count(rx.out_num[k])));
    }
    let mut terms = Vec::new();
    for &(a, c) in &fwd {
        terms.push((a, -f64::from(c)));
    }
    for &(a, c) in &rev {
        terms.push((a, f64::from(c)));
    }
    let rterms: Vec<(usize, f64)> =
        terms.iter().map(|&(a, c)| (a, -c)).collect();
    let (rf, drf) = side(&fwd, &rx.name)?;
    let (rr, drr) = side(&rev, &rx.name)?;
    let r_i = i + 1;
    let rxr = &g.reactions[r_i];
    let q = rx.std_q;
    Ok([
        RxProg {
            i,
            r: rf,
            dr: drf,
            terms,
            q,
            qneu: 0.0,
            icat: category(rx.category, &rx.name)?,
            weak: None,
            cutoff: false,
        },
        RxProg {
            i: r_i,
            r: rr,
            dr: drr,
            terms: rterms,
            q: -q,
            qneu: 0.0,
            icat: category(rxr.category, &rxr.name)?,
            weak: None,
            cutoff: false,
        },
    ])
}

fn category(c: u8, name: &str) -> Result<usize, CompileError> {
    let c = usize::from(c);
    if c == 0 || c > 24 {
        return err(format!("invalid category {c} for {name}"));
    }
    Ok(c - 1)
}
