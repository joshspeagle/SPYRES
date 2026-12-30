// SPDX-License-Identifier: GPL-3.0-or-later
//! The starting model: an `n = 3` polytrope relaxed to thermal equilibrium
//! at fixed homogeneous composition (a ZAMS-like model).
//!
//! 0. The composition is homogeneous: `X`, `Y = 1 - X - Z`, `Z` split
//!    as in [`crate::species::initial_composition`], then CN-processed
//!    ([`crate::species::cn_processed`]).
//! 1. The Lane-Emden equation `theta'' + 2 theta' / xi + theta^3 = 0` is
//!    integrated by fourth-order Runge-Kutta. The polytrope is scaled to
//!    mass `M` and a guessed radius `R = R_sun (M / M_sun)^0.65`, cut at
//!    `theta = 3e-4`, and divided into cells at equal increments of
//!    `-4 ln theta / 0.1 + (m / M) / 0.01`. Each cell takes `rho` and `P`
//!    at its mass midpoint, and `T` from the toy EOS.
//! 2. The face luminosities are chosen so that the temperature-gradient
//!    rows hold exactly with the guess's own gradient taken as radiative,
//!    and the surface temperature condition holds at the outermost face.
//!    The energy equation is far from equilibrium; with a short first step
//!    the backward-Euler `eps_grav` absorbs the mismatch.
//! 3. The model is evolved with frozen composition (the split burn
//!    disabled) and growing steps until the step exceeds 100 Kelvin-Helmholtz
//!    times and the surface luminosity matches the nuclear luminosity to
//!    `1e-5`: backward Euler with a very long step solves the static
//!    thermal-equilibrium problem. The mesh adapts on every step as in the
//!    evolution.
//! 4. The polytropic guess converges only up to about 2 Msun (above that
//!    the surface cell's grey condition sends Newton astray), so heavier
//!    stars are reached by mass continuation, as MESA's `relax_mass` does:
//!    from a relaxed [`SEED_MASS_MSUN`] model, every cell mass is scaled by
//!    at most [`MASS_FACTOR`] with the homologous guesses `rho -> f rho`,
//!    `T -> f T`, `L -> f^3 L`, and the model relaxed again (to `1e-2` in
//!    `L / L_nuc`, and to the full criterion at the final mass).
//! 5. At the final mass, helium-3 is given the abundance a pp chain at the
//!    relaxed model's density and temperature builds up in
//!    [`HE3_BURN_IN_YR`] from zero, and the model is
//!    relaxed once more. Without it the main sequence opens with no
//!    helium-3: the pp chain then releases half its energy, the burning is
//!    more concentrated towards the centre than in equilibrium, and the
//!    convective core starts several times too large and recedes within a
//!    few million years as helium-3 builds up, leaving a composition step
//!    on which the Ledoux boundary stays pinned.

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_num::{CostCounters, MathPolicy, Plain, Real};

use crate::consts::{
    A_RAD, C_LIGHT, FOUR_PI, G, K_B, L_SUN, M_SUN, M_U, R_SUN, SIGMA_SB, YEAR,
};
use crate::eos::{eos, LN_T_RANGE};
use crate::error::ToyError;
use crate::network::rates;
use crate::opacity::kap;
use crate::profile::FaceProfile;
use crate::recipe::ToyConfig;
use crate::species::{
    cn_processed, initial_composition, inv_mu, metals, A, H1, HE3, N_SPECIES,
};

/// Lane-Emden solution of index 3: rows `(xi, theta, mu = -xi^2 theta')`
/// from near the centre to the first zero of `theta`, which is the last
/// row.
#[must_use]
pub fn lane_emden_n3() -> Vec<[f64; 3]> {
    let f = |xi: f64, y: [f64; 2]| -> [f64; 2] {
        [y[1], -y[0] * y[0] * y[0] - 2.0 * y[1] / xi]
    };
    let h = 1e-3;
    let mut xi = 1e-4;
    // Series start: theta = 1 - xi^2/6 + n xi^4/120, n = 3.
    let mut y = [
        1.0 - xi * xi / 6.0 + 3.0 * xi * xi * xi * xi / 120.0,
        -xi / 3.0 + 3.0 * xi * xi * xi / 30.0,
    ];
    let mut rows = vec![[0.0, 1.0, 0.0], [xi, y[0], -xi * xi * y[1]]];
    loop {
        let k1 = f(xi, y);
        let k2 = f(
            xi + 0.5 * h,
            [y[0] + 0.5 * h * k1[0], y[1] + 0.5 * h * k1[1]],
        );
        let k3 = f(
            xi + 0.5 * h,
            [y[0] + 0.5 * h * k2[0], y[1] + 0.5 * h * k2[1]],
        );
        let k4 = f(xi + h, [y[0] + h * k3[0], y[1] + h * k3[1]]);
        let yn = [
            y[0] + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
            y[1] + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        ];
        if yn[0] <= 0.0 {
            // Linear interpolation to the zero of theta.
            let t = y[0] / (y[0] - yn[0]);
            let x1 = xi + t * h;
            let dth = y[1] + t * (yn[1] - y[1]);
            rows.push([x1, 0.0, -x1 * x1 * dth]);
            return rows;
        }
        xi += h;
        y = yn;
        rows.push([xi, y[0], -xi * xi * y[1]]);
    }
}

/// Linear interpolation of column `col` of `rows` at the point where the
/// increasing column `key` equals `v`.
fn interp(rows: &[[f64; 3]], key: usize, v: f64, col: usize) -> f64 {
    let i = rows
        .partition_point(|r| r[key] < v)
        .clamp(1, rows.len() - 1);
    let (a, b) = (rows[i - 1], rows[i]);
    let t = (v - a[key]) / (b[key] - a[key]);
    a[col] + t * (b[col] - a[col])
}

/// `ln T` from total pressure `p`, density `rho` and `1 / mu`, by Newton
/// iteration on `rho k T / (mu m_u) + a T^4 / 3 = p`.
fn ln_t_from_p<P: MathPolicy>(
    p: f64,
    rho: f64,
    inv_mu: f64,
) -> Result<f64, ToyError> {
    let ln_rho = P::ln(rho);
    let mut ln_t = P::ln(p / (rho * K_B / M_U * inv_mu));
    for _ in 0..80 {
        let s = eos(
            crate::dual::Dual::<P, 1>::cst(ln_rho),
            crate::dual::Dual::var(ln_t, 0),
            inv_mu,
        );
        let step = (s.ln_p.v - P::ln(p)) / s.ln_p.d[0];
        ln_t -= step;
        if step.abs() < 1e-14 {
            return Ok(ln_t);
        }
    }
    Err(ToyError::Model(format!(
        "no temperature for P = {p:e}, rho = {rho:e}"
    )))
}

/// Sets the face luminosities of `st` so that the temperature-gradient
/// rows hold with the guess's own gradient taken as radiative, and the
/// outermost face satisfies the grey surface temperature condition.
fn radiative_luminosities<P: MathPolicy>(
    st: &mut State,
    ln_p: &[f64],
    comp: &[f64; N_SPECIES],
) {
    let n = st.n_zones();
    let kap_c: Vec<f64> = (0..n)
        .map(|k| {
            kap(
                Plain::<P>::new(st.ln_rho[k]),
                Plain::new(st.ln_t[k]),
                comp[H1],
                metals(comp),
            )
            .val()
        })
        .collect();
    let m_face = crate::physics::face_masses(&st.dm);
    for k in 1..n {
        let (dmo, dmi) = (st.dm[k - 1], st.dm[k]);
        let (wo, wi) = (dmi / (dmo + dmi), dmo / (dmo + dmi));
        let grad = (st.ln_t[k - 1] - st.ln_t[k]) / (ln_p[k - 1] - ln_p[k]);
        let t = P::exp(wo * st.ln_t[k - 1] + wi * st.ln_t[k]);
        let pf = wo * P::exp(ln_p[k - 1]) + wi * P::exp(ln_p[k]);
        let kf = wo * kap_c[k - 1] + wi * kap_c[k];
        let t2 = t * t;
        st.lum[k] =
            grad * 4.0 * FOUR_PI * A_RAD * C_LIGHT * G * m_face[k] * t2 * t2
                / (3.0 * kf * pf);
    }
    let r0 = P::exp(st.ln_r[0]);
    let tau0 = 2.0 / 3.0 + kap_c[0] * st.dm[0] / (2.0 * FOUR_PI * r0 * r0);
    let t0 = P::exp(st.ln_t[0]);
    st.lum[0] = (t0 * t0) * (t0 * t0) * FOUR_PI * r0 * r0 * SIGMA_SB
        / (0.75 * (tau0 + 2.0 / 3.0));
}

/// The polytropic guess with about `n_cells` cells (see the module
/// documentation), at age zero with step `dt` (s).
///
/// # Errors
///
/// Returns [`ToyError::Model`] when a cell temperature cannot be found.
pub fn polytrope_guess<P: MathPolicy>(
    cfg: &ToyConfig,
    n_cells: usize,
    dt: f64,
) -> Result<State, ToyError> {
    let le = lane_emden_n3();
    let [xi1, _, mu1] = le[le.len() - 1];
    let mass = cfg.mass_msun * M_SUN;
    let radius = R_SUN * P::pow(cfg.mass_msun, 0.65);
    let alpha = radius / xi1;
    let rho_c = mass / (FOUR_PI * alpha * alpha * alpha * mu1);
    let k_poly = FOUR_PI * G * alpha * alpha * P::pow(rho_c, 2.0 / 3.0) / 4.0;
    let p_of = |theta: f64| {
        k_poly * P::pow(rho_c, 4.0 / 3.0) * theta * theta * theta * theta
    };
    // Mesh coordinate u(xi), increasing outward, on the table rows.
    let theta_cut = 3e-4;
    let rows: Vec<[f64; 3]> = le
        .iter()
        .filter(|r| r[1] >= theta_cut)
        .map(|r| {
            let u = -4.0 * P::ln(r[1]) / 0.1 + r[2] / mu1 / 0.01;
            [u, r[0], r[2]]
        })
        .collect();
    let u_max = rows[rows.len() - 1][0];
    let comp =
        cn_processed(&initial_composition(cfg.x, 1.0 - cfg.x - cfg.z, cfg.z));
    let imu = inv_mu(&comp);
    // Faces from the surface (index 0) to the centre (index n).
    #[allow(clippy::cast_precision_loss)] // cell counts stay tiny
    let faces: Vec<(f64, f64)> = (0..=n_cells)
        .map(|i| {
            let u = u_max * (1.0 - i as f64 / n_cells as f64);
            (interp(&rows, 0, u, 1), interp(&rows, 0, u, 2))
        })
        .collect();
    let n = n_cells;
    let mut st = State {
        dm: vec![0.0; n],
        ln_rho: vec![0.0; n],
        ln_t: vec![0.0; n],
        ln_r: vec![0.0; n],
        lum: vec![0.0; n],
        vel: None,
        u: None,
        j_rot: None,
        x: SpeciesMajor::zeros(N_SPECIES, n),
        age: 0.0,
        dt,
        model_number: 0,
        inner: InnerBoundary::default(),
        fields: Vec::new(),
    };
    let m_scale = FOUR_PI * alpha * alpha * alpha * rho_c;
    let mut ln_p = vec![0.0; n];
    for k in 0..n {
        let (xo, mo) = faces[k];
        let (_, mi) = faces[k + 1];
        st.dm[k] = m_scale * (mo - mi);
        let theta = interp(&le, 2, 0.5 * (mo + mi), 1);
        let rho = rho_c * theta * theta * theta;
        let p = p_of(theta);
        st.ln_rho[k] = P::ln(rho);
        st.ln_t[k] = ln_t_from_p::<P>(p, rho, imu)?;
        ln_p[k] = P::ln(p);
        st.ln_r[k] = P::ln(alpha * xo);
        for (s, c) in comp.iter().enumerate() {
            st.x.set(s, k, *c);
        }
    }
    // Rescale so the cell masses sum to M exactly enough.
    let total: f64 = st.dm.iter().sum();
    for d in &mut st.dm {
        *d *= mass / total;
    }
    radiative_luminosities::<P>(&mut st, &ln_p, &comp);
    if st
        .ln_t
        .iter()
        .any(|v| !(LN_T_RANGE.0..=LN_T_RANGE.1).contains(v))
    {
        return Err(ToyError::Model(
            "guess temperature outside the EOS domain".to_owned(),
        ));
    }
    Ok(st)
}

/// Result of building the starting model.
#[derive(Debug, Clone)]
pub struct StartModel {
    /// The relaxed model, at age zero.
    pub state: State,
    /// Work spent relaxing it.
    pub work: CostCounters,
    /// Accepted relaxation steps.
    pub steps: u64,
}

/// Burn-in time (yr) of the helium-3 profile of the starting model.
pub const HE3_BURN_IN_YR: f64 = 1e7;

/// Sets helium-3 to the abundance a pp chain at the cell's fixed density
/// and temperature reaches after `t` seconds from zero, taking its mass
/// from hydrogen (`3 h1 -> he3`).
///
/// With `r_0 = A Y_h^2` the rate of `3 h1 -> he3` and `B Y_3^2` that of
/// helium-3 destruction (two per `2 he3 -> he4 + 2 h1`),
/// `dY_3/dt = A Y_h^2 - B Y_3^2` has the solution
/// `Y_3(t) = Y_eq tanh(t / tau)` from zero, with `Y_eq = Y_h sqrt(A / B)`
/// and `tau = 1 / (Y_h sqrt(A B))`, at fixed `Y_h`. The hydrogen and
/// helium-4 that the full chain turns over in that time are neglected
/// (`Delta X_h` below `1e-3` at the centre of a 1 Msun star in `1e7` yr).
fn he3_burn_in<P: MathPolicy>(state: &mut State, t: f64) {
    for k in 0..state.n_zones() {
        let mut y = [Plain::<P>::new(0.0); N_SPECIES];
        y[H1] = Plain::new(state.x.get(H1, k) / A[H1]);
        y[HE3] = Plain::new(1.0);
        let r = rates(
            Plain::<P>::new(state.ln_rho[k]),
            Plain::new(state.ln_t[k]),
            &y,
        );
        // r[0] = A Y_h^2; r[1] = B / 2 at Y_3 = 1.
        let (a_yh2, b) = (r[0].val(), 2.0 * r[1].val());
        if !(a_yh2 > 0.0 && b > 0.0) {
            continue;
        }
        let y_eq = P::sqrt(a_yh2 / b);
        let tau = 1.0 / P::sqrt(a_yh2 * b);
        let arg = (t / tau).min(40.0);
        let e2 = P::exp(-2.0 * arg);
        let y3 = y_eq * (1.0 - e2) / (1.0 + e2);
        let x3 = (y3 * A[HE3]).min(0.5 * state.x.get(H1, k));
        state.x.set(HE3, k, x3);
        state.x.set(H1, k, state.x.get(H1, k) - x3);
    }
}

/// Largest mass (Msun) built directly from the polytropic guess.
pub const SEED_MASS_MSUN: f64 = 1.5;
/// Largest mass ratio of one continuation round.
pub const MASS_FACTOR: f64 = 1.15;

/// Relaxes `state` at frozen composition until `|L / L_nuc - 1| < tol` with
/// a step of at least `min_dt_kh` Kelvin-Helmholtz times (estimated from
/// the model itself), or fails after `max_steps` steps.
fn relax<P: MathPolicy>(
    cfg: &ToyConfig,
    state: State,
    tol: f64,
    min_dt_kh: f64,
    max_steps: u64,
    work: &mut CostCounters,
) -> Result<(State, u64), ToyError> {
    // The relaxation path does not matter, only its end point: the change
    // target is loose so the first steps, which correct the guess, are
    // accepted, and the step then grows at the rails' rate.
    let mut relax_cfg = cfg.clone().with_resolution(cfg.mesh.coeff, 1.0);
    relax_cfg.varcontrol_target = 1.0;
    let mut engine = Engine::new(
        relax_cfg.components::<P>(true),
        NoExtras,
        state,
        relax_cfg.engine_settings()?,
    )?;
    let mass = cfg.mass_msun * M_SUN;
    for _ in 0..max_steps {
        if let StepOutcome::Terminated { reason } = engine.step()? {
            return Err(ToyError::Model(format!(
                "relaxation terminated: {reason}"
            )));
        }
        let s = engine.state();
        let prof = FaceProfile::<P>::of(s, cfg.conv)?;
        let l_nuc = prof.l_nuc(&s.dm);
        let r = P::exp(s.ln_r[0]);
        let t_kh = G * mass * mass / (r * s.lum[0].abs());
        if (s.lum[0] / l_nuc - 1.0).abs() < tol && s.dt >= min_dt_kh * t_kh {
            let steps = s.model_number;
            let out = s.clone();
            work.accumulate(engine.work());
            return Ok((out, steps));
        }
    }
    work.accumulate(engine.work());
    Err(ToyError::Model(format!(
        "{} Msun model did not relax in {max_steps} steps",
        cfg.mass_msun
    )))
}

/// Builds the ZAMS-like starting model for `cfg` (see the module
/// documentation). The relaxation uses step coefficient 1 whatever
/// `cfg.dt_coeff` is, so models of one mesh resolution start alike; the
/// returned state has `dt` set to the first evolution step.
///
/// # Errors
///
/// Returns [`ToyError`] when the engine fails or a relaxation does not
/// finish in 800 steps.
pub fn zams_model<P: MathPolicy>(
    cfg: &ToyConfig,
) -> Result<StartModel, ToyError> {
    let mut work = CostCounters::default();
    let mut steps = 0;
    let mut m = cfg.mass_msun.min(SEED_MASS_MSUN);
    let seed_cfg = ToyConfig {
        mass_msun: m,
        ..cfg.clone()
    };
    let l_guess = L_SUN * P::pow(m, 3.5);
    let r_guess = R_SUN * P::pow(m, 0.65);
    let t_kh = G * (m * M_SUN) * (m * M_SUN) / (r_guess * l_guess);
    let mut state = polytrope_guess::<P>(&seed_cfg, 200, 1e-6 * t_kh)?;
    loop {
        let last = m >= cfg.mass_msun;
        let (tol, min_dt) = if last { (1e-5, 100.0) } else { (1e-2, 1.0) };
        let round_cfg = ToyConfig {
            mass_msun: m,
            ..cfg.clone()
        };
        let (relaxed, n) =
            relax::<P>(&round_cfg, state, tol, min_dt, 800, &mut work)?;
        steps += n;
        state = relaxed;
        if last {
            // Helium-3 burn-in at the final mass, then relax again.
            he3_burn_in::<P>(&mut state, HE3_BURN_IN_YR * YEAR);
            let (relaxed, n) =
                relax::<P>(&round_cfg, state, tol, min_dt, 800, &mut work)?;
            steps += n;
            state = relaxed;
            break;
        }
        let m_next = (m * MASS_FACTOR).min(cfg.mass_msun);
        let f = m_next / m;
        let ln_f = P::ln(f);
        for d in &mut state.dm {
            *d *= f;
        }
        for v in &mut state.ln_rho {
            *v += ln_f;
        }
        for v in &mut state.ln_t {
            *v += ln_f;
        }
        for l in &mut state.lum {
            *l *= f * f * f;
        }
        // Restart with a short step: 1e-4 of the thermal time.
        let r = P::exp(state.ln_r[0]);
        state.dt =
            1e-4 * G * (m_next * M_SUN) * (m_next * M_SUN) / (r * state.lum[0]);
        state.model_number = 0;
        m = m_next;
    }
    state.age = 0.0;
    state.model_number = 0;
    // First evolution step: 1e-6 of a main-sequence lifetime guess.
    let t_ms = 1e10 * YEAR * P::pow(cfg.mass_msun, -2.5);
    state.dt = 1e-6 * t_ms;
    Ok(StartModel { state, work, steps })
}
