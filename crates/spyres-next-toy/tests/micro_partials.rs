// SPDX-License-Identifier: GPL-3.0-or-later
//! Closed-form identities and finite-difference checks of every toy
//! microphysics kernel and provider.
//!
//! Analytic partials (forward-mode duals) are compared with central
//! differences of the plain kernels. With step `h` in a logarithmic
//! unknown, a central difference has truncation error `O(h^2 f''')` and
//! rounding error `O(eps |f| / h)`; `h = 1e-5` balances them at a relative
//! error near `1e-9` for these smooth, exponential-type functions, so the
//! checks use a relative tolerance of `1e-7` (two orders of headroom).

use spyres_next_engine::micro::{
    AtmOut, BatchKey, EosOut, Field, KapOut, NetOut, Provider, SurfaceInput,
};
use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_num::{CostCounters, Exact, MathPolicy, Plain, Real};
use spyres_next_toy::atm::{grey, GreyAtmosphere};
use spyres_next_toy::consts::{L_SUN, M_SUN, R_SUN};
use spyres_next_toy::dual::Dual;
use spyres_next_toy::eos::{eos, EosState, ToyEos};
use spyres_next_toy::mlt::{mlt, FaceIn};
use spyres_next_toy::network::{dydt, eps_nuc, rates, ToyNetwork};
use spyres_next_toy::opacity::{kap, ToyOpacity};
use spyres_next_toy::physics::thermo_batch;
use spyres_next_toy::species::{
    cn_processed, initial_composition, inv_mu, metals, A, H1, HE3, N_SPECIES,
};

type P1 = Plain<Exact>;
/// Reads one quantity of a plain EOS state.
type Getter = fn(&EosState<P1>) -> f64;
const H: f64 = 1e-5;
const RTOL: f64 = 1e-7;

fn close(analytic: f64, fd: f64, scale: f64, what: &str) {
    let err =
        (analytic - fd).abs() / scale.abs().max(analytic.abs()).max(1e-300);
    assert!(
        err < RTOL,
        "{what}: analytic {analytic:e} vs fd {fd:e} (rel {err:e})"
    );
}

fn central(f: impl Fn(f64) -> f64, x: f64) -> f64 {
    (f(x + H) - f(x - H)) / (2.0 * H)
}

/// Thermodynamic points from a radiation-dominated envelope to a dense
/// gas-dominated core: (ln rho, ln T).
fn points() -> Vec<(f64, f64)> {
    let ln = |v: f64| Exact::ln(v);
    vec![
        (ln(1e-9), ln(3e4)),
        (ln(1e-4), ln(2e6)),
        (ln(1.0), ln(1e7)),
        (ln(150.0), ln(1.6e7)),
        (ln(1e-6), ln(5e7)),
        (ln(1e4), ln(2e8)),
    ]
}

fn composition() -> [f64; N_SPECIES] {
    let mut c = cn_processed(&initial_composition(0.7, 0.28, 0.02));
    c[HE3] = 1e-5;
    c[H1] -= 1e-5;
    c
}

fn one_zone_state(ln_rho: f64, ln_t: f64, x: &[f64; N_SPECIES]) -> State {
    let mut s = SpeciesMajor::zeros(N_SPECIES, 1);
    for (i, v) in x.iter().enumerate() {
        s.set(i, 0, *v);
    }
    State {
        dm: vec![1.0],
        ln_rho: vec![ln_rho],
        ln_t: vec![ln_t],
        ln_r: vec![0.0],
        lum: vec![0.0],
        vel: None,
        u: None,
        j_rot: None,
        x: s,
        age: 0.0,
        dt: 1.0,
        model_number: 0,
        inner: InnerBoundary::default(),
        fields: Vec::new(),
    }
}

#[test]
fn eos_response_functions_match_ideal_gas_plus_radiation_closed_forms() {
    // chi_rho = beta and chi_T = 4 - 3 beta for P = rho k T / (mu m_u) + a T^4 / 3.
    let imu = inv_mu(&composition());
    for (lr, lt) in points() {
        let s = eos(Dual::<Exact, 2>::var(lr, 0), Dual::var(lt, 1), imu);
        let beta = s.beta.v;
        assert!((s.ln_p.d[0] - beta).abs() < 1e-12, "chi_rho at {lr}, {lt}");
        assert!(
            (s.ln_p.d[1] - (4.0 - 3.0 * beta)).abs() < 1e-12,
            "chi_T at {lr}, {lt}"
        );
        assert!(
            (s.delta.v - (4.0 - 3.0 * beta) / beta).abs() < 1e-12 * s.delta.v
        );
    }
}

#[test]
fn eos_adiabatic_gradient_tends_to_two_fifths_for_a_pure_gas() {
    // At rho = 1e6 g cm^-3 and T = 1e5 K radiation pressure is a fraction
    // ~1e-15 of the total, so grad_ad = 0.4 to that order.
    let s = eos(P1::new(Exact::ln(1e6)), P1::new(Exact::ln(1e5)), 1.0 / 0.6);
    assert!((s.grad_ad.val() - 0.4).abs() < 1e-12);
    assert!((s.gamma1.val() - 5.0 / 3.0).abs() < 1e-12);
}

#[test]
fn eos_provider_partials_match_central_differences() {
    let x = composition();
    let imu = inv_mu(&x);
    let mut w = CostCounters::default();
    for (lr, lt) in points() {
        let batch = thermo_batch(&one_zone_state(lr, lt, &x));
        let mut out = EosOut::default();
        Provider::<Exact>::eval_batch(
            &ToyEos,
            BatchKey::default(),
            &batch,
            &mut out,
            &mut (),
            &mut w,
        )
        .unwrap();
        let fields: [(&str, &Field, Getter); 9] = [
            ("ln_p", &out.ln_p, |s| s.ln_p.val()),
            ("e", &out.e, |s| s.e.val()),
            ("s", &out.s, |s| s.s.val()),
            ("grad_ad", &out.grad_ad, |s| s.grad_ad.val()),
            ("cp", &out.cp, |s| s.cp.val()),
            ("gamma1", &out.gamma1, |s| s.gamma1.val()),
            ("chi_rho", &out.chi_rho, |s| s.chi_rho.val()),
            ("chi_t", &out.chi_t, |s| s.chi_t.val()),
            ("delta", &out.delta, |s| s.delta.val()),
        ];
        // chi_rho and chi_T are the partials of ln P.
        assert!((out.chi_rho.val[0] - out.ln_p.d_ln_rho[0]).abs() < 1e-14);
        assert!((out.chi_t.val[0] - out.ln_p.d_ln_t[0]).abs() < 1e-14);
        for (name, field, get) in fields {
            let f_r = |v: f64| get(&eos(P1::new(v), P1::new(lt), imu));
            let f_t = |v: f64| get(&eos(P1::new(lr), P1::new(v), imu));
            assert!((field.val[0] - f_r(lr)).abs() <= 1e-15 * f_r(lr).abs());
            close(field.d_ln_rho[0], central(f_r, lr), field.val[0], name);
            close(field.d_ln_t[0], central(f_t, lt), field.val[0], name);
        }
    }
}

#[test]
fn opacity_provider_partials_match_central_differences() {
    let x = composition();
    let mut w = CostCounters::default();
    for (lr, lt) in points() {
        let batch = thermo_batch(&one_zone_state(lr, lt, &x));
        let mut out = KapOut::default();
        Provider::<Exact>::eval_batch(
            &ToyOpacity,
            BatchKey::default(),
            &batch,
            &mut out,
            &mut (),
            &mut w,
        )
        .unwrap();
        let f_r =
            |v: f64| kap(P1::new(v), P1::new(lt), x[H1], metals(&x)).val();
        let f_t =
            |v: f64| kap(P1::new(lr), P1::new(v), x[H1], metals(&x)).val();
        close(
            out.kap.d_ln_rho[0],
            central(f_r, lr),
            out.kap.val[0],
            "kap/dlnrho",
        );
        close(
            out.kap.d_ln_t[0],
            central(f_t, lt),
            out.kap.val[0],
            "kap/dlnT",
        );
    }
}

#[test]
fn opacity_reduces_to_electron_scattering_when_hot_and_thin() {
    // Kramers terms scale as rho T^-3.5: at rho = 1e-10, T = 1e9 they are
    // ~1e-18 of electron scattering.
    let k = kap(
        P1::new(Exact::ln(1e-10)),
        P1::new(Exact::ln(1e9)),
        0.7,
        0.02,
    )
    .val();
    assert!((k - 0.2 * 1.7).abs() < 1e-12);
}

#[test]
fn network_partials_match_central_differences() {
    let x = composition();
    let mut w = CostCounters::default();
    for (lr, lt) in points().into_iter().skip(1) {
        let state = one_zone_state(lr, lt, &x);
        let batch = thermo_batch(&state);
        let mut out = NetOut::default();
        Provider::<Exact>::eval_batch(
            &ToyNetwork,
            BatchKey::default(),
            &batch,
            &mut out,
            &mut (),
            &mut w,
        )
        .unwrap();
        let y: [f64; N_SPECIES] = std::array::from_fn(|i| x[i] / A[i]);
        let eps = |r: f64, t: f64| {
            eps_nuc(&rates(P1::new(r), P1::new(t), &y.map(P1::new))).val()
        };
        let e0 = eps(lr, lt);
        close(
            out.eps_nuc.d_ln_rho[0],
            central(|v| eps(v, lt), lr),
            e0,
            "eps/dlnrho",
        );
        close(
            out.eps_nuc.d_ln_t[0],
            central(|v| eps(lr, v), lt),
            e0,
            "eps/dlnT",
        );
        // Jacobian d(dY_i/dt)/dY_j against differences in Y_j (step
        // relative to the largest abundance, so every column is resolved).
        let f = |yy: &[f64; N_SPECIES]| {
            dydt(&rates(P1::new(lr), P1::new(lt), &yy.map(P1::new)))
                .map(Real::val)
        };
        // Each row is judged against its largest entry.
        let row_scale = |i: usize| {
            (0..N_SPECIES)
                .map(|j| out.jac[j * N_SPECIES + i].abs())
                .fold(0.0, f64::max)
        };
        for j in 0..N_SPECIES {
            let hj = 1e-6 * y[H1];
            let (mut yp, mut ym) = (y, y);
            yp[j] += hj;
            ym[j] -= hj;
            let (fp, fm) = (f(&yp), f(&ym));
            for i in 0..N_SPECIES {
                let fd = (fp[i] - fm[i]) / (2.0 * hj);
                let an = out.jac[j * N_SPECIES + i];
                let scale = row_scale(i).max(1e-300);
                assert!(
                    (an - fd).abs() <= 1e-6 * scale,
                    "jac[{i},{j}] at ({lr}, {lt}): {an:e} vs {fd:e}"
                );
            }
        }
    }
}

fn face(conv: bool) -> [f64; 9] {
    // t, rho, p, kap, cp, grad_ad, delta, r, lum: a solar-like interior
    // face; the luminosity sets whether grad_rad exceeds grad_ad.
    [
        5e6,
        2.0,
        2e15,
        10.0,
        3.4e8,
        0.4,
        1.0,
        0.4 * R_SUN,
        if conv { 30.0 * L_SUN } else { 0.3 * L_SUN },
    ]
}

fn mlt_eval<R: Real>(v: [R; 9]) -> [R; 3] {
    let f = FaceIn {
        t: v[0],
        rho: v[1],
        p: v[2],
        kap: v[3],
        cp: v[4],
        grad_ad: v[5],
        delta: v[6],
        b_ledoux: R::cst(0.0),
        m: 0.5 * M_SUN,
        r: v[7],
        lum: v[8],
    };
    let o = mlt(&f, 1.8);
    [o.grad_rad, o.grad_t, o.d_mix]
}

#[test]
fn mlt_partials_match_central_differences_on_both_branches() {
    for conv in [true, false] {
        let x0 = face(conv);
        let duals: [Dual<Exact, 9>; 9] =
            std::array::from_fn(|i| Dual::var(x0[i], i));
        let an = mlt_eval(duals);
        assert_eq!(an[2].v > 0.0, conv, "branch");
        for i in 0..9 {
            for (o, a) in an.iter().enumerate() {
                let g = |v: f64| {
                    let mut x = x0;
                    x[i] = v;
                    mlt_eval(x.map(P1::new))[o].val()
                };
                // Relative step in each input.
                let h = H * x0[i];
                let fd = (g(x0[i] + h) - g(x0[i] - h)) / (2.0 * h);
                let scale = a.v.abs() / x0[i];
                assert!(
                    (a.d[i] - fd).abs() <= RTOL * scale.max(1e-300),
                    "mlt output {o} input {i} conv {conv}: {:e} vs {fd:e}",
                    a.d[i]
                );
            }
        }
    }
}

#[test]
fn mlt_temperature_gradient_lies_between_adiabatic_and_radiative() {
    let o = mlt_eval(face(true).map(P1::new));
    let (rad, t) = (o[0].val(), o[1].val());
    assert!(0.4 < t && t < rad, "grad_T {t} outside (0.4, {rad})");
}

#[test]
fn grey_atmosphere_provider_partials_match_central_differences() {
    // The surface cell's opacity at (lr, lt) and its partials come from the
    // toy opacity, so the ln rho and ln T partials of the boundary values
    // include the opacity dependence.
    let x = composition();
    let (lr, lt) = (Exact::ln(1e-9), Exact::ln(3e4));
    let kap_at = |r: f64, t: f64| {
        kap(
            Dual::<Exact, 2>::var(r, 0),
            Dual::var(t, 1),
            x[H1],
            metals(&x),
        )
    };
    let k0 = kap_at(lr, lt);
    let mass = 1.3 * M_SUN;
    let (ln_r, lum) = (Exact::ln(0.9 * R_SUN), 2.5 * L_SUN);
    let mut out = AtmOut::default();
    let input = SurfaceInput {
        mass,
        ln_r,
        lum,
        kap: k0.v,
        d_kap: k0.d,
    };
    let mut w = CostCounters::default();
    Provider::<Exact>::eval_batch(
        &GreyAtmosphere,
        BatchKey::default(),
        &input,
        &mut out,
        &mut (),
        &mut w,
    )
    .unwrap();
    let g = |r: f64, l: f64, rho: f64, t: f64| {
        let o = grey(
            mass,
            P1::new(r),
            P1::new(l),
            P1::new(kap_at(rho, t).v),
            P1::new(2.0 / 3.0),
        );
        [o.ln_t.val(), o.ln_p.val()]
    };
    for q in 0..2 {
        let fd_r = (g(ln_r + H, lum, lr, lt)[q] - g(ln_r - H, lum, lr, lt)[q])
            / (2.0 * H);
        let hl = H * lum;
        let fd_l = (g(ln_r, lum + hl, lr, lt)[q]
            - g(ln_r, lum - hl, lr, lt)[q])
            / (2.0 * hl);
        let fd_rho = (g(ln_r, lum, lr + H, lt)[q]
            - g(ln_r, lum, lr - H, lt)[q])
            / (2.0 * H);
        let fd_t = (g(ln_r, lum, lr, lt + H)[q] - g(ln_r, lum, lr, lt - H)[q])
            / (2.0 * H);
        close(out.d_ln_r[q], fd_r, 1.0, "grey/dlnR");
        close(out.d_lum[q] * lum, fd_l * lum, 1.0, "grey/dL");
        close(out.d_ln_rho[q], fd_rho, 1.0, "grey/dlnrho");
        close(out.d_ln_t[q], fd_t, 1.0, "grey/dlnT");
    }
    // At tau = 2/3 the temperature does not depend on the opacity; the
    // pressure does.
    assert_eq!(out.d_ln_rho[0], 0.0);
    assert!(out.d_ln_rho[1].abs() > 1e-3);
}

#[test]
fn grey_atmosphere_reproduces_the_effective_temperature_at_two_thirds() {
    // T^4 = 3/4 Teff^4 (tau + 2/3) gives T = Teff at tau = 2/3.
    let (mass, r, lum) = (M_SUN, R_SUN, L_SUN);
    let o = grey(
        mass,
        P1::new(Exact::ln(r)),
        P1::new(lum),
        P1::new(0.3),
        P1::new(2.0 / 3.0),
    );
    let teff4 = lum
        / (4.0
            * spyres_next_toy::consts::PI
            * r
            * r
            * spyres_next_toy::consts::SIGMA_SB);
    let t = Exact::exp(o.ln_t.val());
    assert!(((t * t) * (t * t) / teff4 - 1.0).abs() < 1e-13);
}
