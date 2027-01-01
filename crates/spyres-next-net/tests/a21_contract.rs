//! The composed `approx21` evaluation (#2228) against the frozen one, and
//! its derivatives against finite differences, on a synthetic grid of
//! states: cool hydrogen burning, helium burning, silicon burning and
//! near nuclear statistical equilibrium. Needs no captured models.
//!
//! Against the frozen engine (`Frozen` semantics, which keep MESA's
//! derivative conventions): energy and abundance rates are normalised by
//! the gross energy and species fluxes, since in near-equilibrium zones
//! the net values are the small difference of large opposing fluxes and
//! both engines carry a rounding error of about `1e-16` times gross.
//!
//! Against finite differences (`Consistent` semantics, the default):
//! Richardson-extrapolated central differences in `ln T`, `ln rho` and
//! `X_j` (abar, zbar and ye fixed). The `ln T` step is `2.5e-5`: the
//! photodisintegration rates have `d ln r/d ln T` up to about 700, and at
//! the step `1e-4` the extrapolated difference keeps a truncation error of
//! `8e-8` of the gross flux (it falls 26-fold at a 4-fold smaller step). Each error is normalised by the
//! largest of the analytic value, the difference, and the gross flux of
//! the output (divided by `X_j` for composition derivatives).
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_const::QCONV;
use spyres_math::Quad;
use spyres_net::approx21::Approx21Indices;
use spyres_net::{
    eval_net_with_work, with_thread_local_work, NetGeneralInfo, NetWorkOutputs,
    NUM_RVS,
};
use spyres_next_net::a21::{A21Balance, A21Program, Semantics};
use spyres_next_net::a21net::{A21Net, A21Ws};
use spyres_next_net::math::PolyFast;
use spyres_next_num::{Exact, MathPolicy};
use spyres_rates::ScreeningMode;

const NET: &str = "approx21.net";

struct State {
    name: &'static str,
    x: Vec<f64>,
    lt: f64,
    lr: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
}

fn states(g: &NetGeneralInfo) -> Vec<State> {
    let cat = NuclideCatalog::builtin_ref();
    let names: Vec<String> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().name.clone())
        .collect();
    let mk = |name: &'static str, lt: f64, lr: f64, mix: &[(&str, f64)]| {
        let mut x = vec![1e-12; names.len()];
        for &(s, v) in mix {
            let k = names
                .iter()
                .position(|n| n == s)
                .unwrap_or_else(|| panic!("{s} not in {NET}"));
            x[k] = v;
        }
        let sum: f64 = x.iter().sum();
        for v in &mut x {
            *v /= sum;
        }
        let c = get_composition_info(cat, &g.chem_id, &x, true).unwrap();
        State {
            name,
            x,
            lt,
            lr,
            abar: c.abar,
            zbar: c.zbar,
            z2bar: c.z2bar,
            ye: c.ye,
        }
    };
    let h = [
        ("h1", 0.70),
        ("he3", 1e-4),
        ("he4", 0.28),
        ("c12", 0.003),
        ("n14", 0.008),
        ("o16", 0.007),
        ("ne20", 0.0015),
        ("mg24", 6e-4),
        ("si28", 7e-4),
        ("fe56", 1.2e-3),
    ];
    let he = [
        ("he4", 0.90),
        ("c12", 0.05),
        ("o16", 0.03),
        ("n14", 0.01),
        ("ne20", 0.005),
        ("mg24", 0.002),
        ("fe56", 1.2e-3),
    ];
    let si = [
        ("si28", 0.45),
        ("s32", 0.2),
        ("ar36", 0.08),
        ("ca40", 0.06),
        ("ti44", 0.01),
        ("cr48", 0.01),
        ("fe52", 0.02),
        ("fe54", 0.08),
        ("fe56", 0.02),
        ("ni56", 0.07),
        ("he4", 1e-4),
        ("prot", 1e-7),
        ("neut", 1e-12),
        ("o16", 1e-3),
    ];
    let nse = [
        ("fe54", 0.35),
        ("fe56", 0.25),
        ("ni56", 0.2),
        ("cr56", 0.05),
        ("fe52", 0.02),
        ("he4", 0.08),
        ("prot", 0.03),
        ("neut", 2e-4),
        ("si28", 0.01),
        ("s32", 0.005),
        ("ca40", 0.002),
        ("ti44", 1e-3),
        ("cr48", 2e-3),
    ];
    vec![
        mk("cool H burning", 7.2, 2.0, &h),
        mk("cool H burning, hotter", 7.5, 1.5, &h),
        mk("He burning", 8.2, 4.0, &he),
        mk("He burning, hot", 8.6, 5.0, &he),
        mk("Si burning", 9.5, 7.5, &si),
        mk("near equilibrium", 9.8, 8.5, &nse),
        mk("near equilibrium, hot", 9.9, 9.0, &nse),
    ]
}

struct Frz {
    eps: [f64; 3],
    dxdt: Vec<f64>,
    ddt: Vec<f64>,
    ddr: Vec<f64>,
    ddx: Vec<f64>,
    dex: Vec<f64>,
    cats: Vec<f64>,
}

fn frozen(g: &NetGeneralInfo, s: &State, rf: &[f64]) -> Frz {
    let (t, rho) = (Exact::pow(10.0, s.lt), Exact::pow(10.0, s.lr));
    with_thread_local_work(g, |w| {
        let mut dydt = [[Quad::ZERO; NUM_RVS]; 32];
        let r = eval_net_with_work(
            g,
            w,
            &mut dydt[..g.num_isos],
            false,
            &s.x,
            t,
            s.lt,
            rho,
            s.lr,
            s.abar,
            s.zbar,
            s.z2bar,
            s.ye,
            0.0,
            0.0,
            0.0,
            rf,
            1.0,
            ScreeningMode::Chugunov,
            g.use_3a_fl87,
            false,
        )
        .expect("frozen");
        let NetWorkOutputs::DirectCgs {
            eps_nuc_categories,
            d_eps_nuc_dx,
            dxdt,
            d_dxdt_dt,
            d_dxdt_drho,
            d_dxdt_dx,
            ..
        } = w.outputs()
        else {
            panic!("molar outputs")
        };
        Frz {
            eps: [r.0, r.1.unwrap(), r.2.unwrap()],
            dxdt: dxdt.to_vec(),
            ddt: d_dxdt_dt.unwrap().to_vec(),
            ddr: d_dxdt_drho.unwrap().to_vec(),
            ddx: d_dxdt_dx.unwrap().to_vec(),
            dex: d_eps_nuc_dx.unwrap().to_vec(),
            cats: eps_nuc_categories.to_vec(),
        }
    })
}

fn setup() -> (NetGeneralInfo, Vec<f64>) {
    let g = NetGeneralInfo::from_name(NET).unwrap();
    let rf = vec![1.0; g.num_reactions];
    let s = &states(&g)[0];
    frozen(&g, s, &rf); // sets the approx21 positions
    (g, rf)
}

/// A degeneracy that moves with `ln T` and `ln rho`, with its exact
/// partials (`[eta, d/d ln rho, d/d ln T]`), so that finite differences in
/// `T` and `rho` reach the weak rates' `eta` terms (#2205): the linear
/// form of [`test_eta`] in natural logarithms, not an EOS value.
fn moving_eta(ln_t: f64, ln_r: f64) -> [f64; 3] {
    let ln10 = core::f64::consts::LN_10;
    [
        0.4 * ln_r / ln10 - 0.5 * ln_t / ln10 + 1.5,
        0.4 / ln10,
        -0.5 / ln10,
    ]
}

/// Evaluates at `ln T`, `ln rho` with [`moving_eta`] (finite differences).
fn eval(
    n: &A21Net,
    ws: &mut A21Ws,
    s: &State,
    x: &[f64],
    ln_t: f64,
    ln_r: f64,
    rf: &[f64],
) {
    let (t, rho) = (Exact::exp(ln_t), Exact::exp(ln_r));
    n.eval::<PolyFast>(
        ws,
        x,
        t,
        ln_t / core::f64::consts::LN_10,
        rho,
        s.abar,
        s.zbar,
        s.ye,
        moving_eta(ln_t, ln_r),
        rf,
    )
    .unwrap();
}

/// Evaluates at the state's own `T = 10^lt`, `log T = lt`, as the frozen
/// call does (rates depend on `log T` steeply, so a one-ulp difference in
/// it shows at `1e-13`).
fn eval_at(n: &A21Net, ws: &mut A21Ws, s: &State, rf: &[f64]) {
    let (t, rho) = (Exact::pow(10.0, s.lt), Exact::pow(10.0, s.lr));
    n.eval::<PolyFast>(
        ws, &s.x, t, s.lt, rho, s.abar, s.zbar, s.ye, [0.0; 3], rf,
    )
    .unwrap();
}

/// A degeneracy `[eta, d/d ln rho, d/d ln T]` for batch tests at
/// `log10 T = lt`, `log10 rho = lr`: a test input of the size the EOS gives
/// in hot zones (#2205), not an EOS value.
fn test_eta(lt: f64, lr: f64) -> [f64; 3] {
    [0.4 * lr - 0.5 * lt + 1.5, 1.2, -2.5]
}

fn maxabs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, a| m.max(a.abs()))
}

#[test]
fn composed_matches_frozen_within_rounding_of_the_gross_flux() {
    let (g, rf) = setup();
    let n = A21Net::compile_with::<PolyFast>(
        &g,
        Semantics::Frozen,
        A21Balance::AsMesa,
    )
    .unwrap();
    let mut ws = n.workspace();
    let ns = g.num_isos;
    let mut worst = [0.0_f64; 6];
    for s in states(&g) {
        let f = frozen(&g, &s, &rf);
        eval_at(&n, &mut ws, &s, &rf);
        let (gsp, ge) = n.gross(&ws, Exact::pow(10.0, s.lt));
        let r =
            |a: f64, b: f64, sc: f64| (a - b).abs() / sc.max(f64::MIN_POSITIVE);
        let e = [
            r(ws.eps_nuc, f.eps[0], ge.max(f.eps[0].abs())),
            r(ws.d_eps_nuc_dt, f.eps[1], f.eps[1].abs()),
            r(ws.d_eps_nuc_drho, f.eps[2], f.eps[2].abs()),
            (0..ns)
                .map(|i| r(ws.dxdt[i], f.dxdt[i], gsp[i].max(f.dxdt[i].abs())))
                .fold(0.0, f64::max),
            (0..ns)
                .map(|i| {
                    r(ws.d_dxdt_dt[i], f.ddt[i], maxabs(&f.ddt)).max(r(
                        ws.d_dxdt_drho[i],
                        f.ddr[i],
                        maxabs(&f.ddr),
                    ))
                })
                .fold(0.0, f64::max),
            (0..ns * ns)
                .map(|k| r(ws.d_dxdt_dx[k], f.ddx[k], maxabs(&f.ddx)))
                .fold(0.0, f64::max)
                .max(
                    (0..ns)
                        .map(|j| {
                            r(ws.d_eps_nuc_dx[j], f.dex[j], maxabs(&f.dex))
                        })
                        .fold(0.0, f64::max),
                ),
        ];
        for (w, v) in worst.iter_mut().zip(e) {
            *w = w.max(v);
        }
        let bounds = [2e-14; 6];
        for (k, (v, b)) in e.iter().zip(bounds).enumerate() {
            assert!(
                *v < b,
                "{}: quantity {k} differs by {v:e} (bound {b:e})",
                s.name
            );
        }
    }
    eprintln!("worst: eps/gross {:.1e}, deps/dT {:.1e}, deps/drho {:.1e}, dX/dt/gross {:.1e}, d dXdt/dT,drho {:.1e}, Jacobian {:.1e}", worst[0], worst[1], worst[2], worst[3], worst[4], worst[5]);
}

#[test]
fn categories_match_frozen_relative_to_the_largest_category() {
    // MESA's eps_nuc_categories (pp, cno, tri_alpha, ...), which the
    // star's history and its burning-gradient mesh factors read.
    let (info, rf) = setup();
    let net = A21Net::compile_with::<PolyFast>(
        &info,
        Semantics::Frozen,
        A21Balance::AsMesa,
    )
    .unwrap();
    let mut ws = net.workspace();
    let mut worst = 0.0_f64;
    for state in states(&info) {
        let fz = frozen(&info, &state, &rf);
        eval_at(&net, &mut ws, &state, &rf);
        let scale = maxabs(&fz.cats);
        if scale == 0.0 {
            continue;
        }
        for (cat, (mine, frozen)) in ws.cats.iter().zip(&fz.cats).enumerate() {
            let diff = (mine - frozen).abs() / scale;
            worst = worst.max(diff);
            assert!(
                diff < 2e-14,
                "{}: category {cat} {mine:e} vs {frozen:e}",
                state.name
            );
        }
    }
    eprintln!("worst category difference / largest: {worst:.1e}");
}

fn rich(mut f: impl FnMut(f64) -> Vec<f64>, h: f64) -> Vec<f64> {
    let (p1, m1, p2, m2) = (f(h), f(-h), f(h / 2.0), f(-h / 2.0));
    (0..p1.len())
        .map(|k| {
            (4.0 * (p2[k] - m2[k]) / h - (p1[k] - m1[k]) / (2.0 * h)) / 3.0
        })
        .collect()
}

#[test]
fn consistent_derivatives_match_finite_differences() {
    let (g, rf) = setup();
    let n = A21Net::compile::<PolyFast>(&g).unwrap();
    let mut ws = n.workspace();
    let ns = g.num_isos;
    let ln10 = core::f64::consts::LN_10;
    let out = |ws: &A21Ws| {
        let mut v = vec![ws.eps_nuc];
        v.extend_from_slice(&ws.dxdt);
        v
    };
    let mut worst = [0.0_f64; 3];
    let mut report = Vec::new();
    for s in states(&g) {
        let (lt, lr) = (s.lt * ln10, s.lr * ln10);
        let (t, rho) = (Exact::exp(lt), Exact::exp(lr));
        eval(&n, &mut ws, &s, &s.x, lt, lr, &rf);
        let w0 = ws.clone();
        let (gsp, ge) = n.gross(&ws, t);
        let mut gross = vec![ge];
        gross.extend_from_slice(&gsp);
        let mut an_t = vec![w0.d_eps_nuc_dt * t];
        an_t.extend(w0.d_dxdt_dt.iter().map(|d| d * t));
        let mut an_r = vec![w0.d_eps_nuc_drho * rho];
        an_r.extend(w0.d_dxdt_drho.iter().map(|d| d * rho));
        let fd_t = rich(
            |h| {
                eval(&n, &mut ws, &s, &s.x, lt + h, lr, &rf);
                out(&ws)
            },
            2.5e-5,
        );
        let fd_r = rich(
            |h| {
                eval(&n, &mut ws, &s, &s.x, lt, lr + h, &rf);
                out(&ws)
            },
            1e-4,
        );
        let err = |an: f64, fd: f64, gr: f64| {
            (an - fd).abs()
                / an.abs().max(fd.abs()).max(gr).max(f64::MIN_POSITIVE)
        };
        for k in 0..=ns {
            let (et, er) = (
                err(an_t[k], fd_t[k], gross[k]),
                err(an_r[k], fd_r[k], gross[k]),
            );
            worst[0] = worst[0].max(et);
            worst[1] = worst[1].max(er);
            if et >= 1e-7 || er >= 1e-7 {
                report.push(format!("{}: output {k}: d/dlnT an {:e} fd {:e} ({et:.1e}); d/dlnrho an {:e} fd {:e} ({er:.1e})", s.name, an_t[k], fd_t[k], an_r[k], fd_r[k]));
            }
        }
        for j in 0..ns {
            if s.x[j] < 1e-9 {
                continue;
            }
            let h = 1e-4 * s.x[j];
            let fd = rich(
                |d| {
                    let mut x = s.x.clone();
                    x[j] += d;
                    eval(&n, &mut ws, &s, &x, lt, lr, &rf);
                    out(&ws)
                },
                h,
            );
            let mut an = vec![w0.d_eps_nuc_dx[j]];
            an.extend((0..ns).map(|i| w0.d_dxdt_dx[i * ns + j]));
            for k in 0..=ns {
                let e = err(an[k], fd[k], gross[k] / s.x[j]);
                worst[2] = worst[2].max(e);
                if e >= 1e-7 {
                    report.push(format!(
                        "{}: output {k} / dX_{j}: an {:e} fd {:e} ({e:.1e})",
                        s.name, an[k], fd[k]
                    ));
                }
            }
        }
    }
    eprintln!("worst FD inconsistency (/gross): d/dlnT {:.1e}, d/dlnrho {:.1e}, d/dX {:.1e}", worst[0], worst[1], worst[2]);
    assert!(
        report.is_empty(),
        "{} derivatives off:\n{}",
        report.len(),
        report.join("\n")
    );
}

/// The provider evaluates `approx21` through the same interface as the
/// general networks, and fills `NetOut` (molar, `ln T`, `ln rho`,
/// column-major) and `eval_zone` from the composed evaluation exactly.
fn provider_run<P: MathPolicy>() {
    use spyres_next_engine::micro::{BatchKey, NetOut, Provider, ThermoBatch};
    use spyres_next_engine::state::SpeciesMajor;
    use spyres_next_net::provider::{CompiledNetwork, NetHints, ZoneNet};
    use spyres_next_num::{Arithmetic, CostCounters};
    let net = CompiledNetwork::from_name(NET).unwrap();
    assert!(net.is_approx21());
    let g = NetGeneralInfo::from_name(NET).unwrap();
    let ni = net.n_species();
    let st = states(&g);
    let n = st.len();
    let ln10 = spyres_const::LN10;
    let mut xs = SpeciesMajor::zeros(ni, n);
    for (k, s) in st.iter().enumerate() {
        for i in 0..ni {
            xs.set(i, k, s.x[i]);
        }
    }
    let batch = ThermoBatch {
        first_zone: 0,
        ln_rho: st.iter().map(|s| s.lr * ln10).collect(),
        ln_t: st.iter().map(|s| s.lt * ln10).collect(),
        abar: st.iter().map(|s| s.abar).collect(),
        zbar: st.iter().map(|s| s.zbar).collect(),
        x: xs,
        eta: st.iter().map(|s| test_eta(s.lt, s.lr)).collect(),
    };
    let (mut out, mut hints, mut work) = (
        NetOut::default(),
        NetHints::default(),
        CostCounters::default(),
    );
    Provider::<P>::eval_batch(
        &net,
        BatchKey::new(1, 0),
        &batch,
        &mut out,
        &mut hints,
        &mut work,
    )
    .unwrap();
    // The composed network directly, with the same policy and inputs.
    let a21 = A21Net::compile::<Exact>(&g).unwrap();
    let mut ws = a21.workspace();
    let mut pws = net.workspace();
    let mut zn = ZoneNet::default();
    let cat = NuclideCatalog::builtin_ref();
    let a: Vec<f64> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().z_plus_n as f64)
        .collect();
    for (k, s) in st.iter().enumerate() {
        let (lt, lr) = (batch.ln_t[k], batch.ln_rho[k]);
        let (t, rho) = (Exact::exp(lt), Exact::exp(lr));
        let ye = get_composition_info(cat, &g.chem_id, &s.x, true)
            .unwrap()
            .ye;
        match P::ARITHMETIC {
            Arithmetic::Exact => a21.eval::<Exact>(
                &mut ws,
                &s.x,
                t,
                lt / ln10,
                rho,
                s.abar,
                s.zbar,
                ye,
                batch.eta[k],
                &vec![1.0; g.num_reactions],
            ),
            Arithmetic::Fast => a21.eval::<PolyFast>(
                &mut ws,
                &s.x,
                t,
                lt / ln10,
                rho,
                s.abar,
                s.zbar,
                ye,
                batch.eta[k],
                &vec![1.0; g.num_reactions],
            ),
        }
        .unwrap();
        net.eval_zone::<P>(
            &mut pws,
            &s.x,
            lr,
            lt,
            s.abar,
            s.zbar,
            batch.eta[k],
            &mut zn,
        )
        .unwrap();
        assert_eq!(
            out.eps_nuc.val[k].to_bits(),
            ws.eps_nuc.to_bits(),
            "{}",
            s.name
        );
        assert_eq!(
            out.eps_nuc.d_ln_t[k].to_bits(),
            (ws.d_eps_nuc_dt * t).to_bits(),
            "{}",
            s.name
        );
        assert_eq!(
            out.eps_nuc.d_ln_rho[k].to_bits(),
            (ws.d_eps_nuc_drho * rho).to_bits(),
            "{}",
            s.name
        );
        assert_eq!(zn.eps_nuc.to_bits(), ws.eps_nuc.to_bits(), "{}", s.name);
        assert_eq!(
            zn.eps_neu_total.to_bits(),
            ws.eps_neu.to_bits(),
            "{}",
            s.name
        );
        let (dy, _, _, jm) = ws.molar();
        let blk = &out.jac[k * ni * ni..(k + 1) * ni * ni];
        for i in 0..ni {
            assert_eq!(
                out.dydt[i * n + k].to_bits(),
                dy[i].to_bits(),
                "{} dydt {i}",
                s.name
            );
            // dY/dt and dX/dt agree up to the conversion's rounding.
            assert!(
                (dy[i] * a[i] - ws.dxdt[i]).abs() <= 1e-15 * ws.dxdt[i].abs(),
                "{} dX/dt {i}",
                s.name
            );
            assert_eq!(
                zn.d_eps_dy[i].to_bits(),
                (ws.d_eps_nuc_dx[i] * a[i]).to_bits(),
                "{} deps/dY {i}",
                s.name
            );
            for j in 0..ni {
                assert_eq!(
                    blk[j * ni + i].to_bits(),
                    jm[i * ni + j].to_bits(),
                    "{} jac {i},{j}",
                    s.name
                );
                assert_eq!(
                    zn.jac[j * ni + i].to_bits(),
                    jm[i * ni + j].to_bits(),
                    "{} zone jac {i},{j}",
                    s.name
                );
            }
        }
    }
}

#[test]
fn provider_fills_netout_from_the_composed_approx21_under_exact_policy() {
    provider_run::<Exact>();
}

#[test]
fn provider_fills_netout_from_the_composed_approx21_under_fast_policy() {
    provider_run::<spyres_next_num::Fast>();
}

/// Mass numbers of the network's species.
#[allow(clippy::cast_precision_loss)]
fn mass_numbers(g: &NetGeneralInfo) -> Vec<f64> {
    let cat = NuclideCatalog::builtin_ref();
    g.chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().z_plus_n as f64)
        .collect()
}

#[test]
fn every_approx21_flux_conserves_mass_number_once_he3_ag_is_counted_once() {
    // Term by term over all states (#526): sum_i nu_if A_i phi_f collected
    // by abundance monomial and rate product, with `1 - rate` factors
    // expanded and the N15 (p,g) fraction written as 1 - (p,a) fraction
    // (`net/private/net_approx21.f90:235`). As MESA the he3(a,g) product
    // alone is left, four baryons per reaction; conserving, nothing is
    // left beyond the rounding of the merged coefficients.
    let (g, _) = setup();
    let a = mass_numbers(&g);
    let idx = Approx21Indices::try_from_net(&g).unwrap();
    let left = |b: A21Balance| -> Vec<(f64, String)> {
        A21Program::compile(&g, b)
            .unwrap()
            .balance_terms(&a, &[(idx.ifg, idx.ifa)])
            .into_iter()
            .filter(|(c, ab, _)| c.abs() > 8.0 * f64::EPSILON * ab)
            .map(|(c, _, l)| (c, l))
            .collect()
    };
    let he3ag = format!("y[{}]*y[{}]*r[{}]", idx.ihe3, idx.ihe4, idx.irhe3ag);
    assert_eq!(left(A21Balance::AsMesa), vec![(4.0, he3ag)], "as MESA");
    assert_eq!(left(A21Balance::Conserving), vec![], "conserving");
}

#[test]
fn approx21_mass_number_rate_vanishes_to_rounding_on_a_grid_of_states() {
    // sum_i A_i dY_i/dt = sum_i dX_i/dt and its X_j derivatives (column
    // sums of the Jacobian, times X_j), normalised by the gross species
    // flux; as MESA the he3(a,g) leak shows in hydrogen-burning states.
    let (g, rf) = setup();
    let ns = g.num_isos;
    let ln10 = core::f64::consts::LN_10;
    let qsum = |v: &mut dyn Iterator<Item = f64>| {
        v.fold(Quad::ZERO, |q, x| q + Quad::from_f64(x)).to_f64()
    };
    for b in [A21Balance::Conserving, A21Balance::AsMesa] {
        let n = A21Net::compile_with::<PolyFast>(&g, Semantics::Consistent, b)
            .unwrap();
        let mut ws = n.workspace();
        let mut worst = [0.0_f64; 2];
        for s in states(&g) {
            for dlt in [-0.3, -0.15, 0.0, 0.15, 0.3] {
                for dlr in [-1.0, 0.0, 1.0] {
                    let (lt, lr) = (s.lt + dlt, s.lr + dlr);
                    eval(&n, &mut ws, &s, &s.x, lt * ln10, lr * ln10, &rf);
                    let (gsp, _) = n.gross(&ws, Exact::exp(lt * ln10));
                    let gross = gsp.iter().sum::<f64>().max(f64::MIN_POSITIVE);
                    let val = qsum(&mut ws.dxdt.iter().copied()).abs() / gross;
                    let jac = (0..ns)
                        .map(|j| {
                            let c = qsum(
                                &mut (0..ns).map(|i| ws.d_dxdt_dx[i * ns + j]),
                            );
                            (c * s.x[j]).abs() / gross
                        })
                        .fold(0.0, f64::max);
                    worst[0] = worst[0].max(val);
                    worst[1] = worst[1].max(jac);
                    if b == A21Balance::Conserving {
                        assert!(
                            val < 1e-14 && jac < 1e-14,
                            "{} (log T {lt:.2}, log rho {lr:.2}): sum dX/dt {val:e}, column sum {jac:e} of gross",
                            s.name
                        );
                    }
                }
            }
        }
        eprintln!(
            "{}: worst |sum dX/dt| {:.1e}, worst |column sum| X_j {:.1e} of gross",
            b.name(),
            worst[0],
            worst[1]
        );
        if b == A21Balance::AsMesa {
            assert!(worst[0] > 1e-8, "as MESA the leak shows: {:e}", worst[0]);
        }
    }
}

#[test]
fn approx21_energy_is_the_mass_excess_change_of_the_abundance_rates() {
    // eps_nuc + eps_neu = -N_A sum_i Delta_i dY_i/dt with the catalogue
    // mass excesses, summed in Quad; normalised by the gross energy. The
    // corrected He4 rate and the energy come from the same fluxes.
    let (info, rf) = setup();
    let cat = NuclideCatalog::builtin_ref();
    let mass = mass_numbers(&info);
    let dm: Vec<f64> = info
        .chem_id
        .iter()
        .map(|&c| cat.get_mass_excess(c).unwrap())
        .collect();
    let mut shift = 0.0_f64;
    for bal in [A21Balance::Conserving, A21Balance::AsMesa] {
        let net =
            A21Net::compile_with::<PolyFast>(&info, Semantics::Consistent, bal)
                .unwrap();
        let mut ws = net.workspace();
        for st in states(&info) {
            eval_at(&net, &mut ws, &st, &rf);
            let (_, ge) = net.gross(&ws, Exact::pow(10.0, st.lt));
            let mut q = Quad::ZERO;
            for i in 0..info.num_isos {
                q += Quad::from_f64(dm[i])
                    * Quad::from_f64(ws.dxdt[i] / mass[i]);
            }
            let want = (-q * Quad::from_f64(QCONV)).to_f64();
            let got = ws.eps_nuc + ws.eps_neu;
            let rel = (got - want).abs() / ge.max(f64::MIN_POSITIVE);
            assert!(
                rel < 1e-14,
                "{} {}: eps {got:e} vs {want:e} ({rel:e} of gross)",
                bal.name(),
                st.name
            );
            if bal == A21Balance::Conserving && st.name == "cool H burning" {
                shift = ws.eps_nuc;
            } else if bal == A21Balance::AsMesa && st.name == "cool H burning" {
                eprintln!(
                    "cool H burning: eps_nuc as MESA {:e}, conserving {shift:e} (relative change {:.1e})",
                    ws.eps_nuc,
                    (shift - ws.eps_nuc).abs() / ws.eps_nuc.abs()
                );
            }
        }
    }
}

/// The weak rates resolved once per network (#2228) give the frozen
/// `eval1_weak_rate` bit for bit on a grid of temperature (through both
/// weaklib blend edges, low and high `Z`, and across table rows), density
/// and `Ye`.
#[test]
fn weak_plan_matches_eval1_weak_rate_bit_for_bit() {
    use spyres_next_net::weak_plan::WeakRate;
    let g = NetGeneralInfo::from_name("approx21_cr60_plus_co56.net").unwrap();
    let cat = NuclideCatalog::builtin_ref();
    let id =
        |n: &str| u16::try_from(cat.get_nuclide_index(n).unwrap()).unwrap();
    let (ni, co, fe) = (id("ni56"), id("co56"), id("fe56"));
    let blend = spyres_rates::weaklib_blend();
    let mut t9s: Vec<f64> = (0..=120)
        .map(|i| spyres_math::pow(10.0, -3.0 + 0.04 * f64::from(i)))
        .collect();
    for edge in [
        blend.t9_weaklib_full_off,
        blend.t9_weaklib_full_on,
        blend.t9_weaklib_full_off_hi_z,
        blend.t9_weaklib_full_on_hi_z,
    ] {
        for f in [1.0 - 1e-12, 1.0, 1.0 + 1e-12, 1.5] {
            t9s.push(edge * f);
        }
    }
    let mut n = 0;
    for (name, pair) in
        [("rni56ec_to_co56", [ni, co]), ("rco56ec_to_fe56", [co, fe])]
    {
        let w = WeakRate::resolve(name, pair).unwrap();
        for &t9 in &t9s {
            for lr in [-4.0, -1.0, 0.5, 2.0, 4.7, 7.3, 9.0] {
                for ye in [0.42, 0.5, 0.5 + 1e-9, 0.56] {
                    let (t, rho) = (t9 * 1e9, spyres_math::pow(10.0, lr));
                    let ours = w.eval(&g, t, ye, rho);
                    let frz = spyres_net::weak_eval::eval1_weak_rate(
                        1,
                        name,
                        pair,
                        t,
                        ye,
                        rho,
                        0.0,
                        0.0,
                        1.0,
                        false,
                        g.user_weak_table(pair),
                        g.special_weak_rates.as_deref(),
                    );
                    match (ours, frz) {
                        (Ok(a), Ok(b)) => {
                            for (x, y) in [
                                (a.rate, b.rate),
                                (a.d_dln_t, b.d_rate_dln_t),
                                (a.d_dln_rho, b.d_rate_dln_rho),
                            ] {
                                assert_eq!(
                                    x.to_bits(),
                                    y.to_bits(),
                                    "{name} t9 {t9} rho {rho} ye {ye}"
                                );
                            }
                            n += 1;
                        }
                        (Err(_), Err(_)) => {}
                        (a, b) => panic!(
                            "{name} t9 {t9} rho {rho} ye {ye}: {a:?} vs {b:?}"
                        ),
                    }
                }
            }
        }
    }
    assert!(n > 5000, "{n} points compared");
}

/// The shortcuts of #2228 (weak rates resolved once, zero rate-table
/// intervals skipped, screening pairs read only by zero rates left
/// unevaluated) change no output bit: every output of the composed
/// network, with them and without, over a grid in `log T` through every
/// rate-table node (one ulp either side), in density, and in composition
/// (main-sequence mixtures with the iron-group and the free nucleons at
/// zero or at `1e-99`, and a burnt mixture), under both policies.
#[test]
fn shortcuts_change_no_output_bit_over_a_grid_in_t_rho_and_x() {
    let g = NetGeneralInfo::from_name("approx21_cr60_plus_co56.net").unwrap();
    let cat = NuclideCatalog::builtin_ref();
    let names: Vec<String> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().name.clone())
        .collect();
    let mix = |floor: f64, m: &[(&str, f64)]| {
        let mut x = vec![floor; names.len()];
        for &(s, v) in m {
            x[names.iter().position(|n| n == s).unwrap()] = v;
        }
        let sum: f64 = x.iter().sum();
        x.iter().map(|v| v / sum).collect::<Vec<f64>>()
    };
    let ms = [
        ("h1", 0.7),
        ("he3", 1e-5),
        ("he4", 0.28),
        ("c12", 2e-4),
        ("n14", 0.006),
        ("o16", 0.009),
        ("ne20", 0.002),
        ("mg24", 8e-4),
    ];
    let xs = [
        mix(0.0, &ms),
        mix(1e-99, &ms),
        mix(
            1e-99,
            &[("h1", 1e-30), ("he4", 0.98), ("c12", 0.01), ("o16", 0.01)],
        ),
        mix(
            1e-6,
            &[("o16", 0.6), ("ne20", 0.3), ("mg24", 0.05), ("si28", 0.05)],
        ),
    ];
    let grid = spyres_net::rate_cache::global_logttab();
    let mut lts = Vec::new();
    for &x in grid.iter().filter(|&&x| (6.5..=9.5).contains(&x)) {
        lts.extend([
            f64::from_bits(x.to_bits() - 1),
            x,
            f64::from_bits(x.to_bits() + 1),
        ]);
    }
    let fac = vec![1.0; g.num_reactions];
    let mut on = A21Net::compile::<Exact>(&g).unwrap();
    let mut off = A21Net::compile::<Exact>(&g).unwrap();
    on.set_shortcuts(true);
    off.set_shortcuts(false);
    let (mut wa, mut wb) = (on.workspace(), off.workspace());
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
    let mut n = 0;
    for (ix, x) in xs.iter().enumerate() {
        let c = get_composition_info(cat, &g.chem_id, x, true).unwrap();
        for (il, &lt) in lts.iter().enumerate() {
            for lr in [-1.0, 1.5, 3.0, 5.5, 8.0] {
                let (t, rho) =
                    (spyres_math::pow(10.0, lt), spyres_math::pow(10.0, lr));
                let fast = (il + ix) % 2 == 1;
                let run = |net: &A21Net, ws: &mut A21Ws| {
                    if fast {
                        net.eval::<PolyFast>(
                            ws, x, t, lt, rho, c.abar, c.zbar, c.ye, [0.0; 3],
                            &fac,
                        )
                    } else {
                        net.eval::<Exact>(
                            ws, x, t, lt, rho, c.abar, c.zbar, c.ye, [0.0; 3],
                            &fac,
                        )
                    }
                    .map_err(|e| e.0)
                };
                let (ra, rb) = (run(&on, &mut wa), run(&off, &mut wb));
                assert_eq!(ra, rb, "lt {lt} lr {lr} x {ix}");
                if ra.is_err() {
                    continue;
                }
                let at = format!("lt {lt} lr {lr} x {ix}");
                for (u, v) in [
                    (wa.eps_nuc, wb.eps_nuc),
                    (wa.d_eps_nuc_dt, wb.d_eps_nuc_dt),
                    (wa.d_eps_nuc_drho, wb.d_eps_nuc_drho),
                    (wa.eps_neu, wb.eps_neu),
                ] {
                    assert_eq!(u.to_bits(), v.to_bits(), "{at}");
                }
                assert_eq!(bits(&wa.cats), bits(&wb.cats), "{at}");
                assert_eq!(bits(&wa.dxdt), bits(&wb.dxdt), "{at}");
                assert_eq!(bits(&wa.d_dxdt_dt), bits(&wb.d_dxdt_dt), "{at}");
                assert_eq!(
                    bits(&wa.d_dxdt_drho),
                    bits(&wb.d_dxdt_drho),
                    "{at}"
                );
                assert_eq!(bits(&wa.d_dxdt_dx), bits(&wb.d_dxdt_dx), "{at}");
                assert_eq!(
                    bits(&wa.d_eps_nuc_dx),
                    bits(&wb.d_eps_nuc_dx),
                    "{at}"
                );
                let (ma, mb) = (wa.molar(), wb.molar());
                for (u, v) in
                    [(ma.0, mb.0), (ma.1, mb.1), (ma.2, mb.2), (ma.3, mb.3)]
                {
                    assert_eq!(bits(u), bits(v), "{at}");
                }
                let (qa, qb) = (wa.rates(), wb.rates());
                for (u, v) in [(qa.0, qb.0), (qa.1, qb.1), (qa.2, qb.2)] {
                    assert_eq!(bits(u), bits(v), "{at}");
                }
                n += 1;
            }
        }
    }
    assert!(n > 1000, "{n} states compared");
}

/// The structure's eps-only provider (#2228) fills `eps_nuc` with its
/// partials, `eps_neu_nuc` and `eps_cats` with the full provider's bits,
/// and nothing else (`n_species = 0`, empty species arrays), for
/// `approx21` and a general network, under both policies, over a grid in
/// `log T` through every rate-table node up to `log T = 9.3` (one ulp
/// either side; above it some `approx21` rates turn negative and the
/// batch fails, as the full provider does), density and composition.
fn eps_only_run<P: MathPolicy>(net_name: &str) {
    use spyres_next_engine::micro::{BatchKey, NetOut, Provider, ThermoBatch};
    use spyres_next_engine::state::SpeciesMajor;
    use spyres_next_net::provider::{CompiledNetwork, EpsOnly, NetHints};
    use spyres_next_num::CostCounters;
    use std::sync::Arc;
    let net = Arc::new(CompiledNetwork::from_name(net_name).unwrap());
    let eps = EpsOnly(Arc::clone(&net));
    let g = NetGeneralInfo::from_name(net_name).unwrap();
    let cat = NuclideCatalog::builtin_ref();
    let names: Vec<String> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().name.clone())
        .collect();
    let ni = names.len();
    let mix = |floor: f64, m: &[(&str, f64)]| {
        let mut x = vec![floor; ni];
        for &(s, v) in m {
            if let Some(k) = names.iter().position(|n| n == s) {
                x[k] = v;
            }
        }
        let sum: f64 = x.iter().sum();
        x.iter().map(|v| v / sum).collect::<Vec<f64>>()
    };
    let xs = [
        mix(
            0.0,
            &[
                ("h1", 0.7),
                ("he3", 1e-5),
                ("he4", 0.28),
                ("c12", 2e-4),
                ("n14", 0.006),
                ("o16", 0.009),
                ("ne20", 0.002),
                ("mg24", 8e-4),
            ],
        ),
        mix(
            1e-99,
            &[("h1", 0.3), ("he4", 0.68), ("n14", 0.01), ("o16", 0.01)],
        ),
        mix(1e-99, &[("he4", 0.98), ("c12", 0.01), ("o16", 0.01)]),
        mix(1e-6, &[("o16", 0.6), ("ne20", 0.3), ("mg24", 0.1)]),
    ];
    let grid = spyres_net::rate_cache::global_logttab();
    let mut lts = Vec::new();
    for &x in grid.iter().filter(|&&x| (6.5..=9.3).contains(&x)) {
        lts.extend([
            f64::from_bits(x.to_bits() - 1),
            x,
            f64::from_bits(x.to_bits() + 1),
        ]);
    }
    let ln10 = core::f64::consts::LN_10;
    let mut zones = Vec::new();
    for (ix, x) in xs.iter().enumerate() {
        for &lt in &lts {
            for lr in [-1.0, 1.5, 3.0, 5.5, 8.0] {
                zones.push((ix, x, lt, lr));
            }
        }
    }
    let nz = zones.len();
    let mut sx = SpeciesMajor::zeros(ni, nz);
    let (mut abar, mut zbar) = (Vec::new(), Vec::new());
    for (k, (_, x, _, _)) in zones.iter().enumerate() {
        for i in 0..ni {
            sx.set(i, k, x[i]);
        }
        let c = get_composition_info(cat, &g.chem_id, x, true).unwrap();
        abar.push(c.abar);
        zbar.push(c.zbar);
    }
    let batch = ThermoBatch {
        first_zone: 0,
        ln_rho: zones.iter().map(|z| z.3 * ln10).collect(),
        ln_t: zones.iter().map(|z| z.2 * ln10).collect(),
        abar,
        zbar,
        x: sx,
        eta: zones.iter().map(|z| test_eta(z.2, z.3)).collect(),
    };
    let (mut full, mut only) = (NetOut::default(), NetOut::default());
    let (mut h1, mut h2) = (NetHints::default(), NetHints::default());
    let mut w = CostCounters::default();
    Provider::<P>::eval_batch(
        &*net,
        BatchKey::new(1, 0),
        &batch,
        &mut full,
        &mut h1,
        &mut w,
    )
    .unwrap();
    // Twice: the second call is served from the zone memo.
    for _ in 0..2 {
        Provider::<P>::eval_batch(
            &eps,
            BatchKey::new(1, 0),
            &batch,
            &mut only,
            &mut h2,
            &mut w,
        )
        .unwrap();
        let bits =
            |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
        assert_eq!(only.n_species, 0);
        assert!(
            only.dydt.is_empty()
                && only.jac.is_empty()
                && only.d_eps_dy.is_empty()
        );
        assert!(
            only.d_dydt_d_ln_t.is_empty() && only.d_dydt_d_ln_rho.is_empty()
        );
        assert_eq!(
            bits(&only.eps_nuc.val),
            bits(&full.eps_nuc.val),
            "{net_name}"
        );
        assert_eq!(
            bits(&only.eps_nuc.d_ln_t),
            bits(&full.eps_nuc.d_ln_t),
            "{net_name}"
        );
        assert_eq!(
            bits(&only.eps_nuc.d_ln_rho),
            bits(&full.eps_nuc.d_ln_rho),
            "{net_name}"
        );
        assert_eq!(
            bits(&only.eps_neu_nuc),
            bits(&full.eps_neu_nuc),
            "{net_name}"
        );
        assert_eq!(bits(&only.eps_cats), bits(&full.eps_cats), "{net_name}");
    }
    assert!(nz > 1000, "{nz} zones");
}

#[test]
fn eps_only_provider_matches_the_full_provider_bit_for_bit_on_approx21_exact() {
    eps_only_run::<Exact>("approx21_cr60_plus_co56.net");
}

#[test]
fn eps_only_provider_matches_the_full_provider_bit_for_bit_on_approx21_fast() {
    eps_only_run::<spyres_next_num::Fast>("approx21_cr60_plus_co56.net");
}

#[test]
fn eps_only_provider_matches_the_full_provider_bit_for_bit_on_basic_net() {
    eps_only_run::<Exact>("basic.net");
    eps_only_run::<spyres_next_num::Fast>("basic.net");
}

/// The flux pass without the Jacobian, which leaves out zero fluxes and
/// fluxes with a zero abundance product (#2228), gives the abundance
/// rates, their partials and the energy with the bits of the pass with
/// the Jacobian (which forms every flux), under both semantics, over a
/// grid in `log T` through every rate-table node, density and
/// composition (with species at exactly zero, at `1e-99` and burnt).
#[test]
fn flux_pass_without_jacobian_skips_zero_fluxes_without_changing_a_bit() {
    use spyres_next_net::a21::A21Rates;
    let g = NetGeneralInfo::from_name("approx21_cr60_plus_co56.net").unwrap();
    let cat = NuclideCatalog::builtin_ref();
    let names: Vec<String> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().name.clone())
        .collect();
    let a: Vec<f64> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().z_plus_n as f64)
        .collect();
    let ns = names.len();
    let mix = |floor: f64, m: &[(&str, f64)]| {
        let mut x = vec![floor; ns];
        for &(s, v) in m {
            x[names.iter().position(|n| n == s).unwrap()] = v;
        }
        let sum: f64 = x.iter().sum();
        x.iter().map(|v| v / sum).collect::<Vec<f64>>()
    };
    let xs = [
        mix(
            0.0,
            &[
                ("h1", 0.7),
                ("he3", 1e-5),
                ("he4", 0.28),
                ("c12", 2e-4),
                ("n14", 0.006),
                ("o16", 0.009),
                ("ne20", 0.002),
                ("mg24", 8e-4),
            ],
        ),
        mix(
            1e-99,
            &[("h1", 0.7), ("he4", 0.28), ("n14", 0.01), ("o16", 0.01)],
        ),
        mix(0.0, &[("he4", 0.98), ("c12", 0.01), ("o16", 0.01)]),
        mix(1e-6, &[("o16", 0.6), ("ne20", 0.3), ("mg24", 0.1)]),
    ];
    let grid = spyres_net::rate_cache::global_logttab();
    let lts: Vec<f64> = grid
        .iter()
        .filter(|&&x| (6.5..=9.5).contains(&x))
        .flat_map(|&x| {
            [
                f64::from_bits(x.to_bits() - 1),
                x,
                f64::from_bits(x.to_bits() + 1),
            ]
        })
        .collect();
    let fac = vec![1.0; g.num_reactions];
    let net = A21Net::compile::<Exact>(&g).unwrap();
    let mut ws = net.workspace();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
    let (mut n, mut zero_yp) = (0, 0usize);
    for (ix, x) in xs.iter().enumerate() {
        let c = get_composition_info(cat, &g.chem_id, x, true).unwrap();
        let y: Vec<f64> = x.iter().zip(&a).map(|(x, a)| x / a).collect();
        zero_yp += y.iter().filter(|v| **v == 0.0).count();
        for &lt in &lts {
            for lr in [-1.0, 1.5, 3.0, 5.5, 8.0] {
                let (t, rho) =
                    (spyres_math::pow(10.0, lt), spyres_math::pow(10.0, lr));
                if net
                    .eval::<Exact>(
                        &mut ws, x, t, lt, rho, c.abar, c.zbar, c.ye, [0.0; 3],
                        &fac,
                    )
                    .is_err()
                {
                    continue;
                }
                let (rs, rs_t, rs_r) = ws.rates();
                let zeros = vec![0.0; rs.len()];
                let r = A21Rates {
                    rs,
                    rs_t,
                    rs_r,
                    dy1: &zeros,
                    dy2: &zeros,
                };
                for sem in [Semantics::Consistent, Semantics::Frozen] {
                    let (mut full, mut lean) = (net.prog.out(), net.prog.out());
                    net.prog.eval(&y, &r, t, sem, true, &mut full);
                    net.prog.eval(&y, &r, t, sem, false, &mut lean);
                    let at = format!("lt {lt} lr {lr} x {ix} {sem:?}");
                    assert_eq!(bits(&full.dydt), bits(&lean.dydt), "{at}");
                    assert_eq!(bits(&full.dfdt), bits(&lean.dfdt), "{at}");
                    assert_eq!(bits(&full.dfdrho), bits(&lean.dfdrho), "{at}");
                    for (u, v) in [
                        (full.eps_total, lean.eps_total),
                        (full.deps_dt, lean.deps_dt),
                        (full.deps_drho, lean.deps_drho),
                    ] {
                        assert_eq!(u.to_bits(), v.to_bits(), "{at}");
                    }
                    n += 1;
                }
            }
        }
    }
    assert!(
        zero_yp > 0 && n > 2000,
        "{n} cases, {zero_yp} zero abundances"
    );
}

/// The composition solve's evaluation ([`CompiledNetwork::eval_zone_compose`],
/// #2228), which forms only `eps_nuc`, `dY/dt` and the Jacobian and leaves
/// out the rate-product-zero terms that cannot change them, gives the bits
/// of the full evaluation over `log T` from below the rate tables (where
/// most rates are zero) through every table node up to `9.3`, five
/// densities and four compositions with species at zero, at `1e-99` and
/// burnt.
fn compose_run<P: MathPolicy>(net_name: &str) {
    use spyres_next_net::provider::{CompiledNetwork, ZoneNet};
    let net = CompiledNetwork::from_name(net_name).unwrap();
    let g = NetGeneralInfo::from_name(net_name).unwrap();
    let cat = NuclideCatalog::builtin_ref();
    let names: Vec<String> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().name.clone())
        .collect();
    let ni = names.len();
    let mix = |floor: f64, m: &[(&str, f64)]| {
        let mut x = vec![floor; ni];
        for &(s, v) in m {
            if let Some(k) = names.iter().position(|n| n == s) {
                x[k] = v;
            }
        }
        let sum: f64 = x.iter().sum();
        x.iter().map(|v| v / sum).collect::<Vec<f64>>()
    };
    let xs = [
        mix(
            0.0,
            &[
                ("h1", 0.7),
                ("he3", 1e-5),
                ("he4", 0.28),
                ("c12", 2e-4),
                ("n14", 0.006),
                ("o16", 0.009),
                ("ne20", 0.002),
                ("mg24", 8e-4),
            ],
        ),
        mix(
            1e-99,
            &[("h1", 0.3), ("he4", 0.68), ("n14", 0.01), ("o16", 0.01)],
        ),
        mix(1e-99, &[("he4", 0.98), ("c12", 0.01), ("o16", 0.01)]),
        mix(1e-6, &[("o16", 0.6), ("ne20", 0.3), ("mg24", 0.1)]),
    ];
    let grid = spyres_net::rate_cache::global_logttab();
    let mut lts: Vec<f64> =
        (0..12).map(|i| 3.5 + 0.25 * f64::from(i)).collect();
    for &x in grid.iter().filter(|&&x| x <= 9.3) {
        lts.extend([
            f64::from_bits(x.to_bits() - 1),
            x,
            f64::from_bits(x.to_bits() + 1),
        ]);
    }
    let ln10 = core::f64::consts::LN_10;
    let (mut ws1, mut ws2) = (net.workspace(), net.workspace());
    let (mut full, mut comp) = (ZoneNet::default(), ZoneNet::default());
    let mut n = 0;
    for x in &xs {
        let c = get_composition_info(cat, &g.chem_id, x, true).unwrap();
        for &lt in &lts {
            for lr in [-8.0, -1.0, 1.5, 5.5, 8.0] {
                let (lnr, lnt) = (lr * ln10, lt * ln10);
                net.eval_zone::<P>(
                    &mut ws1, x, lnr, lnt, c.abar, c.zbar, [0.0; 3], &mut full,
                )
                .unwrap();
                net.eval_zone_compose::<P>(
                    &mut ws2, x, lnr, lnt, c.abar, c.zbar, [0.0; 3], &mut comp,
                )
                .unwrap();
                let at = format!("{net_name} log T {lt} log rho {lr}");
                assert_eq!(
                    full.eps_nuc.to_bits(),
                    comp.eps_nuc.to_bits(),
                    "{at}"
                );
                for i in 0..ni {
                    assert_eq!(
                        full.dydt[i].to_bits(),
                        comp.dydt[i].to_bits(),
                        "{at}"
                    );
                }
                for (a, b) in full.jac.iter().zip(&comp.jac) {
                    assert_eq!(a.to_bits(), b.to_bits(), "{at}");
                }
                n += 1;
            }
        }
    }
    assert!(n > 500, "{n} zones");
}

#[test]
fn compose_evaluation_matches_the_full_evaluation_bit_for_bit_on_approx21_exact(
) {
    compose_run::<Exact>("approx21_cr60_plus_co56.net");
}

#[test]
fn compose_evaluation_matches_the_full_evaluation_bit_for_bit_on_approx21_fast()
{
    compose_run::<spyres_next_num::Fast>("approx21_cr60_plus_co56.net");
}

#[test]
fn compose_evaluation_matches_the_full_evaluation_bit_for_bit_on_basic_net() {
    compose_run::<Exact>("basic.net");
}

/// [`A21Program::eval_compose`] keeps the terms of the `Y`-dependent
/// rates of a flux whose rate product is zero (they leave out the zero
/// factor), and forms every flux when a `Y` is not finite: rates with
/// `Y` partials set to `+0.0` or `-0.0` with non-zero partials, and a
/// `NaN` abundance, give the bits of the pass with the Jacobian (#2228).
#[test]
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
fn compose_pass_keeps_y_dependent_terms_of_zero_rate_fluxes() {
    use spyres_next_net::a21::A21Rates;
    let g = NetGeneralInfo::from_name("approx21_cr60_plus_co56.net").unwrap();
    let cat = NuclideCatalog::builtin_ref();
    let a: Vec<f64> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().z_plus_n as f64)
        .collect();
    let ns = a.len();
    let x: Vec<f64> = (0..ns)
        .map(|i| 1.0 / (ns as f64) + 1e-3 * i as f64)
        .collect();
    let sum: f64 = x.iter().sum();
    let x: Vec<f64> = x.iter().map(|v| v / sum).collect();
    let c = get_composition_info(cat, &g.chem_id, &x, true).unwrap();
    let net = A21Net::compile::<Exact>(&g).unwrap();
    let mut ws = net.workspace();
    let fac = vec![1.0; g.num_reactions];
    let (lt, lr) = (8.6, 4.0);
    let (t, rho) = (spyres_math::pow(10.0, lt), spyres_math::pow(10.0, lr));
    net.eval::<Exact>(
        &mut ws, &x, t, lt, rho, c.abar, c.zbar, c.ye, [0.0; 3], &fac,
    )
    .unwrap();
    let (rs0, rs_t, rs_r) = ws.rates();
    let mut rs = rs0.to_vec();
    let (mut dy1, mut dy2) = (vec![0.0; rs.len()], vec![0.0; rs.len()]);
    let mut changed = 0;
    for r in 0..rs.len() {
        if !net.prog.rate_dy(r).is_empty() {
            rs[r] = if changed % 2 == 0 { 0.0 } else { -0.0 };
            dy1[r] = 0.37 + r as f64;
            dy2[r] = -1.25 - r as f64;
            changed += 1;
        }
    }
    assert!(changed > 0);
    let rates = A21Rates {
        rs: &rs,
        rs_t,
        rs_r,
        dy1: &dy1,
        dy2: &dy2,
    };
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
    let y: Vec<f64> = x.iter().zip(&a).map(|(x, a)| x / a).collect();
    let mut y_nan = y.clone();
    y_nan[3] = f64::NAN;
    for (yy, label) in [(&y, "finite"), (&y_nan, "nan")] {
        let (mut full, mut comp) = (net.prog.out(), net.prog.out());
        net.prog
            .eval(yy, &rates, t, Semantics::Consistent, true, &mut full);
        net.prog.eval_compose(yy, &rates, t, &mut comp);
        assert_eq!(bits(&full.dydt), bits(&comp.dydt), "{label}");
        assert_eq!(bits(&full.jac), bits(&comp.jac), "{label}");
        assert_eq!(
            full.eps_total.to_bits(),
            comp.eps_total.to_bits(),
            "{label}"
        );
    }
}

/// The special rate tables of `12M_pre_ms_to_core_collapse` and
/// `20M_pre_ms_to_core_collapse` (deBoer `c12(a,g)` and CF88 triple
/// alpha) with factors other than `1` (#2225): the provider network built
/// from the table files with the factors set by name evaluates as the
/// composed network on the frozen definition with the same tables and the
/// same factor vector, bit for bit, and that composed evaluation matches
/// the frozen evaluation within the rounding bound of
/// `composed_matches_frozen_within_rounding_of_the_gross_flux`. The tables
/// and the factors each change helium-burning `eps_nuc`, so the check is
/// not vacuous. A factor on a reaction outside the network is an error.
#[test]
fn special_rate_tables_and_factors_match_frozen_and_change_helium_burning() {
    use spyres_next_net::provider::{CompiledNetwork, ZoneNet};
    use spyres_rates::RateTable1D;
    use std::sync::Arc;
    let files = [
        ("r_c12_ag_o16", "c12ag_deboer_sigma_0p0_2000_Tgrid.dat"),
        ("r_he4_he4_he4_to_c12", "r_he4_he4_he4_to_c12_cf88.txt"),
    ];
    let tables: Vec<(String, Arc<RateTable1D>)> = files
        .iter()
        .map(|(r, f)| {
            (
                (*r).to_owned(),
                Arc::new(RateTable1D::resolve_and_load(f, None).unwrap()),
            )
        })
        .collect();
    let g = NetGeneralInfo::from_name_or_dir_with_rate_overrides(
        NET, None, &tables,
    )
    .unwrap();
    let factors = [
        ("r_c12_ag_o16".to_owned(), 1.7),
        ("r_he4_he4_he4_to_c12".to_owned(), 0.6),
    ];
    let mut rf = vec![1.0; g.num_reactions];
    for (r, f) in &factors {
        rf[g.reaction_index_by_name(r).unwrap() - 1] = *f;
    }
    assert_eq!(
        rf.iter()
            .filter(|x: &&f64| x.to_bits() != 1f64.to_bits())
            .count(),
        2
    );
    let st = states(&g);
    frozen(&g, &st[0], &rf); // sets the approx21 positions

    // Composed on the table definition against frozen, with the factors.
    let n = A21Net::compile_with::<PolyFast>(
        &g,
        Semantics::Frozen,
        A21Balance::AsMesa,
    )
    .unwrap();
    let mut ws = n.workspace();
    for s in &st {
        let f = frozen(&g, s, &rf);
        eval_at(&n, &mut ws, s, &rf);
        let (gsp, ge) = n.gross(&ws, Exact::pow(10.0, s.lt));
        let r =
            |a: f64, b: f64, sc: f64| (a - b).abs() / sc.max(f64::MIN_POSITIVE);
        assert!(
            r(ws.eps_nuc, f.eps[0], ge.max(f.eps[0].abs())) < 2e-14,
            "{} eps",
            s.name
        );
        for i in 0..g.num_isos {
            assert!(
                r(ws.dxdt[i], f.dxdt[i], gsp[i].max(f.dxdt[i].abs())) < 2e-14,
                "{} dX/dt {i}",
                s.name
            );
        }
    }

    // The provider path: files by name, factors by name.
    let file_pairs: Vec<(String, String)> = files
        .iter()
        .map(|(r, f)| ((*r).to_owned(), (*f).to_owned()))
        .collect();
    let mut net = CompiledNetwork::from_name_with_table_files(
        NET,
        &file_pairs,
        None,
        A21Balance::default(),
    )
    .unwrap();
    net.set_special_rate_factors(&factors).unwrap();
    let a21 = A21Net::compile::<Exact>(&g).unwrap();
    let mut aws = a21.workspace();
    let mut pws = net.workspace();
    let mut zn = ZoneNet::default();
    let cat = NuclideCatalog::builtin_ref();
    let he = st.iter().find(|s| s.name == "He burning").unwrap();
    let (lt, lr) = (he.lt * spyres_const::LN10, he.lr * spyres_const::LN10);
    let ye = get_composition_info(cat, &g.chem_id, &he.x, true)
        .unwrap()
        .ye;
    let eps_of = |a: &A21Net, ws: &mut A21Ws, rf: &[f64]| {
        a.eval::<Exact>(
            ws,
            &he.x,
            Exact::exp(lt),
            lt / spyres_const::LN10,
            Exact::exp(lr),
            he.abar,
            he.zbar,
            ye,
            [0.0; 3],
            rf,
        )
        .unwrap();
        ws.eps_nuc
    };
    let eps_tab_fac = eps_of(&a21, &mut aws, &rf);
    net.eval_zone::<Exact>(
        &mut pws, &he.x, lr, lt, he.abar, he.zbar, [0.0; 3], &mut zn,
    )
    .unwrap();
    assert_eq!(
        zn.eps_nuc.to_bits(),
        eps_tab_fac.to_bits(),
        "provider with tables and factors"
    );

    // Not vacuous: the factors and the tables each move eps_nuc.
    let ones = vec![1.0; g.num_reactions];
    let eps_tab = eps_of(&a21, &mut aws, &ones);
    let g0 = NetGeneralInfo::from_name(NET).unwrap();
    let a0 = A21Net::compile::<Exact>(&g0).unwrap();
    let mut ws0 = a0.workspace();
    let eps_default = eps_of(&a0, &mut ws0, &ones);
    assert!(
        (eps_tab_fac - eps_tab).abs() > 1e-3 * eps_tab.abs(),
        "factors act"
    );
    assert!(
        (eps_tab - eps_default).abs() > 1e-6 * eps_default.abs(),
        "tables act"
    );

    // A factor on a reaction the network does not have stops the run.
    let err = net
        .set_special_rate_factors(&[(
            "r_ni56_wk_co56_nonexistent".to_owned(),
            2.0,
        )])
        .unwrap_err();
    assert!(err.0.contains("not in the network"), "{}", err.0);
}

/// `max_safe_logT_for_rates` reaches the `approx21` network: past log T 10
/// (near equilibrium at 10.1 and 10.25), the network with the cap set
/// (`A21Net::set_max_safe_logt`) agrees with the frozen network built
/// with the same cap within the bounds of
/// `composed_matches_frozen_within_rounding_of_the_gross_flux`, for the
/// default 10 and for 10.5 (12M, 20M), and the two caps give different
/// rates there.
#[test]
fn the_rate_cap_reaches_the_approx21_network_past_log_t_ten() {
    let (g0, rf) = setup();
    let base = states(&g0).pop().unwrap();
    let mut eps_at = Vec::new();
    for cap in [10.0, 10.5] {
        let mut capped = g0.clone();
        capped.max_safe_logt_for_rates = cap;
        let mut net = A21Net::compile_with::<PolyFast>(
            &g0,
            Semantics::Frozen,
            A21Balance::AsMesa,
        )
        .unwrap();
        net.set_max_safe_logt(cap);
        let mut ws = net.workspace();
        for lt in [10.1, 10.25] {
            let st = State {
                lt,
                lr: 9.5,
                x: base.x.clone(),
                ..base
            };
            let fro = frozen(&capped, &st, &rf);
            eval_at(&net, &mut ws, &st, &rf);
            let (gsp, ge) = net.gross(&ws, Exact::pow(10.0, st.lt));
            let rel = |a: f64, b: f64, sc: f64| {
                (a - b).abs() / sc.max(f64::MIN_POSITIVE)
            };
            let e_eps = rel(ws.eps_nuc, fro.eps[0], ge.max(fro.eps[0].abs()));
            let e_dt = rel(ws.d_eps_nuc_dt, fro.eps[1], fro.eps[1].abs());
            let e_x = (0..capped.num_isos)
                .map(|i| {
                    rel(ws.dxdt[i], fro.dxdt[i], gsp[i].max(fro.dxdt[i].abs()))
                })
                .fold(0.0, f64::max);
            assert!(
                e_eps < 2e-14 && e_dt < 2e-14 && e_x < 2e-14,
                "cap {cap} logT {lt}: eps {e_eps:e}, deps/dT {e_dt:e}, dX/dt {e_x:e}"
            );
            eps_at.push(ws.eps_nuc);
        }
    }
    assert_ne!(
        eps_at[0], eps_at[2],
        "the cap changes nothing at log T 10.1"
    );
}

#[test]
fn every_approx21_form_conserves_mass_number_in_compiled_program() {
    // Check all 28 approx21*.net forms in the compiled flux program:
    // under Conserving every collected balance term is <= 1e-14 of its
    // largest term; under AsMesa only he3(a,g) (+4.0) remains.
    let forms = [
        "approx21.net",
        "approx21_plus_co56.net",
        "approx21_cr56.net",
        "approx21_cr56_plus_co56.net",
        "approx21_cr57.net",
        "approx21_cr57_plus_co56.net",
        "approx21_cr58.net",
        "approx21_cr58_plus_co56.net",
        "approx21_cr59.net",
        "approx21_cr59_plus_co56.net",
        "approx21_cr60.net",
        "approx21_cr60_plus_co56.net",
        "approx21_cr61.net",
        "approx21_cr61_plus_co56.net",
        "approx21_cr62.net",
        "approx21_cr62_plus_co56.net",
        "approx21_cr63.net",
        "approx21_cr63_plus_co56.net",
        "approx21_cr64.net",
        "approx21_cr64_plus_co56.net",
        "approx21_cr65.net",
        "approx21_cr65_plus_co56.net",
        "approx21_cr66.net",
        "approx21_cr66_plus_co56.net",
        "approx21_mn56.net",
        "approx21_mn56_plus_co56.net",
        "approx21_mn57.net",
        "approx21_mn57_plus_co56.net",
    ];
    for name in forms {
        let g = NetGeneralInfo::from_name(name).expect(name);
        let a = mass_numbers(&g);
        let idx = Approx21Indices::try_from_net(&g).expect(name);
        let left = |b: A21Balance| -> Vec<(f64, String)> {
            A21Program::compile(&g, b)
                .unwrap()
                .balance_terms(&a, &[(idx.ifg, idx.ifa)])
                .into_iter()
                .filter(|(c, ab, _)| c.abs() > 1.0e-14 * ab)
                .map(|(c, _, l)| (c, l))
                .collect()
        };
        let he3ag =
            format!("y[{}]*y[{}]*r[{}]", idx.ihe3, idx.ihe4, idx.irhe3ag);
        assert_eq!(
            left(A21Balance::AsMesa),
            vec![(4.0, he3ag)],
            "{name} as MESA"
        );
        assert_eq!(left(A21Balance::Conserving), vec![], "{name} conserving");
    }
}

#[test]
fn a21_two_sum_matches_eval_quad_and_all_eval_variants_on_hot_si_nse_state() {
    let g = NetGeneralInfo::from_name("approx21_cr60_plus_co56.net").unwrap();
    let cat = NuclideCatalog::builtin_ref();
    let names: Vec<String> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().name.clone())
        .collect();
    let a = mass_numbers(&g);
    let mix = [
        ("neut", 1.125_178_824_323_383_2e-15_f64),
        ("h1", 0.0),
        ("prot", 3.117_546_008_094_439_5e-8),
        ("he3", 6.354_115_994_222_966e-40),
        ("he4", 4.827_703_581_763_471e-8),
        ("c12", 1.864_820_821_115_448_4e-8),
        ("n14", 0.0),
        ("o16", 2.732_359_158_090_718_2e-6),
        ("ne20", 3.928_166_052_210_159_6e-10),
        ("mg24", 7.560_925_491_794_547_5e-6),
        ("si28", 1.550_964_276_283_861_3e-1),
        ("s32", 8.662_001_200_161_62e-2),
        ("ar36", 1.670_619_435_261_628_4e-2),
        ("ca40", 1.254_800_787_238_933_8e-2),
        ("ti44", 1.309_418_879_166_326_4e-5),
        ("cr48", 1.372_184_323_338_379_3e-4),
        ("cr60", 1.618_272_066_717_979_6e-6),
        ("fe52", 1.307_384_404_026_759_7e-3),
        ("fe54", 5.933_828_130_773_406e-1),
        ("fe56", 2.553_548_795_526_307_7e-3),
        ("co56", 1.143_691_066_280_396_9e-1),
        ("ni56", 1.725_418_256_869_474e-2),
    ];
    let mut x = vec![0.0_f64; names.len()];
    for (nm, val) in mix {
        let i = names.iter().position(|n| n == nm).expect(nm);
        x[i] = val;
    }
    // Use the failing try's extrapolated temperature T = 4.582403e9 K
    // (NOT the start-of-step 2.978e9 K from profile_4124.tsv), where
    // opposing Si/NSE fluxes exceed 1e6 over dt.
    let t = 4.582_403e9_f64;
    let ln_t = t.ln();
    let ln_r = 1.694_536_977_433_407e1_f64;
    let rho = Exact::exp(ln_r);
    let log_t = ln_t / core::f64::consts::LN_10;
    let dt = 34.542_819_30_f64;
    // Settle y for one backward-Euler step (dt = 34.5428193 s) at the
    // failing try's extrapolated T = 4.582403e9 K so opposing Si/NSE fluxes
    // (> 1e6 * dt^-1) cancel to the small net dydt seen inside compose,
    // exercising catastrophic cancellation across the flux sum.
    let rf = vec![1.0_f64; g.num_reactions];
    let net = A21Net::compile_with::<PolyFast>(
        &g,
        Semantics::Consistent,
        A21Balance::Conserving,
    )
    .unwrap();
    let mut ws_comp = net.workspace();
    let ns = g.num_isos;
    let y0: Vec<f64> = x.iter().zip(&a).map(|(&xi, &ai)| xi / ai).collect();
    let mut y = y0.clone();
    let mut x_cur = x.clone();
    let mut comp = get_composition_info(cat, &g.chem_id, &x_cur, true).unwrap();
    for _ in 0..12 {
        net.eval_compose::<PolyFast>(
            &mut ws_comp,
            &x_cur,
            t,
            log_t,
            rho,
            comp.abar,
            comp.zbar,
            comp.ye,
            [0.0; 3],
            &rf,
        )
        .unwrap();
        let (dy, _, _, jac) = ws_comp.molar();
        // Solve (I - dt * J) * delta = -(y - y0 - dt * dy) by Gauss w/ pivot.
        let mut mat = vec![0.0_f64; ns * (ns + 1)];
        for i in 0..ns {
            for j in 0..ns {
                mat[i * (ns + 1) + j] =
                    if i == j { 1.0 } else { 0.0 } - dt * jac[i * ns + j];
            }
            mat[i * (ns + 1) + ns] = -(y[i] - y0[i] - dt * dy[i]);
        }
        for col in 0..ns {
            let mut piv = col;
            for r in (col + 1)..ns {
                if mat[r * (ns + 1) + col].abs()
                    > mat[piv * (ns + 1) + col].abs()
                {
                    piv = r;
                }
            }
            if piv != col {
                for c in col..=ns {
                    mat.swap(col * (ns + 1) + c, piv * (ns + 1) + c);
                }
            }
            let d = mat[col * (ns + 1) + col];
            for r in (col + 1)..ns {
                let fac = mat[r * (ns + 1) + col] / d;
                for c in col..=ns {
                    mat[r * (ns + 1) + c] -= fac * mat[col * (ns + 1) + c];
                }
            }
        }
        let mut delta = vec![0.0_f64; ns];
        for i in (0..ns).rev() {
            let mut s = mat[i * (ns + 1) + ns];
            for j in (i + 1)..ns {
                s -= mat[i * (ns + 1) + j] * delta[j];
            }
            delta[i] = s / mat[i * (ns + 1) + i];
        }
        let mut mx = 0.0_f64;
        for i in 0..ns {
            y[i] = (y[i] + delta[i]).max(0.0);
            x_cur[i] = y[i] * a[i];
            mx = mx.max((delta[i] * a[i]).abs());
        }
        comp = get_composition_info(cat, &g.chem_id, &x_cur, true).unwrap();
        if mx < 1.0e-12 {
            break;
        }
    }
    let x = x_cur;
    let mut ws_eval = net.workspace();
    let mut ws_comp = net.workspace();
    let mut ws_vals = net.workspace();
    net.eval::<PolyFast>(
        &mut ws_eval,
        &x,
        t,
        log_t,
        rho,
        comp.abar,
        comp.zbar,
        comp.ye,
        [0.0; 3],
        &rf,
    )
    .unwrap();
    net.eval_compose::<PolyFast>(
        &mut ws_comp,
        &x,
        t,
        log_t,
        rho,
        comp.abar,
        comp.zbar,
        comp.ye,
        [0.0; 3],
        &rf,
    )
    .unwrap();
    net.eval_rates::<PolyFast>(
        &mut ws_vals,
        &x,
        t,
        log_t,
        rho,
        comp.abar,
        comp.zbar,
        comp.ye,
        [0.0; 3],
        &rf,
    )
    .unwrap();
    let (dy_eval, _, _, _) = ws_eval.molar();
    let (dy_comp, _, _, _) = ws_comp.molar();
    let (dy_vals, _, _, _) = ws_vals.molar();
    // Exact bit-for-bit parity of dydt across all three entry points.
    for i in 0..g.num_isos {
        assert_eq!(
            dy_comp[i].to_bits(),
            dy_eval[i].to_bits(),
            "eval_compose vs eval species {i}"
        );
        assert_eq!(
            dy_vals[i].to_bits(),
            dy_eval[i].to_bits(),
            "eval_rates (eval_values) vs eval species {i}"
        );
    }
    let y: Vec<f64> = x.iter().zip(&a).map(|(&xi, &ai)| xi / ai).collect();
    let (rs, rs_t, rs_r) = ws_eval.rates();
    let (dy_q, _, _, _, _, _) =
        net.prog.eval_quad(&y, rs, rs_t, rs_r, t, &g.mion);
    let sum_a_dt = |dy: &[f64]| -> f64 {
        dy.iter()
            .zip(&a)
            .fold(Quad::ZERO, |acc, (&d, &ai)| {
                acc + Quad::from_f64(ai) * Quad::from_f64(d)
            })
            .to_f64()
            * dt
    };
    let (gsp, _) = net.gross(&ws_eval, t);
    let gross_sum: f64 =
        gsp.iter().zip(&a).map(|(&gi, &ai)| ai * gi).sum::<f64>() * dt;
    let s_comp = sum_a_dt(dy_comp);
    let s_quad = sum_a_dt(&dy_q);
    println!(
        "HOT_SI_NSE_SUM_CHECK: gross_dt={gross_sum:.6e} sum_comp={s_comp:+.6e} sum_quad={s_quad:+.6e} rel_comp={:.3e} rel_quad={:.3e}",
        s_comp.abs() / gross_sum.max(1.0),
        s_quad.abs() / gross_sum.max(1.0),
    );
    assert!(
        gross_sum > 1.0e6,
        "test state must have gross * dt > 1e6, got {gross_sum:e}"
    );
    assert!(
        s_comp.abs() <= 1.0e-12,
        "two-sum balance residual too large: {s_comp:e} (gross_dt={gross_sum:e})"
    );
    assert!(
        (s_comp - s_quad).abs() <= 1.0e-15 * gross_sum,
        "two-sum vs eval_quad mismatch: {s_comp:e} vs {s_quad:e} (gross_dt={gross_sum:e})"
    );
    assert!(
        s_comp.abs() <= 1.0e-15 * gross_sum,
        "two-sum relative residual too large: {s_comp:e} vs gross {gross_sum:e}"
    );
}
