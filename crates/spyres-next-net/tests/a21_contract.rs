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

/// Evaluates at `ln T`, `ln rho` (finite differences).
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
        rf,
    )
    .unwrap();
}

/// Evaluates at the state's own `T = 10^lt`, `log T = lt`, as the frozen
/// call does (rates depend on `log T` steeply, so a one-ulp difference in
/// it shows at `1e-13`).
fn eval_at(n: &A21Net, ws: &mut A21Ws, s: &State, rf: &[f64]) {
    let (t, rho) = (Exact::pow(10.0, s.lt), Exact::pow(10.0, s.lr));
    n.eval::<PolyFast>(ws, &s.x, t, s.lt, rho, s.abar, s.zbar, s.ye, rf)
        .unwrap();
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
    let ln10 = core::f64::consts::LN_10;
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
                &vec![1.0; g.num_reactions],
            ),
        }
        .unwrap();
        net.eval_zone::<P>(&mut pws, &s.x, lr, lt, s.abar, s.zbar, &mut zn)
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
