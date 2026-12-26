//! Finite-difference checks of every derivative of the compiled basic.net
//! evaluation (#2228): `d eps/dT`, `d eps/drho`, `d eps/dX_j`, and the
//! `T`, `rho` and `X_j` derivatives of `dX_i/dt`, under the default
//! (`Consistent`) semantics; and the `Frozen` semantics against the frozen
//! `net_get`, including where the two differ.
//!
//! Finite differences: Richardson-extrapolated central differences in
//! `ln T`, `ln rho` and `X_j` (abar, zbar, z2bar and ye held fixed, the
//! Jacobian's contract). The truncation error is below `1e-9` relative on
//! these states; the bound `1e-7` leaves margin for rounding in the
//! differences.
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_net::{net_get, NetGeneralInfo};
use spyres_next_net::math::PolyFast;
use spyres_next_net::net::{CompiledNet, Semantics, Workspace};
use spyres_next_num::{Exact, MathPolicy};
use spyres_rates::ScreeningMode;

const FD_TOL: f64 = 1e-7;

struct State {
    x: Vec<f64>,
    lt: f64,
    lr: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
}

/// Hydrogen burning (pp split active), helium burning, and the low-T cut
/// blend window (`log_tcut_lo < log T < log_tcut_lim`).
fn states(g: &NetGeneralInfo) -> Vec<State> {
    let h_rich = [0.7, 1e-5, 0.28, 0.003, 0.008, 0.005, 0.0015];
    let he_rich = [1e-12, 1e-14, 0.97, 0.01, 0.001, 0.015, 0.002];
    let mut out = Vec::new();
    for (xa, grid) in [
        (
            h_rich,
            vec![
                (6.9, 1.5),
                (7.15, 2.0),
                (7.3, 1.0),
                (7.5, 0.0),
                (5.35, -2.0),
            ],
        ),
        (he_rich, vec![(8.0, 3.0), (8.2, 4.0), (8.4, 4.5)]),
    ] {
        let mut x = xa.to_vec();
        x.push(1.0 - xa.iter().sum::<f64>());
        let c = get_composition_info(
            NuclideCatalog::builtin_ref(),
            &g.chem_id,
            &x,
            true,
        )
        .unwrap();
        for (lt, lr) in grid {
            out.push(State {
                x: x.clone(),
                lt,
                lr,
                abar: c.abar,
                zbar: c.zbar,
                z2bar: c.z2bar,
                ye: c.ye,
            });
        }
    }
    out
}

/// `[eps, dX_0/dt, ...]` at `(x, ln T, ln rho)`.
fn f(
    cn: &CompiledNet,
    ws: &mut Workspace,
    s: &State,
    x: &[f64],
    ln_t: f64,
    ln_r: f64,
    rf: &[f64],
) -> Vec<f64> {
    let (t, rho) = (Exact::exp(ln_t), Exact::exp(ln_r));
    let ln10 = core::f64::consts::LN_10;
    cn.eval::<PolyFast>(
        ws,
        x,
        t,
        ln_t / ln10,
        rho,
        ln_r / ln10,
        s.abar,
        s.zbar,
        s.z2bar,
        s.ye,
        [0.0; 3],
        rf,
    )
    .unwrap();
    let mut v = vec![ws.out.eps_nuc];
    v.extend_from_slice(&ws.out.dxdt);
    v
}

fn richardson(mut g: impl FnMut(f64) -> Vec<f64>, h: f64) -> Vec<f64> {
    let (p1, m1, p2, m2) = (g(h), g(-h), g(h / 2.0), g(-h / 2.0));
    (0..p1.len())
        .map(|k| {
            let d1 = (p1[k] - m1[k]) / (2.0 * h);
            let d2 = (p2[k] - m2[k]) / h;
            (4.0 * d2 - d1) / 3.0
        })
        .collect()
}

#[test]
fn consistent_derivatives_match_finite_differences_for_eps_and_species() {
    let g = NetGeneralInfo::from_name("basic.net").unwrap();
    let cn = CompiledNet::compile::<PolyFast>(&g).unwrap();
    let mut ws = cn.workspace();
    let rf = vec![1.0; g.num_reactions];
    let ni = cn.ni;
    let mut worst = [0.0_f64; 3];
    for s in states(&g) {
        let (lt, lr) = (
            s.lt * core::f64::consts::LN_10,
            s.lr * core::f64::consts::LN_10,
        );
        let v0 = f(&cn, &mut ws, &s, &s.x, lt, lr, &rf);
        let o = ws.out.clone();
        let (t, rho) = (Exact::exp(lt), Exact::exp(lr));
        // Analytic d/d ln T and d/d ln rho of [eps, dX/dt].
        let mut an_t = vec![o.d_eps_nuc_dt * t];
        an_t.extend(o.d_dxdt_dt.iter().map(|d| d * t));
        let mut an_r = vec![o.d_eps_nuc_drho * rho];
        an_r.extend(o.d_dxdt_drho.iter().map(|d| d * rho));
        let fd_t =
            richardson(|h| f(&cn, &mut ws, &s, &s.x, lt + h, lr, &rf), 1e-4);
        let fd_r =
            richardson(|h| f(&cn, &mut ws, &s, &s.x, lt, lr + h, &rf), 1e-4);
        let gross = v0[1..].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let scale = |k: usize, a: f64| {
            if k == 0 {
                a.abs().max(v0[0].abs())
            } else {
                a.abs().max(gross)
            }
        };
        for k in 0..=ni {
            for (w, an, fd) in [(0, &an_t, &fd_t), (1, &an_r, &fd_r)] {
                let e = (an[k] - fd[k]).abs()
                    / scale(k, an[k]).max(f64::MIN_POSITIVE);
                worst[w] = worst[w].max(e);
                assert!(e < FD_TOL, "d/d ln{} of output {k} at log T {} log rho {}: analytic {} fd {}", ["T", "rho"][w], s.lt, s.lr, an[k], fd[k]);
            }
        }
        // d/dX_j of [eps, dX/dt] at fixed abar, zbar, z2bar, ye.
        for j in 0..ni {
            if s.x[j] < 1e-6 {
                continue;
            }
            let h = 1e-4 * s.x[j];
            let fd = richardson(
                |d| {
                    let mut x = s.x.clone();
                    x[j] += d;
                    f(&cn, &mut ws, &s, &x, lt, lr, &rf)
                },
                h,
            );
            let an_e = o.d_eps_nuc_dx[j];
            let e =
                (an_e - fd[0]).abs() / (an_e.abs().max(v0[0].abs() / s.x[j]));
            worst[2] = worst[2].max(e);
            assert!(
                e < FD_TOL,
                "d eps/dX_{j} at log T {}: analytic {an_e} fd {}",
                s.lt,
                fd[0]
            );
            for i in 0..ni {
                let an = o.d_dxdt_dx[i * ni + j];
                let e = (an - fd[1 + i]).abs() / (an.abs().max(gross / s.x[j]));
                assert!(
                    e < FD_TOL,
                    "d dX_{i}/dt / dX_{j} at log T {}: analytic {an} fd {}",
                    s.lt,
                    fd[1 + i]
                );
            }
        }
    }
    eprintln!("worst FD inconsistency: d/dlnT {:.1e}, d/dlnrho {:.1e}, d eps/dX {:.1e}", worst[0], worst[1], worst[2]);
}

#[test]
fn frozen_semantics_match_frozen_net_get_derivatives() {
    let g = NetGeneralInfo::from_name("basic.net").unwrap();
    let cn =
        CompiledNet::compile_with::<PolyFast>(&g, Semantics::Frozen).unwrap();
    let mut ws = cn.workspace();
    let rf = vec![1.0; g.num_reactions];
    for s in states(&g) {
        let (t, rho) = (Exact::pow(10.0, s.lt), Exact::pow(10.0, s.lr));
        let fz = net_get(
            &g,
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
            &rf,
            1.0,
            ScreeningMode::Chugunov,
        )
        .unwrap();
        cn.eval::<PolyFast>(
            &mut ws, &s.x, t, s.lt, rho, s.lr, s.abar, s.zbar, s.z2bar, s.ye,
            [0.0; 3], &rf,
        )
        .unwrap();
        let rel =
            |a: f64, b: f64, sc: f64| (a - b).abs() / sc.max(f64::MIN_POSITIVE);
        let (et, er) = (fz.d_eps_nuc_dt.unwrap(), fz.d_eps_nuc_drho.unwrap());
        assert!(
            rel(ws.out.d_eps_nuc_dt, et, et.abs()) < 1e-11,
            "d eps/dT at log T {}",
            s.lt
        );
        assert!(
            rel(ws.out.d_eps_nuc_drho, er, er.abs()) < 1e-11,
            "d eps/drho at log T {}",
            s.lt
        );
        let dex = fz.d_eps_nuc_dx.unwrap();
        let sc = dex.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (a, b) in ws.out.d_eps_nuc_dx.iter().zip(&dex) {
            assert!(rel(*a, *b, sc) < 1e-11, "d eps/dX at log T {}", s.lt);
        }
    }
}

#[test]
fn frozen_semantics_miss_the_pp_split_derivative_that_consistent_ones_include()
{
    // Documents the departure: at a hydrogen-burning state the frozen
    // d eps/dT differs from the consistent one by more than 1e-5 on at
    // least one hydrogen-burning state of the grid.
    let g = NetGeneralInfo::from_name("basic.net").unwrap();
    let c = CompiledNet::compile::<PolyFast>(&g).unwrap();
    let fz =
        CompiledNet::compile_with::<PolyFast>(&g, Semantics::Frozen).unwrap();
    let (mut wc, mut wf) = (c.workspace(), fz.workspace());
    let rf = vec![1.0; g.num_reactions];
    let mut d: f64 = 0.0;
    for s in states(&g).iter().filter(|s| s.lt < 7.6) {
        let (t, rho) = (Exact::pow(10.0, s.lt), Exact::pow(10.0, s.lr));
        c.eval::<PolyFast>(
            &mut wc, &s.x, t, s.lt, rho, s.lr, s.abar, s.zbar, s.z2bar, s.ye,
            [0.0; 3], &rf,
        )
        .unwrap();
        fz.eval::<PolyFast>(
            &mut wf, &s.x, t, s.lt, rho, s.lr, s.abar, s.zbar, s.z2bar, s.ye,
            [0.0; 3], &rf,
        )
        .unwrap();
        assert_eq!(
            wc.out.eps_nuc.to_bits(),
            wf.out.eps_nuc.to_bits(),
            "values identical"
        );
        d = d.max(
            (wc.out.d_eps_nuc_dt - wf.out.d_eps_nuc_dt).abs()
                / wc.out.d_eps_nuc_dt.abs(),
        );
    }
    eprintln!("largest relative difference in d eps/dT: {d:e}");
    assert!(d > 1e-5, "relative difference {d:e}");
}
