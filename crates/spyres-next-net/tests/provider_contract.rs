//! The `CompiledNetwork` provider fills `NetOut` consistently with the
//! frozen `net_get` (unit conversions to molar, ln T, ln rho, column-major;
//! values, species derivatives and the Jacobian)
//! and with its own `eval_zone`, under both policies.
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_net::{net_get, NetGeneralInfo};
use spyres_next_engine::micro::{
    BatchKey, NetOut, Provider, ThermoBatch, NUM_EPS_CATEGORIES,
};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_net::provider::{CompiledNetwork, NetHints, ZoneNet};
use spyres_next_num::{CostCounters, Exact, Fast, MathPolicy};
use spyres_rates::ScreeningMode;

fn rel(a: f64, b: f64, scale: f64) -> f64 {
    (a - b).abs() / scale.max(f64::MIN_POSITIVE)
}

fn run<P: MathPolicy>(tol: f64) {
    let net = CompiledNetwork::from_name("basic.net").expect("compile");
    let g = NetGeneralInfo::from_name("basic.net").unwrap();
    let ni = net.n_species();
    assert_eq!(net.species()[0].name, "h1");
    let xa = [0.6, 1e-5, 0.38, 0.003, 0.01, 0.005, 0.0015];
    let mut x = xa.to_vec();
    x.push(1.0 - xa.iter().sum::<f64>());
    let comp = get_composition_info(
        NuclideCatalog::builtin_ref(),
        &g.chem_id,
        &x,
        true,
    )
    .unwrap();
    let states: Vec<(f64, f64)> = [6.8, 7.2, 7.6, 8.1]
        .iter()
        .flat_map(|&lt| [0.0, 2.0, 4.5].map(move |lr| (lt, lr)))
        .collect();
    let n = states.len();
    let mut xs = SpeciesMajor::zeros(ni, n);
    for k in 0..n {
        for s in 0..ni {
            xs.set(s, k, x[s]);
        }
    }
    let ln10 = core::f64::consts::LN_10;
    let batch = ThermoBatch {
        first_zone: 0,
        ln_rho: states.iter().map(|s| s.1 * ln10).collect(),
        ln_t: states.iter().map(|s| s.0 * ln10).collect(),
        abar: vec![comp.abar; n],
        zbar: vec![comp.zbar; n],
        x: xs,
    };
    let mut out = NetOut::default();
    let mut hints = NetHints::default();
    let mut work = CostCounters::default();
    Provider::<P>::eval_batch(
        &net,
        BatchKey::new(1, 0),
        &batch,
        &mut out,
        &mut hints,
        &mut work,
    )
    .unwrap();
    let mut ws = net.workspace();
    let mut zn = ZoneNet::default();
    let rf = vec![1.0; g.num_reactions];
    for k in 0..n {
        let (t, rho) = (Exact::exp(batch.ln_t[k]), Exact::exp(batch.ln_rho[k]));
        let f = net_get(
            &g,
            false,
            &x,
            t,
            batch.ln_t[k] / ln10,
            rho,
            batch.ln_rho[k] / ln10,
            comp.abar,
            comp.zbar,
            comp.z2bar,
            comp.ye,
            0.0,
            0.0,
            0.0,
            &rf,
            1.0,
            ScreeningMode::Chugunov,
        )
        .unwrap();
        let e = f.eps_nuc.unwrap();
        assert!(rel(out.eps_nuc.val[k], e, e.abs()) < tol, "eps");
        // Energy by reaction category, MESA's eps_nuc_categories (pp,
        // cno, tri_alpha, ...), against the frozen net, relative to the
        // largest category.
        let cats = f.eps_nuc_categories.expect("frozen categories");
        let got =
            &out.eps_cats[k * NUM_EPS_CATEGORIES..(k + 1) * NUM_EPS_CATEGORIES];
        let cscale = cats.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(cscale > 0.0);
        for (cat, (mine, frozen)) in got.iter().zip(&cats).enumerate() {
            assert!(
                rel(*mine, *frozen, cscale) < tol,
                "category {cat}: {mine:e} vs {frozen:e}"
            );
        }
        // The eps derivatives depart from frozen by design (consistent
        // pp-split derivative); they are checked by finite differences in
        // tests/fd_derivatives.rs. The density derivative has no such term
        // only when the split is inactive, so it is not compared here.
        let dx = f.dxdt.unwrap();
        let dxx = f.d_dxdt_dx.unwrap();
        let scale = dx
            .iter()
            .zip(net.species())
            .fold(0.0_f64, |m, (v, s)| m.max((v / s.a).abs()));
        for i in 0..ni {
            let ai = net.species()[i].a;
            assert!(rel(out.dydt[i * n + k], dx[i] / ai, scale) < tol, "dydt");
            for j in 0..ni {
                let aj = net.species()[j].a;
                let fj = dxx[i * ni + j] * aj / ai;
                let jscale = dxx.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                assert!(
                    rel(out.jac[k * ni * ni + j * ni + i], fj, jscale)
                        < 1e3 * tol,
                    "jac {i} {j}"
                );
            }
        }
        net.eval_zone::<P>(
            &mut ws,
            &x,
            batch.ln_rho[k],
            batch.ln_t[k],
            comp.abar,
            comp.zbar,
            &mut zn,
        )
        .unwrap();
        assert_eq!(
            zn.eps_nuc.to_bits(),
            out.eps_nuc.val[k].to_bits(),
            "eval_zone matches eval_batch"
        );
        let ddt = f.d_dxdt_dt.unwrap();
        for i in 0..ni {
            let ai = net.species()[i].a;
            let v = ddt[i] * t / ai;
            assert!(
                rel(zn.d_dydt_d_ln_t[i], v, scale * 30.0) < 1e3 * tol,
                "d dydt / dlnT"
            );
        }
    }
}

#[test]
fn provider_exact_matches_frozen_net_get_in_engine_units() {
    run::<Exact>(1e-12);
}

#[test]
fn provider_fast_matches_frozen_net_get_in_engine_units() {
    run::<Fast>(1e-12);
}
