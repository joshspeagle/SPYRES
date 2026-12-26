//! The compiled basic.net evaluation agrees with the frozen `net_get` on a
//! grid of synthetic states (needs the installed rate data).
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_net::{net_get, NetGeneralInfo};
use spyres_next_net::math::PolyFast;
use spyres_next_net::net::CompiledNet;
use spyres_next_num::{Exact, MathPolicy};
use spyres_rates::ScreeningMode;

#[test]
fn compiled_basic_net_matches_frozen_net_get_to_1e_12_on_a_state_grid() {
    let g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let cn = CompiledNet::compile::<PolyFast>(&g).expect("compile");
    let mut ws = cn.workspace();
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
    let rf = vec![1.0; g.num_reactions];
    for lt in [6.5, 7.0, 7.3, 7.8, 8.2] {
        for lr in [-2.0, 0.0, 2.0, 4.0] {
            let (t, rho) = (Exact::pow(10.0, lt), Exact::pow(10.0, lr));
            let f = net_get(
                &g,
                false,
                &x,
                t,
                lt,
                rho,
                lr,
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
            cn.eval::<PolyFast>(
                &mut ws, &x, t, lt, rho, lr, comp.abar, comp.zbar, comp.z2bar,
                comp.ye, [0.0; 3], &rf,
            )
            .unwrap();
            let e = f.eps_nuc.unwrap();
            assert!(
                (ws.out.eps_nuc - e).abs() <= 1e-12 * e.abs(),
                "eps at {lt} {lr}"
            );
            let dx = f.dxdt.unwrap();
            let scale = dx.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for (a, b) in ws.out.dxdt.iter().zip(&dx) {
                assert!((a - b).abs() <= 1e-12 * scale, "dxdt at {lt} {lr}");
            }
        }
    }
}

/// `max_safe_logT_for_rates` reaches the general network: at log T 10.1
/// and 10.25 the compiled basic.net with the cap set
/// (`CompiledNet::set_max_safe_logt`) agrees with the frozen `net_get` of
/// a network built with the same cap to the 1e-12 of
/// `compiled_basic_net_matches_frozen_net_get_to_1e_12_on_a_state_grid`,
/// for the default 10 and for 10.5, and the two caps differ there.
#[test]
fn the_rate_cap_reaches_the_general_network_past_log_t_ten() {
    let g0 = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let xa = [0.6, 1e-5, 0.38, 0.003, 0.01, 0.005, 0.0015];
    let mut x = xa.to_vec();
    x.push(1.0 - xa.iter().sum::<f64>());
    let comp = get_composition_info(
        NuclideCatalog::builtin_ref(),
        &g0.chem_id,
        &x,
        true,
    )
    .unwrap();
    let rf = vec![1.0; g0.num_reactions];
    let mut eps_at = Vec::new();
    for cap in [10.0, 10.5] {
        let mut capped = g0.clone();
        capped.max_safe_logt_for_rates = cap;
        let mut cn = CompiledNet::compile::<PolyFast>(&g0).expect("compile");
        cn.set_max_safe_logt(cap);
        let mut ws = cn.workspace();
        for lt in [10.1, 10.25] {
            let lr = 6.0;
            let (temp, rho) = (Exact::pow(10.0, lt), Exact::pow(10.0, lr));
            let fro = net_get(
                &capped,
                false,
                &x,
                temp,
                lt,
                rho,
                lr,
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
            cn.eval::<PolyFast>(
                &mut ws, &x, temp, lt, rho, lr, comp.abar, comp.zbar,
                comp.z2bar, comp.ye, [0.0; 3], &rf,
            )
            .unwrap();
            let eps_f = fro.eps_nuc.unwrap();
            assert!(
                (ws.out.eps_nuc - eps_f).abs() <= 1e-12 * eps_f.abs(),
                "cap {cap} logT {lt}: eps {} frozen {eps_f}",
                ws.out.eps_nuc
            );
            let dx = fro.dxdt.unwrap();
            let scale = dx.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for (a, b) in ws.out.dxdt.iter().zip(&dx) {
                assert!((a - b).abs() <= 1e-12 * scale, "dxdt at {lt}");
            }
            eps_at.push(ws.out.eps_nuc);
        }
    }
    assert_ne!(
        eps_at[0], eps_at[2],
        "the cap changes nothing at log T 10.1"
    );
}
