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
                comp.ye, &rf,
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
