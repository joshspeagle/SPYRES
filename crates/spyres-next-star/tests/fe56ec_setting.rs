// SPDX-License-Identifier: GPL-3.0-or-later
//! The fake Fe56 electron-capture setting reaches the compiled network
//! (`#2205`). MESA's star sets `fe56ec_fake_factor` and
//! `min_T_for_fe56ec_fake_factor` on its network handle unconditionally
//! (`star/private/net.f90:747-748`, defaults `1d-7`, `3d9`); the net
//! module's own handle default is `1d-4`. At the centre of MESA 26.4.1's
//! 20M `to_lgTmax` run at model 2000 (profile 11, zone 1720), the Cr60
//! production of the network `StarNetwork::for_config` builds, which only
//! the fake capture feeds, is compared with the frozen `net_get` given the
//! same setting, within the `approx21` contract's rounding bound (`2e-14`,
//! `spyres-next-net/tests/a21_contract.rs`).

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_net::net_get;
use spyres_next_net::provider::ZoneNet;
use spyres_next_net::split_burn::star_net_info;
use spyres_next_num::{Exact, MathPolicy as _};
use spyres_next_star::recipe::{StarConfig, MESA_FE56EC};
use spyres_next_star::species::StarNetwork;
use spyres_rates::ScreeningMode;

const NET: &str = "approx21_cr60_plus_co56.net";
/// `log10 T`, `log10 rho`, `eta` of the state.
const LOG_T: f64 = 9.487_699_955_769_75;
const LOG_RHO: f64 = 7.811_338_197_828_639;
const ETA: f64 = 4.025_440_793_698_879;
/// Mass fractions by species name (the profile's values, written as
/// the shortest decimal of the same `f64`).
const X: [(&str, f64); 22] = [
    ("neut", 2.622_643_428_979_693e-15),
    ("h1", 0.0),
    ("prot", 7.493_714_898_445_383e-09),
    ("he3", 0.0),
    ("he4", 3.177_217_307_251_985e-08),
    ("c12", 2.458_436_531_573_051e-09),
    ("n14", 0.0),
    ("o16", 7.860_422_045_944_78e-07),
    ("ne20", 1.135_815_954_933_995_5e-10),
    ("mg24", 9.897_593_436_907_386e-06),
    ("si28", 0.514_786_703_162_111_1),
    ("s32", 0.282_366_024_055_087_65),
    ("ar36", 0.049_240_800_242_556_546),
    ("ca40", 0.038_963_117_930_762_5),
    ("ti44", 2.485_885_426_659_000_8e-05),
    ("cr48", 0.000_184_084_468_795_761_48),
    ("cr60", 7.369_163_506_826_211e-09),
    ("fe52", 2.982_959_818_149_98e-05),
    ("fe54", 0.109_729_089_848_334_15),
    ("fe56", 0.001_417_728_146_138_153_7),
    ("co56", 0.002_812_814_373_250_117),
    ("ni56", 0.000_434_216_477_799_114_6),
];
const BOUND: f64 = 2e-14;

/// `dY(cr60)/dt` (mol g^-1 s^-1) from the star's network and from the
/// frozen network with the same fake-capture setting.
fn cr60_rates(fe56ec: (f64, f64)) -> (f64, f64) {
    let mut cfg = StarConfig::new(NET, 0.02, 2.0);
    cfg.fe56ec = fe56ec;
    let net = StarNetwork::for_config(&cfg).expect("network");
    assert_eq!(net.network().fe56ec(), fe56ec);
    let names: Vec<&str> = net
        .network()
        .species()
        .iter()
        .map(|s| s.name.as_str())
        .collect();
    let xs: Vec<f64> = names
        .iter()
        .map(|n| X.iter().find(|(m, _)| m == n).expect("species").1)
        .collect();
    let icr = names.iter().position(|n| *n == "cr60").unwrap();
    let def =
        star_net_info(net.network(), cfg.net_log_tcut, fe56ec.0, fe56ec.1);
    let comp = get_composition_info(
        NuclideCatalog::builtin_ref(),
        &def.chem_id,
        &xs,
        true,
    )
    .unwrap();
    let ln10 = spyres_const::LN10;
    let mut ws = net.network().workspace();
    let mut zn = ZoneNet::default();
    net.network()
        .eval_zone::<Exact>(
            &mut ws,
            &xs,
            LOG_RHO * ln10,
            LOG_T * ln10,
            comp.abar,
            comp.zbar,
            [ETA, 0.0, 0.0],
            &mut zn,
        )
        .unwrap();
    let (temp, rho) = (Exact::exp(LOG_T * ln10), Exact::exp(LOG_RHO * ln10));
    let rf = vec![1.0; def.num_reactions];
    let frz = net_get(
        &def,
        false,
        &xs,
        temp,
        LOG_T,
        rho,
        LOG_RHO,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        ETA,
        0.0,
        0.0,
        &rf,
        1.0,
        ScreeningMode::Chugunov,
    )
    .unwrap();
    let mass_a = net.network().species()[icr].a;
    (zn.dydt[icr], frz.dxdt.unwrap()[icr] / mass_a)
}

#[test]
fn cr60_production_follows_the_stars_fake_fe56_capture_at_mesas_default() {
    let (ours, frozen) = cr60_rates(MESA_FE56EC);
    assert!(frozen > 0.0);
    assert!(
        (ours - frozen).abs() <= BOUND * frozen,
        "{ours:e} vs {frozen:e}"
    );
}

#[test]
fn cr60_production_follows_another_fake_fe56_capture_factor() {
    let (ours, frozen) = cr60_rates((1e-5, 3e9));
    let (at_default, _) = cr60_rates(MESA_FE56EC);
    assert!(
        (ours - frozen).abs() <= BOUND * frozen,
        "{ours:e} vs {frozen:e}"
    );
    // Linear in the factor: 100 times the default's.
    assert!((ours / at_default - 100.0).abs() < 1e-9);
}

#[test]
fn no_cr60_production_below_the_fake_capture_threshold() {
    let (ours, frozen) = cr60_rates((1e-7, 4e9));
    assert_eq!(frozen, 0.0);
    assert_eq!(ours, 0.0);
}
