// SPDX-License-Identifier: GPL-3.0-or-later
//! `FastEos` agreement with `use_pc = true, use_skye = false`: below
//! `log_rho2_pc_limit` (`2.8`) points stay on the fast table path (`a_pc = 1`);
//! above it points delegate to the frozen cascade with `PC` active.

#![allow(clippy::float_cmp)]

use spyres_chem::NuclideCatalog;
use spyres_eos::{
    EosConfig, I_CHI_RHO, I_CHI_T, I_CP, I_ETA, I_FRAC_PC, I_GAMMA1, I_GRAD_AD,
    I_LN_E, I_LN_FREE_E, I_LN_PGAS, I_LN_S,
};
use spyres_next_eos::{FastEos, Route};

fn ids(names: &[&str]) -> Vec<usize> {
    let cat = NuclideCatalog::builtin_ref();
    names
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect()
}

#[test]
fn use_pc_with_skye_off_matches_frozen_below_and_above_pc_threshold() {
    let chem_id = ids(&["h1", "he4", "c12", "o16"]);
    let xa = [0.70, 0.25, 0.02, 0.03];

    let cfg = EosConfig {
        use_pc: true,
        use_skye: false,
        ..EosConfig::default()
    };
    let fast = FastEos::with_config(chem_id.clone(), cfg).expect("fast EOS");

    let mut frozen_cfg = cfg;
    frozen_cfg.skye.mass_fraction_limit_for_skye *= 1.0 + 1.0e-12;
    let frozen =
        FastEos::with_config(chem_id, frozen_cfg).expect("frozen oracle EOS");

    let channels = [
        I_LN_PGAS,
        I_LN_E,
        I_LN_S,
        I_LN_FREE_E,
        I_ETA,
        I_GRAD_AD,
        I_CHI_RHO,
        I_CHI_T,
        I_CP,
        I_GAMMA1,
    ];

    for (log_t, log_rho) in [(4.5, -6.0), (6.0, -3.0)] {
        let ln_t = log_t * std::f64::consts::LN_10;
        let ln_rho = log_rho * std::f64::consts::LN_10;
        let a = fast.eval_zone(ln_rho, ln_t, &xa, 0).expect("fast");
        let b = frozen.eval_zone(ln_rho, ln_t, &xa, 0).expect("frozen");
        assert_eq!(a.route, Route::Table, "({log_t}, {log_rho})");
        assert_eq!(b.route, Route::Frozen, "({log_t}, {log_rho})");
        assert_eq!(b.res[I_FRAC_PC], 0.0, "({log_t}, {log_rho})");
        for ch in channels {
            let tol = 1.0e-12 * b.res[ch].abs().max(1.0);
            assert!(
                (a.res[ch] - b.res[ch]).abs() <= tol,
                "below ({log_t}, {log_rho}) ch {ch}: {} vs {}",
                a.res[ch],
                b.res[ch]
            );
        }
        assert!(
            fast.eval_dt_exact(log_rho, log_t, 0.70, 0.05)
                .expect("eval_dt_exact")
                .is_some(),
            "below ({log_t}, {log_rho}) should stay on tiled path"
        );
    }

    for (log_t, log_rho) in [(6.5, 3.5), (7.0, 4.0)] {
        let ln_t = log_t * std::f64::consts::LN_10;
        let ln_rho = log_rho * std::f64::consts::LN_10;
        let a = fast.eval_zone(ln_rho, ln_t, &xa, 0).expect("fast");
        let b = frozen.eval_zone(ln_rho, ln_t, &xa, 0).expect("frozen");
        assert_eq!(a.route, Route::Frozen, "({log_t}, {log_rho})");
        assert_eq!(b.route, Route::Frozen, "({log_t}, {log_rho})");
        assert!(b.res[I_FRAC_PC] > 0.0, "({log_t}, {log_rho})");
        assert_eq!(a.res[I_FRAC_PC].to_bits(), b.res[I_FRAC_PC].to_bits());
        for ch in channels {
            assert_eq!(
                a.res[ch].to_bits(),
                b.res[ch].to_bits(),
                "above ({log_t}, {log_rho}) ch {ch}"
            );
        }
        assert!(
            fast.eval_dt_exact(log_rho, log_t, 0.70, 0.05)
                .expect("eval_dt_exact")
                .is_none(),
            "above ({log_t}, {log_rho}) must delegate to frozen PC"
        );
    }
}
