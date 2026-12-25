#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::useless_vec
)]
//! Where fresh frozen EOS values differ from the captured AUX (#2225, probe).
use std::path::PathBuf;

use spyres_eos::{
    eos_dt_get_zones_with_logs, EosConfig, HelmTable, I_CHI_RHO, I_CHI_T, I_CP,
    I_FRAC_FREE_EOS, I_FRAC_SKYE, I_GRAD_AD, I_LN_PGAS,
};
use spyres_next_eos::zones::load;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (chem_id, zones) = load(&PathBuf::from(&a[1]), a[2].parse().unwrap());
    let ht = HelmTable::builtin().unwrap();
    let cfg = EosConfig::default();
    let rho: Vec<f64> = zones.iter().map(|z| z.rho).collect();
    let lr: Vec<f64> = zones.iter().map(|z| z.log_rho).collect();
    let t: Vec<f64> = zones.iter().map(|z| z.t).collect();
    let lt: Vec<f64> = zones.iter().map(|z| z.log_t).collect();
    let xa: Vec<f64> = zones.iter().flat_map(|z| z.x.iter().copied()).collect();
    let r =
        eos_dt_get_zones_with_logs(ht, &rho, &lr, &t, &lt, &chem_id, &xa, &cfg)
            .unwrap();
    let names = ["chi_rho", "chi_T", "Cp", "Peos", "grad_ad"];
    let mut worst = vec![(0.0_f64, 0usize); 5];
    let mut hist = [[0usize; 6]; 5];
    for (i, o) in r.iter().enumerate() {
        let t4 = zones[i].t * zones[i].t * zones[i].t * zones[i].t;
        let p = spyres_math::exp(o.res[I_LN_PGAS])
            + 7.565_733_250_280_007e-15 * t4 / 3.0;
        let v = [
            o.res[I_CHI_RHO],
            o.res[I_CHI_T],
            o.res[I_CP],
            p,
            o.res[I_GRAD_AD],
        ];
        for j in 0..5 {
            let d = (v[j] - zones[i].aux[j]).abs() / zones[i].aux[j].abs();
            if d > worst[j].0 {
                worst[j] = (d, i);
            }
            let b = if d == 0.0 {
                0
            } else if d < 1e-15 {
                1
            } else if d < 1e-13 {
                2
            } else if d < 1e-12 {
                3
            } else if d < 1e-10 {
                4
            } else {
                5
            };
            hist[j][b] += 1;
        }
    }
    // Sensitivity of each captured quantity to one-ulp changes of the inputs (T, rho, logT, logRho).
    let up = |v: f64, k: i64| f64::from_bits((v.to_bits() as i64 + k) as u64);
    let mut sens = vec![0.0_f64; zones.len()];
    for (kt, kr) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
        let lnt: Vec<f64> = zones.iter().map(|z| up(z.ln_t, kt)).collect();
        let lnr: Vec<f64> = zones.iter().map(|z| up(z.ln_rho, kr)).collect();
        let t2: Vec<f64> = lnt.iter().map(|&v| spyres_math::exp(v)).collect();
        let r2: Vec<f64> = lnr.iter().map(|&v| spyres_math::exp(v)).collect();
        let lt2: Vec<f64> =
            lnt.iter().map(|&v| v / spyres_const::LN10).collect();
        let lr2: Vec<f64> =
            lnr.iter().map(|&v| v / spyres_const::LN10).collect();
        let r3 = eos_dt_get_zones_with_logs(
            ht, &r2, &lr2, &t2, &lt2, &chem_id, &xa, &cfg,
        )
        .unwrap();
        for i in 0..zones.len() {
            let d = (r3[i].res[I_CHI_RHO] - r[i].res[I_CHI_RHO]).abs()
                / r[i].res[I_CHI_RHO].abs();
            sens[i] = sens[i].max(d);
        }
    }
    let mut ratio: Vec<f64> = (0..zones.len())
        .filter(|&i| {
            ((r[i].res[I_CHI_RHO] - zones[i].aux[0]).abs()
                / zones[i].aux[0].abs())
                > 1e-13
        })
        .map(|i| {
            ((r[i].res[I_CHI_RHO] - zones[i].aux[0]).abs()
                / zones[i].aux[0].abs())
                / sens[i].max(1e-300)
        })
        .collect();
    ratio.sort_by(f64::total_cmp);
    let q = |f: f64| ratio[((ratio.len() - 1) as f64 * f) as usize];
    let mut sk: Vec<f64> = sens.clone();
    sk.sort_by(f64::total_cmp);
    println!(
        "chi_rho one-ulp input sensitivity: median {:.1e}, max {:.1e}",
        sk[sk.len() / 2],
        sk[sk.len() - 1]
    );
    println!("mismatch / one-ulp sensitivity over {} zones with mismatch > 1e-13: median {:.2}, 90% {:.2}, 99% {:.2}, max {:.2}", ratio.len(), q(0.5), q(0.9), q(0.99), q(1.0));
    println!(
        "zones {}; bins: exact, <1e-15, <1e-13, <1e-12, <1e-10, >=1e-10",
        zones.len()
    );
    for j in 0..5 {
        let (d, i) = worst[j];
        let z = &zones[i];
        let o = &r[i];
        println!("{:8} worst {d:.2e} at model {} k {} logT {:.3} logRho {:.3} skye {} free {}; bins {:?}", names[j], z.model, z.k, z.log_t, z.log_rho, o.res[I_FRAC_SKYE], o.res[I_FRAC_FREE_EOS], hist[j]);
    }
}
