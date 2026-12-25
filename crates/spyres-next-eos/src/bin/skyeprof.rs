#![allow(
    clippy::cast_precision_loss,
    clippy::items_after_statements,
    clippy::many_single_char_names,
    clippy::similar_names
)]
//! Breakdown of the frozen Skye evaluation on captured Skye zones (#2225, probe).
//! Usage: `skyeprof <capture_dir> <every> <passes>`
use std::path::PathBuf;
use std::time::Instant;

use spyres_autodiff::AutoDiffReal2VarOrder3 as D3;
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_eos::{
    compute_f_ideal_ion, compute_ion_offset_from_za, compute_xne,
    extrapolate_free_energy, get_skye_alfa, get_skye_for_eosdt_into,
    nonideal_corrections, EosConfig, EosEvalOutput, HelmTable,
};
use spyres_next_eos::zones::load;
use spyres_next_num::{Exact, MathPolicy};

fn time(n: usize, passes: usize, mut f: impl FnMut(usize) -> f64) -> f64 {
    let mut v = Vec::new();
    let mut s = 0.0;
    for _ in 0..passes {
        let t0 = Instant::now();
        for i in 0..n {
            s += f(i);
        }
        v.push(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    std::hint::black_box(s);
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

struct Z {
    t: f64,
    rho: f64,
    abar: f64,
    zbar: f64,
    x: Vec<f64>,
    // selected species
    az: Vec<f64>,
    acmi: Vec<f64>,
    ya: Vec<f64>,
}

#[allow(clippy::too_many_lines)]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (chem_id, zones) = load(&PathBuf::from(&a[1]), a[2].parse().unwrap());
    let passes: usize = a[3].parse().unwrap();
    let ht = HelmTable::builtin().unwrap();
    let cfg = EosConfig::default();
    let sc = cfg.skye;
    let cat = NuclideCatalog::builtin_ref();
    let (mut zi, mut az, mut acmi, mut ab) = (vec![], vec![], vec![], vec![]);
    for &c in &chem_id {
        let n = cat.get_by_id(c).unwrap();
        zi.push(n.z);
        az.push(n.z as f64);
        acmi.push(n.w);
        ab.push(n.z_plus_n as f64);
    }
    let mut zs = Vec::new();
    for z in &zones {
        let c = get_composition_info(cat, &chem_id, &z.x, true).unwrap();
        if get_skye_alfa(ht, z.log_rho, z.log_t, c.abar, c.zbar).0 >= 1.0 {
            continue;
        }
        let mut s = Z {
            t: z.t,
            rho: z.rho,
            abar: c.abar,
            zbar: c.zbar,
            x: z.x.clone(),
            az: vec![],
            acmi: vec![],
            ya: vec![],
        };
        let mut norm = 0.0;
        let mut xs = vec![];
        let mut asel = vec![];
        for j in 0..z.x.len() {
            if z.x[j] > sc.mass_fraction_limit_for_skye {
                s.az.push(az[j]);
                s.acmi.push(acmi[j]);
                asel.push(ab[j]);
                xs.push(z.x[j]);
                norm += z.x[j];
            }
        }
        let mut yn = 0.0;
        for (k, x) in xs.iter().enumerate() {
            let y = x / norm / asel[k];
            s.ya.push(y);
            yn += y;
        }
        for y in &mut s.ya {
            *y /= yn;
        }
        zs.push(s);
    }
    let n = zs.len();
    let nsp: f64 = zs.iter().map(|s| s.ya.len() as f64).sum::<f64>() / n as f64;
    let nsp7: f64 = zs
        .iter()
        .map(|s| s.ya.iter().filter(|&&y| y > 1e-7).count() as f64)
        .sum::<f64>()
        / n as f64;
    println!("Skye zones {n}; species selected per zone {nsp:.1} (above 1e-7 in y: {nsp7:.1})");
    let mut out = EosEvalOutput::zeros(0);
    let all_sc: Vec<_> = az
        .iter()
        .zip(&acmi)
        .map(|(&z, &m)| spyres_next_eos::skye::SolidConst::new(z, m))
        .collect();
    let whole = time(n, passes, |i| {
        let s = &zs[i];
        get_skye_for_eosdt_into(
            &sc, ht, s.t, s.rho, s.abar, s.zbar, &s.x, &zi, &acmi, &ab,
            &mut out,
        )
        .unwrap();
        out.res[0]
    });
    let mut nphase = 0usize;
    for s in &zs {
        get_skye_for_eosdt_into(
            &sc, ht, s.t, s.rho, s.abar, s.zbar, &s.x, &zi, &acmi, &ab,
            &mut out,
        )
        .unwrap();
        if out.res[spyres_eos::I_PHASE] != 0.0
            || out.res[spyres_eos::I_LATENT_DDLNT] != 0.0
        {
            nphase += 1;
        }
    }
    println!("zones with nonzero phase or latent heat: {nphase} of {n}");
    let td = |s: &Z| (D3::var1(s.t), D3::var2(s.rho));
    let fid = time(n, passes, |i| {
        let s = &zs[i];
        let (t, d) = td(s);
        compute_f_ideal_ion(t, d, s.abar, &s.acmi, &s.ya).val
    });
    let off = time(n, passes, |i| {
        let s = &zs[i];
        compute_ion_offset_from_za(&s.x, &zi, &ab)
    });
    let ele = time(n, passes, |i| {
        let s = &zs[i];
        let (t, d) = td(s);
        let ye = s.zbar / s.abar;
        ht.compute_ideal_ele(
            s.t,
            s.rho,
            ye * s.rho,
            t.log10().val,
            d.log10().val,
            s.zbar,
            1.0 / s.abar,
            ye,
        )
        .0
        .val
    });
    let non = time(n, passes, |i| {
        let s = &zs[i];
        let (t, d) = td(s);
        let xne = compute_xne(d, 1.0 / s.abar, s.zbar);
        nonideal_corrections(
            &s.ya,
            &s.az,
            &s.acmi,
            sc.skye_min_gamma_for_solid,
            sc.skye_max_gamma_for_liquid,
            sc.skye_solid_mixing_rule,
            d,
            t,
            xne,
            s.abar,
        )
        .unwrap()
        .df
        .val
    });
    let rs_of = |s: &Z| {
        let (t, d) = td(s);
        let xne = compute_xne(d, 1.0 / s.abar, s.zbar);
        let a0 = 0.529_177_210_903e-8_f64;
        let dens = xne * (a0 * a0 * a0);
        (t, (3.0 / ((4.0 * spyres_const::PI) * dens)).powf(1.0 / 3.0))
    };
    let mut nliq_extrap = 0usize;
    let mut nsol_extrap = 0usize;
    let mut ncalls = 0usize;
    for s in &zs {
        let (t, rs) = rs_of(s);
        for k in 0..s.ya.len() {
            if s.ya[k] > 1e-7 && s.az[k] != 0.0 {
                ncalls += 1;
                let z53 = Exact::pow(s.az[k], 5.0 / 3.0);
                let qe = 4.803_204_712_570_263e-10_f64;
                let gami = z53 * (qe * qe)
                    / (0.529_177_210_903e-8 * 1.380_649e-16 * t.val * rs.val);
                if gami >= sc.skye_max_gamma_for_liquid {
                    nliq_extrap += 1;
                }
                if gami <= sc.skye_min_gamma_for_solid {
                    nsol_extrap += 1;
                }
            }
        }
    }
    let liq = time(n, passes, |i| {
        let s = &zs[i];
        let (t, rs) = rs_of(s);
        let mut a = 0.0;
        for k in 0..s.ya.len() {
            if s.ya[k] > 1e-7 && s.az[k] != 0.0 {
                a += extrapolate_free_energy(
                    0,
                    t,
                    rs,
                    s.az[k],
                    s.acmi[k],
                    sc.skye_min_gamma_for_solid,
                    sc.skye_max_gamma_for_liquid,
                )
                .unwrap()
                .val;
            }
        }
        a
    });
    let sol = time(n, passes, |i| {
        let s = &zs[i];
        let (t, rs) = rs_of(s);
        let mut a = 0.0;
        for k in 0..s.ya.len() {
            if s.ya[k] > 1e-7 && s.az[k] != 0.0 {
                a += extrapolate_free_energy(
                    1,
                    t,
                    rs,
                    s.az[k],
                    s.acmi[k],
                    sc.skye_min_gamma_for_solid,
                    sc.skye_max_gamma_for_liquid,
                )
                .unwrap()
                .val;
            }
        }
        a
    });
    use spyres_eos::skye::{coulomb_liquid as cl, coulomb_solid as cs};
    let game_of = |t: D3, rs: D3| {
        (4.803_204_712_570_263e-10_f64 * 4.803_204_712_570_263e-10)
            / ((0.529_177_210_903e-8 * 1.380_649e-16) * t * rs)
    };
    let exc = time(n, passes, |i| {
        let (t, rs) = rs_of(&zs[i]);
        cl::excor7_order3(rs, game_of(t, rs)).val
    });
    let lscr = time(n, passes, |i| {
        let s = &zs[i];
        let (t, rs) = rs_of(s);
        let g = game_of(t, rs);
        let mut a = 0.0;
        for k in 0..s.ya.len() {
            if s.ya[k] > 1e-7 && s.az[k] != 0.0 {
                a += cl::ocp_liquid_screening_free_energy_correction(
                    s.az[k], s.acmi[k], g, rs,
                )
                .unwrap()
                .val;
            }
        }
        a
    });
    let sscr = time(n, passes, |i| {
        let s = &zs[i];
        let (t, rs) = rs_of(s);
        let g = game_of(t, rs);
        let mut a = 0.0;
        for k in 0..s.ya.len() {
            if s.ya[k] > 1e-7 && s.az[k] != 0.0 {
                a += cs::ocp_solid_screening_free_energy_correction(
                    s.az[k], s.acmi[k], g, rs,
                )
                .unwrap()
                .val;
            }
        }
        a
    });
    let smix = time(n, passes, |i| {
        let s = &zs[i];
        let (t, rs) = rs_of(s);
        cs::solid_mixing_rule_correction(
            sc.skye_solid_mixing_rule,
            &s.ya,
            &s.az,
            game_of(t, rs),
        )
        .val
    });
    println!("  excor7 {exc:.2}, liquid screening over species {lscr:.2}, solid screening over species {sscr:.2}, solid mixing rule {smix:.2}");
    let scs: Vec<Vec<_>> = zs
        .iter()
        .map(|s| {
            s.az.iter()
                .zip(&s.acmi)
                .map(|(&z, &m)| spyres_next_eos::skye::SolidConst::new(z, m))
                .collect()
        })
        .collect();
    let consts = time(n, passes, |i| {
        let s = &zs[i];
        s.az.iter()
            .zip(&s.acmi)
            .map(|(&z, &m)| spyres_next_eos::skye::SolidConst::new(z, m).s())
            .sum::<f64>()
    });
    let pl0 = time(n, passes, |i| {
        let s = &zs[i];
        let (t, rs) = rs_of(s);
        spyres_next_eos::skye::probe_liquid(
            0,
            t,
            rs,
            game_of(t, rs),
            &s.ya,
            &s.az,
            &s.acmi,
            &scs[i],
        )
    });
    let pl1 = time(n, passes, |i| {
        let s = &zs[i];
        let (t, rs) = rs_of(s);
        spyres_next_eos::skye::probe_liquid(
            1,
            t,
            rs,
            game_of(t, rs),
            &s.ya,
            &s.az,
            &s.acmi,
            &scs[i],
        )
    });
    let mut o2 = EosEvalOutput::zeros(0);
    let newsk = time(n, passes, |i| {
        let s = &zs[i];
        spyres_next_eos::skye::skye_liquid(
            &sc, ht, s.t, s.rho, s.abar, s.zbar, &s.x, &zi, &acmi, &ab,
            &all_sc, true, &mut o2,
        )
        .unwrap();
        o2.res[0]
    });
    println!("  new: whole skye_liquid {newsk:.2}; liquid OCP+extrap {pl0:.2}, liquid screening {pl1:.2} (each incl. rs setup {:.2})", 0.0);
    let solv = time(n, passes, |i| {
        let s = &zs[i];
        let (t, rs) = rs_of(s);
        let g = game_of(t, rs);
        let fl = vec![0.1; s.ya.len()];
        spyres_next_eos::skye::probe_solid_value(
            t.val, rs.val, g.val, &s.ya, &s.az, &scs[i], &fl,
        )
    });
    let smx = time(n, passes, |i| {
        let s = &zs[i];
        let (t, rs) = rs_of(s);
        let g = game_of(t, rs);
        spyres_next_eos::skye::probe_solid_mixing(g.val, &s.ya, &s.az, &scs[i])
    });
    println!(
        "  new solid mixing value {smx:.2}; default rule {:?}",
        sc.skye_solid_mixing_rule
    );
    println!("  new solid value path {solv:.2} (constants prebuilt; building them costs {consts:.2})");
    let rso = time(n, passes, |i| rs_of(&zs[i]).1.val);
    let crl = time(n, passes, |i| {
        spyres_math::pow(zs[i].t, 1.0 / 3.0)
            + spyres_math::log(zs[i].rho)
            + spyres_math::exp(zs[i].abar)
    });
    let dmul = time(n, passes, |i| {
        let (t, d) = td(&zs[i]);
        (t * d * t * d * t * d * t * d * t * d).val
    });
    let whole2 = time(n, passes, |i| {
        let s = &zs[i];
        get_skye_for_eosdt_into(
            &sc, ht, s.t, s.rho, s.abar, s.zbar, &s.x, &zi, &acmi, &ab,
            &mut out,
        )
        .unwrap();
        out.res[0]
    });
    println!("us per Skye zone: whole {whole:.2} (repeat at end {whole2:.2})");
    println!("  nonideal_corrections {non:.2}  of which: liquid OCP+extrap over species {liq:.2}, solid OCP+extrap {sol:.2} (screening and mixing terms are the rest), rs/xne setup {rso:.3}");
    println!("  ideal ion {fid:.2}, ion offset {off:.3}, electron table (HELM quintic, order 3) {ele:.2}; rest (pack_for_export, phase, setup) {:.2}", whole - non - fid - off - ele);
    println!("  species calls per zone {:.1}; liquid branch extrapolated {:.1}%, solid branch extrapolated {:.1}%", ncalls as f64 / n as f64, 100.0 * nliq_extrap as f64 / ncalls as f64, 100.0 * nsol_extrap as f64 / ncalls as f64);
    println!("  reference: 3 crlibm calls (pow, log, exp) {crl:.3} us; 9 order-3 dual multiplies {dmul:.3} us");
}
