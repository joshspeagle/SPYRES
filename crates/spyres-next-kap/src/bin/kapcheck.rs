#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]
//! The new opacity against the frozen `kap_get` on every zone of a capture
//! (#2225, probe). Usage: `kapcheck <capture dir> <every> <zbase> [a09] [exact] [fd]`
use spyres_kap::{kap_get, KapCoOption, KapConfig, KapLowTOption, KapOption};
use spyres_next_eos::fast::opacity_inputs;
use spyres_next_eos::zones::load;
use spyres_next_eos::FastEos;
use spyres_next_kap::fast::{FastKap, Routes, Thermo};
use spyres_next_num::{Exact, MathPolicy};
use std::path::PathBuf;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (chem_id, zones) = load(&PathBuf::from(&a[1]), a[2].parse().unwrap());
    let zbase: f64 = a[3].parse().unwrap();
    let mut cfg = KapConfig {
        zbase,
        ..KapConfig::default()
    };
    // Table sets and options as the cases choose them (`#2225`); one
    // name or several joined by `+`.
    for set in a.get(4).map_or("", String::as_str).split('+') {
        match set {
            "a09" => {
                cfg.kap_option = KapOption::A09;
                cfg.kap_co_option = KapCoOption::A09Co;
                cfg.kap_low_t_option = KapLowTOption::LowTFa05A09p;
            }
            "op_gs98" => cfg.kap_option = KapOption::OpGs98,
            "freedman11" => {
                cfg.kap_low_t_option = KapLowTOption::LowTFreedman11;
            }
            "aesopus" => {
                cfg.kap_low_t_option = KapLowTOption::Aesopus;
                "AESOPUS_AGSS09.h5".clone_into(&mut cfg.aesopus_filename);
            }
            "notype2" => cfg.use_type2_opacities = false,
            "nozbase1" => cfg.use_zbase_for_type1 = false,
            "blend4" => {
                cfg.kap_blend_log_t_lower_bdy = 4.0;
                cfg.kap_blend_log_t_upper_bdy = 4.1;
            }
            "" | "default" | "exact" | "fd" => {}
            other => panic!("unknown set {other}"),
        }
    }
    let eos = FastEos::new(chem_id.clone()).unwrap();
    let exact = a.iter().any(|s| s == "exact");
    let fk = if exact {
        FastKap::new_exact(&cfg, &chem_id)
    } else {
        FastKap::new(&cfg, &chem_id)
    }
    .unwrap();
    let mut mark = [0.0f64; 3];
    let mut mark_at = [(0usize, 0.0f64, 0.0f64); 3];
    let ln10 = spyres_const::LN10;
    let mut routes = Routes::default();
    let (mut n, mut ident, mut both_err, mut err_mismatch) =
        (0u64, 0u64, 0u64, 0u64);
    let mut worst = [0.0f64; 3];
    for (i, z) in zones.iter().enumerate() {
        let r = eos.eval_zone(z.ln_rho, z.ln_t, &z.x, i).unwrap();
        let (fe, eta) = opacity_inputs(&r);
        let th = Thermo {
            log_rho: z.ln_rho / ln10,
            log_t: z.ln_t / ln10,
            lnfree_e: fe,
            eta,
        };
        let f = kap_get(
            &cfg, &chem_id, &z.x, th.log_rho, th.log_t, fe[0], fe[1], fe[2],
            eta[0], eta[1], eta[2],
        );
        let g = fk.eval(&z.x, &th, &mut routes);
        if let (Ok(g), Ok(l)) =
            (&g, fk.eval_kap(&z.x, &th, &mut Routes::default()))
        {
            assert!(
                l[0].to_bits() == g.kap.to_bits()
                    && l[1].to_bits() == g.dlnkap_dln_rho.to_bits()
                    && l[2].to_bits() == g.dlnkap_dln_t.to_bits()
            );
        }
        n += 1;
        match (f, g) {
            (Ok(f), Ok(g)) => {
                let fv = [f.kap, f.dlnkap_dln_rho, f.dlnkap_dln_t];
                let gv = [g.kap, g.dlnkap_dln_rho, g.dlnkap_dln_t];
                if fv.iter().zip(&gv).all(|(a, b)| a.to_bits() == b.to_bits())
                    && f.kap_fracs
                        .iter()
                        .zip(&g.kap_fracs)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                    && f.log10_kap.to_bits() == g.log10_kap.to_bits()
                {
                    ident += 1;
                }
                // Registered bound, in the engine's units (kap, d kap/d ln rho, d kap/d ln T).
                let fo =
                    [f.kap, f.kap * f.dlnkap_dln_rho, f.kap * f.dlnkap_dln_t];
                let go =
                    [g.kap, g.kap * g.dlnkap_dln_rho, g.kap * g.dlnkap_dln_t];
                for c in 0..3 {
                    let allow = if c == 0 {
                        1e-12 * fo[0].abs()
                    } else {
                        1e-12 * (fo[c].abs() + fo[0].abs())
                    };
                    let r = (go[c] - fo[c]).abs() / allow;
                    if r > mark[c] {
                        mark[c] = r;
                        mark_at[c] = (i, th.log_rho, th.log_t);
                    }
                }
                // kap relative; partials relative to |d| + 1 (kap partials are of ln kap).
                worst[0] = worst[0].max(((gv[0] - fv[0]) / fv[0]).abs());
                worst[1] =
                    worst[1].max((gv[1] - fv[1]).abs() / (fv[1].abs() + 1.0));
                worst[2] =
                    worst[2].max((gv[2] - fv[2]).abs() / (fv[2].abs() + 1.0));
            }
            (Err(_), Err(_)) => both_err += 1,
            _ => err_mismatch += 1,
        }
    }
    println!(
        "{}: zones {n}; bit-identical {ident}; both error {both_err}; error mismatch {err_mismatch}; routes direct {} frozen {}; worst rel kap {:.2e} dlnkap/dlnrho {:.2e} dlnkap/dlnT {:.2e}",
        a[1], routes.direct, routes.frozen, worst[0], worst[1], worst[2]
    );
    if a.iter().any(|s| s == "fd") {
        fd_check(&a[1], &cfg, &chem_id, &zones, &eos, &fk);
    }
    println!(
        "  error / allowance (1 = the registered 1e-12 bound): kap {:.3} at {:?}; d/dlnrho {:.3} at {:?}; d/dlnT {:.3} at {:?}",
        mark[0], mark_at[0], mark[1], mark_at[1], mark[2], mark_at[2]
    );
}

/// Index of the grid cell holding `v` (`partition_point`), for edge detection.
fn cell_of(g: &[f64], v: f64) -> usize {
    g.partition_point(|&x| x <= v)
}

/// Registered FD check: central differences in ln rho and ln T (h = 1e-6),
/// with the EOS re-evaluated at each stencil point; per zone and partial,
/// the error |d - FD| / max(|FD|, 1) of the new provider must not exceed the
/// frozen one's plus 1e-8. Zones whose stencil crosses a table cell edge or
/// changes route are listed apart.
fn fd_check(
    name: &str,
    cfg: &KapConfig,
    chem_id: &[usize],
    zones: &[spyres_next_eos::zones::Zone],
    eos: &FastEos,
    fk: &FastKap,
) {
    let ln10 = spyres_const::LN10;
    let h = 1e-6;
    let t1 = &spyres_kap::loader::kap_tables()
        .unwrap()
        .fixed_sets
        .iter()
        .find(|s| s.prefix == cfg.kap_option.prefix())
        .unwrap()
        .z_tables[0]
        .x_tables[0];
    let pot = spyres_kap::conduction::potekhin_table().unwrap();
    let (mut n, mut fails, mut fails_edge, mut edge, mut worst_excess) =
        (0u64, 0u64, 0u64, 0u64, 0.0f64);
    let mut list = Vec::new();
    for (i, z) in zones.iter().enumerate() {
        let lnk = |ln_rho: f64, ln_t: f64, new: bool| -> Option<(f64, bool)> {
            let r = eos.eval_zone(ln_rho, ln_t, &z.x, i).ok()?;
            let (fe, eta) = opacity_inputs(&r);
            let th = Thermo {
                log_rho: ln_rho / ln10,
                log_t: ln_t / ln10,
                lnfree_e: fe,
                eta,
            };
            if new {
                let mut ro = Routes::default();
                let o = fk.eval(&z.x, &th, &mut ro).ok()?;
                Some((Exact::ln(o.kap), ro.direct == 1))
            } else {
                let o = kap_get(
                    cfg, chem_id, &z.x, th.log_rho, th.log_t, fe[0], fe[1],
                    fe[2], eta[0], eta[1], eta[2],
                )
                .ok()?;
                Some((Exact::ln(o.kap), false))
            }
        };
        let r = eos.eval_zone(z.ln_rho, z.ln_t, &z.x, i).unwrap();
        let (fe, eta) = opacity_inputs(&r);
        let th = Thermo {
            log_rho: z.ln_rho / ln10,
            log_t: z.ln_t / ln10,
            lnfree_e: fe,
            eta,
        };
        let Ok(f) = kap_get(
            cfg, chem_id, &z.x, th.log_rho, th.log_t, fe[0], fe[1], fe[2],
            eta[0], eta[1], eta[2],
        ) else {
            continue;
        };
        let g = fk.eval(&z.x, &th, &mut Routes::default()).unwrap();
        let pts = [
            (z.ln_rho + h, z.ln_t),
            (z.ln_rho - h, z.ln_t),
            (z.ln_rho, z.ln_t + h),
            (z.ln_rho, z.ln_t - h),
        ];
        let mut vf = [0.0; 4];
        let mut vn = [0.0; 4];
        let mut routes = [false; 4];
        let mut ok = true;
        for (k, &(lr, lt)) in pts.iter().enumerate() {
            match (lnk(lr, lt, false), lnk(lr, lt, true)) {
                (Some(a), Some(b)) => {
                    vf[k] = a.0;
                    vn[k] = b.0;
                    routes[k] = b.1;
                }
                _ => ok = false,
            }
        }
        if !ok {
            continue;
        }
        n += 1;
        // Edge: any stencil point in another Type 1 or Potekhin cell, or another route.
        let cells = |lr: f64, lt: f64| {
            let (l10r, l10t) = (lr / ln10, lt / ln10);
            (
                cell_of(&t1.log_rs, l10r - 3.0 * l10t + 18.0),
                cell_of(&t1.log_ts, l10t),
                cell_of(&pot.log_rhos, l10r),
                cell_of(&pot.log_ts, l10t),
            )
        };
        let c0 = cells(z.ln_rho, z.ln_t);
        let is_edge = pts.iter().any(|&(lr, lt)| cells(lr, lt) != c0)
            || routes.iter().any(|&r| r != routes[0]);
        if is_edge {
            edge += 1;
        }
        for (c, (df, dn)) in [
            (f.dlnkap_dln_rho, g.dlnkap_dln_rho),
            (f.dlnkap_dln_t, g.dlnkap_dln_t),
        ]
        .into_iter()
        .enumerate()
        {
            let fd_f = (vf[2 * c] - vf[2 * c + 1]) / (2.0 * h);
            let fd_n = (vn[2 * c] - vn[2 * c + 1]) / (2.0 * h);
            let ef = (df - fd_f).abs() / fd_f.abs().max(1.0);
            let en = (dn - fd_n).abs() / fd_n.abs().max(1.0);
            let excess = en - ef - 1e-8;
            if excess > 0.0 {
                if is_edge {
                    fails_edge += 1;
                } else {
                    fails += 1;
                    worst_excess = worst_excess.max(excess);
                    if list.len() < 10 {
                        list.push((i, c, th.log_rho, th.log_t, ef, en));
                    }
                }
            }
        }
    }
    println!("{name}: FD check on {n} zones ({edge} with an edge or route change in the stencil): failures {fails} (worst excess {worst_excess:.2e}); at edges {fails_edge}");
    for l in list {
        println!("  zone {} partial {} logRho {:.4} logT {:.4}: frozen error {:.2e} new error {:.2e}", l.0, l.1, l.2, l.3, l.4, l.5);
    }
}
