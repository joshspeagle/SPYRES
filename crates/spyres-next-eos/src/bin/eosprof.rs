#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names
)]
//! Profile of the frozen `eosDT` blend by component and blend region on
//! captured states (#2225, probe).
//!
//! Usage: `eosprof <capture_dir> <every> <passes>`
//! Run with RAYON_NUM_THREADS=1.
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_eos::{
    blend_eos_results, eos_dt_get_from_weights_with_tables,
    eos_dt_get_zones_with_logs, eval_eosdt_table_from_weights,
    get_free_eos_alfa, get_helm_alfa, get_helm_for_eosdt_into,
    get_ideal_for_eosdt_into, get_opal_scvh_alfa_and_partials, get_skye_alfa,
    get_skye_for_eosdt_into, CmsTableSet, EosConfig, EosDtTableKind,
    EosDtTableSet, EosEvalOutput, HelmTable, I_FRAC_FREE_EOS, I_FRAC_HELM,
    I_FRAC_IDEAL, I_FRAC_OPAL_SCVH, I_FRAC_SKYE, I_LN_E, I_LN_PGAS, I_LN_S,
};
use spyres_next_eos::zones::{load, Zone};
use spyres_next_num::{Exact, MathPolicy};

const COMP: [(&str, usize); 5] = [
    ("FreeEOS", I_FRAC_FREE_EOS),
    ("OPAL/SCVH", I_FRAC_OPAL_SCVH),
    ("HELM", I_FRAC_HELM),
    ("Skye", I_FRAC_SKYE),
    ("ideal", I_FRAC_IDEAL),
];

fn med(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Median over passes of the per-item time of `f` over `items` (us).
fn time<T>(
    items: &[T],
    passes: usize,
    mut f: impl FnMut(&T) -> f64,
) -> (f64, f64) {
    if items.is_empty() {
        return (0.0, 0.0);
    }
    let mut v = Vec::new();
    let mut sink = 0.0;
    for _ in 0..passes {
        let t0 = Instant::now();
        for it in items {
            sink += f(it);
        }
        v.push(t0.elapsed().as_secs_f64() * 1e6 / items.len() as f64);
    }
    std::hint::black_box(sink);
    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
    (med(&mut v), lo)
}

struct Prep<'a> {
    z: &'a Zone,
    x: f64,
    zz: f64,
    abar: f64,
    zbar: f64,
    region: String,
}

#[allow(clippy::too_many_lines)]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let every: usize = a[2].parse().unwrap();
    let passes: usize = a[3].parse().unwrap();
    let t0 = Instant::now();
    let ht = HelmTable::builtin().unwrap();
    let t_helm = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let dt_tables = EosDtTableSet::builtin();
    let t_dt = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let cms = CmsTableSet::builtin();
    let t_cms = t0.elapsed().as_secs_f64();
    let (chem_id, zones) = load(&PathBuf::from(&a[1]), every);
    let cfg = EosConfig::default();
    let cat = NuclideCatalog::builtin_ref();
    let mut z_int = Vec::new();
    let mut azion = Vec::new();
    let mut acmi = Vec::new();
    let mut abar_y = Vec::new();
    for &c in &chem_id {
        let n = cat.get_by_id(c).unwrap();
        z_int.push(n.z);
        azion.push(n.z as f64);
        acmi.push(n.w);
        abar_y.push(n.z_plus_n as f64);
    }
    println!("table first-use (s): HELM {t_helm:.3}, eosDT tables {t_dt:.3} (lazy per X/Z file?), CMS {t_cms:.3}");
    println!(
        "zones {} species {} log T {:.2}..{:.2} log rho {:.2}..{:.2}",
        zones.len(),
        chem_id.len(),
        zones.iter().map(|z| z.log_t).fold(f64::INFINITY, f64::min),
        zones
            .iter()
            .map(|z| z.log_t)
            .fold(f64::NEG_INFINITY, f64::max),
        zones
            .iter()
            .map(|z| z.log_rho)
            .fold(f64::INFINITY, f64::min),
        zones
            .iter()
            .map(|z| z.log_rho)
            .fold(f64::NEG_INFINITY, f64::max)
    );

    let eval = |p: &Prep| {
        eos_dt_get_from_weights_with_tables(
            ht,
            dt_tables,
            cms,
            p.x,
            p.zz,
            p.z.rho,
            p.z.log_rho,
            p.z.t,
            p.z.log_t,
            p.abar,
            p.zbar,
            &p.z.x,
            &z_int,
            &azion,
            &acmi,
            &abar_y,
            &cfg,
        )
        .unwrap()
    };
    // Composition and region of every zone; warm the lazily loaded tables.
    let mut prep: Vec<Prep> = zones
        .iter()
        .map(|z| {
            let c = get_composition_info(cat, &chem_id, &z.x, true).unwrap();
            Prep {
                z,
                x: c.xh,
                zz: c.xz,
                abar: c.abar,
                zbar: c.zbar,
                region: String::new(),
            }
        })
        .collect();
    let mut worst_aux: f64 = 0.0;
    for p in &mut prep {
        let o = eval(p);
        p.region = COMP
            .iter()
            .filter(|(_, i)| o.res[*i] > 0.0)
            .map(|(n, _)| *n)
            .collect::<Vec<_>>()
            .join("+");
        worst_aux = worst_aux.max(
            (o.res[spyres_eos::I_CHI_RHO] - p.z.aux[0]).abs()
                / p.z.aux[0].abs(),
        );
    }
    println!("check: max |chi_rho - captured| / chi_rho = {worst_aux:.1e}");

    // Whole evaluation, per zone, and the adapter's batch path.
    let (t_core, t_core_lo) = time(&prep, passes, |p| eval(p).res[0]);
    let comp_t = time(&prep, passes, |p| {
        get_composition_info(cat, &chem_id, &p.z.x, true)
            .unwrap()
            .abar
    });
    let n = zones.len();
    let mut v = Vec::new();
    for _ in 0..passes {
        let t0 = Instant::now();
        let rho: Vec<f64> =
            zones.iter().map(|z| Exact::exp(z.ln_rho)).collect();
        let lr: Vec<f64> = zones
            .iter()
            .map(|z| z.ln_rho / spyres_const::LN10)
            .collect();
        let t: Vec<f64> = zones.iter().map(|z| Exact::exp(z.ln_t)).collect();
        let lt: Vec<f64> =
            zones.iter().map(|z| z.ln_t / spyres_const::LN10).collect();
        let xa: Vec<f64> =
            zones.iter().flat_map(|z| z.x.iter().copied()).collect();
        let r = eos_dt_get_zones_with_logs(
            ht, &rho, &lr, &t, &lt, &chem_id, &xa, &cfg,
        )
        .unwrap();
        let mut s = 0.0;
        for (k, o) in r.iter().enumerate() {
            // The adapter's post-processing (total pressure, exp of logs).
            let tt = t[k];
            let prad = 7.5657e-15 * tt * tt * tt * tt / 3.0;
            let pgas = Exact::exp(o.res[I_LN_PGAS]);
            s += Exact::ln(pgas + prad)
                + Exact::exp(o.res[I_LN_E])
                + Exact::exp(o.res[I_LN_S]);
        }
        std::hint::black_box(s);
        v.push(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    let t_adapter = med(&mut v);
    println!("\nwhole: adapter batch path {t_adapter:.2} us/zone; per-zone blend call {t_core:.2} (min {t_core_lo:.2}); composition info alone {:.3}", comp_t.0);

    // Regions.
    let mut regions: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, p) in prep.iter().enumerate() {
        regions.entry(p.region.clone()).or_default().push(i);
    }
    println!("\nby blend region (components with nonzero fraction): zones, share, whole us/zone, components standalone us/zone");
    let mut buf = EosEvalOutput::zeros(chem_id.len());
    for (r, idx) in &regions {
        let ps: Vec<&Prep> = idx.iter().map(|&i| &prep[i]).collect();
        let whole = time(&ps, passes, |p| eval(p).res[0]).0;
        let mut parts = Vec::new();
        for (name, _) in COMP {
            if !r.split('+').any(|c| c == name) {
                continue;
            }
            let tc = match name {
                "HELM" => time(&ps, passes, |p| {
                    get_helm_for_eosdt_into(
                        ht,
                        p.zz,
                        p.abar,
                        p.zbar,
                        p.z.rho,
                        p.z.log_rho,
                        p.z.t,
                        p.z.log_t,
                        &p.z.x,
                        &z_int,
                        &abar_y,
                        &cfg.helm,
                        &mut buf,
                    )
                    .unwrap();
                    buf.res[0]
                }),
                "OPAL/SCVH" | "FreeEOS" => {
                    let kind = if name == "FreeEOS" {
                        EosDtTableKind::FreeEos
                    } else {
                        EosDtTableKind::OpalScvh
                    };
                    let (lin, tiny) = if name == "FreeEOS" {
                        (
                            cfg.free_eos.use_linear_interp_for_x,
                            cfg.free_eos.tiny_fuzz,
                        )
                    } else {
                        (
                            cfg.opal_scvh.use_linear_interp_for_x,
                            cfg.opal_scvh.tiny_fuzz,
                        )
                    };
                    time(&ps, passes, |p| {
                        eval_eosdt_table_from_weights(
                            dt_tables,
                            kind,
                            p.zz,
                            p.x,
                            p.z.log_rho,
                            p.z.log_t,
                            &z_int,
                            lin,
                            tiny,
                        )
                        .unwrap()
                        .res[0]
                    })
                }
                "Skye" => time(&ps, passes, |p| {
                    get_skye_for_eosdt_into(
                        &cfg.skye, ht, p.z.t, p.z.rho, p.abar, p.zbar, &p.z.x,
                        &z_int, &acmi, &abar_y, &mut buf,
                    )
                    .unwrap();
                    buf.res[0]
                }),
                _ => time(&ps, passes, |p| {
                    get_ideal_for_eosdt_into(
                        p.zz,
                        p.x,
                        p.abar,
                        p.zbar,
                        p.z.rho,
                        p.z.log_rho,
                        p.z.t,
                        p.z.log_t,
                        &p.z.x,
                        &acmi,
                        &abar_y,
                        &mut buf,
                    )
                    .unwrap();
                    buf.res[0]
                }),
            };
            parts.push(format!("{name} {:.2}", tc.0));
        }
        let a1 = time(&ps, passes, |p| {
            get_skye_alfa(ht, p.z.log_rho, p.z.log_t, p.abar, p.zbar).0
        })
        .0;
        let a2 = time(&ps, passes, |p| {
            get_free_eos_alfa(&cfg.free_eos, p.z.log_rho, p.z.log_t, p.zz).0
        })
        .0;
        let a3 = time(&ps, passes, |p| {
            get_opal_scvh_alfa_and_partials(
                &cfg.opal_scvh,
                p.z.log_t,
                p.z.log_rho,
                p.zz,
            )
            .unwrap()
            .0
        })
        .0;
        let a4 = time(&ps, passes, |p| {
            get_helm_alfa(ht, p.z.log_rho, p.z.log_t, cfg.helm_blend_width).0
        })
        .0;
        let alfa = (
            format!("skye {a1:.3} free {a2:.3} opal {a3:.3} helm {a4:.3}"),
            0.0,
        );
        println!(
            "  {r:28} {:6} {:5.1}%  whole {whole:6.2}  | {} | alfas {}",
            idx.len(),
            100.0 * idx.len() as f64 / n as f64,
            parts.join(", "),
            alfa.0
        );
    }
    // Cell residency between consecutive captured calls (same zone index).
    let cell = |z: &Zone| {
        (
            ((z.log_rho - 2.0 * z.log_t + 12.0 + 10.09) / 0.03).floor() as i64,
            ((z.log_t - 2.1) / 0.02).floor() as i64,
        )
    };
    let (mut same, mut tot, mut samex) = (0usize, 0usize, 0usize);
    let mut prev: Option<(u64, usize)> = None;
    let starts: Vec<usize> = (0..n)
        .filter(|&i| {
            i == 0 || zones[i].model != zones[i - 1].model || zones[i].k == 0
        })
        .collect();
    for w in starts.windows(3) {
        let (a, b, c) = (w[0], w[1], w[2]);
        let _ = prev.replace((zones[a].model, a));
        if b - a != c - b {
            continue;
        }
        for k in 0..(b - a) {
            tot += 1;
            if cell(&zones[a + k]) == cell(&zones[b + k]) {
                same += 1;
            }
            if zones[a + k].x == zones[b + k].x {
                samex += 1;
            }
        }
    }
    println!("FreeEOS cell residency between consecutive captured calls (same zone count): {:.1}% of {tot}; identical composition {:.1}%", 100.0 * same as f64 / tot.max(1) as f64, 100.0 * samex as f64 / tot.max(1) as f64);
    let o1 = eval(&prep[0]);
    let o2 = eval(&prep[prep.len() - 1]);
    let bl = time(&prep[..prep.len().min(2000)], passes, |_| {
        blend_eos_results(0.3, 0.1, 0.2, false, &o1, &o2).res[0]
    });
    let zeros = time(&prep[..prep.len().min(2000)], passes, |_| {
        EosEvalOutput::zeros(chem_id.len()).res[0]
    });
    println!("\none blend of two outputs {:.3} us; one EosEvalOutput::zeros allocation {:.3} us", bl.0, zeros.0);
}
