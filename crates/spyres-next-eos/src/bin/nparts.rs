#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::type_complexity
)]
//! Cost of the new provider's parts on table-route zones (#2225, probe).
use spyres_chem::composition::{get_composition_info_from_props, SpeciesProps};
use spyres_chem::NuclideCatalog;
use spyres_eos::EosConfig;
use spyres_next_eos::table::CombinedTable;
use spyres_next_eos::zones::load;
use spyres_next_eos::FastEos;
use spyres_next_num::{Exact, MathPolicy};
use std::path::PathBuf;
use std::time::Instant;
fn time(n: usize, mut f: impl FnMut(usize) -> f64) -> f64 {
    let mut v = Vec::new();
    let mut s = 0.0;
    for _ in 0..9 {
        let t0 = Instant::now();
        for i in 0..n {
            s += f(i);
        }
        v.push(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    std::hint::black_box(s);
    v.sort_by(f64::total_cmp);
    v[4]
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (chem_id, zones) = load(&PathBuf::from(&a[1]), a[2].parse().unwrap());
    let props =
        SpeciesProps::from_catalog(NuclideCatalog::builtin_ref(), &chem_id)
            .unwrap();
    let cfg = EosConfig::default();
    let t = CombinedTable::free_eos(
        cfg.free_eos.use_linear_interp_for_x,
        cfg.free_eos.tiny_fuzz,
    );
    let eos = FastEos::new(chem_id.clone()).unwrap();
    let n = zones.len();
    let lr: Vec<f64> = zones
        .iter()
        .map(|z| z.ln_rho / spyres_const::LN10)
        .collect();
    let lt: Vec<f64> =
        zones.iter().map(|z| z.ln_t / spyres_const::LN10).collect();
    let comps: Vec<_> = zones
        .iter()
        .map(|z| get_composition_info_from_props(&props, &z.x, true))
        .collect();
    let whole = time(n, |i| {
        eos.eval_zone(zones[i].ln_rho, zones[i].ln_t, &zones[i].x, i)
            .unwrap()
            .res[0]
    });
    let comp = time(n, |i| {
        get_composition_info_from_props(&props, &zones[i].x, true).xh
    });
    let w = time(n, |i| {
        t.weights(comps[i].xh, comps[i].xz).unwrap().as_slice()[0].2
    });
    let ws: Vec<_> = comps
        .iter()
        .map(|c| t.weights(c.xh, c.xz).unwrap())
        .collect();
    let tab =
        time(n, |i| t.eval_weighted(&ws[i], lr[i], lt[i]).unwrap().val[0]);
    let hot = time(n, |i| {
        t.eval_weighted(&ws[i % 4], lr[i % 4], lt[i % 4])
            .unwrap()
            .val[0]
    });
    println!("table, same 4 zones repeated (cache-hot) {hot:.3}");
    let nw: f64 =
        ws.iter().map(|w| w.as_slice().len() as f64).sum::<f64>() / n as f64;
    println!("tables per zone {nw:.2}");
    let te = time(n, |i| {
        t.eval(comps[i].xh, comps[i].xz, lr[i], lt[i]).unwrap().val[0]
    });
    let ce = time(n, |i| {
        let c = get_composition_info_from_props(&props, &zones[i].x, true);
        t.eval(c.xh, c.xz, lr[i], lt[i]).unwrap().val[0]
    });
    println!(
        "table.eval with weights {te:.3}; composition + table.eval {ce:.3}"
    );
    let fa = time(n, |i| {
        spyres_eos::get_free_eos_alfa(&cfg.free_eos, lr[i], lt[i], comps[i].xz)
            .0
    });
    let ex = time(n, |i| {
        Exact::exp(lr[i])
            + Exact::exp(lt[i])
            + Exact::exp(lr[i] + 1.0)
            + Exact::ln(lt[i])
    });
    println!("us/zone: eval_zone {whole:.3}; composition {comp:.3}; weights {w:.3}; table given weights {tab:.3}; FreeEOS alfa {fa:.3}; 3 exp + 1 ln (output) {ex:.3}");
}
