#![allow(
    clippy::many_single_char_names,
    clippy::redundant_closure_for_method_calls
)]
//! Why zones leave the table route (#2225, probe).
use spyres_chem::composition::{get_composition_info_from_props, SpeciesProps};
use spyres_chem::NuclideCatalog;
use spyres_eos::{get_free_eos_alfa, get_skye_alfa, EosConfig, HelmTable};
use spyres_next_eos::table::CombinedTable;
use spyres_next_eos::zones::load;
use std::path::PathBuf;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (chem_id, zones) = load(&PathBuf::from(&a[1]), a[2].parse().unwrap());
    let props =
        SpeciesProps::from_catalog(NuclideCatalog::builtin_ref(), &chem_id)
            .unwrap();
    let cfg = EosConfig::default();
    let ht = HelmTable::builtin().unwrap();
    let t = CombinedTable::free_eos(
        cfg.free_eos.use_linear_interp_for_x,
        cfg.free_eos.tiny_fuzz,
    );
    let (mut skye, mut free, mut dec, mut ok) =
        (0, 0, std::collections::BTreeMap::new(), 0);
    for z in &zones {
        let lr = z.ln_rho / spyres_const::LN10;
        let lt = z.ln_t / spyres_const::LN10;
        let c = get_composition_info_from_props(&props, &z.x, true);
        if !((lt < 7.3 - 1e-6 && lr < 2.3 - 1e-6)
            || get_skye_alfa(ht, lr, lt, c.abar, c.zbar) == (1.0, 0.0, 0.0))
        {
            skye += 1;
            continue;
        }
        let fa = get_free_eos_alfa(&cfg.free_eos, lr, lt, c.xz);
        if fa.0 != 0.0 {
            free += 1;
            if free < 4 {
                println!(
                    "free alfa {fa:?} at logT {lt} logRho {lr} Z {}",
                    c.xz
                );
            }
            continue;
        }
        match t.eval(c.xh, c.xz, lr, lt) {
            Ok(_) => ok += 1,
            Err(e) => {
                *dec.entry(format!(
                    "{e:?} w={:?}",
                    t.weights(c.xh, c.xz).map(|w| w.as_slice().len())
                ))
                .or_insert(0) += 1;
            }
        }
    }
    let set = spyres_eos::EosDtTableSet::builtin();
    for (iz, ix) in [(2usize, 3usize), (2, 4), (3, 3)] {
        let tb = set
            .get_table(spyres_eos::EosDtTableKind::FreeEos, ix, iz)
            .unwrap();
        println!(
            "iz {iz} ix {ix}: dense {} len {:?} q {} {} {} {} t {} {} {} {}",
            tb.dense.is_some(),
            tb.dense.as_ref().map(|d| d.len()),
            tb.log_q_min,
            tb.log_q_max,
            tb.del_log_q,
            tb.num_log_qs,
            tb.log_t_min,
            tb.log_t_max,
            tb.del_log_t,
            tb.num_log_ts
        );
    }
    let z = &zones[0];
    let c = get_composition_info_from_props(&props, &z.x, true);
    let w = t.weights(c.xh, c.xz).unwrap();
    for &(iz, ix, wt) in w.as_slice() {
        let tb = set
            .get_table(spyres_eos::EosDtTableKind::FreeEos, ix, iz)
            .unwrap();
        println!(
            "w iz {iz} ix {ix} {wt}: q {} {} t {} {} {}",
            tb.log_q_min,
            tb.num_log_qs,
            tb.log_t_min,
            tb.del_log_t,
            tb.num_log_ts
        );
    }
    println!(
        "zone0 logT {} logQ {}",
        z.ln_t / spyres_const::LN10,
        z.ln_rho / spyres_const::LN10 - 2.0 * z.ln_t / spyres_const::LN10
            + 12.0
    );
    println!("zones {}: skye {skye}, free alfa {free}, table ok {ok}, declined {dec:?}", zones.len());
}
#[allow(dead_code)]
fn _unused() {}
