// SPDX-License-Identifier: GPL-3.0-or-later
//! `get_Psurf` (`ps_*`) and `rsp_lina::SORT` (`so_*`) oracle replay.

use spyres_chem::NuclideCatalog;
use spyres_star::rsp::config::RspConfig;
use spyres_star::rsp::eos_kap::RspChemCache;
use spyres_star::rsp::hyd::get_psurf;
use spyres_star::rsp::lina::sort_lina;
use spyres_star::{StarControls, StarJobControls, StarModel};

use super::{fi, fk, Oracle};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_rsp_r2_oracles/",
    "mesa_26_4_1_star_rsp_r2_oracles.tsv"
));

fn check_0ulp(o: &mut Oracle, case: &str, field: &str, got: f64) {
    o.check_bits(case, field, got.to_bits());
}

fn run_psurf(o: &mut Oracle, c: &str) {
    let fixed = o.input_int(c, "RSP_fixed_Psurf") != 0;
    let prad = o.input_int(c, "RSP_use_Prad_for_Psurf") != 0;
    let psurf_ctrl = o.input(c, "RSP_Psurf");
    let t1 = o.input(c, &fk("T", 1));
    let psurf_atm = o.input(c, "Psurf_from_atm");

    let cat = NuclideCatalog::builtin_ref();
    let h1 = cat.get_nuclide_index("h1").expect("h1");
    let he4 = cat.get_nuclide_index("he4").expect("he4");
    let job = StarJobControls::default();
    let ctrl = StarControls {
        rsp_flag: true,
        rsp: RspConfig {
            nz: 1,
            fixed_psurf: fixed,
            use_atm_grey_with_kap_for_psurf: false,
            use_prad_for_psurf: prad,
            psurf: psurf_ctrl,
            ..RspConfig::default()
        },
        ..StarControls::default()
    };
    let mut model = StarModel::new(1, vec![h1, he4], job.clone(), ctrl.clone());
    model.t[0] = t1;
    model.aux.rsp.psurf_from_atm = psurf_atm;
    let chem =
        RspChemCache::from_controls(&model.chem_id, &job, &ctrl).expect("chem");

    let p_surf = get_psurf(&model, &chem).expect("get_psurf");
    o.check_int(c, "ierr", 0);
    check_0ulp(o, c, "P_surf", p_surf);
}

fn run_sort(o: &mut Oracle, c: &str) {
    let n = usize::try_from(o.input_int(c, "n")).expect("n");
    let mut ra = Vec::with_capacity(n);
    let mut rb = Vec::with_capacity(n);
    for j in 1..=n {
        ra.push(o.input(c, &fi("RA", j)));
        rb.push(o.input(c, &fi("RB", j)));
    }
    let isort = sort_lina(&mut ra, &mut rb);
    for j in 1..=n {
        o.check(c, &fi("RA", j), ra[j - 1]);
        o.check(c, &fi("RB", j), rb[j - 1]);
        o.check_int(c, &fi("ISORT", j), i64::try_from(isort[j - 1]).unwrap());
    }
}

/// Replays every `ps_*` and `so_*` case.
pub(crate) fn run(o: &mut Oracle) {
    for c in o.case_ids("ps_") {
        run_psurf(o, &c);
    }
    for c in o.case_ids("so_") {
        run_sort(o, &c);
    }
}

#[test]
fn misc_r2_rows_match_mesa_26_4_1_at_zero_ulp() {
    let mut o = Oracle::load_from(ORACLE_TSV);
    run(&mut o);
    o.finish_slice();
}
