// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` 0-ULP hex oracle replay tests for [`calc_prad`],
//! [`calc_hp_face`], and [`calc_lc`] (`star/private/rsp_step.f90` `#1177`).

#![allow(clippy::too_many_lines)]

use spyres_chem::NuclideCatalog;
use spyres_star::rsp::config::RspConfig;
use spyres_star::rsp::def::RspDerivedConsts;
use spyres_star::rsp::hyd_flux::calc_lc;
use spyres_star::rsp::hyd_vars::{calc_hp_face, calc_prad};
use spyres_star::rsp::hyd_work::RspHydWork;
use spyres_star::{StarControls, StarJobControls, StarModel};

const STAR_1177_ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_1177_oracles/mesa_26_4_1_star_1177.hex"
));

fn from_hex(tok: &str) -> f64 {
    let bits = u64::from_str_radix(tok.trim(), 16)
        .unwrap_or_else(|e| panic!("invalid hex '{tok}': {e}"));
    f64::from_bits(bits)
}

#[derive(Default)]
struct HpZoneRow {
    i: usize,
    k1: usize,
    r: f64,
    m: f64,
    cgrav: f64,
    vol: f64,
    pgas: f64,
    erad: f64,
    f_edd: f64,
    dvol_dr_00: f64,
    dvol_dr_in: f64,
    d_pg_dvol: f64,
    d_pg_dt: f64,
    d_pg_dr_00: f64,
    d_pg_dr_in: f64,
    prad: f64,
    d_pr_dvol: f64,
    d_pr_der: f64,
    d_pr_dr_00: f64,
    d_pr_dr_in: f64,
    hp_face: f64,
    dhp_dvol_00: f64,
    dhp_dvol_out: f64,
    dhp_dr_in: f64,
    dhp_dr_00: f64,
    dhp_dr_out: f64,
    dhp_dt_00: f64,
    dhp_dt_out: f64,
    dhp_der_00: f64,
    dhp_der_out: f64,
}

struct HpCase {
    name: String,
    nzn: usize,
    rows: Vec<HpZoneRow>,
}

struct LcZoneRow {
    i: usize,
    k1: usize,
    r: f64,
    vol: f64,
    t: f64,
    w: f64,
    pii: f64,
    dvol_dr_00: f64,
    dvol_dr_in: f64,
    dpii_dr_in: f64,
    dpii_dr_00: f64,
    dpii_dr_out: f64,
    dpii_dvol_00: f64,
    dpii_dvol_out: f64,
    dpii_dt_00: f64,
    dpii_dt_out: f64,
    dpii_der_00: f64,
    dpii_der_out: f64,
}

struct LcOutRow {
    i: usize,
    lc_00: f64,
    lc_arr_out: f64,
    dlc_dr_in: f64,
    dlc_dr_00: f64,
    dlc_dr_out: f64,
    dlc_dvol_00: f64,
    dlc_dvol_out: f64,
    dlc_dt_00: f64,
    dlc_dt_out: f64,
    dlc_der_00: f64,
    dlc_der_out: f64,
    dlc_dw_00: f64,
    dlc_dw_out: f64,
}

struct LcCase {
    name: String,
    nzn: usize,
    ibotom: usize,
    alfa: f64,
    alfac: f64,
    alfas: f64,
    efl0: f64,
    zones: Vec<LcZoneRow>,
    outs: Vec<LcOutRow>,
}

fn parse_hp_cases() -> Vec<HpCase> {
    let mut cases: Vec<HpCase> = Vec::new();
    for raw in STAR_1177_ORACLE.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        match cols[0] {
            "HP_HDR" => {
                cases.push(HpCase {
                    name: cols[1].to_string(),
                    nzn: cols[2].parse().expect("nzn"),
                    rows: Vec::new(),
                });
            }
            "HP_IN" => {
                let c = cases
                    .iter_mut()
                    .find(|c| c.name == cols[1])
                    .expect("HP_HDR");
                c.rows.push(HpZoneRow {
                    i: cols[2].parse().expect("i"),
                    k1: cols[3].parse().expect("k"),
                    r: from_hex(cols[4]),
                    m: from_hex(cols[5]),
                    cgrav: from_hex(cols[6]),
                    vol: from_hex(cols[7]),
                    pgas: from_hex(cols[8]),
                    erad: from_hex(cols[9]),
                    f_edd: from_hex(cols[10]),
                    dvol_dr_00: from_hex(cols[11]),
                    dvol_dr_in: from_hex(cols[12]),
                    d_pg_dvol: from_hex(cols[13]),
                    d_pg_dt: from_hex(cols[14]),
                    d_pg_dr_00: from_hex(cols[15]),
                    d_pg_dr_in: from_hex(cols[16]),
                    prad: from_hex(cols[17]),
                    d_pr_dvol: from_hex(cols[18]),
                    d_pr_der: from_hex(cols[19]),
                    d_pr_dr_00: from_hex(cols[20]),
                    ..HpZoneRow::default()
                });
            }
            "HP_OUT" => {
                let c = cases
                    .iter_mut()
                    .find(|c| c.name == cols[1])
                    .expect("HP_HDR");
                let i: usize = cols[2].parse().expect("i");
                let r = c
                    .rows
                    .iter_mut()
                    .find(|row| row.i == i)
                    .expect("HP_IN before HP_OUT");
                r.d_pr_dr_in = from_hex(cols[4]);
                r.hp_face = from_hex(cols[5]);
                r.dhp_dvol_00 = from_hex(cols[6]);
                r.dhp_dvol_out = from_hex(cols[7]);
                r.dhp_dr_in = from_hex(cols[8]);
                r.dhp_dr_00 = from_hex(cols[9]);
                r.dhp_dr_out = from_hex(cols[10]);
                r.dhp_dt_00 = from_hex(cols[11]);
                r.dhp_dt_out = from_hex(cols[12]);
                r.dhp_der_00 = from_hex(cols[13]);
                r.dhp_der_out = from_hex(cols[14]);
            }
            _ => {}
        }
    }
    cases
}

fn parse_lc_cases() -> Vec<LcCase> {
    let mut cases: Vec<LcCase> = Vec::new();
    for raw in STAR_1177_ORACLE.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        match cols[0] {
            "LC_HDR" => {
                cases.push(LcCase {
                    name: cols[1].to_string(),
                    nzn: cols[2].parse().expect("nzn"),
                    ibotom: cols[3].parse().expect("ibotom"),
                    alfa: from_hex(cols[4]),
                    alfac: from_hex(cols[5]),
                    alfas: from_hex(cols[6]),
                    efl0: from_hex(cols[7]),
                    zones: Vec::new(),
                    outs: Vec::new(),
                });
            }
            "LC_ZONE" => {
                let c = cases
                    .iter_mut()
                    .find(|c| c.name == cols[1])
                    .expect("LC_HDR");
                c.zones.push(LcZoneRow {
                    i: cols[2].parse().expect("i"),
                    k1: cols[3].parse().expect("k"),
                    r: from_hex(cols[4]),
                    vol: from_hex(cols[5]),
                    t: from_hex(cols[6]),
                    w: from_hex(cols[7]),
                    pii: from_hex(cols[8]),
                    dvol_dr_00: from_hex(cols[9]),
                    dvol_dr_in: from_hex(cols[10]),
                    dpii_dr_in: from_hex(cols[11]),
                    dpii_dr_00: from_hex(cols[12]),
                    dpii_dr_out: from_hex(cols[13]),
                    dpii_dvol_00: from_hex(cols[14]),
                    dpii_dvol_out: from_hex(cols[15]),
                    dpii_dt_00: from_hex(cols[16]),
                    dpii_dt_out: from_hex(cols[17]),
                    dpii_der_00: from_hex(cols[18]),
                    dpii_der_out: 0.0,
                });
            }
            "LC_ZONE2" => {
                let c = cases
                    .iter_mut()
                    .find(|c| c.name == cols[1])
                    .expect("LC_HDR");
                let i: usize = cols[2].parse().expect("i");
                let z = c
                    .zones
                    .iter_mut()
                    .find(|z| z.i == i)
                    .expect("LC_ZONE before LC_ZONE2");
                z.dpii_der_out = from_hex(cols[4]);
            }
            "LC_OUT" => {
                let c = cases
                    .iter_mut()
                    .find(|c| c.name == cols[1])
                    .expect("LC_HDR");
                c.outs.push(LcOutRow {
                    i: cols[2].parse().expect("i"),
                    lc_00: from_hex(cols[3]),
                    lc_arr_out: from_hex(cols[4]),
                    dlc_dr_in: from_hex(cols[5]),
                    dlc_dr_00: from_hex(cols[6]),
                    dlc_dr_out: from_hex(cols[7]),
                    dlc_dvol_00: from_hex(cols[8]),
                    dlc_dvol_out: from_hex(cols[9]),
                    dlc_dt_00: from_hex(cols[10]),
                    dlc_dt_out: from_hex(cols[11]),
                    dlc_der_00: from_hex(cols[12]),
                    dlc_der_out: from_hex(cols[13]),
                    dlc_dw_00: from_hex(cols[14]),
                    dlc_dw_out: from_hex(cols[15]),
                });
            }
            _ => {}
        }
    }
    cases
}

fn new_test_rsp_model(nz: usize, rsp_cfg: RspConfig) -> StarModel {
    let cat = NuclideCatalog::builtin_ref();
    let h1 = cat.get_nuclide_index("h1").expect("h1");
    let he4 = cat.get_nuclide_index("he4").expect("he4");
    let ctrl = StarControls {
        rsp_flag: true,
        rsp: rsp_cfg,
        ..StarControls::default()
    };
    StarModel::new(nz, vec![h1, he4], StarJobControls::default(), ctrl)
}

#[test]
fn test_calc_hp_face_matches_mesa_26_4_1_hex_oracle_at_zero_ulp() {
    let cases = parse_hp_cases();
    assert_eq!(cases.len(), 2);

    for case in &cases {
        let cfg = RspConfig {
            nz: case.nzn,
            nz_div_ibotom: 3.0,
            ..RspConfig::default()
        };
        let mut model = new_test_rsp_model(case.nzn, cfg);
        let mut wk = RspHydWork::from_model(&model);

        for row in &case.rows {
            let k0 = row.k1 - 1;
            model.r[k0] = row.r;
            model.m[k0] = row.m;
            model.cgrav[k0] = row.cgrav;
            model.aux.rsp.vol_rsp[k0] = row.vol;
            model.pgas[k0] = row.pgas;
            model.aux.rsp.erad_rsp[k0] = row.erad;
            model.aux.rsp.f_edd_rsp[k0] = row.f_edd;
            wk.dvol_dr_00[row.i] = row.dvol_dr_00;
            wk.dvol_dr_in[row.i] = row.dvol_dr_in;
            wk.d_pg_dvol[row.i] = row.d_pg_dvol;
            wk.d_pg_dt[row.i] = row.d_pg_dt;
            wk.d_pg_dr_00[row.i] = row.d_pg_dr_00;
            wk.d_pg_dr_in[row.i] = row.d_pg_dr_in;
        }

        for i in 1..=case.nzn {
            calc_prad(&mut model, &mut wk, i);
        }
        for i in 1..=case.nzn {
            calc_hp_face(&mut model, &mut wk, i);
        }

        for row in &case.rows {
            let i = row.i;
            let k0 = row.k1 - 1;
            assert_eq!(model.prad[k0].to_bits(), row.prad.to_bits());
            assert_eq!(wk.d_pr_dvol[i].to_bits(), row.d_pr_dvol.to_bits());
            assert_eq!(wk.d_pr_der[i].to_bits(), row.d_pr_der.to_bits());
            assert_eq!(wk.d_pr_dr_00[i].to_bits(), row.d_pr_dr_00.to_bits());
            assert_eq!(wk.d_pr_dr_in[i].to_bits(), row.d_pr_dr_in.to_bits());
            assert_eq!(
                model.aux.rsp.hp_face[k0].to_bits(),
                row.hp_face.to_bits(),
                "{} hp_face[{k0}]",
                case.name
            );
            assert_eq!(
                wk.dhp_dvol_00[i].to_bits(),
                row.dhp_dvol_00.to_bits(),
                "{} dhp_dvol_00[{i}]",
                case.name
            );
            assert_eq!(
                wk.dhp_dvol_out[i].to_bits(),
                row.dhp_dvol_out.to_bits(),
                "{} dhp_dvol_out[{i}]",
                case.name
            );
            assert_eq!(wk.dhp_dr_in[i].to_bits(), row.dhp_dr_in.to_bits());
            assert_eq!(wk.dhp_dr_00[i].to_bits(), row.dhp_dr_00.to_bits());
            assert_eq!(wk.dhp_dr_out[i].to_bits(), row.dhp_dr_out.to_bits());
            assert_eq!(wk.dhp_dt_00[i].to_bits(), row.dhp_dt_00.to_bits());
            assert_eq!(wk.dhp_dt_out[i].to_bits(), row.dhp_dt_out.to_bits());
            assert_eq!(wk.dhp_der_00[i].to_bits(), row.dhp_der_00.to_bits());
            assert_eq!(wk.dhp_der_out[i].to_bits(), row.dhp_der_out.to_bits());
        }
    }
}

#[test]
fn test_calc_lc_matches_mesa_26_4_1_hex_oracle_at_zero_ulp() {
    let cases = parse_lc_cases();
    assert_eq!(cases.len(), 3);

    for case in &cases {
        #[allow(clippy::cast_precision_loss)]
        let nz_div_ibotom = (case.nzn as f64) / (case.ibotom as f64);
        let cfg = RspConfig {
            nz: case.nzn,
            alfa: case.alfa,
            alfac: case.alfac,
            alfas: case.alfas,
            efl0: case.efl0,
            nz_div_ibotom,
            ..RspConfig::default()
        };
        let mut model = new_test_rsp_model(case.nzn, cfg);
        let dc = RspDerivedConsts::from_config(&model.controls.rsp, case.nzn);
        assert_eq!(dc.ibotom, case.ibotom, "case {} ibotom", case.name);
        let mut wk = RspHydWork::from_model(&model);

        for z in &case.zones {
            let k0 = z.k1 - 1;
            model.r[k0] = z.r;
            model.aux.rsp.vol_rsp[k0] = z.vol;
            model.t[k0] = z.t;
            wk.w[k0] = z.w;
            model.aux.rsp.pii_rsp[k0] = z.pii;
            model.aux.rsp.lc_rsp[k0] = -99.0;
            wk.dvol_dr_00[z.i] = z.dvol_dr_00;
            wk.dvol_dr_in[z.i] = z.dvol_dr_in;
            wk.dpii_dr_in[z.i] = z.dpii_dr_in;
            wk.dpii_dr_00[z.i] = z.dpii_dr_00;
            wk.dpii_dr_out[z.i] = z.dpii_dr_out;
            wk.dpii_dvol_00[z.i] = z.dpii_dvol_00;
            wk.dpii_dvol_out[z.i] = z.dpii_dvol_out;
            wk.dpii_dt_00[z.i] = z.dpii_dt_00;
            wk.dpii_dt_out[z.i] = z.dpii_dt_out;
            wk.dpii_der_00[z.i] = z.dpii_der_00;
            wk.dpii_der_out[z.i] = z.dpii_der_out;
        }

        for row in &case.outs {
            let out = calc_lc(&mut model, &dc, &wk, row.i);
            assert_eq!(
                out.lc_00.to_bits(),
                row.lc_00.to_bits(),
                "{} lc_00[{}]",
                case.name,
                row.i
            );
            if row.i > 0 {
                let k0 = case.nzn - row.i;
                assert_eq!(
                    model.aux.rsp.lc_rsp[k0].to_bits(),
                    row.lc_arr_out.to_bits(),
                    "{} lc_rsp[{k0}]",
                    case.name
                );
            }
            assert_eq!(
                out.dlc_dr_in.to_bits(),
                row.dlc_dr_in.to_bits(),
                "{} dlc_dr_in[{}]",
                case.name,
                row.i
            );
            assert_eq!(
                out.dlc_dr_00.to_bits(),
                row.dlc_dr_00.to_bits(),
                "{} dlc_dr_00[{}]",
                case.name,
                row.i
            );
            assert_eq!(
                out.dlc_dr_out.to_bits(),
                row.dlc_dr_out.to_bits(),
                "{} dlc_dr_out[{}]",
                case.name,
                row.i
            );
            assert_eq!(
                out.dlc_dvol_00.to_bits(),
                row.dlc_dvol_00.to_bits(),
                "{} dlc_dvol_00[{}]",
                case.name,
                row.i
            );
            assert_eq!(
                out.dlc_dvol_out.to_bits(),
                row.dlc_dvol_out.to_bits(),
                "{} dlc_dvol_out[{}]",
                case.name,
                row.i
            );
            assert_eq!(
                out.dlc_dt_00.to_bits(),
                row.dlc_dt_00.to_bits(),
                "{} dlc_dt_00[{}]",
                case.name,
                row.i
            );
            assert_eq!(
                out.dlc_dt_out.to_bits(),
                row.dlc_dt_out.to_bits(),
                "{} dlc_dt_out[{}]",
                case.name,
                row.i
            );
            assert_eq!(
                out.dlc_der_00.to_bits(),
                row.dlc_der_00.to_bits(),
                "{} dlc_der_00[{}]",
                case.name,
                row.i
            );
            assert_eq!(
                out.dlc_der_out.to_bits(),
                row.dlc_der_out.to_bits(),
                "{} dlc_der_out[{}]",
                case.name,
                row.i
            );
            assert_eq!(
                out.dlc_dw_00.to_bits(),
                row.dlc_dw_00.to_bits(),
                "{} dlc_dw_00[{}]",
                case.name,
                row.i
            );
            assert_eq!(
                out.dlc_dw_out.to_bits(),
                row.dlc_dw_out.to_bits(),
                "{} dlc_dw_out[{}]",
                case.name,
                row.i
            );
        }
    }
}
