// SPDX-License-Identifier: GPL-3.0-or-later
//! `star/private/pulse*.f90` (`GYRE`, `GSM`, `FGONG`, `OSC`, `CAFEIN`, `SAIO`,
//! `GR1D`, `write_pulse_data`, `export_pulse_data`) 0-ULP oracle replay.

use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_kap::{KapCoOption, KapConfig, KapLowTOption, KapOption};
use spyres_star::controls::error_layout::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation,
};
use spyres_star::pulse::cafein::{get_cafein_data, write_cafein_data};
use spyres_star::pulse::fgong::{get_fgong_data, PulseDataInput};
use spyres_star::pulse::gr1d::get_gr1d_data_strict;
use spyres_star::pulse::gsm::{encode_gsm_hdf5, write_gsm_data};
use spyres_star::pulse::gyre_data::star_get_pulse_data_gyre;
use spyres_star::pulse::osc::get_osc_data;
use spyres_star::pulse::pulse::{
    default_fgong_header, export_pulse_data, get_pulse_data, write_pulse_data,
    PulseDataset, PulseSerialized, MESA_VERSION_NUMBER,
};
use spyres_star::pulse::saio::{get_saio_data_strict, write_saio_data};
use spyres_star::pulse::write::{
    write_fgong_data, write_gyre_data, write_osc_data,
};
use spyres_star::{get_or_load_net, StarControls, StarJobControls, StarModel};

use super::{fk, Oracle};

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_rsp_r2_oracles/",
    "mesa_26_4_1_star_rsp_r2_oracles.tsv"
));

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn next_temp_suffix() -> String {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{}_{seq}", std::process::id())
}

fn check_0ulp(o: &mut Oracle, case: &str, field: &str, got: f64) {
    o.check_bits(case, field, got.to_bits());
}

fn p_fij(name: &str, i: usize, j: usize) -> String {
    format!("{name}({i},{j})")
}

#[allow(clippy::too_many_lines)]
fn build_pulse_model(o: &mut Oracle) -> StarModel {
    let cid = "pulse_state";
    let nz = usize::try_from(o.input_int(cid, "nz")).expect("nz");
    let net = get_or_load_net("o18_and_ne22.net", None).expect("o18_and_ne22");
    let sp = net.chem_id.len();
    let job = StarJobControls {
        initial_zfracs: 6,
        ..StarJobControls::default()
    };
    let ctrl = StarControls {
        rotation_flag: false,
        v_flag: true,
        rsp_flag: false,
        rsp2_flag: false,
        calculate_brunt_n2: true,
        interpolate_rho_for_pulse_data: false,
        add_double_points_to_pulse_data: false,
        max_number_of_double_points: 0,
        threshold_grad_mu_for_double_point: 0.1,
        gyre_data_schema: 101,
        fgong_ivers: 300,
        fgong_zero_a_inside_r: 0.0,
        format_for_osc_data: String::from("(1P5E16.9,X)"),
        tau_factor: o.input(cid, "tau_factor"),
        pextra_factor: 1.0,
        atm_option: AtmOption::TTau,
        atm_t_tau_relation: AtmTTauRelation::Eddington,
        atm_t_tau_opacity: AtmTTauOpacity::Fixed,
        atm_t_tau_errtol: 1.0e-8,
        atm_t_tau_max_iters: 100,
        atm_t_tau_max_steps: 1000,
        // The oracle sets `s% atm_build_dlogtau = 0.01`, a default-real
        // literal, and emits the value it used.
        atm_build_dlogtau: o.input(cid, "atm_build_dlogtau"),
        initial_y: o.input(cid, "initial_y"),
        initial_z: o.input(cid, "initial_z"),
        mixing_length_alpha: o.input(cid, "mixing_length_alpha"),
        ..StarControls::default()
    };

    let mut model = StarModel::new(nz, net.chem_id.clone(), job, ctrl);
    model.restore_controls_snapshot("stage_1", "test_setup", None, None, None, Some(KapConfig {
        kap_option: KapOption::A09,
        kap_co_option: KapCoOption::A09Co,
        kap_low_t_option: KapLowTOption::LowTFa05A09p,
        zbase: 0.007,
        ..KapConfig::default()
    }));
    model.mstar = o.input(cid, "mstar");
    model.xmstar = o.input(cid, "xmstar");
    model.m_center = o.input(cid, "M_center");
    model.r_center = o.input(cid, "r_center");
    model.l_center = o.input(cid, "L_center");
    model.star_age = o.input(cid, "star_age");
    model.teff = o.input(cid, "Teff");
    model.tau_base = o.input(cid, "tau_base");
    let _phot_r_oracle = o.input(cid, "photosphere_r");

    for k1 in 1..=nz {
        let k0 = k1 - 1;
        model.r[k0] = o.input(cid, &fk("r", k1));
        model.ln_r[k0] = spyres_math::log(model.r[k0]);
        model.m[k0] = o.input(cid, &fk("m", k1));
        model.m_grav[k0] = model.m[k0];
        model.dm[k0] = o.input(cid, &fk("dm", k1));
        model.dq[k0] = o.input(cid, &fk("dq", k1));
        model.rmid[k0] = o.input(cid, &fk("rmid", k1));
        model.lum[k0] = o.input(cid, &fk("L", k1));
        model.peos[k0] = o.input(cid, &fk("Peos", k1));
        model.ln_peos[k0] = spyres_math::log(model.peos[k0]);
        model.pgas[k0] = o.input(cid, &fk("Pgas", k1));
        model.rho[k0] = o.input(cid, &fk("rho", k1));
        model.lnd[k0] = spyres_math::log(model.rho[k0]);
        model.t[k0] = o.input(cid, &fk("T", k1));
        model.ln_t[k0] = spyres_math::log(model.t[k0]);
        model.mu[k0] = o.input(cid, &fk("mu", k1));
        model.abar[k0] = o.input(cid, &fk("abar", k1));
        model.zbar[k0] = o.input(cid, &fk("zbar", k1));
        model.ye[k0] = o.input(cid, &fk("ye", k1));
        model.brunt_n2[k0] = o.input(cid, &fk("brunt_N2", k1));
        model.grav[k0] = o.input(cid, &fk("grav", k1));
        model.cgrav[k0] = o.input(cid, &fk("cgrav", k1));
        model.gamma1[k0] = o.input(cid, &fk("gamma1", k1));
        model.grada[k0] = o.input(cid, &fk("grada", k1));
        model.gradt[k0] = o.input(cid, &fk("gradT", k1));
        model.gradr[k0] = o.input(cid, &fk("gradr", k1));
        model.chi_t[k0] = o.input(cid, &fk("chiT", k1));
        model.chi_rho[k0] = o.input(cid, &fk("chiRho", k1));
        model.cp[k0] = o.input(cid, &fk("cp", k1));
        model.cv[k0] = o.input(cid, &fk("Cv", k1));
        model.csound[k0] = o.input(cid, &fk("csound", k1));
        model.scale_height[k0] = o.input(cid, &fk("scale_height", k1));
        model.opacity[k0] = o.input(cid, &fk("opacity", k1));
        model.d_opacity_dlnt[k0] = o.input(cid, &fk("d_opacity_dlnT", k1));
        model.d_opacity_dlnd[k0] = o.input(cid, &fk("d_opacity_dlnd", k1));
        model.eps_nuc[k0] = o.input(cid, &fk("eps_nuc", k1));
        model.d_epsnuc_dlnt[k0] = o.input(cid, &fk("d_epsnuc_dlnT", k1));
        model.d_epsnuc_dlnd[k0] = o.input(cid, &fk("d_epsnuc_dlnd", k1));
        model.eps_grav_ad[k0].val = o.input(cid, &fk("eps_grav", k1));
        model.v[k0] = o.input(cid, &fk("v", k1));
        model.ln_s[k0] = o.input(cid, &fk("lnS", k1));
        model.lnfree_e[k0] = o.input(cid, &fk("lnfree_e", k1));
        model.tau[k0] = o.input(cid, &fk("tau", k1));
        let _ = (
            o.input(cid, &fk("X", k1)),
            o.input(cid, &fk("Y", k1)),
            o.input(cid, &fk("Z", k1)),
        );
        for i in 1..=sp {
            model.xa[k0 * sp + (i - 1)] = o.input(cid, &p_fij("xa", i, k1));
        }
    }
    model.pack_xh();
    spyres_star::io::report::set_phot_info(&mut model);
    model
}

#[allow(clippy::too_many_lines)]
fn check_pulse_case(
    o: &mut Oracle,
    cid: &str,
    model: &StarModel,
    fmt: &str,
    add_center: bool,
    keep_surf: bool,
    add_atm: bool,
) {
    let ds = get_pulse_data(model, fmt, add_center, keep_surf, add_atm)
        .unwrap_or_else(|e| panic!("get_pulse_data {cid}: {e}"));
    let serialized = if fmt == "gr1d" {
        None
    } else {
        Some(
            write_pulse_data(model, fmt, &ds)
                .unwrap_or_else(|e| panic!("write_pulse_data {cid}: {e}")),
        )
    };

    let (g, p): (Vec<f64>, Vec<Vec<f64>>) = match &ds {
        PulseDataset::Gyre { global, point }
        | PulseDataset::Fgong { global, point }
        | PulseDataset::Osc { global, point } => {
            (global.clone(), point.clone())
        }
        PulseDataset::Cafein { global, point } => {
            (global.to_vec(), point.iter().map(|r| r.to_vec()).collect())
        }
        PulseDataset::Saio { global, point } => {
            (global.clone(), point.iter().map(|r| r.to_vec()).collect())
        }
        PulseDataset::Gr1d { global, point } => {
            (global.clone(), point.iter().map(|r| r.to_vec()).collect())
        }
    };

    match fmt {
        "gyre" => {
            let (gg, pp) =
                star_get_pulse_data_gyre(model, add_center, keep_surf, add_atm)
                    .expect("star_get_pulse_data_gyre");
            assert_eq!(gg, g);
            assert_eq!(pp, p);
            let txt = write_gyre_data(&g, &p, model.controls.gyre_data_schema)
                .expect("write_gyre_data");
            assert_eq!(serialized, Some(PulseSerialized::Text(txt)));
        }
        "gsm" => {
            let bin = encode_gsm_hdf5(&g, &p, model.controls.gyre_data_schema)
                .expect("encode_gsm_hdf5");
            assert_eq!(serialized, Some(PulseSerialized::Binary(bin.clone())));
            let tmp = std::env::temp_dir()
                .join(format!("spyres_r2_{cid}_{}.h5", next_temp_suffix()));
            write_gsm_data(&tmp, &g, &p, model.controls.gyre_data_schema)
                .expect("write_gsm_data");
            assert_eq!(std::fs::read(&tmp).expect("read gsm"), bin);
            let _ = std::fs::remove_file(&tmp);
        }
        "fgong" => {
            let inp = PulseDataInput::from_model(model).expect("fgong input");
            let (gg, pp) = get_fgong_data(&inp, add_center, keep_surf, add_atm)
                .expect("get_fgong_data");
            assert_eq!(gg, g);
            assert_eq!(pp, p);
            let txt = write_fgong_data(
                &g,
                &p,
                &default_fgong_header(),
                model.controls.fgong_ivers,
            )
            .expect("write_fgong_data");
            assert_eq!(serialized, Some(PulseSerialized::Text(txt)));
        }
        "osc" => {
            let inp = PulseDataInput::from_model(model).expect("osc input");
            let (gg, pp) = get_osc_data(&inp, add_center, keep_surf, add_atm)
                .expect("get_osc_data");
            assert_eq!(gg, g);
            assert_eq!(pp, p);
            let txt = write_osc_data(
                &g,
                &p,
                MESA_VERSION_NUMBER,
                &model.controls.format_for_osc_data,
            )
            .expect("write_osc_data");
            assert_eq!(serialized, Some(PulseSerialized::Text(txt)));
        }
        "cafein" => {
            let (gg, pp) =
                get_cafein_data(model, add_center, keep_surf, add_atm)
                    .expect("get_cafein_data");
            assert_eq!(gg.as_slice(), g.as_slice());
            let txt = write_cafein_data(&gg, &pp);
            assert_eq!(serialized, Some(PulseSerialized::Text(txt)));
            if !add_atm {
                let tmp = std::env::temp_dir().join(format!(
                    "spyres_r2_{cid}_{}.cafein",
                    next_temp_suffix()
                ));
                export_pulse_data(
                    model, fmt, &tmp, add_center, keep_surf, add_atm,
                )
                .expect("export_pulse_data");
                let _ = std::fs::remove_file(&tmp);
            }
        }
        "saio" => {
            let (gg, pp) = get_saio_data_strict(model, keep_surf, add_atm)
                .expect("get_saio_data_strict");
            assert_eq!(gg, g);
            let txt = write_saio_data(&gg, &pp);
            assert_eq!(serialized, Some(PulseSerialized::Text(txt)));
        }
        "gr1d" => {
            let (gg, _pp) =
                get_gr1d_data_strict(model).expect("get_gr1d_data_strict");
            assert_eq!(gg, g);
        }
        _ => {}
    }

    let ng = g.len();
    let nc = p.len();
    let nr = p
        .first()
        .map_or_else(|| if fmt == "saio" { 20 } else { 0 }, Vec::len);
    o.check_int(cid, "ng", i64::try_from(ng).expect("ng"));
    o.check_int(cid, "nr", i64::try_from(nr).expect("nr"));
    o.check_int(cid, "nc", i64::try_from(nc).expect("nc"));
    for (ii, &val) in g.iter().enumerate() {
        check_0ulp(o, cid, &fk("g", ii + 1), val);
    }
    for (jj, row) in p.iter().enumerate() {
        for (ii, &val) in row.iter().enumerate() {
            o.check(cid, &p_fij("p", ii + 1, jj + 1), val);
        }
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) fn run(o: &mut Oracle) {
    let mut model = build_pulse_model(o);

    model.override_controls_with("test:pulse", "test setup", |__cfg| {
        __cfg.gyre_data_schema = 101;
    }).unwrap();
    check_pulse_case(
        o,
        "pulse_gyre_101_noatm",
        &model,
        "gyre",
        true,
        false,
        false,
    );
    check_pulse_case(
        o,
        "pulse_gyre_101_atm",
        &model,
        "gyre",
        true,
        false,
        true,
    );

    model.override_controls_with("test:pulse", "test setup", |__cfg| {
        __cfg.gyre_data_schema = 110;
    }).unwrap();
    check_pulse_case(
        o,
        "pulse_gsm_110_noatm",
        &model,
        "gsm",
        false,
        true,
        false,
    );

    check_pulse_case(
        o,
        "pulse_fgong_noatm",
        &model,
        "fgong",
        true,
        false,
        false,
    );
    check_pulse_case(o, "pulse_fgong_atm", &model, "fgong", true, false, true);

    model.override_controls_with("test:pulse", "test setup", |__cfg| {
        __cfg.add_double_points_to_pulse_data = true;
        __cfg.max_number_of_double_points = 5;
        __cfg.threshold_grad_mu_for_double_point = 0.01;
    }).unwrap();
    check_pulse_case(o, "pulse_fgong_dbl", &model, "fgong", true, false, false);
    model.override_controls_with("test:pulse", "test setup", |__cfg| {
        __cfg.add_double_points_to_pulse_data = false;
        __cfg.max_number_of_double_points = 0;
    }).unwrap();

    check_pulse_case(o, "pulse_osc_noatm", &model, "osc", true, false, false);
    check_pulse_case(o, "pulse_osc_atm", &model, "osc", true, false, true);

    check_pulse_case(
        o,
        "pulse_cafein_noatm",
        &model,
        "cafein",
        true,
        false,
        false,
    );
    check_pulse_case(
        o,
        "pulse_cafein_atm",
        &model,
        "cafein",
        true,
        false,
        true,
    );

    model.nz = 1;
    check_pulse_case(
        o,
        "pulse_saio_nz1_noatm",
        &model,
        "saio",
        false,
        false,
        false,
    );
    check_pulse_case(
        o,
        "pulse_saio_nz1_atm",
        &model,
        "saio",
        false,
        false,
        true,
    );
    check_pulse_case(o, "pulse_gr1d_nz1", &model, "gr1d", false, false, false);
}

#[test]
fn pulse_r2_rows_match_mesa_26_4_1_at_zero_ulp() {
    let mut o = Oracle::load_from(ORACLE_TSV);
    run(&mut o);
    o.finish_slice();
}
