// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` IEEE-754 0-ULP oracles and behavioral parity tests for
//! `star` hydro equations, Riemann, `eps_grav`, and RTI (`#1247`: `#622`, `#623`, `#637`, `#720`, `#742`, `#743`,
//! `#885`, `#933`):
//! - `hydro_eqns`: `eval_henyey_equations_into` (`do_uface_and_pface` +
//!   `use_mass_corrections` rejection), `PT_eqns_surf` (`set_Psurf_BC`,
//!   `set_Tsurf_BC`, `max_real_self(1.0, x)`), `compute_x_scale_into` (`xa_start`
//!   without `abs` + `f_max_mesa`), `do1_chem_eqns` (`op_split_burn`
//!   residual/Jacobian split, `f_max_mesa` scaling).
//! - `hydro_momentum` & `hydro_riemann`: `do1_momentum_eqn` (`local_v_flag`,
//!   `drag_coefficient`, mandatory `ln_t_old`), `set_momentum_bc` (`dvdt_drag[0]`),
//!   `calc_ptot_cell_ad` (negative `mlt_vc_old`), `do_uface_and_pface`,
//!   `do1_riemann_momentum_eqn`, `use_other_momentum*` / `use_mass_corrections`
//!   rejection.
//! - `hydro_temperature`: `do1_dlnT_dm_eqn`, `do1_gradT_eqn`,
//!   `do1_alt_dlnT_dm_eqn`, `set_rsp_lsurf_bc` (`maxval(L_start)` + `NaN`).
//! - `hydro_energy`, `eps_grav`, `tdc_hydro`: hydrostatic `eps_grav_form`
//!   (`dwork_dm`), `v_flag`/`u_flag` `simple_PdV` (`u_face_ad`),
//!   `setup_rti_diffusion` (`emin_start` `f_min_mesa`), `set_energy_eqn_scal`
//!   (`f_min_mesa`), `eval_eps_grav` (std, time-centered, `lnS`, PC blend, zero
//!   factor), `compute_tdc_eq_div_w_face` / `compute_tdc_uq_*`.
//! - `rti`: `set_dpdr_drhodr_info`, `set_rti_mixing_info` (`RTI_flag = false`
//!   early return, `v` bounds check, `#742` `surface_h1` guard),
//!   `do1_dalpha_rti_dt_eqn`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::manual_midpoint,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};

use spyres_chem::NuclideCatalog;
use spyres_const::MixingType;
use spyres_eos::{
    I_CHI_RHO, I_CHI_T, I_CP, I_GAMMA1, I_GRAD_AD, I_LATENT_DDLNRHO,
    I_LATENT_DDLNT, I_LN_E, I_LN_S,
};
use spyres_star::controls::{
    EnergyEqnOption, StarControls, StarError, StarJobControls, VarLayout,
};
use spyres_star::hydro::brunt_surf::eval_surf_bc;
use spyres_star::hydro::energy::{
    do1_energy_eqn, do1_energy_eqn_with_ergs_error,
    eval_surface_and_center_work, set_energy_eqn_scal,
};
use spyres_star::hydro::eps_grav::eval_eps_grav;
use spyres_star::hydro::eqns::{
    assemble_henyey_system, compute_x_scale_into, do1_radius_eqn,
    do_surf_bc_eqns, eval_henyey_equations_into, try_do1_chem_eqns,
    HenyeySystem,
};
use spyres_star::hydro::momentum::{
    calc_ptot_ad_tw, do1_momentum_eqn, dvdt_drag_value, try_do1_momentum_eqn,
};
use spyres_star::hydro::riemann_ad::{
    calc_ptot_cell_ad, do1_riemann_momentum_eqn, do_surf_riemann_dudt_eqn,
    do_uface_and_pface, try_do1_riemann_momentum_eqn,
};
use spyres_star::hydro::rti::{
    do1_dalpha_rti_dt_eqn, set_dpdr_drhodr_info, set_rti_mixing_info,
};
use spyres_star::hydro::tdc_hydro::{
    compute_tdc_eq_div_w_face, compute_tdc_uq_dm_cell, compute_tdc_uq_face,
};
use spyres_star::hydro::temperature::{
    do1_temperature_eqn, eval_alt_dlnt_dm_flux_limiter, try_do1_temperature_eqn,
};
use spyres_star::hydro::work::eval_v_flag_dwork_dm_ad;
use spyres_star::{
    StarAdExt, StarAdOrder1, StarModel, I_HP_00, I_HP_M1, I_HP_P1, I_LND_00,
    I_LND_M1, I_LND_P1, I_LNR_00, I_LNR_M1, I_LNR_P1, I_LNT_00, I_LNT_M1,
    I_LNT_P1, I_L_00, I_L_M1, I_L_P1, I_V_00, I_V_M1, I_V_P1, I_W_00,
    I_W_DIV_WC_00, I_W_DIV_WC_M1, I_W_DIV_WC_P1, I_W_M1, I_W_P1,
};
use spyres_turb::MltOption;

/// Maps MESA `26.4.1` 0-based `d1Array` slots (`star_data_def.inc:i_lnd_m1..i_w_div_wc_p1`)
/// to SPYRES [`StarAdOrder1`] `d1` indices (`crates/spyres-star/src/state/star_ad.rs`).
const MESA_TO_SPYRES_D1: [usize; 24] = [
    I_LND_M1,
    I_LND_00,
    I_LND_P1,
    I_LNT_M1,
    I_LNT_00,
    I_LNT_P1,
    I_W_M1,
    I_W_00,
    I_W_P1,
    I_LNR_M1,
    I_LNR_00,
    I_LNR_P1,
    I_V_M1,
    I_V_00,
    I_V_P1,
    I_L_M1,
    I_L_00,
    I_L_P1,
    I_HP_M1,
    I_HP_00,
    I_HP_P1,
    I_W_DIV_WC_M1,
    I_W_DIV_WC_00,
    I_W_DIV_WC_P1,
];

const HYDRO_ORACLES_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/hydro_eqns_oracles/mesa_26_4_1_hydro_eqns_oracles.tsv"
);

#[derive(Default)]
struct OracleCase {
    ints: HashMap<String, i64>,
    bits: HashMap<String, u64>,
    reals: HashMap<String, f64>,
    consumed_outs: RefCell<HashSet<String>>,
}

impl OracleCase {
    fn mark_out_consumed(&self, key: &str) {
        self.consumed_outs.borrow_mut().insert(key.to_string());
    }

    fn assert_all_outs_consumed(&self, cid: &str) {
        let consumed = self.consumed_outs.borrow();
        let unconsumed: BTreeSet<&str> = self
            .bits
            .keys()
            .chain(self.ints.keys())
            .filter(|k| k.starts_with("out:") && !consumed.contains(*k))
            .map(String::as_str)
            .collect();
        assert!(
            unconsumed.is_empty(),
            "case {cid}: unconsumed TSV 'out' rows: {unconsumed:?}"
        );
    }
}

fn parse_hex_u64(raw: &str) -> u64 {
    let hex = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or_else(|| panic!("expected hex float, got {raw:?}"));
    u64::from_str_radix(hex, 16)
        .unwrap_or_else(|e| panic!("invalid hex bits {raw:?}: {e}"))
}

fn load_oracle_cases() -> HashMap<String, OracleCase> {
    let mut cases: HashMap<String, OracleCase> = HashMap::new();
    for line in HYDRO_ORACLES_TSV.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("case_id\t")
        {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        assert_eq!(cols.len(), 6, "unexpected oracle TSV columns: {line}");
        let key = format!("{}:{}", cols[1], cols[2]);
        let entry = cases.entry(cols[0].to_string()).or_default();
        match cols[3] {
            "val" => {
                let raw_bits = parse_hex_u64(cols[4]);
                entry.bits.insert(key.clone(), raw_bits);
                entry.reals.insert(key, f64::from_bits(raw_bits));
            }
            "int" => {
                let v = cols[5]
                    .trim()
                    .parse::<i64>()
                    .unwrap_or_else(|e| panic!("bad int {}: {e}", cols[5]));
                entry.ints.insert(key, v);
            }
            other => panic!("unexpected oracle part {other:?}"),
        }
    }
    cases
}

fn basic_net_chem_ids() -> Vec<usize> {
    let cat = NuclideCatalog::builtin_ref();
    ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"]
        .into_iter()
        .map(|name| {
            cat.get_by_name(name)
                .unwrap_or_else(|| panic!("missing {name}"))
                .chem_id
        })
        .collect()
}

fn assert_bits_eq(label: &str, actual: f64, expected_bits: u64) {
    let expected = f64::from_bits(expected_bits);
    assert_eq!(
        actual.to_bits(),
        expected_bits,
        "{label}: bit mismatch actual={actual:e} (0x{:016X}) vs expected={expected:e} (0x{expected_bits:016X})",
        actual.to_bits()
    );
}

fn assert_case_out_bits(case: &OracleCase, field: &str, actual: f64) {
    let key = format!("out:{field}");
    let exp_bits = case
        .bits
        .get(&key)
        .copied()
        .unwrap_or_else(|| panic!("missing oracle key {key}"));
    case.mark_out_consumed(&key);
    assert_bits_eq(&key, actual, exp_bits);
}

fn assert_case_out_int(case: &OracleCase, field: &str, actual: i64) {
    let key = format!("out:{field}");
    let exp = case
        .ints
        .get(&key)
        .copied()
        .unwrap_or_else(|| panic!("missing oracle int key {key}"));
    case.mark_out_consumed(&key);
    assert_eq!(
        actual, exp,
        "{key}: int mismatch actual={actual} vs exp={exp}"
    );
}

fn assert_result_ierr<T>(
    case: &OracleCase,
    field: &str,
    res: &Result<T, StarError>,
) {
    let actual_ierr = if res.is_ok() { 0 } else { -1 };
    assert_case_out_int(case, field, actual_ierr);
}

fn assert_ad_oracle(case: &OracleCase, prefix: &str, actual: StarAdOrder1) {
    assert_case_out_bits(case, &format!("{prefix}_val"), actual.val);
    for (mesa_idx, &spyres_idx) in MESA_TO_SPYRES_D1.iter().enumerate() {
        let d1_val = actual.d1[spyres_idx];
        let key = format!("out:{prefix}_d1_{mesa_idx}");
        if let Some(&exp_bits) = case.bits.get(&key) {
            case.mark_out_consumed(&key);
            assert_bits_eq(&key, d1_val, exp_bits);
        } else {
            assert_eq!(
                d1_val.to_bits(),
                0_u64,
                "{key}: expected +0.0 (0x0000000000000000) when absent in oracle, got {d1_val} (0x{:016X})",
                d1_val.to_bits()
            );
        }
    }
    // `StarAdOrder1` stores `NUM_STAR_AD_VARS = 24` slots (`star_ad.rs:17`),
    // whereas MESA `auto_diff_real_star_order1` stores `d1Array(33)`
    // (`auto_diff_real_star_order1_module.f90:87`). Upstream slots `25..33`
    // (0-based `24..32`, `star_data_def.inc:279-287`) are `i_jrot_m1`,
    // `i_jrot_00`, `i_jrot_p1`, `i_xtra1_m1`, `i_xtra1_00`, `i_xtra1_p1`,
    // `i_xtra2_m1`, `i_xtra2_00`, and `i_xtra2_p1`. No SPYRES-supported path
    // reads slots `25..33` (`j_rot_flag` is unsupported and `xtra1`/`xtra2`
    // solver vars are unported; e.g. `eps_grav.f90:225-229` wraps only
    // `wrap_T_00`/`wrap_s_00`, while `unary_minus_self` at
    // `auto_diff_real_star_order1_module.f90:649` flips unused `+0.0` to `-0.0`).
    // Skip `+-0.0` sign comparison in `24..33`, while still failing if any
    // non-zero or NaN value ever appears.
    for mesa_idx in MESA_TO_SPYRES_D1.len()..33 {
        let key = format!("out:{prefix}_d1_{mesa_idx}");
        if let Some(&bits) = case.bits.get(&key) {
            case.mark_out_consumed(&key);
            let v = f64::from_bits(bits);
            assert!(
                !v.is_nan() && v == 0.0,
                "{key}: non-zero or NaN unsupported MESA AD derivative slot present in oracle: {v} (0x{bits:016X})"
            );
        }
    }
}

fn assert_zone_row_oracle(
    case: &OracleCase,
    sys: &HenyeySystem,
    k: usize,
    iequ: usize,
) {
    let nv = sys.nvar;
    assert_case_out_bits(
        case,
        &format!("equ_{k}_{iequ}"),
        sys.equ[k * nv + iequ],
    );
    for j in 0..nv {
        let idx = k * nv * nv + iequ * nv + j;
        assert_case_out_bits(
            case,
            &format!("lblk_{k}_{iequ}_{j}"),
            sys.lblk[idx],
        );
        assert_case_out_bits(
            case,
            &format!("dblk_{k}_{iequ}_{j}"),
            sys.dblk[idx],
        );
        assert_case_out_bits(
            case,
            &format!("ublk_{k}_{iequ}_{j}"),
            sys.ublk[idx],
        );
    }
}

fn load_ad_from_case(case: &OracleCase, prefix: &str) -> StarAdOrder1 {
    let mut ad =
        StarAdOrder1::constant(case.reals[&format!("in:{prefix}_val")]);
    for (mesa_idx, &spyres_idx) in MESA_TO_SPYRES_D1.iter().enumerate() {
        if let Some(&d) = case.reals.get(&format!("in:{prefix}_d1_{mesa_idx}"))
        {
            ad.d1[spyres_idx] = d;
        }
    }
    for mesa_idx in MESA_TO_SPYRES_D1.len()..33 {
        let key = format!("in:{prefix}_d1_{mesa_idx}");
        assert!(
            !case.reals.contains_key(&key),
            "{key}: unsupported MESA AD derivative slot present in input"
        );
    }
    ad
}

fn new_base_snapshot_model(
    nz: usize,
    controls: StarControls,
    rti_flag: bool,
) -> StarModel {
    let mut c = controls;
    c.zbase = 0.02;
    c.mixing_length_alpha = 2.0;
    c.rti_flag = rti_flag;
    let mut model = StarModel::new(
        nz,
        basic_net_chem_ids(),
        StarJobControls::default(),
        c.clone(),
    );
    model.layout = VarLayout::with_flags(
        model.species,
        c.v_flag,
        c.u_flag,
        c.rsp2_flag,
        rti_flag,
    );
    model.aux.mass_correction = vec![1.0; nz];
    model.aux.fp_rot = vec![1.0; nz];
    model.aux.ft_rot = vec![1.0; nz];
    model
}

fn load_full_snapshot(
    case: &OracleCase,
    mut controls: StarControls,
    rti_flag: bool,
    with_chem: bool,
    _init_gamma1_via_eos: bool,
) -> (StarModel, Vec<f64>) {
    let nz = usize::try_from(case.ints["in:nz"]).expect("nz");
    let nvar = usize::try_from(case.ints["in:nvar"]).expect("nvar");
    controls.do_burn = with_chem;
    let mut m = new_base_snapshot_model(nz, controls, rti_flag);
    m.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.initial_mass = 1.0;
    }).unwrap();
    m.dt = case.reals["in:dt"];
    m.mstar = case.reals["in:mstar"];
    m.xmstar = case.reals["in:xmstar"];
    m.r_center = case.reals["in:r_center"];
    m.m_center = case.reals["in:m_center"];
    m.l_center = case.reals["in:l_center"];
    m.v_center = case.reals["in:v_center"];
    m.aux.total_internal_energy_start = Some(case.reals["in:tot_int_e_old"]);

    let sp = m.species;
    m.xa = vec![0.0; nz * sp];
    m.xa_start = vec![0.0; nz * sp];
    m.xa_sub_xa_start = vec![0.0; nz * sp];
    m.d_epsnuc_dx = vec![0.0; nz * sp];
    m.aux.dln_e_dxa_for_partials = vec![0.0; nz * sp];
    m.aux.dln_peos_dxa_for_partials = vec![0.0; nz * sp];
    if with_chem {
        m.dxdt_nuc = vec![0.0; nz * sp];
        m.d_dxdt_nuc_dlnd = vec![0.0; nz * sp];
        m.d_dxdt_nuc_dlnt = vec![0.0; nz * sp];
        m.d_dxdt_nuc_dx = vec![0.0; nz * sp * sp];
    }

    for k in 0..nz {
        m.dm[k] = case.reals[&format!("in:dm_{k}")];
        m.dq[k] = case.reals[&format!("in:dq_{k}")];
        m.dm_bar[k] = case.reals[&format!("in:dm_bar_{k}")];
        m.m[k] = case.reals[&format!("in:m_{k}")];
        m.q[k] = case.reals[&format!("in:q_{k}")];
        m.m_grav[k] = case.reals[&format!("in:m_grav_{k}")];
        // The driver sets `m_grav_start(k) = m(k) = m_grav(k)` (lines 348-349
        // of `benchmarks/fortran_mesa/hydro_eqns_oracles/gen_hydro_eqns_oracles.f90`).
        m.aux.m_grav_start[k] = m.m_grav[k];
        m.cgrav[k] = case.reals[&format!("in:cgrav_{k}")];
        m.lnd[k] = case.reals[&format!("in:lnd_{k}")];
        m.rho[k] = case.reals[&format!("in:rho_{k}")];
        m.ln_t[k] = case.reals[&format!("in:lnT_{k}")];
        m.t[k] = case.reals[&format!("in:T_{k}")];
        m.ln_r[k] = case.reals[&format!("in:lnR_{k}")];
        m.r[k] = case.reals[&format!("in:r_{k}")];
        m.lum[k] = case.reals[&format!("in:L_{k}")];
        m.tau[k] = case.reals[&format!("in:tau_{k}")];
        for j in 0..sp {
            m.xa[k * sp + j] = case.reals[&format!("in:xa_{k}_{j}")];
            m.xa_start[k * sp + j] =
                case.reals[&format!("in:xa_start_{k}_{j}")];
        }
    }
    m.set_xqs().expect("set_xqs");

    let mut x_scale = vec![1.0; nz * nvar];
    for k in 0..nz {
        m.rmid[k] = if k + 1 < nz {
            0.5 * (m.r[k] + m.r[k + 1])
        } else {
            0.5 * m.r[k]
        };
        m.gamma1[k] = case.reals[&format!("in:gamma1_{k}")];
        m.eos_d_dlnd[k][I_GAMMA1] = case.reals[&format!("in:dgamma1_dlnd_{k}")];
        m.eos_d_dlnt[k][I_GAMMA1] = case.reals[&format!("in:dgamma1_dlnT_{k}")];
        m.v[k] = case.reals[&format!("in:v_{k}")];
        m.u[k] = case.reals[&format!("in:u_{k}")];
        m.lnd_start[k] = case.reals[&format!("in:lnd_start_{k}")];
        m.aux.rho_start[k] = case.reals[&format!("in:rho_start_{k}")];
        m.ln_t_start[k] = case.reals[&format!("in:lnT_start_{k}")];
        m.ln_r_start[k] = case.reals[&format!("in:lnR_start_{k}")];
        m.aux.r_start[k] = case.reals[&format!("in:r_start_{k}")];
        m.lum_start[k] = case.reals[&format!("in:L_start_{k}")];
        m.v_start[k] = case.reals[&format!("in:v_start_{k}")];
        m.u_start[k] = case.reals[&format!("in:u_start_{k}")];
        m.ln_t_old[k] = case.reals[&format!("in:lnT_old_{k}")];
        m.aux.dxh_lnd[k] = case.reals[&format!("in:dxh_lnd_{k}")];
        m.aux.dxh_lnt[k] = case.reals[&format!("in:dxh_lnT_{k}")];
        m.aux.dxh_lnr[k] = case.reals[&format!("in:dxh_lnR_{k}")];
        m.aux.dxh_v[k] = case.reals[&format!("in:dxh_v_{k}")];
        m.aux.dxh_u[k] = case.reals[&format!("in:dxh_u_{k}")];
        m.peos[k] = case.reals[&format!("in:Peos_{k}")];
        m.ln_peos[k] = case.reals[&format!("in:lnPeos_{k}")];
        m.peos_start[k] = case.reals[&format!("in:Peos_start_{k}")];
        let chi_r_fp = case.reals[&format!("in:chiRho_fp_{k}")];
        let chi_t_fp = case.reals[&format!("in:chiT_fp_{k}")];
        m.ln_peos_ad[k] =
            StarAdOrder1::from_dlnd_dlnt_00(m.ln_peos[k], chi_r_fp, chi_t_fp);
        m.energy[k] = case.reals[&format!("in:energy_{k}")];
        m.energy_start[k] = case.reals[&format!("in:energy_start_{k}")];
        let dlne_dlnd = case.reals[&format!("in:dlne_dlnd_{k}")];
        let dlne_dlnt = case.reals[&format!("in:dlne_dlnT_{k}")];
        m.ln_e[k] = spyres_math::log(m.energy[k]);
        m.ln_e_ad[k] =
            StarAdOrder1::from_dlnd_dlnt_00(m.ln_e[k], dlne_dlnd, dlne_dlnt);
        m.eos_d_dlnd[k][I_LN_E] = dlne_dlnd;
        m.eos_d_dlnt[k][I_LN_E] = dlne_dlnt;
        m.entropy[k] = case.reals[&format!("in:entropy_{k}")];
        m.ln_s_start[k] = case.reals[&format!("in:lnS_start_{k}")];
        m.ln_s[k] = spyres_math::log(m.entropy[k]);
        let dlns_dlnd = case.reals[&format!("in:dlns_dlnd_{k}")];
        let dlns_dlnt = case.reals[&format!("in:dlns_dlnT_{k}")];
        m.eos_d_dlnd[k][I_LN_S] = dlns_dlnd;
        m.eos_d_dlnt[k][I_LN_S] = dlns_dlnt;
        m.ln_s_ad[k] =
            StarAdOrder1::from_dlnd_dlnt_00(m.ln_s[k], dlns_dlnd, dlns_dlnt);
        m.csound[k] = case.reals[&format!("in:csound_{k}")];
        m.aux.csound_start[k] = case.reals[&format!("in:csound_start_{k}")];
        m.cp[k] = case.reals[&format!("in:cp_{k}")];
        m.aux.cp_start[k] = case.reals[&format!("in:cp_start_{k}")];
        m.cv[k] = case.reals[&format!("in:cv_{k}")];
        m.chi_rho[k] = case.reals[&format!("in:chiRho_{k}")];
        m.aux.chi_rho_start[k] = case.reals[&format!("in:chiRho_start_{k}")];
        m.chi_t[k] = case.reals[&format!("in:chiT_{k}")];
        m.aux.chi_t_start[k] = case.reals[&format!("in:chiT_start_{k}")];
        m.grada[k] = case.reals[&format!("in:grada_{k}")];
        m.aux.grada_start[k] = case.reals[&format!("in:grada_start_{k}")];
        m.gam[k] = case.reals[&format!("in:gam_{k}")];
        m.gam_start[k] = case.reals[&format!("in:gam_start_{k}")];
        m.aux.eos_frac_pc[k] = case.reals[&format!("in:eos_frac_PC_{k}")];
        m.aux.latent_ddlnt[k] = case.reals[&format!("in:lat_t_{k}")];
        m.aux.latent_ddlnt_start[k] =
            case.reals[&format!("in:lat_t_start_{k}")];
        m.aux.latent_ddlnrho[k] = case.reals[&format!("in:lat_r_{k}")];
        m.aux.latent_ddlnrho_start[k] =
            case.reals[&format!("in:lat_r_start_{k}")];
        m.eos_d_dlnd[k][I_CHI_RHO] = case.reals[&format!("in:dchir_dlnd_{k}")];
        m.eos_d_dlnt[k][I_CHI_RHO] = case.reals[&format!("in:dchir_dlnT_{k}")];
        m.eos_d_dlnd[k][I_CHI_T] = case.reals[&format!("in:dchit_dlnd_{k}")];
        m.eos_d_dlnt[k][I_CHI_T] = case.reals[&format!("in:dchit_dlnT_{k}")];
        m.eos_d_dlnd[k][I_CP] = case.reals[&format!("in:dcp_dlnd_{k}")];
        m.eos_d_dlnt[k][I_CP] = case.reals[&format!("in:dcp_dlnT_{k}")];
        m.eos_d_dlnd[k][I_GRAD_AD] = case.reals[&format!("in:dga_dlnd_{k}")];
        m.eos_d_dlnt[k][I_GRAD_AD] = case.reals[&format!("in:dga_dlnT_{k}")];
        m.eos_d_dlnd[k][I_LATENT_DDLNT] =
            case.reals[&format!("in:dlatt_dlnd_{k}")];
        m.eos_d_dlnt[k][I_LATENT_DDLNT] =
            case.reals[&format!("in:dlatt_dlnT_{k}")];
        m.eos_d_dlnd[k][I_LATENT_DDLNRHO] =
            case.reals[&format!("in:dlatr_dlnd_{k}")];
        m.eos_d_dlnt[k][I_LATENT_DDLNRHO] =
            case.reals[&format!("in:dlatr_dlnT_{k}")];

        m.opacity[k] = case.reals[&format!("in:opacity_{k}")];
        m.d_opacity_dlnd[k] = case.reals[&format!("in:dop_dlnd_{k}")];
        m.d_opacity_dlnt[k] = case.reals[&format!("in:dop_dlnT_{k}")];
        m.gradt[k] = case.reals[&format!("in:gradT_{k}")];
        m.gradr[k] = case.reals[&format!("in:gradr_{k}")];
        m.eps_nuc[k] = case.reals[&format!("in:eps_nuc_{k}")];
        m.d_epsnuc_dlnd[k] = case.reals[&format!("in:deps_dlnd_{k}")];
        m.d_epsnuc_dlnt[k] = case.reals[&format!("in:deps_dlnT_{k}")];
        m.non_nuc_neu[k] = case.reals[&format!("in:non_nuc_neu_{k}")];
        m.non_nuc_neu_start[k] =
            case.reals[&format!("in:non_nuc_neu_start_{k}")];
        m.d_non_nuc_neu_dlnd[k] = case.reals[&format!("in:dneu_dlnd_{k}")];
        m.d_non_nuc_neu_dlnt[k] = case.reals[&format!("in:dneu_dlnT_{k}")];
        m.mlt_vc[k] = case.reals[&format!("in:mlt_vc_{k}")];
        m.aux.mlt_vc_old[k] = case.reals[&format!("in:mlt_vc_old_{k}")];
        m.sig[k] = case.reals[&format!("in:sig_{k}")];
        m.aux.pvsc_start[k] = case.reals[&format!("in:pvsc_start_{k}")];
        m.gradt_ad[k] = load_ad_from_case(case, &format!("gradT_ad_{k}"));
        m.gradr_ad[k] = load_ad_from_case(case, &format!("gradr_ad_{k}"));
        m.mlt_vc_ad[k] = load_ad_from_case(case, &format!("mlt_vc_ad_{k}"));

        x_scale[k * nvar + m.layout.i_lnd] =
            case.reals[&format!("in:x_scale_lnd_{k}")];
        x_scale[k * nvar + m.layout.i_lnt] =
            case.reals[&format!("in:x_scale_lnT_{k}")];
        x_scale[k * nvar + m.layout.i_lnr] =
            case.reals[&format!("in:x_scale_lnR_{k}")];
        x_scale[k * nvar + m.layout.i_lum] =
            case.reals[&format!("in:x_scale_lum_{k}")];
        if let Some(iv) = m.layout.i_v {
            x_scale[k * nvar + iv] = case.reals[&format!("in:x_scale_v_{k}")];
        }
        if let Some(iu) = m.layout.i_u {
            x_scale[k * nvar + iu] = case.reals[&format!("in:x_scale_u_{k}")];
        }
        if m.controls.u_flag {
            if m.aux.u_face_ad.len() != nz {
                m.aux.u_face_ad.resize(nz, StarAdOrder1::ZERO);
            }
            if m.aux.p_face_ad.len() != nz {
                m.aux.p_face_ad.resize(nz, StarAdOrder1::ZERO);
            }
            m.aux.u_face_ad[k] =
                load_ad_from_case(case, &format!("u_face_in_{k}"));
            m.aux.p_face_ad[k] =
                load_ad_from_case(case, &format!("P_face_in_{k}"));
            m.aux.u_face_start[k] = case.reals[&format!("in:u_face_start_{k}")];
            m.aux.p_face_start[k] = case.reals[&format!("in:P_face_start_{k}")];
        }
        for j in 0..sp {
            let kj = k * sp + j;
            m.xa_sub_xa_start[kj] = case.reals[&format!("in:xa_sub_{k}_{j}")];
            m.d_epsnuc_dx[kj] = case.reals[&format!("in:d_epsnuc_dx_{k}_{j}")];
            m.aux.dln_e_dxa_for_partials[kj] =
                case.reals[&format!("in:dlne_dxa_fp_{k}_{j}")];
            m.aux.dln_peos_dxa_for_partials[kj] =
                case.reals[&format!("in:dlnp_dxa_fp_{k}_{j}")];
            if with_chem {
                x_scale[k * nvar + m.layout.chem_var_index(j)] =
                    case.reals[&format!("in:x_scale_xa_{k}_{j}")];
                m.dxdt_nuc[kj] = case.reals[&format!("in:dxdt_nuc_{k}_{j}")];
                m.d_dxdt_nuc_dlnd[kj] =
                    case.reals[&format!("in:ddxdt_drho_{k}_{j}")] * m.rho[k];
                m.d_dxdt_nuc_dlnt[kj] =
                    case.reals[&format!("in:ddxdt_dt_{k}_{j}")] * m.t[k];
                for jj in 0..sp {
                    m.d_dxdt_nuc_dx[k * sp * sp + j * sp + jj] =
                        case.reals[&format!("in:ddxdt_dx_{k}_{j}_{jj}")];
                }
            }
        }
    }
    m.pack_xh();
    m.xh_start.clone_from(&m.xh);
    (m, x_scale)
}

fn verify_rti_and_alpha(cases: &HashMap<String, OracleCase>) {
    // 1. rti_mix_and_dpdr_normal + alpha_rti_eqn + rti_nan_edges
    let c_norm = &cases["rti_mix_and_dpdr_normal"];
    let c_alpha = &cases["alpha_rti_eqn"];
    let nz = 5;
    let ctrl = StarControls {
        u_flag: true,
        rti_flag: true,
        rti_a: 1.0e-3,
        rti_b: 2.5,
        rti_c: 0.08,
        rti_d: 3.0,
        rti_max_alpha: 0.5,
        rti_c_x_factor: 0.0,
        rti_min_dm_behind_shock_for_full_on: 0.05,
        rti_log_max_boost: 0.5,
        rti_m_full_boost: 0.3,
        rti_m_no_boost: 0.7,
        rti_dm_for_center_eta_nondecreasing: 0.3,
        alpha_rti_diffusion_factor: 0.7,
        alpha_rti_src_min_q: 0.0,
        alpha_rti_src_max_q: 1.0,
        ..StarControls::default()
    };
    let mut m = new_base_snapshot_model(nz, ctrl, true);
    m.dt = c_alpha.reals["in:dt"];
    for k in 0..nz {
        m.r[k] = c_norm.reals[&format!("in:r_{k}")];
        m.rmid[k] = c_norm.reals[&format!("in:rmid_{k}")];
        m.rho[k] = c_norm.reals[&format!("in:rho_{k}")];
        m.peos[k] = c_norm.reals[&format!("in:Peos_{k}")];
        m.csound[k] = c_norm.reals[&format!("in:csound_{k}")];
        m.dm[k] = c_norm.reals[&format!("in:dm_{k}")];
        m.dm_bar[k] = if k == 0 {
            0.5 * m.dm[0]
        } else {
            0.5 * (m.dm[k - 1] + m.dm[k])
        };
        m.dq[k] = c_norm.reals[&format!("in:dq_{k}")];
        m.m[k] = c_norm.reals[&format!("in:m_{k}")];
        m.q[k] = c_norm.reals[&format!("in:q_{k}")];
        m.u[k] = c_norm.reals[&format!("in:u_{k}")];
        m.aux.alpha_rti[k] = c_norm.reals[&format!("in:alpha_RTI_{k}")];
        m.aux.alpha_rti_start[k] =
            c_alpha.reals[&format!("in:alpha_start_{k}")];
        m.aux.dxh_alpha_rti[k] = c_alpha.reals[&format!("in:dxh_alpha_{k}")];
        m.aux.r_start[k] = c_alpha.reals[&format!("in:r_start_{k}")];
        m.aux.csound_start[k] = c_alpha.reals[&format!("in:csound_start_{k}")];
        m.aux.rho_start[k] = m.rho[k];
    }
    m.aux.dpdr_drhodr_info = vec![-1.0; nz];

    let dpdr_res = set_dpdr_drhodr_info(&mut m);
    assert_result_ierr(c_norm, "dpdr_ierr", &dpdr_res);
    dpdr_res.expect("dpdr_drhodr_info");
    let mix_res = set_rti_mixing_info(&mut m);
    assert_result_ierr(c_norm, "mix_ierr", &mix_res);
    mix_res.expect("rti_mixing_info");
    for k in 0..nz {
        assert_case_out_bits(
            c_norm,
            &format!("dPdr_info_{k}"),
            m.aux.dpdr_info[k],
        );
        assert_case_out_bits(
            c_norm,
            &format!("dRhodr_info_{k}"),
            m.aux.drhodr_info[k],
        );
        assert_case_out_bits(
            c_norm,
            &format!("dPdr_dRhodr_info_{k}"),
            m.aux.dpdr_drhodr_info[k],
        );
        assert_case_out_bits(c_norm, &format!("eta_RTI_{k}"), m.aux.eta_rti[k]);
        assert_case_out_bits(
            c_norm,
            &format!("etamid_RTI_{k}"),
            m.aux.etamid_rti[k],
        );
        assert_case_out_bits(
            c_norm,
            &format!("boost_eta_{k}"),
            m.aux.boost_for_eta_rti[k],
        );
        assert_case_out_bits(c_norm, &format!("sig_RTI_{k}"), m.aux.sig_rti[k]);
        assert_case_out_bits(
            c_norm,
            &format!("sigmid_RTI_{k}"),
            m.aux.sigmid_rti[k],
        );
    }

    // 2. alpha_rti_eqn across NaN/+-Inf/-0.0 x_scale and alpha == RTI_max_alpha
    let nv = usize::try_from(c_alpha.ints["in:nvar"]).expect("nvar");
    let iequ = usize::try_from(c_alpha.ints["in:i_equ"]).expect("i_equ");
    let i_a = m.layout.i_alpha_rti.expect("i_alpha_rti");
    assert_eq!(iequ, i_a);
    let mut x_scale = vec![1.0; nz * nv];
    for k in 0..nz {
        x_scale[k * nv + i_a] = c_alpha.reals[&format!("in:x_scale_a_{k}")];
        m.aux.dpdr_drhodr_info[k] =
            c_alpha.reals[&format!("in:dpdr_drhodr_{k}")];
    }
    let mut sys = HenyeySystem::new(nz, nv, x_scale);
    for k in 0..nz {
        let a_res = do1_dalpha_rti_dt_eqn(&mut m, k, &mut sys);
        assert_result_ierr(c_alpha, &format!("ierr_{k}"), &a_res);
        a_res.expect("do1_dalpha_rti_dt_eqn");
        assert_case_out_bits(
            c_alpha,
            &format!("source_minus_{k}"),
            m.aux.source_minus_alpha_rti[k],
        );
        assert_case_out_bits(
            c_alpha,
            &format!("source_plus_{k}"),
            m.aux.source_plus_alpha_rti[k],
        );
        assert_zone_row_oracle(c_alpha, &sys, k, iequ);
    }

    // 3. rti_nan_edges
    m.peos[2] = f64::NAN;
    m.aux.dpdr_drhodr_info[0] = -1.0;
    set_dpdr_drhodr_info(&mut m).expect("dpdr nan edge");
    let c_nan = &cases["rti_nan_edges"];
    for (k, &dpdr_val) in m.aux.dpdr_drhodr_info.iter().enumerate().take(nz) {
        assert_case_out_bits(c_nan, &format!("dpdr_drhodr_{k}"), dpdr_val);
    }

    // 4. rti_mix_edge_matrix (min_eta/maxsd with -0.0, +Inf, -Inf, NaN)
    let c_edge = &cases["rti_mix_edge_matrix"];
    let mut m_edge = new_base_snapshot_model(
        nz,
        StarControls {
            u_flag: true,
            rti_flag: true,
            rti_c: 1.0,
            rti_m_no_boost: 0.0,
            rti_m_full_boost: 0.0,
            rti_min_dm_behind_shock_for_full_on: 1.0e-99,
            rti_dm_for_center_eta_nondecreasing: 10.0,
            alpha_rti_src_max_q: 1.0,
            ..StarControls::default()
        },
        true,
    );
    for k in 0..nz {
        m_edge.r[k] = c_norm.reals[&format!("in:r_{k}")];
        m_edge.rmid[k] = c_norm.reals[&format!("in:rmid_{k}")];
        m_edge.dq[k] = c_norm.reals[&format!("in:dq_{k}")];
        m_edge.m[k] = c_norm.reals[&format!("in:m_{k}")];
        m_edge.q[k] = c_norm.reals[&format!("in:q_{k}")];
        m_edge.csound[k] = 1.0;
        m_edge.u[k] = 0.0;
    }
    m_edge.aux.alpha_rti =
        vec![0.2, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    let edge_res = set_rti_mixing_info(&mut m_edge);
    assert_result_ierr(c_edge, "mix_ierr", &edge_res);
    let err = edge_res.expect_err("rti_mix_edge_matrix errors on +Inf eta");
    assert!(matches!(err, StarError::MicrophysicsError(_)));
    for (k, &etamid_val) in m_edge.aux.etamid_rti.iter().enumerate().take(nz) {
        assert_case_out_bits(c_edge, &format!("etamid_{k}"), etamid_val);
    }

    for cid in [
        "rti_mix_and_dpdr_normal",
        "alpha_rti_eqn",
        "rti_nan_edges",
        "rti_mix_edge_matrix",
    ] {
        cases[cid].assert_all_outs_consumed(cid);
    }
}

#[test]
fn test_oracle_rti_mix_dpdr_and_alpha_rti_eqn_bit_identical() {
    let cases = load_oracle_cases();
    verify_rti_and_alpha(&cases);
}

fn load_chem_coupled_snapshot(
    cases: &HashMap<String, OracleCase>,
) -> (StarModel, Vec<f64>) {
    let c_coup = &cases["chem_coupled"];
    let ctrl = StarControls {
        do_burn: true,
        do_mix: true,
        mix_factor: 2.0,
        min_chem_eqn_scale: 1.0e-10,
        ..StarControls::default()
    };
    load_full_snapshot(c_coup, ctrl, false, true, false)
}

fn verify_chem_coupled(cases: &HashMap<String, OracleCase>) {
    let c_coup = &cases["chem_coupled"];
    let (m, x_scale) = load_chem_coupled_snapshot(cases);
    let nz = m.nz;
    let nv = m.layout.nvar(true);

    let mut sys = HenyeySystem::new(nz, nv, x_scale);
    for k in 0..nz {
        let res = try_do1_chem_eqns(&m, k, &mut sys);
        assert_result_ierr(c_coup, &format!("ierr_{k}"), &res);
        res.expect("chem_coupled");
        for j in 0..m.species {
            assert_zone_row_oracle(c_coup, &sys, k, m.layout.chem_var_index(j));
        }
    }
    c_coup.assert_all_outs_consumed("chem_coupled");
}

#[test]
fn test_oracle_chem_coupled_bit_identical() {
    let cases = load_oracle_cases();
    verify_chem_coupled(&cases);
}

fn verify_chem_op_split_and_xscale(cases: &HashMap<String, OracleCase>) {
    let (mut m, x_scale) = load_chem_coupled_snapshot(cases);
    let nz = m.nz;
    let nv = m.layout.nvar(true);

    // op_split_burn active at k=2: residual skips dxdt_nuc while Jacobian keeps do_burn
    let c_ops = &cases["chem_op_split_k3"];
    let mut sys_ops = HenyeySystem::new(nz, nv, x_scale.clone());
    let min_t = m.t[2] * 0.99;
    m.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.op_split_burn = true;
        __cfg.op_split_burn_min_t = min_t;
    }).unwrap();
    try_do1_chem_eqns(&m, 2, &mut sys_ops).expect("chem_op_split_k3");
    for j in 0..m.species {
        assert_zone_row_oracle(c_ops, &sys_ops, 2, m.layout.chem_var_index(j));
    }

    // NaN/+-Inf/-0.0 x_scale in do1_chem_eqns
    let c_nan = &cases["chem_nan_xscale_k2"];
    m.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.op_split_burn = false;
        __cfg.min_chem_eqn_scale = 0.25;
    }).unwrap();
    let mut x_scale_nan = x_scale;
    let vals = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 0.0];
    for (j, val) in vals.into_iter().enumerate() {
        x_scale_nan[nv + m.layout.chem_var_index(j)] = val;
    }
    let mut sys_nan = HenyeySystem::new(nz, nv, x_scale_nan);
    try_do1_chem_eqns(&m, 1, &mut sys_nan).expect("chem_nan_xscale_k2");
    for j in 0..5 {
        assert_zone_row_oracle(c_nan, &sys_nan, 1, m.layout.chem_var_index(j));
    }

    // set_xscale_info NaN/+-Inf/-0.0 (`solver_support.o:0xb3b0-0xb3be`: no abs on xa_start, #108)
    let c_xs = &cases["xscale_nan"];
    m.xh_start[m.layout.i_lnd] = f64::NAN;
    m.xh_start[m.layout.nvar_hydro + m.layout.i_lnd] = f64::INFINITY;
    m.xh_start[2 * m.layout.nvar_hydro + m.layout.i_lnd] = f64::NEG_INFINITY;
    m.xh_start[3 * m.layout.nvar_hydro + m.layout.i_lnd] = -0.0;
    m.lnd_start = vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0];
    let sp = m.species;
    m.xa_start[sp] = f64::NAN;
    m.xa_start[sp + 1] = f64::INFINITY;
    m.xa_start[sp + 2] = f64::NEG_INFINITY;
    m.xa_start[sp + 3] = -0.0;
    m.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.xa_scale = 1.0e-2;
    }).unwrap();
    let mut computed_scale = Vec::new();
    compute_x_scale_into(&m, true, &mut computed_scale);
    assert_case_out_int(c_xs, "ierr", 0);
    for k in 0..nz {
        assert_case_out_bits(
            c_xs,
            &format!("x_scale_lnd_{k}"),
            computed_scale[k * nv + m.layout.i_lnd],
        );
        assert_case_out_bits(
            c_xs,
            &format!("x_scale_xa_{k}"),
            computed_scale[nv + m.layout.chem_var_index(k)],
        );
    }

    for cid in ["chem_op_split_k3", "chem_nan_xscale_k2", "xscale_nan"] {
        cases[cid].assert_all_outs_consumed(cid);
    }
}

#[test]
fn test_oracle_chem_op_split_and_nan_xscale_bit_identical() {
    let cases = load_oracle_cases();
    verify_chem_op_split_and_xscale(&cases);
}

fn verify_temperature_and_rsp_lsurf(cases: &HashMap<String, OracleCase>) {
    let c_in = &cases["temp_cases"];
    let nz = 4;
    let nv = usize::try_from(c_in.ints["in:nvar"]).expect("nvar");
    let mut m = new_base_snapshot_model(nz, StarControls::default(), false);
    m.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.initial_mass = 1.0;
    }).unwrap();
    m.dt = 1.0e8;
    for k in 0..nz {
        m.lnd[k] = c_in.reals[&format!("in:lnd_{k}")];
        m.lnd_start[k] = m.lnd[k];
        m.rho[k] = c_in.reals[&format!("in:rho_{k}")];
        m.ln_t[k] = c_in.reals[&format!("in:lnT_{k}")];
        m.t[k] = c_in.reals[&format!("in:T_{k}")];
        m.ln_r[k] = c_in.reals[&format!("in:lnR_{k}")];
        m.r[k] = c_in.reals[&format!("in:r_{k}")];
        m.lum[k] = c_in.reals[&format!("in:L_{k}")];
        m.peos[k] = c_in.reals[&format!("in:Peos_{k}")];
        m.peos_start[k] = c_in.reals[&format!("in:Peos_start_{k}")];
        m.ln_peos[k] = c_in.reals[&format!("in:lnPeos_{k}")];
        m.ln_peos_ad[k] = StarAdOrder1::from_dlnd_dlnt_00(
            m.ln_peos[k],
            c_in.reals[&format!("in:chiRho_fp_{k}")],
            c_in.reals[&format!("in:chiT_fp_{k}")],
        );
        m.opacity[k] = c_in.reals[&format!("in:opacity_{k}")];
        m.d_opacity_dlnd[k] = c_in.reals[&format!("in:dop_dlnd_{k}")];
        m.d_opacity_dlnt[k] = c_in.reals[&format!("in:dop_dlnT_{k}")];
        m.energy_start[k] = c_in.reals[&format!("in:energy_start_{k}")];
        m.aux.rho_start[k] = c_in.reals[&format!("in:rho_start_{k}")];
        m.dm[k] = c_in.reals[&format!("in:dm_{k}")];
        m.dm_bar[k] = c_in.reals[&format!("in:dm_bar_{k}")];
        m.dq[k] = c_in.reals[&format!("in:dq_{k}")];
        m.m_grav[k] = c_in.reals[&format!("in:m_grav_{k}")];
        // The driver sets `m_grav_start(k) = m(k) = m_grav(k)` (lines 348-349
        // of `benchmarks/fortran_mesa/hydro_eqns_oracles/gen_hydro_eqns_oracles.f90`).
        m.aux.m_grav_start[k] = m.m_grav[k];
        m.gradt[k] = c_in.reals[&format!("in:gradT_{k}")];
        m.gradr[k] = c_in.reals[&format!("in:gradr_{k}")];
        m.gradt_ad[k] = load_ad_from_case(c_in, &format!("gradT_ad_{k}"));
        m.gradr_ad[k] = load_ad_from_case(c_in, &format!("gradr_ad_{k}"));
        m.ln_r_start[k] = m.ln_r[k];
        m.aux.r_start[k] = m.r[k];
    }
    let i_l = m.layout.i_equ_l;
    let x_scale = vec![1.0; nz * nv];

    let mut sys_std = HenyeySystem::new(nz, nv, x_scale.clone());
    let std_res = try_do1_temperature_eqn(&m, 2, &mut sys_std);
    let c_std = &cases["temp_dlnt_dm_std"];
    assert_result_ierr(c_std, "ierr", &std_res);
    std_res.expect("temp_dlnt_dm_std");
    assert_zone_row_oracle(c_std, &sys_std, 2, i_l);

    m.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.using_velocity_time_centering = true;
    }).unwrap();
    m.peos_start[1] = m.peos[1] * 0.98;
    m.peos_start[2] = m.peos[2] * 1.02;
    let mut sys_tc = HenyeySystem::new(nz, nv, x_scale.clone());
    do1_temperature_eqn(&m, 2, &mut sys_tc);
    assert_zone_row_oracle(&cases["temp_dlnt_dm_tc"], &sys_tc, 2, i_l);

    m.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn = true;
    }).unwrap();
    let mut sys_gt = HenyeySystem::new(nz, nv, x_scale.clone());
    do1_temperature_eqn(&m, 2, &mut sys_gt);
    assert_zone_row_oracle(&cases["temp_gradt"], &sys_gt, 2, i_l);
    m.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn = false;
    }).unwrap();

    m.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.use_dprad_dm_form_of_t_gradient_eqn = true;
        __cfg.use_flux_limiting_with_dprad_dm_form = false;
    }).unwrap();
    m.mixing_type[2] = MixingType::ConvectiveMixing;
    m.gradr[2] = 0.5;
    m.gradt[2] = 0.35;
    m.gradr_ad[2] = StarAdOrder1::constant(0.5);
    m.gradt_ad[2] = StarAdOrder1::constant(0.35);
    let mut sys_dp = HenyeySystem::new(nz, nv, x_scale.clone());
    do1_temperature_eqn(&m, 2, &mut sys_dp);
    assert_zone_row_oracle(&cases["temp_alt_dprad_plain"], &sys_dp, 2, i_l);

    m.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.use_flux_limiting_with_dprad_dm_form = true;
    }).unwrap();
    let mut sys_flx = HenyeySystem::new(nz, nv, x_scale.clone());
    do1_temperature_eqn(&m, 2, &mut sys_flx);
    let (flx_r, flx_lambda) = eval_alt_dlnt_dm_flux_limiter(&m, 2);
    let c_flx = &cases["temp_alt_dprad_flx"];
    assert_case_out_bits(c_flx, "flux_limit_R_2", flx_r);
    assert_case_out_bits(c_flx, "flux_limit_lambda_2", flx_lambda);
    assert_zone_row_oracle(c_flx, &sys_flx, 2, i_l);

    // RSP Lsurf BC edge cases (all-negative, leading NaN, Inf, all -0.0,
    // bad val + finite partials, finite val + bad partial)
    m.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.use_dprad_dm_form_of_t_gradient_eqn = false;
        __cfg.use_rsp_l_eqn_outer_bc = true;
        __cfg.rsp2.lsurf_factor = 1.25;
        __cfg.using_velocity_time_centering = false;
    }).unwrap();

    for (cid, l_start, expect_err) in [
        (
            "temp_rsp_lsurf_neg",
            vec![-2e33, -1e33, -5e32, -3e33],
            false,
        ),
        (
            "temp_rsp_lsurf_nan1",
            vec![f64::NAN, 2.5e33, 1.0e33, 0.5e33],
            false,
        ),
        (
            "temp_rsp_lsurf_inf_zero",
            vec![-0.0, 0.0, f64::NEG_INFINITY, f64::INFINITY],
            false,
        ),
        ("temp_rsp_lsurf_negzero", vec![-0.0, -0.0, -0.0, -0.0], true),
    ] {
        m.lum_start = l_start;
        let mut sys_rsp = HenyeySystem::new(nz, nv, x_scale.clone());
        let res = try_do1_temperature_eqn(&m, 0, &mut sys_rsp);
        assert_result_ierr(&cases[cid], "ierr", &res);
        assert_eq!(res.is_err(), expect_err, "{cid}: err={res:?}");
        assert_zone_row_oracle(&cases[cid], &sys_rsp, 0, i_l);
    }

    // Bad resid.val (NaN L[0]) + finite partials -> store_partials resets ierr = 0
    m.lum_start = vec![2.0e33, 1.0e33, 0.5e33, 0.25e33];
    m.lum[0] = f64::NAN;
    let mut sys_bad_val = HenyeySystem::new(nz, nv, x_scale.clone());
    let res_bad_val = try_do1_temperature_eqn(&m, 0, &mut sys_bad_val);
    let c_bad_val = &cases["temp_rsp_lsurf_bad_val_ok_partials"];
    assert_result_ierr(c_bad_val, "ierr", &res_bad_val);
    res_bad_val.expect("bad val with finite partials must succeed");
    assert_zone_row_oracle(c_bad_val, &sys_bad_val, 0, i_l);

    // Finite resid.val + bad partial (-Inf d_d00(i_lnT) from 4*T^4 overflow)
    // -> store_partials catches d_d00 and returns MicrophysicsError (ierr = -1)
    m.r[0] = 1.0;
    m.ln_r[0] = 0.0;
    m.lum_start = vec![1.0e305; 4];
    m.lum[0] = 0.0;
    m.ln_t[0] = 177.2;
    m.t[0] = spyres_math::exp(177.2);
    let mut sys_bad_part = HenyeySystem::new(nz, nv, x_scale);
    let res_bad_part = try_do1_temperature_eqn(&m, 0, &mut sys_bad_part);
    let c_bad_part = &cases["temp_rsp_lsurf_ok_val_bad_partials"];
    assert_result_ierr(c_bad_part, "ierr", &res_bad_part);
    assert!(matches!(res_bad_part, Err(StarError::MicrophysicsError(_))));
    assert_zone_row_oracle(c_bad_part, &sys_bad_part, 0, i_l);

    for cid in [
        "temp_cases",
        "temp_dlnt_dm_std",
        "temp_dlnt_dm_tc",
        "temp_gradt",
        "temp_alt_dprad_plain",
        "temp_alt_dprad_flx",
        "temp_rsp_lsurf_neg",
        "temp_rsp_lsurf_nan1",
        "temp_rsp_lsurf_inf_zero",
        "temp_rsp_lsurf_negzero",
        "temp_rsp_lsurf_bad_val_ok_partials",
        "temp_rsp_lsurf_ok_val_bad_partials",
    ] {
        cases[cid].assert_all_outs_consumed(cid);
    }
}

#[test]
fn test_oracle_temperature_and_rsp_lsurf_bit_identical() {
    let cases = load_oracle_cases();
    verify_temperature_and_rsp_lsurf(&cases);
}

fn load_mom_vflag_snapshot(
    cases: &HashMap<String, OracleCase>,
) -> (StarModel, Vec<f64>, StarControls) {
    let c_mv = &cases["mom_vflag"];
    let ctrl_v = StarControls {
        v_flag: true,
        drag_coefficient: 0.35,
        min_q_for_drag: 0.0,
        velocity_logt_lower_bound: 5.0,
        mlt_pturb_factor: 0.7,
        use_pvsc_art_visc: true,
        pvsc_cq: 2.0,
        ..StarControls::default()
    };
    let (mut mv, xv) =
        load_full_snapshot(c_mv, ctrl_v.clone(), false, false, false);
    mv.ln_t_old[2] = 4.5 * spyres_const::LN10;
    (mv, xv, ctrl_v)
}

fn verify_momentum_vflag_and_drag(cases: &HashMap<String, OracleCase>) {
    let c_mv = &cases["mom_vflag"];
    let (mut mv, xv, _) = load_mom_vflag_snapshot(cases);
    let mut sys_v = HenyeySystem::new(mv.nz, mv.layout.nvar(false), xv.clone());
    do1_momentum_eqn(&mut mv, 1, &mut sys_v);
    assert_case_out_bits(c_mv, "dvdt_drag_1", mv.aux.dvdt_drag[1]);
    assert_zone_row_oracle(c_mv, &sys_v, 1, mv.layout.i_dv_dt);
    let ptot_mom = calc_ptot_ad_tw(&mv, 1, false).expect("calc_ptot_ad_tw");
    let ptot_skip_mlt =
        calc_ptot_cell_ad(&mv, 1, false, true).expect("calc_ptot_cell_ad");
    assert_eq!(ptot_mom.val.to_bits(), ptot_skip_mlt.val.to_bits());
    assert_eq!(
        ptot_mom.d1.map(f64::to_bits),
        ptot_skip_mlt.d1.map(f64::to_bits)
    );
    let mut sys_asm = HenyeySystem::new(0, 0, Vec::new());
    assemble_henyey_system(&mut mv, false, &mut sys_asm)
        .expect("assemble mom_vflag");
    assert_case_out_bits(c_mv, "dvdt_drag_1", mv.aux.dvdt_drag[1]);
    do1_momentum_eqn(&mut mv, 2, &mut sys_v);
    let c_lf = &cases["mom_vflag_local_false"];
    assert_case_out_bits(c_lf, "dvdt_drag_2", mv.aux.dvdt_drag[2]);
    assert_eq!(
        mv.aux.dvdt_drag[2].to_bits(),
        dvdt_drag_value(&mv, 2).to_bits()
    );
    assert_zone_row_oracle(c_lf, &sys_v, 2, mv.layout.i_dv_dt);

    // #933: surface momentum BC fixed Psurf updates dvdt_drag[0]
    mv.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.use_fixed_psurf_outer_bc = true;
        __cfg.fixed_psurf = 1.0e5;
    }).unwrap();
    let mut sys_s = HenyeySystem::new(mv.nz, mv.layout.nvar(false), xv);
    let s_res = do_surf_bc_eqns(&mut mv, &mut sys_s);
    let c_ps = &cases["mom_surf_psurf_drag"];
    assert_result_ierr(c_ps, "ierr", &s_res);
    s_res.expect("surf momentum BC");
    assert_case_out_bits(c_ps, "dvdt_drag_0", mv.aux.dvdt_drag[0]);
    assert_zone_row_oracle(c_ps, &sys_s, 0, mv.layout.i_dv_dt);

    for cid in ["mom_vflag", "mom_vflag_local_false", "mom_surf_psurf_drag"] {
        cases[cid].assert_all_outs_consumed(cid);
    }
}

#[test]
fn test_oracle_momentum_vflag_and_surf_drag_bit_identical() {
    let cases = load_oracle_cases();
    verify_momentum_vflag_and_drag(&cases);
}

fn verify_momentum_radius(cases: &HashMap<String, OracleCase>) {
    let (mv, xv, _) = load_mom_vflag_snapshot(cases);
    let mut sys_v = HenyeySystem::new(mv.nz, mv.layout.nvar(false), xv);
    do1_radius_eqn(&mv, 1, &mut sys_v).expect("radius eqn");
    let c_rad = &cases["mom_radius_eqn"];
    assert_zone_row_oracle(
        c_rad,
        &sys_v,
        1,
        mv.layout.i_dlnr_dt.expect("i_dlnr_dt"),
    );
    c_rad.assert_all_outs_consumed("mom_radius_eqn");
}

#[test]
fn test_oracle_momentum_radius_eqn_bit_identical() {
    let cases = load_oracle_cases();
    verify_momentum_radius(&cases);
}

fn verify_riemann_uface_and_edges(cases: &HashMap<String, OracleCase>) {
    // 2. u_flag Riemann momentum & negative mlt_vc_old (#885, #108)
    let c_ur = &cases["riemann_uface_and_eqns"];
    let ctrl_u = StarControls {
        u_flag: true,
        using_velocity_time_centering: true,
        include_p_in_velocity_time_centering: true,
        p_theta_for_velocity_time_centering: 0.5,
        mlt_pturb_factor: 0.7,
        ..StarControls::default()
    };
    let (mut mu, xu) = load_full_snapshot(c_ur, ctrl_u, false, false, true);
    let ptot =
        calc_ptot_cell_ad(&mu, 1, false, false).expect("calc_ptot_cell_ad");
    assert_ad_oracle(&cases["riemann_ptot_neg_vc"], "ptot", ptot);

    let uface_res = do_uface_and_pface(&mut mu);
    assert_result_ierr(c_ur, "uface_ierr", &uface_res);
    uface_res.expect("do_uface_and_pface");
    for k in 0..mu.nz {
        assert_ad_oracle(c_ur, &format!("u_face_{k}"), mu.aux.u_face_ad[k]);
        assert_ad_oracle(c_ur, &format!("P_face_{k}"), mu.aux.p_face_ad[k]);
    }
    let mut sys_u = HenyeySystem::new(mu.nz, mu.layout.nvar(false), xu.clone());
    do1_riemann_momentum_eqn(&mu, 1, &mut sys_u)
        .expect("do1_riemann_momentum_eqn");
    assert_zone_row_oracle(c_ur, &sys_u, 1, mu.layout.i_dv_dt);
    let p_bc = StarAdOrder1::constant(mu.peos[0]);
    do_surf_riemann_dudt_eqn(&mu, p_bc, &mut sys_u)
        .expect("do_surf_riemann_dudt_eqn");
    assert_zone_row_oracle(c_ur, &sys_u, 0, mu.layout.i_dv_dt);

    // Riemann scal maxsd(abs(u_start), csound_start) edges (-0.0, NaN, -Inf)
    mu.u_start[1] = -0.0;
    mu.aux.csound_start[1] = 0.0;
    let mut sys_nz =
        HenyeySystem::new(mu.nz, mu.layout.nvar(false), xu.clone());
    let c_nz = &cases["riemann_edge_ustart"];
    let res_nz = try_do1_riemann_momentum_eqn(&mu, 1, None, &mut sys_nz);
    assert_result_ierr(c_nz, "ierr_nz", &res_nz);
    res_nz.expect("riemann -0.0 u_start");
    assert_zone_row_oracle(c_nz, &sys_nz, 1, mu.layout.i_dv_dt);

    mu.u_start[2] = f64::NAN;
    let mut sys_nan =
        HenyeySystem::new(mu.nz, mu.layout.nvar(false), xu.clone());
    let c_nan = &cases["riemann_nan_ustart"];
    let res_nan = try_do1_riemann_momentum_eqn(&mu, 2, None, &mut sys_nan);
    assert_result_ierr(c_nan, "ierr", &res_nan);
    let err_nan = res_nan.expect_err("NaN scal -> MicrophysicsError");
    assert!(matches!(err_nan, StarError::MicrophysicsError(_)));
    assert_zone_row_oracle(c_nan, &sys_nan, 2, mu.layout.i_dv_dt);

    mu.u_start[3] = f64::NEG_INFINITY;
    let mut sys_inf = HenyeySystem::new(mu.nz, mu.layout.nvar(false), xu);
    let c_inf = &cases["riemann_neginf_ustart"];
    let res_inf = try_do1_riemann_momentum_eqn(&mu, 3, None, &mut sys_inf);
    assert_result_ierr(c_inf, "ierr", &res_inf);
    let err_inf = res_inf
        .expect_err("NegInf u_start produces NaN scal -> MicrophysicsError");
    assert!(matches!(err_inf, StarError::MicrophysicsError(_)));
    assert_zone_row_oracle(c_inf, &sys_inf, 3, mu.layout.i_dv_dt);

    for cid in [
        "riemann_ptot_neg_vc",
        "riemann_uface_and_eqns",
        "riemann_edge_ustart",
        "riemann_nan_ustart",
        "riemann_neginf_ustart",
    ] {
        cases[cid].assert_all_outs_consumed(cid);
    }
}

#[test]
fn test_oracle_riemann_uface_pface_and_edges_bit_identical() {
    let cases = load_oracle_cases();
    verify_riemann_uface_and_edges(&cases);
}

fn load_energy_vflag_simple_pdv_snapshot(
    cases: &HashMap<String, OracleCase>,
) -> (StarModel, Vec<f64>) {
    let c_v = &cases["energy_vflag_simple_pdv"];
    let ctrl_v = StarControls {
        v_flag: true,
        using_velocity_time_centering: true,
        include_p_in_velocity_time_centering: true,
        include_l_in_velocity_time_centering: true,
        use_p_d_1_div_rho_form_of_work_when_time_centering_velocity: true,
        mlt_pturb_factor: 0.7,
        use_pvsc_art_visc: true,
        pvsc_cq: 2.0,
        dedt_eqn_r_scale: 2.0,
        energy_eqn_option: EnergyEqnOption::Dedt,
        ..StarControls::default()
    };
    load_full_snapshot(c_v, ctrl_v, false, false, false)
}

fn verify_energy_vflag_simple_pdv_and_scal(
    cases: &HashMap<String, OracleCase>,
) {
    let c_v = &cases["energy_vflag_simple_pdv"];
    let (mut mv, xv) = load_energy_vflag_simple_pdv_snapshot(cases);
    assert_case_out_bits(
        c_v,
        "scal_1",
        set_energy_eqn_scal(&mv, 1).expect("scal"),
    );
    let mut sys_v = HenyeySystem::new(mv.nz, mv.layout.nvar(false), xv);
    let res_v = do1_energy_eqn_with_ergs_error(&mv, 1, false, &mut sys_v);
    assert_result_ierr(c_v, "ierr", &res_v);
    let ergs_err = res_v.expect("v_flag simple_PdV");
    assert_case_out_bits(c_v, "ergs_error_1", ergs_err);
    assert_zone_row_oracle(c_v, &sys_v, 1, mv.layout.i_dlne_dt);

    for (cid, rscale) in [
        ("energy_scal_nan_rscale", f64::NAN),
        ("energy_scal_posinf_rscale", f64::INFINITY),
        ("energy_scal_neginf_rscale", f64::NEG_INFINITY),
        ("energy_scal_negzero_rscale", -0.0),
    ] {
        mv.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
            __cfg.dedt_eqn_r_scale = rscale;
        }).unwrap();
        assert_case_out_bits(
            &cases[cid],
            "scal_1",
            set_energy_eqn_scal(&mv, 1).expect(cid),
        );
    }

    for cid in [
        "energy_vflag_simple_pdv",
        "energy_scal_nan_rscale",
        "energy_scal_posinf_rscale",
        "energy_scal_neginf_rscale",
        "energy_scal_negzero_rscale",
    ] {
        cases[cid].assert_all_outs_consumed(cid);
    }
}

#[test]
fn test_oracle_energy_vflag_simple_pdv_and_scal_edges_bit_identical() {
    let cases = load_oracle_cases();
    verify_energy_vflag_simple_pdv_and_scal(&cases);
}

fn verify_energy_uflag_eps_grav_and_rti(cases: &HashMap<String, OracleCase>) {
    // 2. u_flag + simple_PdV (#623.3)
    let c_u = &cases["energy_uflag_simple_pdv"];
    let ctrl_u = StarControls {
        u_flag: true,
        using_velocity_time_centering: true,
        include_p_in_velocity_time_centering: true,
        use_p_d_1_div_rho_form_of_work_when_time_centering_velocity: true,
        ..StarControls::default()
    };
    let (mu, xu) = load_full_snapshot(c_u, ctrl_u, false, false, false);
    let mut sys_u = HenyeySystem::new(mu.nz, mu.layout.nvar(false), xu);
    let res_u = do1_energy_eqn(&mu, 1, false, &mut sys_u);
    assert_result_ierr(c_u, "ierr", &res_u);
    res_u.expect("u_flag simple_PdV");
    assert_zone_row_oracle(c_u, &sys_u, 1, mu.layout.i_dlne_dt);
    let (w_surf_u, _) = eval_surface_and_center_work(&mu)
        .expect("eval_surface_and_center_work");
    assert!(w_surf_u.is_finite());

    // 3. hydrostatic eps_grav_form (#623.1 -dwork_dm)
    let c_eg = &cases["energy_hydrostatic_eps_grav"];
    let (mut meg, xeg) = load_full_snapshot(
        c_eg,
        StarControls {
            energy_eqn_option: EnergyEqnOption::EpsGrav,
            use_time_centered_eps_grav: false,
            include_composition_in_eps_grav: false,
            ..StarControls::default()
        },
        false,
        false,
        false,
    );
    eval_eps_grav(&mut meg).expect("eval_eps_grav");
    let mut sys_eg = HenyeySystem::new(meg.nz, meg.layout.nvar(false), xeg);
    let res_eg = do1_energy_eqn(&meg, 1, false, &mut sys_eg);
    assert_result_ierr(c_eg, "ierr", &res_eg);
    res_eg.expect("hydro eps_grav");
    let (dwork_dm_1, _) = eval_v_flag_dwork_dm_ad(&meg, 1, true, false)
        .expect("eval_v_flag_dwork_dm_ad");
    assert_case_out_bits(c_eg, "dwork_dm_1", dwork_dm_1.val);
    assert_zone_row_oracle(c_eg, &sys_eg, 1, meg.layout.i_dlne_dt);

    // 4. RTI_diffusion emin_start minsd (#108 NaN/+Inf/-0.0)
    let c_rti = &cases["energy_rti_emin_nan"];
    let (mut m_rti, _) = load_full_snapshot(
        c_rti,
        StarControls {
            v_flag: true,
            rti_flag: true,
            dedt_rti_diffusion_factor: 1.0,
            energy_eqn_option: EnergyEqnOption::Dedt,
            ..StarControls::default()
        },
        true,
        false,
        false,
    );
    m_rti.aux.alpha_rti = vec![0.1, 0.2, 0.1, 0.05];
    m_rti.aux.sig_rti = vec![0.0, 1.0e20, 2.0e20, 1.0e20];
    m_rti.aux.dxh_alpha_rti = vec![0.0; 4];
    m_rti.aux.alpha_rti_start = vec![0.0; 4];
    m_rti.aux.dpdr_drhodr_info = vec![0.0; 4];
    m_rti.aux.source_plus_alpha_rti = vec![0.0; 4];
    m_rti.aux.source_minus_alpha_rti = vec![0.0; 4];
    m_rti.pack_xh();
    m_rti.xh_start.clone_from(&m_rti.xh);
    let rti_floor = 0.5 * m_rti.energy_start[1];
    m_rti.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.rti_energy_floor = rti_floor;
    }).unwrap();
    m_rti.energy_start[2] = f64::NAN;
    let mut sys_rti = HenyeySystem::new(0, 0, Vec::new());
    let res_rti = assemble_henyey_system(&mut m_rti, false, &mut sys_rti);
    assert_result_ierr(c_rti, "ierr", &res_rti);
    res_rti.expect("energy_rti_emin_nan");
    assert_case_out_bits(c_rti, "dedt_RTI_1", m_rti.aux.dedt_rti[1]);
    assert_zone_row_oracle(c_rti, &sys_rti, 1, m_rti.layout.i_dlne_dt);
    for (cid, val) in [
        ("energy_rti_emin_posinf", f64::INFINITY),
        ("energy_rti_emin_negzero", -0.0),
    ] {
        m_rti.energy_start[2] = val;
        assemble_henyey_system(&mut m_rti, false, &mut sys_rti).expect(cid);
        assert_case_out_bits(&cases[cid], "dedt_RTI_1", m_rti.aux.dedt_rti[1]);
    }

    for cid in [
        "energy_uflag_simple_pdv",
        "energy_hydrostatic_eps_grav",
        "energy_rti_emin_nan",
        "energy_rti_emin_posinf",
        "energy_rti_emin_negzero",
    ] {
        cases[cid].assert_all_outs_consumed(cid);
    }
}

#[test]
fn test_oracle_energy_uflag_eps_grav_and_rti_bit_identical() {
    let cases = load_oracle_cases();
    verify_energy_uflag_eps_grav_and_rti(&cases);
}

fn verify_tdc_viscosity(cases: &HashMap<String, OracleCase>) {
    // 5. TDC viscosity Eq_div_w, Uq_face, Uq_dm_cell
    let c_tdc = &cases["tdc_visc_vflag"];
    let (mut m_tdc, _) = load_full_snapshot(
        c_tdc,
        StarControls {
            v_flag: true,
            using_velocity_time_centering: true,
            mlt_option: MltOption::Tdc,
            tdc_alpha_m: 0.5,
            tdc_include_eturb_in_energy_equation: true,
            ..StarControls::default()
        },
        false,
        false,
        false,
    );
    let (eq_face, eq_out) = compute_tdc_eq_div_w_face(&m_tdc, 1).expect("tdc");
    let uq_face = compute_tdc_uq_face(&m_tdc, 1).expect("tdc");
    assert_case_out_int(c_tdc, "ierr", 0);
    assert_ad_oracle(c_tdc, "eq_div_w_1", eq_face);
    assert_ad_oracle(c_tdc, "uq_face_1", uq_face);
    assert_case_out_bits(c_tdc, "Eq_1", eq_out.val);
    assert_case_out_bits(c_tdc, "Uq_1", uq_face.val);

    m_tdc.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.v_flag = false;
        __cfg.u_flag = true;
    }).unwrap();
    m_tdc.u = m_tdc.v.clone();
    m_tdc.u_start = m_tdc.v_start.clone();
    assert_ad_oracle(
        &cases["tdc_visc_uflag"],
        "uq_dm_1",
        compute_tdc_uq_dm_cell(&m_tdc, 1).expect("tdc"),
    );

    for cid in ["tdc_visc_vflag", "tdc_visc_uflag"] {
        cases[cid].assert_all_outs_consumed(cid);
    }
}

#[test]
fn test_oracle_tdc_viscosity_bit_identical() {
    let cases = load_oracle_cases();
    verify_tdc_viscosity(&cases);
}

fn verify_eps_grav(cases: &HashMap<String, OracleCase>) {
    // 6. eps_grav std uncentered, time-centered, lnS, PC blend, factor=0
    let c_eg_std = &cases["eps_grav_std_uncentered"];
    let (mut m_g, _) = load_full_snapshot(
        c_eg_std,
        StarControls {
            energy_eqn_option: EnergyEqnOption::EpsGrav,
            include_composition_in_eps_grav: true,
            use_time_centered_eps_grav: false,
            ..StarControls::default()
        },
        false,
        false,
        true,
    );
    eval_eps_grav(&mut m_g).expect("eps_grav std");
    assert_ad_oracle(c_eg_std, "eg_1", m_g.eps_grav_ad[1]);
    assert_case_out_bits(
        c_eg_std,
        "deg_dx0_1",
        m_g.aux.d_eps_grav_dx[m_g.species],
    );
    assert_case_out_bits(
        c_eg_std,
        "deg_dx2_1",
        m_g.aux.d_eps_grav_dx[m_g.species + 2],
    );

    m_g.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.use_time_centered_eps_grav = true;
    }).unwrap();
    eval_eps_grav(&mut m_g).expect("eps_grav tc");
    assert_ad_oracle(&cases["eps_grav_std_tc"], "eg_1", m_g.eps_grav_ad[1]);

    m_g.aux.eos_frac_pc[1] = 1.0;
    m_g.gam_start[1] = m_g.controls.gamma_ln_s_eps_grav_full_on + 5.0;
    eval_eps_grav(&mut m_g).expect("eps_grav lns");
    assert_ad_oracle(&cases["eps_grav_lns"], "eg_1", m_g.eps_grav_ad[1]);

    m_g.gam_start[1] = 0.5
        * (m_g.controls.gamma_ln_s_eps_grav_full_off
            + m_g.controls.gamma_ln_s_eps_grav_full_on);
    eval_eps_grav(&mut m_g).expect("eps_grav pc blend");
    assert_ad_oracle(&cases["eps_grav_pc_blend"], "eg_1", m_g.eps_grav_ad[1]);

    m_g.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.eps_grav_factor = 0.0;
    }).unwrap();
    eval_eps_grav(&mut m_g).expect("eps_grav factor 0");
    assert_ad_oracle(
        &cases["eps_grav_zero_factor"],
        "eg_1",
        m_g.eps_grav_ad[1],
    );

    for cid in [
        "eps_grav_std_uncentered",
        "eps_grav_std_tc",
        "eps_grav_lns",
        "eps_grav_pc_blend",
        "eps_grav_zero_factor",
    ] {
        cases[cid].assert_all_outs_consumed(cid);
    }
}

#[test]
fn test_oracle_eps_grav_bit_identical() {
    let cases = load_oracle_cases();
    verify_eps_grav(&cases);
}

fn verify_hydro_eqns_surf_bc_and_uflag(cases: &HashMap<String, OracleCase>) {
    // 7. eval_henyey_equations_into end-to-end with u_flag (#622.6)
    let c_eq_u = &cases["eqns_eval_equ_uflag"];
    let (mut m_eq_u, _) = load_full_snapshot(
        c_eq_u,
        StarControls {
            u_flag: true,
            energy_eqn_option: EnergyEqnOption::Dedt,
            ..StarControls::default()
        },
        false,
        false,
        true,
    );
    m_eq_u.aux.need_to_setvars = false;
    m_eq_u.aux.p_face_start.fill(-1.0);
    m_eq_u.aux.u_face_start.fill(0.0);
    eval_surf_bc(&mut m_eq_u).expect("eval_surf_bc uflag");
    let mut sys_eq_u = HenyeySystem::new(0, 0, Vec::new());
    let eq_u_res =
        eval_henyey_equations_into(&mut m_eq_u, false, &mut sys_eq_u);
    assert_result_ierr(c_eq_u, "ierr", &eq_u_res);
    eq_u_res.expect("eval_henyey_equations_into u_flag");
    assert_case_out_bits(
        c_eq_u,
        "P_surf",
        spyres_math::exp(m_eq_u.surf_pt.ln_p),
    );
    assert_case_out_bits(
        c_eq_u,
        "T_surf",
        spyres_math::exp(m_eq_u.surf_pt.ln_t),
    );
    assert_zone_row_oracle(c_eq_u, &sys_eq_u, 0, m_eq_u.layout.i_dv_dt);
    assert_zone_row_oracle(c_eq_u, &sys_eq_u, 0, m_eq_u.layout.i_equ_l);
    assert_zone_row_oracle(c_eq_u, &sys_eq_u, 1, m_eq_u.layout.i_dv_dt);
    assert_zone_row_oracle(c_eq_u, &sys_eq_u, 1, m_eq_u.layout.i_dlne_dt);

    // 8. set_Tsurf_BC max_real_self(1.0, lnT1) Heaviside at lnT(0) == 1.0
    let c_ts = &cases["eqns_tsurf_lnt_eq_1"];
    let (mut m_ts, _) =
        load_full_snapshot(c_ts, StarControls::default(), false, false, true);
    let mut sys_ts = HenyeySystem::new(0, 0, Vec::new());
    eval_surf_bc(&mut m_ts).expect("eval_surf_bc tsurf");
    let ts_res = assemble_henyey_system(&mut m_ts, false, &mut sys_ts);
    assert_result_ierr(c_ts, "ierr", &ts_res);
    ts_res.expect("eqns_tsurf_lnt_eq_1");
    assert_case_out_bits(c_ts, "P_surf", spyres_math::exp(m_ts.surf_pt.ln_p));
    assert_case_out_bits(c_ts, "T_surf", spyres_math::exp(m_ts.surf_pt.ln_t));
    assert_zone_row_oracle(c_ts, &sys_ts, 0, m_ts.layout.i_equ_l);

    // 9. set_Psurf_BC max_real_self(1.0, lnP1) at 1.0, NaN, -0.0, +Inf, -Inf
    let c_ps1 = &cases["eqns_psurf_lnp_eq_1"];
    let (mut m_ps, _) =
        load_full_snapshot(c_ps1, StarControls::default(), false, false, true);
    eval_surf_bc(&mut m_ps).expect("eval_surf_bc psurf");
    assert_case_out_bits(c_ps1, "P_surf", spyres_math::exp(m_ps.surf_pt.ln_p));
    assert_case_out_bits(c_ps1, "T_surf", spyres_math::exp(m_ps.surf_pt.ln_t));
    for (cid, lnp) in [
        ("eqns_psurf_lnp_eq_1", 1.0),
        ("eqns_psurf_lnp_nan", f64::NAN),
        ("eqns_psurf_lnp_negzero", -0.0),
        ("eqns_psurf_lnp_posinf", f64::INFINITY),
        ("eqns_psurf_lnp_neginf", f64::NEG_INFINITY),
    ] {
        m_ps.ln_peos_ad[0].val = lnp;
        let mut sys_ps = HenyeySystem::new(0, 0, Vec::new());
        assemble_henyey_system(&mut m_ps, false, &mut sys_ps).expect(cid);
        assert_zone_row_oracle(&cases[cid], &sys_ps, 0, m_ps.layout.i_dv_dt);
    }

    for cid in [
        "eqns_eval_equ_uflag",
        "eqns_tsurf_lnt_eq_1",
        "eqns_psurf_lnp_eq_1",
        "eqns_psurf_lnp_nan",
        "eqns_psurf_lnp_negzero",
        "eqns_psurf_lnp_posinf",
        "eqns_psurf_lnp_neginf",
    ] {
        cases[cid].assert_all_outs_consumed(cid);
    }
}

#[test]
fn test_oracle_hydro_eqns_surf_bc_and_uflag_bit_identical() {
    let cases = load_oracle_cases();
    verify_hydro_eqns_surf_bc_and_uflag(&cases);
}

#[test]
fn test_oracle_all_tsv_out_rows_consumed() {
    let cases = load_oracle_cases();
    verify_rti_and_alpha(&cases);
    verify_chem_coupled(&cases);
    verify_chem_op_split_and_xscale(&cases);
    verify_temperature_and_rsp_lsurf(&cases);
    verify_momentum_vflag_and_drag(&cases);
    verify_momentum_radius(&cases);
    verify_riemann_uface_and_edges(&cases);
    verify_energy_vflag_simple_pdv_and_scal(&cases);
    verify_energy_uflag_eps_grav_and_rti(&cases);
    verify_tdc_viscosity(&cases);
    verify_eps_grav(&cases);
    verify_hydro_eqns_surf_bc_and_uflag(&cases);
    for (cid, case) in &cases {
        case.assert_all_outs_consumed(cid);
    }
}

#[test]
fn test_wave2_hydro_validation_guards_and_clean_deferrals() {
    let cases = load_oracle_cases();
    let (mut m, x_scale) = load_full_snapshot(
        &cases["mom_vflag"],
        StarControls {
            v_flag: true,
            ..StarControls::default()
        },
        false,
        false,
        false,
    );

    // #720: missing ln_t_old returns explicit InvalidInput instead of silent fallback
    m.ln_t_old.clear();
    let mut sys = HenyeySystem::new(m.nz, m.layout.nvar(false), x_scale);
    let err_lnt = try_do1_momentum_eqn(&mut m, 1, &mut sys)
        .expect_err("short ln_t_old must error");
    assert!(matches!(err_lnt, StarError::InvalidInput(_)));

    // #622 / #637: u_flag + use_mass_corrections rejects in eval_henyey_equations_into
    let (mut mu, xu) = load_full_snapshot(
        &cases["riemann_uface_and_eqns"],
        StarControls {
            u_flag: true,
            use_mass_corrections: true,
            ..StarControls::default()
        },
        false,
        false,
        true,
    );
    mu.aux.need_to_setvars = false;
    let mut sys_u = HenyeySystem::new(mu.nz, mu.layout.nvar(false), xu);
    let err_mc = eval_henyey_equations_into(&mut mu, false, &mut sys_u)
        .expect_err("u_flag + use_mass_corrections must fail");
    assert!(matches!(err_mc, StarError::InvalidInput(_)));

    // #637: Riemann momentum rejects use_other_momentum and use_other_momentum_implicit
    mu.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.use_mass_corrections = false;
        __cfg.use_other_momentum = true;
    }).unwrap();
    let err_om = try_do1_riemann_momentum_eqn(&mu, 1, None, &mut sys_u)
        .expect_err("Riemann + use_other_momentum");
    assert!(matches!(err_om, StarError::InvalidInput(_)));
    mu.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.use_other_momentum = false;
        __cfg.use_other_momentum_implicit = true;
    }).unwrap();
    let err_omi = try_do1_riemann_momentum_eqn(&mu, 1, None, &mut sys_u)
        .expect_err("Riemann + use_other_momentum_implicit");
    assert!(matches!(err_omi, StarError::InvalidInput(_)));

    // #743: RTI_flag = false returns BEFORE resizing/zeroing eta_rti; !u_flag checks v len
    let mut m_rti = new_base_snapshot_model(4, StarControls::default(), false);
    m_rti.aux.eta_rti = vec![42.0; 4];
    set_rti_mixing_info(&mut m_rti).expect("RTI_flag=false early return");
    assert_eq!(m_rti.aux.eta_rti, vec![42.0; 4]);

    m_rti.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.rti_flag = true;
        __cfg.rti_c = 0.08;
    }).unwrap();
    m_rti.v.clear();
    let err_v = set_rti_mixing_info(&mut m_rti)
        .expect_err("short v under !u_flag must error");
    assert!(matches!(err_v, StarError::InvalidInput(_)));

    // RTI_C_X_factor != 0 before the first do_report reads an unset
    // s% surface_h1 (star/private/mix_info.f90:2010, report.f90:260; #169).
    m_rti.v = vec![0.0; 4];
    m_rti.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.rti_c_x_factor = 0.1;
    }).unwrap();
    m_rti.aux.report_surface_h1 = None;
    let err_h1 = set_rti_mixing_info(&mut m_rti)
        .expect_err("RTI_C_X_factor != 0 before the first report");
    assert!(err_h1.to_string().contains("surface_h1"));
}

#[test]
fn test_wave2_hydro_bad_num_and_store_partials_error_semantics() {
    let cases = load_oracle_cases();

    // Item 1: hydro_energy check_dequ (`save_eqn_dxa_partials` resets `ierr = 0`).
    let (mut m_en, x_en) = load_chem_coupled_snapshot(&cases);
    let sp = m_en.species;
    let nv_en = m_en.layout.nvar(true);
    m_en.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.energy_eqn_option = EnergyEqnOption::Dedt;
        __cfg.dxdt_nuc_factor = 1.0;
    }).unwrap();
    m_en.d_epsnuc_dx[sp] = f64::from_bits(0x7FF8_0000_0000_0000);
    m_en.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
    }).unwrap();
    let mut sys_en = HenyeySystem::new(m_en.nz, nv_en, x_en.clone());
    do1_energy_eqn(&m_en, 1, true, &mut sys_en).expect(
        "check_dequ with !stop_for_bad_nums stores partial and returns Ok",
    );
    assert_eq!(
        sys_en.dblk[nv_en * nv_en
            + m_en.layout.i_dlne_dt * nv_en
            + m_en.layout.chem_var_index(0)]
        .to_bits(),
        0x7FF8_0000_0000_0000
    );
    m_en.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    let mut sys_en_fatal = HenyeySystem::new(m_en.nz, nv_en, x_en);
    let err_en = do1_energy_eqn(&m_en, 1, true, &mut sys_en_fatal)
        .expect_err("check_dequ with stop_for_bad_nums must abort fatally");
    assert!(!err_en.is_retriable());

    // Item 2: do1_chem_eqns (`checking = .false.`, bad residual fatal only with stop_for_bad_nums).
    let (mut m_ch, x_ch) = load_chem_coupled_snapshot(&cases);
    let nv_ch = m_ch.layout.nvar(true);
    m_ch.d_dxdt_nuc_dx[sp * sp] = f64::NAN;
    for stop in [false, true] {
        m_ch.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
            __cfg.stop_for_bad_nums = stop;
        }).unwrap();
        let mut sys_ch = HenyeySystem::new(m_ch.nz, nv_ch, x_ch.clone());
        try_do1_chem_eqns(&m_ch, 1, &mut sys_ch).expect(
            "chem check_dequ is dead upstream (hydro_chem_eqns.f90:72)",
        );
    }
    m_ch.d_dxdt_nuc_dx[sp * sp] = 0.0;
    m_ch.xa[sp] = f64::from_bits(0x7FF8_0000_0000_0000);
    m_ch.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
    }).unwrap();
    let mut sys_ch_nan = HenyeySystem::new(m_ch.nz, nv_ch, x_ch.clone());
    try_do1_chem_eqns(&m_ch, 1, &mut sys_ch_nan)
        .expect("chem bad residual without stop_for_bad_nums returns Ok");
    assert_eq!(
        sys_ch_nan.equ[nv_ch + m_ch.layout.chem_var_index(0)].to_bits(),
        0x7FF8_0000_0000_0000
    );
    m_ch.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    let mut sys_ch_fatal = HenyeySystem::new(m_ch.nz, nv_ch, x_ch);
    let err_ch = try_do1_chem_eqns(&m_ch, 1, &mut sys_ch_fatal)
        .expect_err("chem bad residual with stop_for_bad_nums aborts fatally");
    assert!(!err_ch.is_retriable());

    // Item 3a: momentum bad residual is unconditionally fatal (`hydro_momentum.f90:156-160`).
    let (mut mv, xv, _) = load_mom_vflag_snapshot(&cases);
    mv.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
    }).unwrap();
    mv.m_grav[1] = f64::NAN;
    let mut sys_mv = HenyeySystem::new(mv.nz, mv.layout.nvar(false), xv);
    let err_mv = try_do1_momentum_eqn(&mut mv, 1, &mut sys_mv)
        .expect_err("momentum bad residual is unconditionally fatal");
    assert!(!err_mv.is_retriable());

    // Items 3b & 4: temperature equation + store_partials error contracts.
    let c_in = &cases["temp_cases"];
    let nz_t = 4;
    let nv_t = usize::try_from(c_in.ints["in:nvar"]).expect("nvar");
    let mut mt = new_base_snapshot_model(nz_t, StarControls::default(), false);
    mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.initial_mass = 1.0;
    }).unwrap();
    mt.dt = 1.0e8;
    for k in 0..nz_t {
        mt.lnd[k] = c_in.reals[&format!("in:lnd_{k}")];
        mt.lnd_start[k] = mt.lnd[k];
        mt.rho[k] = c_in.reals[&format!("in:rho_{k}")];
        mt.ln_t[k] = c_in.reals[&format!("in:lnT_{k}")];
        mt.t[k] = c_in.reals[&format!("in:T_{k}")];
        mt.ln_r[k] = c_in.reals[&format!("in:lnR_{k}")];
        mt.r[k] = c_in.reals[&format!("in:r_{k}")];
        mt.lum[k] = c_in.reals[&format!("in:L_{k}")];
        mt.peos[k] = c_in.reals[&format!("in:Peos_{k}")];
        mt.peos_start[k] = c_in.reals[&format!("in:Peos_start_{k}")];
        mt.ln_peos[k] = c_in.reals[&format!("in:lnPeos_{k}")];
        mt.ln_peos_ad[k] = StarAdOrder1::from_dlnd_dlnt_00(
            mt.ln_peos[k],
            c_in.reals[&format!("in:chiRho_fp_{k}")],
            c_in.reals[&format!("in:chiT_fp_{k}")],
        );
        mt.opacity[k] = c_in.reals[&format!("in:opacity_{k}")];
        mt.d_opacity_dlnd[k] = c_in.reals[&format!("in:dop_dlnd_{k}")];
        mt.d_opacity_dlnt[k] = c_in.reals[&format!("in:dop_dlnT_{k}")];
        mt.energy_start[k] = c_in.reals[&format!("in:energy_start_{k}")];
        mt.aux.rho_start[k] = c_in.reals[&format!("in:rho_start_{k}")];
        mt.dm[k] = c_in.reals[&format!("in:dm_{k}")];
        mt.dm_bar[k] = c_in.reals[&format!("in:dm_bar_{k}")];
        mt.dq[k] = c_in.reals[&format!("in:dq_{k}")];
        mt.m_grav[k] = c_in.reals[&format!("in:m_grav_{k}")];
        // The driver sets `m_grav_start(k) = m(k) = m_grav(k)` (lines 348-349
        // of `benchmarks/fortran_mesa/hydro_eqns_oracles/gen_hydro_eqns_oracles.f90`).
        mt.aux.m_grav_start[k] = mt.m_grav[k];
        mt.gradt_ad[k] = load_ad_from_case(c_in, &format!("gradT_ad_{k}"));
        mt.gradr_ad[k] = load_ad_from_case(c_in, &format!("gradr_ad_{k}"));
        mt.ln_r_start[k] = mt.ln_r[k];
        mt.aux.r_start[k] = mt.r[k];
    }
    let xt = vec![1.0; nz_t * nv_t];

    // do1_gradT_eqn + do1_dlnT_dm_eqn bad residual
    let saved_gradt = mt.gradt_ad[2];
    mt.gradt_ad[2].val = f64::from_bits(0x7FF8_0000_0000_0000);
    for use_gradt in [true, false] {
        mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
            __cfg.use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn = use_gradt;
            __cfg.stop_for_bad_nums = false;
        }).unwrap();
        let mut sys_t = HenyeySystem::new(nz_t, nv_t, xt.clone());
        let err_r = try_do1_temperature_eqn(&mt, 2, &mut sys_t)
            .expect_err("!stop_for_bad_nums returns MicrophysicsError");
        assert!(err_r.is_retriable());
        assert_eq!(
            sys_t.equ[2 * nv_t + mt.layout.i_equ_l].to_bits(),
            0x7FF8_0000_0000_0000
        );

        mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
            __cfg.stop_for_bad_nums = true;
        }).unwrap();
        let err_f = try_do1_temperature_eqn(&mt, 2, &mut sys_t)
            .expect_err("stop_for_bad_nums aborts fatally");
        assert!(!err_f.is_retriable());
    }
    mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn = false;
    }).unwrap();
    mt.gradt_ad[2] = saved_gradt;

    // eval_dlnPdm_qhse non-finite
    let saved_mgrav = mt.m_grav[2];
    mt.m_grav[2] = f64::NAN;
    mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
    }).unwrap();
    assert!(try_do1_temperature_eqn(
        &mt,
        2,
        &mut HenyeySystem::new(nz_t, nv_t, xt.clone())
    )
    .expect_err("eval_dlnPdm_qhse !stop -> retriable")
    .is_retriable());
    mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    assert!(!try_do1_temperature_eqn(
        &mt,
        2,
        &mut HenyeySystem::new(nz_t, nv_t, xt.clone())
    )
    .expect_err("eval_dlnPdm_qhse stop -> fatal")
    .is_retriable());
    mt.m_grav[2] = saved_mgrav;

    // do1_alt_dlnT_dm_eqn (`hydro_temperature.f90:133-146`):
    // `stop_for_bad_nums = true` aborts at `do1_alt_dlnT_dm_eqn`, while
    // `stop_for_bad_nums = false` writes `equ` and falls through into
    // `store_partials` (no `ierr = -1` from the residual check itself).
    mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.use_dprad_dm_form_of_t_gradient_eqn = true;
    }).unwrap();
    let saved_lum2 = mt.lum[2];
    mt.lum[2] = f64::from_bits(0x7FF8_0000_0000_0000);
    mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
    }).unwrap();
    let mut sys_alt = HenyeySystem::new(nz_t, nv_t, xt.clone());
    let err_alt = try_do1_temperature_eqn(&mt, 2, &mut sys_alt).expect_err(
        "alt_dlnT_dm bad lum propagates bad partial to store_partials",
    );
    assert!(err_alt.is_retriable());
    assert!(err_alt.to_string().contains("store_partials:"));
    // `hydro_temperature.f90:98` / `hydro_temperature.o:0x6db` applies `unary_minus_self`
    // (`xorpd` sign-bit flip), turning `+0x7FF8_0000_0000_0000` into `0xFFF8_0000_0000_0000`.
    assert_eq!(
        sys_alt.equ[2 * nv_t + mt.layout.i_equ_l].to_bits(),
        0xFFF8_0000_0000_0000
    );
    mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    let err_alt_fatal = try_do1_temperature_eqn(&mt, 2, &mut sys_alt)
        .expect_err("alt_dlnT_dm stop -> fatal");
    assert!(!err_alt_fatal.is_retriable());
    assert!(err_alt_fatal.to_string().contains("do1_alt_dlnT_dm_eqn"));
    mt.lum[2] = saved_lum2;
    mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.use_dprad_dm_form_of_t_gradient_eqn = false;
    }).unwrap();

    // set_RSP_Lsurf_BC: bad val + finite partials vs finite val + bad partial
    mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.use_rsp_l_eqn_outer_bc = true;
        __cfg.rsp2.lsurf_factor = 1.25;
    }).unwrap();
    mt.lum_start = vec![2.0e33, 1.0e33, 0.5e33, 0.25e33];
    mt.lum[0] = f64::NAN;
    for stop in [false, true] {
        mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
            __cfg.stop_for_bad_nums = stop;
        }).unwrap();
        try_do1_temperature_eqn(
            &mt,
            0,
            &mut HenyeySystem::new(nz_t, nv_t, xt.clone()),
        )
        .expect("set_RSP_Lsurf_BC resets ierr=0 after bad resid.val when partials finite");
    }

    mt.r[0] = 1.0;
    mt.ln_r[0] = 0.0;
    mt.lum_start = vec![1.0e305; 4];
    mt.lum[0] = 0.0;
    mt.ln_t[0] = 177.2;
    mt.t[0] = spyres_math::exp(177.2);
    mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = false;
    }).unwrap();
    assert!(try_do1_temperature_eqn(
        &mt,
        0,
        &mut HenyeySystem::new(nz_t, nv_t, xt.clone())
    )
    .expect_err("store_partials bad partial !stop -> retriable")
    .is_retriable());
    mt.override_controls_with("test:hydro_parity_oracles", "test setup", |__cfg| {
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    assert!(!try_do1_temperature_eqn(
        &mt,
        0,
        &mut HenyeySystem::new(nz_t, nv_t, xt)
    )
    .expect_err("store_partials bad partial stop -> fatal")
    .is_retriable());
}
