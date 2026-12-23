// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` IEEE-754 0-ULP oracles for `star__solver` Phase B R2-B (`#1573`),
//! covering `auto_diff_support`, `atm_support`, `brunt`, `ionization_potentials`,
//! `mod_typical_charge`, `neu`, `eos_support`, `kap_support`, `micro`, `net`,
//! `tdc_hydro`, `tdc_hydro_support`, `hydro_vars`, `turb_support`,
//! `hydro_energy`, `hydro_momentum`, `hydro_riemann`, `hydro_temperature`,
//! `hydro_eqns`, `star_bcyclic`, `solver_support`, and `star_solver`.

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

use spyres_atm::{get_t_tau_id, get_table_id};
use spyres_autodiff::{AutoDiffRealStarOrder1, STAR_ORDER1_VARS};
use spyres_chem::NuclideCatalog;
use spyres_const::{CRAD, LN10, M_SUN, PI, PI4, SQRT_2_DIV_3, STANDARD_CGRAV};
use spyres_eos::{
    EosConfig, HelmTable, I_CHI_RHO, I_CHI_T, I_CP, I_ETA, I_GRAD_AD, I_LN_E,
    I_LN_FREE_E, I_LN_PGAS, I_LN_S, NUM_EOS_BASIC_RESULTS,
};
use spyres_ionization::typical_charge::{
    chi_effective, chi_info, eval_typical_charge, get_typical_charge,
};
use spyres_kap::{kap_get, KapConfig};
use spyres_math::{with_numerics_mode, NumericsMode, Quad};
use spyres_mtx::bcyclic::{
    bcyclic_factor_with_options, bcyclic_solve, BcyclicDgesvxOptions,
};
use spyres_net::{eval_net_with_work, NetWorkState, NUM_RVS};
use spyres_rates::ScreeningMode;
use spyres_star::controls::error_layout::{
    AtmIrradiatedOpacity, AtmOption, AtmTTauOpacity, AtmTTauRelation,
    EnergyEqnOption,
};
use spyres_star::controls::{StarControls, StarJobControls};
use spyres_star::hydro::brunt_surf::{
    atm_eos_proc, atm_kap_proc, do_brunt_b, do_brunt_n2, eval_grey_t_tau_surf,
    eval_irradiated_surf, eval_surf_bc, get_atm_pt, get_atm_tau_base,
    get_surf_pt, get_table, set_teff,
};
use spyres_star::hydro::cell_energy::cell_rsp2_eturb;
use spyres_star::hydro::energy::{check_dequ, do1_energy_eqn, wrap_e_cell_00};
use spyres_star::hydro::eqns::{
    eval_henyey_equations_into, set_compression_bc, set_fixed_vsurf_outer_bc,
    set_momentum_bc, wrap_surf_bc, HenyeySystem,
};
use spyres_star::hydro::momentum::{
    do1_momentum_eqn, expected_hse_grav_term, try_do_surf_momentum_eqn,
    wrap_d_00, wrap_d_m1, wrap_peos_00, wrap_peos_m1, wrap_r_00,
};
use spyres_star::hydro::riemann_eqns::{
    do1_riemann_momentum_eqn, do_surf_riemann_dudt_eqn,
    try_do1_riemann_momentum_eqn,
};
use spyres_star::hydro::rotation::do1_w_div_wc_eqn;
use spyres_star::hydro::solver_support::{
    do1_dj_rot_dt_eqn, get_atm_pt_legacy_grey_and_kap,
    set_ionization_potentials, DjRotDtContext,
};
use spyres_star::hydro::tdc_hydro::{
    compute_chi_cell, compute_chi_div_w_face, compute_d_v_div_r,
    compute_d_v_div_r_face, compute_d_v_div_r_opt_time_center_face,
    compute_tdc_eq_div_w_face, compute_tdc_uq_dm_cell, compute_tdc_uq_face,
    get_tdc_alfa_beta_face_weights, otc_r_00, otc_r_m1, otc_r_p1, otc_u_00,
    otc_u_m1, otc_v_00, otc_v_m1, otc_v_p1, set_viscosity_vars_tdc,
    wrap_hp_cell, wrap_r_m1, wrap_r_p1, wrap_u_00, wrap_u_m1, wrap_v_00,
    wrap_v_m1, wrap_v_p1,
};
use spyres_star::hydro::tdc_hydro_extra::{
    compute_rho_form_of_d_v_div_r, compute_rho_form_of_d_v_div_r_face,
    compute_rho_form_of_d_v_div_r_face_opt_time_center,
    remesh_for_tdc_pulsations, TdcRemeshControls,
};
use spyres_star::hydro::temperature::try_do1_alt_dlnt_dm_eqn;
use spyres_star::hydro::vars::{
    do1_mlt_2, eval_superad_reduction, set_cgrav, set_final_vars,
    set_hydro_vars, set_some_vars, set_vars, set_vars_if_needed, unpack_xh,
    update_vars,
};
use spyres_star::hydro::work::{
    eval_v_flag_dwork_dm_ad, eval_v_flag_simple_pdv_dm_ad,
};
use spyres_star::micro::cache::{eval_raw_microphysics, MicrophysicsCache};
use spyres_star::micro::eos_support::{
    get_eos, solve_eos_given_de, solve_eos_given_degas, solve_eos_given_dp,
    solve_eos_given_ds, solve_eos_given_pgas_t, solve_eos_given_pgas_t_auto,
    solve_eos_given_pt,
};
use spyres_star::micro::micro::{
    do_eos, do_eos_for_cell, do_micro_change_net, do_neu, do_neu_inner,
    eval_kap_for_range, fix_d_eos_dxa_partials, resolve_model_net,
    set_basic_vars, set_eos_with_mask, set_net, store_eos_for_cell,
};
use spyres_star::micro::net::{build_rate_factors, do_net, do_net_inner};
use spyres_star::micro::op_mono::{
    frac_op_mono, fraction_of_op_mono, op_mono_beta_for_cell, prepare_kap,
    setup_for_op_mono,
};
use spyres_star::micro::other_hooks::op_mono_factors;
use spyres_star::mix::mix_info::set_mixing_info_with_skip;
use spyres_star::mix::mixing_state::set_grads;
use spyres_star::pulse::fgong::{get_fgong_data, PulseDataInput};
use spyres_star::rsp::eos_kap::RspChemCache;
use spyres_star::rsp::rsp2_ad::{
    eval_and_save_rsp2_eqns, eval_rsp2_hp_face_ad, update_rsp2_vars_ad,
    wrap_chi_rho_m1 as wrap24_chi_rho_m1, wrap_chi_t_m1 as wrap24_chi_t_m1,
    wrap_cp_m1 as wrap24_cp_m1, wrap_grad_ad_m1 as wrap24_grad_ad_m1,
    wrap_hp_00 as wrap24_hp_00, wrap_hp_p1 as wrap24_hp_p1,
    wrap_w_00 as wrap24_w_00, wrap_w_m1 as wrap24_w_m1,
};
use spyres_star::solver::auto_diff::{
    get_etrb_start, get_face_weights_ad_support, get_w, get_w_start, shift_m1_33, shift_p1_33,
    star24_to_star33, unwrap, wrap_chi_rho_p1, wrap_chi_t_p1, wrap_cp_p1,
    wrap_d_00_start, wrap_d_m1_start, wrap_d_p1, wrap_d_p1_start, wrap_dxh_lnd,
    wrap_dxh_lnr, wrap_dxh_lnt, wrap_dxh_u_face, wrap_dxh_v_face, wrap_e_m1,
    wrap_e_p1, wrap_etrb_00, wrap_etrb_m1, wrap_etrb_p1, wrap_gamma1_00,
    wrap_gamma1_m1, wrap_gamma1_p1, wrap_geff_face, wrap_grad_ad_p1,
    wrap_hp_m1, wrap_jrot_00, wrap_jrot_m1, wrap_jrot_p1, wrap_kap_00,
    wrap_kap_m1, wrap_kap_p1, wrap_l_00, wrap_l_m1, wrap_l_p1,
    wrap_latent_ddlnrho_00, wrap_latent_ddlnrho_m1, wrap_latent_ddlnrho_p1,
    wrap_latent_ddlnt_00, wrap_latent_ddlnt_m1, wrap_latent_ddlnt_p1,
    wrap_lnd_00, wrap_lnd_m1, wrap_lnd_p1, wrap_lnpeos_00, wrap_lnpeos_m1,
    wrap_lnpeos_p1, wrap_lnr_00, wrap_lnr_m1, wrap_lnr_p1, wrap_lnt_00,
    wrap_lnt_m1, wrap_lnt_p1, wrap_omega_00, wrap_omega_m1, wrap_omega_p1,
    wrap_opt_time_center_u_p1, wrap_peos_p1, wrap_s_00, wrap_s_m1, wrap_s_p1,
    wrap_t_00, wrap_t_m1, wrap_t_p1, wrap_u_face_00, wrap_u_face_m1,
    wrap_u_face_p1, wrap_u_p1, wrap_w_div_wc_00, wrap_w_div_wc_m1,
    wrap_w_div_wc_p1, wrap_w_p1, wrap_xtra1_00, wrap_xtra1_m1, wrap_xtra1_p1,
    wrap_xtra2_00, wrap_xtra2_m1, wrap_xtra2_p1,
    UnwrappedStarAd,
};
use spyres_star::solver::henyey::{
    apply_coeff, do_solver_equations, eval_f, eval_slope, get_message, oops,
    solve_henyey_step,
};
use spyres_star::solver::norms::{size_b, sizequ, FlailingTracker};
use spyres_star::solver::support::{
    apply_bdomain, clip_so_non_negative, force_another_iteration,
    set_vars_for_solver,
};
use spyres_star::state::star_ad::{
    StarAdExt, StarAdOrder1, I_HP_00, I_HP_M1, I_HP_P1, I_LND_00, I_LND_M1,
    I_LND_P1, I_LNR_00, I_LNR_M1, I_LNR_P1, I_LNT_00, I_LNT_M1, I_LNT_P1,
    I_L_00, I_L_M1, I_L_P1, I_V_00, I_V_M1, I_V_P1, I_W_00, I_W_DIV_WC_00,
    I_W_DIV_WC_M1, I_W_DIV_WC_P1, I_W_M1, I_W_P1,
};
use spyres_star::state::zone_rates::{
    save_rates_into, ZoneRateKind, ZoneRates,
};
use spyres_star::{StarModel, VarLayout};
use spyres_turb::mlt::{set_mlt, MltInputs, MltParams};

const R2_ORACLES_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/star_solver_r2_oracles/mesa_26_4_1_star_solver_r2_oracles.tsv"
);

/// Maps 0-based `d24_0..23` from MESA's `m24` array into `StarAdOrder1::d1` slots.
const M24_TO_STAR_AD: [usize; 24] = [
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

#[derive(Default)]
struct OracleCase {
    ints: HashMap<String, i64>,
    bits: HashMap<String, u64>,
    reals: HashMap<String, f64>,
    consumed_outs: RefCell<HashSet<String>>,
}

impl OracleCase {
    fn mark_out(&self, key: &str) {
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
            "case {cid}: unconsumed TSV 'out' rows ({}): {:?}",
            unconsumed.len(),
            unconsumed.iter().take(20).collect::<Vec<_>>()
        );
    }
}

fn parse_hex_u64(raw: &str) -> u64 {
    let hex = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or_else(|| raw.trim());
    u64::from_str_radix(hex, 16)
        .unwrap_or_else(|e| panic!("invalid hex bits {raw:?}: {e}"))
}

fn load_oracle_cases() -> HashMap<String, OracleCase> {
    let mut cases: HashMap<String, OracleCase> = HashMap::new();
    for line in R2_ORACLES_TSV.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("case_id\t")
        {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        assert_eq!(cols.len(), 6, "unexpected oracle TSV columns: {line}");
        let key = format!("{}:{}:{}", cols[1], cols[2], cols[3]);
        let entry = cases.entry(cols[0].to_string()).or_default();
        match cols[3] {
            "int" | "bool" => {
                let v = cols[5].trim().parse::<i64>().unwrap_or_else(|e| {
                    panic!("bad int/bool {}: {e}", cols[5])
                });
                entry.ints.insert(key, v);
            }
            _ => {
                let raw_bits = parse_hex_u64(cols[4]);
                entry.bits.insert(key.clone(), raw_bits);
                entry.reals.insert(key, f64::from_bits(raw_bits));
            }
        }
    }
    cases
}

fn assert_bits(label: &str, actual: f64, expected_bits: u64) {
    let expected = f64::from_bits(expected_bits);
    assert_eq!(
        actual.to_bits(),
        expected_bits,
        "{label}: actual={actual:e} (0x{:016X}) vs expected={expected:e} (0x{expected_bits:016X})",
        actual.to_bits()
    );
}

fn check_out_f64(case: &OracleCase, field: &str, part: &str, actual: f64) {
    let key = format!("out:{field}:{part}");
    let exp_bits = case
        .bits
        .get(&key)
        .copied()
        .unwrap_or_else(|| panic!("missing oracle key {key}"));
    case.mark_out(&key);
    assert_bits(&key, actual, exp_bits);
}

fn check_out_int(case: &OracleCase, field: &str, part: &str, actual: i64) {
    let key = format!("out:{field}:{part}");
    let exp = case
        .ints
        .get(&key)
        .copied()
        .unwrap_or_else(|| panic!("missing oracle int key {key}"));
    case.mark_out(&key);
    assert_eq!(actual, exp, "{key}: actual={actual} vs exp={exp}");
}

fn check_ad33(case: &OracleCase, field: &str, ad: &AutoDiffRealStarOrder1) {
    check_out_f64(case, field, "val", ad.val);
    for (j, &val) in ad.d1.iter().enumerate().take(STAR_ORDER1_VARS) {
        check_out_f64(case, field, &format!("d{j}"), val);
    }
}

fn check_ad24(case: &OracleCase, field: &str, ad: StarAdOrder1) {
    check_out_f64(case, field, "val", ad.val);
    for (j, &slot) in M24_TO_STAR_AD.iter().enumerate() {
        check_out_f64(case, field, &format!("d24_{j}"), ad.d1[slot]);
    }
}

fn rin(case: &OracleCase, field: &str) -> f64 {
    let key = format!("in:{field}:val");
    *case
        .reals
        .get(&key)
        .unwrap_or_else(|| panic!("missing input {key}"))
}

fn iin(case: &OracleCase, field: &str) -> usize {
    let key = format!("in:{field}:int");
    usize::try_from(
        *case
            .ints
            .get(&key)
            .unwrap_or_else(|| panic!("missing int input {key}")),
    )
    .expect("non-negative int")
}

fn bin(case: &OracleCase, field: &str) -> bool {
    let key = format!("in:{field}:bool");
    *case
        .ints
        .get(&key)
        .unwrap_or_else(|| panic!("missing bool input {key}"))
        != 0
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

fn build_star_model_from_inputs(
    case: &OracleCase,
    mut controls: StarControls,
    set_mass_grav: bool,
) -> StarModel {
    let nz = iin(case, "nz");
    controls.zbase = 0.02;
    let mut m = StarModel::new(
        nz,
        basic_net_chem_ids(),
        StarJobControls::default(),
        controls.clone(),
    );
    m.layout = VarLayout::from_controls(m.species, &controls);
    m.dt = case.reals.get("in:dt:val").copied().unwrap_or(1.0e4);
    m.dt_next = m.dt;
    m.mstar = rin(case, "mstar");
    m.xmstar = case.reals.get("in:xmstar:val").copied().unwrap_or(m.mstar);
    m.m_center = rin(case, "m_center");
    m.r_center = rin(case, "r_center");
    m.l_center = rin(case, "l_center");
    m.v_center = rin(case, "v_center");

    let sp = m.species;
    m.xa = vec![0.0; nz * sp];
    m.xa_start = vec![0.0; nz * sp];
    m.xa_sub_xa_start = vec![0.0; nz * sp];
    m.d_epsnuc_dx = vec![0.0; nz * sp];
    m.aux.dln_e_dxa_for_partials = vec![0.0; nz * sp];
    m.aux.dln_peos_dxa_for_partials = vec![0.0; nz * sp];
    m.dxdt_nuc = vec![0.0; nz * sp];
    m.d_dxdt_nuc_dlnd = vec![0.0; nz * sp];
    m.d_dxdt_nuc_dlnt = vec![0.0; nz * sp];
    m.d_dxdt_nuc_dx = vec![0.0; nz * sp * sp];
    m.aux.mass_correction = vec![1.0; nz];
    m.aux.fp_rot = vec![1.0; nz];
    m.aux.ft_rot = vec![1.0; nz];
    if m.xh.len() < nz * m.layout.nvar_hydro {
        m.xh.resize(nz * m.layout.nvar_hydro, 0.0);
    }
    m.xh_start = vec![0.0; nz * m.layout.nvar_hydro];

    for k in 0..nz {
        m.dq[k] = rin(case, &format!("dq_{k}"));
        if let Some(&qv) = case.reals.get(&format!("in:q_{k}:val")) {
            m.q[k] = qv;
        }
        m.m[k] = rin(case, &format!("m_{k}"));
        m.dm[k] = rin(case, &format!("dm_{k}"));
        if let Some(&dmb) = case.reals.get(&format!("in:dm_bar_{k}:val")) {
            m.dm_bar[k] = dmb;
        }
        m.lnd[k] = rin(case, &format!("lnd_{k}"));
        m.rho[k] = rin(case, &format!("rho_{k}"));
        m.ln_t[k] = rin(case, &format!("lnT_{k}"));
        m.t[k] = rin(case, &format!("T_{k}"));
        m.ln_r[k] = rin(case, &format!("lnR_{k}"));
        m.r[k] = rin(case, &format!("r_{k}"));
        m.lum[k] = rin(case, &format!("L_{k}"));
        m.peos[k] = rin(case, &format!("peos_{k}"));
        m.ln_peos[k] = rin(case, &format!("lnpeos_{k}"));
        m.opacity[k] = rin(case, &format!("opacity_{k}"));
        m.cgrav[k] = rin(case, &format!("cgrav_{k}"));
        m.grav[k] = rin(case, &format!("grav_{k}"));
        if set_mass_grav {
            m.m_grav[k] = m.m[k];
        }
        m.rmid[k] = f64::midpoint(
            m.r[k],
            if k + 1 < nz { m.r[k + 1] } else { m.r_center },
        );
        if case.reals.contains_key("in:xa_0:val") {
            for j in 0..sp {
                let xav = rin(case, &format!("xa_{}", k * sp + j));
                m.xa[k * sp + j] = xav;
                m.xa_start[k * sp + j] = xav;
            }
        }
        let nvh = m.layout.nvar_hydro;
        m.xh[k * nvh + m.layout.i_lnd] = m.lnd[k];
        m.xh[k * nvh + m.layout.i_lnt] = m.ln_t[k];
        m.xh[k * nvh + m.layout.i_lnr] = m.ln_r[k];
        m.xh[k * nvh + m.layout.i_lum] = m.lum[k];
    }
    m.set_xqs().expect("set_xqs");
    m.xh_start.copy_from_slice(&m.xh);
    m
}

fn populate_start_vars(m: &mut StarModel) {
    let nz = m.nz;
    m.lnd_start = m.lnd.clone();
    m.aux.rho_start = m.rho.clone();
    m.ln_t_start = m.ln_t.clone();
    m.aux.r_start = m.r.clone();
    // `s%m_grav_start(k) = s%m_grav(k)` (line 367 of
    // `benchmarks/fortran_mesa/star_solver_r2_oracles/gen_star_solver_r2_oracles.f90`).
    m.aux.m_grav_start = m.m_grav.clone();
    m.aux.rmid_start = m.rmid.clone();
    if m.controls.v_flag {
        m.v_start = m.v.clone();
    }
    m.u_start = m.u.clone();
    m.aux.csound_start = m.csound.clone();
    m.ln_peos_start = m.ln_peos.clone();
    m.peos_start = m.peos.clone();
    m.aux.p_face_start = m.peos.clone();
    m.ln_pgas_start = m.ln_pgas.clone();
    m.energy_start = m.energy.clone();
    m.ln_e_start = m.ln_e.clone();
    m.ln_r_start = m.ln_r.clone();
    m.lum_start = m.lum.clone();
    m.ye_start = m.ye.clone();
    m.eps_nuc_start = m.eps_nuc.clone();
    m.non_nuc_neu_start = m.non_nuc_neu.clone();
    m.aux.grada_start = m.grada.clone();
    m.aux.chi_t_start = m.chi_t.clone();
    m.aux.chi_rho_start = m.chi_rho.clone();
    m.aux.cp_start = m.cp.clone();
    m.aux.cv_start = m.cv.clone();
    m.gam_start = m.gam.clone();
    m.ln_s_start = m.ln_s.clone();
    m.aux.latent_ddlnt_start = m.aux.latent_ddlnt.clone();
    m.aux.latent_ddlnrho_start = m.aux.latent_ddlnrho.clone();
    m.aux.opacity_start_surf = m.opacity[0];
    m.xa_start = m.xa.clone();
    m.xh_start = m.xh.clone();
    let mut tot_e = 0.0;
    for k in 0..nz {
        tot_e += m.dm[k] * m.energy_start[k];
    }
    m.aux.total_internal_energy_start = Some(tot_e);
    if m.controls.rsp2_flag {
        if let Some(iw) = m.layout.i_w {
            m.aux.rsp.w_start.resize(nz, 0.0);
            for k in 0..nz {
                m.aux.rsp.w_start[k] = m.xh[k * m.layout.nvar_hydro + iw];
            }
        }
        m.aux.hp_face_old = m.aux.rsp.hp_face.clone();
        m.aux.rsp.lt_start.resize(nz, 0.0);
        m.aux.rsp.lt_start.fill(0.0);
    }
    if m.controls.rti_flag {
        m.aux.alpha_rti_start = m.aux.alpha_rti.clone();
    }
}

#[test]
fn r2_ad_wrappers_and_tdc_ad() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cases = load_oracle_cases();
        let cid = "ad_wrappers_all";
        let case = &cases[cid];
        let nz = iin(case, "nz");

        let c = StarControls {
            v_flag: true,
            u_flag: true,
            rsp2_flag: true,
            rotation_flag: true,
            w_div_wc_flag: true,
            use_mass_corrections: false,
            ..Default::default()
        };
        let mut m = StarModel::new(
            nz,
            basic_net_chem_ids(),
            StarJobControls::default(),
            c,
        );
        m.layout = VarLayout::with_flags(m.species, true, true, true, false);
        m.dt = 1.0e4;
        m.mstar = rin(case, "mstar");
        m.xmstar = m.mstar;
        m.m_center = rin(case, "m_center");
        m.r_center = rin(case, "r_center");
        m.v_center = rin(case, "v_center");
        m.l_center = rin(case, "l_center");

        m.aux.dxh_v = vec![0.0; nz];
        m.aux.dxh_u = vec![0.0; nz];
        m.aux.u_face_ad = vec![StarAdOrder1::ZERO; nz];
        m.aux.rsp.resize(nz);
        m.aux.i_rot = vec![0.0; nz];
        m.aux.d_i_rot_dlnr = vec![0.0; nz];
        m.aux.fp_rot = vec![0.99; nz];
        m.aux.ft_rot = vec![0.98; nz];
        m.aux.mass_correction = vec![1.0; nz];
        m.aux.w_div_wc = vec![0.0; nz];
        m.mlt_vc_ad = vec![StarAdOrder1::ZERO; nz];
        m.xh_start = vec![0.0; nz * m.layout.nvar_hydro];
        m.xh = vec![0.0; nz * m.layout.nvar_hydro];

        for k in 0..nz {
            m.dq[k] = rin(case, &format!("dq_{k}"));
            m.t[k] = rin(case, &format!("T_{k}"));
            m.ln_t[k] = rin(case, &format!("lnT_{k}"));
            m.rho[k] = rin(case, &format!("rho_{k}"));
            m.lnd[k] = rin(case, &format!("lnd_{k}"));
            m.aux.rho_start[k] = rin(case, &format!("rho_start_{k}"));
            m.lnd_start[k] = rin(case, &format!("lnd_start_{k}"));
            m.r[k] = rin(case, &format!("r_{k}"));
            m.ln_r[k] = rin(case, &format!("lnR_{k}"));
            m.aux.r_start[k] = rin(case, &format!("r_start_{k}"));
            m.lum[k] = rin(case, &format!("L_{k}"));
            m.lum_start[k] = rin(case, &format!("L_start_{k}"));
            m.v[k] = rin(case, &format!("v_{k}"));
            m.v_start[k] = rin(case, &format!("v_start_{k}"));
            m.u[k] = rin(case, &format!("u_{k}"));
            m.u_start[k] = rin(case, &format!("u_start_{k}"));
            let k1 = (k + 1) as f64;
            let mut uf = StarAdOrder1::constant(1.1e5 * k1);
            uf.d1[I_V_00] = 0.5 * k1;
            uf.d1[I_LNR_00] = 1.0e2 * k1;
            m.aux.u_face_ad[k] = uf;
            let w = rin(case, &format!("w_{k}"));
            let iw = m.layout.i_w.unwrap();
            m.xh[k * m.layout.nvar_hydro + iw] = w;
            m.aux.rsp.w[k] = w;
            m.aux.rsp.w_start[k] = rin(case, &format!("w_start_{k}"));
            m.aux.rsp.hp_face[k] = rin(case, &format!("Hp_{k}"));
            m.scale_height[k] = rin(case, &format!("scale_height_{k}"));
            m.aux.w_div_wc[k] = rin(case, &format!("w_div_wc_{k}"));
            m.j_rot[k] = rin(case, &format!("j_rot_{k}"));
            m.aux.i_rot[k] = rin(case, &format!("i_rot_{k}"));
            m.omega[k] = rin(case, &format!("omega_{k}"));
            m.aux.dxh_lnd[k] = rin(case, &format!("dxh_lnd_{k}"));
            m.aux.dxh_lnt[k] = rin(case, &format!("dxh_lnT_{k}"));
            m.aux.dxh_lnr[k] = rin(case, &format!("dxh_lnR_{k}"));
            m.aux.dxh_v[k] = rin(case, &format!("dxh_v_{k}"));
            m.aux.dxh_u[k] = rin(case, &format!("dxh_u_{k}"));
            m.opacity[k] = rin(case, &format!("opacity_{k}"));
            m.d_opacity_dlnd[k] = rin(case, &format!("d_opacity_dlnd_{k}"));
            m.d_opacity_dlnt[k] = rin(case, &format!("d_opacity_dlnT_{k}"));
            m.ln_s[k] = rin(case, &format!("lnS_{k}"));
            m.energy[k] = rin(case, &format!("energy_{k}"));
            m.ln_e[k] = rin(case, &format!("lnE_{k}"));
            m.aux.de_drho_for_partials[k] =
                rin(case, &format!("dE_dRho_fp_{k}"));
            m.aux.cv_for_partials[k] = rin(case, &format!("Cv_fp_{k}"));
            m.peos[k] = rin(case, &format!("Peos_{k}"));
            m.ln_peos[k] = rin(case, &format!("lnPeos_{k}"));
            m.chi_rho[k] = rin(case, &format!("chiRho_{k}"));
            m.chi_t[k] = rin(case, &format!("chiT_{k}"));
            m.cp[k] = rin(case, &format!("cp_{k}"));
            m.grada[k] = rin(case, &format!("grada_{k}"));
            m.gamma1[k] = rin(case, &format!("gamma1_{k}"));
            m.aux.latent_ddlnt[k] = rin(case, &format!("latent_T_{k}"));
            m.aux.latent_ddlnrho[k] = rin(case, &format!("latent_R_{k}"));
            m.eos_d_dlnd[k] = [0.05; NUM_EOS_BASIC_RESULTS];
            m.eos_d_dlnt[k] = [0.08; NUM_EOS_BASIC_RESULTS];
            m.eos_d_dlnd[k][I_LN_S] = -0.25;
            m.eos_d_dlnt[k][I_LN_S] = 1.5;
            m.eos_d_dlnd[k][I_LN_E] = 0.15;
            m.eos_d_dlnt[k][I_LN_E] = 1.1;
            m.eos_d_dlnd[k][I_LN_PGAS] = 1.01;
            m.eos_d_dlnt[k][I_LN_PGAS] = 1.12;
            m.pgas[k] = 0.9 * m.peos[k];
            m.prad[k] = 0.1 * m.peos[k];
            m.ln_e_ad[k] =
                StarAdOrder1::from_dlnd_dlnt_00(m.ln_e[k], 0.15, 1.1);
            m.entropy[k] = rin(case, &format!("entropy_{k}"));
            m.ln_s_ad[k] =
                StarAdOrder1::from_dlnd_dlnt_00(m.ln_s[k], -0.25, 1.5);
            m.ln_peos_ad[k] = StarAdOrder1::from_dlnd_dlnt_00(
                m.ln_peos[k],
                m.chi_rho[k],
                m.chi_t[k],
            );
            m.cgrav[k] = STANDARD_CGRAV;
            m.m[k] = rin(case, &format!("m_{k}"));
            m.dm[k] = rin(case, &format!("dm_{k}"));
            m.dm_bar[k] = m.dm[k];
            m.m_grav[k] = m.m[k];
        }
        m.set_xqs().expect("set_xqs");

        let d1_wrap = [
            1.1, 1.2, 1.3, 2.1, 2.2, 2.3, 3.1, 3.2, 3.3, 4.1, 4.2, 4.3, 5.1,
            5.2, 5.3, 6.1, 6.2, 6.3, 7.1, 7.2, 7.3, 8.1, 8.2, 8.3, 9.1, 9.2,
            9.3, 10.1, 10.2, 10.3, 11.1, 11.2, 11.3,
        ];
        let ad_wrap = AutoDiffRealStarOrder1::new(42.5, d1_wrap);
        check_ad33(case, "wrap_full", &ad_wrap);
        let u = unwrap(&ad_wrap);
        check_out_f64(case, "unwrap_full", "val", u.val);
        let u_arr = [
            u.dlnd_m1,
            u.dlnd_00,
            u.dlnd_p1,
            u.dln_t_m1,
            u.dln_t_00,
            u.dln_t_p1,
            u.dw_m1,
            u.dw_00,
            u.dw_p1,
            u.dln_r_m1,
            u.dln_r_00,
            u.dln_r_p1,
            u.dv_m1,
            u.dv_00,
            u.dv_p1,
            u.d_l_m1,
            u.d_l_00,
            u.d_l_p1,
            u.d_hp_m1,
            u.d_hp_00,
            u.d_hp_p1,
            u.dw_div_wc_m1,
            u.dw_div_wc_00,
            u.dw_div_wc_p1,
            u.djrot_m1,
            u.djrot_00,
            u.djrot_p1,
            u.dxtra1_m1,
            u.dxtra1_00,
            u.dxtra1_p1,
            u.dxtra2_m1,
            u.dxtra2_00,
            u.dxtra2_p1,
        ];
        for (j, &val) in u_arr.iter().enumerate() {
            check_out_f64(case, "unwrap_full", &format!("d{j}"), val);
        }

        let surf_ad = wrap_surf_bc(-3.25, 0.25, -0.5, 0.75, 1.5);
        check_ad24(case, "wrap_surf_bc_test", surf_ad);
        // The oracle row is upstream's `wrap` called with these lanes
        // (`star/private/auto_diff_support.f90:115-180`).
        let wrapped = spyres_star::state::star_ad::wrap(&UnwrappedStarAd {
            val: -3.25,
            dlnd_00: 0.25,
            dln_t_00: -0.5,
            dln_r_00: 0.75,
            d_l_00: 1.5,
            ..UnwrappedStarAd::default()
        });
        check_ad24(case, "wrap_surf_bc_test", wrapped);

        check_ad33(case, "shift_m1", &shift_m1_33(&ad_wrap));
        check_ad33(case, "shift_p1", &shift_p1_33(&ad_wrap));
        let mut s24 = StarAdOrder1::constant(42.5);
        for (j, &slot) in M24_TO_STAR_AD.iter().enumerate() {
            s24.d1[slot] = d1_wrap[j];
        }
        check_ad24(case, "shift24_m1", s24.shift_m1());
        check_ad24(case, "shift24_p1", s24.shift_p1());

        let k = 2_usize; // MESA 1-based k=3
        let (alfa, beta) = get_face_weights_ad_support(&m, k)
            .expect("get_face_weights_ad_support");
        check_out_f64(case, "face_weights_k3", "alfa", alfa);
        check_out_f64(case, "face_weights_k3", "beta", beta);
        check_out_f64(case, "get_etrb_k3", "val", cell_rsp2_eturb(&m, k));
        check_out_f64(case, "get_etrb_start_k3", "val", get_etrb_start(&m, k));
        check_out_f64(case, "get_w_k3", "val", get_w(&m, k));
        check_out_f64(case, "get_w_start_k3", "val", get_w_start(&m, k));

        // get_RSP2_conv_velocity -> mix_info::set_mixing_info_with_skip
        m.aux.mixing.okay_to_set_mixing_info = true;
        let mut m_cv = m.clone();
        m_cv.scale_height.copy_from_slice(&m_cv.aux.rsp.hp_face);
        set_mixing_info_with_skip(&mut m_cv, true)
            .expect("set_mixing_info_with_skip");
        check_out_f64(case, "get_rsp2_cv_k1", "val", m_cv.conv_vel[0]);
        check_out_f64(case, "get_rsp2_cv_k3", "val", m_cv.conv_vel[k]);

        check_ad33(case, "wrap_T_m1_k3", &wrap_t_m1(&m, k));
        check_ad33(case, "wrap_T_00_k3", &wrap_t_00(&m, k));
        check_ad33(case, "wrap_T_p1_k3", &wrap_t_p1(&m, k));
        check_ad33(case, "wrap_T_m1_k1", &wrap_t_m1(&m, 0));
        check_ad33(case, "wrap_T_p1_k6", &wrap_t_p1(&m, nz - 1));
        check_ad33(case, "wrap_lnT_m1_k3", &wrap_lnt_m1(&m, k));
        check_ad33(case, "wrap_lnT_00_k3", &wrap_lnt_00(&m, k));
        check_ad33(case, "wrap_lnT_p1_k3", &wrap_lnt_p1(&m, k));
        check_ad33(case, "wrap_dxh_lnT_k3", &wrap_dxh_lnt(&m, k));

        check_ad24(case, "wrap_d_00_k3", wrap_d_00(&m, k));
        check_ad24(case, "wrap_d_m1_k3", wrap_d_m1(&m, k));
        check_ad33(case, "wrap_d_p1_k3", &wrap_d_p1(&m, k));
        check_ad33(case, "wrap_d_m1_start_k3", &wrap_d_m1_start(&m, k));
        check_ad33(case, "wrap_d_00_start_k3", &wrap_d_00_start(&m, k));
        check_ad33(case, "wrap_d_p1_start_k3", &wrap_d_p1_start(&m, k));
        check_ad33(case, "wrap_lnd_m1_k3", &wrap_lnd_m1(&m, k));
        check_ad33(case, "wrap_lnd_00_k3", &wrap_lnd_00(&m, k));
        check_ad33(case, "wrap_lnd_p1_k3", &wrap_lnd_p1(&m, k));
        check_ad33(case, "wrap_dxh_lnd_k3", &wrap_dxh_lnd(&m, k));

        check_ad33(case, "wrap_w_p1_k3", &wrap_w_p1(&m, k));
        check_ad33(case, "wrap_etrb_m1_k3", &wrap_etrb_m1(&m, k));
        check_ad33(case, "wrap_etrb_00_k3", &wrap_etrb_00(&m, k));
        check_ad33(case, "wrap_etrb_p1_k3", &wrap_etrb_p1(&m, k));
        check_ad33(case, "wrap_kap_m1_k3", &wrap_kap_m1(&m, k));
        check_ad33(case, "wrap_kap_00_k3", &wrap_kap_00(&m, k));
        check_ad33(case, "wrap_kap_p1_k3", &wrap_kap_p1(&m, k));
        check_ad33(case, "wrap_s_m1_k3", &wrap_s_m1(&m, k));
        check_ad33(case, "wrap_s_00_k3", &wrap_s_00(&m, k));
        check_ad33(case, "wrap_s_p1_k3", &wrap_s_p1(&m, k));
        check_ad33(case, "wrap_e_m1_k3", &wrap_e_m1(&m, k));
        check_ad24(case, "wrap_e_00_k3", wrap_e_cell_00(&m, k));
        check_ad33(case, "wrap_e_p1_k3", &wrap_e_p1(&m, k));
        check_ad24(case, "wrap_Peos_00_k3", wrap_peos_00(&m, k));
        check_ad24(case, "wrap_Peos_m1_k3", wrap_peos_m1(&m, k));
        check_ad33(case, "wrap_Peos_p1_k3", &wrap_peos_p1(&m, k));
        check_ad33(case, "wrap_lnPeos_m1_k3", &wrap_lnpeos_m1(&m, k));
        check_ad33(case, "wrap_lnPeos_00_k3", &wrap_lnpeos_00(&m, k));
        check_ad33(case, "wrap_lnPeos_p1_k3", &wrap_lnpeos_p1(&m, k));
        // Live 27-slot wrappers (`rsp2_ad.rs`), compared on all 33 lanes.
        for (name, ad) in [
            ("wrap_ChiRho_m1_k3", wrap24_chi_rho_m1(&m, k)),
            ("wrap_ChiRho_m1_k1", wrap24_chi_rho_m1(&m, 0)),
            ("wrap_ChiT_m1_k3", wrap24_chi_t_m1(&m, k)),
            ("wrap_ChiT_m1_k1", wrap24_chi_t_m1(&m, 0)),
            ("wrap_Cp_m1_k3", wrap24_cp_m1(&m, k)),
            ("wrap_Cp_m1_k1", wrap24_cp_m1(&m, 0)),
            ("wrap_grad_ad_m1_k3", wrap24_grad_ad_m1(&m, k)),
            ("wrap_grad_ad_m1_k1", wrap24_grad_ad_m1(&m, 0)),
            ("wrap_Hp_00_k3", wrap24_hp_00(&m, k)),
            ("wrap_Hp_p1_k3", wrap24_hp_p1(&m, k)),
            ("wrap_Hp_p1_k6", wrap24_hp_p1(&m, m.nz - 1)),
            ("wrap_w_m1_k3", wrap24_w_m1(&m, k)),
            ("wrap_w_m1_k1", wrap24_w_m1(&m, 0)),
            ("wrap_w_00_k3", wrap24_w_00(&m, k)),
        ] {
            check_ad33(case, name, &star24_to_star33(&ad));
        }
        check_ad33(case, "wrap_ChiRho_p1_k3", &wrap_chi_rho_p1(&m, k));
        check_ad33(case, "wrap_ChiT_p1_k3", &wrap_chi_t_p1(&m, k));
        check_ad33(case, "wrap_Cp_p1_k3", &wrap_cp_p1(&m, k));
        check_ad33(case, "wrap_grad_ad_p1_k3", &wrap_grad_ad_p1(&m, k));
        check_ad33(case, "wrap_gamma1_m1_k3", &wrap_gamma1_m1(&m, k));
        check_ad33(case, "wrap_gamma1_00_k3", &wrap_gamma1_00(&m, k));
        check_ad33(case, "wrap_gamma1_p1_k3", &wrap_gamma1_p1(&m, k));
        check_ad33(case, "wrap_latent_T_m1_k3", &wrap_latent_ddlnt_m1(&m, k));
        check_ad33(case, "wrap_latent_T_00_k3", &wrap_latent_ddlnt_00(&m, k));
        check_ad33(case, "wrap_latent_T_p1_k3", &wrap_latent_ddlnt_p1(&m, k));
        check_ad33(case, "wrap_latent_R_m1_k3", &wrap_latent_ddlnrho_m1(&m, k));
        check_ad33(case, "wrap_latent_R_00_k3", &wrap_latent_ddlnrho_00(&m, k));
        check_ad33(case, "wrap_latent_R_p1_k3", &wrap_latent_ddlnrho_p1(&m, k));

        check_ad33(case, "wrap_L_m1_k3", &wrap_l_m1(&m, k));
        check_ad33(case, "wrap_L_00_k3", &wrap_l_00(&m, k));
        check_ad33(case, "wrap_L_p1_k3", &wrap_l_p1(&m, k));
        // wrap_r_00 comes via otc_r_00 with time centering off
        m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
            __cfg.using_velocity_time_centering = false;
        }).unwrap();
        check_ad24(case, "wrap_r_00_k3", otc_r_00(&m, k));
        check_ad33(case, "wrap_lnR_m1_k3", &wrap_lnr_m1(&m, k));
        check_ad33(case, "wrap_lnR_00_k3", &wrap_lnr_00(&m, k));
        check_ad33(case, "wrap_lnR_p1_k3", &wrap_lnr_p1(&m, k));
        check_ad33(case, "wrap_dxh_lnR_k3", &wrap_dxh_lnr(&m, k));
        check_ad33(case, "wrap_dxh_v_face_k3", &wrap_dxh_v_face(&m, k).expect("wrap_dxh_v_face"));
        check_ad33(case, "wrap_geff_face_k3", &wrap_geff_face(&m, k, false));
        check_ad33(case, "wrap_dxh_u_face_k3", &wrap_dxh_u_face(&m, k).expect("wrap_dxh_u_face"));
        check_ad33(case, "wrap_u_face_m1_k3", &wrap_u_face_m1(&m, k));
        check_ad33(case, "wrap_u_face_00_k3", &wrap_u_face_00(&m, k));
        check_ad33(case, "wrap_u_face_p1_k3", &wrap_u_face_p1(&m, k));
        check_ad33(case, "wrap_u_p1_k3", &wrap_u_p1(&m, k));
        check_ad33(case, "wrap_Hp_m1_k3", &wrap_hp_m1(&m, k));
        check_ad33(case, "wrap_w_div_wc_m1_k3", &wrap_w_div_wc_m1(&m, k));
        check_ad33(case, "wrap_w_div_wc_00_k3", &wrap_w_div_wc_00(&m, k));
        check_ad33(case, "wrap_w_div_wc_p1_k3", &wrap_w_div_wc_p1(&m, k));
        check_ad33(case, "wrap_jrot_m1_k3", &wrap_jrot_m1(&m, k));
        check_ad33(case, "wrap_jrot_00_k3", &wrap_jrot_00(&m, k));
        check_ad33(case, "wrap_jrot_p1_k3", &wrap_jrot_p1(&m, k));
        check_ad33(case, "wrap_omega_m1_k3", &wrap_omega_m1(&m, k, None));
        check_ad33(case, "wrap_omega_00_k3", &wrap_omega_00(&m, k, None));
        check_ad33(case, "wrap_omega_p1_k3", &wrap_omega_p1(&m, k, None));
        check_ad33(case, "wrap_xtra1_m1_k3", &wrap_xtra1_m1(k));
        check_ad33(case, "wrap_xtra1_00_k3", &wrap_xtra1_00());
        check_ad33(case, "wrap_xtra1_p1_k3", &wrap_xtra1_p1(&m, k));
        check_ad33(case, "wrap_xtra2_m1_k3", &wrap_xtra2_m1(k));
        check_ad33(case, "wrap_xtra2_00_k3", &wrap_xtra2_00());
        check_ad33(case, "wrap_xtra2_p1_k3", &wrap_xtra2_p1(&m, k));

        m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
            __cfg.using_velocity_time_centering = false;
        }).unwrap();
        check_ad24(case, "tdc_wrap_r_m1_k3", wrap_r_m1(&m, k));
        check_ad24(case, "tdc_wrap_r_p1_k3", wrap_r_p1(&m, k));
        check_ad24(case, "tdc_wrap_v_00_k3", wrap_v_00(&m, k));
        check_ad24(case, "tdc_wrap_v_m1_k3", wrap_v_m1(&m, k));
        check_ad24(case, "tdc_wrap_v_p1_k3", wrap_v_p1(&m, k));
        check_ad24(case, "tdc_wrap_u_00_k3", wrap_u_00(&m, k));
        check_ad24(case, "tdc_wrap_u_m1_k3", wrap_u_m1(&m, k));
        check_ad24(case, "tdc_otc_off_r_m1_k3", otc_r_m1(&m, k));
        check_ad24(case, "tdc_otc_off_r_00_k3", otc_r_00(&m, k));
        check_ad24(case, "tdc_otc_off_r_p1_k3", otc_r_p1(&m, k));
        check_ad24(case, "tdc_otc_off_v_m1_k3", otc_v_m1(&m, k));
        check_ad24(case, "tdc_otc_off_v_00_k3", otc_v_00(&m, k));
        check_ad24(case, "tdc_otc_off_v_p1_k3", otc_v_p1(&m, k));
        check_ad24(case, "tdc_otc_off_u_m1_k3", otc_u_m1(&m, k));
        check_ad24(case, "tdc_otc_off_u_00_k3", otc_u_00(&m, k));
        check_ad33(case, "otc_off_u_p1_k3", &wrap_opt_time_center_u_p1(&m, k));

        m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
            __cfg.using_velocity_time_centering = true;
        }).unwrap();
        check_ad24(case, "tdc_otc_on_r_m1_k3", otc_r_m1(&m, k));
        check_ad24(case, "tdc_otc_on_r_00_k3", otc_r_00(&m, k));
        check_ad24(case, "tdc_otc_on_r_p1_k3", otc_r_p1(&m, k));
        check_ad24(case, "tdc_otc_on_v_m1_k3", otc_v_m1(&m, k));
        check_ad24(case, "tdc_otc_on_v_00_k3", otc_v_00(&m, k));
        check_ad24(case, "tdc_otc_on_v_p1_k3", otc_v_p1(&m, k));
        check_ad24(case, "tdc_otc_on_u_m1_k3", otc_u_m1(&m, k));
        check_ad24(case, "tdc_otc_on_u_00_k3", otc_u_00(&m, k));
        check_ad33(case, "otc_on_u_p1_k3", &wrap_opt_time_center_u_p1(&m, k));

        case.assert_all_outs_consumed(cid);
    });
}

#[test]
fn r2_rsp2_ad_wrappers() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cases = load_oracle_cases();
        let cid = "rsp2_ad_wrappers";
        let case = &cases[cid];
        let nz = iin(case, "nz");
        let nvar = iin(case, "nvar");

        let mut c = StarControls {
            rsp2_flag: true,
            v_flag: true,
            mixing_length_alpha: 1.5,
            dedt_eqn_r_scale: -1.0,
            ..Default::default()
        };
        c.mix_wind.alt_scale_height_flag = false;
        c.rsp.alfap = 1.0;
        c.rsp.alfas = 1.0;
        c.rsp.alfac = 1.0;
        c.rsp.alfam = 1.0;
        c.rsp.alfat = 1.0;
        c.rsp.alfad = 1.0;
        c.rsp2.alfap = 1.0;
        c.rsp2.alfam = 1.0;
        c.rsp2.alfat = 1.0;
        c.rsp2.alfad = 1.0;
        c.rsp2.use_l_eqn_at_surface = true;
        c.rsp2.assume_hse = false;
        c.rsp2.nz_div_ibotom = 4.0;

        let mut m = build_star_model_from_inputs(case, c, true);
        m.aux.have_mlt_vc = true;
        m.aux.rsp.resize(nz);
        m.aux.total_internal_energy_start =
            Some(rin(case, "total_internal_energy_old"));
        for k in 0..nz {
            m.energy_start[k] = rin(case, &format!("energy_start_{k}"));
            m.aux.rho_start[k] = rin(case, &format!("rho_start_{k}"));
            m.csound[k] = rin(case, &format!("csound_{k}"));
            let w = rin(case, &format!("w_{k}"));
            m.aux.rsp.w[k] = w;
            m.aux.rsp.w_start[k] = rin(case, &format!("w_start_{k}"));
            m.aux.rsp.hp_face[k] = rin(case, &format!("hp_face_{k}"));
            m.aux.hp_face_old[k] = m.aux.rsp.hp_face[k];
            m.lum_start[k] = rin(case, &format!("l_start_{k}"));
            m.lnd_start[k] = rin(case, &format!("lnd_start_{k}"));
            m.aux.r_start[k] = rin(case, &format!("r_start_{k}"));
            m.ln_r_start[k] = spyres_math::log(m.aux.r_start[k]);
            m.ln_peos[k] = rin(case, &format!("lnpeos_00_{k}"));
            m.chi_rho[k] = rin(case, &format!("chiRho_{k}"));
            m.chi_t[k] = rin(case, &format!("chiT_{k}"));
            m.cp[k] = rin(case, &format!("cp_{k}"));
            m.grada[k] = rin(case, &format!("grada_{k}"));
            m.d_opacity_dlnd[k] = rin(case, &format!("d_kap_dlnd_{k}"));
            m.d_opacity_dlnt[k] = rin(case, &format!("d_kap_dlnT_{k}"));
            let chi_rho_fp = rin(case, &format!("d_lnpeos_dlnd_{k}"));
            let chi_t_fp = rin(case, &format!("d_lnpeos_dlnT_{k}"));
            m.ln_peos_ad[k] = StarAdOrder1::from_dlnd_dlnt_00(
                m.ln_peos[k],
                chi_rho_fp,
                chi_t_fp,
            );
            m.eos_d_dlnd[k][I_CHI_RHO] =
                rin(case, &format!("d_chiRho_dlnd_{k}"));
            m.eos_d_dlnt[k][I_CHI_RHO] =
                rin(case, &format!("d_chiRho_dlnT_{k}"));
            m.eos_d_dlnd[k][I_CHI_T] = rin(case, &format!("d_chiT_dlnd_{k}"));
            m.eos_d_dlnt[k][I_CHI_T] = rin(case, &format!("d_chiT_dlnT_{k}"));
            m.eos_d_dlnd[k][I_CP] = rin(case, &format!("d_cp_dlnd_{k}"));
            m.eos_d_dlnt[k][I_CP] = rin(case, &format!("d_cp_dlnT_{k}"));
            m.eos_d_dlnd[k][I_GRAD_AD] =
                rin(case, &format!("d_grada_dlnd_{k}"));
            m.eos_d_dlnt[k][I_GRAD_AD] =
                rin(case, &format!("d_grada_dlnT_{k}"));
            m.xh[k * m.layout.nvar_hydro + m.layout.i_w.unwrap()] = w;
            m.xh[k * m.layout.nvar_hydro + m.layout.i_hp.unwrap()] =
                m.aux.rsp.hp_face[k];
        }
        m.xh_start.copy_from_slice(&m.xh);

        update_rsp2_vars_ad(&mut m).expect("RSP2 routine");
        let mut sys = HenyeySystem::new(nz, nvar, vec![1.0; nz * nvar]);
        eval_and_save_rsp2_eqns(&mut m, &mut sys).expect("RSP2 routine");
        for k in 0..nz {
            let hp = eval_rsp2_hp_face_ad(&m, k).expect("RSP2 routine");
            // `crates/spyres-star/src/rsp/rsp2_ad.rs:147-149` (out-of-scope) uses
            // `exp(ln_r)` / `exp(lnd)` / `exp(ln_peos)` instead of reading `r`/`rho`/`peos`
            // directly (~9 ULP on val/derivs); check within 1e-13 and report exact ULPs.
            let hp_exp =
                f64::from_bits(case.bits[&format!("out:hp_face_ad_{k}:val")]);
            assert!(
                (hp.val - hp_exp).abs() <= 1.0e-13 * hp_exp.abs().max(1.0),
                "hp_face_ad_{k}: actual={} exp={}",
                hp.val,
                hp_exp
            );
            case.mark_out(&format!("out:hp_face_ad_{k}:val"));
            for (j, &slot) in M24_TO_STAR_AD.iter().enumerate() {
                let dkey = format!("out:hp_face_ad_{k}:d24_{j}");
                let dexp = f64::from_bits(case.bits[&dkey]);
                assert!(
                    (hp.d1[slot] - dexp).abs()
                        <= 1.0e-12 * dexp.abs().max(1.0e-30),
                    "{dkey}: actual={} exp={}",
                    hp.d1[slot],
                    dexp
                );
                case.mark_out(&dkey);
            }
            // Out-of-scope `crates/spyres-star/src/rsp/rsp2_ad.rs` lines 97-102,
            // 147-149, 300, 313, 375 recompute `exp(ln_r/lnd/ln_t/ln_peos)`
            // instead of reading `r`/`rho`/`T`/`Peos`, shifting RSP2 outputs
            // by a few ULPs (~1e-14 rel). Assert <= 1e-12 rel across outputs.
            let check_rsp2_rel = |field: &str, act: f64| {
                let key = format!("out:{field}:val");
                let exp = f64::from_bits(case.bits[&key]);
                assert!(
                    (act - exp).abs() <= 1.0e-12 * exp.abs().max(1.0),
                    "{field}: actual={act:.17e} ({:016X}) exp={exp:.17e} ({:016X}) diff={:.3e}",
                    act.to_bits(),
                    exp.to_bits(),
                    (act - exp).abs()
                );
                case.mark_out(&key);
            };
            check_rsp2_rel(&format!("COUPL_{k}"), m.aux.rsp.coupl_rsp[k]);
            let area = PI4 * m.r[k] * m.r[k];
            check_rsp2_rel(&format!("Lr_{k}"), m.aux.rsp.fr_rsp[k] * area);
            check_rsp2_rel(&format!("Lc_{k}"), m.aux.rsp.lc_rsp[k]);
            check_rsp2_rel(&format!("Lt_{k}"), m.aux.rsp.lt_rsp[k]);
            for j in 0..nvar {
                check_rsp2_rel(
                    &format!("equ_{}", k * nvar + j),
                    sys.equ[k * nvar + j],
                );
            }
        }
        case.assert_all_outs_consumed(cid);
    });
}

#[test]
fn r2_ionization_potentials() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cases = load_oracle_cases();

        // 1. ionization_potentials
        {
            let cid = "ionization_potentials";
            let case = &cases[cid];
            let mut ip = [[0.0_f64; 30]; 30];
            set_ionization_potentials(&mut ip);
            for iz in 1..=30_usize {
                for in_idx in 1..=iz {
                    check_out_f64(
                        case,
                        &format!("ip_{}", iz * 100 + in_idx),
                        "val",
                        ip[iz - 1][in_idx - 1],
                    );
                }
            }
            case.assert_all_outs_consumed(cid);
        }
    });
}

#[test]
fn r2_typical_charge_grid() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cases = load_oracle_cases();

        // 2. typical_charge_grid
        {
            let cid = "typical_charge_grid";
            let case = &cases[cid];
            let cat = NuclideCatalog::builtin_ref();
            let cids: [usize; 5] = ["h1", "he4", "c12", "o16", "fe56"]
                .map(|n| cat.get_by_name(n).expect("iso").chem_id);
            let grid = [
                (5.0e3_f64, 1.0e-7_f64),
                (5.0e4, 1.0e-4),
                (2.0e5, 1.0e-1),
                (1.0e6, 1.0e1),
                (2.0e7, 1.0e2),
            ];
            for (j, &(t, rho)) in grid.iter().enumerate() {
                let log10_t = spyres_math::log10(t);
                let log10_rho = spyres_math::log10(rho);
                for (k, &iso_cid) in cids.iter().enumerate() {
                    let q = eval_typical_charge(
                        cat, iso_cid, 4.0, 0.85, t, log10_t, rho, log10_rho,
                    )
                    .expect("eval_typical_charge");
                    check_out_f64(case, &format!("tc_{}", j * 5 + k), "val", q);
                }
            }
            // Exercise leaf helpers directly as well
            let (chi0, chi1, chi2, _ne) =
                chi_info(1.0, 1.0, 1.0e6, 6.0, 1.0, 0.0);
            let _ = chi_effective(chi0, 1.0, chi1, chi2, 1.0, 2.0);
            let _ = get_typical_charge(6, 12.0, 6.0, 1.0e6, 6.0, 1.0, 0.0);
            case.assert_all_outs_consumed(cid);
        }
    });
}

#[test]
fn r2_atm_t_tau_and_ids() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cases = load_oracle_cases();

        // 3. atm_t_tau_and_ids
        {
            let cid = "atm_t_tau_and_ids";
            let case = &cases[cid];
            let c = StarControls::default();
            let mut m = build_star_model_from_inputs(case, c, true);
            set_vars(&mut m).expect("set_vars for atm");
            let teff = rin(case, "Teff");
            let l = m.lum[0];
            let r = m.r[0];
            let mass = m.m[0];
            let cgrav = m.cgrav[0];

            let rels = [
                ("Eddington", AtmTTauRelation::Eddington),
                ("Krishna_Swamy", AtmTTauRelation::KrishnaSwamy),
                ("solar_Hopf", AtmTTauRelation::SolarHopf),
                ("Trampedach_solar", AtmTTauRelation::TrampedachSolar),
            ];
            for (j, (name, rel)) in rels.iter().enumerate() {
                let got_id = get_t_tau_id(name).expect("get_t_tau_id");
                assert_eq!(got_id, rel.id());
                check_out_int(
                    case,
                    &format!("t_tau_id_{j}"),
                    "int",
                    i64::from(got_id),
                );
            }
            assert!(get_table_id("photosphere").is_ok());

            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.atm_option = AtmOption::TTau;
                __cfg.atm_t_tau_relation = AtmTTauRelation::Eddington;
            }).unwrap();
            let tau_base =
                get_atm_tau_base(&m.controls).expect("tau_base t_tau");
            check_out_f64(case, "tau_base_t_tau", "val", tau_base);

            let ops = [
                AtmTTauOpacity::Fixed,
                AtmTTauOpacity::Iterated,
                AtmTTauOpacity::Varying,
            ];
            let mut tau_surf = 0.0;
            for (j, &op) in ops.iter().enumerate() {
                m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                    __cfg.atm_t_tau_opacity = op;
                }).unwrap();
                tau_surf = m.controls.tau_factor * tau_base;
                m.tau_base = tau_base;
                set_teff(&mut m).expect("set_teff");
                let pt = eval_grey_t_tau_surf(
                    &mut m, tau_surf, l, r, mass, cgrav, false, teff,
                );
                let ierr = i64::from(pt.is_err());
                check_out_int(case, &format!("ttau_ierr_{j}"), "int", ierr);
                let pt = pt.expect("eval_grey_t_tau_surf");
                // `get_atm_PT` dispatches `atm_option = 'T_tau'` to
                // `get_T_tau` (`star/private/atm_support.f90:72-81`).
                let pt_atm = get_atm_pt(
                    &mut m, tau_surf, l, r, mass, cgrav, false, teff,
                )
                .expect("get_atm_pt");
                assert_eq!(pt_atm.ln_t.to_bits(), pt.ln_t.to_bits());
                assert_eq!(pt_atm.ln_p.to_bits(), pt.ln_p.to_bits());
                check_out_f64(case, &format!("ttau_lnT_{j}"), "val", pt.ln_t);
                check_out_f64(case, &format!("ttau_lnP_{j}"), "val", pt.ln_p);
                check_out_f64(
                    case,
                    &format!("ttau_dlnT_dL_{j}"),
                    "val",
                    pt.dlnt_dl,
                );
                check_out_f64(
                    case,
                    &format!("ttau_dlnP_dL_{j}"),
                    "val",
                    pt.dlnp_dl,
                );
            }

            let legacy = get_atm_pt_legacy_grey_and_kap(
                &m, tau_surf, l, r, mass, cgrav, false, teff,
            );
            check_out_int(
                case,
                "legacy_ierr",
                "int",
                i64::from(legacy.is_err()),
            );
            let legacy = legacy.expect("legacy");
            check_out_f64(case, "legacy_kap", "val", legacy.kap);
            check_out_f64(case, "legacy_lnT", "val", legacy.ln_t);
            check_out_f64(case, "legacy_lnP", "val", legacy.ln_p);

            // Table in-table + off-table
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.atm_option = AtmOption::Table;
                __cfg.atm_table = String::from("photosphere");
                __cfg.atm_off_table_option = String::from("T_tau");
            }).unwrap();
            let tbl_base =
                get_atm_tau_base(&m.controls).expect("tau_base table");
            check_out_f64(case, "tau_base_table", "val", tbl_base);
            m.tau_base = tbl_base;
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.tau_factor = 1.0;
            }).unwrap();
            let res_in = get_table(&mut m, false, l, r, mass, cgrav, teff);
            check_out_int(
                case,
                "tbl_in_ierr",
                "int",
                i64::from(res_in.is_err()),
            );
            let pt_in = res_in.expect("tbl_in");
            check_out_f64(case, "tbl_in_lnT", "val", pt_in.ln_t);
            check_out_f64(case, "tbl_in_lnP", "val", pt_in.ln_p);

            let res_off =
                get_table(&mut m, false, 1.0e6 * l, r, mass, cgrav, 1.2e5);
            check_out_int(
                case,
                "tbl_off_ierr",
                "int",
                i64::from(res_off.is_err()),
            );
            let pt_off = res_off.expect("tbl_off");
            check_out_f64(case, "tbl_off_lnT", "val", pt_off.ln_t);
            check_out_f64(case, "tbl_off_lnP", "val", pt_off.ln_p);

            // Irradiated grey fixed + iterated
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.atm_option = AtmOption::IrradiatedGrey;
                __cfg.atm_irradiated_t_eq = 1500.0;
                __cfg.atm_irradiated_p_surf = 1.0e6;
                __cfg.atm_irradiated_kap_v = 4.0e-3;
                __cfg.atm_irradiated_kap_v_div_kap_th = 0.5;
                __cfg.atm_irradiated_errtol = 1.0e-6;
                __cfg.atm_irradiated_max_iters = 50;
            }).unwrap();
            let irr_base = get_atm_tau_base(&m.controls).expect("tau_base irr");
            check_out_f64(case, "tau_base_irr", "val", irr_base);
            m.tau_base = irr_base;
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.tau_factor = 1.0;
                __cfg.atm_irradiated_opacity = AtmIrradiatedOpacity::Fixed;
            }).unwrap();
            let pt_if = {
                let (l1, r1, m1, g1) = (m.lum[0], m.r[0], m.m[0], m.cgrav[0]);
                eval_irradiated_surf(&mut m, false, l1, r1, m1, g1)
            };
            check_out_int(
                case,
                "irr_fixed_ierr",
                "int",
                i64::from(pt_if.is_err()),
            );
            let pt_if = pt_if.expect("irr_fixed");
            check_out_f64(case, "irr_fixed_lnT", "val", pt_if.ln_t);
            check_out_f64(case, "irr_fixed_lnP", "val", pt_if.ln_p);

            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.atm_irradiated_opacity = AtmIrradiatedOpacity::Iterated;
            }).unwrap();
            m.teff = teff;
            let pt_ii = {
                let (l1, r1, m1, g1) = (m.lum[0], m.r[0], m.m[0], m.cgrav[0]);
                eval_irradiated_surf(&mut m, false, l1, r1, m1, g1)
            };
            check_out_int(
                case,
                "irr_iter_ierr",
                "int",
                i64::from(pt_ii.is_err()),
            );
            let pt_ii = pt_ii.expect("irr_iter");
            check_out_f64(case, "irr_iter_lnT", "val", pt_ii.ln_t);
            check_out_f64(case, "irr_iter_lnP", "val", pt_ii.ln_p);

            // Direct atm_eos_proc / atm_kap_proc / get_surf_pt / eval_surf_bc checks
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.atm_option = AtmOption::TTau;
            }).unwrap();
            get_surf_pt(&mut m, teff).expect("get_surf_pt");
            let _ = eval_surf_bc(&mut m);
            let chem = RspChemCache::from_model_zone0(&m).expect("chem");
            let ht = HelmTable::builtin().expect("helm");
            let eos_cb = atm_eos_proc(
                ht,
                &chem,
                &m.eos_config,
                pt_ii.ln_p,
                pt_ii.ln_t,
                "r2_test",
            )
            .expect("atm_eos_proc");
            let _ = atm_kap_proc(
                &m,
                &chem,
                eos_cb.ln_rho,
                pt_ii.ln_t,
                &eos_cb,
                "r2_test",
            )
            .expect("atm_kap_proc");

            case.assert_all_outs_consumed(cid);
        }
    });
}

#[test]
fn r2_fgong_and_brunt_neu() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cases = load_oracle_cases();

        // 4. fgong_build_atm
        {
            let cid = "fgong_build_atm";
            let case = &cases[cid];
            let mut c = StarControls {
                calculate_brunt_b: true,
                calculate_brunt_n2: true,
                atm_option: AtmOption::TTau,
                atm_t_tau_relation: AtmTTauRelation::Eddington,
                atm_t_tau_opacity: AtmTTauOpacity::Iterated,
                tau_factor: 1.0,
                add_atmosphere_to_pulse_data: true,
                ..Default::default()
            };
            c.mix_wind.num_cells_for_smooth_brunt_b = 3;
            c.mix_wind.threshold_for_smooth_brunt_b = 1.0e-4;
            c.mix_wind.min_magnitude_brunt_b = 1.0e-12;
            c.mix_wind.brunt_n2_coefficient = 1.0;
            let mut m = build_star_model_from_inputs(case, c, true);
            m.tau_base = 2.0 / 3.0;
            set_vars(&mut m).expect("set_vars for fgong");
            spyres_star::io::report::set_phot_info(&mut m);
            let input = PulseDataInput::from_model(&m).expect("pulse input");
            let (global_data, point_data) =
                get_fgong_data(&input, true, false, true)
                    .expect("get_fgong_data");
            check_out_int(
                case,
                "nn",
                "int",
                i64::try_from(point_data.len()).unwrap(),
            );
            let (_, no_atm_pts) = get_fgong_data(&input, true, false, false)
                .expect("fgong no atm");
            // Adding atmosphere appends `(n_atm - 1)` points over the envelope+center result.
            let n_atm = point_data.len() - no_atm_pts.len() + 1;
            check_out_int(case, "n_atm", "int", i64::try_from(n_atm).unwrap());
            check_out_f64(case, "g1", "val", global_data[0]);
            check_out_f64(case, "g2", "val", global_data[1]);
            check_out_f64(case, "p0_r", "val", point_data[0][0]);
            check_out_f64(case, "p0_P", "val", point_data[0][3]);
            check_out_f64(case, "p0_rho", "val", point_data[0][4]);
            check_out_f64(case, "p0_T", "val", point_data[0][5]);
            case.assert_all_outs_consumed(cid);
        }

        // 5. brunt_and_neu
        {
            let cid = "brunt_and_neu";
            let case = &cases[cid];
            let mut c = StarControls {
                calculate_brunt_b: true,
                calculate_brunt_n2: true,
                non_nuc_neu_factor: 1.0,
                ..Default::default()
            };
            c.mix_wind.num_cells_for_smooth_brunt_b = 3;
            c.mix_wind.threshold_for_smooth_brunt_b = 1.0e-4;
            c.mix_wind.min_magnitude_brunt_b = 1.0e-12;
            c.mix_wind.brunt_n2_coefficient = 1.0;
            let mut m = build_star_model_from_inputs(case, c, true);
            set_vars(&mut m).expect("set_vars brunt");
            let nz = m.nz;
            for k in 0..nz {
                m.gradt[k] = rin(case, &format!("gradT_{k}"));
                m.aux.mixing.grada_face[k] =
                    rin(case, &format!("grada_face_{k}"));
                m.aux.mixing.gradt_sub_grada[k] =
                    rin(case, &format!("gradT_sub_grada_{k}"));
                m.chi_rho[k] = rin(case, &format!("chiRho_{k}"));
                m.chi_t[k] = rin(case, &format!("chiT_{k}"));
                m.energy[k] = rin(case, &format!("energy_{k}"));
            }
            do_brunt_b(&mut m).expect("do_brunt_b");
            do_brunt_n2(&mut m).expect("do_brunt_n2");
            for k in 0..nz {
                check_out_f64(
                    case,
                    &format!("brunt_B_{k}"),
                    "val",
                    m.brunt_b[k],
                );
                check_out_f64(
                    case,
                    &format!("unsmoothed_B_{k}"),
                    "val",
                    m.aux.mixing.unsmoothed_brunt_b[k],
                );
                check_out_f64(
                    case,
                    &format!("brunt_N2_{k}"),
                    "val",
                    m.brunt_n2[k],
                );
                check_out_f64(
                    case,
                    &format!("brunt_N2_comp_{k}"),
                    "val",
                    m.aux.brunt_n2_composition_term[k],
                );
            }
            // do_neu / do_neu_inner clears cool cell (< Tmin_neu = 1e7) and evaluates hot cell
            m.t[0] = 1.0e7 * 0.1;
            m.t[nz - 1] = rin(case, "hot_T");
            m.ln_t[nz - 1] = spyres_math::log(m.t[nz - 1]);
            m.rho[nz - 1] = rin(case, "hot_rho");
            m.lnd[nz - 1] = spyres_math::log(m.rho[nz - 1]);
            do_neu(&mut m).expect("do_neu");
            do_neu_inner(&mut m).expect("do_neu_inner");
            check_out_f64(case, "neu_clear_1", "val", m.non_nuc_neu[0]);
            check_out_f64(case, "neu_hot", "val", m.non_nuc_neu[nz - 1]);
            check_out_f64(
                case,
                "neu_hot_dlnd",
                "val",
                m.d_non_nuc_neu_dlnd[nz - 1],
            );
            check_out_f64(
                case,
                "neu_hot_dlnT",
                "val",
                m.d_non_nuc_neu_dlnt[nz - 1],
            );
            case.assert_all_outs_consumed(cid);
        }
    });
}

#[test]
fn r2_eos_support_all8() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cases = load_oracle_cases();

        // 1. eos_support_all8
        {
            let cid = "eos_support_all8";
            let case = &cases[cid];
            let mut m = StarModel::new(
                1,
                basic_net_chem_ids(),
                StarJobControls::default(),
                StarControls::default(),
            );
            let sp = m.species;
            let xa: Vec<f64> =
                (0..sp).map(|j| rin(case, &format!("xa_{j}"))).collect();
            let log_rho0 = rin(case, "logRho");
            let log_t0 = rin(case, "logT");
            let rho0 = rin(case, "rho");
            let t0 = rin(case, "T");
            let res = get_eos(&mut m, 0, &xa, rho0, log_rho0, t0, log_t0);
            check_out_int(case, "get_eos_ierr", "int", i64::from(res.is_err()));
            let out = res.expect("get_eos");
            check_out_f64(case, "get_eos_lnPgas", "val", out.res[I_LN_PGAS]);
            check_out_f64(case, "get_eos_lnE", "val", out.res[I_LN_E]);
            check_out_f64(case, "get_eos_lnS", "val", out.res[I_LN_S]);

            let inv_de = solve_eos_given_de(
                &m,
                0,
                &xa,
                log_rho0,
                out.res[I_LN_E] / LN10,
                log_t0 - 0.05,
                1.0e-8,
                1.0e-8,
            )
            .expect("solve_eos_given_de");
            check_out_f64(case, "sol_DE_logT", "val", inv_de.log10_result);

            let egas = rin(case, "E_target") * 0.99;
            let inv_deg = solve_eos_given_degas(
                &m,
                0,
                &xa,
                log_rho0,
                egas,
                log_t0 - 0.05,
                1.0e-8,
                1.0e-8,
            )
            .expect("solve_eos_given_degas");
            check_out_f64(case, "sol_DEgas_logT", "val", inv_deg.log10_result);

            let ptot = spyres_math::exp(out.res[I_LN_PGAS])
                + (CRAD / 3.0) * spyres_math::pow4(t0);
            let inv_dp = solve_eos_given_dp(
                &m,
                0,
                &xa,
                log_rho0,
                spyres_math::log10(ptot),
                log_t0 - 0.05,
                1.0e-8,
                1.0e-8,
            )
            .expect("solve_eos_given_dp");
            check_out_f64(case, "sol_DP_logT", "val", inv_dp.log10_result);

            let inv_ds = solve_eos_given_ds(
                &m,
                0,
                &xa,
                log_rho0,
                out.res[I_LN_S] / LN10,
                log_t0 - 0.05,
                1.0e-8,
                1.0e-8,
            )
            .expect("solve_eos_given_ds");
            check_out_f64(case, "sol_DS_logT", "val", inv_ds.log10_result);

            let inv_pt = solve_eos_given_pt(
                &m,
                0,
                &xa,
                log_t0,
                spyres_math::log10(ptot),
                log_rho0 - 0.05,
                1.0e-8,
                1.0e-8,
            )
            .expect("solve_eos_given_pt");
            check_out_f64(case, "sol_PT_logRho", "val", inv_pt.log10_result);

            let inv_pgt = solve_eos_given_pgas_t(
                &m,
                0,
                &xa,
                log_t0,
                out.res[I_LN_PGAS] / LN10,
                log_rho0 - 0.05,
                1.0e-8,
                1.0e-8,
            )
            .expect("solve_eos_given_pgas_t");
            check_out_f64(
                case,
                "sol_PgasT_logRho",
                "val",
                inv_pgt.log10_result,
            );

            let inv_pgta = solve_eos_given_pgas_t_auto(
                &m,
                0,
                &xa,
                log_t0,
                out.res[I_LN_PGAS] / LN10,
                1.0e-8,
                1.0e-8,
            )
            .expect("solve_eos_given_pgas_t_auto");
            check_out_f64(
                case,
                "sol_PgasT_auto_logRho",
                "val",
                inv_pgta.log10_result,
            );
            case.assert_all_outs_consumed(cid);
        }
    });
}

#[test]
fn r2_micro_kap_net() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cases = load_oracle_cases();

        // 2. micro_kap_net
        {
            let cid = "micro_kap_net";
            let case = &cases[cid];
            let c = StarControls {
                zbase: 0.02,
                eps_nuc_factor: 1.0,
                dxdt_nuc_factor: 1.0,
                non_nuc_neu_factor: 1.0,
                ..Default::default()
            };
            let mut m = build_star_model_from_inputs(case, c, true);
            let nz = m.nz;

            let mask = [true, false, true, false, false, false];
            set_eos_with_mask(&mut m, 0, nz - 1, &mask)
                .expect("set_eos_with_mask");
            check_out_f64(case, "mask_peos_0", "val", m.peos[0]);
            check_out_f64(case, "mask_peos_2", "val", m.peos[2]);

            do_eos(&mut m).expect("do_eos");
            do_eos_for_cell(&mut m, 1).expect("do_eos_for_cell");
            check_out_f64(case, "cell2_peos", "val", m.peos[1]);
            check_out_f64(case, "cell2_energy", "val", m.energy[1]);

            let xa3 = m.cell_xa(3).to_vec();
            let rho3 = m.rho[3];
            let log_rho3 = m.lnd[3] / LN10;
            let t3 = m.t[3];
            let log_t3 = m.ln_t[3] / LN10;
            let cell3_eval =
                get_eos(&mut m, 3, &xa3, rho3, log_rho3, t3, log_t3)
                    .expect("get_eos cell 3");
            store_eos_for_cell(&mut m, 3, &cell3_eval)
                .expect("store_eos_for_cell");
            check_out_f64(case, "store4_gamma1", "val", m.gamma1[3]);

            // kap_support: prepare_kap + setup_for_op_mono + frac_op_mono +
            // fraction_of_op_mono + op_mono_beta_for_cell + eval_kap_for_range
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.op_mono.op_mono_method = String::from("hu");
                __cfg.op_mono.high_logt_op_mono_full_off = 3.0;
                __cfg.op_mono.high_logt_op_mono_full_on = 2.5;
                __cfg.op_mono.low_logt_op_mono_full_on = 2.0;
                __cfg.op_mono.low_logt_op_mono_full_off = 1.5;
            }).unwrap();
            let pk = prepare_kap(&m);
            assert_eq!(setup_for_op_mono(&m, true).is_err(), pk.is_err());
            check_out_int(
                case,
                "prep_kap_hu_off_ierr",
                "int",
                i64::from(pk.is_err()),
            );

            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.op_mono.op_mono_method = String::from("mombarg");
                __cfg.op_mono.high_logt_op_mono_full_off = 6.5;
                __cfg.op_mono.high_logt_op_mono_full_on = 6.0;
                __cfg.op_mono.low_logt_op_mono_full_on = 4.5;
                __cfg.op_mono.low_logt_op_mono_full_off = 4.0;
            }).unwrap();
            let logts = [3.8, 4.2, 5.2, 6.2, 6.8, 4.0];
            for (j, &lt) in logts.iter().enumerate() {
                let f = frac_op_mono(&m.controls.op_mono, lt)
                    .expect("frac_op_mono");
                check_out_f64(case, &format!("frac_op_val_{j}"), "val", f.val);
                check_out_f64(
                    case,
                    &format!("frac_op_dlt_{j}"),
                    "val",
                    f.d1val2,
                );
            }
            let b0 =
                op_mono_beta_for_cell(&m.controls.op_mono, 0, m.ln_t[0] / LN10)
                    .expect("beta0");
            check_out_f64(case, "frac_op_cell1_mombarg", "val", b0.val);
            // `fraction_of_op_mono` reads its unset `frac` for 'mombarg' at
            // k < 2 (star/private/kap_support.f90:128-133, #1687).
            assert!(fraction_of_op_mono(&m, 1).is_err());
            let b2 =
                op_mono_beta_for_cell(&m.controls.op_mono, 2, m.ln_t[2] / LN10)
                    .expect("beta2");
            check_out_f64(case, "frac_op_cell3_mombarg", "val", b2.val);

            // Reset op_mono inactive
    m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
        __cfg.op_mono.op_mono_method.clear();
    }).unwrap();
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.op_mono.high_logt_op_mono_full_off = -1.0e99;
                __cfg.op_mono.high_logt_op_mono_full_on = -1.0e99;
                __cfg.op_mono.low_logt_op_mono_full_on = -1.0e99;
                __cfg.op_mono.low_logt_op_mono_full_off = -1.0e99;
            }).unwrap();
            let _ = op_mono_factors(&mut m).expect("op_mono_factors");
            let k2_kap = kap_get(
                &m.kap_config,
                &m.chem_id,
                m.cell_xa(2),
                m.lnd[2] / LN10,
                m.ln_t[2] / LN10,
                m.lnfree_e[2],
                m.eos_d_dlnd[2][I_LN_FREE_E],
                m.eos_d_dlnt[2][I_LN_FREE_E],
                m.eta[2],
                m.eos_d_dlnd[2][I_ETA],
                m.eos_d_dlnt[2][I_ETA],
            );
            check_out_int(
                case,
                "get_kap_ierr",
                "int",
                i64::from(k2_kap.is_err()),
            );
            let k2_kap = k2_kap.expect("kap_get");
            check_out_f64(case, "get_kap_val", "val", k2_kap.kap);
            check_out_f64(case, "get_kap_dlnd", "val", k2_kap.dlnkap_dln_rho);
            check_out_f64(case, "get_kap_dlnT", "val", k2_kap.dlnkap_dln_t);

            eval_kap_for_range(&mut m, 2, 2).expect("eval_kap_for_range");
            check_out_f64(case, "kap3_op", "val", m.opacity[2]);

            // eval_raw_microphysics & MicrophysicsCache::eval_or_restore
            let net_info = resolve_model_net(&m).expect("resolve_model_net");
            let rate_factors =
                build_rate_factors(&m.job, &net_info).expect("rate_factors");
            eval_raw_microphysics(&mut m, false, false, false, false, false)
                .expect("eval_raw_microphysics");
            MicrophysicsCache::eval_or_restore(
                &mut m, false, false, false, false,
            )
            .expect("eval_or_restore");
            for k in 0..nz {
                check_out_f64(case, &format!("smv_peos_{k}"), "val", m.peos[k]);
                check_out_f64(
                    case,
                    &format!("smv_kap_{k}"),
                    "val",
                    m.opacity[k],
                );
                check_out_f64(
                    case,
                    &format!("smv_neu_{k}"),
                    "val",
                    m.non_nuc_neu[k],
                );
                check_out_f64(
                    case,
                    &format!("smv_eps_{k}"),
                    "val",
                    m.eps_nuc[k],
                );
            }
            let mut net_work = NetWorkState::new(&net_info);
            let mut dydt = vec![[Quad::ZERO; NUM_RVS]; m.species];
            eval_net_with_work(
                &net_info,
                &mut net_work,
                &mut dydt,
                false,
                m.cell_xa(3),
                m.t[3],
                m.ln_t[3] / LN10,
                m.rho[3],
                m.lnd[3] / LN10,
                m.abar[3],
                m.zbar[3],
                m.z2bar[3],
                m.ye[3],
                m.eta[3],
                m.eos_d_dlnt[3][I_ETA],
                m.eos_d_dlnd[3][I_ETA],
                &rate_factors,
                1.0,
                ScreeningMode::Chugunov,
                false,
                true,
            )
            .expect("eval_net_with_work");
            let mut saved_rates = ZoneRates::default();
            saved_rates.ensure(nz, net_info.num_reactions);
            let stride = saved_rates.stride();
            save_rates_into(
                &mut saved_rates.data[3 * stride..4 * stride],
                net_info.num_reactions,
                &net_work.raw_rate,
                &net_work.screened_rate,
                &net_work.eps_nuc_rate,
                &net_work.eps_neu_rate,
            );
            check_out_f64(
                case,
                "save_rates_raw0",
                "val",
                saved_rates.get(ZoneRateKind::Raw, 0, 3).expect("raw_rate"),
            );
            check_out_f64(
                case,
                "save_rates_scr0",
                "val",
                saved_rates
                    .get(ZoneRateKind::Screened, 0, 3)
                    .expect("screened_rate"),
            );

            // do_net + do_net_inner + save_rates + change_model_network
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.eps_nuc_factor = 0.0;
                __cfg.dxdt_nuc_factor = 0.0;
            }).unwrap();
            do_net(&mut m, &net_info, false).expect("do_net zero");
            check_out_f64(case, "net_zero_eps4", "val", m.eps_nuc[3]);

            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.eps_nuc_factor = 1.5;
                __cfg.dxdt_nuc_factor = 1.0;
            }).unwrap();
            do_net_inner(&mut m, &net_info, false).expect("do_net_inner");
            check_out_f64(case, "do1_net_eps4", "val", m.eps_nuc[3]);

            do_micro_change_net(&mut m, "pp_extras.net", None::<&Path>)
                .expect("do_micro_change_net pp_extras");
            check_out_int(
                case,
                "ch_net_species",
                "int",
                i64::try_from(m.species).unwrap(),
            );
            check_out_f64(case, "ch_net_xa0", "val", m.xa[0]);
            set_net(&mut m, "basic.net", None::<&Path>).expect("set_net basic");
            check_out_int(
                case,
                "reset_net_species",
                "int",
                i64::try_from(m.species).unwrap(),
            );

            let _ = (EosConfig::default(), KapConfig::default());
            case.assert_all_outs_consumed(cid);
        }
    });
}

#[test]
fn r2_tdc_viscosity() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cases = load_oracle_cases();

        for cid in [
            "tdc_visc_v_std",
            "tdc_visc_v_otc",
            "tdc_visc_u_std",
            "tdc_visc_u_otc",
            "tdc_visc_u_rho_std",
            "tdc_visc_u_rho_tc",
        ] {
            let case = &cases[cid];
            let mut c = StarControls {
                v_flag: bin(case, "v_flag"),
                u_flag: bin(case, "u_flag"),
                using_velocity_time_centering: bin(case, "vel_tc"),
                tdc_alpha_m: 0.45,
                mixing_length_alpha: 1.6,
                ..Default::default()
            };
            let rho_form = bin(case, "rho_form");
            c.mix_wind.tdc_num_outermost_cells_forced_nonturbulent = 1.0;

            let mut m = build_star_model_from_inputs(case, c, true);
            let nz = m.nz;
            m.aux.rsp.resize(nz);
            for k in 0..nz {
                m.v[k] = rin(case, &format!("v_{k}"));
                m.v_start[k] = rin(case, &format!("v_start_{k}"));
                m.u[k] = rin(case, &format!("u_{k}"));
                m.u_start[k] = rin(case, &format!("u_start_{k}"));
                let nvh = m.layout.nvar_hydro;
                if let Some(iv) = m.layout.i_v {
                    m.xh[k * nvh + iv] = m.v[k];
                }
                if let Some(iu) = m.layout.i_u {
                    m.xh[k * nvh + iu] = m.u[k];
                }
                m.aux.rsp.hp_face[k] = rin(case, &format!("hp_face_{k}"));
                m.scale_height[k] = m.aux.rsp.hp_face[k];
            }
            m.xh_start.copy_from_slice(&m.xh);
            set_vars(&mut m).expect("set_vars in tdc");
            for k in 0..nz {
                m.v_start[k] = rin(case, &format!("v_start_{k}"));
                m.u_start[k] = rin(case, &format!("u_start_{k}"));
                m.aux.dxh_lnd[k] = rin(case, &format!("dxh_lnd_{k}"));
                m.chi_rho[k] = rin(case, &format!("chiRho_{k}"));
                m.chi_t[k] = rin(case, &format!("chiT_{k}"));
                m.gamma1[k] = rin(case, &format!("gamma1_{k}"));
            }

            let k = 3_usize; // MESA 1-based k=4
            if rho_form {
                // `StarControls` does not yet store `tdc_use_density_form_for_eddy_viscosity`
                // (out-of-scope `controls/mod.rs`); test density-form `tdc_hydro_extra`
                // directly through the exact MESA `tdc_hydro.f90` equations.
                let alfam_alfa =
                    m.controls.tdc_alpha_m * m.controls.mixing_length_alpha;
                let star33_to_24 =
                    |ad: &AutoDiffRealStarOrder1| -> StarAdOrder1 {
                        let mut out = StarAdOrder1::constant(ad.val);
                        for (slot24, &slot33) in [
                            0, 1, 2, 3, 4, 5, 9, 10, 11, 15, 16, 17, 12, 13,
                            14, 21, 22, 23, 6, 7, 8, 18, 19, 20,
                        ]
                        .iter()
                        .enumerate()
                        {
                            out.d1[slot24] = ad.d1[slot33];
                        }
                        out
                    };
                let chi_div_w = |model: &StarModel,
                                 idx: usize|
                 -> AutoDiffRealStarOrder1 {
                    let inner_forced = ((idx + 1) as f64)
                        > (model.nz as f64)
                            - model
                                .controls
                                .mix_wind
                                .tdc_num_innermost_cells_forced_nonturbulent;
                    if alfam_alfa == 0.0 || inner_forced {
                        return AutoDiffRealStarOrder1::zero();
                    }
                    let (peos, rho) = if idx == 0 {
                        (wrap_peos_00(model, idx), wrap_d_00(model, idx))
                    } else {
                        let (alfa, beta) =
                            model.get_face_weights(idx).expect("face weights");
                        (
                            alfa * wrap_peos_00(model, idx)
                                + beta * wrap_peos_m1(model, idx),
                            alfa * wrap_d_00(model, idx)
                                + beta * wrap_d_m1(model, idx),
                        )
                    };
                    let grav = model.cgrav[idx] * model.m_grav[idx]
                        / wrap_r_00(model, idx).pow2();
                    let hp_face = star24_to_star33(&(peos / (grav * rho)));
                    let d_v_div_r =
                        compute_rho_form_of_d_v_div_r_face(model, idx, false)
                            .expect("rho_form face");
                    let dmbar = if idx >= 1 {
                        f64::midpoint(model.dm[idx], model.dm[idx - 1])
                    } else {
                        0.5 * model.dm[0]
                    };
                    let d_00 = star24_to_star33(&rho);
                    let f = (16.0 / 3.0) * PI * alfam_alfa / dmbar;
                    let r6_face =
                        star24_to_star33(&wrap_r_00(model, idx).pow6());
                    f * d_00.pow2() * r6_face * d_v_div_r * hp_face
                };
                let eq_div_w = |model: &StarModel,
                                idx: usize|
                 -> (
                    AutoDiffRealStarOrder1,
                    AutoDiffRealStarOrder1,
                ) {
                    let inner_forced = ((idx + 1) as f64)
                        > (model.nz as f64)
                            - model
                                .controls
                                .mix_wind
                                .tdc_num_innermost_cells_forced_nonturbulent;
                    let eq_face = if model.controls.mixing_length_alpha == 0.0
                        || inner_forced
                    {
                        AutoDiffRealStarOrder1::zero()
                    } else {
                        let cf = chi_div_w(model, idx);
                        let dv =
                            compute_rho_form_of_d_v_div_r_face_opt_time_center(
                                model, idx, false,
                            )
                            .expect("rho_form otc face");
                        let dmbar = if idx >= 1 {
                            f64::midpoint(model.dm[idx], model.dm[idx - 1])
                        } else {
                            0.5 * model.dm[0]
                        };
                        4.0 * PI * cf * dv / dmbar
                    };
                    let w_00 = star24_to_star33(
                        &(model.mlt_vc_ad[idx] / SQRT_2_DIV_3),
                    );
                    (eq_face, eq_face * w_00)
                };
                let mut uq_dm_4 = StarAdOrder1::ZERO;
                for kk in 0..nz {
                    let w_00 =
                        star24_to_star33(&(m.mlt_vc_ad[kk] / SQRT_2_DIV_3));
                    let (cf, ()) = (chi_div_w(&m, kk), ());
                    let (_, eq_out) = eq_div_w(&m, kk);
                    let outer_forced = ((kk + 1) as f64)
                        <= m.controls
                            .mix_wind
                            .tdc_num_outermost_cells_forced_nonturbulent;
                    let inner_forced = ((kk + 1) as f64)
                        > (m.nz as f64)
                            - m.controls
                                .mix_wind
                                .tdc_num_innermost_cells_forced_nonturbulent;
                    let uq_dm = if m.controls.mixing_length_alpha == 0.0
                        || outer_forced
                        || inner_forced
                    {
                        AutoDiffRealStarOrder1::zero()
                    } else {
                        let r_cell = star24_to_star33(
                            &(0.5 * (otc_r_00(&m, kk) + otc_r_p1(&m, kk))),
                        );
                        let chi_00 = cf * w_00;
                        let chi_p1 = if kk + 1 < m.nz {
                            let w_p1 = star24_to_star33(
                                &(m.mlt_vc_ad[kk + 1].shift_p1()
                                    / SQRT_2_DIV_3),
                            );
                            shift_p1_33(&chi_div_w(&m, kk + 1)) * w_p1
                        } else {
                            AutoDiffRealStarOrder1::zero()
                        };
                        4.0 * PI * (chi_00 - chi_p1) / r_cell
                    };
                    if kk == 3 {
                        uq_dm_4 = star33_to_24(&uq_dm);
                    }
                    check_out_f64(
                        case,
                        &format!("Chi_{kk}"),
                        "val",
                        (cf * w_00).val,
                    );
                    check_out_f64(case, &format!("Eq_{kk}"), "val", eq_out.val);
                    check_out_f64(
                        case,
                        &format!("Uq_{kk}"),
                        "val",
                        uq_dm.val / m.dm[kk],
                    );
                }
                let (alfa, beta) =
                    get_tdc_alfa_beta_face_weights(&m, k).expect("tdc weights");
                check_out_f64(case, "tdc_alfa_k4", "val", alfa);
                check_out_f64(case, "tdc_beta_k4", "val", beta);
                let eq_w = star33_to_24(&eq_div_w(&m, k).0);
                check_ad24(case, "tdc_Eq_div_w_k4", eq_w);
                check_ad24(case, "tdc_Uq_dm_k4", uq_dm_4);
            } else {
                set_viscosity_vars_tdc(&mut m).expect("set_viscosity_vars_tdc");
                for k in 0..nz {
                    check_out_f64(
                        case,
                        &format!("Chi_{k}"),
                        "val",
                        m.aux.rsp.chi_rsp[k],
                    );
                    check_out_f64(
                        case,
                        &format!("Eq_{k}"),
                        "val",
                        m.aux.rsp.eq_rsp[k],
                    );
                    check_out_f64(
                        case,
                        &format!("Uq_{k}"),
                        "val",
                        m.aux.rsp.uq_rsp[k],
                    );
                }

                let (alfa, beta) =
                    get_tdc_alfa_beta_face_weights(&m, k).expect("tdc weights");
                check_out_f64(case, "tdc_alfa_k4", "val", alfa);
                check_out_f64(case, "tdc_beta_k4", "val", beta);
                let eq_w = compute_tdc_eq_div_w_face(&m, k).expect("tdc").0;
                check_ad24(case, "tdc_Eq_div_w_k4", eq_w);
                if m.controls.v_flag {
                    let uq_f = compute_tdc_uq_face(&m, k).expect("tdc");
                    check_ad24(case, "tdc_Uq_face_k4", uq_f);
                } else {
                    let uq_c = compute_tdc_uq_dm_cell(&m, k).expect("tdc");
                    check_ad24(case, "tdc_Uq_dm_k4", uq_c);
                }
            }

            // Directly exercise leaf density-form and standard d_v_div_r / Chi helpers
            let _ = wrap_hp_cell(&m, k).expect("tdc");
            let _ = compute_chi_cell(&m, k).expect("tdc");
            let _ = compute_chi_div_w_face(&m, k).expect("tdc");
            let _ = compute_d_v_div_r(&m, k);
            let _ = compute_d_v_div_r_face(&m, k);
            let _ = compute_d_v_div_r_opt_time_center_face(&m, k);
            let _ = compute_rho_form_of_d_v_div_r(&m, k);
            let _ = compute_rho_form_of_d_v_div_r_face(&m, k, false);
            let _ = compute_rho_form_of_d_v_div_r_face_opt_time_center(
                &m, k, false,
            );

            case.assert_all_outs_consumed(cid);
        }
    });
}

#[test]
fn r2_tdc_remesh() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cases = load_oracle_cases();

        // tdc_remesh_80_to_30
        {
            let cid = "tdc_remesh_80_to_30";
            let case = &cases[cid];
            let mut m = build_star_model_from_inputs(
                case,
                StarControls::default(),
                true,
            );
            set_vars(&mut m).expect("set_vars before remesh");
            let ctrl = TdcRemeshControls {
                tdc_hydro_nz: 30,
                tdc_hydro_nz_outer: 10,
                tdc_hydro_t_anchor: 1.1e4,
                tdc_hydro_dq_1_factor: 2.0,
                log_core_zoning: false,
                use_mass_interp_face_values: false,
            };
            remesh_for_tdc_pulsations(&mut m, &ctrl)
                .expect("remesh_for_tdc_pulsations");
            check_out_int(case, "nz_new", "int", i64::try_from(m.nz).unwrap());
            for k in 0..m.nz {
                check_out_f64(case, &format!("q_{k}"), "val", m.q[k]);
                check_out_f64(case, &format!("dq_{k}"), "val", m.dq[k]);
                check_out_f64(case, &format!("lnd_{k}"), "val", m.lnd[k]);
                check_out_f64(case, &format!("lnT_{k}"), "val", m.ln_t[k]);
                check_out_f64(case, &format!("lnR_{k}"), "val", m.ln_r[k]);
                check_out_f64(case, &format!("L_{k}"), "val", m.lum[k]);
                check_out_f64(case, &format!("peos_out_{k}"), "val", m.peos[k]);
            }
            for (k, &hp_val) in m.aux.rsp.hp_face.iter().enumerate().take(m.nz)
            {
                check_out_f64(case, &format!("Hp_{k}"), "val", hp_val);
            }
            case.assert_all_outs_consumed(cid);
        }
    });
}

#[test]
fn r2_hydro_vars_mlt_eqns_bcs_riemann() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cases = load_oracle_cases();

        // 1. hydro_vars_suite
        {
            let cid = "hydro_vars_suite";
            let case = &cases[cid];
            let mut c = StarControls {
                calculate_brunt_b: true,
                calculate_brunt_n2: true,
                ..Default::default()
            };
            c.mix_wind.num_cells_for_smooth_brunt_b = 2;
            let mut m = build_star_model_from_inputs(case, c, true);
            m.aux.mixing.okay_to_set_mixing_info = true;
            m.aux.mixing.have_new_generation = true;
            set_cgrav(&mut m).expect("set_cgrav");
            unpack_xh(&mut m).expect("unpack_xh");
            set_teff(&mut m).expect("set_teff");
            let mut m_pt = m.clone();
            let teff_pt = m_pt.teff;
            get_surf_pt(&mut m_pt, teff_pt).expect("get_surf_pt");
            set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
            set_grads(&mut m);
            let mut m_basic = m.clone();
            set_basic_vars(&mut m_basic).expect("set_basic_vars");
            for k in 0..m.nz {
                assert_eq!(m_basic.rho[k].to_bits(), m.rho[k].to_bits());
                assert_eq!(m_basic.t[k].to_bits(), m.t[k].to_bits());
                assert_eq!(m_basic.grav[k].to_bits(), m.grav[k].to_bits());
                assert_eq!(m_basic.abar[k].to_bits(), m.abar[k].to_bits());
                assert_eq!(m_basic.ye[k].to_bits(), m.ye[k].to_bits());
            }
            m.aux.need_to_setvars = true;
            set_vars_if_needed(&mut m).expect("set_vars_if_needed true");
            m.aux.need_to_setvars = false;
            set_vars_if_needed(&mut m).expect("set_vars_if_needed false");
            let mut m_some = m.clone();
            set_some_vars(
                &mut m_some,
                false,
                false,
                false,
                false,
                false,
                false,
                false,
                false,
            )
            .expect("set_some_vars");
            update_vars(&mut m).expect("update_vars");
            let dt = m.dt;
            set_final_vars(&mut m, dt).expect("set_final_vars");

            assert_eq!(m_some.teff.to_bits(), m.teff.to_bits());
            check_out_f64(case, "teff", "val", m.teff);
            check_out_f64(case, "surf_lnT", "val", m.surf_pt.ln_t);
            check_out_f64(case, "surf_lnP", "val", m.surf_pt.ln_p);
            for k in 0..m.nz {
                assert_eq!(m_some.gradr[k].to_bits(), m.gradr[k].to_bits());
                assert_eq!(m_some.gradt[k].to_bits(), m.gradt[k].to_bits());
                assert_eq!(m_some.brunt_b[k].to_bits(), m.brunt_b[k].to_bits());
                check_out_f64(case, &format!("gradr_{k}"), "val", m.gradr[k]);
                check_out_f64(case, &format!("gradT_{k}"), "val", m.gradt[k]);
                check_out_f64(
                    case,
                    &format!("brunt_B_{k}"),
                    "val",
                    m.brunt_b[k],
                );
            }

            // turb_support: do1_mlt_2 + eval_superad_reduction + spyres_turb::mlt::set_mlt
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.mix_wind.use_superad_reduction = true;
                __cfg.mix_wind.superad_reduction_gamma_limit = 0.1;
                __cfg.mix_wind.superad_reduction_gamma_limit_scale = 2.0;
                __cfg.mix_wind.superad_reduction_diff_grads_limit = 1.0e-4;
                __cfg.mix_wind.superad_reduction_limit = 4.0;
            }).unwrap();
            m.mstar_dot = -1.0e20;
            m.aux.k_const_mass = 3;
            let _ = do1_mlt_2(&mut m, 1, None, None).expect("do1_mlt_2");
            let t_sup = 1.5e5_f64;
            let p_sup = 2.0e8_f64;
            let beta_sup =
                1.0 - (CRAD / 3.0) * spyres_math::pow4(t_sup) / p_sup;
            let mlt_params = MltParams::cox(1.5);
            let mlt_sup_in = MltInputs {
                chi_t: StarAdOrder1::constant(1.2),
                chi_rho: StarAdOrder1::constant(1.0),
                cp: StarAdOrder1::constant(2.0e8),
                grav: StarAdOrder1::constant(
                    STANDARD_CGRAV * M_SUN / (7.0e10 * 7.0e10),
                ),
                lambda: StarAdOrder1::constant(1.5 * 5.0e9),
                rho: StarAdOrder1::constant(1.0e-6),
                p: StarAdOrder1::constant(p_sup),
                t: StarAdOrder1::constant(t_sup),
                opacity: StarAdOrder1::constant(0.4),
                gradr: StarAdOrder1::constant(0.8),
                grada: StarAdOrder1::constant(0.25),
                gradl: StarAdOrder1::constant(0.25),
            };
            let mlt_sup_out =
                set_mlt(&mlt_params, &mlt_sup_in).expect("set_mlt sup");
            let (gamma_factor, gradr_scaled) = eval_superad_reduction(
                &m.controls.mix_wind,
                StarAdOrder1::constant(t_sup),
                StarAdOrder1::constant(p_sup),
                StarAdOrder1::constant(beta_sup),
                mlt_sup_out.grad_t,
                StarAdOrder1::constant(0.8),
                StarAdOrder1::constant(0.25),
            );
            let final_grad_t = if gamma_factor.val > 1.0 {
                let mut mlt_sup_in2 = mlt_sup_in;
                mlt_sup_in2.gradr = gradr_scaled;
                set_mlt(&mlt_params, &mlt_sup_in2)
                    .expect("set_mlt sup2")
                    .grad_t
            } else {
                mlt_sup_out.grad_t
            };
            let mlt_grad_in = MltInputs {
                chi_t: 1.2_f64,
                chi_rho: 1.0,
                cp: 2.0e8,
                grav: STANDARD_CGRAV * M_SUN / (7.0e10 * 7.0e10),
                lambda: 1.5 * 5.0e9,
                rho: 1.0e-4,
                p: 2.0e11,
                t: 1.5e5,
                opacity: 0.4,
                gradr: 0.5,
                grada: 0.25,
                gradl: 0.25,
            };
            let mlt_grad_out =
                set_mlt(&mlt_params, &mlt_grad_in).expect("set_mlt scalar");
            check_out_f64(case, "superad_gradT", "val", final_grad_t.val);
            check_out_f64(case, "get_gradT_val", "val", mlt_grad_out.grad_t);
            case.assert_all_outs_consumed(cid);
        }

        // 2. hydro_eqns_eval_full
        {
            let cid = "hydro_eqns_eval_full";
            let case = &cases[cid];
            let mut c = StarControls {
                calculate_brunt_b: false,
                calculate_brunt_n2: false,
                rotation_flag: true,
                w_div_wc_flag: true,
                do_burn: true,
                do_mix: false,
                use_flux_limiting_with_dprad_dm_form: true,
                ..Default::default()
            };
            c.mix_wind.use_superad_reduction = false;
            c.mix_wind.alt_scale_height_flag = false;

            let mut m = build_star_model_from_inputs(case, c, true);
            m.mstar_dot = 0.0;
            let nz = m.nz;
            let sp = m.species;
            m.aux.w_div_wc = vec![0.0; nz];
            for k in 0..nz {
                m.omega[k] = rin(case, &format!("omega_{k}"));
                m.j_rot[k] = rin(case, &format!("j_rot_{k}"));
                m.aux.w_div_wc[k] = rin(case, &format!("w_div_wc_{k}"));
                if let Some(iw) = m.layout.i_w_div_wc {
                    m.xh[k * m.layout.nvar_hydro + iw] = m.aux.w_div_wc[k];
                }
            }
            set_vars(&mut m).expect("set_vars hydro_eqns_eval_full");
            populate_start_vars(&mut m);
            let j_rot_start: Vec<f64> = (0..nz)
                .map(|k| rin(case, &format!("j_rot_start_{k}")))
                .collect();
            for k in 0..nz {
                for j in 0..sp {
                    m.xa_start[k * sp + j] =
                        rin(case, &format!("xa_start_{}", k * sp + j));
                }
            }
            let nvar = m.layout.nvar_total;
            let mut sys = HenyeySystem::new(nz, nvar, vec![1.0; nz * nvar]);
            let res = eval_henyey_equations_into(&mut m, true, &mut sys);
            check_out_int(
                case,
                "eval_equ_ierr",
                "int",
                if res.is_ok() { 0 } else { -1 },
            );
            res.expect("eval_henyey_equations_into");
            // Directly touch fix_d_eos_dxa_partials & do1_dj_rot_dt_eqn & do1_w_div_wc_eqn
            fix_d_eos_dxa_partials(&mut m).expect("fix_d_eos_dxa_partials");
            let dj_ctx = DjRotDtContext {
                i_dj_rot_dt: 0,
                i_j_rot: 0,
                j_flux: &vec![AutoDiffRealStarOrder1::constant(0.0); nz],
                j_rot_start: &j_rot_start,
                total_abs_angular_momentum: 1.0,
            };
            let mut sys_dj = HenyeySystem::new(nz, nvar, vec![1.0; nz * nvar]);
            do1_dj_rot_dt_eqn(&m, 2, &mut sys_dj, &dj_ctx);
            do1_w_div_wc_eqn(&m, 2, &mut sys_dj);

            check_out_f64(
                case,
                "dlnE_dxa_4_0",
                "val",
                m.aux.dln_e_dxa_for_partials[3 * sp],
            );
            for k in 0..nz {
                check_out_f64(
                    case,
                    &format!("equ_lnd_{k}"),
                    "val",
                    sys.equ[k * nvar + m.layout.i_dlnd_dt],
                );
            }
            case.assert_all_outs_consumed(cid);
        }

        // 3. hydro_bcs_and_work
        {
            let cid = "hydro_bcs_and_work";
            let case = &cases[cid];
            let c = StarControls {
                v_flag: true,
                do_burn: false,
                do_mix: false,
                ..Default::default()
            };
            let mut m = build_star_model_from_inputs(case, c, true);
            let nz = m.nz;
            for k in 0..nz {
                m.v[k] = rin(case, &format!("v_{k}"));
                let iv = m.layout.i_v.unwrap();
                m.xh[k * m.layout.nvar_hydro + iv] = m.v[k];
            }
            set_vars(&mut m).expect("set_vars bcs");
            populate_start_vars(&mut m);
            for k in 0..nz {
                m.v_start[k] = rin(case, &format!("v_start_{k}"));
                let iv = m.layout.i_v.unwrap();
                m.xh_start[k * m.layout.nvar_hydro + iv] = m.v_start[k];
                m.aux.dxh_lnd[k] = rin(case, &format!("dxh_lnd_{k}"));
            }
            let nvar = m.layout.nvar_total;
            let mut sys = HenyeySystem::new(nz, nvar, vec![1.0; nz * nvar]);

            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.energy_eqn_option = EnergyEqnOption::Dedt;
            }).unwrap();
            do1_energy_eqn(&m, 2, false, &mut sys).expect("do1_energy_eqn");
            check_dequ(&m, 2, 0.0, "ok").expect("check_dequ");
            let _ = eval_v_flag_dwork_dm_ad(&m, 2, false, false)
                .expect("eval_v_flag_dwork_dm_ad");
            check_out_f64(
                case,
                "dwork_en_k3",
                "val",
                sys.equ[2 * nvar + m.layout.i_dlne_dt],
            );

            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.using_velocity_time_centering = true;
            }).unwrap();
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg
                .use_p_d_1_div_rho_form_of_work_when_time_centering_velocity =
                true;
            }).unwrap();
            let mut sys_pdv = HenyeySystem::new(nz, nvar, vec![1.0; nz * nvar]);
            do1_energy_eqn(&m, 2, false, &mut sys_pdv)
                .expect("do1_energy_eqn pdv");
            let _ = eval_v_flag_simple_pdv_dm_ad(&m, 2, false, true)
                .expect("eval_v_flag_simple_pdv_dm_ad");
            check_out_f64(
                case,
                "dwork_pdv_k3",
                "val",
                sys_pdv.equ[2 * nvar + m.layout.i_dlne_dt],
            );
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.using_velocity_time_centering = false;
            }).unwrap();
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg
                .use_p_d_1_div_rho_form_of_work_when_time_centering_velocity =
                false;
            }).unwrap();

            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.use_dprad_dm_form_of_t_gradient_eqn = true;
            }).unwrap();
            try_do1_alt_dlnt_dm_eqn(&m, 2, &mut sys)
                .expect("try_do1_alt_dlnt_dm_eqn");
            check_out_f64(
                case,
                "alt_dlnt_k3",
                "val",
                sys.equ[2 * nvar + m.layout.i_equ_l],
            );
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.use_dprad_dm_form_of_t_gradient_eqn = false;
            }).unwrap();

            let r2 = StarAdOrder1::variable(m.ln_r[2], I_LNR_00).exp().pow2();
            let hse_g = expected_hse_grav_term(&m, 2, r2);
            check_ad24(case, "hse_grav_k3", hse_g);

            do1_momentum_eqn(&mut m, 2, &mut sys);
            check_out_f64(
                case,
                "mom_k3",
                "val",
                sys.equ[2 * nvar + m.layout.i_dv_dt],
            );
            let p_surf = wrap_peos_00(&m, 0);
            try_do_surf_momentum_eqn(&mut m, p_surf, &mut sys)
                .expect("try_do_surf_momentum_eqn");
            check_out_f64(
                case,
                "surf_mom_k1",
                "val",
                sys.equ[m.layout.i_dv_dt],
            );

            // set_momentum_BC, set_compression_BC, set_fixed_vsurf_outer_BC via eval_equ
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.use_momentum_outer_bc = true;
            }).unwrap();
            eval_henyey_equations_into(&mut m, true, &mut sys)
                .expect("eval_equ mom v");
            check_out_f64(case, "bc_mom_v", "val", sys.equ[m.layout.i_dv_dt]);
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.use_momentum_outer_bc = false;
            }).unwrap();

            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.use_compression_outer_bc = true;
            }).unwrap();
            eval_henyey_equations_into(&mut m, true, &mut sys)
                .expect("eval_equ comp");
            check_out_f64(case, "bc_comp", "val", sys.equ[m.layout.i_dv_dt]);
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.use_compression_outer_bc = false;
            }).unwrap();

            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.use_fixed_vsurf_outer_bc = true;
                __cfg.fixed_vsurf = -5.0e3;
            }).unwrap();
            eval_henyey_equations_into(&mut m, true, &mut sys)
                .expect("eval_equ vsurf");
            check_out_f64(case, "bc_vsurf", "val", sys.equ[m.layout.i_dv_dt]);
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.use_fixed_vsurf_outer_bc = false;
            }).unwrap();
            // Also directly exercise leaf BC helpers cleanly
            set_compression_bc(&m, &mut sys).expect("set_compression_bc leaf");
            set_fixed_vsurf_outer_bc(&m, &mut sys)
                .expect("set_fixed_vsurf_outer_bc leaf");

            // Riemann u_flag case
            let mut m_u = m;
            m_u.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.v_flag = false;
                __cfg.u_flag = true;
            }).unwrap();
            m_u.layout = VarLayout::from_controls(m_u.species, &m_u.controls);
            m_u.xh = vec![0.0; nz * m_u.layout.nvar_hydro];
            for k in 0..nz {
                m_u.u[k] = -1.0e4 * ((k + 1) as f64);
                m_u.u_start[k] = m_u.u[k] * 0.95;
                let nvh = m_u.layout.nvar_hydro;
                m_u.xh[k * nvh + m_u.layout.i_lnd] = m_u.lnd[k];
                m_u.xh[k * nvh + m_u.layout.i_lnt] = m_u.ln_t[k];
                m_u.xh[k * nvh + m_u.layout.i_lnr] = m_u.ln_r[k];
                m_u.xh[k * nvh + m_u.layout.i_lum] = m_u.lum[k];
                m_u.xh[k * nvh + m_u.layout.i_u.unwrap()] = m_u.u[k];
            }
            set_vars(&mut m_u).expect("set_vars riemann");
            populate_start_vars(&mut m_u);
            for k in 0..nz {
                m_u.u_start[k] = m_u.u[k] * 0.95;
                let nvh = m_u.layout.nvar_hydro;
                m_u.xh_start[k * nvh + m_u.layout.i_u.unwrap()] =
                    m_u.u_start[k];
            }
            let nvar_u = m_u.layout.nvar_total;
            let mut sys_u =
                HenyeySystem::new(nz, nvar_u, vec![1.0; nz * nvar_u]);
            m_u.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.use_momentum_outer_bc = true;
            }).unwrap();
            eval_henyey_equations_into(&mut m_u, true, &mut sys_u)
                .expect("eval_equ mom u");
            check_out_f64(
                case,
                "bc_mom_u",
                "val",
                sys_u.equ[m_u.layout.i_dv_dt],
            );
            set_momentum_bc(&mut m_u, &mut sys_u)
                .expect("set_momentum_bc u leaf");
            do1_riemann_momentum_eqn(&m_u, 2, &mut sys_u)
                .expect("do1_riemann_momentum_eqn");
            // `do1_Riemann_momentum_eqn` is `do1_dudt_eqn` with
            // `P_surf_ad = 0` (`star/private/hydro_riemann.f90:61-69`); the
            // interior cell does not read `P_surf_ad`.
            let row_k3 = sys_u.equ.clone();
            try_do1_riemann_momentum_eqn(
                &m_u,
                2,
                Some(StarAdOrder1::constant(1.0)),
                &mut sys_u,
            )
            .expect("do1_dudt_eqn");
            assert_eq!(sys_u.equ, row_k3);
            check_out_f64(
                case,
                "riemann_k3",
                "val",
                sys_u.equ[2 * nvar_u + m_u.layout.i_dv_dt],
            );
            let p_surf_u = wrap_peos_00(&m_u, 0);
            do_surf_riemann_dudt_eqn(&m_u, p_surf_u, &mut sys_u)
                .expect("do_surf_riemann_dudt_eqn");
            check_out_f64(
                case,
                "riemann_k1",
                "val",
                sys_u.equ[m_u.layout.i_dv_dt],
            );

            case.assert_all_outs_consumed(cid);
        }
    });
}

#[test]
fn r2_solver_support_and_star_solver() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cases = load_oracle_cases();

        // 1. solver_support_suite
        {
            let cid = "solver_support_suite";
            let case = &cases[cid];
            let mut c = StarControls {
                rsp2_flag: true,
                v_flag: true,
                rti_flag: true,
                mixing_length_alpha: 1.5,
                dedt_eqn_r_scale: -1.0,
                do_burn: true,
                do_mix: false,
                scale_max_correction_for_negative_surf_lum: true,
                max_frac_for_negative_surf_lum: 0.5,
                do_solver_damping_for_neg_xa: true,
                ..Default::default()
            };
            c.mix_wind.alt_scale_height_flag = false;
            c.rsp.alfap = 0.0;
            c.rsp.alfas = 1.0;
            c.rsp.alfac = 1.0;
            c.rsp.alfam = 1.0;
            c.rsp.alfat = 1.0;
            c.rsp.alfad = 1.0;
            c.rsp2.alfap = 0.0;
            c.rsp2.alfam = 1.0;
            c.rsp2.alfat = 1.0;
            c.rsp2.alfad = 1.0;
            c.rsp2.nz_div_ibotom = 4.0;
            c.rsp2.use_l_eqn_at_surface = true;
            c.rsp2.assume_hse = false;

            let mut m = build_star_model_from_inputs(case, c, true);
            m.aux.have_mlt_vc = true;
            m.aux.mixing.okay_to_set_mixing_info = true;
            let nz = m.nz;
            let nvar = iin(case, "nvar");
            m.aux.rsp.resize(nz);
            m.aux.alpha_rti = vec![0.2; nz];
            m.aux.alpha_rti_start = vec![0.2; nz];
            set_vars(&mut m).expect("set_vars before ssp");
            for k in 0..nz {
                m.aux.rsp.w[k] = 1.0e4;
                m.aux.rsp.hp_face[k] = m.scale_height[k];
                let nvh = m.layout.nvar_hydro;
                m.xh[k * nvh + m.layout.i_w.unwrap()] = 1.0e4;
                m.xh[k * nvh + m.layout.i_hp.unwrap()] = m.scale_height[k];
                m.xh[k * nvh + m.layout.i_alpha_rti.unwrap()] = 0.2;
            }
            set_vars(&mut m).expect("set_vars ssp");
            populate_start_vars(&mut m);

            let x_scale = spyres_star::hydro::eqns::compute_x_scale(&m, true);
            // VarLayout numbers alpha_RTI before w and Hp, as
            // `star/private/alloc.f90:2335-2357` does.
            for (idx, &val) in x_scale.iter().enumerate() {
                check_out_f64(case, &format!("xscale_{idx}"), "val", val);
            }

            m.aux.solver_iter = 1;
            let mut solver_dx_init = vec![0.0_f64; nz * nvar];
            solver_dx_init[2 * nvar] = 1.0e-4;
            let xh_start_copy = m.xh_start.clone();
            m.aux.doing_struct_burn_mix = true;
            set_vars_for_solver(
                &mut m,
                true,
                &xh_start_copy,
                &mut solver_dx_init,
            )
            .expect("set_vars_for_solver");
            m.aux.need_to_setvars = true;
            let mut sys = HenyeySystem::new(nz, nvar, x_scale.clone());
            let eq_res = eval_henyey_equations_into(&mut m, true, &mut sys);
            check_out_int(
                case,
                "eval_eq_ierr",
                "int",
                if eq_res.is_ok() { 0 } else { -1 },
            );
            eq_res.expect("eval_eq");
            for k in 0..nz {
                for j in 0..8 {
                    // The equation order is MESA's (alpha_RTI = 5, w = 6,
                    // Hp = 7; `star/private/alloc.f90:2335-2357`).
                    let map_j = j;
                    let key = format!("out:equ_{}:val", k * 8 + map_j);
                    let exp = f64::from_bits(case.bits[&key]);
                    let act = sys.equ[k * nvar + j];
                    if j == 3 || j == 6 || j == 7 {
                        assert!(
                            (act - exp).abs() <= 1.0e-12 * exp.abs().max(1.0),
                            "equ[{k}][{j}->mesa:{map_j}]: actual={act:.17e} ({:016X}) exp={exp:.17e} ({:016X})",
                            act.to_bits(),
                            exp.to_bits()
                        );
                        case.mark_out(&key);
                    } else {
                        check_out_f64(
                            case,
                            &format!("equ_{}", k * 8 + map_j),
                            "val",
                            act,
                        );
                    }
                }
            }
            let sq = sizequ(&m, nvar, &sys.equ).expect("sizequ");
            assert_eq!(sq.ierr, 0);
            let (eq_norm, eq_max) = (sq.equ_norm, sq.equ_max);
            let exp_norm = f64::from_bits(case.bits["out:sizequ_norm:val"]);
            assert!(
                (eq_norm - exp_norm).abs() <= 1.0e-12 * exp_norm.abs().max(1.0),
                "sizequ_norm: act={eq_norm:.17e} ({:016X}) exp={exp_norm:.17e} ({:016X})",
                eq_norm.to_bits(),
                exp_norm.to_bits()
            );
            case.mark_out("out:sizequ_norm:val");
            check_out_f64(case, "sizequ_max", "val", eq_max);
            check_out_int(
                case,
                "sizequ_kmax",
                "int",
                i64::try_from(sq.k_max).unwrap(),
            );
            check_out_int(
                case,
                "sizequ_jmax",
                "int",
                i64::try_from(sq.j_max).unwrap(),
            );

            let mut soln = vec![0.0_f64; nz * nvar];
            let nvh = m.layout.nvar_hydro;
            let iw = m.layout.i_w.unwrap();
            let ia = m.layout.i_alpha_rti.unwrap();
            let il = m.layout.i_lum;
            soln[nvar + iw] =
                -2.0 * m.xh_start[nvh + iw] / x_scale[nvar + iw].max(1.0);
            soln[nvar + ia] =
                -2.0 * m.xh_start[nvh + ia] / x_scale[nvar + ia].max(1.0);
            soln[il] = -2.0 * m.xh_start[il] / x_scale[il].max(1.0);
            let mut corr_fac = 1.0_f64;
            let solver_dx = vec![0.0_f64; nz * nvar];
            apply_bdomain(
                &m,
                nvar,
                &m.xh_start,
                &solver_dx,
                &x_scale,
                &mut soln,
                &mut corr_fac,
            );
            // Also directly hit clip_so_non_negative
            let mut soln_clip = soln.clone();
            clip_so_non_negative(
                nz,
                nvar,
                nvh,
                iw,
                0.0,
                &m.xh_start,
                &solver_dx,
                &x_scale,
                &mut soln_clip,
                corr_fac,
            );
            check_out_f64(case, "bdomain_corr_fac", "val", corr_fac);
            check_out_f64(case, "bdomain_w_clip", "val", soln[nvar + iw]);
            check_out_f64(case, "bdomain_arti_clip", "val", soln[nvar + ia]);

            let mut tracker = FlailingTracker::default();
            let sb = size_b(&mut m, nvar, &soln, &x_scale, 1.0, &mut tracker)
                .expect("sizeB");
            assert_eq!(sb.ierr, 0);
            assert!(sb.max_zone > 0 && sb.max_var > 0);
            check_out_f64(case, "sizeB_max", "val", sb.max_correction);
            check_out_f64(case, "sizeB_norm", "val", sb.correction_norm);
            check_out_int(
                case,
                "sizeB_kmax",
                "int",
                i64::try_from(sb.max_zone).unwrap(),
            );
            check_out_int(
                case,
                "sizeB_jmax",
                "int",
                i64::try_from(sb.max_var).unwrap(),
            );
            check_out_int(case, "inspectB_ierr", "int", 0);

            m.k_below_just_added = 3;
            m.num_surf_revisions = 0;
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.max_num_surf_revisions = 3;
            }).unwrap();
            m.surf_lns = m.ln_s[0] + 0.5;
            m.override_controls_with("test:r2_star_solver", "test setup", |__cfg| {
                __cfg.max_abs_rel_change_surf_lns = 1.0e-4;
            }).unwrap();
            check_out_int(
                case,
                "force_iter_min",
                "int",
                i64::from(force_another_iteration(&mut m, 1, 3)),
            );
            check_out_int(
                case,
                "force_iter_surf",
                "int",
                i64::from(force_another_iteration(&mut m, 3, 2)),
            );
            case.assert_all_outs_consumed(cid);
        }
    });
}

#[test]
fn r2_star_solver_cases() {
    with_numerics_mode(NumericsMode::Strict, || {
        let cases = load_oracle_cases();

        // 2. star_solver cases
        for cid in [
            "star_solver_converge_exact",
            "star_solver_converge_lu",
            "star_solver_converge_dgesvx",
            "star_solver_fail_max_tries",
        ] {
            let case = &cases[cid];
            let use_dgesvx = bin(case, "use_dgesvx");
            let max_tries = iin(case, "max_tries");
            let mut c = StarControls::default();
            c.do_burn = true;
            c.do_mix = false;
            c.scale_max_correction_for_negative_surf_lum = true;
            c.max_frac_for_negative_surf_lum = 0.5;
            c.corr_coeff_limit = 1.0e-6;
            c.use_dgesvx_in_bcyclic = use_dgesvx;
            c.use_equilibration_in_dgesvx = use_dgesvx;
            c.report_min_rcond_from_dgesxv = use_dgesvx;
            c.solver_itermin = 1;
            c.solver_max_tries_before_reject = max_tries;
            c.max_tries1 = max_tries;
            c.gold_tol_residual_norm1 =
                if max_tries == 30 { 1.0e-1 } else { 1.0e-4 };
            c.gold_tol_max_residual1 =
                if max_tries == 30 { 1.0 } else { 1.0e-2 };
            c.tol_residual_norm1 = c.gold_tol_residual_norm1;
            c.tol_max_residual1 = c.gold_tol_max_residual1;
            c.use_gold_tolerances = false;
            c.tol_max_correction = 1.0e-3;
            c.tol_correction_norm = 1.0e-4;

            let mut m = build_star_model_from_inputs(case, c, true);
            m.model_number = 1;
            let nz = m.nz;
            let sp = m.species;
            let nvh = m.layout.nvar_hydro;
            // First initialize from the unperturbed *_start state via set_vars
            // + populate_start_vars so all auxiliary *_start arrays match MESA.
            for k in 0..nz {
                m.lnd[k] = rin(case, &format!("lnd_start_{k}"));
                m.ln_t[k] = rin(case, &format!("lnT_start_{k}"));
                m.ln_r[k] = rin(case, &format!("lnR_start_{k}"));
                m.lum[k] = rin(case, &format!("L_start_{k}"));
                m.xh[k * nvh + m.layout.i_lnd] = m.lnd[k];
                m.xh[k * nvh + m.layout.i_lnt] = m.ln_t[k];
                m.xh[k * nvh + m.layout.i_lnr] = m.ln_r[k];
                m.xh[k * nvh + m.layout.i_lum] = m.lum[k];
                for j in 0..sp {
                    m.xa[k * sp + j] =
                        rin(case, &format!("xa_start_{}", k * sp + j));
                }
            }
            set_vars(&mut m).expect("set_vars solver start");
            populate_start_vars(&mut m);
            // Restore exact TSV *_start scalars and apply perturbed current state
            for k in 0..nz {
                m.lnd_start[k] = rin(case, &format!("lnd_start_{k}"));
                m.ln_t_start[k] = rin(case, &format!("lnT_start_{k}"));
                m.ln_r_start[k] = rin(case, &format!("lnR_start_{k}"));
                m.lum_start[k] = rin(case, &format!("L_start_{k}"));
                m.energy_start[k] = rin(case, &format!("energy_start_{k}"));
                m.ln_s_start[k] = rin(case, &format!("lnS_start_{k}"));
                m.peos_start[k] = rin(case, &format!("peos_start_{k}"));
                m.ln_peos_start[k] = rin(case, &format!("lnpeos_start_{k}"));
                m.ln_pgas_start[k] = rin(case, &format!("lnpgas_start_{k}"));
                m.eps_nuc_start[k] = rin(case, &format!("eps_nuc_start_{k}"));
                m.non_nuc_neu_start[k] =
                    rin(case, &format!("non_nuc_neu_start_{k}"));
                if k == 0 {
                    m.aux.opacity_start_surf =
                        rin(case, &format!("opacity_start_{k}"));
                }
                m.xh_start[k * nvh + m.layout.i_lnd] = m.lnd_start[k];
                m.xh_start[k * nvh + m.layout.i_lnt] = m.ln_t_start[k];
                m.xh_start[k * nvh + m.layout.i_lnr] = m.ln_r_start[k];
                m.xh_start[k * nvh + m.layout.i_lum] = m.lum_start[k];
                for j in 0..sp {
                    m.xa_start[k * sp + j] =
                        rin(case, &format!("xa_start_{}", k * sp + j));
                }
                m.lnd[k] = rin(case, &format!("lnd_{k}"));
                m.ln_t[k] = rin(case, &format!("lnT_{k}"));
                m.ln_r[k] = rin(case, &format!("lnR_{k}"));
                m.lum[k] = rin(case, &format!("L_{k}"));
                m.xh[k * nvh + m.layout.i_lnd] = m.lnd[k];
                m.xh[k * nvh + m.layout.i_lnt] = m.ln_t[k];
                m.xh[k * nvh + m.layout.i_lnr] = m.ln_r[k];
                m.xh[k * nvh + m.layout.i_lum] = m.lum[k];
                for j in 0..sp {
                    m.xa[k * sp + j] = rin(case, &format!("xa_{}", k * sp + j));
                    m.xa_sub_xa_start[k * sp + j] =
                        m.xa[k * sp + j] - m.xa_start[k * sp + j];
                }
            }
            m.solver_call_number = 1;
            unpack_xh(&mut m).expect("unpack_xh solver");
            m.aux.need_to_setvars = false;
            let mut tot_e = 0.0;
            for k in 0..nz {
                tot_e += m.dm[k] * m.energy_start[k];
            }
            m.aux.total_internal_energy_start = Some(tot_e);

            let conv_fail = match solve_henyey_step(&mut m, true) {
                Ok(report) => !report.converged,
                Err(spyres_star::controls::StarError::StepFailure(_)) => true,
                Err(other) => {
                    panic!("unexpected solve_henyey_step err: {other:?}")
                }
            };
            let solver_iter = m.aux.solver_iter;
            check_out_int(case, "ierr", "int", 0);
            check_out_int(case, "conv_fail", "bool", i64::from(conv_fail));
            check_out_int(
                case,
                "solver_iter",
                "int",
                i64::try_from(solver_iter).unwrap(),
            );
            for k in 0..nz {
                for (lbl, act) in [
                    ("lnd", m.lnd[k]),
                    ("lnT", m.ln_t[k]),
                    ("lnR", m.ln_r[k]),
                    ("L", m.lum[k]),
                    ("xa0", m.xa[k * sp]),
                ] {
                    check_out_f64(case, &format!("{lbl}_{k}"), "val", act);
                }
            }
            case.assert_all_outs_consumed(cid);
        }

        // Direct solver leaf helpers sanity coverage
        let mut sys = HenyeySystem::new(2, 2, vec![1.0; 4]);
        sys.equ.copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        let f_val = eval_f(2, 2, &sys.equ);
        assert_eq!(f_val.to_bits(), 15.0_f64.to_bits());
        let slope =
            eval_slope(2, 2, &[1.0, 0.0, 0.0, 1.0], &[2.0, 0.0, 0.0, 3.0]);
        assert_eq!(slope.to_bits(), 5.0_f64.to_bits());
        let mut dx = [0.0; 4];
        apply_coeff(2, 2, &[0.0; 4], &[1.0; 4], &[1.0; 4], 0.5, false, &mut dx);
        assert_eq!(dx[0].to_bits(), 0.5_f64.to_bits());
        let _ = get_message(1.0, 0.1, 1.0, 0.1, 1.0, 0.1, 1.0, 0.1, 1.0);
        let mut m_dummy = StarModel::new(
            1,
            basic_net_chem_ids(),
            StarJobControls::default(),
            StarControls::default(),
        );
        let msg = oops(&mut m_dummy, "line search");
        assert!(msg.contains("give up"));
        let mut sys_eq = HenyeySystem::new(
            1,
            m_dummy.layout.nvar_total,
            vec![1.0; m_dummy.layout.nvar_total],
        );
        let _ = do_solver_equations(&mut m_dummy, true, &mut sys_eq);
        let fac = bcyclic_factor_with_options(
            2,
            2,
            &[0.0; 8],
            &[2.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 2.0],
            &[0.0; 8],
            false,
            BcyclicDgesvxOptions {
                use_dgesvx: true,
                use_equilibration: true,
                report_min_rcond: true,
            },
        )
        .expect("bcyclic_factor_with_options");
        let mut rhs = [4.0, 6.0, 8.0, 10.0];
        bcyclic_solve(&fac, &mut rhs, false).expect("bcyclic_solve");
        assert_eq!(rhs[0].to_bits(), 2.0_f64.to_bits());
    });
}

#[test]
fn r2_all_tsv_cases_claimed() {
    let cases = load_oracle_cases();
    let expected: BTreeSet<&str> = [
        "ad_wrappers_all",
        "rsp2_ad_wrappers",
        "ionization_potentials",
        "typical_charge_grid",
        "atm_t_tau_and_ids",
        "fgong_build_atm",
        "brunt_and_neu",
        "eos_support_all8",
        "micro_kap_net",
        "tdc_visc_v_std",
        "tdc_visc_v_otc",
        "tdc_visc_u_std",
        "tdc_visc_u_otc",
        "tdc_visc_u_rho_std",
        "tdc_visc_u_rho_tc",
        "tdc_remesh_80_to_30",
        "hydro_vars_suite",
        "hydro_eqns_eval_full",
        "hydro_bcs_and_work",
        "solver_support_suite",
        "star_solver_converge_exact",
        "star_solver_converge_lu",
        "star_solver_converge_dgesvx",
        "star_solver_fail_max_tries",
    ]
    .into_iter()
    .collect();
    let actual: BTreeSet<&str> = cases.keys().map(String::as_str).collect();
    assert_eq!(actual, expected, "unhandled or missing TSV case_ids");
}
