// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` `store_point_data_atm` helpers for `CAFEIN`, `GYRE`,
//! and `OSC` pulsation exporters:
//! - `get_cafein_data::store_point_data_atm`
//!   (`star/private/pulse_cafein.f90:276-377`)
//! - `get_gyre_data::store_point_data_atm`
//!   (`star/private/pulse_gyre.f90:271-314`)
//! - `get_osc_data::store_point_data_atm`
//!   (`star/private/pulse_osc.f90:247-347`)

use spyres_atm::{
    ATM_CHIRHO, ATM_CHIT, ATM_CP, ATM_DELTA_R, ATM_DLNKAP_DLND,
    ATM_DLNKAP_DLNT, ATM_GAMMA1, ATM_GRADA, ATM_GRADR, ATM_GRADT, ATM_KAP,
    ATM_LND, ATM_LNFREE_E, ATM_LNP, ATM_LNPGAS, ATM_LNT,
};
use spyres_const::PI4;

use crate::pulse::fgong::PulseDataInput;
use crate::pulse::gyre_data::{GyreDataError, GyreDataInput};

/// Populates one `CAFEIN` 35-column atmosphere point row and returns `l_rad(j)`
/// (`get_cafein_data::store_point_data_atm` in
/// `star/private/pulse_cafein.f90:276-377`).
///
/// Column slots left to the caller's post-reversal pass (`21`, `24`, `26`,
/// `27`, `33` in 0-based indexing) remain zeroed in `row`.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
#[must_use]
pub fn store_point_data_atm_cafein(
    s: &GyreDataInput<'_>,
    atm_pt: &[f64; 19],
    m_star: f64,
    r_star: f64,
) -> ([f64; 35], f64) {
    let mut row = [0.0_f64; 35];

    let m = s.m_grav[0];
    let r = s.r[0] + atm_pt[ATM_DELTA_R];
    let l = s.l[0];

    let ln10 = spyres_math::log(10.0);
    let logrho = atm_pt[ATM_LND] / ln10;
    let log_p = atm_pt[ATM_LNP] / ln10;
    let log_t = atm_pt[ATM_LNT] / ln10;

    let rho = spyres_math::pow(10.0, logrho);
    let p = spyres_math::pow(10.0, log_p);
    let t = spyres_math::pow(10.0, log_t);

    let nabla_ad = atm_pt[ATM_GRADA];
    let nabla = atm_pt[ATM_GRADT];
    let c_p = atm_pt[ATM_CP];
    let chi_rho = atm_pt[ATM_CHIRHO];
    let chi_t = atm_pt[ATM_CHIT];
    let delta = chi_t / chi_rho;
    let gamma_1 = atm_pt[ATM_GAMMA1];
    let entropy = 0.0;

    let kap = atm_pt[ATM_KAP];
    let kap_rho = atm_pt[ATM_DLNKAP_DLND];
    let kap_t = atm_pt[ATM_DLNKAP_DLNT];
    let kap_ad = nabla_ad * kap_t + kap_rho / gamma_1;
    let kap_s = kap_t - delta * kap_rho;

    let eps_ad = 0.0;
    let eps_s = 0.0;

    let g = s.cgrav[0] * m / (r * r);
    let n2 = g * g * (rho / p) * delta * (nabla_ad - nabla);
    let l2_ll1 = gamma_1 * p / (rho * spyres_math::pow2(r));
    let p_scale = p / (rho * g);

    let v = rho * g * r / p;
    let v_g = v / gamma_1;
    let a_s = n2 * r / g;
    let u = PI4 * rho * spyres_math::pow3(r) / m;

    let l_rad_j = l;

    let c_1 = spyres_math::pow3(r / r_star) * (m_star / m);
    let c_2 = (kap_ad - 4.0 * nabla_ad) * v * nabla;
    let c_3 = 0.0;
    let c_4 = PI4 * spyres_math::pow3(r) * rho * t * c_p / l_rad_j
        * (s.cgrav[0] * m_star / spyres_math::pow3(r_star)).sqrt();

    row[0] = m;
    row[1] = logrho;
    row[2] = log_p;
    row[3] = log_t;
    row[4] = r;
    row[5] = v_g;
    row[6] = a_s;
    row[7] = u;
    row[8] = c_1;
    row[9] = n2;
    row[10] = l2_ll1;
    row[11] = g;
    row[12] = l;
    row[13] = v;
    row[14] = nabla_ad;
    row[15] = nabla;
    row[16] = c_p;
    row[17] = delta;
    row[18] = kap_s;
    row[19] = eps_ad;
    row[20] = eps_s;
    row[22] = c_3;
    row[23] = c_4;
    row[25] = p_scale;
    row[28] = gamma_1;
    row[29] = entropy;
    row[30] = kap;
    row[31] = chi_rho;
    row[32] = chi_t;
    row[34] = c_2;

    (row, l_rad_j)
}

/// Populates one `GYRE` 18-column atmosphere point row (and sets `*eg = 0.0`
/// if `eps_grav_j` is `Some` for schema 120)
/// (`get_gyre_data::store_point_data_atm` in
/// `star/private/pulse_gyre.f90:271-314`).
pub fn store_point_data_atm_gyre(
    s: &GyreDataInput<'_>,
    atm_pt: &[f64; 19],
    eps_grav_j: Option<&mut f64>,
) -> [f64; 18] {
    let mut row = [0.0_f64; 18];

    let r = s.r[0] + atm_pt[ATM_DELTA_R];
    let m = s.m_grav[0];
    let l = s.l[0];

    let p = spyres_math::exp(atm_pt[ATM_LNP]);
    let rho = spyres_math::exp(atm_pt[ATM_LND]);
    let t = spyres_math::exp(atm_pt[ATM_LNT]);

    let gamma_1 = atm_pt[ATM_GAMMA1];
    let nabla_ad = atm_pt[ATM_GRADA];
    let delta = atm_pt[ATM_CHIT] / atm_pt[ATM_CHIRHO];
    let nabla = atm_pt[ATM_GRADT];

    let grav = s.cgrav[0] * m / (r * r);
    let n2 = grav * grav * (rho / p) * delta * (nabla_ad - nabla);

    let kap = atm_pt[ATM_KAP];
    let kap_kap_t = kap * atm_pt[ATM_DLNKAP_DLNT];
    let kap_kap_rho = kap * atm_pt[ATM_DLNKAP_DLND];

    if let Some(eg) = eps_grav_j {
        *eg = 0.0;
    }

    let omega_rot = if s.rotation_flag { s.omega[0] } else { 0.0 };

    row[0] = r;
    row[1] = m;
    row[2] = l;
    row[3] = p;
    row[4] = t;
    row[5] = rho;
    row[6] = nabla;
    row[7] = n2;
    row[8] = gamma_1;
    row[9] = nabla_ad;
    row[10] = delta;
    row[11] = kap;
    row[12] = kap_kap_t;
    row[13] = kap_kap_rho;
    row[14] = 0.0;
    row[15] = 0.0;
    row[16] = 0.0;
    row[17] = omega_rot;

    row
}

/// Populates one `OSC` 36-column atmosphere point row
/// (`get_osc_data::store_point_data_atm` in
/// `star/private/pulse_osc.f90:247-347`).
///
/// `k_a` and `k_b` are 1-based segment bounds matching `PulseDataInput::eval_face_x`.
///
/// # Errors
/// Propagates [`GyreDataError`] from `PulseDataInput::eval_face_x` for
/// invalid surface segment bounds.
pub fn store_point_data_atm_osc(
    s: &PulseDataInput<'_>,
    atm_pt: &[f64; 19],
    m_outer: f64,
    k_a: usize,
    k_b: usize,
) -> Result<[f64; 36], GyreDataError> {
    let b = &s.base;
    let mut row = [0.0_f64; 36];

    let r = b.r[0] + atm_pt[ATM_DELTA_R];
    let lnq = spyres_math::log(b.m_grav[0] / m_outer);
    let t = spyres_math::exp(atm_pt[ATM_LNT]);
    let p = spyres_math::exp(atm_pt[ATM_LNP]);
    let rho = spyres_math::exp(atm_pt[ATM_LND]);
    let nabla = atm_pt[ATM_GRADT];
    let l = b.l[0];
    let kap = atm_pt[ATM_KAP];
    let gamma_1 = atm_pt[ATM_GAMMA1];
    let nabla_ad = atm_pt[ATM_GRADA];
    let delta = atm_pt[ATM_CHIT] / atm_pt[ATM_CHIRHO];
    let c_p = atm_pt[ATM_CP];
    let rec_mu_e = spyres_math::exp(atm_pt[ATM_LNFREE_E]);

    let grav = b.cgrav[0] * b.m_grav[0] / (r * r);
    let n2 = grav * grav * (rho / p) * delta * (nabla_ad - nabla);
    let a_ast = n2 * r / grav;

    let omega = if b.rotation_flag { b.omega[0] } else { 0.0 };
    let kap_t = atm_pt[ATM_DLNKAP_DLNT];
    let kap_rho = atm_pt[ATM_DLNKAP_DLND];
    let p_tot_gas = p / spyres_math::exp(atm_pt[ATM_LNPGAS]);
    let nabla_rad = atm_pt[ATM_GRADR];

    row[0] = r;
    row[1] = lnq;
    row[2] = t;
    row[3] = p;
    row[4] = rho;
    row[5] = nabla;
    row[6] = l;
    row[7] = kap;
    row[8] = 0.0;
    row[9] = gamma_1;
    row[10] = nabla_ad;
    row[11] = delta;
    row[12] = c_p;
    row[13] = rec_mu_e;
    row[14] = a_ast;
    row[15] = omega;
    row[16] = kap_t;
    row[17] = kap_rho;
    row[18] = 0.0;
    row[19] = 0.0;
    row[20] = p_tot_gas;
    row[21] = nabla_rad;
    row[22] = s.eval_face_x(s.iso.h1, 1, k_a, k_b)?;
    row[23] = s.eval_face_x(s.iso.h2, 1, k_a, k_b)?;
    row[24] = s.eval_face_x(s.iso.he3, 1, k_a, k_b)?;
    row[25] = s.eval_face_x(s.iso.he4, 1, k_a, k_b)?;
    row[26] = s.eval_face_x(s.iso.li7, 1, k_a, k_b)?;
    row[27] = s.eval_face_x(s.iso.be7, 1, k_a, k_b)?;
    row[28] = s.eval_face_x(s.iso.c12, 1, k_a, k_b)?;
    row[29] = s.eval_face_x(s.iso.c13, 1, k_a, k_b)?;
    row[30] = s.eval_face_x(s.iso.n14, 1, k_a, k_b)?;
    row[31] = s.eval_face_x(s.iso.n15, 1, k_a, k_b)?;
    row[32] = s.eval_face_x(s.iso.o16, 1, k_a, k_b)?;
    row[33] = s.eval_face_x(s.iso.o17, 1, k_a, k_b)?;
    row[34] = s.eval_face_x(s.iso.be9, 1, k_a, k_b)?;
    row[35] = s.eval_face_x(s.iso.si28, 1, k_a, k_b)?;

    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pulse::fgong::PulseIsoIndices;
    use spyres_const::STANDARD_CGRAV;
    use spyres_eos::EosConfig;

    #[test]
    fn smoke_store_point_data_atm_variants() {
        let r = [7.0e10, 5.0e10];
        let m = [2.0e33, 1.5e33];
        let dm = [5.0e32, 1.5e33];
        let dq = [0.25, 0.75];
        let rmid = [6.0e10, 2.5e10];
        let l = [4.0e33, 3.0e33];
        let peos = [1.0e5, 1.0e8];
        let rho = [1.0e-7, 1.0e-5];
        let t = [6.0e3, 6.0e4];
        let mu = [1.2, 1.2];
        let brunt_n2 = [1.0e-6, 1.0e-6];
        let grav = [2.7e4, 4.0e4];
        let cgrav = [STANDARD_CGRAV, STANDARD_CGRAV];
        let gamma1 = [5.0 / 3.0; 2];
        let grada = [0.4; 2];
        let chi_t = [1.0; 2];
        let chi_rho = [1.0; 2];
        let grad_t = [0.2; 2];
        let opacity = [0.3; 2];
        let z2 = [0.0; 2];
        let omega = [1.0e-5; 2];
        let gyre = GyreDataInput {
            r: &r,
            m: &m,
            m_grav: &m,
            dm: &dm,
            dq: &dq,
            rmid: &rmid,
            l: &l,
            peos: &peos,
            rho: &rho,
            t: &t,
            mu: &mu,
            brunt_n2: &brunt_n2,
            grav: &grav,
            cgrav: &cgrav,
            gamma1: &gamma1,
            grada: &grada,
            chi_t: &chi_t,
            chi_rho: &chi_rho,
            grad_t: &grad_t,
            opacity: &opacity,
            d_opacity_dlnt: &z2,
            d_opacity_dlnd: &z2,
            eps_nuc: &z2,
            d_epsnuc_dlnt: &z2,
            d_epsnuc_dlnd: &z2,
            omega: &omega,
            photosphere_r: 1.0,
            gyre_data_schema: 110,
            rotation_flag: true,
            interpolate_rho_for_pulse_data: false,
            add_double_points_to_pulse_data: false,
            threshold_grad_mu_for_double_point: 1.0e6,
            max_number_of_double_points: 0,
            calculate_brunt_n2: true,
            eps_grav: None,
            atm: None,
        };

        let mut atm_pt = [0.0_f64; 19];
        atm_pt[ATM_DELTA_R] = 1.0e8;
        atm_pt[ATM_LNP] = spyres_math::log(1.0e4);
        atm_pt[ATM_LND] = spyres_math::log(1.0e-8);
        atm_pt[ATM_LNT] = spyres_math::log(5.5e3);
        atm_pt[ATM_GRADT] = 0.15;
        atm_pt[ATM_KAP] = 0.25;
        atm_pt[ATM_GAMMA1] = 5.0 / 3.0;
        atm_pt[ATM_GRADA] = 0.4;
        atm_pt[ATM_CHIT] = 1.0;
        atm_pt[ATM_CHIRHO] = 1.0;
        atm_pt[ATM_CP] = 1.0e8;
        atm_pt[ATM_LNFREE_E] = -0.5;
        atm_pt[ATM_DLNKAP_DLNT] = 1.0;
        atm_pt[ATM_DLNKAP_DLND] = 0.5;
        atm_pt[ATM_LNPGAS] = spyres_math::log(9.8e3);
        atm_pt[ATM_GRADR] = 0.16;

        let (caf, l_rad) =
            store_point_data_atm_cafein(&gyre, &atm_pt, m[0], r[0]);
        assert_eq!(l_rad, l[0]);
        assert!((caf[4] - (r[0] + 1.0e8)).abs() < 1.0);
        assert!(caf[23].is_finite() && caf[23] > 0.0);

        let mut eg = 42.0;
        let gyr = store_point_data_atm_gyre(&gyre, &atm_pt, Some(&mut eg));
        assert_eq!(eg, 0.0);
        assert_eq!(gyr[17], omega[0]);
        assert!((gyr[3] - 1.0e4).abs() < 1.0e-9);

        let eos_cfg = EosConfig::default();
        let xa = [0.7, 0.3, 0.7, 0.3];
        let chem_id = [1usize, 5usize];
        let pulse = PulseDataInput {
            base: gyre,
            species: 2,
            xa: &xa,
            iso: PulseIsoIndices {
                h1: Some(0),
                he4: Some(1),
                ..PulseIsoIndices::default()
            },
            x: vec![0.7, 0.7],
            y: vec![0.3, 0.3],
            cp: &[1.0e8; 2],
            lnfree_e: &[0.0; 2],
            eps_grav: vec![0.0; 2],
            dxdt_nuc_h1: None,
            mixing_type: &[spyres_const::MixingType::NoMixing; 2],
            pgas: &peos,
            gradr: &grad_t,
            chem_id: &chem_id,
            eos_config: &eos_cfg,
            teff: 5800.0,
            star_age: 1.0,
            initial_z: 0.02,
            initial_y: 0.28,
            mixing_length_alpha: 1.8,
            fgong_zero_a_inside_r: 0.0,
            largest_conv_mixing_region_bottom: None,
            atm: None,
        };
        let osc =
            store_point_data_atm_osc(&pulse, &atm_pt, m[0], 1, 2).unwrap();
        assert_eq!(osc[0], r[0] + 1.0e8);
        assert_eq!(osc[1], 0.0);
        assert_eq!(osc[22], 0.7);
        assert_eq!(osc[25], 0.3);
        assert_eq!(osc[35], 0.0);
    }

    #[test]
    fn pulse_callers_with_add_atmosphere_emit_atm_points() {
        use crate::controls::{StarControls, StarJobControls};
        use crate::pulse::cafein::get_cafein_data;
        use crate::pulse::fgong::PulseIsoIndices;
        use crate::pulse::gyre_data::get_gyre_data;
        use crate::pulse::osc::get_osc_data;
        use crate::state::model::StarModel;
        use crate::AtmOption;
        use spyres_chem::NuclideCatalog;
        use spyres_const::{L_SUN, M_SUN, R_SUN};
        use spyres_eos::EosConfig;

        let cat = NuclideCatalog::builtin_ref();
        let h1 = cat.get_nuclide_index("h1").expect("h1");
        let he4 = cat.get_nuclide_index("he4").expect("he4");
        let nz = 4_usize;
        let mut model = StarModel::new(
            nz,
            vec![h1, he4],
            StarJobControls::default(),
            StarControls::default(),
        );
        model
            .override_controls_with("test", "pulse atm caller test", |c| {
                c.atm_option = AtmOption::TTau;
                c.use_simple_es_for_kap = true;
                c.calculate_brunt_n2 = true;
                c.rotation_flag = false;
                c.interpolate_rho_for_pulse_data = false;
                c.add_double_points_to_pulse_data = false;
                c.gyre_data_schema = 110;
            })
            .unwrap();
        model.r = vec![R_SUN, 0.8 * R_SUN, 0.6 * R_SUN, 0.35 * R_SUN];
        model.rmid =
            vec![0.9 * R_SUN, 0.7 * R_SUN, 0.475 * R_SUN, 0.175 * R_SUN];
        model.m = vec![M_SUN, 0.9 * M_SUN, 0.7 * M_SUN, 0.4 * M_SUN];
        model.m_grav = vec![M_SUN, 0.9 * M_SUN, 0.7 * M_SUN, 0.4 * M_SUN];
        model.dm = vec![0.1 * M_SUN, 0.2 * M_SUN, 0.3 * M_SUN, 0.4 * M_SUN];
        model.dq = vec![0.1, 0.2, 0.3, 0.4];
        model.lum = vec![L_SUN; nz];
        model.peos = vec![1.0e5, 1.0e7, 1.0e9, 1.0e11];
        model.pgas = vec![9.9e4, 9.9e6, 9.9e8, 9.9e10];
        model.rho = vec![2.0e-7, 1.0e-5, 1.0e-3, 1.0e-1];
        model.t = vec![5772.0, 2.0e4, 1.0e5, 5.0e5];
        model.teff = 5772.0;
        model.tau_base = 2.0 / 3.0;
        model.tau = vec![2.0 / 3.0, 10.0, 1.0e3, 1.0e5];
        crate::io::report::set_phot_info(&mut model);
        model.abar = vec![1.28; nz];
        model.mu = vec![0.62; nz];
        model.brunt_n2 = vec![1.0e-6; nz];
        model.grav = vec![2.74e4, 3.0e4, 4.0e4, 6.0e4];
        model.cgrav = vec![STANDARD_CGRAV; nz];
        model.gamma1 = vec![5.0 / 3.0; nz];
        model.grada = vec![0.4; nz];
        model.gradt = vec![0.2; nz];
        model.gradr = vec![0.2; nz];
        model.chi_t = vec![1.0; nz];
        model.chi_rho = vec![1.0; nz];
        model.opacity = vec![0.34; nz];
        model.d_opacity_dlnt = vec![0.0; nz];
        model.d_opacity_dlnd = vec![0.0; nz];
        model.eps_nuc = vec![0.0; nz];
        model.d_epsnuc_dlnt = vec![0.0; nz];
        model.d_epsnuc_dlnd = vec![0.0; nz];
        model.omega = vec![0.0; nz];
        model.cp = vec![1.0e8; nz];
        model.ln_s = vec![18.0; nz];
        model.lnfree_e = vec![-0.5; nz];
        model.scale_height = vec![1.0e7; nz];
        model.xa = [0.7, 0.3].repeat(nz);

        // Caller 1: get_cafein_data -> store_point_data_atm_cafein.
        // `row[4]` is normalized by `r_star` (`cafein.rs:453`).
        let (caf_g, caf_p) =
            get_cafein_data(&model, false, true, true).expect("get_cafein_data");
        assert!(caf_p.len() > nz, "expected atm rows in cafein output");
        assert_eq!(caf_g[0], 1.0);
        assert!(caf_p.last().unwrap()[4] > 1.0);

        // Caller 2: get_gyre_data -> store_point_data_atm_gyre.
        // Reversed center-to-surface on return (`gyre_data.rs:391-393`).
        let gyre_in = GyreDataInput::from_model(&model).expect("gyre input");
        let (gyr_g, gyr_p) =
            get_gyre_data(&gyre_in, false, true, true).expect("get_gyre_data");
        assert!(gyr_p.len() > nz, "expected atm rows in gyre output");
        assert_eq!(gyr_g[0], M_SUN);
        assert!(gyr_p.last().unwrap()[0] > R_SUN);

        // Caller 3: get_osc_data -> store_point_data_atm_osc.
        let eos_cfg = EosConfig::default();
        let pulse_atm = crate::pulse::fgong::PulseAtmInput::from_model(&model);
        let x_arr = vec![0.7; nz];
        let y_arr = vec![0.3; nz];
        let mix_arr = vec![spyres_const::MixingType::NoMixing; nz];
        let pulse_in = PulseDataInput {
            base: gyre_in,
            species: 2,
            xa: &model.xa,
            iso: PulseIsoIndices {
                h1: Some(0),
                he4: Some(1),
                ..PulseIsoIndices::default()
            },
            x: x_arr,
            y: y_arr,
            cp: &model.cp,
            lnfree_e: &model.lnfree_e,
            eps_grav: vec![0.0; nz],
            dxdt_nuc_h1: None,
            mixing_type: &mix_arr,
            pgas: &model.pgas,
            gradr: &model.gradr,
            chem_id: &model.chem_id,
            eos_config: &eos_cfg,
            teff: model.teff,
            star_age: 1.0,
            initial_z: 0.02,
            initial_y: 0.28,
            mixing_length_alpha: 1.8,
            fgong_zero_a_inside_r: 0.0,
            largest_conv_mixing_region_bottom: None,
            atm: pulse_atm,
        };
        let (osc_g, osc_p) =
            get_osc_data(&pulse_in, false, true, true).expect("get_osc_data");
        assert!(osc_p.len() > nz, "expected atm rows in osc output");
        assert_eq!(osc_g[0], M_SUN);
        assert!(osc_p[0][0] > R_SUN);
    }
}
