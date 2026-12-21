// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact 2-slot LRU microphysics cache for [`crate::hydro::vars::set_hydro_vars`].
//!
//! Avoids redundant `set_basic_vars`, `do_eos`, `do_kap`, `do_neu`, and `do_net`
//! evaluations across unchanged states (pre-remesh -> start of
//! `do_struct_burn_mix` -> initial residual evaluation -> retry/redo
//! transitions) while invalidating on any 1-ULP change in thermodynamic,
//! geometric, abundance, or control inputs.

use spyres_chem::NUM_CATEGORIES;
use spyres_eos::{EosConfig, NUM_EOS_BASIC_RESULTS};
use spyres_kap::KapConfig;
use spyres_rates::ScreeningMode;

use crate::controls::StarError;
use crate::micro::micro::{
    do_eos, do_neu, eval_kap_all_cells, resolve_model_net, set_basic_vars_with,
};
use crate::micro::net::do_net_with_raw;
use crate::state::model::StarModel;
use crate::state::star_ad::StarAdOrder1;

#[inline]
fn f64_slices_bit_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[derive(Debug, Clone)]
struct CachedMicroKey {
    nz: usize,
    species: usize,
    chem_id: Vec<usize>,
    net_name: String,
    change_net: bool,
    change_initial_net: bool,
    new_net_name: String,
    rsp_flag: bool,
    rsp2_flag: bool,
    screening_mode: ScreeningMode,
    eos_config: EosConfig,
    kap_config: KapConfig,
    include_composition_in_eps_grav: bool,
    use_mass_corrections: bool,
    use_simple_es_for_kap: bool,
    use_starting_composition_for_kap: bool,
    use_3a_fl87: bool,
    use_suzuki_weak_rates: bool,
    use_special_weak_rates: bool,
    special_weak_files_and_options: [String; 4],
    num_special_rate_factors: usize,
    reaction_for_special_factor: Vec<String>,
    special_rate_factor_bits: Vec<u64>,
    filename_of_special_rate: Vec<String>,
    op_split_burn: bool,
    doing_split: bool,
    mstar_bits: u64,
    m_center_bits: u64,
    r_center_bits: u64,
    opacity_factor_bits: u64,
    opacity_max_bits: u64,
    opacity_min_bits: u64,
    kap_factor_logt_bounds_bits: [u64; 4],
    non_nuc_neu_factor_bits: u64,
    max_logt_for_net_bits: u64,
    max_safe_logt_for_rates_bits: u64,
    net_logtcut_lo_bits: u64,
    net_logtcut_lim_bits: u64,
    max_abar_for_burning_bits: u64,
    eps_nuc_factor_bits: u64,
    dxdt_nuc_factor_bits: u64,
    weak_rate_factor_bits: u64,
    reaction_neuqs_factor_bits: u64,
    max_abs_eps_nuc_bits: u64,
    op_split_burn_min_t_bits: u64,
    fe56ec_fake_factor_bits: u64,
    min_t_for_fe56ec_fake_factor_bits: u64,
    lnd: Vec<f64>,
    ln_t: Vec<f64>,
    ln_r: Vec<f64>,
    dq: Vec<f64>,
    q: Vec<f64>,
    cgrav: Vec<f64>,
    xa: Vec<f64>,
    xa_start_kap: Vec<f64>,
    ln_t_start_split: Vec<f64>,
}

impl Default for CachedMicroKey {
    fn default() -> Self {
        Self {
            nz: 0,
            species: 0,
            chem_id: Vec::new(),
            net_name: String::new(),
            change_net: false,
            change_initial_net: false,
            new_net_name: String::new(),
            rsp_flag: false,
            rsp2_flag: false,
            screening_mode: ScreeningMode::Chugunov,
            eos_config: EosConfig::default(),
            kap_config: KapConfig::default(),
            include_composition_in_eps_grav: false,
            use_mass_corrections: false,
            use_simple_es_for_kap: false,
            use_starting_composition_for_kap: false,
            use_3a_fl87: false,
            use_suzuki_weak_rates: false,
            use_special_weak_rates: false,
            special_weak_files_and_options: Default::default(),
            num_special_rate_factors: 0,
            reaction_for_special_factor: Vec::new(),
            special_rate_factor_bits: Vec::new(),
            filename_of_special_rate: Vec::new(),
            op_split_burn: false,
            doing_split: false,
            mstar_bits: 0,
            m_center_bits: 0,
            r_center_bits: 0,
            opacity_factor_bits: 0,
            opacity_max_bits: 0,
            opacity_min_bits: 0,
            kap_factor_logt_bounds_bits: [0; 4],
            non_nuc_neu_factor_bits: 0,
            max_logt_for_net_bits: 0,
            max_safe_logt_for_rates_bits: 0,
            net_logtcut_lo_bits: 0,
            net_logtcut_lim_bits: 0,
            max_abar_for_burning_bits: 0,
            eps_nuc_factor_bits: 0,
            dxdt_nuc_factor_bits: 0,
            weak_rate_factor_bits: 0,
            reaction_neuqs_factor_bits: 0,
            max_abs_eps_nuc_bits: 0,
            op_split_burn_min_t_bits: 0,
            fe56ec_fake_factor_bits: 0,
            min_t_for_fe56ec_fake_factor_bits: 0,
            lnd: Vec::new(),
            ln_t: Vec::new(),
            ln_r: Vec::new(),
            dq: Vec::new(),
            q: Vec::new(),
            cgrav: Vec::new(),
            xa: Vec::new(),
            xa_start_kap: Vec::new(),
            ln_t_start_split: Vec::new(),
        }
    }
}

impl CachedMicroKey {
    fn matches(&self, model: &StarModel, doing_split: bool) -> bool {
        let c = &model.controls;
        let j = &model.job;
        let r = &c.rsp;
        let kap_bounds = [
            r.min_logt_for_opacity_factor_off.to_bits(),
            r.min_logt_for_opacity_factor_on.to_bits(),
            r.max_logt_for_opacity_factor_on.to_bits(),
            r.max_logt_for_opacity_factor_off.to_bits(),
        ];
        if self.nz != model.nz
            || self.species != model.species
            || self.rsp_flag != c.rsp_flag
            || self.rsp2_flag != c.rsp2_flag
            || self.screening_mode != c.screening_mode
            || self.include_composition_in_eps_grav
                != c.include_composition_in_eps_grav
            || self.use_mass_corrections != c.use_mass_corrections
            || self.use_simple_es_for_kap != c.use_simple_es_for_kap
            || self.use_starting_composition_for_kap
                != c.use_starting_composition_for_kap
            || self.use_3a_fl87 != j.use_3a_fl87
            || self.use_suzuki_weak_rates != j.use_suzuki_weak_rates
            || self.use_special_weak_rates != j.use_special_weak_rates
            || self.special_weak_files_and_options
                != special_weak_files_and_options(j)
            || self.num_special_rate_factors != j.num_special_rate_factors
            || self.op_split_burn != c.op_split_burn
            || self.doing_split != doing_split
            || self.mstar_bits != model.mstar.to_bits()
            || self.m_center_bits != model.m_center.to_bits()
            || self.r_center_bits != model.r_center.to_bits()
            || self.opacity_factor_bits != c.opacity_factor.to_bits()
            || self.opacity_max_bits != c.opacity_max.to_bits()
            || self.opacity_min_bits != c.opacity_min.to_bits()
            || self.kap_factor_logt_bounds_bits != kap_bounds
            || self.non_nuc_neu_factor_bits != c.non_nuc_neu_factor.to_bits()
            || self.max_logt_for_net_bits != c.max_logt_for_net.to_bits()
            || self.max_safe_logt_for_rates_bits
                != c.output.max_safe_logt_for_rates.to_bits()
            || self.net_logtcut_lo_bits != c.net_logtcut_lo.to_bits()
            || self.net_logtcut_lim_bits != c.net_logtcut_lim.to_bits()
            || self.max_abar_for_burning_bits
                != c.max_abar_for_burning.to_bits()
            || self.eps_nuc_factor_bits != c.eps_nuc_factor.to_bits()
            || self.dxdt_nuc_factor_bits != c.dxdt_nuc_factor.to_bits()
            || self.weak_rate_factor_bits != c.weak_rate_factor.to_bits()
            || self.reaction_neuqs_factor_bits
                != c.reaction_neuqs_factor.to_bits()
            || self.max_abs_eps_nuc_bits != c.max_abs_eps_nuc.to_bits()
            || self.op_split_burn_min_t_bits != c.op_split_burn_min_t.to_bits()
            || self.fe56ec_fake_factor_bits != c.fe56ec_fake_factor.to_bits()
            || self.min_t_for_fe56ec_fake_factor_bits
                != c.min_t_for_fe56ec_fake_factor.to_bits()
            || self.chem_id != model.chem_id
            || self.net_name != j.net_name
            || self.change_net != j.change_net
            || self.change_initial_net != j.change_initial_net
            || self.new_net_name != j.new_net_name
            || self.reaction_for_special_factor != j.reaction_for_special_factor
            || self.filename_of_special_rate != j.filename_of_special_rate
            || self.special_rate_factor_bits.len()
                != j.special_rate_factor.len()
            || !self
                .special_rate_factor_bits
                .iter()
                .zip(&j.special_rate_factor)
                .all(|(&b, &v)| b == v.to_bits())
            || self.eos_config != *model.eos_config
            || self.kap_config != *model.kap_config
        {
            return false;
        }
        if !f64_slices_bit_eq(&self.lnd, &model.lnd)
            || !f64_slices_bit_eq(&self.ln_t, &model.ln_t)
            || !f64_slices_bit_eq(&self.ln_r, &model.ln_r)
            || !f64_slices_bit_eq(&self.dq, &model.dq)
            || !f64_slices_bit_eq(&self.q, &model.q)
            || !f64_slices_bit_eq(&self.cgrav, &model.cgrav)
            || !f64_slices_bit_eq(&self.xa, &model.xa)
        {
            return false;
        }
        if c.use_starting_composition_for_kap
            && !f64_slices_bit_eq(&self.xa_start_kap, &model.xa_start)
        {
            return false;
        }
        if doing_split
            && !f64_slices_bit_eq(&self.ln_t_start_split, &model.ln_t_start)
        {
            return false;
        }
        true
    }

    fn capture_from(&mut self, model: &StarModel, doing_split: bool) {
        let c = &model.controls;
        let j = &model.job;
        let r = &c.rsp;
        self.nz = model.nz;
        self.species = model.species;
        self.chem_id.clone_from(&model.chem_id);
        self.net_name.clone_from(&j.net_name);
        self.change_net = j.change_net;
        self.change_initial_net = j.change_initial_net;
        self.new_net_name.clone_from(&j.new_net_name);
        self.rsp_flag = c.rsp_flag;
        self.rsp2_flag = c.rsp2_flag;
        self.screening_mode = c.screening_mode;
        self.eos_config = *model.eos_config.get();
        self.kap_config = model.kap_config.get().clone();
        self.include_composition_in_eps_grav =
            c.include_composition_in_eps_grav;
        self.use_mass_corrections = c.use_mass_corrections;
        self.use_simple_es_for_kap = c.use_simple_es_for_kap;
        self.use_starting_composition_for_kap =
            c.use_starting_composition_for_kap;
        self.use_3a_fl87 = j.use_3a_fl87;
        self.use_suzuki_weak_rates = j.use_suzuki_weak_rates;
        self.use_special_weak_rates = j.use_special_weak_rates;
        self.special_weak_files_and_options = special_weak_files_and_options(j);
        self.num_special_rate_factors = j.num_special_rate_factors;
        self.reaction_for_special_factor
            .clone_from(&j.reaction_for_special_factor);
        self.filename_of_special_rate
            .clone_from(&j.filename_of_special_rate);
        self.special_rate_factor_bits.clear();
        self.special_rate_factor_bits
            .extend(j.special_rate_factor.iter().map(|v| v.to_bits()));
        self.op_split_burn = c.op_split_burn;
        self.doing_split = doing_split;
        self.mstar_bits = model.mstar.to_bits();
        self.m_center_bits = model.m_center.to_bits();
        self.r_center_bits = model.r_center.to_bits();
        self.opacity_factor_bits = c.opacity_factor.to_bits();
        self.opacity_max_bits = c.opacity_max.to_bits();
        self.opacity_min_bits = c.opacity_min.to_bits();
        self.kap_factor_logt_bounds_bits = [
            r.min_logt_for_opacity_factor_off.to_bits(),
            r.min_logt_for_opacity_factor_on.to_bits(),
            r.max_logt_for_opacity_factor_on.to_bits(),
            r.max_logt_for_opacity_factor_off.to_bits(),
        ];
        self.non_nuc_neu_factor_bits = c.non_nuc_neu_factor.to_bits();
        self.max_logt_for_net_bits = c.max_logt_for_net.to_bits();
        self.max_safe_logt_for_rates_bits =
            c.output.max_safe_logt_for_rates.to_bits();
        self.net_logtcut_lo_bits = c.net_logtcut_lo.to_bits();
        self.net_logtcut_lim_bits = c.net_logtcut_lim.to_bits();
        self.max_abar_for_burning_bits = c.max_abar_for_burning.to_bits();
        self.eps_nuc_factor_bits = c.eps_nuc_factor.to_bits();
        self.dxdt_nuc_factor_bits = c.dxdt_nuc_factor.to_bits();
        self.weak_rate_factor_bits = c.weak_rate_factor.to_bits();
        self.reaction_neuqs_factor_bits = c.reaction_neuqs_factor.to_bits();
        self.max_abs_eps_nuc_bits = c.max_abs_eps_nuc.to_bits();
        self.op_split_burn_min_t_bits = c.op_split_burn_min_t.to_bits();
        self.fe56ec_fake_factor_bits = c.fe56ec_fake_factor.to_bits();
        self.min_t_for_fe56ec_fake_factor_bits =
            c.min_t_for_fe56ec_fake_factor.to_bits();
        self.lnd.clone_from(&model.lnd);
        self.ln_t.clone_from(&model.ln_t);
        self.ln_r.clone_from(&model.ln_r);
        self.dq.clone_from(&model.dq);
        self.q.clone_from(&model.q);
        self.cgrav.clone_from(&model.cgrav);
        self.xa.clone_from(&model.xa);
        if c.use_starting_composition_for_kap {
            self.xa_start_kap.clone_from(&model.xa_start);
        } else {
            self.xa_start_kap.clear();
        }
        if doing_split {
            self.ln_t_start_split.clone_from(&model.ln_t_start);
        } else {
            self.ln_t_start_split.clear();
        }
    }
}

#[derive(Debug, Clone, Default)]
struct CachedMicroOutputs {
    rho: Vec<f64>,
    t: Vec<f64>,
    abar: Vec<f64>,
    zbar: Vec<f64>,
    z2bar: Vec<f64>,
    z53bar: Vec<f64>,
    ye: Vec<f64>,
    xh_mass: Vec<f64>,
    yhe_mass: Vec<f64>,
    z_mass: Vec<f64>,

    pgas: Vec<f64>,
    ln_pgas: Vec<f64>,
    prad: Vec<f64>,
    peos: Vec<f64>,
    ln_peos: Vec<f64>,
    energy: Vec<f64>,
    ln_e: Vec<f64>,
    entropy: Vec<f64>,
    ln_s: Vec<f64>,
    grada: Vec<f64>,
    cv: Vec<f64>,
    cp: Vec<f64>,
    chi_rho: Vec<f64>,
    chi_t: Vec<f64>,
    gamma1: Vec<f64>,
    gamma3: Vec<f64>,
    eta: Vec<f64>,
    gam: Vec<f64>,
    mu: Vec<f64>,
    lnfree_e: Vec<f64>,
    csound: Vec<f64>,
    eos_frac_pc: Vec<f64>,
    kap_frac: Vec<[f64; 4]>,
    kap_frac_op_mono: Vec<f64>,
    nonnucneu_channels: Vec<[f64; 5]>,
    mass_correction: Vec<f64>,
    latent_ddlnt: Vec<f64>,
    latent_ddlnrho: Vec<f64>,
    dln_e_dxa_for_partials: Vec<f64>,
    dln_peos_dxa_for_partials: Vec<f64>,
    // Output-only stores of `do_eos` (`micro.f90:357-361, 499-508`).
    d_eos_dxa: Vec<f64>,
    cv_for_partials: Vec<f64>,
    de_drho_for_partials: Vec<f64>,
    ds_drho_for_partials: Vec<f64>,
    ds_dt_for_partials: Vec<f64>,
    qq: Vec<f64>,
    ln_peos_ad: Vec<StarAdOrder1>,
    ln_e_ad: Vec<StarAdOrder1>,
    ln_s_ad: Vec<StarAdOrder1>,
    eos_res: Vec<[f64; NUM_EOS_BASIC_RESULTS]>,
    eos_d_dlnd: Vec<[f64; NUM_EOS_BASIC_RESULTS]>,
    eos_d_dlnt: Vec<[f64; NUM_EOS_BASIC_RESULTS]>,

    opacity: Vec<f64>,
    d_opacity_dlnd: Vec<f64>,
    d_opacity_dlnt: Vec<f64>,

    non_nuc_neu: Vec<f64>,
    d_non_nuc_neu_dlnd: Vec<f64>,
    d_non_nuc_neu_dlnt: Vec<f64>,

    has_net: bool,
    has_net_jac: bool,
    eps_nuc: Vec<f64>,
    d_epsnuc_dlnd: Vec<f64>,
    d_epsnuc_dlnt: Vec<f64>,
    eps_nuc_neu_total: Vec<f64>,
    eps_nuc_categories: Vec<[f64; NUM_CATEGORIES]>,
    zone_rates: crate::state::zone_rates::ZoneRates,
    d_epsnuc_dx: Vec<f64>,
    dxdt_nuc: Vec<f64>,
    d_dxdt_nuc_dlnd: Vec<f64>,
    d_dxdt_nuc_dlnt: Vec<f64>,
    d_dxdt_nuc_drho: Vec<f64>,
    d_dxdt_nuc_dt: Vec<f64>,
    d_dxdt_nuc_dx: Vec<f64>,
}

/// Cap per-slot cached network Jacobian storage at ~64 MB (`8_000_000` `f64`
/// elements, e.g., skipping `d_dxdt_nuc_dx` caching on 200+ isotope networks
/// such as `mesa_201.net` so two cache slots do not add ~430 MB RSS).
const MAX_CACHED_NET_JAC_ELEMS: usize = 8_000_000;

macro_rules! copy_pre_net_fields {
    ($dst:expr, $src:expr, [ $($field:ident),+ $(,)? ]) => {
        $( $dst.$field.clone_from(&$src.$field); )+
    };
}

impl CachedMicroOutputs {
    fn capture_pre_net(&mut self, model: &StarModel) {
        copy_pre_net_fields!(
            self,
            model,
            [
                rho,
                t,
                abar,
                zbar,
                z2bar,
                z53bar,
                ye,
                xh_mass,
                yhe_mass,
                z_mass,
                pgas,
                ln_pgas,
                prad,
                peos,
                ln_peos,
                energy,
                ln_e,
                entropy,
                ln_s,
                grada,
                cv,
                cp,
                chi_rho,
                chi_t,
                gamma1,
                gamma3,
                eta,
                gam,
                mu,
                lnfree_e,
                csound,
                ln_peos_ad,
                ln_e_ad,
                ln_s_ad,
                eos_res,
                eos_d_dlnd,
                eos_d_dlnt,
                opacity,
                d_opacity_dlnd,
                d_opacity_dlnt,
                non_nuc_neu,
                d_non_nuc_neu_dlnd,
                d_non_nuc_neu_dlnt
            ]
        );
        copy_pre_net_fields!(
            self,
            model.aux,
            [
                eos_frac_pc,
                kap_frac,
                kap_frac_op_mono,
                nonnucneu_channels,
                mass_correction,
                latent_ddlnt,
                latent_ddlnrho,
                dln_e_dxa_for_partials,
                dln_peos_dxa_for_partials,
                d_eos_dxa,
                cv_for_partials,
                de_drho_for_partials,
                ds_drho_for_partials,
                ds_dt_for_partials,
                qq
            ]
        );
    }

    fn capture_net(&mut self, model: &StarModel, has_net_jac: bool) {
        let store_jac = has_net_jac
            && model.d_dxdt_nuc_dx.len() <= MAX_CACHED_NET_JAC_ELEMS;
        self.has_net = true;
        self.has_net_jac = store_jac;
        copy_pre_net_fields!(
            self,
            model,
            [
                eps_nuc,
                d_epsnuc_dlnd,
                d_epsnuc_dlnt,
                eps_nuc_neu_total,
                dxdt_nuc
            ]
        );
        self.eps_nuc_categories
            .clone_from(&model.aux.eps_nuc_categories);
        self.zone_rates.clone_from(&model.zone_rates);
        if store_jac {
            copy_pre_net_fields!(
                self,
                model,
                [d_epsnuc_dx, d_dxdt_nuc_dlnd, d_dxdt_nuc_dlnt, d_dxdt_nuc_dx]
            );
        } else {
            self.d_epsnuc_dx.clear();
            self.d_epsnuc_dx.shrink_to_fit();
            self.d_dxdt_nuc_dlnd.clear();
            self.d_dxdt_nuc_dlnd.shrink_to_fit();
            self.d_dxdt_nuc_dlnt.clear();
            self.d_dxdt_nuc_dlnt.shrink_to_fit();
            self.d_dxdt_nuc_drho.clear();
            self.d_dxdt_nuc_drho.shrink_to_fit();
            self.d_dxdt_nuc_dt.clear();
            self.d_dxdt_nuc_dt.shrink_to_fit();
            self.d_dxdt_nuc_dx.clear();
            self.d_dxdt_nuc_dx.shrink_to_fit();
        }
    }

    fn restore_pre_net(&self, model: &mut StarModel) -> Result<(), StarError> {
        model.set_m_and_dm();
        copy_pre_net_fields!(
            model,
            self,
            [
                rho,
                t,
                abar,
                zbar,
                z2bar,
                z53bar,
                ye,
                xh_mass,
                yhe_mass,
                z_mass,
                pgas,
                ln_pgas,
                prad,
                peos,
                ln_peos,
                energy,
                ln_e,
                entropy,
                ln_s,
                grada,
                cv,
                cp,
                chi_rho,
                chi_t,
                gamma1,
                gamma3,
                eta,
                gam,
                mu,
                lnfree_e,
                csound,
                ln_peos_ad,
                ln_e_ad,
                ln_s_ad,
                eos_res,
                eos_d_dlnd,
                eos_d_dlnt,
                opacity,
                d_opacity_dlnd,
                d_opacity_dlnt,
                non_nuc_neu,
                d_non_nuc_neu_dlnd,
                d_non_nuc_neu_dlnt
            ]
        );
        copy_pre_net_fields!(
            model.aux,
            self,
            [
                eos_frac_pc,
                kap_frac,
                kap_frac_op_mono,
                nonnucneu_channels,
                mass_correction,
                latent_ddlnt,
                latent_ddlnrho,
                dln_e_dxa_for_partials,
                dln_peos_dxa_for_partials,
                d_eos_dxa,
                cv_for_partials,
                de_drho_for_partials,
                ds_drho_for_partials,
                ds_dt_for_partials,
                qq
            ]
        );
        // The start-value latch and `set_rv_info` of the `set_basic_vars`
        // this restore stands in for (`star/private/hydro_vars.f90:719-745`).
        let nz = model.nz;
        crate::state::star_utils_start::latch_start_values(model, 0, nz);
        model.set_m_grav_and_grav()
    }

    fn restore_net(
        &self,
        model: &mut StarModel,
        doing_split: bool,
        skip_net_jacobian: bool,
    ) {
        let nz = model.nz;
        let sp = model.species;
        if nz == 0 || sp == 0 {
            return;
        }
        if model.aux.eps_nuc_categories.len() != nz {
            model
                .aux
                .eps_nuc_categories
                .resize(nz, [0.0; NUM_CATEGORIES]);
        }
        if !doing_split {
            model.eps_nuc.clone_from(&self.eps_nuc);
            model.d_epsnuc_dlnd.clone_from(&self.d_epsnuc_dlnd);
            model.d_epsnuc_dlnt.clone_from(&self.d_epsnuc_dlnt);
            model.eps_nuc_neu_total.clone_from(&self.eps_nuc_neu_total);
            model
                .aux
                .eps_nuc_categories
                .clone_from(&self.eps_nuc_categories);
            // `save_rates` output of the same net evaluation
            // (`star/private/net.f90:266`).
            model.zone_rates.clone_from(&self.zone_rates);
            model.dxdt_nuc.clone_from(&self.dxdt_nuc);
            if skip_net_jacobian {
                model.d_epsnuc_dx.fill(0.0);
                model.d_dxdt_nuc_dlnd.fill(0.0);
                model.d_dxdt_nuc_dlnt.fill(0.0);
                model.d_dxdt_nuc_dx.fill(0.0);
            } else {
                model.d_epsnuc_dx.clone_from(&self.d_epsnuc_dx);
                model.d_dxdt_nuc_dlnd.clone_from(&self.d_dxdt_nuc_dlnd);
                model.d_dxdt_nuc_dlnt.clone_from(&self.d_dxdt_nuc_dlnt);
                model.d_dxdt_nuc_dx.clone_from(&self.d_dxdt_nuc_dx);
            }
            return;
        }

        // In operator-split mode inside `do_struct_burn_mix`, `do_net` leaves
        // zones with `T_start >= op_split_burn_min_T` untouched so
        // `burn_avg_epsnuc` and burnt-zone categories remain intact.
        let split_min_t = model.controls.op_split_burn_min_t;
        for k in 0..nz {
            let t_start_k = spyres_math::exp(model.ln_t_start[k]);
            if t_start_k >= split_min_t {
                continue;
            }
            model.eps_nuc[k] = self.eps_nuc[k];
            model.d_epsnuc_dlnd[k] = self.d_epsnuc_dlnd[k];
            model.d_epsnuc_dlnt[k] = self.d_epsnuc_dlnt[k];
            model.eps_nuc_neu_total[k] = self.eps_nuc_neu_total[k];
            model.aux.eps_nuc_categories[k] = self.eps_nuc_categories[k];
            let st = self.zone_rates.stride();
            if model.zone_rates.stride() == st
                && self.zone_rates.data.len() >= (k + 1) * st
                && model.zone_rates.data.len() >= (k + 1) * st
            {
                model.zone_rates.data[k * st..(k + 1) * st]
                    .copy_from_slice(&self.zone_rates.data[k * st..(k + 1) * st]);
            }
            let s0 = k * sp;
            let s1 = s0 + sp;
            model.dxdt_nuc[s0..s1].copy_from_slice(&self.dxdt_nuc[s0..s1]);
            let j0 = k * sp * sp;
            let j1 = j0 + sp * sp;
            if skip_net_jacobian {
                model.d_epsnuc_dx[s0..s1].fill(0.0);
                model.d_dxdt_nuc_dlnd[s0..s1].fill(0.0);
                model.d_dxdt_nuc_dlnt[s0..s1].fill(0.0);
                model.d_dxdt_nuc_dx[j0..j1].fill(0.0);
            } else {
                model.d_epsnuc_dx[s0..s1]
                    .copy_from_slice(&self.d_epsnuc_dx[s0..s1]);
                model.d_dxdt_nuc_dlnd[s0..s1]
                    .copy_from_slice(&self.d_dxdt_nuc_dlnd[s0..s1]);
                model.d_dxdt_nuc_dlnt[s0..s1]
                    .copy_from_slice(&self.d_dxdt_nuc_dlnt[s0..s1]);
                model.d_dxdt_nuc_dx[j0..j1]
                    .copy_from_slice(&self.d_dxdt_nuc_dx[j0..j1]);
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
struct CachedMicroEntry {
    key: CachedMicroKey,
    out: CachedMicroOutputs,
    /// Whether `set_basic_vars` clamped and renormalized `xa` for this entry.
    /// The key holds `xa` after that step, so an entry evaluated without it
    /// (inside the solver) must not serve a request that applies it
    /// (`set_vars`), or the clamp upstream runs there would be skipped.
    fix_xa: bool,
}

/// Per-model 2-slot LRU cache for zone microphysics (`set_basic_vars`,
/// `do_eos`, `do_kap`, `do_neu`, and `do_net`).
///
/// Cloning a `MicrophysicsCache` always yields an empty cache so checkpoint or
/// Python wrapper clones never duplicate cached arrays.
#[derive(Debug, Default)]
pub struct MicrophysicsCache {
    slots: [Option<Box<CachedMicroEntry>>; 2],
    mru: usize,
}

impl Clone for MicrophysicsCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// Evaluates raw microphysics without consulting the per-thread cache
/// (`set_micro_vars` in `star/private/micro.f90:84-238`).
///
/// # Errors
/// Returns [`StarError`] if any microphysics call fails.
#[inline]
pub fn eval_raw_microphysics(
    model: &mut StarModel,
    skip_net: bool,
    skip_net_jacobian: bool,
    fix_xa: bool,
    skip_kap: bool,
    skip_neu: bool,
) -> Result<(), StarError> {
    eval_raw_microphysics_with_net_raw(
        model,
        skip_net,
        skip_net_jacobian,
        fix_xa,
        skip_kap,
        skip_neu,
        None,
    )
}

fn eval_raw_microphysics_with_net_raw(
    model: &mut StarModel,
    skip_net: bool,
    skip_net_jacobian: bool,
    fix_xa: bool,
    skip_kap: bool,
    skip_neu: bool,
    raw_net: Option<(&mut Vec<f64>, &mut Vec<f64>)>,
) -> Result<(), StarError> {
    // `set_micro_vars` order (`star/private/micro.f90:84-193, 221-236`):
    // `do_eos`, the `csound_start < 0` latch, face values (`rho_face`,
    // `P_face_ad`, `csound_face`), OP mono setup, neutrinos then opacity when
    // `.not. (skip_kap .and. skip_neu)` (inside `do1_neu_kap`, `do_neu` runs
    // unconditionally before `if (skip_kap) return`), then `do_net`. `get_tau`
    // is not part of `set_micro_vars`: `set_hydro_vars` calls it
    // unconditionally afterwards (`star/private/hydro_vars.f90:527`).
    set_basic_vars_with(model, fix_xa)?;
    // `start_time` / `update_time(..., s% time_eos)` around `do_eos`
    // (`star/private/micro.f90:199-201`).
    let timing_start = model.aux.timing.start_time();
    let eos = do_eos(model);
    model
        .aux
        .timing
        .update_time(timing_start, crate::state::timing::TimeBucket::Eos);
    eos?;
    crate::micro::micro::latch_csound_start(model);
    crate::micro::micro::set_micro_face_values(model);
    if !(skip_kap && skip_neu) {
        if !skip_kap {
            crate::micro::op_mono::prepare_op_mono(model)?;
        }
        crate::micro::micro::set_extra_opacity_factor(model)?;
        // `start_time` / `update_time(..., s% time_neu_kap)` around the
        // `do1_neu_kap` loop (`star/private/micro.f90:159-170`).
        let timing_start = model.aux.timing.start_time();
        let neu_kap = do_neu(model).and_then(|()| {
            if skip_kap {
                Ok(())
            } else {
                eval_kap_all_cells(model)
            }
        });
        model.aux.timing.update_time(
            timing_start,
            crate::state::timing::TimeBucket::NeuKap,
        );
        neu_kap?;
    }
    if !skip_net {
        let net_info = resolve_model_net(model)?;
        do_net_with_raw(model, &net_info, skip_net_jacobian, raw_net)?;
    }
    Ok(())
}

impl MicrophysicsCache {
    /// Clears both cached slots.
    pub fn clear(&mut self) {
        self.slots = [None, None];
        self.mru = 0;
    }

    /// Resolves $(\partial\dot{X}_j/\partial\ln\rho,\ \partial\dot{X}_j/\partial\ln T)$
    /// using current `model.rho[k]` / `model.t[k]` against the cached
    /// unmultiplied `d_dxdt_nuc_drho` / `d_dxdt_nuc_dT` when thermodynamic state
    /// was unpacked (`unpack_xh`) without re-running `set_hydro_vars`
    /// (`star/private/hydro_chem_eqns.f90:167-171`).
    #[must_use]
    pub(crate) fn chem_nuc_dlnd_dlnt(
        &self,
        model: &StarModel,
        k: usize,
        j: usize,
    ) -> (f64, f64) {
        let kj = k * model.species + j;
        let dlnd_default = model.d_dxdt_nuc_dlnd[kj];
        let dlnt_default = model.d_dxdt_nuc_dlnt[kj];
        if model.controls.op_split_burn
            && model.aux.doing_struct_burn_mix
            && model.ln_t_start.get(k).copied().is_some_and(|lnts| {
                spyres_math::exp(lnts) >= model.controls.op_split_burn_min_t
            })
        {
            return (dlnd_default, dlnt_default);
        }
        let Some(entry) = self.slots[self.mru.min(1)].as_ref() else {
            return (dlnd_default, dlnt_default);
        };
        if !entry.out.has_net_jac
            || entry.key.nz != model.nz
            || entry.key.species != model.species
            || entry.out.d_dxdt_nuc_drho.len() != model.nz * model.species
            || entry.out.d_dxdt_nuc_dt.len() != model.nz * model.species
            || entry.out.d_dxdt_nuc_dlnd.get(kj).copied() != Some(dlnd_default)
            || entry.out.d_dxdt_nuc_dlnt.get(kj).copied() != Some(dlnt_default)
        {
            return (dlnd_default, dlnt_default);
        }
        let dlnd = if model.lnd[k].to_bits() == entry.key.lnd[k].to_bits() {
            dlnd_default
        } else {
            entry.out.d_dxdt_nuc_drho[kj] * model.rho[k]
        };
        let dlnt = if model.ln_t[k].to_bits() == entry.key.ln_t[k].to_bits() {
            dlnt_default
        } else {
            entry.out.d_dxdt_nuc_dt[kj] * model.t[k]
        };
        (dlnd, dlnt)
    }

    fn eval_or_restore_inner(
        &mut self,
        model: &mut StarModel,
        doing_split: bool,
        skip_net: bool,
        skip_net_jacobian: bool,
        fix_xa: bool,
    ) -> Result<(), StarError> {
        let matched_slot = self.slots.iter().position(|slot| {
            slot.as_ref().is_some_and(|e| {
                e.fix_xa == fix_xa && e.key.matches(model, doing_split)
            })
        });

        if let Some(idx) = matched_slot {
            let entry = self.slots[idx].as_mut().expect("matched slot exists");
            let net_ready = skip_net
                || (entry.out.has_net
                    && (skip_net_jacobian || entry.out.has_net_jac));
            if net_ready {
                if fix_xa {
                    model.set_rmid()?;
                }
                entry.out.restore_pre_net(model)?;
                crate::micro::micro::latch_csound_start(model);
                if !skip_net {
                    entry.out.restore_net(
                        model,
                        doing_split,
                        skip_net_jacobian,
                    );
                }
                self.mru = idx;
                model.micro_cache_hits += 1;
                return Ok(());
            }

            // Pre-net outputs match; populate only `do_net` (or its Jacobian).
            if fix_xa {
                model.set_rmid()?;
            }
            entry.out.restore_pre_net(model)?;
            crate::micro::micro::latch_csound_start(model);
            model.micro_cache_misses += 1;
            let net_info = resolve_model_net(model)?;
            let mut raw_drho = Vec::new();
            let mut raw_dt = Vec::new();
            let track_raw = !skip_net_jacobian
                && model.nz * model.species * model.species
                    <= MAX_CACHED_NET_JAC_ELEMS;
            do_net_with_raw(
                model,
                &net_info,
                skip_net_jacobian,
                track_raw.then_some((&mut raw_drho, &mut raw_dt)),
            )?;
            entry.out.capture_net(model, !skip_net_jacobian);
            if entry.out.has_net_jac {
                entry.out.d_dxdt_nuc_drho = raw_drho;
                entry.out.d_dxdt_nuc_dt = raw_dt;
            }
            self.mru = idx;
            return Ok(());
        }

        model.micro_cache_misses += 1;
        let mut raw_drho = Vec::new();
        let mut raw_dt = Vec::new();
        let track_raw = !skip_net
            && !skip_net_jacobian
            && model.nz * model.species * model.species
                <= MAX_CACHED_NET_JAC_ELEMS;
        eval_raw_microphysics_with_net_raw(
            model,
            skip_net,
            skip_net_jacobian,
            fix_xa,
            false,
            false,
            track_raw.then_some((&mut raw_drho, &mut raw_dt)),
        )?;

        let target_slot = if self.slots[0].is_none() {
            0
        } else if self.slots[1].is_none() {
            1
        } else {
            1 - self.mru.min(1)
        };
        let entry = self.slots[target_slot]
            .get_or_insert_with(|| Box::new(CachedMicroEntry::default()));
        entry.key.capture_from(model, doing_split);
        entry.fix_xa = fix_xa;
        entry.out.capture_pre_net(model);
        if skip_net {
            entry.out.has_net = false;
            entry.out.has_net_jac = false;
        } else {
            entry.out.capture_net(model, !skip_net_jacobian);
            if entry.out.has_net_jac {
                entry.out.d_dxdt_nuc_drho = raw_drho;
                entry.out.d_dxdt_nuc_dt = raw_dt;
            }
        }
        self.mru = target_slot;
        Ok(())
    }

    /// Evaluates or restores `set_basic_vars`, `do_eos`, `do_kap`, optional
    /// `do_neu`, and optional `do_net` while updating `micro_cache_hits` /
    /// `micro_cache_misses`.
    pub fn eval_or_restore(
        model: &mut StarModel,
        skip_net: bool,
        skip_net_jacobian: bool,
        fix_xa: bool,
        skip_neu: bool,
    ) -> Result<(), StarError> {
        // A user hook is called every time upstream evaluates; restoring a
        // cached result would skip those calls.
        // OP mono evaluations change process-global state (the Mombarg
        // kappa grid and per-cell cache, `kap/public/kap_lib.f90:31-41`), so
        // each upstream evaluation is repeated rather than restored.
        // `eval_or_restore` always runs with `skip_kap = false`, so upstream's
        // `do1_neu_kap` (`star/private/micro.f90:104-105, 221-236`) evaluates
        // `do_neu` even when `skip_neu` is set and cached entries always hold
        // valid `non_nuc_neu`.
        if model.controls.use_other_kap
            || model.controls.use_other_neu
            || model.controls.use_other_screening
            || model.controls.use_other_opacity_factor
            || crate::micro::op_mono::op_mono_may_be_active(
                &model.controls.op_mono,
            )
        {
            model.micro_cache_misses += 1;
            return eval_raw_microphysics(
                model,
                skip_net,
                skip_net_jacobian,
                fix_xa,
                false,
                skip_neu,
            );
        }

        let doing_split =
            model.aux.doing_struct_burn_mix && model.controls.op_split_burn;
        let mut cache = std::mem::take(&mut model.aux.micro_cache);
        let res = cache.eval_or_restore_inner(
            model,
            doing_split,
            skip_net,
            skip_net_jacobian,
            fix_xa,
        );
        model.aux.micro_cache = cache;
        res
    }
}

/// The special weak-rate strings that change the network's weak rates.
fn special_weak_files_and_options(
    j: &crate::controls::star_job::StarJobControls,
) -> [String; 4] {
    [
        j.special_weak_states_file.clone(),
        j.special_weak_transitions_file.clone(),
        j.ion_coulomb_corrections.clone(),
        j.electron_coulomb_corrections.clone(),
    ]
}
