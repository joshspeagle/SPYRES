// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-case constructors for the `star/*` handlers ported from
//! `tests/case_extras/` (`#1834`).

/// `star/accreted_material_j` handler (`other_adjust_mdot`,
/// `extras_check_model`, `extras_controls`).
pub mod accreted_material_j {
    use crate::star_relax_hydro::AccretedMaterialJStarExtras;

    /// Constructs the `star/accreted_material_j` [`spyres_star::StarExtras`]
    /// handler.
    #[must_use]
    pub const fn extras() -> AccretedMaterialJStarExtras {
        AccretedMaterialJStarExtras::new()
    }
}

/// `star/check_redo` handler (`extras_startup`, `extras_check_model`,
/// `extras_finish_step`).
pub mod check_redo {
    use crate::star_extras_cases::CheckRedoStarExtras;

    /// Constructs the `star/check_redo` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> CheckRedoStarExtras {
        CheckRedoStarExtras::new()
    }
}

/// `star/conserve_angular_momentum` handler (`extras_controls`,
/// `extras_check_model`, `extras_after_evolve`).
pub mod conserve_angular_momentum {
    use crate::star_relax_hydro::ConserveAngularMomentumStarExtras;

    /// Constructs the `star/conserve_angular_momentum`
    /// [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> ConserveAngularMomentumStarExtras {
        ConserveAngularMomentumStarExtras::new()
    }
}

/// `star/hse_riemann` handler (`extras_finish_step`, `extras_after_evolve`).
pub mod hse_riemann {
    use crate::star_relax_hydro::HseRiemannStarExtras;

    /// Constructs the `star/hse_riemann` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> HseRiemannStarExtras {
        HseRiemannStarExtras::new()
    }
}

/// `star/magnetic_braking` handler (`apply_other_torque`,
/// `other_timestep_limit`, `extra_profile_columns`, `extras_after_evolve`).
pub mod magnetic_braking {
    use crate::star_winds_hooks::MagneticBrakingStarExtras;

    /// Constructs the `star/magnetic_braking` [`spyres_star::StarExtras`]
    /// handler.
    #[must_use]
    pub const fn extras() -> MagneticBrakingStarExtras {
        MagneticBrakingStarExtras::new()
    }
}

/// `star/make_sdb` handler (`extras_startup`, `extras_check_model`).
pub mod make_sdb {
    use crate::star_relax_hydro::MakeSdbStarExtras;

    /// Constructs the `star/make_sdb` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> MakeSdbStarExtras {
        MakeSdbStarExtras::new()
    }
}

/// `star/other_physics_hooks` handler (`other_kap_get`, `other_screening`,
/// `other_rate_get`, `other_overshooting_scheme`,
/// `other_mesh_delta_coeff_factor`, `other_timestep_limit`, `other_wind`).
pub mod other_physics_hooks {
    use crate::star_winds_hooks::OtherPhysicsHooksStarExtras;

    /// Constructs the `star/other_physics_hooks` [`spyres_star::StarExtras`]
    /// handler.
    #[must_use]
    pub const fn extras() -> OtherPhysicsHooksStarExtras {
        OtherPhysicsHooksStarExtras::new()
    }
}

/// `star/relax_composition_j_entropy` handler (`extras_controls`,
/// `extras_check_model`, `extras_finish_step`).
pub mod relax_composition_j_entropy {
    use crate::star_relax_hydro::RelaxCompositionJEntropyStarExtras;

    /// Constructs the `star/relax_composition_j_entropy`
    /// [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> RelaxCompositionJEntropyStarExtras {
        RelaxCompositionJEntropyStarExtras::new()
    }
}

/// `star/rsp_BEP` handler (`emit_eight_history_columns = true`,
/// `write_lina_file = true`, `emit_sign_lc = true`).
pub mod rsp_bep {
    use crate::rsp_period_limit::RspPeriodLimitExtras;

    /// Constructs the `star/rsp_BEP` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> RspPeriodLimitExtras {
        RspPeriodLimitExtras::new(true, true, true)
    }
}

/// `star/rsp_BLAP` handler (`emit_eight_history_columns = true`,
/// `write_lina_file = true`, `emit_sign_lc = true`).
pub mod rsp_blap {
    use crate::rsp_period_limit::RspPeriodLimitExtras;

    /// Constructs the `star/rsp_BLAP` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> RspPeriodLimitExtras {
        RspPeriodLimitExtras::new(true, true, true)
    }
}

/// `star/rsp_Cepheid` handler (`emit_eight_history_columns = true`,
/// `write_lina_file = true`, `emit_sign_lc = true`).
pub mod rsp_cepheid {
    use crate::rsp_period_limit::RspPeriodLimitExtras;

    /// Constructs the `star/rsp_Cepheid` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> RspPeriodLimitExtras {
        RspPeriodLimitExtras::new(true, true, true)
    }
}

/// `star/rsp_Delta_Scuti` handler (`emit_eight_history_columns = true`,
/// `write_lina_file = true`, `emit_sign_lc = true`).
pub mod rsp_delta_scuti {
    use crate::rsp_period_limit::RspPeriodLimitExtras;

    /// Constructs the `star/rsp_Delta_Scuti` [`spyres_star::StarExtras`]
    /// handler.
    #[must_use]
    pub const fn extras() -> RspPeriodLimitExtras {
        RspPeriodLimitExtras::new(true, true, true)
    }
}

/// `star/rsp_RR_Lyrae` handler (`emit_eight_history_columns = false`,
/// `write_lina_file = true`, `emit_sign_lc = false`).
pub mod rsp_rr_lyrae {
    use crate::rsp_period_limit::RspPeriodLimitExtras;

    /// Constructs the `star/rsp_RR_Lyrae` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> RspPeriodLimitExtras {
        RspPeriodLimitExtras::new(false, true, false)
    }
}

/// `star/rsp_Type_II_Cepheid` handler (`emit_eight_history_columns = true`,
/// `write_lina_file = true`, `emit_sign_lc = true`).
pub mod rsp_type_ii_cepheid {
    use crate::rsp_period_limit::RspPeriodLimitExtras;

    /// Constructs the `star/rsp_Type_II_Cepheid` [`spyres_star::StarExtras`]
    /// handler.
    #[must_use]
    pub const fn extras() -> RspPeriodLimitExtras {
        RspPeriodLimitExtras::new(true, true, true)
    }
}

/// `star/rsp_check_2nd_crossing` handler (`other_rsp_build_model` and
/// `extras_finish_step`).
pub mod rsp_check_2nd_crossing {
    use crate::rsp_check_2nd_crossing::RspCheck2ndCrossingExtras;

    /// Constructs the `star/rsp_check_2nd_crossing`
    /// [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> RspCheck2ndCrossingExtras {
        RspCheck2ndCrossingExtras::new()
    }
}

/// `star/rsp_gyre` handler (`other_rsp_linear_analysis` and
/// `extras_finish_step`).
pub mod rsp_gyre {
    use crate::rsp_gyre::RspGyreExtras;

    /// Constructs the `star/rsp_gyre` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> RspGyreExtras {
        RspGyreExtras::new()
    }
}

/// `star/rsp_save_and_load_file` handler (`emit_eight_history_columns = false`,
/// `write_lina_file = true`, `emit_sign_lc = false`).
pub mod rsp_save_and_load_file {
    use crate::rsp_period_limit::RspPeriodLimitExtras;

    /// Constructs the `star/rsp_save_and_load_file`
    /// [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> RspPeriodLimitExtras {
        RspPeriodLimitExtras::new(false, true, false)
    }
}

/// `star/twin_studies` handler (`multi_stars_extras.inc` lifecycle lives in
/// the runner; `extras_finish_step` matches `RspPeriodLimitExtras` with all
/// three flags disabled).
pub mod twin_studies {
    use crate::twin_studies::TwinStudiesExtras;

    /// Constructs the `star/twin_studies` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> TwinStudiesExtras {
        TwinStudiesExtras::new()
    }
}

/// `star/12M_pre_ms_to_core_collapse` handler (`cc_part = 6`).
pub mod pre_ms_12m_core_collapse {
    use crate::star_core_collapse::CoreCollapseFeInfallExtras;

    /// Constructs the `star/12M_pre_ms_to_core_collapse`
    /// [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> CoreCollapseFeInfallExtras {
        CoreCollapseFeInfallExtras::pre_ms_12m()
    }
}

/// `star/20M_pre_ms_to_core_collapse` handler (`cc_part = 7`).
pub mod pre_ms_20m_core_collapse {
    use crate::star_core_collapse::CoreCollapseFeInfallExtras;

    /// Constructs the `star/20M_pre_ms_to_core_collapse`
    /// [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> CoreCollapseFeInfallExtras {
        CoreCollapseFeInfallExtras::pre_ms_20m()
    }
}

/// `star/ccsn_IIp` handler (`other_wind`, `other_photo_write`/`read`, STELLA
/// writer, and deferred upstream checks).
pub mod ccsn_iip {
    use crate::star_ccsn_iip::CcsnIIpExtras;

    /// Constructs the `star/ccsn_IIp` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub fn extras() -> CcsnIIpExtras {
        CcsnIIpExtras::new()
    }
}

/// `star/make_co_wd` handler (carbon-ignition termination and diffusion toggle).
pub mod make_co_wd {
    use crate::star_wd_hooks::MakeCoWdExtras;

    /// Constructs the `star/make_co_wd` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> MakeCoWdExtras {
        MakeCoWdExtras::new()
    }
}

/// `star/make_o_ne_wd` handler (`part == 2` termination hook).
pub mod make_o_ne_wd {
    use crate::star_wd_hooks::MakeONeWdExtras;

    /// Constructs the `star/make_o_ne_wd` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> MakeONeWdExtras {
        MakeONeWdExtras::new()
    }
}

/// `star/make_pre_ccsn_13bvn` handler (drag columns, `alpha_mlt`, and
/// envelope-removal `mass_change` schedule).
pub mod make_pre_ccsn_13bvn {
    use crate::star_core_collapse::MakePreCcsn13bvnExtras;

    /// Constructs the `star/make_pre_ccsn_13bvn` [`spyres_star::StarExtras`]
    /// handler.
    #[must_use]
    pub const fn extras() -> MakePreCcsn13bvnExtras {
        MakePreCcsn13bvnExtras::new()
    }
}

/// `star/ppisn` handler (Brott wind, `mstar_dot` limiter, opacity escape hook,
/// 22-column history, and pulse-relaxation hooks).
pub mod ppisn {
    use crate::star_ppisn::PpisnExtras;

    /// Constructs the `star/ppisn` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub fn extras() -> PpisnExtras {
        PpisnExtras::new()
    }
}

/// `star/split_burn_big_net` handler (`num_iters` history column).
pub mod split_burn_big_net {
    use crate::star_core_collapse::SplitBurnBigNetExtras;

    /// Constructs the `star/split_burn_big_net` [`spyres_star::StarExtras`]
    /// handler.
    #[must_use]
    pub const fn extras() -> SplitBurnBigNetExtras {
        SplitBurnBigNetExtras::new()
    }
}

/// `star/wd_acc_small_dm` handler (accretion tracking and photo round-trip).
pub mod wd_acc_small_dm {
    use crate::star_wd_hooks::WdAccSmallDmExtras;

    /// Constructs the `star/wd_acc_small_dm` [`spyres_star::StarExtras`]
    /// handler.
    #[must_use]
    pub const fn extras() -> WdAccSmallDmExtras {
        WdAccSmallDmExtras::new()
    }
}

/// `star/wd_aic` handler (central abundance termination branches).
pub mod wd_aic {
    use crate::star_wd_hooks::WdAicExtras;

    /// Constructs the `star/wd_aic` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> WdAicExtras {
        WdAicExtras::new()
    }
}

/// `star/zams_to_cc_80` handler (`cc_part = 7`).
pub mod zams_to_cc_80 {
    use crate::star_core_collapse::CoreCollapseFeInfallExtras;

    /// Constructs the `star/zams_to_cc_80` [`spyres_star::StarExtras`]
    /// handler.
    #[must_use]
    pub const fn extras() -> CoreCollapseFeInfallExtras {
        CoreCollapseFeInfallExtras::pre_ms_20m()
    }
}

/// `star/1M_pre_ms_to_wd` handler (`other_mesh_delta_coeff_factor` and
/// `inlist_xtra_coeff_os`).
pub mod pre_ms_1m_to_wd {
    use crate::star_ns_wd_simplex::PreMs1MToWdStarExtras;

    /// Constructs the `star/1M_pre_ms_to_wd` [`spyres_star::StarExtras`]
    /// handler.
    #[must_use]
    pub fn extras() -> PreMs1MToWdStarExtras {
        PreMs1MToWdStarExtras::new()
    }
}

/// `star/extended_convective_penetration` handler (Michielsen et al. 2019
/// convective penetration and Peclet `gradT` blend).
pub mod extended_convective_penetration {
    use crate::star_mixing_init::ExtendedConvectivePenetrationStarExtras;

    /// Constructs the `star/extended_convective_penetration`
    /// [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub fn extras() -> ExtendedConvectivePenetrationStarExtras {
        ExtendedConvectivePenetrationStarExtras::new()
    }
}

/// `star/make_env` handler (static envelope builder via `star_lib`).
pub mod make_env {
    use crate::star_mixing_init::MakeEnvStarExtras;

    /// Constructs the `star/make_env` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> MakeEnvStarExtras {
        MakeEnvStarExtras::new()
    }
}

/// `star/ns_c` handler (TOV `other_cgrav`).
pub mod ns_c {
    use crate::star_ns_wd_simplex::NeutronStarEnvStarExtras;

    /// Constructs the `star/ns_c` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> NeutronStarEnvStarExtras {
        NeutronStarEnvStarExtras::new()
    }
}

/// `star/ns_h` handler (TOV `other_cgrav`).
pub mod ns_h {
    use crate::star_ns_wd_simplex::NeutronStarEnvStarExtras;

    /// Constructs the `star/ns_h` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> NeutronStarEnvStarExtras {
        NeutronStarEnvStarExtras::new()
    }
}

/// `star/ns_he` handler (TOV `other_cgrav`).
pub mod ns_he {
    use crate::star_ns_wd_simplex::NeutronStarEnvStarExtras;

    /// Constructs the `star/ns_he` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> NeutronStarEnvStarExtras {
        NeutronStarEnvStarExtras::new()
    }
}

/// `star/simplex_solar_calibration` handler (single-sample solar calibration
/// and `gradr_grada_function` mesh weight).
pub mod simplex_solar_calibration {
    use crate::star_ns_wd_simplex::SimplexSolarCalibrationStarExtras;

    /// Constructs the `star/simplex_solar_calibration`
    /// [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub fn extras() -> SimplexSolarCalibrationStarExtras {
        SimplexSolarCalibrationStarExtras::new()
    }
}

/// `star/tzo` handler (TOV `other_cgrav` and part-4 core accretion).
pub mod tzo {
    use crate::star_mixing_init::TzoStarExtras;

    /// Constructs the `star/tzo` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> TzoStarExtras {
        TzoStarExtras::new()
    }
}

/// `star/wd_cool_0.6M` handler (`zbar_div_abar` and `eosPC_fraction` profile
/// columns).
pub mod wd_cool_0_6m {
    use crate::star_ns_wd_simplex::WdCool06MStarExtras;

    /// Constructs the `star/wd_cool_0.6M` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> WdCool06MStarExtras {
        WdCool06MStarExtras::new()
    }
}

/// `star/wd_nova_burst` handler (nova burst counter, photo record I/O, and
/// `zbar_div_abar` profile column).
pub mod wd_nova_burst {
    use crate::star_ns_wd_simplex::WdNovaBurstStarExtras;

    /// Constructs the `star/wd_nova_burst` [`spyres_star::StarExtras`] handler.
    #[must_use]
    pub const fn extras() -> WdNovaBurstStarExtras {
        WdNovaBurstStarExtras::new()
    }
}
