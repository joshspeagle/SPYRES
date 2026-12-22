// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-case constructors for the `star/*` handlers ported from
//! `tests/case_extras/` (`#1834`).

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
