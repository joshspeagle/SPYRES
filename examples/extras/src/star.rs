// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-case constructors for the `star/*` handlers ported from
//! `tests/case_extras/rsp_extras.py`, `star_relax_hydro.py`,
//! `star_winds_hooks.py`, and `star_extras.py` (`#1834`).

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
