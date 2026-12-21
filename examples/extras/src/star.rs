// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-case constructors for the ten `star/*` handlers ported from
//! `tests/case_extras/rsp_extras.py` (`#1834`).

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
