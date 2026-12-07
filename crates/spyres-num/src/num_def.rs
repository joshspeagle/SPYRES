//! Constants of `num/public/num_def.f90` used by the Newton solver: matrix
//! types and the indices of its `work` and `iwork` parameter arrays.
//!
//! All indices are the 1-based Fortran values; index a Rust slice with
//! `work[R_X - 1]`.

/// `square_matrix_type` (`num_def.f90`).
pub const SQUARE_MATRIX_TYPE: i32 = 1;
/// `banded_matrix_type`.
pub const BANDED_MATRIX_TYPE: i32 = 2;
/// `block_tridiag_dble_matrix_type`.
pub const BLOCK_TRIDIAG_DBLE_MATRIX_TYPE: i32 = 3;

/// `i_try_really_hard`.
pub const I_TRY_REALLY_HARD: usize = 1;
/// `i_itermin`.
pub const I_ITERMIN: usize = 2;
/// `i_max_tries`.
pub const I_MAX_TRIES: usize = 3;
/// `i_tiny_min_corr_coeff`.
pub const I_TINY_MIN_CORR_COEFF: usize = 4;
/// `i_debug`.
pub const I_DEBUG: usize = 5;
/// `i_do_core_dump`.
pub const I_DO_CORE_DUMP: usize = 6;
/// `i_model_number`.
pub const I_MODEL_NUMBER: usize = 7;
/// `i_num_solves`.
pub const I_NUM_SOLVES: usize = 8;
/// `i_num_jacobians`.
pub const I_NUM_JACOBIANS: usize = 9;
/// `i_lsvar_lo` (obsolete).
pub const I_LSVAR_LO: usize = 10;
/// `i_lsvar_hi` (obsolete).
pub const I_LSVAR_HI: usize = 11;
/// `i_max_iter_for_enforce_resid_tol`.
pub const I_MAX_ITER_FOR_ENFORCE_RESID_TOL: usize = 12;
/// `i_max_iter_for_resid_tol2`.
pub const I_MAX_ITER_FOR_RESID_TOL2: usize = 13;
/// `i_max_iter_for_resid_tol3`.
pub const I_MAX_ITER_FOR_RESID_TOL3: usize = 14;
/// `i_max_iterations_for_jacobian`.
pub const I_MAX_ITERATIONS_FOR_JACOBIAN: usize = 15;
/// `i_refine_solution`.
pub const I_REFINE_SOLUTION: usize = 16;
/// `i_refine_mtx_solution`.
pub const I_REFINE_MTX_SOLUTION: usize = 17;
/// `i_min_for_check_D_norm_converging`.
pub const I_MIN_FOR_CHECK_D_NORM_CONVERGING: usize = 18;
/// `i_caller_id`.
pub const I_CALLER_ID: usize = 19;
/// `num_iwork_params`.
pub const NUM_IWORK_PARAMS: usize = I_CALLER_ID;

/// `r_tol_residual_norm`.
pub const R_TOL_RESIDUAL_NORM: usize = 1;
/// `r_tol_max_residual`.
pub const R_TOL_MAX_RESIDUAL: usize = 2;
/// `r_tol_residual_norm2`.
pub const R_TOL_RESIDUAL_NORM2: usize = 3;
/// `r_tol_max_residual2`.
pub const R_TOL_MAX_RESIDUAL2: usize = 4;
/// `r_tol_residual_norm3`.
pub const R_TOL_RESIDUAL_NORM3: usize = 5;
/// `r_tol_max_residual3`.
pub const R_TOL_MAX_RESIDUAL3: usize = 6;
/// `r_tol_max_correction`.
pub const R_TOL_MAX_CORRECTION: usize = 7;
/// `r_target_corr_factor`.
pub const R_TARGET_CORR_FACTOR: usize = 8;
/// `r_tol_abs_slope_min`.
pub const R_TOL_ABS_SLOPE_MIN: usize = 9;
/// `r_tol_corr_resid_product`.
pub const R_TOL_CORR_RESID_PRODUCT: usize = 10;
/// `r_scale_correction_norm`.
pub const R_SCALE_CORRECTION_NORM: usize = 11;
/// `r_corr_param_factor`.
pub const R_CORR_PARAM_FACTOR: usize = 12;
/// `r_scale_max_correction`.
pub const R_SCALE_MAX_CORRECTION: usize = 13;
/// `r_corr_norm_jump_limit`.
pub const R_CORR_NORM_JUMP_LIMIT: usize = 14;
/// `r_max_corr_jump_limit`.
pub const R_MAX_CORR_JUMP_LIMIT: usize = 15;
/// `r_resid_norm_jump_limit`.
pub const R_RESID_NORM_JUMP_LIMIT: usize = 16;
/// `r_max_resid_jump_limit`.
pub const R_MAX_RESID_JUMP_LIMIT: usize = 17;
/// `r_min_corr_coeff`.
pub const R_MIN_CORR_COEFF: usize = 18;
/// `r_slope_alert_level`.
pub const R_SLOPE_ALERT_LEVEL: usize = 19;
/// `r_slope_crisis_level`.
pub const R_SLOPE_CRISIS_LEVEL: usize = 20;
/// `r_tiny_corr_factor`.
pub const R_TINY_CORR_FACTOR: usize = 21;
/// `r_dt`.
pub const R_DT: usize = 22;
/// `r_sparse_non_zero_max_factor`.
pub const R_SPARSE_NON_ZERO_MAX_FACTOR: usize = 23;
/// `r_mtx_time`.
pub const R_MTX_TIME: usize = 24;
/// `r_test_time`.
pub const R_TEST_TIME: usize = 25;
/// `r_D_norm_kappa`.
pub const R_D_NORM_KAPPA: usize = 26;
/// `r_D_norm_err_est`.
pub const R_D_NORM_ERR_EST: usize = 27;
/// `num_work_params`.
pub const NUM_WORK_PARAMS: usize = R_D_NORM_ERR_EST;
