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

/// `ros2_solver` (`num/public/num_def.f90:27`).
pub const ROS2_SOLVER: i32 = 1;
/// `rose2_solver` (`num_def.f90:28`).
pub const ROSE2_SOLVER: i32 = 2;
/// `ros3p_solver` (`num_def.f90:29`).
pub const ROS3P_SOLVER: i32 = 3;
/// `ros3pl_solver` (`num_def.f90:30`).
pub const ROS3PL_SOLVER: i32 = 4;
/// `rodas3_solver` (`num_def.f90:31`).
pub const RODAS3_SOLVER: i32 = 5;
/// `rodas4_solver` (`num_def.f90:32`).
pub const RODAS4_SOLVER: i32 = 6;
/// `rodasp_solver` (`num_def.f90:33`).
pub const RODASP_SOLVER: i32 = 7;

/// `solver_option_str` (`num/public/num_solvers_options.dek:27-51`): the name
/// of an isolve solver, or `Err(-1)` (upstream's `ierr`) for an unknown one.
///
/// # Errors
///
/// `Err(-1)` when `which_solver_option` is not one of the seven solvers.
pub fn solver_option_str(
    which_solver_option: i32,
) -> Result<&'static str, i32> {
    match which_solver_option {
        ROS2_SOLVER => Ok("ros2_solver"),
        ROSE2_SOLVER => Ok("rose2_solver"),
        ROS3P_SOLVER => Ok("ros3p_solver"),
        ROS3PL_SOLVER => Ok("ros3pl_solver"),
        RODAS3_SOLVER => Ok("rodas3_solver"),
        RODAS4_SOLVER => Ok("rodas4_solver"),
        RODASP_SOLVER => Ok("rodasp_solver"),
        _ => Err(-1),
    }
}

/// `isolve_name` (`num/public/num_isolve.dek:300-322`): the short solver
/// name, `"????"` for an unknown one. Upstream returns without setting
/// `name` when `maxlen < 6`; that is an error here (#169).
///
/// # Errors
///
/// [`crate::NumError::InvalidParameter`] when `maxlen < 6`.
pub fn isolve_name(
    which_solver: i32,
    maxlen: usize,
) -> Result<&'static str, crate::NumError> {
    if maxlen < 6 {
        return Err(crate::NumError::InvalidParameter(
            "isolve_name: upstream leaves name unset when maxlen < 6 (#169)",
        ));
    }
    Ok(match which_solver {
        ROS2_SOLVER => "ros2",
        ROSE2_SOLVER => "rose2",
        ROS3P_SOLVER => "ros3p",
        ROS3PL_SOLVER => "ros3pl",
        RODAS3_SOLVER => "rodas3",
        RODAS4_SOLVER => "rodas4",
        RODASP_SOLVER => "rodasp",
        _ => "????",
    })
}

#[cfg(test)]
mod tests {
    use super::{
        isolve_name, solver_option_str, RODAS3_SOLVER, RODAS4_SOLVER,
        RODASP_SOLVER, ROS2_SOLVER, ROS3PL_SOLVER, ROS3P_SOLVER, ROSE2_SOLVER,
    };

    #[test]
    fn solver_option_str_and_isolve_name_cover_all_solvers() {
        let cases = [
            (ROS2_SOLVER, "ros2_solver", "ros2"),
            (ROSE2_SOLVER, "rose2_solver", "rose2"),
            (ROS3P_SOLVER, "ros3p_solver", "ros3p"),
            (ROS3PL_SOLVER, "ros3pl_solver", "ros3pl"),
            (RODAS3_SOLVER, "rodas3_solver", "rodas3"),
            (RODAS4_SOLVER, "rodas4_solver", "rodas4"),
            (RODASP_SOLVER, "rodasp_solver", "rodasp"),
        ];
        for (code, opt_name, short_name) in cases {
            assert_eq!(solver_option_str(code), Ok(opt_name));
            assert_eq!(isolve_name(code, 8), Ok(short_name));
        }
        assert_eq!(solver_option_str(999), Err(-1));
        assert_eq!(isolve_name(999, 6), Ok("????"));
        assert!(isolve_name(ROS2_SOLVER, 5).is_err());
    }
}
