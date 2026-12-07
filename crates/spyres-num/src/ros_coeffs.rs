//! The coefficient routines of `num/private/mod_rosenbrock.f`: `ros2_coeffs`,
//! `rose2_coeffs`, `ros3p_coeffs`, `ros3pl_coeffs`, `rodas3_coeffs`,
//! `rodas4_coeffs` and `rodasp_coeffs`. Each fills the matrices and vectors
//! of one Rosenbrock method and stops upstream (`stop`, here an error) when
//! `ns` is not that method's stage count. Matrices are column-major
//! `ns x ns`; the assignments keep the Fortran order and expressions.

// `sqrt2` is upstream's truncated 14-digit literal, not `SQRT_2`, and the
// index arithmetic keeps the 1-based Fortran subscripts visible.
#![allow(
    clippy::approx_constant,
    clippy::erasing_op,
    clippy::excessive_precision,
    clippy::identity_op,
    clippy::unreadable_literal
)]

use crate::NumError;

/// The arrays one `*_coeffs` routine sets.
#[derive(Clone, Debug, PartialEq)]
pub struct RosCoeffs {
    /// Stage count.
    pub ns: usize,
    /// `ra(ns, ns)`, column-major.
    pub ra: Vec<f64>,
    /// `rc(ns, ns)`.
    pub rc: Vec<f64>,
    /// `rd(ns, ns)`.
    pub rd: Vec<f64>,
    /// `ros_d(ns, ns)`.
    pub ros_d: Vec<f64>,
    /// `ros_m(ns)`.
    pub ros_m: Vec<f64>,
    /// `ros_e(ns)`.
    pub ros_e: Vec<f64>,
    /// `ros_alpha(ns)`.
    pub ros_alpha: Vec<f64>,
    /// `ros_gamma(ns)`.
    pub ros_gamma: Vec<f64>,
    /// `ros_newf(ns)`.
    pub ros_newf: Vec<bool>,
    /// `ros_elo`.
    pub ros_elo: i32,
    /// `no_aux_in_error`.
    pub no_aux_in_error: bool,
    /// `ros_name`.
    pub ros_name: &'static str,
}

impl RosCoeffs {
    /// `ra = 0`, `rc = 0`, `rd = 0`, `ros_d = 0` at the top of each routine;
    /// the vectors are set by the routine.
    fn zeroed(ns: usize) -> Self {
        Self {
            ns,
            ra: vec![0.0; ns * ns],
            rc: vec![0.0; ns * ns],
            rd: vec![0.0; ns * ns],
            ros_d: vec![0.0; ns * ns],
            ros_m: vec![0.0; ns],
            ros_e: vec![0.0; ns],
            ros_alpha: vec![0.0; ns],
            ros_gamma: vec![0.0; ns],
            ros_newf: vec![false; ns],
            ros_elo: 0,
            no_aux_in_error: false,
            ros_name: "",
        }
    }
}

/// `ros2_coeffs` (`mod_rosenbrock.f:1203-1256`).
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] when `ns != 2` (upstream `stop`).
pub fn ros2_coeffs(ns: usize) -> Result<RosCoeffs, NumError> {
    if ns != 2 {
        return Err(NumError::InvalidParameter("bad ns arg for ros2_coeffs"));
    }
    let mut c = RosCoeffs::zeroed(ns);
    c.no_aux_in_error = true;
    let g = 1.0e0 + 1.0e0 / (2.0e0_f64).sqrt();
    c.ros_name = "ros2";
    c.ra[1 + 0 * ns] = (1.0e0) / g;
    c.rc[1 + 0 * ns] = (-2.0e0) / g;
    c.ros_newf[0] = true;
    c.ros_newf[1] = true;
    c.ros_m[0] = (3.0e0) / (2.0e0 * g);
    c.ros_m[1] = (1.0e0) / (2.0e0 * g);
    c.ros_e[0] = 1.0e0 / (2.0e0 * g);
    c.ros_e[1] = 1.0e0 / (2.0e0 * g);
    c.ros_elo = 2;
    c.ros_alpha[0] = 0.0e0;
    c.ros_alpha[1] = 1.0e0;
    c.ros_gamma[0] = g;
    c.ros_gamma[1] = -g;
    Ok(c)
}

/// `rose2_coeffs` (`mod_rosenbrock.f:1260-1331`).
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] when `ns != 3` (upstream `stop`).
pub fn rose2_coeffs(ns: usize) -> Result<RosCoeffs, NumError> {
    if ns != 3 {
        return Err(NumError::InvalidParameter("bad ns arg for rose2_coeffs"));
    }
    let mut c = RosCoeffs::zeroed(ns);
    let sqrt2 = 1.4142135623731_f64;
    c.no_aux_in_error = true;
    let g = 1.0e0 / (2.0e0 + sqrt2);
    let e32 = 6.0e0 + sqrt2;
    c.ros_name = "rose2";
    c.ra[1 + 0 * ns] = 0.5e0 / g;
    c.ra[2 + 0 * ns] = 1.0e0 / g;
    c.ra[2 + 1 * ns] = 1.0e0 / g;
    c.rc[1 + 0 * ns] = -1.0e0 / g;
    c.rc[2 + 0 * ns] = -(e32 + 2.0e0) / g;
    c.rc[2 + 1 * ns] = -e32 / g;
    c.rd[1 + 0 * ns] = 0.0e0;
    c.rd[2 + 0 * ns] = 2.0e0;
    c.rd[2 + 1 * ns] = e32;
    c.ros_newf[0] = true;
    c.ros_newf[1] = true;
    c.ros_newf[2] = true;
    c.ros_m[0] = 1.0 / g;
    c.ros_m[1] = 1.0 / g;
    c.ros_m[2] = 0.0;
    c.ros_e[0] = -1.0 / (6.0 * g);
    c.ros_e[1] = -1.0 / (3.0 * g);
    c.ros_e[2] = 1.0 / (6.0 * g);
    c.ros_elo = 2;
    c.ros_alpha[0] = 0.0e0;
    c.ros_alpha[1] = 0.5e0;
    c.ros_alpha[2] = 1.0e0;
    c.ros_gamma[0] = g;
    c.ros_gamma[1] = 0.0;
    c.ros_gamma[2] = g;
    Ok(c)
}

/// `ros3p_coeffs` (`mod_rosenbrock.f:1335-1396`).
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] when `ns != 3` (upstream `stop`).
pub fn ros3p_coeffs(ns: usize) -> Result<RosCoeffs, NumError> {
    if ns != 3 {
        return Err(NumError::InvalidParameter("bad ns arg for ros3p_coeffs"));
    }
    let mut c = RosCoeffs::zeroed(ns);
    c.no_aux_in_error = true;
    c.ros_name = "ros3p";
    c.ra[1 + 0 * ns] = 1.26794919243112273e0;
    c.ra[2 + 0 * ns] = 1.26794919243112273e0;
    c.ra[2 + 1 * ns] = 0.0e0;
    c.rc[1 + 0 * ns] = -1.60769515458673630e0;
    c.rc[2 + 0 * ns] = -3.46410161513775469e0;
    c.rc[2 + 1 * ns] = -1.73205080756887734e0;
    c.ros_newf[0] = true;
    c.ros_newf[1] = true;
    c.ros_newf[2] = false;
    c.ros_m[0] = 2.0e0;
    c.ros_m[1] = 0.57735026918962578e0;
    c.ros_m[2] = 0.42264973081037424e0;
    c.ros_e[0] = c.ros_m[0] - 2.11324865405187124e0;
    c.ros_e[1] = c.ros_m[1] - 1.0e0;
    c.ros_e[2] = c.ros_m[2] - 0.42264973081037424e0;
    c.ros_elo = 3;
    c.ros_alpha[0] = 0.0e+00;
    c.ros_alpha[1] = 1.0e+00;
    c.ros_alpha[2] = 1.0e+00;
    c.ros_gamma[0] = 0.78867513459481286e0;
    c.ros_gamma[1] = -0.21132486540518713e0;
    c.ros_gamma[2] = -1.07735026918962573e0;
    Ok(c)
}

/// `ros3pl_coeffs` (`mod_rosenbrock.f:1401-1480`).
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] when `ns != 4` (upstream `stop`).
pub fn ros3pl_coeffs(ns: usize) -> Result<RosCoeffs, NumError> {
    if ns != 4 {
        return Err(NumError::InvalidParameter("bad ns arg for ros3pl_coeffs"));
    }
    let mut c = RosCoeffs::zeroed(ns);
    c.no_aux_in_error = true;
    c.ros_name = "ros3pl";
    c.ra[1 + 0 * ns] = 1.147140180139521e0;
    c.ra[2 + 0 * ns] = 2.463070773030053e0;
    c.ra[2 + 1 * ns] = c.ra[1 + 0 * ns];
    c.ra[3 + 0 * ns] = c.ra[2 + 0 * ns];
    c.ra[3 + 1 * ns] = c.ra[1 + 0 * ns];
    c.ra[3 + 2 * ns] = 0.0e0;
    c.rc[1 + 0 * ns] = -2.631861185781065e0;
    c.rc[2 + 0 * ns] = -1.302364158113095e0;
    c.rc[2 + 1 * ns] = 2.769432022251304e0;
    c.rc[3 + 0 * ns] = -1.552568958732400e0;
    c.rc[3 + 1 * ns] = 2.587743501215153e0;
    c.rc[3 + 2 * ns] = -1.416993298352020e0;
    c.ros_newf[0] = true;
    c.ros_newf[1] = true;
    c.ros_newf[2] = true;
    c.ros_newf[3] = false;
    c.ros_m[0] = 2.463070773030053e0;
    c.ros_m[1] = 1.147140180139521e0;
    c.ros_m[2] = 0.0;
    c.ros_m[3] = 1.0;
    c.ros_e[0] = c.ros_m[0] - 2.346947683513665e0;
    c.ros_e[1] = c.ros_m[1] - 0.456530569451895e0;
    c.ros_e[2] = c.ros_m[2] - 0.056949243945495e0;
    c.ros_e[3] = c.ros_m[3] - 0.738684936166224e0;
    c.ros_elo = 3;
    c.ros_alpha[0] = 0.0;
    c.ros_alpha[1] = 0.5e0;
    c.ros_alpha[2] = 1.0;
    c.ros_alpha[3] = 1.0;
    c.ros_gamma[0] = 0.435866521508459e0;
    c.ros_gamma[1] = -0.064133478491541e0;
    c.ros_gamma[2] = 0.111028172512505e0;
    c.ros_gamma[3] = 0.0;
    Ok(c)
}

/// `rodas3_coeffs` (`mod_rosenbrock.f:1485-1551`).
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] when `ns != 4` (upstream `stop`).
pub fn rodas3_coeffs(ns: usize) -> Result<RosCoeffs, NumError> {
    if ns != 4 {
        return Err(NumError::InvalidParameter("bad ns arg for rodas3_coeffs"));
    }
    let mut c = RosCoeffs::zeroed(ns);
    c.no_aux_in_error = false;
    c.ros_name = "rodas3";
    c.ra[1 + 0 * ns] = 0.0e+00;
    c.ra[2 + 0 * ns] = 2.0e+00;
    c.ra[2 + 1 * ns] = 0.0e+00;
    c.ra[3 + 0 * ns] = 2.0e+00;
    c.ra[3 + 1 * ns] = 0.0e+00;
    c.ra[3 + 2 * ns] = 1.0e+00;
    c.rc[1 + 0 * ns] = 4.0e+00;
    c.rc[2 + 0 * ns] = 1.0e+00;
    c.rc[2 + 1 * ns] = -1.0e+00;
    c.rc[3 + 0 * ns] = 1.0e+00;
    c.rc[3 + 1 * ns] = -1.0e+00;
    c.rc[3 + 2 * ns] = -(8.0e+00 / 3.0e+00);
    c.ros_newf[0] = true;
    c.ros_newf[1] = false;
    c.ros_newf[2] = true;
    c.ros_newf[3] = true;
    c.ros_m[0] = 2.0e+00;
    c.ros_m[1] = 0.0e+00;
    c.ros_m[2] = 1.0e+00;
    c.ros_m[3] = 1.0e+00;
    c.ros_e[0] = 0.0e+00;
    c.ros_e[1] = 0.0e+00;
    c.ros_e[2] = 0.0e+00;
    c.ros_e[3] = 1.0e+00;
    c.ros_elo = 3;
    c.ros_alpha[0] = 0.0e+00;
    c.ros_alpha[1] = 0.0e+00;
    c.ros_alpha[2] = 1.0e+00;
    c.ros_alpha[3] = 1.0e+00;
    c.ros_gamma[0] = 0.5e+00;
    c.ros_gamma[1] = 1.5e+00;
    c.ros_gamma[2] = 0.0e+00;
    c.ros_gamma[3] = 0.0e+00;
    Ok(c)
}

/// `rodas4_coeffs` (`mod_rosenbrock.f:1555-1669`).
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] when `ns != 6` (upstream `stop`).
pub fn rodas4_coeffs(ns: usize) -> Result<RosCoeffs, NumError> {
    if ns != 6 {
        return Err(NumError::InvalidParameter("bad ns arg for rodas4_coeffs"));
    }
    let mut c = RosCoeffs::zeroed(ns);
    c.no_aux_in_error = false;
    c.ros_name = "rodas4";
    c.ros_alpha[0] = 0.000e0;
    c.ros_alpha[1] = 0.386e0;
    c.ros_alpha[2] = 0.210e0;
    c.ros_alpha[3] = 0.630e0;
    c.ros_alpha[4] = 1.000e0;
    c.ros_alpha[5] = 1.000e0;
    c.ros_gamma[0] = 0.2500000000000000e+00;
    c.ros_gamma[1] = -0.1043000000000000e+00;
    c.ros_gamma[2] = 0.1035000000000000e+00;
    c.ros_gamma[3] = -0.3620000000000023e-01;
    c.ros_gamma[4] = 0.0e0;
    c.ros_gamma[5] = 0.0e0;
    c.ra[1 + 0 * ns] = 0.1544000000000000e+01;
    c.ra[2 + 0 * ns] = 0.9466785280815826e+00;
    c.ra[2 + 1 * ns] = 0.2557011698983284e+00;
    c.ra[3 + 0 * ns] = 0.3314825187068521e+01;
    c.ra[3 + 1 * ns] = 0.2896124015972201e+01;
    c.ra[3 + 2 * ns] = 0.9986419139977817e+00;
    c.ra[4 + 0 * ns] = 0.1221224509226641e+01;
    c.ra[4 + 1 * ns] = 0.6019134481288629e+01;
    c.ra[4 + 2 * ns] = 0.1253708332932087e+02;
    c.ra[4 + 3 * ns] = -0.6878860361058950e+00;
    for j in 0..4 {
        c.ra[5 + j * ns] = c.ra[4 + j * ns];
    }
    c.ra[5 + 4 * ns] = 1.0;
    c.rc[1 + 0 * ns] = -0.5668800000000000e+01;
    c.rc[2 + 0 * ns] = -0.2430093356833875e+01;
    c.rc[2 + 1 * ns] = -0.2063599157091915e+00;
    c.rc[3 + 0 * ns] = -0.1073529058151375e+00;
    c.rc[3 + 1 * ns] = -0.9594562251023355e+01;
    c.rc[3 + 2 * ns] = -0.2047028614809616e+02;
    c.rc[4 + 0 * ns] = 0.7496443313967647e+01;
    c.rc[4 + 1 * ns] = -0.1024680431464352e+02;
    c.rc[4 + 2 * ns] = -0.3399990352819905e+02;
    c.rc[4 + 3 * ns] = 0.1170890893206160e+02;
    c.rc[5 + 0 * ns] = 0.8083246795921522e+01;
    c.rc[5 + 1 * ns] = -0.7981132988064893e+01;
    c.rc[5 + 2 * ns] = -0.3152159432874371e+02;
    c.rc[5 + 3 * ns] = 0.1631930543123136e+02;
    c.rc[5 + 4 * ns] = -0.6058818238834054e+01;
    for j in 0..4 {
        c.ros_m[j] = c.ra[4 + j * ns];
    }
    c.ros_m[4] = 1.0;
    c.ros_m[5] = 1.0;
    c.ros_e[0] = 0.0e+00;
    c.ros_e[1] = 0.0e+00;
    c.ros_e[2] = 0.0e+00;
    c.ros_e[3] = 0.0e+00;
    c.ros_e[4] = 0.0e+00;
    c.ros_e[5] = 1.0e+00;
    c.ros_newf[0] = true;
    c.ros_newf[1] = true;
    c.ros_newf[2] = true;
    c.ros_newf[3] = true;
    c.ros_newf[4] = true;
    c.ros_newf[5] = true;
    c.ros_d[1 + 0 * ns] = 0.1012623508344586e+02;
    c.ros_d[1 + 1 * ns] = -0.7487995877610167e+01;
    c.ros_d[1 + 2 * ns] = -0.3480091861555747e+02;
    c.ros_d[1 + 3 * ns] = -0.7992771707568823e+01;
    c.ros_d[1 + 4 * ns] = 0.1025137723295662e+01;
    c.ros_d[2 + 0 * ns] = -0.6762803392801253e+00;
    c.ros_d[2 + 1 * ns] = 0.6087714651680015e+01;
    c.ros_d[2 + 2 * ns] = 0.1643084320892478e+02;
    c.ros_d[2 + 3 * ns] = 0.2476722511418386e+02;
    c.ros_d[2 + 4 * ns] = -0.6594389125716872e+01;
    c.ros_elo = 4;
    Ok(c)
}

/// `rodasp_coeffs` (`mod_rosenbrock.f:1673-1785`).
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] when `ns != 6` (upstream `stop`).
pub fn rodasp_coeffs(ns: usize) -> Result<RosCoeffs, NumError> {
    if ns != 6 {
        return Err(NumError::InvalidParameter("bad ns arg for rodasp_coeffs"));
    }
    let mut c = RosCoeffs::zeroed(ns);
    c.no_aux_in_error = false;
    c.ros_name = "rodasp";
    c.ros_alpha[0] = 0.000e0;
    c.ros_alpha[1] = 0.750e0;
    c.ros_alpha[2] = 0.210e0;
    c.ros_alpha[3] = 0.630e0;
    c.ros_alpha[4] = 1.000e0;
    c.ros_alpha[5] = 1.000e0;
    c.ros_gamma[0] = 0.2500000000000000e+00;
    c.ros_gamma[1] = -0.5000000000000000e+00;
    c.ros_gamma[2] = -0.2350400000000000e-01;
    c.ros_gamma[3] = -0.3620000000000000e-01;
    c.ros_gamma[4] = 0.0e0;
    c.ros_gamma[5] = 0.0e0;
    c.ra[1 + 0 * ns] = 0.3000000000000000e+01;
    c.ra[2 + 0 * ns] = 0.1831036793486759e+01;
    c.ra[2 + 1 * ns] = 0.4955183967433795e+00;
    c.ra[3 + 0 * ns] = 0.2304376582692669e+01;
    c.ra[3 + 1 * ns] = -0.5249275245743001e-01;
    c.ra[3 + 2 * ns] = -0.1176798761832782e+01;
    c.ra[4 + 0 * ns] = -0.7170454962423024e+01;
    c.ra[4 + 1 * ns] = -0.4741636671481785e+01;
    c.ra[4 + 2 * ns] = -0.1631002631330971e+02;
    c.ra[4 + 3 * ns] = -0.1062004044111401e+01;
    for j in 0..4 {
        c.ra[5 + j * ns] = c.ra[4 + j * ns];
    }
    c.ra[5 + 4 * ns] = 1.0;
    c.rc[1 + 0 * ns] = -0.1200000000000000e+02;
    c.rc[2 + 0 * ns] = -0.8791795173947035e+01;
    c.rc[2 + 1 * ns] = -0.2207865586973518e+01;
    c.rc[3 + 0 * ns] = 0.1081793056857153e+02;
    c.rc[3 + 1 * ns] = 0.6780270611428266e+01;
    c.rc[3 + 2 * ns] = 0.1953485944642410e+02;
    c.rc[4 + 0 * ns] = 0.3419095006749676e+02;
    c.rc[4 + 1 * ns] = 0.1549671153725963e+02;
    c.rc[4 + 2 * ns] = 0.5474760875964130e+02;
    c.rc[4 + 3 * ns] = 0.1416005392148534e+02;
    c.rc[5 + 0 * ns] = 0.3462605830930532e+02;
    c.rc[5 + 1 * ns] = 0.1530084976114473e+02;
    c.rc[5 + 2 * ns] = 0.5699955578662667e+02;
    c.rc[5 + 3 * ns] = 0.1840807009793095e+02;
    c.rc[5 + 4 * ns] = -0.5714285714285717e+01;
    for j in 0..4 {
        c.ros_m[j] = c.ra[4 + j * ns];
    }
    c.ros_m[4] = 1.0;
    c.ros_m[5] = 1.0;
    c.ros_e[0] = 0.0e+00;
    c.ros_e[1] = 0.0e+00;
    c.ros_e[2] = 0.0e+00;
    c.ros_e[3] = 0.0e+00;
    c.ros_e[4] = 0.0e+00;
    c.ros_e[5] = 1.0e+00;
    c.ros_newf[0] = true;
    c.ros_newf[1] = true;
    c.ros_newf[2] = true;
    c.ros_newf[3] = true;
    c.ros_newf[4] = true;
    c.ros_newf[5] = true;
    c.ros_d[1 + 0 * ns] = 0.2509876703708589e+02;
    c.ros_d[1 + 1 * ns] = 0.1162013104361867e+02;
    c.ros_d[1 + 2 * ns] = 0.2849148307714626e+02;
    c.ros_d[1 + 3 * ns] = -0.5664021568594133e+01;
    c.ros_d[1 + 4 * ns] = 0.0000000000000000e+00;
    c.ros_d[2 + 0 * ns] = 0.1638054557396973e+01;
    c.ros_d[2 + 1 * ns] = -0.7373619806678748e+00;
    c.ros_d[2 + 2 * ns] = 0.8477918219238990e+01;
    c.ros_d[2 + 3 * ns] = 0.1599253148779520e+02;
    c.ros_d[2 + 4 * ns] = -0.1882352941176471e+01;
    c.ros_elo = 4;
    Ok(c)
}
