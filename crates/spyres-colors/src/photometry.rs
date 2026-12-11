// SPDX-License-Identifier: GPL-3.0-or-later
//! Bolometric and synthetic filter photometry evaluators
//! (`colors/private/bolometric.f90`, `synthetic.f90`, `colors_history.f90`).
//!
//! Computes:
//! - Bolometric flux $F_{\mathrm{bol}} = \int F_\lambda(\lambda)\,d\lambda$
//!   and magnitude $m_{\mathrm{bol}} = -2.5 \log_{10}(F_{\mathrm{bol}})$.
//! - Photon-counting synthetic filter flux
//!   $F_{\mathrm{syn}} = \int F_\lambda S_\lambda \lambda\,d\lambda /
//!   \int S_\lambda \lambda\,d\lambda$ and magnitude
//!   $m_{\mathrm{band}} = -2.5 \log_{10}(F_{\mathrm{syn}} / F_0)$.
//! - Zero-point fluxes in Vega, AB ($f_\nu = 3631\,\mathrm{Jy}$), and ST
//!   ($f_\lambda = 3.63 \times 10^{-9}$) systems.

use spyres_const::CLIGHT;

use crate::filters_data::{
    JOHNSON_FILTERS, NUM_COLORS_OUT, NUM_JOHNSON_FILTERS,
};
use crate::sed_cube::SedCube;
use crate::types::{ColorsError, MagSystem, RealScalar, SedInterpMethod};
use crate::utils::{
    compute_interp_radius_lookup, interpolate_array, simpson_integration_fn,
};

/// Clamps negative flux entries at `i < n - 1` or non-positive wavelengths to
/// zero (`bolometric.f90:calculate_bolometric_phot`).
#[inline]
fn cleaned_flux_at<T: RealScalar>(
    wavelengths: &[f64],
    fluxes: &[T],
    i: usize,
) -> T {
    let n = wavelengths.len();
    if i + 1 < n && (wavelengths[i] <= 0.0 || fluxes[i].val() < 0.0) {
        T::zero()
    } else {
        fluxes[i]
    }
}

/// `fluxes(i) * filter_on_sed_grid(i)` as `calculate_synthetic` compiles
/// `convolved_flux = fluxes*filter_on_sed_grid` (`synthetic.f90:66`): for
/// `n <= 3` a scalar loop (`synthetic.o:0x2920`) and otherwise a paired
/// loop (`0x1740-0x1756`), both with the flux as destination, except the odd
/// last element of the paired loop (`0x1784-0x178b`), whose destination is
/// the filter value (#1606).
#[inline]
pub(crate) fn convolve_at<T: RealScalar>(
    flux: T,
    filter: f64,
    i: usize,
    n: usize,
) -> T {
    if n >= 4 && n % 2 == 1 && i == n - 1 {
        T::from_f64(filter).mul_strict(flux)
    } else {
        flux.mul_strict(T::from_f64(filter))
    }
}

/// `filt_wave(i) * filt_trans(i)` as the AB and ST zero points compile it
/// (`synthetic.o:0x440-0x457`, `0x49c-0x4a6`; `0x980-0x996`, `0x9db-0x9e4`):
/// the paired loop has the wavelength as destination, the odd last element
/// the transmission (#1606).
#[inline]
fn wave_times_trans_at(wave: f64, trans: f64, i: usize, n: usize) -> f64 {
    if n % 2 == 1 && i == n - 1 {
        spyres_math::f_mul_mesa(trans, wave)
    } else {
        spyres_math::f_mul_mesa(wave, trans)
    }
}

/// Simpson integrals `int_flux` and `int_filter` over `x` and their ratio
/// with `calculate_synthetic_flux`'s length checks and `-1.0` fallback
/// (`synthetic.f90:126-142`); `num_at` and `den_at` give the integrands.
fn photon_flux_ratio<T, F, G>(
    x: &[f64],
    num_len: usize,
    den_len: usize,
    num_at: F,
    den_at: G,
) -> Result<T, ColorsError>
where
    T: RealScalar,
    F: Fn(usize) -> T,
    G: Fn(usize) -> f64,
{
    let n = x.len();
    if num_len != n || den_len != n || n < 2 {
        let got = if num_len == n { den_len } else { num_len };
        return Err(ColorsError::InvalidArrayLength {
            context: "calculate_synthetic_flux",
            got,
            expected: n.max(2),
        });
    }
    let int_flux = simpson_integration_fn(x, n, num_at)?;
    let int_filt = simpson_integration_fn(x, n, den_at)?;
    if int_filt > 0.0 {
        // `synthetic.o:0x19f7` (`int_flux` is the destination).
        Ok(int_flux.div_f64(int_filt))
    } else {
        // `synthetic.f90:136-141`: non-positive or NaN filter integral -> `-1.0`.
        Ok(T::from_f64(-1.0))
    }
}

/// Recompute the photon-weighted filter integral `int(w * F * S)` of one
/// filter in MESA's operand order when the fused native pass gives `NaN`
/// (#1606): the integrand is `wavelengths(i) * convolved_flux(i)`
/// (`synthetic.o:0x1f80-0x1fd2`) with `convolved_flux` from [`convolve_at`].
#[cold]
#[inline(never)]
fn photon_integral_nan_bits<T: RealScalar>(
    w: &[f64],
    fluxes: &[T],
    filter: &[f64],
) -> Result<T, ColorsError> {
    let n = w.len();
    simpson_integration_fn(w, n, |i| {
        T::from_f64(w[i]).mul_strict(convolve_at(
            cleaned_flux_at(w, fluxes, i),
            filter[i],
            i,
            n,
        ))
    })
}

/// Recompute the bolometric integral with the routed quadrature when the
/// fused native pass gives `NaN` (#1606).
#[cold]
#[inline(never)]
fn bolometric_integral_nan_bits<T: RealScalar>(
    w: &[f64],
    fluxes: &[T],
) -> Result<T, ColorsError> {
    simpson_integration_fn(w, w.len(), |i| cleaned_flux_at(w, fluxes, i))
}

/// Evaluates `-2.5 * log10(x)` matching gfortran's `mulsd [2.5]; xorpd [signbit]`
/// (`colors/private/bolometric.o:0x16d,0x175`, `#1148`), preventing
/// LLVM `-O3` from folding `-(2.5 * y)` into `(-2.5) * y` and dropping the
/// quiet-`NaN` sign flip.
#[inline]
pub(crate) fn mesa_neg_2p5_log10<T: RealScalar>(x: T) -> T {
    if x.val().is_nan() {
        // `bolometric.o:0x16d,0x175` (`#1148`): gfortran emits
        // `mulsd [2.5]; xorpd [signbit]`, whereas LLVM `-O3` folds
        // `-(2.5 * log10(x))` into `(-2.5) * log10(x)` (and eliminates any
        // `-(2.5 * ...)` vs `^ signbit` branch on the same expression).
        // Computing `log10(x)` directly and flipping bit 63 guarantees the
        // exact x86-64 gfortran `NaN` sign bit.
        let q = spyres_math::libm_log10(x.val());
        T::from_f64(f64::from_bits(q.to_bits() ^ (1_u64 << 63)))
    } else {
        T::from_f64(-2.5) * x.log10()
    }
}

/// Converts an integrated flux $F > 0$ into a Pogson magnitude
/// $m = -2.5 \log_{10}(F)$, returning `99.0` if $F \le 0$
/// (`colors/private/bolometric.f90:100-108`).
#[inline]
#[must_use]
pub fn flux_to_magnitude<T: RealScalar>(flux: T) -> T {
    if flux.val() <= 0.0 {
        T::from_f64(99.0)
    } else {
        mesa_neg_2p5_log10(flux)
    }
}

/// Integrates bolometric flux $F_{\mathrm{bol}} = \int F_\lambda\,d\lambda$
/// in-place, zeroing negative or non-positive-wavelength entries in
/// `fluxes[0..n-1]` before quadrature and returning `(bol_mag, bol_flux)`
/// (`colors/private/bolometric.f90:75-98`).
///
/// # Errors
/// Returns [`ColorsError::InvalidArrayLength`] if `wavelengths` and `fluxes`
/// differ in length or have fewer than 2 points.
pub fn calculate_bolometric_phot_mut<T: RealScalar>(
    wavelengths: &[f64],
    fluxes: &mut [T],
) -> Result<(T, T), ColorsError> {
    let n = wavelengths.len();
    if fluxes.len() != n || n < 2 {
        return Err(ColorsError::InvalidArrayLength {
            context: "calculate_bolometric_phot_mut",
            got: fluxes.len(),
            expected: n.max(2),
        });
    }
    for i in 0..(n - 1) {
        if wavelengths[i] <= 0.0 || fluxes[i].val() < 0.0 {
            fluxes[i] = T::zero();
        }
    }
    let bol_flux = simpson_integration_fn(wavelengths, n, |i| fluxes[i])?;
    Ok((flux_to_magnitude(bol_flux), bol_flux))
}

/// Integrates bolometric flux $F_{\mathrm{bol}} = \int F_\lambda\,d\lambda$
/// via [`simpson_integration_fn`] and returns `(bol_mag, bol_flux)`
/// (`bolometric.f90:calculate_bolometric_phot`).
///
/// Follows upstream MESA by clamping negative flux entries over
/// `0..(wavelengths.len() - 1)` to zero before integration.
///
/// # Errors
/// Returns [`ColorsError::InvalidArrayLength`] if `wavelengths` and `fluxes`
/// differ in length or have fewer than 2 points.
pub fn calculate_bolometric_phot<T: RealScalar>(
    wavelengths: &[f64],
    fluxes: &[T],
) -> Result<(T, T), ColorsError> {
    let n = wavelengths.len();
    if fluxes.len() != n || n < 2 {
        return Err(ColorsError::InvalidArrayLength {
            context: "calculate_bolometric_phot",
            got: fluxes.len(),
            expected: n.max(2),
        });
    }
    let bol_flux = simpson_integration_fn(wavelengths, n, |i| {
        cleaned_flux_at(wavelengths, fluxes, i)
    })?;
    Ok((flux_to_magnitude(bol_flux), bol_flux))
}

/// Computes the photon-counting synthetic filter flux
/// $F_{\mathrm{syn}} = \int F_{\mathrm{conv}}(\lambda)\,\lambda\,d\lambda /
/// \int S_\lambda(\lambda)\,\lambda\,d\lambda$
/// (`synthetic.f90:126-142`), returning `-1.0` when the integrated filter
/// transmission is not strictly positive (`#1156`).
///
/// # Errors
/// Returns [`ColorsError::InvalidArrayLength`] if array lengths are mismatched
/// or shorter than `2` (`#169`, `#1288`).
pub fn calculate_synthetic_flux<T: RealScalar>(
    wavelengths: &[f64],
    convolved_flux: &[T],
    filter_on_sed_grid: &[f64],
) -> Result<T, ColorsError> {
    // `convolved_flux*wavelengths` and `filter_on_sed_grid*wavelengths`
    // compile with the wavelength as destination in every lane
    // (`synthetic.o:0x1f80-0x1fd2`, `0x1e80-0x1ed9`, #1606).
    photon_flux_ratio(
        wavelengths,
        convolved_flux.len(),
        filter_on_sed_grid.len(),
        |i| T::from_f64(wavelengths[i]).mul_strict(convolved_flux[i]),
        |i| spyres_math::f_mul_mesa(wavelengths[i], filter_on_sed_grid[i]),
    )
}

/// Computes the synthetic filter magnitude
/// $m = -2.5 \log_{10}(F_{\mathrm{syn}} / F_0)$ for a given SED and filter
/// transmission curve (`synthetic.f90:36-123`).
///
/// Matches upstream MESA by multiplying uncleaned `fluxes * f_on_sed` directly
/// and returning `f64::MAX` (`huge(1.0_dp)`) whenever `zero_point_flux <= 0`,
/// `synthetic_flux <= 0`, or either is `NaN` (`#1156`).
///
/// # Errors
/// Returns [`ColorsError::InvalidArrayLength`] if input slices differ in length
/// or have fewer than 2 points (`#169`, `#1288`).
/// Shared helper evaluating uncleaned convolution and synthetic magnitude
/// (`synthetic.f90:66, 108-120`).
fn synthetic_mag_from_convolved<T: RealScalar>(
    wavelengths: &[f64],
    convolved: &[T],
    filter_on_sed_grid: &[f64],
    zero_point_flux: f64,
) -> Result<T, ColorsError> {
    let syn_flux =
        calculate_synthetic_flux(wavelengths, convolved, filter_on_sed_grid)?;
    if zero_point_flux > 0.0 && syn_flux.val() > 0.0 {
        Ok(mesa_neg_2p5_log10(syn_flux.div_f64(zero_point_flux)))
    } else {
        Ok(T::from_f64(f64::MAX))
    }
}

/// Computes the synthetic filter magnitude
/// $m = -2.5 \log_{10}(F_{\mathrm{syn}} / F_0)$ for a given SED and filter
/// transmission curve without zero-point/CSV diagnostics
/// (`colors/private/synthetic.f90:36-123`).
///
/// Matches upstream MESA by multiplying uncleaned `fluxes * f_on_sed` directly
/// and returning `f64::MAX` (`huge(1.0_dp)`) whenever `!(zero_point_flux > 0)`
/// or `!(syn_flux > 0)` (`#1156`).
///
/// # Errors
/// Returns [`ColorsError::InvalidArrayLength`] if slices differ in length or
/// have fewer than 2 points (`#169`, `#1288`).
pub fn calculate_synthetic<T: RealScalar>(
    wavelengths: &[f64],
    fluxes: &[T],
    filter_wavelengths: &[f64],
    filter_trans: &[f64],
    zero_point_flux: f64,
) -> Result<T, ColorsError> {
    let n = wavelengths.len();
    if fluxes.len() != n || n < 2 {
        return Err(ColorsError::InvalidArrayLength {
            context: "calculate_synthetic",
            got: fluxes.len(),
            expected: n.max(2),
        });
    }
    let f_on_sed =
        interpolate_array(filter_wavelengths, filter_trans, wavelengths)?;
    let convolved: Vec<T> = (0..n)
        .map(|i| convolve_at(fluxes[i], f_on_sed[i], i, n))
        .collect();
    synthetic_mag_from_convolved(
        wavelengths,
        &convolved,
        &f_on_sed,
        zero_point_flux,
    )
}

/// Full MESA-parity synthetic magnitude evaluator including optional SED CSV
/// export (`synthetic.f90:36-123`).
///
/// When `make_sed` is `true`, creates `colors_results_directory` if missing and
/// writes `<remove_dat(filter_name)>_SED[_<model_number:08>].csv` in `ES14.6`
/// format.
///
/// # Errors
/// Returns [`ColorsError::InvalidArrayLength`] on mismatched or short input
/// slices (`#169`, `#1288`), or [`ColorsError::SyntheticCsvIo`]
/// (carrying `fallback_mag = f64::MAX`) if CSV creation/writing fails.
pub fn calculate_synthetic_with_csv(
    wavelengths: &[f64],
    fluxes: &[f64],
    filter_wavelengths: &[f64],
    filter_trans: &[f64],
    zero_point_flux: f64,
    filter_name: &str,
    make_sed: bool,
    sed_per_model: bool,
    colors_results_directory: &str,
    model_number: usize,
) -> Result<f64, ColorsError> {
    let n = wavelengths.len();
    if fluxes.len() != n || n < 2 {
        return Err(ColorsError::InvalidArrayLength {
            context: "calculate_synthetic_with_csv",
            got: fluxes.len(),
            expected: n.max(2),
        });
    }
    let f_on_sed =
        interpolate_array(filter_wavelengths, filter_trans, wavelengths)?;
    let convolved: Vec<f64> = (0..n)
        .map(|i| convolve_at(fluxes[i], f_on_sed[i], i, n))
        .collect();

    if make_sed {
        let dir = std::path::Path::new(colors_results_directory);
        if !dir.exists() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Err(err) = crate::loader::filters_csv::write_sed_csv_arrays(
            dir,
            crate::utils::remove_dat(filter_name),
            wavelengths,
            fluxes,
            filter_wavelengths,
            filter_trans,
            &convolved,
            sed_per_model,
            model_number,
        ) {
            let (path, detail) = match err {
                ColorsError::IoError { path, detail } => (path, detail),
                other => {
                    (colors_results_directory.to_string(), other.to_string())
                }
            };
            return Err(ColorsError::SyntheticCsvIo {
                fallback_mag: f64::MAX,
                path,
                detail,
            });
        }
    }

    synthetic_mag_from_convolved(
        wavelengths,
        &convolved,
        &f_on_sed,
        zero_point_flux,
    )
}

/// Computes the Vega photon-counting zero-point flux for a filter curve
/// (`synthetic.f90:145-170`), returning `-1.0` if integrated filter
/// transmission is non-positive (`#1156`).
///
/// # Errors
/// Returns [`ColorsError::InvalidArrayLength`] if filter interpolation or
/// quadrature inputs have invalid lengths (`#169`, `#1288`).
pub fn compute_vega_zero_point(
    vega_wave: &[f64],
    vega_flux: &[f64],
    filt_wave: &[f64],
    filt_trans: &[f64],
) -> Result<f64, ColorsError> {
    let f_on_vega = interpolate_array(filt_wave, filt_trans, vega_wave)?;
    // `vega_flux*filt_on_vega_grid` (`synthetic.o:0xe00-0xe51`),
    // `vega_wave*conv_flux` (`0xf80-0xfc6`) and `vega_wave*filt_on_vega_grid`
    // (`0x1100-0x114e`), the left operand the destination in every lane
    // (#1606).
    let conv: Vec<f64> = vega_flux
        .iter()
        .zip(f_on_vega.iter())
        .map(|(&vf, &ft)| spyres_math::f_mul_mesa(vf, ft))
        .collect();
    photon_flux_ratio(
        vega_wave,
        conv.len(),
        f_on_vega.len(),
        |i| spyres_math::f_mul_mesa(vega_wave[i], conv[i]),
        |i| spyres_math::f_mul_mesa(vega_wave[i], f_on_vega[i]),
    )
}

/// Computes the AB photon-counting zero-point flux ($f_\nu = 3631\,$Jy,
/// $f_\lambda = 3.631 \times 10^{-20} (c \cdot 10^8) / \lambda^2$) on the
/// filter wavelength grid (`synthetic.f90:174-204`), returning `-1.0` if
/// integrated filter transmission is non-positive (`#1156`).
///
/// # Errors
/// Returns [`ColorsError::InvalidArrayLength`] if `filt_wave` and `filt_trans`
/// have invalid lengths (`#169`, `#1288`).
pub fn compute_ab_zero_point(
    filt_wave: &[f64],
    filt_trans: &[f64],
) -> Result<f64, ColorsError> {
    let n = filt_wave.len();
    if filt_trans.len() != n || n < 2 {
        return Err(ColorsError::InvalidArrayLength {
            context: "compute_ab_zero_point",
            got: filt_trans.len(),
            expected: n.max(2),
        });
    }
    // `ab_sed_flux = 3.631d-20*((clight*1d8)/filt_wave**2)` compiles as
    // `((clight*1d8)/(w*w))*3.631d-20` (`synthetic.o:0x60e-0x61a`), and
    // `ab_sed_flux*filt_trans*filt_wave` as `(trans*ab)*wave` in every lane
    // (`0x740-0x7a7`) (#1606).
    let ab: Vec<f64> = filt_wave
        .iter()
        .map(|&w| {
            if w > 0.0 {
                spyres_math::f_mul_mesa(
                    spyres_math::f_div_mesa(
                        CLIGHT * 1.0e8,
                        spyres_math::f_mul_mesa(w, w),
                    ),
                    3.631e-20,
                )
            } else {
                0.0
            }
        })
        .collect();
    photon_flux_ratio(
        filt_wave,
        n,
        n,
        |i| {
            spyres_math::f_mul_mesa(
                spyres_math::f_mul_mesa(filt_trans[i], ab[i]),
                filt_wave[i],
            )
        },
        |i| wave_times_trans_at(filt_wave[i], filt_trans[i], i, n),
    )
}

/// Computes the ST photon-counting zero-point flux
/// ($f_\lambda = 3.63 \times 10^{-9}$) on the filter wavelength grid
/// (`synthetic.f90:208-228`), returning `-1.0` if integrated filter
/// transmission is non-positive (`#1156`).
///
/// # Errors
/// Returns [`ColorsError::InvalidArrayLength`] if `filt_wave` and `filt_trans`
/// have invalid lengths (`#169`, `#1288`).
pub fn compute_st_zero_point(
    filt_wave: &[f64],
    filt_trans: &[f64],
) -> Result<f64, ColorsError> {
    let n = filt_wave.len();
    if filt_trans.len() != n || n < 2 {
        return Err(ColorsError::InvalidArrayLength {
            context: "compute_st_zero_point",
            got: filt_trans.len(),
            expected: n.max(2),
        });
    }
    // `st_sed_flux*filt_trans*filt_wave` compiles as `(trans*3.63d-9)*wave`
    // in every lane (`synthetic.o:0x200-0x267`) (#1606).
    photon_flux_ratio(
        filt_wave,
        n,
        n,
        |i| {
            spyres_math::f_mul_mesa(
                spyres_math::f_mul_mesa(filt_trans[i], 3.63e-9),
                filt_wave[i],
            )
        },
        |i| wave_times_trans_at(filt_wave[i], filt_trans[i], i, n),
    )
}

impl SedCube {
    /// Evaluates the 10-column `colors` history output vector
    /// `[Mag_bol, Flux_bol, Interp_rad, B, I, J, M, R, U, V]` using cubic
    /// Hermite SED interpolation, generic over [`RealScalar`] (`f64` and
    /// `DualOrder1<N>`) (`colors_history.f90:data_for_colors_history_columns`).
    ///
    /// # Errors
    /// Returns [`ColorsError`] if quadrature fails.
    pub fn eval_colors_generic<T: RealScalar>(
        &self,
        teff: T,
        log_g: T,
        metallicity: T,
        r: T,
        d: T,
        mag_system: MagSystem,
    ) -> Result<[T; NUM_COLORS_OUT], ColorsError> {
        let interp_rad = compute_interp_radius_lookup(
            teff.val(),
            log_g.val(),
            metallicity.val(),
            &self.lu_teff,
            &self.lu_logg,
            &self.lu_meta,
        )?;
        if self.wavelengths.len() == 1199 {
            let mut sed_buf = [T::zero(); 1199];
            self.eval_sed_hermite_into(
                teff,
                log_g,
                metallicity,
                r,
                d,
                &mut sed_buf,
            );
            return self
                .colors_from_sed_generic(&sed_buf, interp_rad, mag_system);
        }
        let fluxes =
            self.eval_sed_hermite_generic(teff, log_g, metallicity, r, d);
        self.colors_from_sed_generic(&fluxes, interp_rad, mag_system)
    }

    /// Evaluates the 10-column `colors` history output vector in `f64`
    /// precision for any [`SedInterpMethod`] (`Hermite`, `Linear`, or `Knn`).
    ///
    /// # Errors
    /// Returns [`ColorsError`] if quadrature fails.
    pub fn eval_colors(
        &self,
        teff: f64,
        log_g: f64,
        metallicity: f64,
        r: f64,
        d: f64,
        mag_system: MagSystem,
        method: SedInterpMethod,
    ) -> Result<[f64; NUM_COLORS_OUT], ColorsError> {
        // Fast-path stack-allocated Hermite SED evaluation when requested.
        if method == SedInterpMethod::Hermite {
            return self.eval_colors_generic(
                teff,
                log_g,
                metallicity,
                r,
                d,
                mag_system,
            );
        }
        let interp_rad = compute_interp_radius_lookup(
            teff,
            log_g,
            metallicity,
            &self.lu_teff,
            &self.lu_logg,
            &self.lu_meta,
        )?;
        let fluxes = self.eval_sed(teff, log_g, metallicity, r, d, method)?;
        self.colors_from_sed_generic(&fluxes, interp_rad, mag_system)
    }

    /// Computes `[Mag_bol, Flux_bol, Interp_rad, B, I, J, M, R, U, V]` from an
    /// already-diluted SED vector `fluxes` in a single fused Simpson pass.
    fn colors_from_sed_generic<T: RealScalar>(
        &self,
        fluxes: &[T],
        interp_rad: f64,
        mag_system: MagSystem,
    ) -> Result<[T; NUM_COLORS_OUT], ColorsError> {
        let w = &self.wavelengths;
        let n = w.len();
        if fluxes.len() != n || n < 2 {
            return Err(ColorsError::InvalidArrayLength {
                context: "colors_from_sed_generic",
                got: fluxes.len(),
                expected: n.max(2),
            });
        }

        let mut bol_flux = T::zero();
        let mut int_flux = [T::zero(); NUM_JOHNSON_FILTERS];
        // Accumulate bolometric and photon-weighted filter integrals matching
        // `colors_utils.f90:simpson_integration` and `synthetic.f90` term order.
        let mut i = 0usize;
        while i + 2 < n {
            let h1 = w[i + 1] - w[i];
            let h2 = w[i + 2] - w[i + 1];
            let h12 = h1 + h2;
            let w_outer = T::from_f64(h12 / 6.0);
            let k0 = T::from_f64(2.0 * h1 - h2);
            let k1 = T::from_f64(h12 * h12);
            let k2 = T::from_f64(2.0 * h2 - h1);
            let h12_prod = h1 * h2;

            let f0 = cleaned_flux_at(w, fluxes, i);
            let f1 = cleaned_flux_at(w, fluxes, i + 1);
            let f2 = cleaned_flux_at(w, fluxes, i + 2);
            let b0 = (f0 * k0).div_f64(h1);
            let b1 = (f1 * k1).div_f64(h12_prod);
            let b2 = (f2 * k2).div_f64(h2);
            bol_flux = bol_flux + w_outer * (b0 + b1 + b2);

            for (f_idx, acc) in int_flux.iter_mut().enumerate() {
                let fg = &self.filters_on_sed_grid[f_idx];
                let y0 = (f0 * T::from_f64(fg[i])) * T::from_f64(w[i]);
                let y1 = (f1 * T::from_f64(fg[i + 1])) * T::from_f64(w[i + 1]);
                let y2 = (f2 * T::from_f64(fg[i + 2])) * T::from_f64(w[i + 2]);
                let s0 = (y0 * k0).div_f64(h1);
                let s1 = (y1 * k1).div_f64(h12_prod);
                let s2 = (y2 * k2).div_f64(h2);
                *acc = *acc + w_outer * (s0 + s1 + s2);
            }
            i += 2;
        }
        if n.is_multiple_of(2) {
            let dx = T::from_f64(0.5 * (w[n - 1] - w[n - 2]));
            let f_last = cleaned_flux_at(w, fluxes, n - 1);
            let f_prev = cleaned_flux_at(w, fluxes, n - 2);
            bol_flux = bol_flux + dx * (f_last + f_prev);
            for (f_idx, acc) in int_flux.iter_mut().enumerate() {
                let fg = &self.filters_on_sed_grid[f_idx];
                let y_last =
                    (f_last * T::from_f64(fg[n - 1])) * T::from_f64(w[n - 1]);
                let y_prev =
                    (f_prev * T::from_f64(fg[n - 2])) * T::from_f64(w[n - 2]);
                *acc = *acc + dx * (y_last + y_prev);
            }
        }

        // The fused pass reorders operands, which changes only `NaN` bits;
        // a `NaN` integral is recomputed in MESA's operand order (#1606).
        if bol_flux.val().is_nan() {
            bol_flux = bolometric_integral_nan_bits(w, fluxes)?;
        }
        for (f_idx, acc) in int_flux.iter_mut().enumerate() {
            if acc.val().is_nan() {
                *acc = photon_integral_nan_bits(
                    w,
                    fluxes,
                    &self.filters_on_sed_grid[f_idx],
                )?;
            }
        }

        let mut out = [T::zero(); NUM_COLORS_OUT];
        out[0] = flux_to_magnitude(bol_flux);
        out[1] = bol_flux;
        out[2] = T::from_f64(interp_rad);

        for (f_idx, &iflux) in int_flux.iter().enumerate() {
            let zp = JOHNSON_FILTERS[f_idx].zero_point(mag_system);
            let norm = self.filter_norm_integrals[f_idx];
            let syn_flux = iflux.div_f64(norm);
            // Match `colors/private/synthetic.f90:110-120`: return `huge(1.0_dp)`
            // (`f64::MAX`) when `zero_point_flux <= 0` or `synthetic_flux <= 0`.
            out[3 + f_idx] = if zp > 0.0 && syn_flux.val() > 0.0 {
                mesa_neg_2p5_log10(syn_flux.div_f64(zp))
            } else {
                T::from_f64(f64::MAX)
            };
        }
        Ok(out)
    }
}

#[cfg(test)]
mod nan_bit_tests {
    use super::{convolve_at, wave_times_trans_at};

    const NAN_A: u64 = 0x7FF8_0000_0000_00A1;
    const NAN_B: u64 = 0xFFF8_0000_0000_00B2;

    /// Two `NaN`s meeting keep the destination operand of the compiled
    /// product: the flux (or wavelength) in the paired loop, the filter (or
    /// transmission) in the odd last element; `0 * Inf` is the x86 default
    /// `NaN` (#1606).
    #[test]
    fn convolution_and_filter_weight_select_x86_nan_bits() {
        let a = f64::from_bits(NAN_A);
        let b = f64::from_bits(NAN_B);
        assert_eq!(convolve_at(a, b, 0, 5).to_bits(), NAN_A);
        assert_eq!(convolve_at(a, b, 4, 5).to_bits(), NAN_B);
        assert_eq!(convolve_at(a, b, 2, 3).to_bits(), NAN_A);
        assert_eq!(
            convolve_at(0.0, f64::INFINITY, 1, 4).to_bits(),
            0xFFF8_0000_0000_0000
        );
        assert_eq!(wave_times_trans_at(a, b, 0, 3).to_bits(), NAN_A);
        assert_eq!(wave_times_trans_at(a, b, 2, 3).to_bits(), NAN_B);
        assert_eq!(wave_times_trans_at(a, b, 3, 4).to_bits(), NAN_A);
    }
}
