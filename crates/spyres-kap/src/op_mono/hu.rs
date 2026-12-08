// SPDX-License-Identifier: GPL-3.0-or-later
//! The OP monochromatic Rosseland opacity of `op_mono_method = 'hu'`
//! (Hu et al. 2011, MNRAS 418), `#286` package P3.
//!
//! Ports, from MESA `26.4.1`:
//!
//! - `kap/public/kap_lib.f90`: `kap_get_op_mono` (`:345-412`),
//!   `op_mono_get_kap` (`:533-562`) and `get_op_mono_args` (`:611-677`);
//! - `kap/private/op_eval.f90`: `eval_op_ev` (`:257-391`);
//! - `kap/private/op_ev.f90`: `abund` (`:39-81`), `rd` (`:84-143`), `ross`
//!   (`:145-171`), `mix` (`:173-203`) and `interp` (`:205-227`);
//! - `kap/private/op_common.f`: `xindex` (`:8-37`), `jrange` (`:40-53`),
//!   `findne` (`:56-163`), `yindex` (`:166-184`), `findux` (`:187-202`),
//!   `fint` (`:205-216`), `fintp` (`:218-228`), `scatt` (`:231-278`) and
//!   `screen1` (`:280-310`);
//! - `kap/private/op_load.f`: `solve` (`:475-514`), `BRCKR` (`:517-582`),
//!   `FUNS` (`:584-600`), `FMH` (`:602-618`), `FDETA` (`:620-674`),
//!   `FDF1F2` (`:676-705`) and `screen2` (`:708-764`); `msh` is
//!   [`Op4Stars::msh`].
//!
//! # Arithmetic reproduced
//! - The OP routines are single precision (`real`, and implicit `REAL` in the
//!   fixed-form `op_common.f` and `op_load.f`); they are `f32` here, in
//!   upstream's order of operations, with a conversion wherever upstream mixes
//!   in a double (`1.660531d-24`, `1.d0/rs`, `dble(...)` arguments) and a
//!   rounding to `f32` on each assignment to a `real`.
//! - Every transcendental is called on a double: `op_ev.o` and `op_eval.o`
//!   import `crmath`'s `log10`, `op_common.o` `crmath`'s `log10` and
//!   `math_lib`'s `exp10`, and `op_load.o` `crmath`'s `exp` and `log` and
//!   `math_lib`'s `pow` (the reference build's undefined symbols). They are
//!   [`spyres_math::log10`], [`spyres_math::exp10`],
//!   [`spyres_math::exp`], [`spyres_math::log`] and
//!   [`spyres_math::pow`]. `sqrt` of a `real` is the correctly rounded
//!   single-precision square root, [`f32::sqrt`]; `x**2` is `x*x`.
//! - The reference build has no fused multiply-add (`x86-64` baseline, no
//!   `-ffast-math`), so none is used here.
//!
//! # Work arrays and threads
//! Upstream passes per-thread slices of `s% op_mono_umesh1`, `..._semesh1`,
//! `..._ff1` and `..._rs1` (`star/private/kap_support.f90:328-360`). Each call
//! writes every element it later reads: `msh` the first `ntot` points of
//! `umesh` and `semesh`, `rd` the first `ntot` points of `ff` for the `nel`
//! elements of the mixture, and `mix` the first `ntot` points of `rs`. No
//! value survives from one call to the next, so the result does not depend on
//! the thread or on earlier calls. SPYRES allocates the arrays per call and
//! forms each mixture cross section directly from `yy2` (the same products
//! and sums as `rd` then `mix`).
//!
//! # Global state
//! `scatt` and `screen1` assign the `op_def` module variables `ite3 = 2`,
//! `umin = umesh(1)` and `umax = umesh(ntot)` (implicit `use op_def`,
//! `op_common.f:239-240, 289-291`). `op_dload` set them to the same values
//! (`op_load.f:122, 176-177`), so the assignments change nothing.
//!
//! # Where SPYRES errors and upstream does not
//! Reads of local arrays outside what upstream set (`efa`, `flrh`, `fscat`,
//! `f` of `screen2`) and indices outside an array's bounds are
//! [`OpMonoError::Unset`] (`#169`, `#922`, `#923`, `#1386`). The OP4STARS 1.3 data reached by
//! the reference evaluations reach none of them.
//!
//! # Output
//! Upstream prints a line where an `ierr` is set (`findne`'s range message,
//! `eval_op_ev`'s "failed in ..." lines) with `write(*,*)`, to standard
//! output. They are written to standard output here too, in gfortran's
//! list-directed form ([`super::fortran_write`]), so they can be compared
//! with MESA's terminal output.

// The loops index several upstream arrays with the same Fortran index, in
// upstream's order; iterator forms would obscure the correspondence.
#![allow(clippy::needless_range_loop)]

use spyres_math::{exp, exp10, log, log10, pow};

use super::fortran_write::{int, real4};
use super::op4stars::{idx3, idx4, Op4Stars, IPE, KZ, NRAD, NU};
use super::OpMonoError;

/// Elements MESA's `op_mono` accepts, `num_op_mono_elements`
/// (`kap/public/kap_def.f90:92`).
pub const NUM_OP_MONO_ELEMENTS: usize = 17;
/// Their atomic numbers, `op_mono_element_Z`
/// (`kap/public/kap_def.f90:527-528`), equal to `kz` of `op_def`.
pub const OP_MONO_ELEMENT_Z: [i32; NUM_OP_MONO_ELEMENTS] = KZ;

/// `AMASS` (`kap/private/op_def.f90:61-63`), default-`REAL` literals.
pub(super) const AMASS: [f32; IPE] = [
    1.0080, 4.0026, 12.0111, 14.0067, 15.9994, 20.179, 22.9898, 24.305,
    26.9815, 28.086, 32.06, 39.948, 40.08, 51.996, 54.9380, 55.847, 58.71,
];

/// `JS(140:320)` (`kap/private/op_def.f90:29-40`).
pub(super) const JS: [i32; 181] = [
    14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 18, 19, 22, 23, 26, 27, 30,
    31, 34, 34, 34, 34, 36, 36, 36, 36, 36, 36, 38, 38, 38, 38, 38, 39, 40, 40,
    40, 40, 40, 41, 42, 42, 42, 42, 42, 43, 44, 44, 44, 44, 44, 45, 46, 46, 46,
    46, 46, 47, 48, 48, 48, 48, 48, 49, 50, 50, 50, 50, 52, 52, 52, 52, 52, 52,
    54, 54, 54, 54, 54, 54, 56, 56, 56, 56, 56, 56, 58, 58, 58, 58, 58, 58, 60,
    60, 60, 60, 60, 60, 62, 62, 62, 62, 62, 63, 64, 64, 64, 64, 64, 65, 66, 66,
    66, 66, 66, 67, 68, 68, 68, 68, 68, 69, 70, 70, 70, 70, 70, 71, 72, 72, 72,
    72, 72, 73, 74, 74, 74, 74, 76, 76, 76, 76, 76, 76, 78, 78, 78, 78, 78, 78,
    80, 80, 80, 80, 80, 80, 82, 82, 82, 82, 82, 82, 84, 84, 84, 84, 84, 84, 86,
    86, 86, 86, 86, 87, 88, 88, 88, 88, 88,
];

/// `JE(140:320)` (`kap/private/op_def.f90:42-53`).
pub(super) const JE: [i32; 181] = [
    52, 56, 56, 58, 58, 60, 60, 60, 60, 62, 62, 64, 64, 66, 66, 68, 68, 70, 70,
    72, 72, 74, 74, 74, 74, 76, 76, 78, 78, 80, 80, 80, 80, 81, 82, 82, 82, 82,
    82, 83, 84, 84, 84, 84, 84, 86, 86, 86, 86, 86, 86, 88, 88, 88, 88, 89, 90,
    90, 90, 88, 88, 88, 88, 92, 92, 92, 92, 94, 94, 94, 94, 94, 94, 89, 90, 90,
    90, 90, 90, 91, 92, 92, 92, 92, 92, 94, 94, 90, 90, 92, 92, 92, 92, 92, 92,
    93, 94, 94, 94, 94, 94, 94, 94, 96, 96, 96, 96, 96, 96, 98, 98, 98, 98, 98,
    98, 99, 100, 100, 100, 100, 100, 100, 100, 102, 102, 102, 102, 102, 102,
    103, 104, 104, 104, 104, 104, 104, 104, 106, 106, 106, 106, 106, 106, 107,
    108, 108, 108, 108, 108, 108, 108, 110, 110, 110, 110, 110, 110, 111, 112,
    112, 112, 112, 112, 112, 112, 114, 114, 114, 114, 114, 114, 115, 116, 116,
    116, 116, 116, 116, 116, 118, 118,
];

/// Mesh type `q = 'm'`: `i3 = 2` (`op_eval.f90:288-289`).
pub(super) const I3: i32 = 2;

/// Lower bound of the second index of `efa` and `flrh`, `7:118`
/// (`op_common.f:66`).
pub(super) const JH_LO: i32 = 7;
/// Upper bound of that index.
pub(super) const JH_HI: i32 = 118;
/// Its extent.
pub(super) const NJH: usize = 112;

/// The mixture arguments of `op_mono_get_kap`, from [`get_op_mono_args`].
#[derive(Debug, Clone, PartialEq)]
pub struct OpMonoArgs {
    /// `nel`: number of OP elements in the mixture.
    pub nel: usize,
    /// `izzp(1:species)`: atomic number of each element, first `nel` set.
    pub izzp: Vec<i32>,
    /// `fap(1:species)`: number fraction of each element.
    pub fap: Vec<f64>,
    /// `fac(1:species)`: opacity scale factor of each element.
    pub fac: Vec<f64>,
}

/// `get_op_mono_args` (`kap/public/kap_lib.f90:611-677`): the OP elements of
/// a composition, with number fractions and opacity factors.
///
/// Arguments are per species: mass fraction `x`, `chem_isos% Z`, `chem_isos%
/// Z_plus_N` and the factor `chem_factors` (`s% op_mono_factors`). A species
/// with `X < min_X_to_include` or `Z = 0` is skipped; `Z` is mapped down to
/// the nearest element of [`OP_MONO_ELEMENT_Z`] (`:645-650`); the factor of
/// an element is that of its last species (`:664`).
///
/// The `kap_is_initialized` test (`:630-633`) is not mirrored: `star_init`
/// calls `kap_init` before any star exists, so it never fails in a star run.
///
/// # Errors
/// [`OpMonoError::Ierr`] with `-1` when the number fractions sum to `<= 0`
/// (`:667-671`); [`OpMonoError::Unset`] when the per-species slices differ in
/// length.
pub fn get_op_mono_args(
    x: &[f64],
    min_x_to_include: f64,
    chem_z: &[i32],
    chem_z_plus_n: &[i32],
    chem_factors: &[f64],
) -> Result<OpMonoArgs, OpMonoError> {
    let species = x.len();
    if chem_z.len() != species
        || chem_z_plus_n.len() != species
        || chem_factors.len() < species
    {
        return Err(OpMonoError::Unset(format!(
            "get_op_mono_args: {species} mass fractions with {} Z, {} Z_plus_N \
             and {} factors",
            chem_z.len(),
            chem_z_plus_n.len(),
            chem_factors.len()
        )));
    }
    let mut nel = 0_usize;
    let mut izzp = vec![0_i32; species];
    let mut fap = vec![0.0_f64; species];
    // `fac` is intent(inout) and not reset (:623); every entry 1..nel is set
    // below before it is read.
    let mut fac = vec![0.0_f64; species];
    for i in 0..species {
        if x[i] < min_x_to_include {
            continue;
        }
        let mut z = chem_z[i];
        if z == 0 {
            continue;
        }
        for &zj in OP_MONO_ELEMENT_Z.iter().rev() {
            if z >= zj {
                z = zj;
                break;
            }
        }
        let iel = if let Some(j) = izzp[..nel].iter().position(|&zz| zz == z) {
            j
        } else {
            nel += 1;
            izzp[nel - 1] = z;
            nel - 1
        };
        fap[iel] += x[i] / f64::from(chem_z_plus_n[i]);
        fac[iel] = chem_factors[i];
    }
    // `sum(fap(1:nel))`: a sequential sum from zero.
    let tot = fap[..nel].iter().fold(0.0_f64, |s, &f| s + f);
    if tot <= 0.0 {
        return Err(OpMonoError::Ierr(
            -1,
            String::from(
                "get_op_mono_args: number fractions sum to <= 0 \
                 (kap/public/kap_lib.f90:667-671)",
            ),
        ));
    }
    for f in &mut fap[..nel] {
        *f /= tot;
    }
    Ok(OpMonoArgs {
        nel,
        izzp,
        fap,
        fac,
    })
}

/// What `op_mono_get_kap` returns (`kap/public/kap_lib.f90:533-562`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpMonoGetKap {
    /// `g1`: $\log_{10}\kappa_{\mathrm{rad}}$.
    pub g1: f64,
    /// `gx1`: $d\log\kappa/d\log T$.
    pub gx1: f64,
    /// `gy1`: $d\log\kappa/d\log\rho$.
    pub gy1: f64,
}

/// What `kap_get_op_mono` returns (`kap/public/kap_lib.f90:345-412`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuKap {
    /// `kap`: the radiative opacity combined with conduction (cgs).
    pub kap: f64,
    /// `dlnkap_dlnRho`.
    pub dlnkap_dlnrho: f64,
    /// `dlnkap_dlnT`.
    pub dlnkap_dlnt: f64,
    /// `0`, or `-1` when `combine_rad_with_conduction` met a bad value and
    /// returned; outputs it had not set then are `NaN`
    /// (`kap/private/kap_eval.f90:751-781`).
    pub ierr: i32,
}

/// Dispatch `kap_get_op_mono` (`kap/public/kap_lib.f90:345-412`), selecting
/// [`super::op_osc::op_mono_alt_get_kap`] when `use_op_mono_alt_get_kap` is
/// true or [`op_mono_get_kap`] otherwise, then combining `kap_rad = exp10(g1)`
/// with electron conduction (`#286`).
///
/// # Errors
/// As [`op_mono_get_kap`] / [`super::op_osc::op_mono_alt_get_kap`], and
/// [`OpMonoError::Ierr`] with `-1` when electron conduction fails
/// (`kap/private/kap_eval.f90:731-735`).
#[allow(clippy::too_many_arguments)]
pub fn kap_get_op_mono_with_alt(
    data: &Op4Stars,
    cfg: &crate::KapConfig,
    zbar: f64,
    log_rho: f64,
    log_t: f64,
    use_op_mono_alt_get_kap: bool,
    args: &OpMonoArgs,
    screening: bool,
) -> Result<HuKap, OpMonoError> {
    let r = if use_op_mono_alt_get_kap {
        super::op_osc::op_mono_alt_get_kap(
            data, true, args, log_t, log_rho, screening,
        )?
    } else {
        op_mono_get_kap(data, args, log_t, log_rho, screening)?
    };
    let kap_rad = exp10(r.g1);
    let (kap, dlnkap_dlnrho, dlnkap_dlnt, ierr) = super::combine_with_ierr(
        cfg, log_rho, log_t, zbar, kap_rad, r.gy1, r.gx1,
    )?;
    Ok(HuKap {
        kap,
        dlnkap_dlnrho,
        dlnkap_dlnt,
        ierr,
    })
}

/// `kap_get_op_mono` with `use_op_mono_alt_get_kap = .false.`
/// (`kap/public/kap_lib.f90:345-412`): [`op_mono_get_kap`], then
/// `kap_rad = exp10(g1)` combined with electron conduction.
///
/// `Rho = exp10(logRho)` and `T = exp10(logT)` (`:389-390`) are computed
/// upstream and never used; they are not computed here. The
/// `kap_is_initialized` test (`:382-385`) is not mirrored (see
/// [`get_op_mono_args`]).
///
/// # Errors
/// As [`kap_get_op_mono_with_alt`].
#[allow(clippy::too_many_arguments)]
pub fn kap_get_op_mono(
    data: &Op4Stars,
    cfg: &crate::KapConfig,
    zbar: f64,
    log_rho: f64,
    log_t: f64,
    args: &OpMonoArgs,
    screening: bool,
) -> Result<HuKap, OpMonoError> {
    kap_get_op_mono_with_alt(
        data, cfg, zbar, log_rho, log_t, false, args, screening,
    )
}

/// `op_mono_get_kap` (`kap/public/kap_lib.f90:533-562`) → `eval_op_ev`
/// (`kap/private/op_eval.f90:257-391`).
///
/// # Errors
/// [`OpMonoError::Ierr`] with upstream's code where `eval_op_ev` returns one
/// without setting `g1`, `gx1`, `gy1`: `1` (element count), `7` (negative
/// fraction), `8` (element not in OP), `102` (`logT` outside 3.5-8,
/// `xindex`), `101` (density out of range, `findne`), `10` (`solve` not
/// converged), `11`/`12` (`FDETA` not converged, `scatt`). Upstream prints a
/// line for each; so does this. [`OpMonoError::Stop`] where `findne` stops;
/// [`OpMonoError::Unset`] where upstream reads unset or out-of-bounds values.
pub fn op_mono_get_kap(
    data: &Op4Stars,
    args: &OpMonoArgs,
    fltp: f64,
    flrhop: f64,
    screening: bool,
) -> Result<OpMonoGetKap, OpMonoError> {
    eval_op_ev(data, args, fltp, flrhop, screening)
}

pub(super) fn emit(line: &str) {
    println!("{line}");
}

/// An unset or out-of-bounds read in `findne`'s local arrays
/// (`kap/private/op_common.f:95-146`; deferred `#922`).
pub(super) fn unset_findne(msg: &str) -> OpMonoError {
    OpMonoError::Unset(format!("{msg} (#169, #922)"))
}

/// An unset or out-of-bounds read in OP4STARS `hu`/`op_common`/`op_ev`/`op_load`
/// helpers (`kap/private/op_common.f:48-271`, `op_ev.f90:114-132`,
/// `op_load.f:733-762`; deferred `#1386`).
pub(super) fn unset(msg: &str) -> OpMonoError {
    OpMonoError::Unset(format!("{msg} (#169, #1386)"))
}

#[inline]
pub(crate) fn f_max_mesa_f32(dst: f32, src: f32) -> f32 {
    if dst > src {
        dst
    } else {
        src
    }
}

#[inline]
pub(crate) fn f_min_mesa_f32(dst: f32, src: f32) -> f32 {
    if dst < src {
        dst
    } else {
        src
    }
}

/// `eval_op_ev` (`kap/private/op_eval.f90:257-391`).
#[allow(clippy::many_single_char_names, clippy::similar_names)]
pub fn eval_op_ev(
    d: &Op4Stars,
    args: &OpMonoArgs,
    fltp: f64,
    flrhop: f64,
    screening: bool,
) -> Result<OpMonoGetKap, OpMonoError> {
    let nel = args.nel;
    // `:282-286`.
    if nel == 0 || nel > IPE {
        let n = i32::try_from(nel).unwrap_or(i32::MAX);
        emit(&format!(" OP - NUMBER OF ELEMENTS OUT OF RANGE:{}", int(n)));
        return Err(OpMonoError::Ierr(
            1,
            format!("eval_op_ev: nel = {nel} out of range"),
        ));
    }
    // `:291-307`.
    let mut izz = [0_i32; IPE];
    let mut fa = [0.0_f32; IPE];
    for i in 0..nel {
        if !KZ.contains(&args.izzp[i]) {
            emit(&format!(
                " OP - CHEM. ELEMENT CANNOT BE INCLUDED: Z = {}",
                int(args.izzp[i])
            ));
            return Err(OpMonoError::Ierr(
                8,
                format!("eval_op_ev: Z = {} not in OP", args.izzp[i]),
            ));
        }
        izz[i] = args.izzp[i];
        #[allow(clippy::cast_possible_truncation)]
        let f = args.fap[i] as f32;
        fa[i] = f;
        if f64::from(f) < 0.0 {
            emit(&format!(" OP - NEGATIVE FRACTIONAL ABUNDANCE:{}", real4(f)));
            return Err(OpMonoError::Ierr(
                7,
                format!("eval_op_ev: fa({}) = {f} < 0", i + 1),
            ));
        }
    }

    // `:310`.
    let ab = abund(nel, &izz, &fa)?;
    // `:318`.
    let m = d.msh()?;
    let ntot = usize::try_from(m.ntot).unwrap_or(0);

    // `:323-324`.
    #[allow(clippy::cast_possible_truncation)]
    let flt = fltp as f32;
    #[allow(clippy::cast_possible_truncation)]
    let flrho = flrhop as f32;

    // `:332-336`.
    let Some((ilab, xi, ih)) = xindex(flt) else {
        emit(" eval_op_ev failed in xindex");
        return Err(OpMonoError::Ierr(
            102,
            format!("xindex: logT = {flt} outside 3.5-8"),
        ));
    };
    // `:343`.
    let (jhmin, jhmax) = jrange(&ih)?;
    // `:348-352`.
    let fne = match findne(
        d, &ilab, &fa, nel, &ab.nkz, jhmin, jhmax, flrho, flt, xi, ab.flmu,
    ) {
        Ok(f) => f,
        Err(e) => {
            if matches!(e, OpMonoError::Ierr(..)) {
                emit(" eval_op_ev failed in findne");
            }
            return Err(e);
        }
    };
    // `:357`.
    let (jh, eta) = yindex(jhmin, fne.jhmax, fne.flne);
    // `:360`.
    let ux = findux(&fne.flr, xi, eta);
    // `:364-367`: `rd` then `mix`.
    let mut rs = vec![0.0_f32; ntot * 16];
    let rion = rd_mix(
        d, nel, &ab.nkz, &izz, &ilab, &jh, ntot, &fa, &args.fac, &mut rs,
    )?;

    if screening {
        // `:371-375`.
        if let Err(e) = scatt(
            &ih, &jh, &rion, &m.uf, &mut rs, &m.umesh, &m.semesh, m.dscat,
            ntot, fne.epa,
        ) {
            if matches!(e, OpMonoError::Ierr(..)) {
                emit(" scattering correction failed in op_eval_ev");
            }
            return Err(e);
        }
        // `:377`.
        screen1(d, &ih, &jh, &rion, &m.umesh, ntot, fne.epa, &mut rs)?;
    }

    // `:381`.
    let rossl = ross(ab.flmu, m.dv, ntot, &rs);
    // `:385`.
    let (g, gx, gy) = interp(&rossl, xi, eta, ux, fne.uy);
    Ok(OpMonoGetKap {
        g1: f64::from(g),
        gx1: f64::from(gx),
        gy1: f64::from(gy),
    })
}

/// What `abund` returns (`kap/private/op_ev.f90:39-81`).
pub struct Abund {
    /// $\log_{10} \mu_{\mathrm{cgs}}$.
    pub flmu: f32,
    /// `fmu1(1:nrad)`, computed for Fortran parity (`abund`, `op_ev.f90:71-76`);
    /// used only by radiative accelerations.
    #[allow(clippy::pub_underscore_fields)]
    pub _fmu1: [f32; NRAD],
    /// `nkz(k)`: 1-based OP element index of mixture element `k`.
    pub nkz: [usize; IPE],
}

/// `abund` (`kap/private/op_ev.f90:39-81`).
pub fn abund(
    nel: usize,
    izz: &[i32; IPE],
    fa: &[f32; IPE],
) -> Result<Abund, OpMonoError> {
    let mut amamu = [0.0_f32; IPE];
    let mut nkz = [0_usize; IPE];
    for k in 0..nel {
        let Some(m) = KZ.iter().position(|&z| z == izz[k]) else {
            // `:59-62`: unreachable after eval_op_ev's check.
            return Err(OpMonoError::Stop(format!(
                "abund: kz(m) not found for izz({}) = {}",
                k + 1,
                izz[k]
            )));
        };
        amamu[k] = AMASS[m];
        nkz[k] = m + 1;
    }
    // `:66-69`.
    let mut fmu = 0.0_f32;
    for k in 0..nel {
        fmu += fa[k] * amamu[k];
    }
    // `:71-76`.
    let mut fmu1 = [0.0_f32; NRAD];
    for k2 in 0..nel {
        let a1 = fa[k2];
        #[allow(clippy::cast_possible_truncation)]
        let c1 = (1.0_f64 / (1.0_f64 - f64::from(a1))) as f32;
        let fmu0 = c1 * (fmu - fa[k2] * amamu[k2]);
        #[allow(clippy::cast_possible_truncation)]
        let v = (f64::from(a1 * (amamu[k2] - fmu0)) * 1.660_531e-24_f64) as f32;
        fmu1[k2] = v;
    }
    // `:78-79`.
    #[allow(clippy::cast_possible_truncation)]
    let fmu = (f64::from(fmu) * 1.660_531e-24_f64) as f32;
    #[allow(clippy::cast_possible_truncation)]
    let flmu = log10(f64::from(fmu)) as f32;
    Ok(Abund {
        flmu,
        _fmu1: fmu1,
        nkz,
    })
}

/// `xindex` (`kap/private/op_common.f:8-37`) for `i3 = 2`; `None` is
/// `ierr = 102`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn xindex(flt: f32) -> Option<([i32; 4], f32, [i32; 4])> {
    if flt < 3.5 || flt > 8.0 {
        return None;
    }
    // `x = 40.*flt/real(i3)`; `ih2 = x` truncates (a NaN `x` is clamped
    // below whatever integer it converts to).
    let x = 40.0_f32 * flt / 2.0_f32;
    let mut ih2 = x as i32;
    ih2 = ih2.max(140 / I3 + 2);
    ih2 = ih2.min(320 / I3 - 3);
    let mut ih = [0_i32; 4];
    let mut ilab = [0_i32; 4];
    for i in 0..4 {
        ih[i] = ih2 + i32::try_from(i).unwrap_or(0) - 1;
        ilab[i] = I3 * ih[i];
    }
    #[allow(clippy::cast_precision_loss)]
    let xi = 2.0_f32 * (x - ih2 as f32) - 1.0_f32;
    Some((ilab, xi, ih))
}

/// `JS(i)` or `JE(i)` for `i` in `140..=320`.
pub(super) fn js_je(
    table: &[i32; 181],
    i: i32,
    what: &str,
) -> Result<i32, OpMonoError> {
    usize::try_from(i - 140)
        .ok()
        .and_then(|k| table.get(k).copied())
        .ok_or_else(|| unset(&format!("jrange: {what}({i}) outside 140:320")))
}

/// `jrange` (`kap/private/op_common.f:40-53`).
pub fn jrange(ih: &[i32; 4]) -> Result<(i32, i32), OpMonoError> {
    let mut jhmin = 0;
    let mut jhmax = 1000;
    for &h in ih {
        jhmin = jhmin.max(js_je(&JS, h * I3, "JS")? / I3);
        jhmax = jhmax.min(js_je(&JE, h * I3, "JE")? / I3);
    }
    Ok((jhmin, jhmax))
}

/// `fint` (`kap/private/op_common.f:205-216`) and the statement function `P`
/// of `solve` (`op_load.f:482-486`): a cubic through `u` at `R = -3, -1, 1,
/// 3`.
#[must_use]
pub fn fint(u: &[f32; 4], r: f32) -> f32 {
    let [u1, u2, u3, u4] = *u;
    let c = -(3.0_f32 * (u3 - u2)) + (u4 - u1);
    let b = (-(3.0_f32 * (u2 + u3)) + 3.0_f32 * (u4 + u1)) + r * c;
    let a = (27.0_f32 * (u3 - u2) - (u4 - u1)) + r * b;
    ((27.0_f32 * (u3 + u2) - 3.0_f32 * (u1 + u4)) + r * a) / 48.0_f32
}

/// `fintp` (`kap/private/op_common.f:218-228`) and the statement function
/// `PP` of `solve` (`op_load.f:488-491`): the derivative of [`fint`].
#[must_use]
pub fn fintp(u: &[f32; 4], r: f32) -> f32 {
    let [u1, u2, u3, u4] = *u;
    let c = -(3.0_f32 * (u3 - u2)) + (u4 - u1);
    let b = (-(3.0_f32 * (u2 + u3)) + 3.0_f32 * (u4 + u1)) + (3.0_f32 * r) * c;
    ((27.0_f32 * (u3 - u2) - (u4 - u1)) + (2.0_f32 * r) * b) / 48.0_f32
}

/// `solve` (`kap/private/op_load.f:475-514`): the `z` with `P(z) = v`, and
/// `uz = PP` at the last iterate before the final step; `None` is
/// `ierr = 10`.
#[must_use]
pub fn solve(u: &[f32; 4], v: f32) -> Option<(f32, f32)> {
    let mut z = (2.0_f32 * v - u[2] - u[1]) / (u[2] - u[1]);
    for _ in 0..10 {
        let uz = fintp(u, z);
        let d = (v - fint(u, z)) / uz;
        z += d;
        if d.abs() < 1.0e-4_f32 {
            return Some((z, uz));
        }
    }
    None
}

/// What `findne` returns (`kap/private/op_common.f:56-163`).
#[allow(dead_code)]
pub struct Findne {
    /// Interpolated $\log_{10} n_e$.
    pub flne: f32,
    /// Derivative $0.25\,(\partial \log_{10}\rho / \partial \log_{10} n_e)_T$.
    pub uy: f32,
    /// Free electrons per atom.
    pub epa: f32,
    /// `flr(i, j)` as `flr[i-1][j-1]`.
    pub flr: [[f32; 4]; 4],
    /// `jhmax` after `findne` lowered it (`intent(inout)`).
    pub jhmax: i32,
}

pub(super) fn jh_slot(jh: i32) -> Option<usize> {
    if (JH_LO..=JH_HI).contains(&jh) {
        usize::try_from(jh - JH_LO).ok()
    } else {
        None
    }
}

/// 1-based `itt` of a temperature label, checked against `1..=91`.
pub(super) fn itt_of(
    d: &Op4Stars,
    ilab: i32,
    what: &str,
) -> Result<usize, OpMonoError> {
    let itt = (ilab - d.ite1) / 2 + 1;
    usize::try_from(itt)
        .ok()
        .filter(|&t| (1..=d.jn1.len()).contains(&t))
        .ok_or_else(|| unset(&format!("{what}: itt = {itt} outside 1:91")))
}

/// 1-based `jnn` of a density label at `itt`, checked against `1..=25`.
pub(super) fn jnn_of(
    d: &Op4Stars,
    jne: i32,
    itt: usize,
    what: &str,
) -> Result<usize, OpMonoError> {
    let jnn = (jne - d.jn1[itt - 1]) / 2 + 1;
    usize::try_from(jnn)
        .ok()
        .filter(|&j| (1..=25).contains(&j))
        .ok_or_else(|| unset(&format!("{what}: jnn = {jnn} outside 1:25")))
}

/// `findne` (`kap/private/op_common.f:56-163`).
#[allow(clippy::too_many_arguments, dead_code)]
pub fn findne(
    d: &Op4Stars,
    ilab: &[i32; 4],
    fa: &[f32; IPE],
    nel: usize,
    nkz: &[usize; IPE],
    jhmin: i32,
    mut jhmax: i32,
    flrho: f32,
    flt: f32,
    xi: f32,
    flmu: f32,
) -> Result<Findne, OpMonoError> {
    // `efa(4, 7:118)`, a local: `None` where never set.
    let mut efa = [[None::<f32>; NJH]; 4];
    // `:81-92`.
    for i in 0..4 {
        let itt = itt_of(d, ilab[i], "findne")?;
        let (lo, hi) = (d.jn1[itt - 1], d.jn2[itt - 1]);
        let mut jne = lo;
        while jne <= hi {
            let jnn = jnn_of(d, jne, itt, "findne")?;
            let jh = jne / I3;
            let mut efa_temp = 0.0_f32;
            for n in 0..nel {
                efa_temp += d.epatom[idx3(nkz[n], itt, jnn)] * fa[n];
            }
            let s = jh_slot(jh).ok_or_else(|| {
                unset_findne(&format!("findne: efa(:, {jh}) outside 7:118"))
            })?;
            efa[i][s] = Some(efa_temp);
            jne += I3;
        }
    }
    let efa_at = |i: usize, jh: i32| -> Result<f32, OpMonoError> {
        jh_slot(jh).and_then(|s| efa[i][s]).ok_or_else(|| {
            unset_findne(&format!("findne: efa({}, {jh}) read unset", i + 1))
        })
    };
    // `:95-105`: a `do` loop's trip count is fixed on entry, so a lowered
    // `jhmax` takes effect from the next `i`.
    for i in 0..4 {
        let hi = jhmax;
        for jh in jhmin..=hi {
            if efa_at(i, jh)? <= 0.0 {
                jhmax = jhmax.min(jh - 1);
                break;
            }
        }
    }
    // `:108-112`.
    let mut flrh = [[None::<f32>; NJH]; 4];
    for jh in jhmin..=jhmax {
        for i in 0..4 {
            #[allow(clippy::cast_precision_loss)]
            let a = flmu + 0.25_f32 * I3 as f32 * jh as f32;
            #[allow(clippy::cast_possible_truncation)]
            let v = (f64::from(a) - log10(f64::from(efa_at(i, jh)?))) as f32;
            let s = jh_slot(jh).ok_or_else(|| {
                unset_findne(&format!("findne: flrh(:, {jh}) outside 7:118"))
            })?;
            flrh[i][s] = Some(v);
        }
    }
    let flrh_at = |i: usize, jh: i32| -> Result<f32, OpMonoError> {
        jh_slot(jh).and_then(|s| flrh[i][s]).ok_or_else(|| {
            unset_findne(&format!("findne: flrh({}, {jh}) read unset", i + 1))
        })
    };
    // `:115-120` (`op_common.o:0x1400-0x1432`, `maxps`/`minps` + `maxss`/`minss`):
    // gfortran vectorizes the 4-row scan and returns `-1000.0` / `1000.0` on NaN.
    let r = [
        flrh_at(0, jhmin)?,
        flrh_at(1, jhmin)?,
        flrh_at(2, jhmin)?,
        flrh_at(3, jhmin)?,
    ];
    let s = [
        flrh_at(0, jhmax)?,
        flrh_at(1, jhmax)?,
        flrh_at(2, jhmax)?,
        flrh_at(3, jhmax)?,
    ];
    let flrmin = f_max_mesa_f32(
        f_max_mesa_f32(f_max_mesa_f32(r[3], r[1]), f_max_mesa_f32(r[2], r[0])),
        -1000.0_f32,
    );
    let flrmax = f_min_mesa_f32(
        f_min_mesa_f32(f_min_mesa_f32(s[3], s[1]), f_min_mesa_f32(s[2], s[0])),
        1000.0_f32,
    );
    // `:123-128`.
    if flrho < flrmin || flrho > flrmax {
        emit(&format!(
            " findne failed because density is out of range for logT, \
             logRho{}{}",
            real4(flt),
            real4(flrho)
        ));
        emit(&format!(
            " Allowed range for logRho is{}  to {}",
            real4(flrmin),
            real4(flrmax)
        ));
        return Err(OpMonoError::Ierr(
            101,
            format!(
                "findne: logRho = {flrho} outside {flrmin} to {flrmax} at \
                 logT = {flt}"
            ),
        ));
    }
    // `:131-141`.
    let mut jm = None;
    for jh in jhmin..=jhmax {
        if flrh_at(1, jh)? > flrho {
            jm = Some(jh - 1);
            break;
        }
    }
    let Some(mut jm) = jm else {
        emit(" Interpolations in j for flne");
        emit(&format!(" Not found, i={}", int(5)));
        return Err(OpMonoError::Stop(format!(
            "findne: no flrh(2, jh) > flrho = {flrho} \
             (kap/private/op_common.f:137-139; #922)"
        )));
    };
    jm = jm.max(jhmin + 1);
    jm = jm.min(jhmax - 2);
    // `:143-152`.
    let mut flr = [[0.0_f32; 4]; 4];
    let mut flnei = [0.0_f32; 4];
    let mut uyi = [0.0_f32; 4];
    for i in 0..4 {
        let mut u = [0.0_f32; 4];
        for j in 0..4 {
            let jj = jm + i32::try_from(j).unwrap_or(0) - 1;
            u[j] = flrh_at(i, jj)?;
            flr[i][j] = u[j];
        }
        let Some((zeta, uz)) = solve(&u, flrho) else {
            return Err(OpMonoError::Ierr(
                10,
                String::from("findne: solve did not converge in 10 iterations"),
            ));
        };
        uyi[i] = uz;
        #[allow(clippy::cast_precision_loss)]
        let y = jm as f32 + 0.5_f32 * (zeta + 1.0_f32);
        #[allow(clippy::cast_precision_loss)]
        let f = 0.25_f32 * I3 as f32 * y;
        flnei[i] = f;
    }
    // `:155-158`.
    let flne = fint(&flnei, xi);
    let uy = fint(&uyi, xi);
    #[allow(clippy::cast_possible_truncation)]
    let epa = exp10(f64::from(flne + flmu - flrho)) as f32;
    Ok(Findne {
        flne,
        uy,
        epa,
        flr,
        jhmax,
    })
}

/// `yindex` (`kap/private/op_common.f:166-184`).
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
#[must_use]
pub fn yindex(jhmin: i32, jhmax: i32, flne: f32) -> ([i32; 4], f32) {
    let y = 4.0_f32 * flne / 2.0_f32;
    let mut j = y as i32;
    j = j.max(jhmin + 2);
    j = j.min(jhmax - 3);
    let mut jh = [0_i32; 4];
    for (k, h) in jh.iter_mut().enumerate() {
        *h = j + i32::try_from(k).unwrap_or(0) - 1;
    }
    let eta = 2.0_f32 * (y - j as f32) - 1.0_f32;
    (jh, eta)
}

/// `findux` (`kap/private/op_common.f:187-202`).
#[must_use]
pub fn findux(flr: &[[f32; 4]; 4], xi: f32, eta: f32) -> f32 {
    let mut uxj = [0.0_f32; 4];
    for j in 0..4 {
        let u = [flr[0][j], flr[1][j], flr[2][j], flr[3][j]];
        uxj[j] = fintp(&u, xi);
    }
    fint(&uxj, eta)
}

/// `rd` (`kap/private/op_ev.f90:84-143`) and `mix` (`:173-203`): the mixture
/// cross section `rs(1:ntot, i, j)` and the ion populations `rion(1:28, i,
/// j)`.
///
/// `ff(k, n, i, j)` is `yy2(k + kp2)` (`:130-132`), scaled by `fac(n)` in
/// double precision and rounded back when `fac(n) /= 1` (`:134-138`); `rs`
/// is the sequential `f32` sum `ff(n,1)*fa(1) + ff(n,2)*fa(2) + ...`. Only
/// the first `ntot` points are formed: upstream scales `ff` up to `nptot`
/// (`size(ff, dim=1)`, deferred `#921`),
/// but no later routine reads past `ntot`.
///
/// Returns `rion` as `[(i, j)][m]` with `(i, j)` at `i + 4 j` (0-based).
#[allow(clippy::too_many_arguments)]
pub fn rd_mix(
    d: &Op4Stars,
    nel: usize,
    nkz: &[usize; IPE],
    izz: &[i32; IPE],
    ilab: &[i32; 4],
    jh: &[i32; 4],
    ntot: usize,
    fa: &[f32; IPE],
    fac: &[f64],
    rs: &mut [f32],
) -> Result<Vec<[f32; 28]>, OpMonoError> {
    let mut rion = vec![[0.0_f32; 28]; 16];
    let mut off = vec![0_usize; nel];
    for i in 0..4 {
        let itt = itt_of(d, ilab[i], "rd")?;
        for j in 0..4 {
            let jnn = jnn_of(d, jh[j] * I3, itt, "rd")?;
            // `rr(28, ipe)` for this (i, j); `rr = 0` (:110).
            let mut rr = [[0.0_f32; IPE]; 28];
            for n in 0..nel {
                let at = idx3(nkz[n], itt, jnn);
                let izp = izz[n];
                let ne1 = d.ne1p[at];
                let ne2 = d.ne2p[at];
                // `fion(-1:28)` (:123); `rr(izp-1-ne, n)` (:125-127).
                let mut fion = [None::<f32>; 30];
                for ne in ne1..=ne2 {
                    let s = usize::try_from(ne + 1)
                        .ok()
                        .filter(|&s| s < 30)
                        .ok_or_else(|| {
                            unset(&format!("rd: fion({ne}) outside -1:28"))
                        })?;
                    fion[s] = Some(d.fionp[idx4(ne, nkz[n], itt, jnn)]);
                }
                for ne in ne1..=ne2.min(izp - 2) {
                    let m = izp - 1 - ne;
                    let mi = usize::try_from(m - 1)
                        .ok()
                        .filter(|&s| s < 28)
                        .ok_or_else(|| {
                            unset(&format!("rd: rr({m}, ...) outside 1:28"))
                        })?;
                    rr[mi][n] = fion[usize::try_from(ne + 1).unwrap_or(0)]
                        .ok_or_else(|| {
                            unset(&format!("rd: fion({ne}) read unset"))
                        })?;
                }
                let kp2 = usize::try_from(d.kp2[at])
                    .map_err(|_| unset(&format!("rd: kp2 = {}", d.kp2[at])))?;
                if kp2 + ntot > d.yy2.len() {
                    return Err(unset(&format!(
                        "rd: yy2({}) outside the array",
                        kp2 + ntot
                    )));
                }
                off[n] = kp2;
            }
            // `mix` (:182-191).
            let slot = i + 4 * j;
            let col = &mut rs[slot * ntot..(slot + 1) * ntot];
            for (k, r) in col.iter_mut().enumerate() {
                let mut rs_temp = ff(d, off[0], k, fac[0]) * fa[0];
                for n in 1..nel {
                    rs_temp += ff(d, off[n], k, fac[n]) * fa[n];
                }
                *r = rs_temp;
            }
            // `mix` (:192-199).
            for m in 0..28 {
                let mut t = rr[m][0] * fa[0];
                for n in 1..nel {
                    t += rr[m][n] * fa[n];
                }
                rion[slot][m] = t;
            }
        }
    }
    Ok(rion)
}

/// `ff(k+1, n, i, j)` of `rd` (`kap/private/op_ev.f90:130-138`): `yy2` at the
/// element's offset, times `fac(n)` in double precision when it is not 1.
#[inline]
#[allow(clippy::float_cmp)]
pub(super) fn ff(d: &Op4Stars, off: usize, k: usize, fac: f64) -> f32 {
    let v = d.yy2[off + k];
    if fac == 1.0 {
        v
    } else {
        #[allow(clippy::cast_possible_truncation)]
        let s = (fac * f64::from(v)) as f32;
        s
    }
}

/// `ft = real(exp10(ITE3*dble(ih)/40d0))` and
/// `fne = real(exp10(ITE3*dble(jh)/4d0))` (`op_common.f:245, 247, 294, 296`).
#[allow(clippy::cast_possible_truncation)]
pub(super) fn ft_fne(ih: i32, jh: i32) -> (f32, f32) {
    let ft = exp10(2.0_f64 * f64::from(ih) / 40.0_f64) as f32;
    let fne = exp10(2.0_f64 * f64::from(jh) / 4.0_f64) as f32;
    (ft, fne)
}

/// `scatt` (`kap/private/op_common.f:231-278`): Boercker's collective
/// correction to electron scattering, added to `rs`.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
pub fn scatt(
    ih: &[i32; 4],
    jh: &[i32; 4],
    rion: &[[f32; 28]],
    uf: &[f32],
    rs: &mut [f32],
    umesh: &[f32],
    semesh: &[f32],
    dscat: f32,
    ntot: usize,
    epa: f32,
) -> Result<(), OpMonoError> {
    let umin = umesh[0];
    let cscat = epa * 2.375_67e-8_f32;
    for i in 0..4 {
        for j in 0..4 {
            let (ft, fne) = ft_fne(ih[i], jh[j]);
            let slot = i + 4 * j;
            let p = &mut rs[slot * ntot..(slot + 1) * ntot];
            let mut fscat = brckr(ft, fne, &rion[slot], uf)?;
            for f in &mut fscat {
                *f = cscat * (*f - 1.0_f32);
            }
            // `:260-267`, n = 2..ntot-1.
            for n in 1..ntot.saturating_sub(1) {
                let u = umesh[n];
                let se = semesh[n];
                let m = ((u - umin) / dscat) as i32;
                let mi = usize::try_from(m)
                    .ok()
                    .filter(|&s| s < 100)
                    .ok_or_else(|| {
                        unset(&format!(
                            "scatt: fscat({m}:{}) outside 0:100",
                            m + 1
                        ))
                    })?;
                let ua = umin + dscat * m as f32;
                let ub = ua + dscat;
                p[n] += ((ub - u) * fscat[mi] + (u - ua) * fscat[mi + 1])
                    / (dscat * se);
            }
            let se = semesh[ntot - 1];
            p[ntot - 1] += fscat[100] / se;
            p[0] += fscat[1] / (1.0_f32 - 0.5_f32 * umin);
        }
    }
    Ok(())
}

/// `BRCKR` (`kap/private/op_load.f:517-582`) with `NION = 28`,
/// `NFREQ = 100`: `SF(0:100)`.
#[allow(
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
pub fn brckr(
    t: f32,
    fne: f32,
    rion: &[f32; 28],
    u: &[f32],
) -> Result<[f32; 101], OpMonoError> {
    let aune = 1.481_85e-25_f32 * fne;
    let aut = 3.166_68e-6_f32 * t;
    let c1 = -1.0650e-4_f32 * aut;
    let c2 = 1.4746e-8_f32 * (aut * aut);
    let c3 = -2.0084e-12_f32 * aut * aut * aut;
    let v = 7.8748_f32 * aune / (aut * aut.sqrt());
    // `call FDETA(V,ETA, ierr)` (:551); upstream goes on with an unset `ETA`
    // (deferred #923)
    // and `scatt` then returns the `ierr`, discarding the results.
    let eta = fdeta(v)?;
    let w = exp(f64::from(eta)) as f32;
    let r = fmh(w) / v;
    let mut a = 0.0_f32;
    let mut b = 0.0_f32;
    for (i, &ri) in rion.iter().enumerate() {
        let ii = i32::try_from(i + 1).unwrap_or(0);
        a += ii as f32 * ri;
        b += (ii * ii) as f32 * ri;
    }
    let x = r + b / a;
    let y = 0.353_553_f32 * w;
    let c = 1.1799e5_f32 * x * aune / (aut * aut * aut);
    let mut sf = [0.0_f32; 101];
    for (n, s) in sf.iter_mut().enumerate() {
        let un = u[n];
        let mut dd = c / (un * un);
        let f = if dd > 5.0_f32 {
            dd = -2.0_f32 / dd;
            2.666_667_f32
                * (1.0_f32 + dd * (0.7_f32 + dd * (0.55_f32 + 0.341_f32 * dd)))
        } else {
            let g = 2.0_f32 * dd * (1.0_f32 + dd);
            let l = log(f64::from(dd / (2.0_f32 + dd)));
            let inner = f64::from(g + dd * dd * dd) * l
                + f64::from(g)
                + f64::from(2.666_666_7_f32);
            (f64::from(dd) * inner) as f32
        };
        let delta = 0.375_f32 * r * f / x;
        *s = (1.0_f32 - r * delta - y * funs(w))
            * (1.0_f32 + un * (c1 + un * (c2 + un * c3)));
    }
    Ok(sf)
}

/// `FUNS` (`kap/private/op_load.f:584-600`).
#[must_use]
pub fn funs(a: f32) -> f32 {
    if a <= 0.001_f32 {
        1.0_f32
    } else if a <= 0.01_f32 {
        (1.0_f32 + a * (-1.0886_f32 + a * (1.060_66_f32 + a * 1.101_193_f32)))
            / (1.0_f32
                // `0.19245+A+0.125` as upstream; `A*0.125` is evidently
                // meant (deferred #919).
                + a * (0.353_55_f32 + a * (0.192_45_f32 + a + 0.125_f32)))
    } else {
        let s1 = 1.0_f32 + 0.812_30_f32 * a;
        let s2 = 1.0_f32 + 0.317_54_f32 * a;
        let s3 = 1.0_f32 + 0.043_07_f32 * a;
        (1.0_f32 / (s1 * s1)
            + 0.920_07_f32 / (s2 * s2)
            + 0.056_83_f32 / (s3 * s3))
            / (1.0_f32 / (1.0_f32 + 0.659_83_f32 * a)
                + 0.920_07_f32 / (1.0_f32 + 0.100_83_f32 * a)
                + 0.056_83_f32 / (1.0_f32 + 0.001_86_f32 * a))
    }
}

/// `FMH` (`kap/private/op_load.f:602-618`).
#[allow(clippy::cast_possible_truncation)]
#[must_use]
pub fn fmh(w: f32) -> f32 {
    if w <= 2.718_282_f32 {
        w * (1.0_f32
            + w * (-0.707_054_5_f32
                + w * (-0.339_486_2_f32 - w * 6.923_481e-4_f32))
                / (1.0_f32 + w * (1.295_854_6_f32 + w * 0.354_694_31_f32)))
    } else if w <= 54.598_15_f32 {
        let x = log(f64::from(w)) as f32;
        (0.665_230_9_f32 + x * (0.752_836_0_f32 + x * 0.649_431_9_f32))
            / (1.0_f32 + x * (0.897_500_7_f32 + x * 0.115_382_4_f32))
    } else {
        let x = log(f64::from(w)) as f32;
        let y = 1.0_f32 / (x * x);
        x.sqrt()
            * (1.128_379_2_f32
                + (y * (-0.459_791_1_f32
                    + y * (2.286_168_f32 - y * 183.6074_f32)))
                    / (1.0_f32 + y * (-10.867_628_f32 + y * 384.615_01_f32)))
    }
}

/// `D(2:12)` of `FDETA` (`kap/private/op_load.f:628-631`).
const FDETA_D: [f32; 11] = [
    3.535_533_9e-1,
    5.754_991_0e-2,
    5.763_960_4e-3,
    4.019_494_2e-4,
    2.098_189_9e-5,
    8.602_131_1e-7,
    2.864_714_9e-8,
    7.952_831_5e-10,
    1.877_442_2e-11,
    3.824_750_5e-13,
    6.842_762_4e-15,
];

/// `FDETA` (`kap/private/op_load.f:620-674`): the Fermi-Dirac `eta` for
/// `X = N_e/P_e`.
#[allow(clippy::cast_possible_truncation)]
pub fn fdeta(x: f32) -> Result<f32, OpMonoError> {
    let a = x * 0.886_226_93_f32;
    if x < 1.0_f32 {
        let v = x;
        let mut s = v;
        let mut u = v;
        for &dn in &FDETA_D {
            s *= v;
            let ss = s * dn;
            u += ss;
            if ss.abs() < 1.0e-6_f32 * u {
                return Ok(log(f64::from(u)) as f32);
            }
        }
        Err(OpMonoError::Ierr(
            11,
            String::from(
                "FDETA: series did not converge (op_load.f:642-650); BRCKR \
                 goes on with ETA unset (#923)",
            ),
        ))
    } else {
        let mut e = if a < 2.0_f32 {
            log(f64::from(x)) as f32
        } else {
            pow(1.5_f64 * f64::from(a), 2.0_f64 / 3.0_f64) as f32
        };
        for _ in 0..10 {
            let (f1, f2) = fdf1f2(e);
            let de = (a - f2) * 2.0_f32 / f1;
            e += de;
            if de.abs() < 1.0e-4_f32 * e.abs() {
                return Ok(e);
            }
        }
        Err(OpMonoError::Ierr(
            12,
            String::from(
                "FDETA: Newton did not converge (op_load.f:660-668); BRCKR \
                 goes on with ETA unset (#923)",
            ),
        ))
    }
}

/// `FDF1F2` (`kap/private/op_load.f:676-705`): `F(-1/2)` and `F(+1/2)`.
#[allow(clippy::cast_possible_truncation)]
#[must_use]
pub fn fdf1f2(eta: f32) -> (f32, f32) {
    if eta <= 1.0_f32 {
        let x = exp(f64::from(eta)) as f32;
        let f1 = x
            * (1.772_454_f32
                + x * (-1.253_221_5_f32
                    + x * (-0.601_723_59_f32 - x * 0.001_227_155_1_f32))
                    / (1.0_f32 + x * (1.295_854_6_f32 + x * 0.354_694_31_f32)));
        let f2 = x
            * (0.886_226_93_f32
                + x * (-0.313_291_80_f32
                    + x * (-0.142_756_95_f32 - x * 0.001_009_089_0_f32))
                    / (1.0_f32
                        + x * (0.998_828_53_f32 + x * 0.197_169_67_f32)));
        (f1, f2)
    } else if eta <= 4.0_f32 {
        let x = eta;
        let f1 = (1.179_09_f32 + x * (1.334_367_f32 + x * 1.151_088_f32))
            / (1.0_f32 + x * (0.897_500_7_f32 + x * 0.115_382_4_f32));
        let f2 = (0.694_327_4_f32 + x * (0.491_885_5_f32 + x * 0.214_556_f32))
            / (1.0_f32 + x * (-0.000_545_621_4_f32 + x * 0.003_648_789_f32));
        (f1, f2)
    } else {
        let x = eta.sqrt();
        let y = 1.0_f32 / (eta * eta);
        let f1 = x
            * (2.0_f32
                + y * (-0.814_958_47_f32
                    + y * (4.052_126_6_f32 - y * 325.435_65_f32))
                    / (1.0_f32 + y * (-10.867_628_f32 + y * 384.615_01_f32)));
        let f2 = eta
            * x
            * (0.666_666_667_f32
                + y * (0.822_713_535_f32
                    + y * (5.274_980_49_f32 + y * 290.433_403_f32))
                    / (1.0_f32 + y * (5.693_356_97_f32 + y * 322.149_800_f32)));
        (f1, f2)
    }
}

/// `screen1` (`kap/private/op_common.f:280-310`) → `screen2`
/// (`kap/private/op_load.f:708-764`): the Debye screening correction, added
/// to `rs`.
#[allow(clippy::too_many_arguments)]
pub fn screen1(
    d: &Op4Stars,
    ih: &[i32; 4],
    jh: &[i32; 4],
    rion: &[[f32; 28]],
    umesh: &[f32],
    ntot: usize,
    epa: f32,
    rs: &mut [f32],
) -> Result<(), OpMonoError> {
    for i in 0..4 {
        for j in 0..4 {
            let (ft, fne) = ft_fne(ih[i], jh[j]);
            let slot = i + 4 * j;
            screen2(
                d,
                ft,
                fne,
                &rion[slot],
                epa,
                ntot,
                umesh,
                &mut rs[slot * ntot..(slot + 1) * ntot],
            )?;
        }
    }
    Ok(())
}

/// `x`, `wt` and `twopi` of `screen2` (`kap/private/op_load.f:714-716`).
const SX: [f32; 3] = [0.415_775, 2.294_280, 6.289_945];
const SWT: [f32; 3] = [0.711_093, 0.278_518, 0.010_389_3];
const TWOPI: f32 = 6.283_185;

/// `screen2` (`kap/private/op_load.f:708-764`).
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::similar_names
)]
pub fn screen2(
    d: &Op4Stars,
    ft: f32,
    fne: f32,
    rion: &[f32; 28],
    epa: f32,
    ntot: usize,
    umesh: &[f32],
    p: &mut [f32],
) -> Result<(), OpMonoError> {
    let rydt = ft / 157_894.0_f32;
    let aune = 1.481_85e-25_f32 * fne;
    let mut b = 0.0_f32;
    for (i, &r) in rion.iter().enumerate() {
        let ii = i32::try_from(i + 1).unwrap_or(0);
        b += r * (ii * ii) as f32;
    }
    let alp2 = 5.8804e-19_f32 * fne * b / (epa * ft);
    if alp2 / ft < 5.0e-8_f32 {
        return Ok(());
    }
    let c = 1.7337_f32 * aune / rydt.sqrt();
    let itot = usize::try_from(d.itot)
        .ok()
        .filter(|&n| n <= NU)
        .ok_or_else(|| {
            unset(&format!("screen2: ITOT = {} outside 0:100", d.itot))
        })?;
    // `f(100)`, a local: `None` where never set.
    let mut f = [None::<f32>; NU];
    for i in 0..itot {
        let w = d.cu[i] * rydt;
        let mut fi = 0.0_f32;
        for (k, &rk) in rion.iter().enumerate() {
            if rk <= 0.01_f32 {
                continue;
            }
            let kk = i32::try_from(k + 1).unwrap_or(0);
            let crz = c * rk * (kk * kk) as f32;
            let mut ff = 0.0_f32;
            for jj in 0..3 {
                let e = SX[jj] * rydt;
                let fk = e.sqrt();
                let fkp = (e + w).sqrt();
                let s1 = fkp + fk;
                let s2 = fkp - fk;
                let x1 = 1.0_f32 + alp2 / (s1 * s1);
                let x2 = 1.0_f32 + alp2 / (s2 * s2);
                let tk = TWOPI * kk as f32;
                let a = f64::from(1.0_f32 / x2 - 1.0_f32 / x1)
                    + log(f64::from(x1 / x2));
                let bq =
                    f64::from(fkp) * (1.0_f64 - exp(f64::from(-(tk / fkp))));
                let cq = f64::from(fk) * (1.0_f64 - exp(f64::from(-(tk / fk))));
                let q = (a * bq / cq) as f32;
                ff += SWT[jj] * q;
            }
            fi += crz * ff;
        }
        f[i] = Some(fi);
    }
    let f_at = |i: i32| -> Result<f32, OpMonoError> {
        usize::try_from(i - 1)
            .ok()
            .and_then(|s| f.get(s).copied().flatten())
            .ok_or_else(|| unset(&format!("screen2: f({i}) read unset")))
    };
    let nn = usize::try_from(d.cnn)
        .ok()
        .filter(|&n| n <= ntot)
        .ok_or_else(|| {
            unset(&format!("screen2: NN = {} outside 0:{ntot}", d.cnn))
        })?;
    // `p(1)=f(1)` replaces the cross section where every other point adds
    // the correction (:754; deferred #920).
    p[0] = f_at(1)?;
    for n in 1..nn {
        let w = umesh[n] * rydt;
        let inn = d.cin[n];
        p[n] += (d.aa[n] * f_at(inn - 1)? + d.bb[n] * f_at(inn)?) / (w * w * w);
    }
    for n in nn..ntot {
        let w = umesh[n] * rydt;
        p[n] += f_at(d.cin[n])? / (w * w * w);
    }
    Ok(())
}

/// `log10_bohr_radius_sqr = -16.55280d0` as a default `REAL` parameter
/// (`kap/private/op_ev.f90:153`).
#[allow(clippy::cast_possible_truncation)]
const LOG10_BOHR_RADIUS_SQR: f32 = -16.552_80_f64 as f32;

/// `ross` (`kap/private/op_ev.f90:145-171`): `rossl(i, j)`, the log10
/// Rosseland mean in cgs, as `[i][j]`.
#[allow(clippy::cast_possible_truncation)]
#[must_use]
pub fn ross(flmu: f32, dv: f32, ntot: usize, rs: &[f32]) -> [[f32; 4]; 4] {
    let mut rossl = [[0.0_f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let slot = i + 4 * j;
            let mut drs = 0.0_f64;
            for &r in &rs[slot * ntot..(slot + 1) * ntot] {
                let dd = 1.0_f64 / f64::from(r);
                drs += dd;
            }
            let oross = 1.0_f64 / (drs * f64::from(dv));
            rossl[i][j] = (log10(oross) + f64::from(LOG10_BOHR_RADIUS_SQR)
                - f64::from(flmu)) as f32;
        }
    }
    rossl
}

/// `interp` (`kap/private/op_ev.f90:205-227`): `(g, gx, gy)`.
#[allow(clippy::cast_possible_truncation)]
#[must_use]
pub fn interp(
    rossl: &[[f32; 4]; 4],
    xi: f32,
    eta: f32,
    ux: f32,
    uy: f32,
) -> (f32, f32, f32) {
    let mut v = [0.0_f32; 4];
    let mut vyi = [0.0_f32; 4];
    for i in 0..4 {
        let u = rossl[i];
        v[i] = fint(&u, eta);
        vyi[i] = fintp(&u, eta);
    }
    let g = fint(&v, xi);
    let gy = fint(&vyi, xi);
    let gx = fintp(&v, xi);
    let gy = gy / uy;
    let gx = ((80.0_f64 / f64::from(2.0_f32)) * f64::from(gx - gy * ux)) as f32;
    (g, gx, gy)
}

#[cfg(test)]
#[path = "../unit_tests/inline/op_mono_hu.rs"]
mod tests;
