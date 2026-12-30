// SPDX-License-Identifier: GPL-3.0-or-later
//! Pre-main-sequence start model builder (`build_pre_ms_model`, `pre_ms_f`,
//! `build1_pre_ms_model`, `eval_gradT` in `star/private/pre_ms_model.f90` and
//! `model_builder` in `star/private/init.f90:934-1007`).
//!
//! Builds ONLY the initial pre-relax hydrostatic polytrope-contraction model
//! and returns [`LoadedModel`]; no relax loop is implemented here.
//! Zero `spyres-star` dependency and zero process-wide mutable state.

use spyres_autodiff::DualOrder1;
use spyres_chem::{
    chem_xsol, get_composition_info, lodders03_element_atom_percent,
    solar_element_zfrac, NuclideCatalog, SolarScale, NUM_CHEM_ELEMENTS,
};
use spyres_const::{
    MixingType, AVO, CLIGHT, CRAD, FOUR_THIRDS_PI, KERG, LN10, L_SUN, M_SUN,
    PI, PI4, R_SUN, SECYER, STANDARD_CGRAV,
};
use spyres_eos::{
    eos_dt_get, EosConfig, EosEvalOutput, I_CHI_RHO, I_CHI_T, I_CP, I_ETA,
    I_GRAD_AD, I_LN_FREE_E, I_LN_PGAS, I_LN_S,
};
use spyres_kap::{get_kap_results, KapConfig};
use spyres_math::{exp, exp10, log, log10, pow, pow2, pow3, pow4};
use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_eos::FastEos;
use spyres_num::{look_for_brackets, safe_root_with_brackets, NumError};
use spyres_turb::{
    set_mlt, set_semiconvection, MltInputs, MltOption, MltParams,
    SemiconvectionInputs, SemiconvectionOption, SemiconvectionParams,
};

use crate::error::ToyError as StarError;
use crate::init_mod::{
    apply_overrides, apply_remove_initial_center, LoadedModel, ModHeader,
    StartOverrides,
};
use crate::init_zams::resolve_initial_y;
use crate::species::Species;

const ONE_THIRD: f64 = 1.0 / 3.0;
const TWO_THIRDS: f64 = 2.0 / 3.0;
const ARG_NOT_PROVIDED: f64 = -9.0e99;
const MAX_ITER_FOR_SOLVE: usize = 100;
const IMAX: usize = 100;
/// `min_mass_to_create` (Msun, `pre_ms_model.f90:61`).
pub const MIN_MASS_MSUN: f64 = 0.03;
/// `max_mass_to_create` (Msun, `pre_ms_model.f90:61`).
pub const MAX_MASS_MSUN: f64 = 90.0;
const LOGRHO_TOL: f64 = 1.0e-6;
const LOGPGAS_TOL: f64 = 1.0e-6;
const DELTA_LOGPGAS: f64 = 0.004;
const Q_AT_NZ: f64 = 1.0e-5;

type Ad1 = DualOrder1<1>;

/// Inputs for [`build_pre_ms_model`] matching MESA `star_job` and `controls`
/// defaults (`star/defaults/star_job.defaults:396-453`,
/// `star/defaults/controls.defaults`).
///
/// `pre_ms_relax_num_steps` and `pre_ms_relax_to_start_radiative_core` are
/// carried as metadata only; this builder performs no relax steps.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct PreMsSpec {
    /// Initial stellar mass (`Msun`). Must be `>= 0.03`; clamped to `[0.03, 90]`.
    pub initial_mass: f64,
    /// Initial metallicity `initial_z`.
    pub initial_z: f64,
    /// Initial helium mass fraction `initial_y` (`< 0` resolves to
    /// `clamp(0.24 + 2 * initial_z, 0, 1)`).
    pub initial_y: f64,
    /// Initial `he3` mass fraction (`< 0` splits `initial_y` by solar ratio).
    pub initial_he3: f64,
    /// Central temperature `pre_ms_T_c` (`K`; `<= 0` -> `9e5`, `>= 1e6` refused).
    pub pre_ms_t_c: f64,
    /// Initial central density guess `pre_ms_guess_rho_c` (`g cm^-3`; `<= 0`
    /// uses the Ushomirsky `n = 3/2` polytrope estimate).
    pub pre_ms_guess_rho_c: f64,
    /// Pressure step `pre_ms_d_log10_P` (`0` -> `0.004`).
    pub pre_ms_d_log10_p: f64,
    /// Surface temperature limit `pre_ms_logT_surf_limit` (`<= 0` -> `3.7`).
    pub pre_ms_log_t_surf_limit: f64,
    /// Surface pressure limit `pre_ms_logP_surf_limit` (`<= 0` -> `3.5`).
    pub pre_ms_log_p_surf_limit: f64,
    /// Metadata only (no relax loop): `pre_ms_relax_num_steps`.
    pub pre_ms_relax_num_steps: i64,
    /// Metadata only (no relax loop): `pre_ms_relax_to_start_radiative_core`.
    pub pre_ms_relax_to_start_radiative_core: bool,
    /// Solar metal mixture index `pre_ms_initial_zfracs` (`3` = GS98).
    pub pre_ms_initial_zfracs: i32,
    /// `pre_ms_dump_missing_heaviest` (`dump_missing_metals_into_heaviest`).
    pub pre_ms_dump_missing_heaviest: bool,
    /// Network name recorded in `ModHeader` (e.g. `"basic.net"`).
    pub net_name: String,
    /// Mixing-length parameter `mixing_length_alpha` (`2.0` default).
    pub mixing_length_alpha: f64,
    /// MLT option (`MltOption::Tdc` default).
    pub mlt_option: MltOption,
    /// Henyey MLT `nu` parameter (`8.0` default).
    pub henyey_mlt_nu_param: f64,
    /// Henyey MLT `y` parameter (`0.33333333` default).
    pub henyey_mlt_y_param: f64,
    /// Ledoux criterion flag (`false` default).
    pub use_ledoux_criterion: bool,
    /// Semiconvection option (`Langer85GradTIsGradr` default).
    pub semiconvection_option: SemiconvectionOption,
    /// Semiconvection efficiency `alpha_semiconvection` (`0.0` default).
    pub alpha_semiconvection: f64,
    /// Electron-scattering opacity shortcut (`false` default).
    pub use_simple_es_for_kap: bool,
    /// Alternate scale height limit (`true` default).
    pub alt_scale_height_flag: bool,
    /// Threshold below which small diffusion coefficients turn radiative.
    pub remove_small_d_limit: f64,
    /// Renormalize `dq` inside `set_qs` instead of before it.
    pub do_normalize_dqs_as_part_of_set_qs: bool,
    /// Forced non-turbulent innermost cell count (`0.0` default).
    pub tdc_num_innermost_cells_forced_nonturbulent: f64,
    /// Forced non-turbulent outermost cell count (`0.0` default).
    pub tdc_num_outermost_cells_forced_nonturbulent: f64,
    /// EOS configuration (`EosConfig::default()`).
    pub eos_cfg: EosConfig,
    /// Opacity configuration (caller should set `zbase` to match `Zbase`).
    pub kap_cfg: KapConfig,
    /// Optional `&star_job` scalar overrides applied after building the model.
    pub overrides: StartOverrides,
}

impl PreMsSpec {
    /// Returns a spec with MESA defaults for `initial_mass` (`Msun`),
    /// `initial_z`, and `kap_cfg.zbase = initial_z`.
    #[must_use]
    pub fn new(initial_mass: f64, initial_z: f64) -> Self {
        Self {
            initial_mass,
            initial_z,
            initial_y: -1.0,
            initial_he3: -1.0,
            pre_ms_t_c: 3.0e5,
            pre_ms_guess_rho_c: 0.0,
            pre_ms_d_log10_p: 0.0,
            pre_ms_log_t_surf_limit: 3.7,
            pre_ms_log_p_surf_limit: 3.5,
            pre_ms_relax_num_steps: 300,
            pre_ms_relax_to_start_radiative_core: true,
            pre_ms_initial_zfracs: 3,
            pre_ms_dump_missing_heaviest: true,
            net_name: String::from("basic.net"),
            mixing_length_alpha: 2.0,
            mlt_option: MltOption::Tdc,
            henyey_mlt_nu_param: 8.0,
            henyey_mlt_y_param: 0.3333_3333,
            use_ledoux_criterion: false,
            semiconvection_option: SemiconvectionOption::Langer85GradTIsGradr,
            alpha_semiconvection: 0.0,
            use_simple_es_for_kap: false,
            alt_scale_height_flag: true,
            remove_small_d_limit: 1.0e-6,
            do_normalize_dqs_as_part_of_set_qs: false,
            tdc_num_innermost_cells_forced_nonturbulent: 0.0,
            tdc_num_outermost_cells_forced_nonturbulent: 0.0,
            eos_cfg: EosConfig::default(),
            kap_cfg: KapConfig {
                zbase: initial_z,
                ..KapConfig::default()
            },
            overrides: StartOverrides::default(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct EosUnpacked {
    chi_rho: f64,
    chi_t: f64,
    cp: f64,
    grada: f64,
    lnfree_e: f64,
    d_lnfree_e_dlnrho: f64,
    d_lnfree_e_dlnt: f64,
    eta: f64,
    d_eta_dlnrho: f64,
    d_eta_dlnt: f64,
}

impl EosUnpacked {
    fn from_eos(out: &EosEvalOutput) -> Self {
        Self {
            chi_rho: out.res[I_CHI_RHO],
            chi_t: out.res[I_CHI_T],
            cp: out.res[I_CP],
            grada: out.res[I_GRAD_AD],
            lnfree_e: out.res[I_LN_FREE_E],
            d_lnfree_e_dlnrho: out.d_dlnd[I_LN_FREE_E],
            d_lnfree_e_dlnt: out.d_dln_t[I_LN_FREE_E],
            eta: out.res[I_ETA],
            d_eta_dlnrho: out.d_dlnd[I_ETA],
            d_eta_dlnt: out.d_dln_t[I_ETA],
        }
    }
}

struct PreMsCtx<'a> {
    eos: &'a FastEos,
    spec: &'a PreMsSpec,
    chem_id: &'a [usize],
    xa: &'a [f64],
    x: f64,
    z: f64,
    abar: f64,
    zbar: f64,
    xc: f64,
    xn: f64,
    xo: f64,
    xne: f64,
}

struct GradTPoint {
    rho: f64,
    m: f64,
    r: f64,
    t: f64,
    ln_t: f64,
    l: f64,
    p: f64,
    chi_rho: f64,
    chi_t: f64,
    cp: f64,
    grada: f64,
}

struct PreMsBuild {
    nz: usize,
    lnd: Vec<f64>,
    ln_t: Vec<f64>,
    ln_r: Vec<f64>,
    lum: Vec<f64>,
    dq: Vec<f64>,
    mstar1: f64,
}

fn f_max(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

fn f_min(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

fn rad_pressure(t: f64) -> f64 {
    CRAD * t * t * t * t / 3.0
}

fn midq_index(dq: &[f64]) -> usize {
    let mut best = 0;
    for k in 1..dq.len() {
        if dq[k] > dq[best] {
            best = k;
        }
    }
    best
}

/// MESA's `normalize_dqs` (`star/private/star_utils.f90:669-709`):
/// rescales `dq` to sum to 1, summing from the surface and from the centre
/// to the largest cell.
///
/// # Errors
/// When a `dq` is not positive.
pub fn normalize_dqs(dq: &mut [f64]) -> Result<(), StarError> {
    let nz = dq.len();
    if nz == 0 {
        return Ok(());
    }
    if let Some((k, &v)) = dq.iter().enumerate().find(|(_, &v)| v <= 0.0) {
        return Err(StarError::Model(format!(
            "normalize_dqs: bad dq({}) = {v:e}",
            k + 1
        )));
    }
    let midq = midq_index(dq);
    let s1: f64 = dq[..=midq].iter().sum();
    let s2: f64 = dq[midq + 1..nz].iter().rev().sum();
    let sum = s1 + s2;
    for v in dq.iter_mut() {
        *v /= sum;
    }
    Ok(())
}

/// MESA's `set_qs` (`star/private/star_utils.f90:712-752`) without the
/// optional normalisation: `q` from the surface by `dq`, or from both
/// ends to the largest cell when that leaves `[0, 1]`.
pub fn set_qs(q: &mut [f64], dq: &[f64]) {
    let nz = dq.len();
    if nz == 0 {
        return;
    }
    q[0] = 1.0;
    let mut okay = true;
    for k in 1..nz {
        q[k] = q[k - 1] - dq[k - 1];
        if q[k] < 0.0 || q[k] > 1.0 {
            okay = false;
            break;
        }
    }
    if okay {
        return;
    }
    let midq = midq_index(dq);
    let mut s1 = 0.0;
    for k in 0..=midq {
        q[k] = 1.0 - s1;
        s1 += dq[k];
    }
    let mut s2 = 0.0;
    for k in (midq + 1..nz).rev() {
        s2 += dq[k];
        q[k] = s2;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn standard_metals_xa(
    chem_id: &[usize],
    catalog: &NuclideCatalog,
    h1_in: f64,
    h2: f64,
    he3: f64,
    he4_in: f64,
    which_zfracs: i32,
    dump_missing: bool,
) -> Result<Vec<f64>, StarError> {
    standard_metals_xa_with(
        chem_id,
        catalog,
        [h1_in, h2, he3, he4_in],
        which_zfracs,
        None,
        dump_missing,
    )
}

/// MESA's `get_xa_for_standard_metals`
/// (`star/private/adjust_xyz.f90:1001-1092`) for frozen chemical ids
/// `chem_id`, mass fractions `[h1, h2, he3, he4]`, `which_zfracs` (a solar
/// scale by MESA's id, `0` for the custom fractions `custom` by element
/// `Z - 1`, which must then be given, anything else for no metals) and
/// `dump_missing` (`dump_missing_into_heaviest`).
///
/// # Errors
/// When the fractions are invalid, the custom fractions are missing, do
/// not add to 1 within `1e-6` or one is negative, or `h1` is not in the
/// network.
#[allow(clippy::too_many_lines)]
pub(crate) fn standard_metals_xa_with(
    chem_id: &[usize],
    catalog: &NuclideCatalog,
    [h1_in, h2, he3, he4_in]: [f64; 4],
    which_zfracs: i32,
    custom: Option<&[f64; NUM_CHEM_ELEMENTS]>,
    dump_missing: bool,
) -> Result<Vec<f64>, StarError> {
    let (mut h1, mut he4) = (h1_in, he4_in);
    let zfrac = match which_zfracs {
        1..=10 => {
            let scale_id = usize::try_from(which_zfracs)
                .map_err(|e| StarError::Model(e.to_string()))?;
            let scale = SolarScale::from_id(scale_id)
                .map_err(|e| StarError::Model(e.to_string()))?;
            solar_element_zfrac(scale, catalog)
        }
        0 => {
            let Some(z) = custom else {
                return Err(StarError::Model(String::from(
                    "init_prems: custom pre_ms_initial_zfracs = 0 is not \
                     implemented",
                )));
            };
            // `Custom_zfracs` (`adjust_xyz.f90:1029-1068`).
            let sum: f64 = z.iter().sum();
            if (sum - 1.0).abs() > 1e-6 {
                return Err(StarError::Model(format!(
                    "bad sum(zfrac) for specified z fractions: {sum}"
                )));
            }
            if let Some((i, v)) = z.iter().enumerate().find(|(_, &v)| v < 0.0) {
                return Err(StarError::Model(format!(
                    "zfrac({}) = {v} is negative",
                    i + 1
                )));
            }
            let sum: f64 = z.iter().sum();
            z.map(|v| v / sum)
        }
        other => {
            if (1.0 - (h1 + h2 + he3 + he4)).abs() < 1.0e-8 {
                if h1 > he4 {
                    h1 = f_max(f_min(1.0 - (h2 + he3 + he4), 1.0), 0.0);
                } else {
                    he4 = f_max(f_min(1.0 - (h1 + h2 + he3), 1.0), 0.0);
                }
                [0.0_f64; NUM_CHEM_ELEMENTS]
            } else {
                return Err(StarError::Model(format!(
                    "init_prems: invalid pre_ms_initial_zfracs={other} with \
                     non-zero metals"
                )));
            }
        }
    };
    let z_init = f_max(f_min(1.0 - (h1 + h2 + he3 + he4), 1.0), 0.0);
    if (1.0 - (h1 + h2 + he3 + he4 + z_init)).abs() > 1.0e-15 {
        return Err(StarError::Model(String::from(
            "init_prems: H1+H2+He3+He4+Z does not sum to 1",
        )));
    }
    let ns = chem_id.len();
    let mut xa = vec![0.0_f64; ns];
    let idx_of = |name: &str| {
        chem_id.iter().position(|&cid| {
            catalog.get_by_id(cid).is_some_and(|iso| iso.name == name)
        })
    };
    let idx_h1 = idx_of("h1");
    let idx_h2 = idx_of("h2");
    if let Some(i2) = idx_h2 {
        xa[i2] = h2;
        let i1 = idx_h1.ok_or_else(|| {
            StarError::Model(String::from("init_prems: h2 in net without h1"))
        })?;
        xa[i1] = h1;
    } else if let Some(i1) = idx_h1 {
        xa[i1] = h1 + h2;
    } else {
        return Err(StarError::Model(String::from(
            "init_prems: require h1 to be in net",
        )));
    }
    if let Some(i3) = idx_of("he3") {
        xa[i3] = he3;
    }
    if let Some(i4) = idx_of("he4") {
        xa[i4] = he4;
    }
    let ztotal = 1.0 - (h1 + h2 + he3 + he4);
    let mut z_num = Vec::with_capacity(ns);
    let mut weights = Vec::with_capacity(ns);
    let mut names = Vec::with_capacity(ns);
    for &cid in chem_id {
        let iso = catalog.get_by_id(cid).ok_or_else(|| {
            StarError::Model(format!("init_prems: unknown chem_id {cid}"))
        })?;
        z_num.push(iso.z);
        weights.push(iso.w);
        names.push(&iso.name);
    }
    let jskip = dump_missing.then(|| {
        weights.iter().enumerate().fold(0, |best, (j, &w)| {
            if w > weights[best] {
                j
            } else {
                best
            }
        })
    });
    let mut new_xa = vec![0.0_f64; ns];
    for j in 0..ns {
        if jskip == Some(j) || z_num[j] <= 2 {
            continue;
        }
        let frac =
            1.0e-2 * lodders03_element_atom_percent(names[j]) * weights[j];
        if frac == 0.0 {
            continue;
        }
        let frac_sum: f64 = (0..ns)
            .filter(|&i| z_num[i] == z_num[j])
            .map(|i| {
                1.0e-2 * lodders03_element_atom_percent(names[i]) * weights[i]
            })
            .sum();
        new_xa[j] = ztotal * zfrac[z_num[j] - 1] * (frac / frac_sum);
    }
    if let Some(js) = jskip {
        let sum_new: f64 = new_xa.iter().sum();
        new_xa[js] = f_max(ztotal - sum_new, 0.0);
        for j in 0..ns {
            if j == js || z_num[j] > 2 {
                xa[j] = new_xa[j];
            }
        }
    } else {
        let zsum: f64 = new_xa.iter().sum();
        if zsum > 0.0 {
            for j in 0..ns {
                if z_num[j] > 2 {
                    xa[j] = new_xa[j] * ztotal / zsum;
                }
            }
        }
    }
    let sum_xa: f64 = xa.iter().sum();
    for v in &mut xa {
        *v /= sum_xa;
        if *v < 0.0 || !v.is_finite() {
            return Err(StarError::Model(format!(
                "init_prems: invalid abundance {v}"
            )));
        }
    }
    Ok(xa)
}

/// Evaluates EOS at `(rho, log_rho, t, log_t)` using exact-order tiled
/// `FreeEOS` / `OPAL/SCVH` stores first, falling back lazily to
/// [`FastEos::ht`] + frozen [`eos_dt_get`] only if a point leaves those tables.
/// Returns `Err((true, e))` for fatal/store errors and `Err((false, e))` for
/// recoverable EOS evaluation failures.
fn eval_prems_eos(
    ctx: &PreMsCtx<'_>,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
) -> Result<EosEvalOutput, (bool, StarError)> {
    match ctx.eos.eval_dt_exact(log_rho, log_t, ctx.x, ctx.z) {
        Ok(Some(z)) => {
            return Ok(EosEvalOutput {
                res: z.res,
                d_dlnd: z.d_dlnd,
                d_dln_t: z.d_dln_t,
                d_dxa: Vec::new(),
            });
        }
        Ok(None) => {}
        Err(e) => return Err((true, StarError::Model(e))),
    }
    let ht = FastEos::ht()
        .map_err(|e| (true, StarError::Model(format!("FastEos::ht: {e}"))))?;
    eos_dt_get(ht, rho, t, ctx.chem_id, ctx.xa, &ctx.spec.eos_cfg).map_err(
        |e| {
            let fatal = matches!(e, spyres_eos::EosError::Fatal { .. });
            (fatal, StarError::Model(format!("pre-MS get_eos: {e}")))
        },
    )
}

/// Exact port of `look_for_brackets` (`spyres-eos/src/inverse.rs:93-155`).
fn prems_look_for_brackets<F>(
    x_guess: f64,
    dx: f64,
    imax: usize,
    mut eval_f: F,
) -> Result<(f64, f64, f64, f64), StarError>
where
    F: FnMut(f64) -> Result<(f64, f64), (bool, StarError)>,
{
    let mut x1 = x_guess;
    let mut x3 = x_guess;
    let mut y1 = 0.0;
    let mut y3 = 0.0;
    for i in 1..=imax {
        if i >= 31 {
            return Err(StarError::Model(String::from(
                "solve_eos_given_PgasT: look_for_brackets reached i = 31",
            )));
        }
        let jump = f64::from(1_u32 << i) * dx;
        let (move_x1, move_x3) = if i == 1 {
            x1 -= jump;
            x3 += jump;
            (true, true)
        } else if y1 > 0.0 {
            if y1 < y3 {
                x1 -= jump;
                (true, false)
            } else {
                x3 += jump;
                (false, true)
            }
        } else if y1 > y3 {
            x1 -= jump;
            (true, false)
        } else {
            x3 += jump;
            (false, true)
        };
        if move_x1 {
            y1 = eval_f(x1).map_err(|(_, e)| e)?.0;
        }
        if move_x3 {
            y3 = eval_f(x3).map_err(|(_, e)| e)?.0;
        }
        if y1 * y3 <= 0.0 {
            return Ok((x1, x3, y1, y3));
        }
    }
    Err(StarError::Model(format!(
        "solve_eos_given_PgasT: failed to bracket root within {imax} steps"
    )))
}

/// Exact port of `brent_safe_zero` (`spyres-eos/src/inverse.rs:160-258`,
/// reproducing `mod_brent.f90:653`).
#[allow(clippy::too_many_arguments)]
fn prems_brent_safe_zero<F>(
    a: f64,
    b: f64,
    machep: f64,
    t: f64,
    epsy: f64,
    fa_in: f64,
    fb_in: f64,
    mut eval_f: F,
) -> Result<f64, StarError>
where
    F: FnMut(f64) -> Result<(f64, f64), (bool, StarError)>,
{
    let mut sa = a;
    let mut sb = b;
    let mut fa = fa_in;
    let mut fb = fb_in;
    let mut c = sa;
    let mut fc = fa;
    let mut e = sb - sa;
    let mut d = e;
    loop {
        if fc.abs() < fb.abs() {
            sa = sb;
            sb = c;
            c = sa;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol = 2.0 * machep * sb.abs() + t;
        let m = 0.5 * (c - sb);
        if m.abs() <= tol || fb == 0.0 {
            break;
        }
        if e.abs() < tol || fa.abs() <= fb.abs() {
            e = m;
            d = e;
        } else {
            let s = fb / fa;
            let (mut p, mut q) = if sa == c {
                (2.0 * m * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * m * a * (q0 - r) - (sb - sa) * (r - 1.0)),
                    (q0 - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            } else {
                p = -p;
            }
            let s_prev = e;
            e = d;
            if 2.0 * p < 3.0 * m * q - (tol * q).abs()
                && p < (0.5 * s_prev * q).abs()
            {
                d = p / q;
            } else {
                e = m;
                d = e;
            }
        }
        sa = sb;
        fa = fb;
        if d.abs() > tol {
            sb += d;
        } else if m > 0.0 {
            sb += tol;
        } else {
            sb -= tol;
        }
        fb = eval_f(sb).map_err(|(_, e)| e)?.0;
        if fb.abs() < epsy {
            break;
        }
        if (fb > 0.0 && fc > 0.0) || (fb <= 0.0 && fc <= 0.0) {
            c = sa;
            fc = fa;
            e = sb - sa;
            d = e;
        }
    }
    Ok(sb)
}

/// Solves for `(log10 rho, EosEvalOutput)` at fixed `(log10 T, log10 Pgas)`,
/// mirroring `do_safe_get_rho_t` (`spyres-eos/src/inverse.rs:265-434`) to
/// 0 ULP while serving `FreeEOS` / `OPAL/SCVH` from tiled `SliceStore` files.
fn solve_eos_pgas_t(
    ctx: &PreMsCtx<'_>,
    log_t: f64,
    log_pgas: f64,
) -> Result<(f64, EosEvalOutput), StarError> {
    let p = exp10(log_pgas);
    let t = exp10(log_t);
    let guess = if p <= 0.0 || t <= 0.0 {
        ARG_NOT_PROVIDED
    } else {
        log10((p / t) * ctx.abar / (AVO * KERG))
    };
    let target = log_pgas * LN10;
    let xacc = LOGRHO_TOL;
    let yacc = LOGPGAS_TOL * LN10;
    let ntry = MAX_ITER_FOR_SOLVE;
    let mut last_out: Option<EosEvalOutput> = None;
    let mut eval_f = |x: f64| -> Result<(f64, f64), (bool, StarError)> {
        if x > 50.0 {
            return Err((
                false,
                StarError::Model(format!("solve_eos_given_PgasT: x={x} > 50")),
            ));
        }
        let out = eval_prems_eos(ctx, exp10(x), x, t, log_t)?;
        if !out.res[I_LN_S].is_finite() {
            return Err((
                false,
                StarError::Model(String::from(
                    "solve_eos_given_PgasT: bad lnS",
                )),
            ));
        }
        let f = out.res[I_LN_PGAS] - target;
        let dfdx = out.d_dlnd[I_LN_PGAS] * LN10;
        last_out = Some(out);
        Ok((f, dfdx))
    };

    let newt_imax = ntry.min(6);
    let mut x = guess;
    let mut absy_prev = 0.0;
    let mut x1 = 0.0;
    let mut have_x1 = false;
    let mut x3 = 0.0;
    let mut have_x3 = false;
    for i in 1..=newt_imax {
        let (y, dydx) = match eval_f(x) {
            Ok(v) => v,
            Err((true, e)) => return Err(e),
            Err((false, _)) => break,
        };
        let absy = y.abs();
        if absy < spyres_autodiff::f_max_mesa(dydx.abs() * xacc, yacc) {
            return Ok((x, last_out.expect("evaluated at least once")));
        }
        if dydx == 0.0 || (i > 1 && absy > absy_prev) {
            break;
        }
        absy_prev = absy;
        if y < 0.0 {
            x1 = x;
            have_x1 = true;
        } else {
            x3 = x;
            have_x3 = true;
        }
        x -= y / dydx;
    }
    let (y1, y3) = if have_x1 && have_x3 {
        (
            eval_f(x1).map_err(|(_, e)| e)?.0,
            eval_f(x3).map_err(|(_, e)| e)?.0,
        )
    } else {
        let (bx1, bx3, by1, by3) =
            prems_look_for_brackets(guess, 0.1, ntry, &mut eval_f)?;
        x1 = bx1;
        x3 = bx3;
        (by1, by3)
    };
    let root = prems_brent_safe_zero(
        x1,
        x3,
        1.0e-14,
        xacc,
        yacc,
        y1,
        y3,
        &mut eval_f,
    )?;
    Ok((root, last_out.expect("evaluated at least once")))
}

#[allow(clippy::too_many_lines)]
fn eval_grad_t(
    ctx: &PreMsCtx<'_>,
    pt: &GradTPoint,
    e: &EosUnpacked,
    s_nz: usize,
) -> Result<f64, StarError> {
    let s = ctx.spec;
    let opacity = if s.use_simple_es_for_kap {
        0.2 * (1.0 + ctx.x)
    } else {
        get_kap_results(
            &s.kap_cfg,
            ctx.zbar,
            ctx.x,
            ctx.z,
            ctx.xc,
            ctx.xn,
            ctx.xo,
            ctx.xne,
            log10(pt.rho),
            pt.ln_t / LN10,
            e.lnfree_e,
            e.d_lnfree_e_dlnrho,
            e.d_lnfree_e_dlnt,
            e.eta,
            e.d_eta_dlnrho,
            e.d_eta_dlnt,
        )
        .map_err(|err| StarError::Model(format!("kap_get: {err}")))?
        .kap
    };
    let grav = STANDARD_CGRAV * pt.m / pow2(pt.r);
    let mut scale_height = pt.p / (grav * pt.rho);
    if s.alt_scale_height_flag {
        let sh2 = (pt.p / STANDARD_CGRAV).sqrt() / pt.rho;
        if sh2 < scale_height {
            scale_height = sh2;
        }
    }
    let gradr = pt.p * opacity * pt.l
        / (16.0 * PI * CLIGHT * pt.m * STANDARD_CGRAV * CRAD * pow4(pt.t)
            / 3.0);
    let ad = Ad1::constant;
    let pr = (CRAD * ad(pt.t).pow4() / 3.0).val;
    let pg = pt.p - pr;
    let beta = (ad(pg) / ad(pt.p)).val;
    let lambda = s.mixing_length_alpha * scale_height;
    let grav_ad = (STANDARD_CGRAV * pt.m / ad(pt.r).pow2()).val;
    let grad_l = pt.grada;
    if s.mlt_option == MltOption::None
        || beta < 1.0e-10
        || s.mixing_length_alpha <= 0.0
        || opacity < 1.0e-10
        || pt.p < 1.0e-20
        || pt.t < 1.0e-10
        || pt.rho < 1.0e-20
        || pt.m < 1.0e-10
        || pt.r < 1.0e-10
        || STANDARD_CGRAV < 1.0e-10
    {
        return Ok(gradr);
    }
    let mut convecting = false;
    let mut grad_t = gradr;
    let mut d = 0.0;
    if gradr > grad_l {
        let params = MltParams {
            option: s.mlt_option,
            mixing_length_alpha: s.mixing_length_alpha,
            henyey_nu: s.henyey_mlt_nu_param,
            henyey_y: s.henyey_mlt_y_param,
            max_conv_vel: 1.0e99,
        };
        let inp = MltInputs {
            chi_t: ad(pt.chi_t),
            chi_rho: ad(pt.chi_rho),
            cp: ad(pt.cp),
            grav: ad(grav_ad),
            lambda: ad(lambda),
            rho: ad(pt.rho),
            p: ad(pt.p),
            t: ad(pt.t),
            opacity: ad(opacity),
            gradr: ad(gradr),
            grada: ad(pt.grada),
            gradl: ad(grad_l),
        };
        let out = set_mlt(&params, &inp)
            .map_err(|err| StarError::Model(format!("set_MLT: {err}")))?;
        convecting = out.mixing_type != MixingType::NoMixing;
        grad_t = out.grad_t.val;
        d = out.d.val;
    }
    if !convecting && gradr > pt.grada {
        let sc_params = SemiconvectionParams {
            option: s.semiconvection_option,
            alpha_semiconvection: s.alpha_semiconvection,
            cgrav: STANDARD_CGRAV,
            gradl_composition_term: 0.0,
            m: pt.m,
        };
        let sc_in = SemiconvectionInputs {
            l: ad(pt.l),
            lambda: ad(lambda),
            t: ad(pt.t),
            p: ad(pt.p),
            pr: ad(pr),
            beta: ad(beta),
            opacity: ad(opacity),
            rho: ad(pt.rho),
            cp: ad(pt.cp),
            gradr: ad(gradr),
            grada: ad(pt.grada),
            gradl: ad(grad_l),
        };
        let sc = set_semiconvection(&sc_params, &sc_in).map_err(|err| {
            StarError::Model(format!("set_semiconvection: {err}"))
        })?;
        d = sc.d.val;
        if sc.mixing_type != MixingType::NoMixing {
            grad_t = sc.grad_t.val;
        }
    }
    if d < s.remove_small_d_limit || !d.is_finite() {
        grad_t = gradr;
    }
    let n_in = s.tdc_num_innermost_cells_forced_nonturbulent;
    let n_out = s.tdc_num_outermost_cells_forced_nonturbulent;
    #[allow(clippy::cast_precision_loss)]
    if 0.0 > (s_nz as f64) - n_in || 0.0 < n_out {
        grad_t = gradr;
    }
    Ok(grad_t)
}

#[allow(clippy::too_many_lines)]
fn build1_pre_ms_model(
    ctx: &PreMsCtx<'_>,
    t_c: f64,
    rho_c: f64,
    eps_grav_in: f64,
    mstar: f64,
    s_nz: usize,
) -> Result<PreMsBuild, StarError> {
    let s = ctx.spec;
    let log_press_lim = if s.pre_ms_log_p_surf_limit <= 0.0 {
        3.5
    } else {
        s.pre_ms_log_p_surf_limit
    };
    let p_surf_limit = exp10(log_press_lim);
    let log_temp_lim = if s.pre_ms_log_t_surf_limit <= 0.0 {
        3.7
    } else {
        s.pre_ms_log_t_surf_limit
    };
    let dlog_pgas = if s.pre_ms_d_log10_p == 0.0 {
        DELTA_LOGPGAS
    } else {
        s.pre_ms_d_log10_p.abs()
    };
    let mut eps_grav = eps_grav_in;
    if log10(rho_c) < -25.0 {
        return Err(StarError::Model(String::from(
            "init_prems: rho_c too low (log10(rho_c) < -25)",
        )));
    }
    let res_c = eval_prems_eos(ctx, rho_c, log10(rho_c), t_c, log10(t_c))
        .map_err(|(_, e)| e)?;
    let mut e = EosUnpacked::from_eos(&res_c);
    let mut log_pgas = res_c.res[I_LN_PGAS] / LN10;
    let mut pgas = exp10(log_pgas);
    let p_c = pgas + rad_pressure(t_c);

    let mut m = Q_AT_NZ * mstar;
    let mut p = p_c
        - 3.0 * STANDARD_CGRAV / (8.0 * PI)
            * pow(PI4 * rho_c / 3.0, 4.0 / 3.0)
            * pow(m, TWO_THIRDS);
    // Preserve MESA pre_ms_model.f90:456 unclamped `pre_ms_logP_surf_limit`.
    #[allow(clippy::cast_possible_truncation)]
    let nz_est =
        (1.0 + (log10(p) - s.pre_ms_log_p_surf_limit) / dlog_pgas) as i64;
    let nz0 = usize::try_from(nz_est)
        .ok()
        .filter(|&n| n >= 1)
        .ok_or_else(|| {
            StarError::Model(format!("init_prems: estimated nz = {nz_est} < 1"))
        })?;

    let mut ln_t = log(t_c)
        - pow(PI / 6.0, ONE_THIRD)
            * STANDARD_CGRAV
            * e.grada
            * pow(rho_c * rho_c * m, TWO_THIRDS)
            / p_c;
    let mut t = exp(ln_t);
    let (mut log_rho, res0) = solve_eos_pgas_t(ctx, ln_t / LN10, log10(pgas))?;
    let mut rho = exp10(log_rho);
    e = EosUnpacked::from_eos(&res0);
    let mut r = pow(m / (PI4 * rho / 3.0), ONE_THIRD);

    let mut l;
    loop {
        l = eps_grav * m;
        let pt = GradTPoint {
            rho,
            m,
            r,
            t,
            ln_t,
            l,
            p,
            chi_rho: e.chi_rho,
            chi_t: e.chi_t,
            cp: e.cp,
            grada: e.grada,
        };
        if eval_grad_t(ctx, &pt, &e, s_nz)? >= e.grada {
            break;
        }
        eps_grav *= 1.1;
    }

    let (mut lnd_a, mut ln_temp_a, mut ln_rad_a) =
        (vec![0.0; nz0], vec![0.0; nz0], vec![0.0; nz0]);
    let (mut lum_a, mut q, mut dq) =
        (vec![0.0; nz0], vec![0.0; nz0], vec![0.0; nz0]);
    let kz = nz0 - 1;
    lnd_a[kz] = log_rho * LN10;
    ln_temp_a[kz] = ln_t;
    ln_rad_a[kz] = log(r);
    lum_a[kz] = l;
    q[kz] = Q_AT_NZ;
    dq[kz] = Q_AT_NZ;

    let mut prune = 0_usize;
    for k in (1..nz0).rev() {
        let (p0, m0, l0, r0, t0, rho0) = (p, m, l, r, t, rho);
        let (cr0, ct0, cp0, ga0) = (e.chi_rho, e.chi_t, e.cp, e.grada);
        let mut dm = 0.0_f64;
        log_pgas -= dlog_pgas;
        pgas = exp10(log_pgas);
        for i in 1..=2 {
            p = pgas + rad_pressure(t);
            let rho_mid = (rho + rho0) / 2.0;
            let (mut rmid, mut mmid) = (0.0, 0.0);
            for ii in 1..=10 {
                rmid = pow((r * r * r + r0 * r0 * r0) / 2.0, ONE_THIRD);
                mmid = (m + m0) / 2.0;
                if ii == 10 {
                    break;
                }
                dm = -PI4 * pow4(rmid) * (p - p0) / (STANDARD_CGRAV * mmid);
                m = m0 + dm;
                r = pow(
                    r0 * r0 * r0 + dm / (FOUR_THIRDS_PI * rho_mid),
                    ONE_THIRD,
                );
            }
            l = l0 + dm * eps_grav;
            let (lmid, pmid) = ((l0 + l) / 2.0, (p + p0) / 2.0);
            for _ in 1..=2 {
                let tmid = (t + t0) / 2.0;
                let pt = GradTPoint {
                    rho: rho_mid,
                    m: mmid,
                    r: rmid,
                    t: tmid,
                    ln_t: log(tmid),
                    l: lmid,
                    p: pmid,
                    chi_rho: (cr0 + e.chi_rho) / 2.0,
                    chi_t: (ct0 + e.chi_t) / 2.0,
                    cp: (cp0 + e.cp) / 2.0,
                    grada: (ga0 + e.grada) / 2.0,
                };
                let grad_t = eval_grad_t(ctx, &pt, &e, s_nz)?;
                t = t0 + tmid * grad_t * (p - p0) / pmid;
                ln_t = log(t);
            }
            if i == 2 {
                break;
            }
            let (lr, res_k) = solve_eos_pgas_t(ctx, ln_t / LN10, log_pgas)?;
            log_rho = lr;
            rho = exp10(log_rho);
            e = EosUnpacked::from_eos(&res_k);
        }
        if ln_t <= log_temp_lim * LN10 || p <= p_surf_limit {
            prune = k;
            break;
        }
        let kk = k - 1;
        lnd_a[kk] = log_rho * LN10;
        ln_temp_a[kk] = ln_t;
        ln_rad_a[kk] = log(r);
        lum_a[kk] = l;
        q[kk] = m / mstar;
        dq[kk] = dm / mstar;
    }

    let mut nz = nz0;
    if prune > 0 {
        for k in 0..nz - prune {
            lnd_a[k] = lnd_a[k + prune];
            ln_temp_a[k] = ln_temp_a[k + prune];
            ln_rad_a[k] = ln_rad_a[k + prune];
            lum_a[k] = lum_a[k + prune];
            q[k] = q[k + prune];
            dq[k] = dq[k + prune];
        }
        m = mstar * q[0];
        nz -= prune;
    }
    for v in [
        &mut lnd_a,
        &mut ln_temp_a,
        &mut ln_rad_a,
        &mut lum_a,
        &mut q,
        &mut dq,
    ] {
        v.truncate(nz);
    }
    let _ = s.do_normalize_dqs_as_part_of_set_qs;
    normalize_dqs(&mut dq)?;
    set_qs(&mut q, &dq);
    Ok(PreMsBuild {
        nz,
        lnd: lnd_a,
        ln_t: ln_temp_a,
        ln_r: ln_rad_a,
        lum: lum_a,
        dq,
        mstar1: m,
    })
}

/// Builds the initial pre-main-sequence [`LoadedModel`] (before any relax
/// step) for `target` and `spec`.
///
/// # Errors
/// Returns [`StarError::Model`] if inputs are out of range, the network lacks
/// required species, or EOS/opacity/MLT/root-finding fails.
#[allow(clippy::too_many_lines)]
pub fn build_pre_ms_model(
    target: &Species,
    spec: &PreMsSpec,
) -> Result<LoadedModel, StarError> {
    if spec.initial_mass < MIN_MASS_MSUN {
        return Err(StarError::Model(format!(
            "cannot create pre-ms smaller than {MIN_MASS_MSUN} \
             (initial_mass = {})",
            spec.initial_mass
        )));
    }
    let t_c = if spec.pre_ms_t_c <= 0.0 {
        9.0e5
    } else {
        spec.pre_ms_t_c
    };
    if t_c >= 1.0e6 {
        return Err(StarError::Model(format!(
            "pre_ms_T_c = {t_c} >= 1e6 (log T_c = {}) is too high",
            log10(t_c)
        )));
    }
    let initial_y = resolve_initial_y(spec.initial_z, spec.initial_y);
    let initial_h1 = f_max(f_min(1.0 - (spec.initial_z + initial_y), 1.0), 0.0);
    let (initial_he3, initial_he4) = if spec.initial_he3 < 0.0 {
        let x3 = chem_xsol("he3");
        let x4 = chem_xsol("he4");
        (initial_y * x3 / (x3 + x4), initial_y * x4 / (x3 + x4))
    } else if spec.initial_he3 < initial_y {
        (spec.initial_he3, initial_y - spec.initial_he3)
    } else {
        return Err(StarError::Model(String::from(
            "initial_he3 is larger than or equal to initial_y",
        )));
    };
    let catalog = NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = target
        .names()
        .iter()
        .map(|name| {
            catalog.get_by_name(name).map(|e| e.chem_id).ok_or_else(|| {
                StarError::Model(format!("unknown isotope {name}"))
            })
        })
        .collect::<Result<_, _>>()?;
    let xa = standard_metals_xa(
        &chem_id,
        catalog,
        initial_h1,
        0.0,
        initial_he3,
        initial_he4,
        spec.pre_ms_initial_zfracs,
        spec.pre_ms_dump_missing_heaviest,
    )?;
    let sum_xa: f64 = xa.iter().sum();
    if (1.0 - sum_xa).abs() > 1.0e-8 {
        return Err(StarError::Model(format!(
            "build_pre_ms_model: sum(xa) = {sum_xa}"
        )));
    }
    let comp = get_composition_info(catalog, &chem_id, &xa, true)
        .map_err(|e| StarError::Model(e.to_string()))?;
    let (mut xc, mut xn, mut xo, mut xne) = (0.0, 0.0, 0.0, 0.0);
    for (&cid, &xj) in chem_id.iter().zip(&xa) {
        match catalog.get_by_id(cid).map(|e| e.z) {
            Some(6) => xc += xj,
            Some(7) => xn += xj,
            Some(8) => xo += xj,
            Some(10) => xne += xj,
            _ => {}
        }
    }
    let mstar = f_min(
        f_max(spec.initial_mass * M_SUN, MIN_MASS_MSUN * M_SUN),
        MAX_MASS_MSUN * M_SUN,
    );
    let mu_eff = 4.0 / (3.0 + 5.0 * comp.xh);
    let rho_c = if spec.pre_ms_guess_rho_c <= 0.0 {
        let rstar = R_SUN * 7.41e6 * (mu_eff / 0.6) * (mstar / M_SUN) / t_c;
        1.2 * 8.44 * (mstar / M_SUN) * pow3(R_SUN / rstar)
    } else {
        spec.pre_ms_guess_rho_c
    };
    let lg_m = log10(mstar / M_SUN);
    let lg_l = if lg_m > 1.0 {
        4.5 + 2.5 * (lg_m - 1.0)
    } else if lg_m > 0.5 {
        3.0 + 3.0 * (lg_m - 0.5)
    } else if lg_m > 0.0 {
        4.0 * lg_m + 0.5
    } else {
        0.5
    };
    let eps_grav = exp10(lg_l) * L_SUN / mstar;
    let eos = FastEos::with_config(chem_id.clone(), spec.eos_cfg)
        .map_err(|e| StarError::Model(format!("FastEos::with_config: {e}")))?;
    let ctx = PreMsCtx {
        eos: &eos,
        spec,
        chem_id: &chem_id,
        xa: &xa,
        x: comp.xh,
        z: comp.xz,
        abar: comp.abar,
        zbar: comp.zbar,
        xc,
        xn,
        xo,
        xne,
    };
    let mut last: Option<PreMsBuild> = None;
    let mut failure: Option<StarError> = None;
    let mut s_nz = 0_usize;
    let mut pre_ms_f = |lnd: f64| -> Result<(f64, f64), NumError> {
        match build1_pre_ms_model(&ctx, t_c, exp(lnd), eps_grav, mstar, s_nz) {
            Ok(b) => {
                s_nz = b.nz;
                let f = (mstar - b.mstar1) / mstar;
                last = Some(b);
                Ok((f, 0.0))
            }
            Err(e) => {
                failure = Some(e);
                Err(NumError::ConvergenceFailed(
                    "failed in build1_pre_ms_model",
                ))
            }
        }
    };
    let root = look_for_brackets(log(rho_c), 0.01, &mut pre_ms_f, IMAX)
        .and_then(|((lnd1, lnd3), (y1, y3))| {
            safe_root_with_brackets(
                &mut pre_ms_f,
                lnd1,
                lnd3,
                y1,
                y3,
                IMAX,
                1.0e-3,
                1.0e-3,
            )
        });
    if let Err(e) = root {
        return Err(failure.take().unwrap_or_else(|| {
            StarError::Model(format!("pre-MS root finding failed: {e}"))
        }));
    }
    let build = last.take().ok_or_else(|| {
        StarError::Model(String::from("pre-MS root finding built no model"))
    })?;
    let nz = build.nz;
    let ns = target.n();
    let mut x = SpeciesMajor::zeros(ns, nz);
    for (s, &val) in xa.iter().enumerate() {
        for k in 0..nz {
            x.set(s, k, val);
        }
    }
    let dm: Vec<f64> = build.dq.iter().map(|&d| d * mstar).collect();
    let state = State {
        dm,
        ln_rho: build.lnd,
        ln_t: build.ln_t,
        ln_r: build.ln_r,
        lum: build.lum,
        vel: None,
        u: None,
        j_rot: None,
        x,
        age: 0.0,
        dt: 0.0,
        model_number: 0,
        inner: InnerBoundary {
            m: 0.0,
            r: 0.0,
            l: 0.0,
        },
        fields: Vec::new(),
    };
    let header = ModHeader {
        m_msun: mstar / M_SUN,
        model_number: 0,
        star_age_yr: 0.0,
        initial_z: spec.initial_z,
        n_shells: nz,
        net_name: spec.net_name.clone(),
        species_count: ns,
        ..ModHeader::default()
    };
    let mut loaded = LoadedModel {
        state,
        header,
        has_mlt_vc: false,
        cumulative_energy_error: 0.0,
        num_retries: 0,
        dt_next: Some(1.0e-5 * SECYER),
        prev_dt: None,
        prev_mass_g: None,
        prev_n_shells: None,
    };
    apply_overrides(&mut loaded, &spec.overrides);
    apply_remove_initial_center(&mut loaded, &spec.overrides)?;
    Ok(loaded)
}
