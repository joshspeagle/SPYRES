// SPDX-License-Identifier: GPL-3.0-or-later
//! Microphysics `other_*` hooks a case installs in `extras_controls`:
//! `other_screening` (`use_other_screening`, `star/private/net.f90:79-82`),
//! `other_kap_get` (`use_other_kap`,
//! `star/private/kap_support.f90:481-487`) and `other_neu`
//! (`use_other_neu`, `star/private/neu.f90:78-88`).
//!
//! Both are procedure pointers on the star upstream
//! (`star/other/other_screening.f90`, `star/other/other_kap.f90`). Here they
//! are handles on `model.aux`, installed by the case's extras and carried
//! onto the loaded model with the other hooks.

use std::sync::Arc;

use spyres_kap::KapConfig;
use spyres_neu::{NeuFlags, NeuResult};
use spyres_rates::{OtherRateGet, OtherScreening, Screening};

use crate::controls::StarError;
use crate::state::model::StarModel;

/// Cloneable handle on an installed `other_screening` routine
/// (`s% other_screening`, `star/private/net.f90:81`).
#[derive(Clone)]
pub struct OtherScreeningHandle(pub Arc<dyn OtherScreening>);

impl OtherScreeningHandle {
    /// Wraps an [`OtherScreening`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherScreening + 'static) -> Self {
        Self(Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherScreeningHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherScreeningHandle(..)")
    }
}

/// Cloneable handle on an installed `other_rate_get` routine
/// (`s% other_rate_get`, `star/private/net.f90:756`).
#[derive(Clone)]
pub struct OtherRateGetHandle(pub Arc<dyn OtherRateGet>);

impl OtherRateGetHandle {
    /// Wraps an [`OtherRateGet`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherRateGet + 'static) -> Self {
        Self(Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherRateGetHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherRateGetHandle(..)")
    }
}

/// The `rates_other_rate_get` routine that `net_tables` installs for the
/// rate tables of `model`'s net (`star/private/net.f90:754-757`):
/// `rates_other_rate_get => null()`, then `=> s% other_rate_get` when
/// `use_other_rate_get` is set.
///
/// With `use_other_rate_get` set and no hook installed this is none as well:
/// `s% other_rate_get` starts as `null()`
/// (`star_data/public/star_data_procedures.inc:123-124`) and upstream
/// installs no default, so `associated(rates_other_rate_get)` is false at
/// `rates/private/raw_rates.f90:754` and the flag has no effect.
#[must_use]
pub fn other_rate_get_for(model: &StarModel) -> Option<Arc<dyn OtherRateGet>> {
    if model.controls.use_other_rate_get {
        model.aux.other_rate_get.as_ref().map(|h| Arc::clone(&h.0))
    } else {
        None
    }
}

/// The `other_screening` routine a network evaluation of `model` uses
/// (`star/private/net.f90:79-82`): the installed hook when
/// `use_other_screening` is set, otherwise none. Pass the result to
/// [`screening`] to build the [`Screening`] for the net.
///
/// Upstream fixes the mode for a step at `prepare_for_new_try`
/// (`star/private/evolve.f90:2024`) from whether `rates_other_screening` is
/// associated (`screening_option`, `rates/public/rates_lib.f90:632-633`),
/// which the latest `do_net` set from the same flag; a net evaluation during
/// model load precedes the first step, so the choice follows the flag.
///
/// With `use_other_screening` set and no hook installed this is none as
/// well. Upstream installs no default routine: `s% other_screening` starts
/// as `null()` (`star_data/public/star_data_procedures.inc:121-122`), so
/// `net.f90:81` points `rates_other_screening` at a null procedure,
/// `associated(rates_other_screening)` is false at
/// `rates/public/rates_lib.f90:632`, and the configured `screening_mode`
/// runs: the flag has no effect.
#[must_use]
pub fn other_screening_for(model: &StarModel) -> Option<OtherScreeningHandle> {
    if model.controls.use_other_screening {
        model.aux.other_screening.clone()
    } else {
        None
    }
}

/// The [`Screening`] for `screening_mode` and the routine from
/// [`other_screening_for`].
#[must_use]
pub fn screening(
    mode: spyres_rates::ScreeningMode,
    other: Option<&OtherScreeningHandle>,
) -> Screening<'_> {
    Screening::new(mode, other.map(|h| h.0.as_ref()))
}

/// Inputs of one `other_kap_get` call
/// (`other_kap_get_interface`, `star/private/kap_support.f90:481-487`).
///
/// `k` is upstream's 1-based cell number (`0` when not for a cell);
/// `chem_id` and `xa` hold the `species` entries of the cell; densities in
/// $\log_{10}(\rho/\mathrm{g\,cm^{-3}})$ and temperatures in
/// $\log_{10}(T/\mathrm{K})$.
#[derive(Debug, Clone, Copy)]
pub struct OtherKapGetArgs<'a> {
    /// Current stellar model passed to the hook.
    pub model: &'a StarModel,
    /// Zero-based zone index (`0` is the surface cell).
    pub k: usize,
    /// The opacity handle (`s% kap_handle`): the settings `kap_get` uses.
    pub kap_config: &'a KapConfig,
    /// Nuclide IDs matching `xa` (length `species`).
    pub chem_id: &'a [usize],
    /// Cell mass fractions (length `species`).
    pub xa: &'a [f64],
    /// $\log_{10}(\rho / \mathrm{g\,cm^{-3}})$.
    pub log10_rho: f64,
    /// $\log_{10}(T / \mathrm{K})$.
    pub log10_t: f64,
    /// Natural log of free-electron number density per baryon.
    pub lnfree_e: f64,
    /// Partial $\partial\ln f_e / \partial\ln\rho|_T$.
    pub d_lnfree_e_dlnrho: f64,
    /// Partial $\partial\ln f_e / \partial\ln T|_\rho$.
    pub d_lnfree_e_dlnt: f64,
    /// Dimensionless electron degeneracy parameter $\eta$.
    pub eta: f64,
    /// Partial $\partial\eta / \partial\ln\rho|_T$.
    pub d_eta_dlnrho: f64,
    /// Partial $\partial\eta / \partial\ln T|_\rho$.
    pub d_eta_dlnt: f64,
}

impl OtherKapGetArgs<'_> {
    /// `kap_get` with these arguments (`kap/public/kap_lib.f90:161-235`),
    /// the call a hook makes to obtain the standard opacity.
    ///
    /// # Errors
    /// [`StarError::MicrophysicsError`] if `kap_get` fails.
    pub fn kap_get(&self) -> Result<OtherKapGetResult, StarError> {
        let out = spyres_kap::kap_get(
            self.kap_config,
            self.chem_id,
            self.xa,
            self.log10_rho,
            self.log10_t,
            self.lnfree_e,
            self.d_lnfree_e_dlnrho,
            self.d_lnfree_e_dlnt,
            self.eta,
            self.d_eta_dlnrho,
            self.d_eta_dlnt,
        )
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "kap_get failed at cell {}: {e}",
                self.k
            ))
        })?;
        Ok(OtherKapGetResult {
            kap_fracs: out.kap_fracs,
            kap: out.kap,
            dlnkap_dlnrho: out.dlnkap_dln_rho,
            dlnkap_dlnt: out.dlnkap_dln_t,
            // `kap_lib.f90:232-233`: composition derivatives not implemented.
            dlnkap_dxa: vec![0.0; self.xa.len()],
        })
    }
}

/// Outputs of `other_kap_get`: blend fractions
/// `[frac_lowT, frac_highT, frac_Type2, frac_Compton]`, opacity in
/// $\mathrm{cm^2\,g^{-1}}$ and its logarithmic partials.
#[derive(Debug, Clone, PartialEq)]
pub struct OtherKapGetResult {
    /// Blend fractions `[frac_lowT, frac_highT, frac_Type2, frac_Compton]`.
    pub kap_fracs: [f64; spyres_kap::NUM_KAP_FRACS],
    /// Rosseland mean opacity $\kappa$ ($\mathrm{cm^2\,g^{-1}}$).
    pub kap: f64,
    /// Partial $\partial\ln\kappa / \partial\ln\rho|_T$.
    pub dlnkap_dlnrho: f64,
    /// Partial $\partial\ln\kappa / \partial\ln T|_\rho$.
    pub dlnkap_dlnt: f64,
    /// Composition derivatives $\partial\ln\kappa / \partial X_i$ (length `species`).
    pub dlnkap_dxa: Vec<f64>,
}

/// Error for `use_other_kap` without an `other_kap_get` hook: upstream then
/// calls its default, which fails at the first opacity evaluation.
pub(crate) const NULL_OTHER_KAP_GET_ERROR: &str = concat!(
    "use_other_kap = .true. requires an other_kap_get hook: upstream calls ",
    "its default null_other_kap_get (star/other/other_kap.f90:31-73, installed ",
    "at star/private/init.f90:634), which writes 'no implementation for ",
    "other_kap_get' and sets ierr = -1 (star/other/other_kap.f90:70-71) at ",
    "the opacity call (star/private/kap_support.f90:481-487)",
);

/// User-defined opacity routine replacing `kap_get` when `use_other_kap` is
/// set (`star/private/kap_support.f90:481-487`).
pub trait OtherKapGetHook: Send + Sync {
    /// Returns the opacity for one cell.
    ///
    /// # Errors
    /// A non-zero upstream `ierr`, reported as [`StarError`].
    fn other_kap_get(
        &self,
        args: &OtherKapGetArgs<'_>,
    ) -> Result<OtherKapGetResult, StarError>;

    /// Whether the hook may be called concurrently from the parallel cell
    /// loop. A hook returning `false` is called cell by cell from the
    /// evaluating thread; cells are independent, so results are unchanged.
    fn parallel_safe(&self) -> bool {
        true
    }
}

/// Cloneable handle on an installed `other_kap_get` routine
/// (`s% other_kap_get`).
#[derive(Clone)]
pub struct OtherKapGetHandle(pub Arc<dyn OtherKapGetHook>);

impl OtherKapGetHandle {
    /// Wraps an [`OtherKapGetHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherKapGetHook + 'static) -> Self {
        Self(Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherKapGetHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherKapGetHandle(..)")
    }
}

/// What a `set_op_mono_factors` routine sees: the species of the net and the
/// star's `x_ctrl` (`star/private/net.f90:676-683`; the test-suite routine
/// reads `s% net_iso` and `s% x_ctrl`).
#[derive(Debug, Clone, Copy)]
pub struct SetOpMonoFactorsArgs<'a> {
    /// `chem_id(1:species)`, MESA nuclide ids.
    pub chem_id: &'a [usize],
    /// `chem_isos% name` of each species.
    pub names: &'a [&'a str],
    /// `x_ctrl(1:)`.
    pub x_ctrl: &'a [f64],
}

/// User-defined routine filling `s% op_mono_factors(1:species)`, the
/// per-species scale factors of the OP monochromatic cross sections
/// (`s% set_op_mono_factors`, called from `set_net`,
/// `star/private/net.f90:676-683`). The default,
/// `default_set_op_mono_factors` (`:779-787`), sets every factor to 1.
pub trait SetOpMonoFactorsHook: Send + Sync {
    /// Returns `op_mono_factors(1:species)`.
    ///
    /// # Errors
    /// A non-zero upstream `ierr` ("set_net failed in
    /// s% set_op_mono_factors", `net.f90:680-683`).
    fn set_op_mono_factors(
        &self,
        args: &SetOpMonoFactorsArgs<'_>,
    ) -> Result<Vec<f64>, StarError>;
}

/// Cloneable handle on an installed `set_op_mono_factors` routine.
#[derive(Clone)]
pub struct SetOpMonoFactorsHandle(pub Arc<dyn SetOpMonoFactorsHook>);

impl SetOpMonoFactorsHandle {
    /// Wraps a [`SetOpMonoFactorsHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl SetOpMonoFactorsHook + 'static) -> Self {
        Self(Arc::new(hook))
    }
}

impl std::fmt::Debug for SetOpMonoFactorsHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SetOpMonoFactorsHandle(..)")
    }
}

/// `s% op_mono_factors` for the net they were set for.
#[derive(Debug, Clone, PartialEq)]
pub struct OpMonoFactors {
    /// `chem_id` of the net at the time.
    pub chem_id: Vec<usize>,
    /// `op_mono_factors(1:species)`.
    pub factors: Vec<f64>,
}

/// `s% op_mono_factors(1:species)` for the current net
/// (`star/private/net.f90:676-683`).
///
/// Upstream fills them in `set_net`, every time a net is set, through
/// `s% set_op_mono_factors` (the installed routine, or
/// `default_set_op_mono_factors`, `:779-787`, which sets them all to 1).
/// They are read only by the OP mono opacity and radiative accelerations, so
/// SPYRES fills them on the first such use after the net changes: the
/// routine sees the same net and controls as at `set_net`, so the values are
/// the same.
///
/// # Errors
/// [`StarError::InvalidInput`] when the installed routine fails or returns a
/// vector of the wrong length.
pub fn op_mono_factors(model: &mut StarModel) -> Result<Vec<f64>, StarError> {
    if let Some(f) = &model.aux.op_mono_factors {
        if f.chem_id == model.chem_id {
            return Ok(f.factors.clone());
        }
    }
    let species = model.chem_id.len();
    let factors = if let Some(hook) = model.aux.set_op_mono_factors.clone() {
        let catalog = spyres_chem::NuclideCatalog::builtin_ref();
        let names: Vec<&str> = model
            .chem_id
            .iter()
            .map(|&c| catalog.get_by_id(c).map_or("", |e| e.name.as_str()))
            .collect();
        let args = SetOpMonoFactorsArgs {
            chem_id: &model.chem_id,
            names: &names,
            x_ctrl: &model.controls.x_ctrl,
        };
        let f = hook.0.set_op_mono_factors(&args).map_err(|e| {
            println!(" set_net failed in s% set_op_mono_factors");
            StarError::InvalidInput(format!(
                "set_net failed in s% set_op_mono_factors \
                 (star/private/net.f90:679-683): {e}"
            ))
        })?;
        if f.len() != species {
            return Err(StarError::InvalidInput(format!(
                "set_op_mono_factors returned {} factors for {species} species \
                 (s% op_mono_factors(s% species), star/private/net.f90:677)",
                f.len()
            )));
        }
        f
    } else {
        // `default_set_op_mono_factors` (`net.f90:786`).
        vec![1.0; species]
    };
    model.aux.op_mono_factors = Some(OpMonoFactors {
        chem_id: model.chem_id.clone(),
        factors: factors.clone(),
    });
    Ok(factors)
}

/// The arguments of one `other_neu` call (`star/private/neu.f90:79-82`).
#[derive(Debug, Clone, Copy)]
pub struct OtherNeuArgs {
    /// Zero-based zone index (upstream cell `k + 1`).
    pub k: usize,
    /// Temperature `T(k)` in K.
    pub t: f64,
    /// `log10_T = lnT(k)/ln10` (`star/private/neu.f90:76`).
    pub log10_t: f64,
    /// Density `rho(k)` in g cm^-3.
    pub rho: f64,
    /// `log10_rho = lnd(k)/ln10` (`star/private/neu.f90:75`).
    pub log10_rho: f64,
    /// Mean atomic weight `abar(k)`.
    pub abar: f64,
    /// Mean charge `zbar(k)`.
    pub zbar: f64,
    /// `log10_Tlim = 7.5` (`star/private/neu.f90:60`).
    pub log10_tlim: f64,
    /// Channel flags, all `.true.` (`star/private/neu.f90:72`).
    pub flags: NeuFlags,
}

/// User-defined neutrino-loss routine replacing `neu_get` when
/// `use_other_neu` is set (`star/private/neu.f90:78-88`). With no hook
/// installed SPYRES runs upstream's default `null_other_neu`, which calls
/// `neu_get` with the same arguments (`star/other/other_neu.f90:30-52`,
/// installed at `star/private/init.f90:627`).
pub trait OtherNeuHook: Send + Sync {
    /// Returns `loss` and `sources` for one cell.
    ///
    /// # Errors
    /// A non-zero upstream `ierr`, reported as [`StarError`].
    fn other_neu(&self, args: &OtherNeuArgs) -> Result<NeuResult, StarError>;
}

/// Cloneable handle on an installed `other_neu` routine (`s% other_neu`).
#[derive(Clone)]
pub struct OtherNeuHandle(pub Arc<dyn OtherNeuHook>);

impl OtherNeuHandle {
    /// Wraps an [`OtherNeuHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherNeuHook + 'static) -> Self {
        Self(Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherNeuHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherNeuHandle(..)")
    }
}

/// Arguments passed to `other_kap_get_op_mono`
/// (`star/private/kap_support.f90:392-397`, `star/other/other_kap.f90:75-108`).
#[derive(Debug, Clone, Copy)]
pub struct OtherKapGetOpMonoArgs<'a> {
    /// Mean ion charge (`zbar`).
    pub zbar: f64,
    /// `log10(rho / g cm^-3)`.
    pub log10_rho: f64,
    /// `log10(T / K)`.
    pub log10_t: f64,
    /// Whether `use_op_mono_alt_get_kap` is active.
    pub use_op_mono_alt_get_kap: bool,
    /// Number of OP mono elements.
    pub nel: usize,
    /// Element atomic numbers (`izzp`).
    pub izzp: &'a [i32],
    /// Element fractions (`fap`).
    pub fap: &'a [f64],
    /// Element scaling factors (`fac`).
    pub fac: &'a [f64],
    /// Whether screening is active.
    pub screening: bool,
}

/// Outputs of `other_kap_get_op_mono`
/// (`star/private/kap_support.f90:392-397`).
#[derive(Debug, Clone, Copy)]
pub struct OtherKapGetOpMonoOut {
    /// Opacity in cm^2 g^-1.
    pub kap: f64,
    /// `d ln kap / d ln rho`.
    pub dlnkap_dlnrho: f64,
    /// `d ln kap / d ln T`.
    pub dlnkap_dlnt: f64,
    /// Upstream `ierr` code (`0` on success).
    pub ierr: i32,
}

/// User-defined monochromatic opacity callback (`other_kap_get_op_mono`,
/// `star/private/kap_support.f90:392-397`).
pub trait OtherKapGetOpMonoHook: Send + Sync {
    /// Evaluates monochromatic opacity and log derivatives.
    fn call(&self, args: &OtherKapGetOpMonoArgs<'_>) -> OtherKapGetOpMonoOut;
}

/// Cloneable handle on an installed `other_kap_get_op_mono` routine.
#[derive(Clone)]
pub struct OtherKapGetOpMonoHandle(pub Arc<dyn OtherKapGetOpMonoHook>);

impl OtherKapGetOpMonoHandle {
    /// Wraps an [`OtherKapGetOpMonoHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherKapGetOpMonoHook + 'static) -> Self {
        Self(Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherKapGetOpMonoHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherKapGetOpMonoHandle(..)")
    }
}

/// Arguments passed to `other_net_get` (`star/private/net.f90:231-244`).
pub struct OtherNetGetArgs<'a, 's> {
    /// 0-based zone index (`k - 1`).
    pub k: usize,
    /// Network metadata.
    pub g: &'a spyres_net::NetGeneralInfo,
    /// Whether only `dxdt` is requested.
    pub just_dxdt: bool,
    /// Cell mass fractions (length `species`).
    pub xa: &'a [f64],
    /// Temperature (K).
    pub temp: f64,
    /// `log10(T / K)`.
    pub log10_temp: f64,
    /// Mass density (g cm^-3).
    pub rho: f64,
    /// `log10(rho / g cm^-3)`.
    pub log10_rho: f64,
    /// Mean atomic weight (`abar`).
    pub abar: f64,
    /// Mean charge (`zbar`).
    pub zbar: f64,
    /// Mean squared charge (`z2bar`).
    pub z2bar: f64,
    /// Electron fraction (`ye`).
    pub ye: f64,
    /// Electron degeneracy parameter (`eta`).
    pub eta: f64,
    /// `d eta / d ln T`.
    pub d_eta_dlnt: f64,
    /// `d eta / d ln rho`.
    pub d_eta_dlnrho: f64,
    /// Per-reaction multipliers.
    pub rate_factors: &'a [f64],
    /// Weak-rate multiplier.
    pub weak_rate_factor: f64,
    /// Screening configuration.
    pub screening: Screening<'s>,
    /// Whether to use the FL87 triple-alpha rate.
    pub use_3a_fl87: bool,
    /// Whether to use Suzuki weak rates.
    pub use_suzuki: bool,
}

/// User-defined network evaluation routine replacing `net_get` inside `do1_net`
/// when `use_other_net_get` is set (`star/private/net.f90:231-244`).
pub trait OtherNetGetHook: Send + Sync {
    /// Evaluates cell `k` into `w` and `dydt`, returning
    /// `(eps_nuc, d_eps_nuc_dt, d_eps_nuc_drho, eps_nuc_neu_total)`.
    ///
    /// # Errors
    /// Returning `Err` mirrors upstream `ierr /= 0`.
    fn call(
        &self,
        args: &OtherNetGetArgs<'_, '_>,
        w: &mut spyres_net::NetWorkState,
        dydt: &mut [[spyres_math::Quad; spyres_net::types::NUM_RVS]],
    ) -> Result<(f64, Option<f64>, Option<f64>, f64), StarError>;
}

/// Cloneable handle on an installed `other_net_get` routine.
#[derive(Clone)]
pub struct OtherNetGetHandle(pub Arc<dyn OtherNetGetHook>);

impl OtherNetGetHandle {
    /// Wraps an [`OtherNetGetHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherNetGetHook + 'static) -> Self {
        Self(Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherNetGetHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherNetGetHandle(..)")
    }
}

/// Cloneable handle on an installed `other_net_derivs` routine
/// (`star/private/net.f90:85-91`, `net/private/net_derivs.f90:204-208`).
#[derive(Clone)]
pub struct OtherNetDerivsHandle(pub Arc<dyn spyres_net::OtherNetDerivsHook>);

impl OtherNetDerivsHandle {
    /// Wraps a [`spyres_net::OtherNetDerivsHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl spyres_net::OtherNetDerivsHook + 'static) -> Self {
        Self(Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherNetDerivsHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherNetDerivsHandle(..)")
    }
}
