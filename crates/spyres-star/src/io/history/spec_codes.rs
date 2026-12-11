// SPDX-License-Identifier: GPL-3.0-or-later
//! Upstream integer history column specs (`star/private/history_specs.f90:
//! 33-66`): the offsets `add_history_columns` adds to a nuclide, category,
//! reaction, filter or region index, and [`history_spec_code`], which gives
//! the integer upstream stores for a parsed [`HistoryColumnSpec`].

use super::parser::history_registry;
use super::specs::{HistoryColumnSpec, HistoryIsoQuery};
use crate::controls::StarError;
use crate::io::star_history_def::{do_get_history_id, HistoryColumnRegistry};
use crate::state::zone_rates::ZoneRateKind;

/// History column spec stride separating category/species/rate namespaces
/// (`idel`, `star/private/history_specs.f90:33`).
pub const IDEL: usize = 10_000;
/// Base offset for central isotope abundances (`history_specs.f90:35`).
pub const CENTER_XA_OFFSET: usize = IDEL;
/// Base offset for surface isotope abundances (`history_specs.f90:36`).
pub const SURFACE_XA_OFFSET: usize = CENTER_XA_OFFSET + IDEL;
/// Base offset for average isotope abundances (`history_specs.f90:37`).
pub const AVERAGE_XA_OFFSET: usize = SURFACE_XA_OFFSET + IDEL;
/// Base offset for nuclear burning categories (`history_specs.f90:38`).
pub const CATEGORY_OFFSET: usize = AVERAGE_XA_OFFSET + IDEL;
/// Base offset for total isotope masses (`history_specs.f90:39`).
pub const TOTAL_MASS_OFFSET: usize = CATEGORY_OFFSET + IDEL;
/// Base offset for $\log_{10}$ total isotope masses (`history_specs.f90:40`).
pub const LOG_TOTAL_MASS_OFFSET: usize = TOTAL_MASS_OFFSET + IDEL;
/// Base offset for $\log_{10}$ average isotope abundances (`history_specs.f90:41`).
pub const LOG_AVERAGE_XA_OFFSET: usize = LOG_TOTAL_MASS_OFFSET + IDEL;
/// Base offset for $\log_{10}$ central isotope abundances (`history_specs.f90:42`).
pub const LOG_CENTER_XA_OFFSET: usize = LOG_AVERAGE_XA_OFFSET + IDEL;
/// Base offset for $\log_{10}$ surface isotope abundances (`history_specs.f90:43`).
pub const LOG_SURFACE_XA_OFFSET: usize = LOG_CENTER_XA_OFFSET + IDEL;
/// Base offset for convective-zone maximum abundances (`history_specs.f90:44`).
pub const CZ_MAX_OFFSET: usize = LOG_SURFACE_XA_OFFSET + IDEL;
/// Base offset for top-CZ maximum abundances (`history_specs.f90:45`).
pub const CZ_TOP_MAX_OFFSET: usize = CZ_MAX_OFFSET + IDEL;
/// Base offset for maximum $\epsilon_{\mathrm{nuc}}$ abundances (`history_specs.f90:46`).
pub const MAX_EPS_NUC_OFFSET: usize = CZ_TOP_MAX_OFFSET + IDEL;
/// Base offset for central $\log_{10} \epsilon_{\mathrm{burn}}$ (`history_specs.f90:47`).
pub const C_LOG_EPS_BURN_OFFSET: usize = MAX_EPS_NUC_OFFSET + IDEL;
/// Base offset for bolometric correction filters (`history_specs.f90:49`).
pub const BC_OFFSET: usize = C_LOG_EPS_BURN_OFFSET + IDEL;
/// Base offset for absolute magnitude filters (`history_specs.f90:50`).
pub const ABS_MAG_OFFSET: usize = BC_OFFSET + IDEL;
/// Base offset for photometric band luminosities (`history_specs.f90:51`).
pub const LUM_BAND_OFFSET: usize = ABS_MAG_OFFSET + IDEL;
/// Base offset for $\log_{10}$ photometric band luminosities (`history_specs.f90:52`).
pub const LOG_LUM_BAND_OFFSET: usize = LUM_BAND_OFFSET + IDEL;
/// Base offset for unscreened reaction rate history columns (`history_specs.f90:54`).
pub const RAW_RATE_OFFSET: usize = LOG_LUM_BAND_OFFSET + IDEL;
/// Base offset for screened reaction rate history columns (`history_specs.f90:55`).
pub const SCREENED_RATE_OFFSET: usize = RAW_RATE_OFFSET + IDEL;
/// Base offset for reaction energy-rate history columns (`history_specs.f90:56`).
pub const EPS_NUC_RATE_OFFSET: usize = SCREENED_RATE_OFFSET + IDEL;
/// Base offset for reaction neutrino-loss history columns (`history_specs.f90:57`).
pub const EPS_NEU_RATE_OFFSET: usize = EPS_NUC_RATE_OFFSET + IDEL;
/// Boundary offset separating scalar/species/rate columns from region columns
/// (`history_specs.f90:59`).
pub const START_OF_SPECIAL_CASES: usize = EPS_NEU_RATE_OFFSET + IDEL;
/// Base offset for mixing region type/mass columns (`star/private/history_specs.f90:63`).
pub const MIXING_OFFSET: usize = START_OF_SPECIAL_CASES;
/// Base offset for mixing region relative-radius columns (`star/private/history_specs.f90:64`).
pub const MIX_RELR_OFFSET: usize = MIXING_OFFSET + IDEL;
/// Base offset for burning region type/mass columns (`star/private/history_specs.f90:65`).
pub const BURNING_OFFSET: usize = MIX_RELR_OFFSET + IDEL;
/// Base offset for burning region relative-radius columns (`star/private/history_specs.f90:66`).
pub const BURN_RELR_OFFSET: usize = BURNING_OFFSET + IDEL;

/// The integer upstream stores in `s% history_column_spec` for `spec`
/// (`star/private/history_specs.f90:322-394, 524-611`): the history id for a
/// name, the offset plus the nuclide, category or net reaction index, and
/// `<region offset> + ii` for the two columns of each region. Filter
/// columns have no code here: SPYRES rejects every filter name
/// (`do1_color`, `history_specs.f90:675-690`).
#[must_use]
pub fn history_spec_code(
    reg: &HistoryColumnRegistry,
    spec: &HistoryColumnSpec,
) -> Option<usize> {
    use HistoryColumnSpec as S;
    Some(match spec {
        S::Scalar(name) => match do_get_history_id(reg, name) {
            0 => return None,
            id => id,
        },
        S::CategoryLuminosity(cid) => CATEGORY_OFFSET + cid,
        S::CenterLogEpsBurn(cid) => C_LOG_EPS_BURN_OFFSET + cid,
        S::Nuclide(q, cid, _) => nuclide_offset(*q) + cid,
        S::Rate(kind, i, _) => rate_offset(*kind) + i,
        S::MixType(ii) => MIXING_OFFSET + 2 * ii - 1,
        S::MixQtop(ii) => MIXING_OFFSET + 2 * ii,
        S::MixRelrType(ii) => MIX_RELR_OFFSET + 2 * ii - 1,
        S::MixRelrTop(ii) => MIX_RELR_OFFSET + 2 * ii,
        S::BurnType(ii) => BURNING_OFFSET + 2 * ii - 1,
        S::BurnQtop(ii) => BURNING_OFFSET + 2 * ii,
        S::BurnRelrType(ii) => BURN_RELR_OFFSET + 2 * ii - 1,
        S::BurnRelrTop(ii) => BURN_RELR_OFFSET + 2 * ii,
        S::ColorBolMag(_)
        | S::ColorBolFlux(_)
        | S::ColorInterpRad(_)
        | S::ColorBand(_, _) => return None,
    })
}

/// Offset of a nuclide query (`history_specs.f90:35-46`).
const fn nuclide_offset(q: HistoryIsoQuery) -> usize {
    match q {
        HistoryIsoQuery::Center => CENTER_XA_OFFSET,
        HistoryIsoQuery::Surface => SURFACE_XA_OFFSET,
        HistoryIsoQuery::Average => AVERAGE_XA_OFFSET,
        HistoryIsoQuery::TotalMass => TOTAL_MASS_OFFSET,
        HistoryIsoQuery::LogCenter => LOG_CENTER_XA_OFFSET,
        HistoryIsoQuery::LogSurface => LOG_SURFACE_XA_OFFSET,
        HistoryIsoQuery::LogAverage => LOG_AVERAGE_XA_OFFSET,
        HistoryIsoQuery::LogTotalMass => LOG_TOTAL_MASS_OFFSET,
        HistoryIsoQuery::MaxEpsNucLog => MAX_EPS_NUC_OFFSET,
        HistoryIsoQuery::CzTopLog => CZ_TOP_MAX_OFFSET,
        HistoryIsoQuery::CzLog => CZ_MAX_OFFSET,
    }
}

/// Offset of a reaction rate kind (`history_specs.f90:54-57`).
pub(crate) const fn rate_offset(kind: ZoneRateKind) -> usize {
    match kind {
        ZoneRateKind::Raw => RAW_RATE_OFFSET,
        ZoneRateKind::Screened => SCREENED_RATE_OFFSET,
        ZoneRateKind::EpsNuc => EPS_NUC_RATE_OFFSET,
        ZoneRateKind::EpsNeu => EPS_NEU_RATE_OFFSET,
    }
}

/// Returns upstream's integer specs for `specs`, the output of the
/// production parser ([`super::parse_star_history_columns`] or
/// [`super::resolve_star_history_columns`]), as `set_history_columns`
/// stores them (`star/private/history_specs.f90:714-781`).
///
/// # Errors
/// [`StarError::InvalidInput`] for a spec with no upstream integer (filter
/// columns).
pub fn history_spec_codes(
    specs: &[HistoryColumnSpec],
) -> Result<Vec<usize>, StarError> {
    let reg = history_registry();
    specs
        .iter()
        .map(|spec| {
            history_spec_code(reg, spec).ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "history column {} has no upstream integer spec",
                    spec.column_name()
                ))
            })
        })
        .collect()
}
