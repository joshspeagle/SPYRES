// SPDX-License-Identifier: GPL-3.0-or-later
//! Recursive `history_columns.list` parser and `&colors` context loader
//! (`add_history_columns` in `star/private/history_specs.f90:72-711`).

use std::path::Path;
use std::sync::{Arc, OnceLock};

use spyres_chem::{category_id, NuclideCatalog};
use spyres_colors::{ColorsContext, ColorsError, ColorsLoadConfig};
use spyres_utils::{Token, Tokenizer};

use super::specs::{
    HistoryColumnSpec, HistoryIsoQuery, DEFAULT_STAR_HISTORY_COLUMNS_TEXT,
    SUPPORTED_SCALAR_COLUMNS,
};
use crate::controls::StarError;
use crate::io::columns_list::{ColumnsListFiles, LIST_STRLEN, MAX_LIST_LEVEL};
use crate::io::star_history_def::{
    do_get_history_id, history_column_names_init, HistoryColumnRegistry,
};
use crate::state::model::StarModel;
use crate::state::zone_rates::ZoneRateKind;

fn match_scalar_column(tok: &str) -> Option<&'static str> {
    SUPPORTED_SCALAR_COLUMNS
        .iter()
        .copied()
        .find(|c| c.eq_ignore_ascii_case(tok))
}

fn push_unique_spec(
    specs: &mut Vec<HistoryColumnSpec>,
    spec: HistoryColumnSpec,
) {
    if !specs.contains(&spec) {
        specs.push(spec);
    }
}

/// `do1_nuclide` (`star/private/history_specs.f90:644-657`): `iso` is
/// looked up with its exact case (`chem_get_iso_id`).
fn insert_nuclide_spec(
    specs: &mut Vec<HistoryColumnSpec>,
    q: HistoryIsoQuery,
    iso: &str,
) -> Result<(), StarError> {
    let cat = NuclideCatalog::builtin_ref();
    let Some(cid) = cat.get_nuclide_index(iso) else {
        return Err(StarError::InvalidInput(format!(
            "bad iso name: {iso} (star/private/history_specs.f90:655)"
        )));
    };
    let canon = cat
        .get_by_id(cid)
        .map_or_else(|| iso.to_owned(), |n| n.name.clone());
    push_unique_spec(specs, HistoryColumnSpec::Nuclide(q, cid, canon));
    Ok(())
}

fn insert_all_active_abundances(
    specs: &mut Vec<HistoryColumnSpec>,
    q: HistoryIsoQuery,
    model: &StarModel,
) {
    let cat = NuclideCatalog::builtin_ref();
    for &cid in &model.chem_id {
        let canon = cat
            .get_by_id(cid)
            .map_or_else(|| format!("iso_{cid}"), |n| n.name.clone());
        push_unique_spec(specs, HistoryColumnSpec::Nuclide(q, cid, canon));
    }
}

/// `add_raw_rates`, `add_screened_rates`, `add_eps_nuc_rates` and
/// `add_eps_neu_rates` (`star/private/history_specs.f90:273-307`).
fn rate_add_directive(low: &str) -> Option<ZoneRateKind> {
    match low {
        "add_raw_rates" => Some(ZoneRateKind::Raw),
        "add_screened_rates" => Some(ZoneRateKind::Screened),
        "add_eps_nuc_rates" => Some(ZoneRateKind::EpsNuc),
        "add_eps_neu_rates" => Some(ZoneRateKind::EpsNeu),
        _ => None,
    }
}

/// `do_rate` (`star/private/history_specs.f90:471-488`): every reaction of
/// the net, in net order.
fn insert_all_rates(
    specs: &mut Vec<HistoryColumnSpec>,
    kind: ZoneRateKind,
    model: &StarModel,
) -> Result<(), StarError> {
    let g = crate::micro::micro::resolve_model_net(model)?;
    for (k, rxn) in g.reactions.iter().enumerate() {
        push_unique_spec(
            specs,
            HistoryColumnSpec::Rate(kind, k + 1, rxn.name.trim().to_owned()),
        );
    }
    Ok(())
}

/// `do1_rate` (`star/private/history_specs.f90:692-708`): `rxn` must name a
/// reaction of the net.
///
/// # Errors
/// A name that is a rate but not in the net is upstream's `bad reaction
/// name` (`:706-707`). A name that is not a rate gives `rates_reaction_id =
/// 0` and upstream then reads `g% net_reaction(0)`, out of bounds (`:699`;
/// #169); both are explicit errors here.
fn insert_one_rate(
    specs: &mut Vec<HistoryColumnSpec>,
    kind: ZoneRateKind,
    rxn: &str,
    model: &StarModel,
) -> Result<(), StarError> {
    let g = crate::micro::micro::resolve_model_net(model)?;
    let Some(i) = g.reaction_index_by_name(rxn) else {
        return Err(StarError::InvalidInput(format!(
            "bad reaction name: {rxn} \
             (star/private/history_specs.f90:699-707; #169)"
        )));
    };
    let name = g.reactions[i - 1].name.trim().to_owned();
    push_unique_spec(specs, HistoryColumnSpec::Rate(kind, i, name));
    Ok(())
}

/// `get_history_specs` (`star/private/history.f90:3220-3262`): the spec of
/// each name in `names`, read with upstream's `token` and
/// `do1_history_spec`. `None` is upstream's `specs(i) = -1`: a name that
/// does not start with a name token, one `do1_history_spec` rejects, or a
/// region count item (`mixing_regions`, `mix_relr_regions`,
/// `burning_regions`, `burn_relr_regions`), which it flags as a special
/// case (`star/private/history_specs.f90:528-536`). With `report` it prints
/// upstream's lines for the failures.
#[must_use]
pub fn get_history_specs(
    model: &StarModel,
    names: &[&str],
    report: bool,
) -> Vec<Option<HistoryColumnSpec>> {
    const SPECIAL: [&str; 4] = [
        "mixing_regions",
        "mix_relr_regions",
        "burning_regions",
        "burn_relr_regions",
    ];
    names
        .iter()
        .map(|&name| {
            let mut tz =
                Tokenizer::with_lengths(name, LIST_STRLEN, LIST_STRLEN);
            let Token::Name(string) = tz.next_token() else {
                if !name.trim().is_empty() && report {
                    println!(
                        " bad value for name of history item {}",
                        name.trim_end()
                    );
                }
                return None;
            };
            let reg = history_registry();
            let id = do_get_history_id(reg, &string);
            let special = id > 0 && SPECIAL.contains(&reg.names[id - 1]);
            let mut specs = Vec::new();
            let ok = !special
                && do1_history_spec(&mut tz, &string, model, &mut specs)
                    .is_ok()
                && specs.len() == 1;
            if !ok {
                if report {
                    println!(
                        " get_history_specs failed for {}",
                        name.trim_end()
                    );
                }
                return None;
            }
            specs.pop()
        })
        .collect()
}

/// Parses the text of a level-1 `history_columns.list` (supporting
/// `include '...'` and `include ''`) into deduplicated [`HistoryColumnSpec`]
/// entries (`add_history_columns` in
/// `star/private/history_specs.f90:72-497`). `base_dir` is the run
/// directory: included files are opened relative to it, as upstream opens
/// them relative to its working directory.
///
/// An empty list is not an error here: upstream stops at the first history
/// row instead (`star/private/history.f90:121-126`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for every item upstream rejects
/// (unknown names, bad nuclide, category, reaction or filter names, bad
/// region counts, a token that is not a name, an `include` without a quoted
/// file name, nesting past 20 levels), and [`StarError::IoError`] when an
/// included file cannot be opened.
pub fn parse_star_history_columns(
    text: &str,
    base_dir: Option<&Path>,
    model: &StarModel,
) -> Result<Vec<HistoryColumnSpec>, StarError> {
    let files = ColumnsListFiles::new(
        model,
        base_dir,
        "history_columns.list",
        DEFAULT_STAR_HISTORY_COLUMNS_TEXT,
    );
    let mut specs = Vec::new();
    add_history_columns_text(text, &files, model, 1, &mut specs)?;
    Ok(specs)
}

pub(crate) fn history_registry() -> &'static HistoryColumnRegistry {
    static REG: OnceLock<HistoryColumnRegistry> = OnceLock::new();
    REG.get_or_init(|| {
        history_column_names_init()
            .expect("embedded history column names are valid")
    })
}

/// `add_history_columns` (`star/private/history_specs.f90:72-497`) for the
/// file `filename` at nesting `level`.
fn add_history_columns(
    files: &ColumnsListFiles<'_>,
    model: &StarModel,
    level: usize,
    filename: &str,
    specs: &mut Vec<HistoryColumnSpec>,
) -> Result<(), StarError> {
    if level > MAX_LIST_LEVEL {
        return Err(StarError::InvalidInput(format!(
            "too many levels of nesting for log column files {level} \
             (star/private/history_specs.f90:97-101)"
        )));
    }
    let text = files.open(level, filename)?;
    add_history_columns_text(&text, files, model, level, specs)
}

/// The token loop of `add_history_columns`
/// (`star/private/history_specs.f90:136-394`).
#[allow(clippy::too_many_lines)]
fn add_history_columns_text(
    text: &str,
    files: &ColumnsListFiles<'_>,
    model: &StarModel,
    level: usize,
    specs: &mut Vec<HistoryColumnSpec>,
) -> Result<(), StarError> {
    let mut tz = Tokenizer::with_lengths(text, LIST_STRLEN, LIST_STRLEN);
    loop {
        let string = match tz.next_token() {
            Token::Eof => return Ok(()),
            Token::Name(s) => s,
            other => {
                return Err(StarError::InvalidInput(format!(
                    "history_columns.list: expected a name, found {other:?} \
                     (star/private/history_specs.f90:139-142)"
                )))
            }
        };
        let abundances = match string.as_str() {
            // `star/private/history_specs.f90:144-155`.
            "include" => {
                let Token::String(name) = tz.next_token() else {
                    return Err(StarError::InvalidInput(String::from(
                        "history_columns.list: include must be followed by a \
                         quoted file name (star/private/history_specs.f90:145-148)",
                    )));
                };
                add_history_columns(files, model, level + 1, &name, specs)
                    .map_err(|e| {
                        StarError::InvalidInput(format!(
                            "failed for included log columns list {name}: {e}"
                        ))
                    })?;
                continue;
            }
            // `star/private/history_specs.f90:157-235`.
            "add_center_abundances" => Some(HistoryIsoQuery::Center),
            "add_surface_abundances" => Some(HistoryIsoQuery::Surface),
            "add_average_abundances" => Some(HistoryIsoQuery::Average),
            "add_log_center_abundances" => Some(HistoryIsoQuery::LogCenter),
            "add_log_surface_abundances" => Some(HistoryIsoQuery::LogSurface),
            "add_log_average_abundances" => Some(HistoryIsoQuery::LogAverage),
            "add_total_mass" => Some(HistoryIsoQuery::TotalMass),
            "add_log_total_mass" => Some(HistoryIsoQuery::LogTotalMass),
            // MESA 26.4.1 `do_colors` has its loop commented out
            // (`star/private/history_specs.f90:237-271, 456-469`), so these
            // directives add no columns.
            "add_bc" | "add_abs_mag" | "add_lum_band" | "add_log_lum_band" => {
                continue;
            }
            _ => None,
        };
        if let Some(q) = abundances {
            insert_all_active_abundances(specs, q, model);
            continue;
        }
        if let Some(kind) = rate_add_directive(&string) {
            insert_all_rates(specs, kind, model)?;
            continue;
        }
        do1_history_spec(&mut tz, &string, model, specs)?;
    }
}

/// What `do1` hands the next name token to (`star/private/history_specs.f90:546-604`).
#[derive(Clone, Copy)]
enum Do1Target {
    Rate(ZoneRateKind),
    Color,
    Nuclide(HistoryIsoQuery),
    RatesCategory,
}

/// The `do1` calls of `do1_history_spec`, in upstream's order
/// (`star/private/history_specs.f90:546-604`).
const DO1_PREFIXES: &[(&str, Do1Target)] = &[
    ("raw_rate", Do1Target::Rate(ZoneRateKind::Raw)),
    ("screened_rate", Do1Target::Rate(ZoneRateKind::Screened)),
    ("eps_nuc_rate", Do1Target::Rate(ZoneRateKind::EpsNuc)),
    ("eps_neu_rate", Do1Target::Rate(ZoneRateKind::EpsNeu)),
    ("abs_mag", Do1Target::Color),
    ("bc", Do1Target::Color),
    ("lum_band", Do1Target::Color),
    ("log_lum_band", Do1Target::Color),
    ("center", Do1Target::Nuclide(HistoryIsoQuery::Center)),
    ("surface", Do1Target::Nuclide(HistoryIsoQuery::Surface)),
    ("average", Do1Target::Nuclide(HistoryIsoQuery::Average)),
    ("total_mass", Do1Target::Nuclide(HistoryIsoQuery::TotalMass)),
    (
        "log_total_mass",
        Do1Target::Nuclide(HistoryIsoQuery::LogTotalMass),
    ),
    (
        "log_average",
        Do1Target::Nuclide(HistoryIsoQuery::LogAverage),
    ),
    ("log_center", Do1Target::Nuclide(HistoryIsoQuery::LogCenter)),
    (
        "log_surface",
        Do1Target::Nuclide(HistoryIsoQuery::LogSurface),
    ),
    (
        "max_eps_nuc_log_xa",
        Do1Target::Nuclide(HistoryIsoQuery::MaxEpsNucLog),
    ),
    (
        "cz_top_log_xa",
        Do1Target::Nuclide(HistoryIsoQuery::CzTopLog),
    ),
    ("cz_log_xa", Do1Target::Nuclide(HistoryIsoQuery::CzLog)),
    ("c_log_eps_burn", Do1Target::RatesCategory),
];

/// Next token for `do1_nuclide`, `do1_rates_category`, `do1_color`,
/// `do1_rate` and the region counts, which must be a name.
fn next_name(tz: &mut Tokenizer<'_>, after: &str) -> Result<String, StarError> {
    match tz.next_token() {
        Token::Name(s) => Ok(s),
        other => Err(StarError::InvalidInput(format!(
            "history_columns.list: expected a name after {after:?}, found \
             {other:?} (star/private/history_specs.f90:645-648)"
        ))),
    }
}

/// `read(string,fmt=*) cnt` with `1 <= cnt <= 1000`
/// (`star/private/history_specs.f90:340-344`).
fn region_count(string: &str, what: &str) -> Result<usize, StarError> {
    string
        .trim()
        .parse::<i64>()
        .ok()
        .filter(|n| (1..=1000).contains(n))
        .map(|n| n as usize)
        .ok_or_else(|| {
            StarError::InvalidInput(format!(
                "bad integer count for {what}: {string} \
                 (star/private/history_specs.f90:340-394)"
            ))
        })
}

/// `do1_history_spec` and the special cases of `add_history_columns`
/// (`star/private/history_specs.f90:322-394, 500-711`).
fn do1_history_spec(
    tz: &mut Tokenizer<'_>,
    string: &str,
    model: &StarModel,
    specs: &mut Vec<HistoryColumnSpec>,
) -> Result<(), StarError> {
    // History names come first (`:524-536`).
    let reg = history_registry();
    let id = do_get_history_id(reg, string);
    if id > 0 {
        let canon = reg.names[id - 1];
        let pair: Option<fn(usize) -> [HistoryColumnSpec; 2]> = match canon {
            "mixing_regions" => Some(|ii| {
                [
                    HistoryColumnSpec::MixType(ii),
                    HistoryColumnSpec::MixQtop(ii),
                ]
            }),
            "mix_relr_regions" => Some(|ii| {
                [
                    HistoryColumnSpec::MixRelrType(ii),
                    HistoryColumnSpec::MixRelrTop(ii),
                ]
            }),
            "burning_regions" => Some(|ii| {
                [
                    HistoryColumnSpec::BurnType(ii),
                    HistoryColumnSpec::BurnQtop(ii),
                ]
            }),
            "burn_relr_regions" => Some(|ii| {
                [
                    HistoryColumnSpec::BurnRelrType(ii),
                    HistoryColumnSpec::BurnRelrTop(ii),
                ]
            }),
            _ => None,
        };
        if let Some(pair) = pair {
            // `mixing_offset + ii` for `ii = 1..2*cnt`: a type and a top
            // per region (`:335-394`).
            let s = next_name(tz, canon)?;
            let cnt = region_count(&s, canon)?;
            for ii in 1..=cnt {
                for spec in pair(ii) {
                    push_unique_spec(specs, spec);
                }
            }
            return Ok(());
        }
        let Some(scalar) = match_scalar_column(canon) else {
            return Err(StarError::InvalidInput(format!(
                "history column {canon:?} has no evaluation in SPYRES"
            )));
        };
        push_unique_spec(specs, HistoryColumnSpec::Scalar(scalar));
        return Ok(());
    }
    // Reaction categories (`:537-541`).
    let cid = category_id(string);
    if cid > 0 {
        push_unique_spec(specs, HistoryColumnSpec::CategoryLuminosity(cid));
        return Ok(());
    }
    for &(name, target) in DO1_PREFIXES {
        if string == name {
            // `string value`, e.g. `total_mass c12` (`:621-624`).
        } else if string.len() > name.len()
            && string.starts_with(name)
            && string.as_bytes()[name.len()] == b'_'
        {
            // `string_value`, e.g. `total_mass_c12`: blank the last `_` of
            // the token at that position of the line and read on from byte
            // `len_trim(name)` of the line (`:625-632`). Upstream does this
            // on line positions, so the rewrite is only right for a name
            // that starts in column 1.
            let k = string.rfind('_').map_or(0, |p| p + 1);
            tz.blank_and_seek(k, name.len());
        } else {
            continue;
        }
        return do1_target(tz, name, target, model, specs);
    }
    Err(StarError::InvalidInput(format!(
        "bad history list name: {string} (star/private/history_specs.f90:606-608)"
    )))
}

/// `do1_rate`, `do1_color`, `do1_nuclide` and `do1_rates_category`
/// (`star/private/history_specs.f90:644-708`).
fn do1_target(
    tz: &mut Tokenizer<'_>,
    name: &str,
    target: Do1Target,
    model: &StarModel,
    specs: &mut Vec<HistoryColumnSpec>,
) -> Result<(), StarError> {
    let string = next_name(tz, name)?;
    match target {
        Do1Target::Rate(kind) => insert_one_rate(specs, kind, &string, model),
        // `get_bc_id_by_name` returns -1 in MESA 26.4.1
        // (`colors/public/colors_lib.f90:239-245`).
        Do1Target::Color => Err(StarError::InvalidInput(format!(
            "bad filter name: {string} (star/private/history_specs.f90:675-690)"
        ))),
        Do1Target::Nuclide(q) => insert_nuclide_spec(specs, q, &string),
        Do1Target::RatesCategory => {
            let cid = category_id(&string);
            if cid == 0 {
                return Err(StarError::InvalidInput(format!(
                    "bad rates category name: {string} \
                     (star/private/history_specs.f90:660-673)"
                )));
            }
            push_unique_spec(specs, HistoryColumnSpec::CenterLogEpsBurn(cid));
            Ok(())
        }
    }
}

/// Validates and loads the configured [`ColorsContext`] from
/// `model.controls.colors` when `use_colors = true` (`colors/public/colors_lib.f90`).
///
/// # Errors
/// Returns [`StarError::IoError`] if configured filter, Vega, or atmosphere
/// files are missing/unreadable, or [`StarError::InvalidInput`] if `&colors`
/// controls or table contents are invalid.
pub fn load_star_colors_context(
    model: &StarModel,
    case_dir: Option<&Path>,
) -> Result<Option<Arc<ColorsContext>>, StarError> {
    let cc = &model.controls.colors;
    if !cc.use_colors {
        return Ok(None);
    }
    // `colors` paths resolve against `const_def`'s `mesa_dir`
    // (`colors/private/colors_utils.f90:494`).
    let mesa_dir =
        crate::state::star_private_def::resolve_mesa_dir(&model.job.mesa_dir)?;
    let cfg = ColorsLoadConfig {
        mesa_dir: &mesa_dir,
        instrument: &cc.instrument,
        stellar_atm: &cc.stellar_atm,
        vega_sed: &cc.vega_sed,
        mag_system: &cc.mag_system,
        distance: cc.distance,
        z_over_x_ref: cc.z_over_x_ref,
        make_csv: cc.make_csv,
        sed_per_model: cc.sed_per_model,
        colors_results_directory: &cc.colors_results_directory,
    };
    let loaded = ColorsContext::load(&cfg, case_dir).map_err(|e| match e {
        ColorsError::IoError { .. } => StarError::IoError(e.to_string()),
        other => StarError::InvalidInput(other.to_string()),
    })?;
    Ok(Some(Arc::new(loaded)))
}

/// Resolves the active `history_columns.list` for `model` in `case_dir`
/// (`set_history_columns` in `star/private/history_specs.f90:108-120, 714-781`),
/// appending `&colors` photometry columns when `use_colors = true`
/// (`star/private/history.f90:262-303`).
pub fn resolve_star_history_columns(
    model: &StarModel,
    case_dir: Option<&Path>,
) -> Result<Vec<HistoryColumnSpec>, StarError> {
    // `star_set_history_columns(id, s% job% history_columns_file, ...)`
    // (`star/job/run_star_support.f90:1930`, `set_history_columns`).
    let files = ColumnsListFiles::new(
        model,
        case_dir,
        "history_columns.list",
        DEFAULT_STAR_HISTORY_COLUMNS_TEXT,
    );
    let mut specs = Vec::new();
    add_history_columns(
        &files,
        model,
        1,
        &model.job.history_columns_file,
        &mut specs,
    )?;

    if let Some(c_ctx) = load_star_colors_context(model, case_dir)? {
        specs.push(HistoryColumnSpec::ColorBolMag(Arc::clone(&c_ctx)));
        specs.push(HistoryColumnSpec::ColorBolFlux(Arc::clone(&c_ctx)));
        specs.push(HistoryColumnSpec::ColorInterpRad(Arc::clone(&c_ctx)));
        for idx in 0..c_ctx.filters.len() {
            specs.push(HistoryColumnSpec::ColorBand(Arc::clone(&c_ctx), idx));
        }
    }
    Ok(specs)
}

/// Returns the default 60 [`HistoryColumnSpec`] items of MESA `26.4.1`.
#[must_use]
pub fn default_star_history_specs() -> Vec<HistoryColumnSpec> {
    let dummy = StarModel::new(
        1,
        vec![1],
        crate::StarJobControls::default(),
        crate::StarControls::default(),
    );
    parse_star_history_columns(DEFAULT_STAR_HISTORY_COLUMNS_TEXT, None, &dummy)
        .expect("embedded default star history_columns.list is valid")
}
