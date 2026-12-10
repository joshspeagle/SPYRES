// SPDX-License-Identifier: GPL-3.0-or-later
//! Recursive `history_columns.list` parser and `&colors` context loader
//! (`add_history_columns` in `star/private/history_specs.f90:72-711`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spyres_chem::{category_id, NuclideCatalog};
use spyres_colors::{ColorsContext, ColorsError, ColorsLoadConfig};
use spyres_schema::strip_fortran_comment;

use super::specs::{
    HistoryColumnSpec, HistoryIsoQuery, DEFAULT_STAR_HISTORY_COLUMNS_TEXT,
    SUPPORTED_SCALAR_COLUMNS,
};
use crate::controls::StarError;
use crate::io::report::parse_quoted_include_arg;
use crate::state::model::StarModel;
use crate::state::zone_rates::ZoneRateKind;

const MAX_INCLUDE_LEVEL: usize = 20;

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

fn parse_quoted_token(raw: &str) -> Option<&str> {
    parse_quoted_include_arg(raw)
}

fn insert_nuclide_spec(
    specs: &mut Vec<HistoryColumnSpec>,
    q: HistoryIsoQuery,
    iso_raw: &str,
    line_no: usize,
) -> Result<(), StarError> {
    let cat = NuclideCatalog::builtin_ref();
    let trimmed = iso_raw.trim();
    let Some(cid) = cat.get_nuclide_index(trimmed) else {
        return Err(StarError::InvalidInput(format!(
            "history_columns.list line {line_no}: unknown nuclide {trimmed:?}"
        )));
    };
    let canon = cat
        .get_by_id(cid)
        .map_or_else(|| trimmed.to_ascii_lowercase(), |n| n.name.clone());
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

fn parse_iso_prefix_query(prefix: &str) -> Option<HistoryIsoQuery> {
    match prefix.to_ascii_lowercase().as_str() {
        "center" => Some(HistoryIsoQuery::Center),
        "surface" => Some(HistoryIsoQuery::Surface),
        "average" => Some(HistoryIsoQuery::Average),
        "total_mass" => Some(HistoryIsoQuery::TotalMass),
        "log_center" => Some(HistoryIsoQuery::LogCenter),
        "log_surface" => Some(HistoryIsoQuery::LogSurface),
        "log_average" => Some(HistoryIsoQuery::LogAverage),
        "log_total_mass" => Some(HistoryIsoQuery::LogTotalMass),
        "max_eps_nuc_log_xa" => Some(HistoryIsoQuery::MaxEpsNucLog),
        "cz_top_log_xa" => Some(HistoryIsoQuery::CzTopLog),
        "cz_log_xa" => Some(HistoryIsoQuery::CzLog),
        _ => None,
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

/// The single-rate column names of `do1_history_spec`
/// (`star/private/history_specs.f90:545-556`).
fn rate_prefix(low: &str) -> Option<(ZoneRateKind, &'static str)> {
    match low {
        "raw_rate" => Some((ZoneRateKind::Raw, "raw_rate")),
        "screened_rate" => Some((ZoneRateKind::Screened, "screened_rate")),
        "eps_nuc_rate" => Some((ZoneRateKind::EpsNuc, "eps_nuc_rate")),
        "eps_neu_rate" => Some((ZoneRateKind::EpsNeu, "eps_neu_rate")),
        _ => None,
    }
}

/// `do1` for a `<rate prefix>_<...>` name
/// (`star/private/history_specs.f90:613-638`): the last `_` of the name is
/// blanked and `do1_rate` reads the next name token after the prefix.
fn underscore_rate_column(tok: &str) -> Option<(ZoneRateKind, String)> {
    let low = tok.to_ascii_lowercase();
    ["raw_rate", "screened_rate", "eps_nuc_rate", "eps_neu_rate"]
        .iter()
        .find_map(|p| {
            low.strip_prefix(p)?.strip_prefix('_')?;
            let mut buf = tok[p.len()..].to_owned();
            let last = buf.rfind('_')?;
            buf.replace_range(last..=last, " ");
            let rxn = buf.split_whitespace().next()?.to_owned();
            Some((rate_prefix(p)?.0, rxn))
        })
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
    line_no: usize,
) -> Result<(), StarError> {
    let g = crate::micro::micro::resolve_model_net(model)?;
    let Some(i) = g.reaction_index_by_name(rxn) else {
        return Err(StarError::InvalidInput(format!(
            "history_columns.list line {line_no}: bad reaction name {rxn:?} \
             (star/private/history_specs.f90:699-707; #169)"
        )));
    };
    let name = g.reactions[i - 1].name.trim().to_owned();
    push_unique_spec(specs, HistoryColumnSpec::Rate(kind, i, name));
    Ok(())
}


/// Parses `history_columns.list` text recursively (supporting `include '...'`
/// and `include ''`) into deduplicated [`HistoryColumnSpec`] entries
/// (`add_history_columns` in `star/private/history_specs.f90:72-711`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on unknown/unported column names, bad
/// region counts, or excessive include nesting, and [`StarError::IoError`] if an
/// included file cannot be opened.
pub fn parse_star_history_columns(
    text: &str,
    base_dir: Option<&Path>,
    model: &StarModel,
) -> Result<Vec<HistoryColumnSpec>, StarError> {
    let mut specs = Vec::new();
    parse_history_columns_inner(text, base_dir, model, 1, &mut specs)?;
    if specs.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "history_columns.list produced zero active columns",
        )));
    }
    Ok(specs)
}

fn parse_history_columns_inner(
    text: &str,
    base_dir: Option<&Path>,
    model: &StarModel,
    level: usize,
    specs: &mut Vec<HistoryColumnSpec>,
) -> Result<(), StarError> {
    if level > MAX_INCLUDE_LEVEL {
        return Err(StarError::InvalidInput(format!(
            "history_columns.list exceeded max include depth ({MAX_INCLUDE_LEVEL})"
        )));
    }
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let (code, _) = strip_fortran_comment(raw_line);
        if code.is_empty() {
            continue;
        }
        if let Some(rest) = code.strip_prefix("include") {
            if rest.is_empty()
                || rest.starts_with(char::is_whitespace)
                || rest.starts_with(['\'', '"'])
            {
                let Some(inc_target) = parse_quoted_token(rest) else {
                    return Err(StarError::InvalidInput(format!(
                        "history_columns.list line {line_no}: malformed include directive {code:?}"
                    )));
                };
                if inc_target.trim().is_empty() {
                    parse_history_columns_inner(
                        DEFAULT_STAR_HISTORY_COLUMNS_TEXT,
                        base_dir,
                        model,
                        level + 1,
                        specs,
                    )?;
                } else {
                    let inc_path = match base_dir {
                        Some(d) => d.join(inc_target.trim()),
                        None => PathBuf::from(inc_target.trim()),
                    };
                    let inc_text =
                        fs::read_to_string(&inc_path).map_err(|e| {
                            StarError::IoError(format!(
                            "failed to read included history columns {}: {e}",
                            inc_path.display()
                        ))
                        })?;
                    parse_history_columns_inner(
                        &inc_text,
                        inc_path.parent().or(base_dir),
                        model,
                        level + 1,
                        specs,
                    )?;
                }
                continue;
            }
        }

        let parts: Vec<&str> = code.split_whitespace().collect();
        if parts.len() == 1 {
            let tok = parts[0];
            let low = tok.to_ascii_lowercase();
            match low.as_str() {
                "add_center_abundances" => {
                    insert_all_active_abundances(
                        specs,
                        HistoryIsoQuery::Center,
                        model,
                    );
                    continue;
                }
                "add_surface_abundances" => {
                    insert_all_active_abundances(
                        specs,
                        HistoryIsoQuery::Surface,
                        model,
                    );
                    continue;
                }
                "add_average_abundances" => {
                    insert_all_active_abundances(
                        specs,
                        HistoryIsoQuery::Average,
                        model,
                    );
                    continue;
                }
                "add_total_mass" => {
                    insert_all_active_abundances(
                        specs,
                        HistoryIsoQuery::TotalMass,
                        model,
                    );
                    continue;
                }
                "add_log_center_abundances" => {
                    insert_all_active_abundances(
                        specs,
                        HistoryIsoQuery::LogCenter,
                        model,
                    );
                    continue;
                }
                "add_log_surface_abundances" => {
                    insert_all_active_abundances(
                        specs,
                        HistoryIsoQuery::LogSurface,
                        model,
                    );
                    continue;
                }
                "add_log_average_abundances" => {
                    insert_all_active_abundances(
                        specs,
                        HistoryIsoQuery::LogAverage,
                        model,
                    );
                    continue;
                }
                "add_log_total_mass" => {
                    insert_all_active_abundances(
                        specs,
                        HistoryIsoQuery::LogTotalMass,
                        model,
                    );
                    continue;
                }
                // MESA 26.4.1 `do_colors`
                // (`star/private/history_specs.f90:237-271, 456-469`) has the
                // legacy BC loop commented out (`! TODO. below is old module`),
                // so these four directives are valid 0-column no-ops.
                "add_bc" | "add_abs_mag" | "add_lum_band"
                | "add_log_lum_band" => {
                    continue;
                }
                _ => {}
            }

            if let Some(kind) = rate_add_directive(&low) {
                insert_all_rates(specs, kind, model)?;
                continue;
            }
            // 1. Exact scalar column match MUST precede `<prefix>_<iso>` check
            // (`history_specs.f90:526-538`).
            if let Some(canon_scalar) = match_scalar_column(tok) {
                push_unique_spec(
                    specs,
                    HistoryColumnSpec::Scalar(canon_scalar),
                );
                continue;
            }
            // 2. Reaction category match (`history_specs.f90:539-543`).
            let cid = category_id(&low);
            if cid > 0 {
                push_unique_spec(
                    specs,
                    HistoryColumnSpec::CategoryLuminosity(cid),
                );
                continue;
            }
            // `raw_rate_<rxn>` and the like (`do1`,
            // `star/private/history_specs.f90:546-556, 613-638`): the last `_`
            // becomes a blank and the reaction is the next name token after
            // the prefix, which for a reaction name with an underscore is not
            // the reaction name.
            if let Some((kind, rxn)) = underscore_rate_column(tok) {
                insert_one_rate(specs, kind, &rxn, model, line_no)?;
                continue;
            }
            // 3. Underscore-joined `<prefix>_<iso>` or `c_log_eps_burn_<cat>`
            // (`do1` in `history_specs.f90:613-640`).
            if let Some(cat_str) = low.strip_prefix("c_log_eps_burn_") {
                let c_id = category_id(cat_str);
                if c_id > 0 {
                    push_unique_spec(
                        specs,
                        HistoryColumnSpec::CenterLogEpsBurn(c_id),
                    );
                    continue;
                }
            }
            if let Some((prefix_part, iso_part)) = low.rsplit_once('_') {
                if let Some(q) = parse_iso_prefix_query(prefix_part) {
                    insert_nuclide_spec(specs, q, iso_part, line_no)?;
                    continue;
                }
            }
            return Err(StarError::InvalidInput(format!(
                "history_columns.list line {line_no}: unknown history column {tok:?}"
            )));
        }

        if parts.len() == 2 {
            let head = parts[0].to_ascii_lowercase();
            let arg = parts[1];
            if let Some((kind, _)) = rate_prefix(&head) {
                insert_one_rate(specs, kind, arg, model, line_no)?;
                continue;
            }
            match head.as_str() {
                "mixing_regions" | "mix_relr_regions" | "burning_regions"
                | "burn_relr_regions" => {
                    let cnt: usize = arg
                        .parse()
                        .ok()
                        .filter(|&n| (1..=1000).contains(&n))
                        .ok_or_else(|| {
                            StarError::InvalidInput(format!(
                                "history_columns.list line {line_no}: bad integer count {arg:?} for {head}"
                            ))
                        })?;
                    for ii in 1..=cnt {
                        match head.as_str() {
                            "mixing_regions" => {
                                push_unique_spec(
                                    specs,
                                    HistoryColumnSpec::MixType(ii),
                                );
                                push_unique_spec(
                                    specs,
                                    HistoryColumnSpec::MixQtop(ii),
                                );
                            }
                            "mix_relr_regions" => {
                                push_unique_spec(
                                    specs,
                                    HistoryColumnSpec::MixRelrType(ii),
                                );
                                push_unique_spec(
                                    specs,
                                    HistoryColumnSpec::MixRelrTop(ii),
                                );
                            }
                            "burning_regions" => {
                                push_unique_spec(
                                    specs,
                                    HistoryColumnSpec::BurnType(ii),
                                );
                                push_unique_spec(
                                    specs,
                                    HistoryColumnSpec::BurnQtop(ii),
                                );
                            }
                            _ => {
                                push_unique_spec(
                                    specs,
                                    HistoryColumnSpec::BurnRelrType(ii),
                                );
                                push_unique_spec(
                                    specs,
                                    HistoryColumnSpec::BurnRelrTop(ii),
                                );
                            }
                        }
                    }
                    continue;
                }
                "c_log_eps_burn" => {
                    let cid = category_id(&arg.to_ascii_lowercase());
                    if cid == 0 {
                        return Err(StarError::InvalidInput(format!(
                            "history_columns.list line {line_no}: unknown category {arg:?}"
                        )));
                    }
                    push_unique_spec(
                        specs,
                        HistoryColumnSpec::CenterLogEpsBurn(cid),
                    );
                    continue;
                }
                // Legacy individual colors columns have no filter lookup in
                // MESA 26.4.1 (`do1_color` at `star/private/history_specs.f90:675-690`,
                // where `colors/public/colors_lib.f90::get_bc_id_by_name` returns `-1`).
                "bc" | "abs_mag" | "lum_band" | "log_lum_band" => {
                    return Err(StarError::InvalidInput(format!(
                        "history_columns.list line {line_no}: legacy colors \
                         column '{head} {arg}' has no active filter table in \
                         MESA 26.4.1 (get_bc_id_by_name returns -1)"
                    )));
                }
                _ => {
                    if let Some(q) = parse_iso_prefix_query(&head) {
                        insert_nuclide_spec(specs, q, arg, line_no)?;
                        continue;
                    }
                }
            }
        }

        return Err(StarError::InvalidInput(format!(
            "history_columns.list line {line_no}: unsupported directive {code:?}"
        )));
    }
    Ok(())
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
    let cfg = ColorsLoadConfig {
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
    let requested = model.job.history_columns_file.trim();
    let mut specs = if !requested.is_empty() {
        let path = match case_dir {
            Some(d) => d.join(requested),
            None => PathBuf::from(requested),
        };
        let text = fs::read_to_string(&path).map_err(|e| {
            StarError::IoError(format!(
                "failed to open history_columns_file {}: {e}",
                path.display()
            ))
        })?;
        parse_star_history_columns(&text, path.parent().or(case_dir), model)?
    } else if let Some(local) = case_dir
        .map(|d| d.join("history_columns.list"))
        .filter(|p| p.is_file())
    {
        let text = fs::read_to_string(&local).map_err(|e| {
            StarError::IoError(format!(
                "failed to open {}: {e}",
                local.display()
            ))
        })?;
        parse_star_history_columns(&text, case_dir, model)?
    } else if let Some(mesa_dir) =
        crate::controls::star_job::resolve_star_mesa_dir(
            &model.job.mesa_dir,
            case_dir,
        )
    {
        let default_list = mesa_dir
            .join("star")
            .join("defaults")
            .join("history_columns.list");
        let text = fs::read_to_string(&default_list).map_err(|e| {
            StarError::IoError(format!(
                "failed to open history_columns.list {}: {e}",
                default_list.display()
            ))
        })?;
        parse_star_history_columns(&text, default_list.parent(), model)?
    } else {
        parse_star_history_columns(
            DEFAULT_STAR_HISTORY_COLUMNS_TEXT,
            case_dir,
            model,
        )?
    };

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
