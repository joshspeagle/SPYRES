// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact replay of MESA `kap` calls against `spyres-kap` (`#1506`).
//!
//! Covers two built-in probe families declared in
//! `benchmarks/fortran_mesa/replay/probes.toml`:
//! - `KAP`: `kap_get` (`kap/public/kap_lib.f90:161-235`) through
//!   [`spyres_kap::kap_get`], configured from the run's `CONFIG KAP` line
//!   (`Kap_General_Info` plus `kap_def::aesopus_filename`).
//! - `KAP_EC`: `kap_get_elect_cond_opacity` (`kap/public/kap_lib.f90:238-267`)
//!   through [`spyres_kap::kap_get_elect_cond_opacity`], configured from
//!   `CONFIG KAP_EC`.

use spyres_kap::{
    kap_get, kap_get_elect_cond_opacity, loader::kap_tables, KapCoOption,
    KapConfig, KapError, KapLowTOption, KapOption, NUM_KAP_FRACS,
};

use crate::compare::CallDiff;
use crate::record::{FieldType, FormatError, Record, Value};
use crate::registry::{KernelHandler, ReplayRegistry};
use crate::spec::{
    ConfigFieldSpec, ConfigMap, ConfigSpec, ElementLabels, FamilyKind,
    FamilySpec, DEFAULT_KEY_FIELDS,
};
use crate::turb::Replayed;

/// Wire schema of a `KAP` capture record, matching `probes.toml`.
pub const KAP_SCHEMA: &str = "\
site:i id:i model:i solver_iter:i k:i \
chem_id:iv xa:v logRho:r logT:r lnfree_e:r d_lnfree_e_dlnRho:r \
d_lnfree_e_dlnT:r eta:r d_eta_dlnRho:r d_eta_dlnT:r out_kap_fracs:v \
out_kap:r out_dlnkap_dlnRho:r out_dlnkap_dlnT:r out_dlnkap_dxa:v out_ierr:i";

/// Wire schema of a `KAP_EC` capture record, matching `probes.toml`.
pub const KAP_EC_SCHEMA: &str = "\
site:i id:i model:i solver_iter:i k:i \
zbar:r logRho:r logT:r out_kap:r out_dlnkap_dlnRho:r out_dlnkap_dlnT:r \
out_ierr:i";

/// Ordered element names of `kap_fracs` (`kap/public/kap_def.f90`).
pub const KAP_FRAC_NAMES: [&str; NUM_KAP_FRACS] =
    ["lowT", "highT", "Type2", "Compton"];

/// Declarative controls of the `CONFIG KAP` line.
pub const KAP_CONFIG_ENTRIES: &[(&str, FieldType, Option<usize>)] = &[
    ("Zbase", FieldType::Real, None),
    ("kap_option", FieldType::Str, None),
    ("kap_CO_option", FieldType::Str, None),
    ("kap_lowT_option", FieldType::Str, None),
    ("aesopus_filename", FieldType::Str, None),
    ("kap_blend_logT_upper_bdy", FieldType::Real, None),
    ("kap_blend_logT_lower_bdy", FieldType::Real, None),
    ("cubic_interpolation_in_X", FieldType::Logical, None),
    ("cubic_interpolation_in_Z", FieldType::Logical, None),
    ("include_electron_conduction", FieldType::Logical, None),
    ("use_blouin_conductive_opacities", FieldType::Logical, None),
    ("use_Zbase_for_Type1", FieldType::Logical, None),
    ("use_Type2_opacities", FieldType::Logical, None),
    ("kap_Type2_full_off_X", FieldType::Real, None),
    ("kap_Type2_full_on_X", FieldType::Real, None),
    ("kap_Type2_full_off_dZ", FieldType::Real, None),
    ("kap_Type2_full_on_dZ", FieldType::Real, None),
    ("logT_Compton_blend_hi", FieldType::Real, None),
    ("logR_Compton_blend_lo", FieldType::Real, None),
    ("show_info", FieldType::Logical, None),
    ("dbg", FieldType::Logical, None),
    ("use_other_elect_cond_opacity", FieldType::Logical, None),
    ("use_other_compton_opacity", FieldType::Logical, None),
    ("use_other_radiative_opacity", FieldType::Logical, None),
    ("kap_ctrl", FieldType::Real, Some(10)),
    ("kap_integer_ctrl", FieldType::Int, Some(10)),
    ("kap_logical_ctrl", FieldType::Logical, Some(10)),
    ("kap_character_ctrl", FieldType::Str, Some(10)),
];

/// Declarative controls of the `CONFIG KAP_EC` line.
pub const KAP_EC_CONFIG_ENTRIES: &[(&str, FieldType, Option<usize>)] =
    &[("use_blouin_conductive_opacities", FieldType::Logical, None)];

fn config_spec_from_entries(
    entries: &[(&str, FieldType, Option<usize>)],
) -> ConfigSpec {
    ConfigSpec {
        fields: entries
            .iter()
            .map(|&(name, ty, count)| ConfigFieldSpec {
                name: name.to_string(),
                ty,
                count,
            })
            .collect(),
    }
}

/// Declarative `CONFIG KAP` control specification.
#[must_use]
pub fn kap_config_spec() -> ConfigSpec {
    config_spec_from_entries(KAP_CONFIG_ENTRIES)
}

/// Declarative `CONFIG KAP_EC` control specification.
#[must_use]
pub fn kap_ec_config_spec() -> ConfigSpec {
    config_spec_from_entries(KAP_EC_CONFIG_ENTRIES)
}

/// Declarative specification of the built-in `KAP` record family.
///
/// # Panics
/// Never panics unless the compile-time `KAP_SCHEMA` constant is invalid.
#[must_use]
pub fn kap_spec() -> FamilySpec {
    let mut spec = FamilySpec::from_schema_str(
        "KAP",
        FamilyKind::Kernel,
        1,
        KAP_SCHEMA,
        DEFAULT_KEY_FIELDS.iter().map(ToString::to_string).collect(),
        None,
    )
    .expect("built-in KAP_SCHEMA is valid");
    spec.element_labels.insert(
        "kap_fracs".into(),
        ElementLabels::Named(
            KAP_FRAC_NAMES.iter().map(ToString::to_string).collect(),
        ),
    );
    spec.element_labels.insert(
        "dlnkap_dxa".into(),
        ElementLabels::Grouped {
            groups: vec!["dlnkap_dxa".to_string()],
            group_label: "species".to_string(),
        },
    );
    spec.config = Some(kap_config_spec());
    spec
}

/// Declarative specification of the built-in `KAP_EC` record family.
///
/// # Panics
/// Never panics unless the compile-time `KAP_EC_SCHEMA` constant is invalid.
#[must_use]
pub fn kap_ec_spec() -> FamilySpec {
    let mut spec = FamilySpec::from_schema_str(
        "KAP_EC",
        FamilyKind::Kernel,
        1,
        KAP_EC_SCHEMA,
        DEFAULT_KEY_FIELDS.iter().map(ToString::to_string).collect(),
        None,
    )
    .expect("built-in KAP_EC_SCHEMA is valid");
    spec.config = Some(kap_ec_config_spec());
    spec
}

/// Registers the built-in `KAP` and `KAP_EC` kernel handlers on `reg`.
pub(crate) fn register_builtin(reg: &mut ReplayRegistry) {
    reg.register_kernel("KAP", Box::new(KapHandler::default()));
    reg.register_kernel("KAP_EC", Box::new(KapEcHandler::default()));
}

#[derive(Default)]
struct KapHandler {
    cfg: Option<KapConfig>,
    mesa_compton_bounds: Option<(f64, f64)>,
    compton_bounds_err: Option<String>,
}

impl KernelHandler for KapHandler {
    fn configure(&mut self, cfg: &ConfigMap) -> Result<(), FormatError> {
        let parsed = kap_config_from_map(cfg)?;
        let hi = cfg.real("logT_Compton_blend_hi")?;
        let lo = cfg.real("logR_Compton_blend_lo")?;
        self.cfg = Some(parsed);
        self.mesa_compton_bounds = Some((hi, lo));
        self.compton_bounds_err = None;
        Ok(())
    }

    fn replay(
        &mut self,
        rec: &Record,
        _spec: &FamilySpec,
    ) -> Result<Replayed, FormatError> {
        let cfg = self.cfg.as_ref().ok_or_else(|| {
            FormatError(format!(
                "line {}: KAP record before any CONFIG KAP line",
                rec.line
            ))
        })?;
        if self.compton_bounds_err.is_none() {
            if let Some((mesa_t_hi, mesa_r_lo)) = self.mesa_compton_bounds {
                match kap_tables().and_then(|t| t.compton_blend_bounds(cfg)) {
                    Ok((flex_t_hi, flex_r_lo)) => {
                        if flex_t_hi.to_bits() != mesa_t_hi.to_bits()
                            || flex_r_lo.to_bits() != mesa_r_lo.to_bits()
                        {
                            self.compton_bounds_err = Some(format!(
                                "logT_Compton_blend_hi MESA={:016X} SPYRES={:016X}, \
                                 logR_Compton_blend_lo MESA={:016X} SPYRES={:016X}",
                                mesa_t_hi.to_bits(),
                                flex_t_hi.to_bits(),
                                mesa_r_lo.to_bits(),
                                flex_r_lo.to_bits()
                            ));
                        } else {
                            self.compton_bounds_err = Some(String::new());
                        }
                    }
                    Err(e) => {
                        self.compton_bounds_err =
                            Some(format!("kap_tables: {e}"));
                    }
                }
            }
        }
        let mut out = replay_kap(rec, cfg)?;
        if let Some(err) = self.compton_bounds_err.as_deref() {
            if !err.is_empty() {
                if let Replayed::Compared(ref mut diff) = out {
                    diff.discrete("CONFIG.compton_bounds", &"exact", &err);
                }
            }
        }
        Ok(out)
    }
}

#[derive(Default)]
struct KapEcHandler {
    cfg: Option<KapConfig>,
}

impl KernelHandler for KapEcHandler {
    fn configure(&mut self, cfg: &ConfigMap) -> Result<(), FormatError> {
        self.cfg = Some(kap_ec_config_from_map(cfg)?);
        Ok(())
    }

    fn replay(
        &mut self,
        rec: &Record,
        _spec: &FamilySpec,
    ) -> Result<Replayed, FormatError> {
        let cfg = self.cfg.as_ref().ok_or_else(|| {
            FormatError(format!(
                "line {}: KAP_EC record before any CONFIG KAP_EC line",
                rec.line
            ))
        })?;
        replay_kap_ec(rec, cfg)
    }
}

/// Builds the [`KapConfig`] of a `CONFIG KAP` line (`name=value` tokens).
///
/// # Errors
/// Returns [`FormatError`] on missing/malformed controls or when an
/// unimplemented MESA hook (`use_other_*`) or unknown table prefix is enabled.
pub fn kap_config_from_config(
    tokens: &[&str],
) -> Result<KapConfig, FormatError> {
    let c = kap_config_spec().parse_tokens("KAP", tokens.iter().copied())?;
    kap_config_from_map(&c)
}

/// Builds a [`KapConfig`] from a validated `CONFIG KAP` [`ConfigMap`].
///
/// # Errors
/// Returns [`FormatError`] when a required control is invalid or enables a
/// feature this replay cannot run (`use_other_*` hooks or unknown table
/// prefix).
pub fn kap_config_from_map(c: &ConfigMap) -> Result<KapConfig, FormatError> {
    for flag in [
        "use_other_elect_cond_opacity",
        "use_other_compton_opacity",
        "use_other_radiative_opacity",
    ] {
        if c.logical(flag)? {
            return Err(c.unsupported(
                flag,
                "T",
                "user kap hooks are run-specific Fortran code",
            ));
        }
    }
    let _ = c.logical("show_info")?;
    let _ = c.logical("dbg")?;
    let _ = c.real("logT_Compton_blend_hi")?;
    let _ = c.real("logR_Compton_blend_lo")?;

    let mut cfg = KapConfig {
        zbase: c.real("Zbase")?,
        kap_option: {
            let s = c.string("kap_option")?;
            KapOption::from_prefix(&s)
                .map_err(|e| c.unsupported("kap_option", &s, &e.to_string()))?
        },
        kap_co_option: {
            let s = c.string("kap_CO_option")?;
            KapCoOption::from_prefix(&s).map_err(|e| {
                c.unsupported("kap_CO_option", &s, &e.to_string())
            })?
        },
        kap_low_t_option: {
            let s = c.string("kap_lowT_option")?;
            KapLowTOption::from_prefix(&s).map_err(|e| {
                c.unsupported("kap_lowT_option", &s, &e.to_string())
            })?
        },
        aesopus_filename: c.string("aesopus_filename")?,
        kap_blend_log_t_upper_bdy: c.real("kap_blend_logT_upper_bdy")?,
        kap_blend_log_t_lower_bdy: c.real("kap_blend_logT_lower_bdy")?,
        cubic_interpolation_in_x: c.logical("cubic_interpolation_in_X")?,
        cubic_interpolation_in_z: c.logical("cubic_interpolation_in_Z")?,
        include_electron_conduction: c
            .logical("include_electron_conduction")?,
        use_blouin_conductive_opacities: c
            .logical("use_blouin_conductive_opacities")?,
        use_zbase_for_type1: c.logical("use_Zbase_for_Type1")?,
        use_type2_opacities: c.logical("use_Type2_opacities")?,
        kap_type2_full_off_x: c.real("kap_Type2_full_off_X")?,
        kap_type2_full_on_x: c.real("kap_Type2_full_on_X")?,
        kap_type2_full_off_dz: c.real("kap_Type2_full_off_dZ")?,
        kap_type2_full_on_dz: c.real("kap_Type2_full_on_dZ")?,
        ..KapConfig::default()
    };
    for i in 0..10 {
        cfg.kap_ctrl[i] = c.real(&format!("kap_ctrl({})", i + 1))?;
        cfg.kap_integer_ctrl[i] =
            c.int(&format!("kap_integer_ctrl({})", i + 1))?;
        cfg.kap_logical_ctrl[i] =
            c.logical(&format!("kap_logical_ctrl({})", i + 1))?;
        cfg.kap_character_ctrl[i] =
            c.string(&format!("kap_character_ctrl({})", i + 1))?;
    }
    Ok(cfg)
}

/// Builds a [`KapConfig`] from a validated `CONFIG KAP_EC` [`ConfigMap`].
///
/// # Errors
/// Returns [`FormatError`] when `use_blouin_conductive_opacities` is missing
/// or mistyped.
pub fn kap_ec_config_from_map(c: &ConfigMap) -> Result<KapConfig, FormatError> {
    Ok(KapConfig {
        use_blouin_conductive_opacities: c
            .logical("use_blouin_conductive_opacities")?,
        ..KapConfig::default()
    })
}

fn vec_field<'r>(
    rec: &'r Record,
    name: &str,
) -> Result<&'r [f64], FormatError> {
    match rec.value(name) {
        Some(Value::Vec(v)) => Ok(v),
        Some(_) => Err(FormatError(format!(
            "line {}: field `{name}` is not a vector",
            rec.line
        ))),
        None => {
            Err(FormatError(format!("line {}: no field `{name}`", rec.line)))
        }
    }
}

/// Report name of element `i` (0-based) of a `KAP` result vector.
#[must_use]
pub fn element_name(field: &str, i: usize) -> String {
    let base = field
        .strip_prefix("out_")
        .or_else(|| field.strip_prefix("out "))
        .unwrap_or(field);
    match base {
        "kap_fracs" => KAP_FRAC_NAMES.get(i).map_or_else(
            || format!("{field}({})", i + 1),
            |n| format!("{field}({n})"),
        ),
        "dlnkap_dxa" => format!("{field}(dlnkap_dxa, species {})", i + 1),
        _ => format!("{field}({})", i + 1),
    }
}

fn compare_vec(diff: &mut CallDiff, field: &str, mesa: &[f64], flex: &[f64]) {
    if mesa.len() != flex.len() {
        diff.discrete(&format!("{field} length"), &mesa.len(), &flex.len());
        return;
    }
    diff.real_vec(field, mesa, flex, element_name);
}

/// Returns `true` when `err` belongs to an upstream evaluation failure mode
/// (`OutOfBounds`, `InvalidComposition`, or `NumericalFailure`) rather than a
/// table loading, missing slice, or invalid option configuration failure.
#[must_use]
pub const fn is_eval_kap_error(err: &KapError) -> bool {
    matches!(
        err,
        KapError::OutOfBounds(_)
            | KapError::InvalidComposition(_)
            | KapError::NumericalFailure(_)
    )
}

fn record_kap_err_diff(diff: &mut CallDiff, mesa_ierr: i64, err: &KapError) {
    if mesa_ierr == 0 {
        diff.discrete("ierr", "0", format!("error: {err}").as_str());
    } else if !is_eval_kap_error(err) {
        diff.discrete(
            "ierr",
            mesa_ierr.to_string().as_str(),
            format!("unexpected error class: {err}").as_str(),
        );
    }
}

/// Replays one `KAP` record with the configuration of the run's `CONFIG KAP`
/// line.
///
/// On a failed call (either side), only `ierr` is compared: upstream leaves
/// output arguments undefined on `ierr /= 0`.
///
/// # Errors
/// Returns [`FormatError`] when a required field is missing, mistyped, or has
/// mismatched `chem_id` / `xa` lengths.
pub fn replay_kap(
    rec: &Record,
    cfg: &KapConfig,
) -> Result<Replayed, FormatError> {
    let raw_chem_id = rec.int_vec("chem_id")?;
    let mut chem_id = Vec::with_capacity(raw_chem_id.len());
    for &cid in raw_chem_id {
        let id = usize::try_from(cid).map_err(|_| {
            FormatError(format!("line {}: negative chem_id {cid}", rec.line))
        })?;
        chem_id.push(id);
    }
    let xa = vec_field(rec, "xa")?;
    if xa.len() != chem_id.len() {
        return Err(FormatError(format!(
            "line {}: {} mass fractions for {} species",
            rec.line,
            xa.len(),
            chem_id.len()
        )));
    }
    let log_rho = rec.real("logRho")?;
    let log_t = rec.real("logT")?;
    let lnfree_e = rec.real("lnfree_e")?;
    let d_lnfree_e_dln_rho = rec.real("d_lnfree_e_dlnRho")?;
    let d_lnfree_e_dln_t = rec.real("d_lnfree_e_dlnT")?;
    let eta = rec.real("eta")?;
    let d_eta_dln_rho = rec.real("d_eta_dlnRho")?;
    let d_eta_dln_t = rec.real("d_eta_dlnT")?;
    let mesa_ierr = rec.int("out_ierr")?;

    let mut diff = CallDiff::default();
    match kap_get(
        cfg,
        &chem_id,
        xa,
        log_rho,
        log_t,
        lnfree_e,
        d_lnfree_e_dln_rho,
        d_lnfree_e_dln_t,
        eta,
        d_eta_dln_rho,
        d_eta_dln_t,
    ) {
        Ok(out) => {
            diff.discrete("ierr", &mesa_ierr, &0);
            if mesa_ierr != 0 {
                return Ok(Replayed::Compared(diff));
            }
            compare_vec(
                &mut diff,
                "out_kap_fracs",
                vec_field(rec, "out_kap_fracs")?,
                &out.kap_fracs,
            );
            diff.real("out_kap", rec.real("out_kap")?, out.kap);
            diff.real(
                "out_dlnkap_dlnRho",
                rec.real("out_dlnkap_dlnRho")?,
                out.dlnkap_dln_rho,
            );
            diff.real(
                "out_dlnkap_dlnT",
                rec.real("out_dlnkap_dlnT")?,
                out.dlnkap_dln_t,
            );
            let zero_dxa = vec![0.0_f64; xa.len()];
            compare_vec(
                &mut diff,
                "out_dlnkap_dxa",
                vec_field(rec, "out_dlnkap_dxa")?,
                &zero_dxa,
            );
        }
        Err(e) => {
            record_kap_err_diff(&mut diff, mesa_ierr, &e);
        }
    }
    Ok(Replayed::Compared(diff))
}

/// Replays one `KAP_EC` record with the configuration of the run's
/// `CONFIG KAP_EC` line.
///
/// # Errors
/// Returns [`FormatError`] when a required field is missing or mistyped.
pub fn replay_kap_ec(
    rec: &Record,
    cfg: &KapConfig,
) -> Result<Replayed, FormatError> {
    let zbar = rec.real("zbar")?;
    let log_rho = rec.real("logRho")?;
    let log_t = rec.real("logT")?;
    let mesa_ierr = rec.int("out_ierr")?;

    let mut diff = CallDiff::default();
    match kap_get_elect_cond_opacity(cfg, zbar, log_rho, log_t) {
        Ok((kap, dlnkap_dln_rho, dlnkap_dln_t)) => {
            diff.discrete("ierr", &mesa_ierr, &0);
            if mesa_ierr != 0 {
                return Ok(Replayed::Compared(diff));
            }
            diff.real("out_kap", rec.real("out_kap")?, kap);
            diff.real(
                "out_dlnkap_dlnRho",
                rec.real("out_dlnkap_dlnRho")?,
                dlnkap_dln_rho,
            );
            diff.real(
                "out_dlnkap_dlnT",
                rec.real("out_dlnkap_dlnT")?,
                dlnkap_dln_t,
            );
        }
        Err(e) => {
            record_kap_err_diff(&mut diff, mesa_ierr, &e);
        }
    }
    Ok(Replayed::Compared(diff))
}
