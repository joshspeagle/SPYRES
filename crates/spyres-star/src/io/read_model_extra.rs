// SPDX-License-Identifier: GPL-3.0-or-later
//! Saved `.mod` property and scalar header readers from
//! `star/private/read_model.f90`.
//!
//! Unwired Wave 1 (`star__io`) verbatim ports of:
//! - [`do_read_saved_model_number`] (`star/private/read_model.f90:673-693`)
//! - [`do_read_saved_model_properties`] (`star/private/read_model.f90:696-742`)
//! - [`do_read_net_name`] (`star/private/read_model.f90:745-764`)
//! - [`do_read_saved_model_age`] (`star/private/read_model.f90:767-788`)

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::controls::StarError;
use crate::init::zams::parse_fortran_f64;

/// Saved model header properties parsed by [`do_read_saved_model_properties`]
/// (`star/private/read_model.f90:696-742, 791-845`).
///
/// Mirrors upstream `intent(inout)` semantics: fields whose keywords are absent
/// from the file header retain their incoming values.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SavedModelProperties {
    /// Reaction network filename (`net_name`).
    pub net_name: String,
    /// Number of isotopes (`species`).
    pub species: i64,
    /// Number of radial zones (`n_shells`).
    pub n_shells: i64,
    /// Creation date stamp `YYYYMMDD` (`year_month_day_when_created`).
    pub year_month_day_when_created: i64,
    /// Stellar mass in $M_\odot$ (`M/Msun`).
    pub m_div_msun: f64,
    /// Initial metallicity (`initial_z`).
    pub initial_z: f64,
    /// Local header `initial_y` parsed by `read_properties` (`read_model.f90:716, 823`).
    pub initial_y: f64,
    /// Mixing-length parameter $\alpha_{\mathrm{MLT}}$ (`mixing_length_alpha`).
    pub mixing_length_alpha: f64,
    /// Model step counter (`model_number`).
    pub model_number: i64,
    /// Stellar age in years (`star_age`).
    pub star_age: f64,
    /// Outer boundary optical depth factor (`tau_factor`).
    pub tau_factor: f64,
    /// Effective temperature in K (`Teff`).
    pub teff: f64,
    /// Total nuclear burning luminosity in $L_\odot$ (`power_nuc_burn`).
    pub power_nuc_burn: f64,
    /// H-burning luminosity in $L_\odot$ (`power_h_burn`).
    pub power_h_burn: f64,
    /// He-burning luminosity in $L_\odot$ (`power_he_burn`).
    pub power_he_burn: f64,
    /// Metal-burning luminosity in $L_\odot$ (`power_z_burn`).
    pub power_z_burn: f64,
    /// Photodisintegration power in $L_\odot$ (`power_photo`).
    pub power_photo: f64,
    /// Surface temperature scale factor (`Tsurf_factor`).
    pub tsurf_factor: f64,
    /// Opacity multiplier (`opacity_factor`).
    pub opacity_factor: f64,
    /// Crystallized core mass coordinate (`crystal_core_boundary_mass`).
    pub crystal_core_boundary_mass: f64,
    /// Envelope mass $M_* - M_{\mathrm{center}}$ in grams (`xmstar`).
    pub xmstar: f64,
    /// Inner boundary radius in cm (`R_center`).
    pub r_center: f64,
    /// Inner boundary luminosity in $\mathrm{erg\,s^{-1}}$ (`L_center`).
    pub l_center: f64,
    /// Inner boundary radial velocity in $\mathrm{cm\,s^{-1}}$ (`v_center`).
    pub v_center: f64,
    /// Cumulative energy conservation error in erg (`cumulative_energy_error`).
    pub cumulative_energy_error: f64,
    /// Step retry counter (`num_retries`).
    pub num_retries: i64,
}

/// Matches leading-space-trimmed numeric property `key` in `.mod` header line `txt`
/// (`match_keyword`, `star/private/read_model.f90:848-866`).
pub(crate) fn match_keyword(key: &str, txt: &str, value: &mut f64) -> bool {
    let trimmed = txt.trim_start_matches(' ');
    let Some(rest) = trimmed.strip_prefix(key) else {
        return false;
    };
    if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
        return false;
    }
    let Some(token) = rest.split_whitespace().next() else {
        return false;
    };
    if let Ok(parsed) = parse_fortran_f64(token) {
        *value = parsed;
        true
    } else {
        false
    }
}

/// Matches leading-space-trimmed single-quoted string property `key` in `.mod`
/// header line `txt` (`match_keyword_for_string`,
/// `star/private/read_model.f90:869-915`).
pub(crate) fn match_keyword_for_string(
    key: &str,
    txt: &str,
    value: &mut String,
) -> bool {
    let trimmed = txt.trim_start_matches(' ');
    let Some(rest) = trimmed.strip_prefix(key) else {
        return false;
    };
    if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
        return false;
    }
    let after_spaces = rest.trim_start_matches(' ');
    let Some(quoted) = after_spaces.strip_prefix('\'') else {
        return false;
    };
    let end = quoted.find('\'').unwrap_or(quoted.len());
    value.clear();
    value.push_str(&quoted[..end]);
    true
}

/// Applies one `.mod` header property line to `props`
/// (`read_properties`, `star/private/read_model.f90:816-844`).
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn parse_property_line(
    rec: &str,
    props: &mut SavedModelProperties,
) -> bool {
    let mut tmp = 0.0_f64;
    if match_keyword_for_string("net_name", rec, &mut props.net_name) {
        return true;
    }
    if match_keyword("species", rec, &mut tmp) {
        props.species = tmp as i64;
        return true;
    }
    if match_keyword("n_shells", rec, &mut tmp) {
        props.n_shells = tmp as i64;
        return true;
    }
    if match_keyword("model_number", rec, &mut tmp) {
        props.model_number = tmp as i64;
        return true;
    }
    if match_keyword("M/Msun", rec, &mut props.m_div_msun)
        || match_keyword("star_age", rec, &mut props.star_age)
        || match_keyword("initial_z", rec, &mut props.initial_z)
        || match_keyword("initial_y", rec, &mut props.initial_y)
        || match_keyword(
            "mixing_length_alpha",
            rec,
            &mut props.mixing_length_alpha,
        )
        || match_keyword("tau_factor", rec, &mut props.tau_factor)
        || match_keyword("Teff", rec, &mut props.teff)
        || match_keyword("power_nuc_burn", rec, &mut props.power_nuc_burn)
        || match_keyword("power_h_burn", rec, &mut props.power_h_burn)
        || match_keyword("power_he_burn", rec, &mut props.power_he_burn)
        || match_keyword("power_z_burn", rec, &mut props.power_z_burn)
        || match_keyword("power_photo", rec, &mut props.power_photo)
        || match_keyword("Tsurf_factor", rec, &mut props.tsurf_factor)
        || match_keyword("opacity_factor", rec, &mut props.opacity_factor)
        || match_keyword(
            "crystal_core_boundary_mass",
            rec,
            &mut props.crystal_core_boundary_mass,
        )
        || match_keyword("xmstar", rec, &mut props.xmstar)
        || match_keyword("R_center", rec, &mut props.r_center)
        || match_keyword("L_center", rec, &mut props.l_center)
        || match_keyword("v_center", rec, &mut props.v_center)
        || match_keyword(
            "cumulative_energy_error",
            rec,
            &mut props.cumulative_energy_error,
        )
    {
        return true;
    }
    if match_keyword("year_month_day_when_created", rec, &mut tmp) {
        props.year_month_day_when_created = tmp as i64;
        return true;
    }
    if match_keyword("tau_photosphere", rec, &mut tmp) {
        return true;
    }
    if match_keyword("num_retries", rec, &mut tmp) {
        props.num_retries = tmp as i64;
        return true;
    }
    false
}

#[allow(clippy::cast_possible_truncation)]
fn read_properties_from_reader<R: BufRead>(
    mut reader: R,
    props: &mut SavedModelProperties,
) -> Result<(), StarError> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| {
            StarError::IoError(format!(
                "read_properties: failed reading header line: {e} \
                 (star/private/read_model.f90:813)"
            ))
        })?;
        if n == 0 {
            return Err(StarError::IoError(String::from(
                "read_properties: unexpected EOF before blank terminator line \
                 (star/private/read_model.f90:813-815)",
            )));
        }
        let rec = line.trim_end_matches(['\r', '\n']);
        if rec.trim_end_matches(' ').is_empty() {
            return Ok(());
        }
        let _ = parse_property_line(rec, props);
    }
}

/// Reads the header keyword block of a saved `.mod` file after skipping its two
/// leading lines (`do_read_saved_model_properties`,
/// `star/private/read_model.f90:696-742`).
///
/// # Errors
/// Returns [`StarError::IoError`] if `path` cannot be opened, contains fewer
/// than two leading records, or reaches EOF before the blank property-block
/// terminator.
pub fn do_read_saved_model_properties(
    path: &Path,
    props: &mut SavedModelProperties,
) -> Result<(), StarError> {
    let file = File::open(path).map_err(|e| {
        StarError::IoError(format!(
            "failed to open {}: {e} (star/private/read_model.f90:718-722)",
            path.display()
        ))
    })?;
    let mut reader = BufReader::new(file);
    let mut skipped = String::new();
    for line_no in 1..=2 {
        skipped.clear();
        let n = reader.read_line(&mut skipped).map_err(|e| {
            StarError::IoError(format!(
                "do_read_saved_model_properties: failed skipping line \
                 {line_no}: {e} (star/private/read_model.f90:723-732)"
            ))
        })?;
        if n == 0 {
            return Err(StarError::IoError(format!(
                "do_read_saved_model_properties: unexpected EOF at line \
                 {line_no} of {} (star/private/read_model.f90:723-732)",
                path.display()
            )));
        }
    }
    read_properties_from_reader(reader, props)
}

/// Reads `model_number` from the property header of a saved `.mod` file
/// (`do_read_saved_model_number`, `star/private/read_model.f90:673-693`).
///
/// # Errors
/// Propagates I/O and malformed-header errors from
/// [`do_read_saved_model_properties`].
pub fn do_read_saved_model_number(
    path: &Path,
    model_number: &mut i64,
) -> Result<(), StarError> {
    let mut props = SavedModelProperties {
        model_number: *model_number,
        ..SavedModelProperties::default()
    };
    do_read_saved_model_properties(path, &mut props)?;
    *model_number = props.model_number;
    Ok(())
}

/// Reads `net_name` directly from the current stream position of an opened
/// `.mod` property block (`do_read_net_name`,
/// `star/private/read_model.f90:745-764`).
///
/// # Errors
/// Propagates I/O and premature-EOF errors from property parsing.
pub fn do_read_net_name<R: BufRead>(
    reader: R,
    net_name: &mut String,
) -> Result<(), StarError> {
    let mut props = SavedModelProperties {
        net_name: net_name.clone(),
        ..SavedModelProperties::default()
    };
    read_properties_from_reader(reader, &mut props)?;
    *net_name = props.net_name;
    Ok(())
}

/// Reads `star_age` from the property header of a saved `.mod` file
/// (`do_read_saved_model_age`, `star/private/read_model.f90:767-788`).
///
/// # Errors
/// Propagates I/O and malformed-header errors from
/// [`do_read_saved_model_properties`].
pub fn do_read_saved_model_age(
    path: &Path,
    star_age: &mut f64,
) -> Result<(), StarError> {
    let mut props = SavedModelProperties {
        star_age: *star_age,
        ..SavedModelProperties::default()
    };
    do_read_saved_model_properties(path, &mut props)?;
    *star_age = props.star_age;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn read_saved_model_scalars_and_net_name_smoke() {
        let header_block = concat!(
            "                   net_name 'approx21.net'\n",
            "                    species      21\n",
            "                   n_shells     1200\n",
            "                     M/Msun     1.5000000000000000D+00\n",
            "               model_number      42\n",
            "                   star_age     1.2500000000000000D+07\n",
            "                num_retries       3\n",
            "\n",
            "lnd lnT\n"
        );
        let full_mod = format!("1 -- saved model\n\n{header_block}");

        let tmp = std::env::temp_dir().join(format!(
            "spyres_read_model_extra_{}.mod",
            std::process::id()
        ));
        std::fs::write(&tmp, full_mod).expect("write temp .mod");

        let mut props = SavedModelProperties::default();
        do_read_saved_model_properties(&tmp, &mut props)
            .expect("read properties");
        assert_eq!(props.net_name, "approx21.net");
        assert_eq!(props.species, 21);
        assert_eq!(props.n_shells, 1200);
        assert_eq!(props.model_number, 42);
        assert_eq!(props.num_retries, 3);
        assert!((props.m_div_msun - 1.5).abs() < 1.0e-12);
        assert!((props.star_age - 1.25e7).abs() < 1.0);

        let mut mod_num = -1_i64;
        do_read_saved_model_number(&tmp, &mut mod_num)
            .expect("read model_number");
        assert_eq!(mod_num, 42);

        let mut age = 0.0_f64;
        do_read_saved_model_age(&tmp, &mut age).expect("read star_age");
        assert!((age - 1.25e7).abs() < 1.0);

        let mut net_name = String::new();
        do_read_net_name(Cursor::new(header_block.as_bytes()), &mut net_name)
            .expect("read net_name");
        assert_eq!(net_name, "approx21.net");

        let _ = std::fs::remove_file(&tmp);
    }
}
