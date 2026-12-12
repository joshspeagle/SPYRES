// SPDX-License-Identifier: GPL-3.0-or-later
//! `&star_job` keys that `starlib_init` passes to the module initializers
//! (`star/public/star_lib.f90:155-171`, `do_star_init` in
//! `star/private/init.f90`), on [`crate::StarJobControls::misc`]. Defaults
//! follow `star/defaults/star_job.defaults` at MESA `26.4.1`.

/// Library-initialization `&star_job` keys (`starlib_init`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct StarJobMisc {
    /// Cache directory of the `eosDT` tables (`eosDT_cache_dir`, `''`
    /// default, `star_job.defaults:90`). It names cache files only: a cache
    /// holds the table values read from the data files.
    pub eosdt_cache_dir: String,
    /// Cache directory of the ionization tables (`ionization_cache_dir`,
    /// `''` default, `star_job.defaults:91`); cache files only.
    pub ionization_cache_dir: String,
    /// Cache directory of the opacity tables (`kap_cache_dir`, `''`
    /// default, `star_job.defaults:92`); cache files only.
    pub kap_cache_dir: String,
    /// Cache directory of the rate tables (`rates_cache_dir`, `''` default,
    /// `star_job.defaults:93`); cache files only.
    pub rates_cache_dir: String,
    /// Isotope data file in `chem_data` (`chem_isotopes_filename`,
    /// `'isotopes.data'` default, `star_job.defaults:28`).
    pub chem_isotopes_filename: String,
    /// Reaction list file of the rates module (`net_reaction_filename`,
    /// `'reactions.list'` default, `star_job.defaults:2554`).
    pub net_reaction_filename: String,
    /// REACLIB file, `''` for the default set (`jina_reaclib_filename`,
    /// `star_job.defaults:2581`).
    pub jina_reaclib_filename: String,
    /// Strong REACLIB rates are zero below this `T9` when `> 0`; `<= 0`
    /// keeps `rates_def`'s `1d-2` (`jina_reaclib_min_T9`, `-1` default,
    /// `star_job.defaults:2594`, `rates/public/rates_def.f90:1143`,
    /// `rates/private/ratelib.f90:4148, 4202, 4233`).
    pub jina_reaclib_min_t9: f64,
    /// Prefix of the ionization table files (`ionization_file_prefix`,
    /// `'ion'` default, `star_job.defaults:2812`).
    pub ionization_file_prefix: String,
    /// Suffix of the `Z = 1` ionization table files
    /// (`ionization_Z1_suffix`, `''` default, `star_job.defaults:2813`).
    pub ionization_z1_suffix: String,
    /// Every 100th model, stop the run if this file exists
    /// (`stop_if_this_file_exists`, `'stop_if_this_file_exists'` default,
    /// `star_job.defaults:586`, `stop_is_requested` in
    /// `star/job/run_star_support.f90:1137-1148`).
    pub stop_if_this_file_exists: String,
    /// Write the `&star_job` namelist after reading it
    /// (`save_star_job_namelist`, `.false.` default,
    /// `star_job.defaults:2977`, `star/job/run_star_support.f90:1592-1599`).
    pub save_star_job_namelist: bool,
    /// File for `save_star_job_namelist` (`star_job_namelist_name`, `''`
    /// default, `star_job.defaults:2987`).
    pub star_job_namelist_name: String,
    /// Build the star from the photo `saved_photo_name` (`load_saved_photo`,
    /// `.false.` default, `star_job_dev.defaults:105`,
    /// `star/job/run_star_support.f90:1624-1628`).
    pub load_saved_photo: bool,
    /// Photo read under `load_saved_photo` (`saved_photo_name`,
    /// `'undefined'` default, `star_job_dev.defaults:106`).
    pub saved_photo_name: String,
    /// Build the star by merging two saved models (`create_merger_model`,
    /// `.false.` default, `star_job_dev.defaults:135`,
    /// `star/job/run_star_support.f90:1650-1652, 1708-1801`).
    pub create_merger_model: bool,
    /// First model of the merger (`saved_model_for_merger_1`, `'undefined'`
    /// default, `star_job_dev.defaults:136`).
    pub saved_model_for_merger_1: String,
    /// Second model of the merger (`saved_model_for_merger_2`, `'undefined'`
    /// default, `star_job_dev.defaults:137`).
    pub saved_model_for_merger_2: String,
    /// Save a priority-3 profile at this model (`profile_model_number`,
    /// `-1111` default, `star_job.defaults:283`, `do_saves` in
    /// `star/job/run_star_support.f90:1292-1296`).
    pub profile_model_number: i64,
    /// Export pulsation data at this model
    /// (`save_pulse_data_for_model_number`, `-111` default,
    /// `star_job.defaults:321`, `star/job/run_star_support.f90:793-794,
    /// 1283-1290`).
    pub save_pulse_data_for_model_number: i64,
}

impl Default for StarJobMisc {
    fn default() -> Self {
        Self {
            eosdt_cache_dir: String::new(),
            ionization_cache_dir: String::new(),
            kap_cache_dir: String::new(),
            rates_cache_dir: String::new(),
            chem_isotopes_filename: String::from("isotopes.data"),
            net_reaction_filename: String::from("reactions.list"),
            jina_reaclib_filename: String::new(),
            jina_reaclib_min_t9: -1.0,
            ionization_file_prefix: String::from("ion"),
            ionization_z1_suffix: String::new(),
            stop_if_this_file_exists: String::from("stop_if_this_file_exists"),
            save_star_job_namelist: false,
            star_job_namelist_name: String::new(),
            load_saved_photo: false,
            saved_photo_name: String::from("undefined"),
            create_merger_model: false,
            saved_model_for_merger_1: String::from("undefined"),
            saved_model_for_merger_2: String::from("undefined"),
            profile_model_number: -1111,
            save_pulse_data_for_model_number: -111,
        }
    }
}

impl StarJobMisc {
    /// Rejects the data-file choices this port cannot honour: its chemistry,
    /// rates and ionization data are the MESA `26.4.1` files the defaults
    /// name, and the REACLIB `T9` floor is `rates_def`'s `1d-2`
    /// (`#147`: an input that cannot be done as asked is an error).
    ///
    /// # Errors
    /// [`crate::StarError::InvalidInput`] naming the first such key.
    pub fn check_supported(&self) -> Result<(), crate::StarError> {
        let d = Self::default();
        let fixed = [
            (
                "chem_isotopes_filename",
                &self.chem_isotopes_filename,
                &d.chem_isotopes_filename,
            ),
            (
                "net_reaction_filename",
                &self.net_reaction_filename,
                &d.net_reaction_filename,
            ),
            (
                "jina_reaclib_filename",
                &self.jina_reaclib_filename,
                &d.jina_reaclib_filename,
            ),
            (
                "ionization_file_prefix",
                &self.ionization_file_prefix,
                &d.ionization_file_prefix,
            ),
            (
                "ionization_Z1_suffix",
                &self.ionization_z1_suffix,
                &d.ionization_z1_suffix,
            ),
        ];
        for (name, val, def) in fixed {
            if val.trim_end() != def.trim_end() {
                return Err(crate::StarError::InvalidInput(format!(
                    "&star_job::{name} = '{}': only the MESA 26.4.1 default \
                     '{def}' data is available (star/public/star_lib.f90:\
                     155-171; #147)",
                    val.trim_end()
                )));
            }
        }
        // `if (reaclib_min_T9_in > 0 .and. reaclib_min_T9_in /=
        // reaclib_min_T9) reaclib_min_T9 = reaclib_min_T9_in`
        // (`star/private/star_private_def.f90:493-494`); the default floor
        // is 1d-2.
        if self.jina_reaclib_min_t9 > 0.0 && self.jina_reaclib_min_t9 != 1e-2 {
            return Err(crate::StarError::InvalidInput(format!(
                "&star_job::jina_reaclib_min_T9 = {}: the REACLIB floor is \
                 fixed at rates_def's 1d-2 in this port \
                 (rates/private/ratelib.f90:4148; #147)",
                self.jina_reaclib_min_t9
            )));
        }
        Ok(())
    }
}
