// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of the four `tests/case_extras/star_agb_hb.py` handlers
//! (`#1834`):
//!
//! - `star/c13_pocket`
//! - `star/hb_2M`
//! - `star/low_z`
//! - `star/R_CrB_star`

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_const::MSUN;
use spyres_star::io::report::{
    center_avg_x_by_name, eval_conv_and_mx_summary, surface_avg_x_by_name,
};
use spyres_star::state::core_boundaries::{
    compute_core_masses, compute_power_categories,
};
use spyres_star::{ExtrasDirective, StarError, StarExtras, StarModel};

/// Appends a little-endian `f64` matching gfortran unformatted `real(dp)`.
pub(crate) fn push_f64(out: &mut Vec<u8>, val: f64) {
    out.extend_from_slice(&val.to_le_bytes());
}

/// Appends a little-endian `i32` matching gfortran unformatted `integer`.
pub(crate) fn push_i32(out: &mut Vec<u8>, val: i32) {
    out.extend_from_slice(&val.to_le_bytes());
}

/// Appends a little-endian logical (`1` or `0`) matching gfortran `logical`.
pub(crate) fn push_bool(out: &mut Vec<u8>, val: bool) {
    push_i32(out, i32::from(val));
}

/// Little-endian cursor over one unformatted Fortran photo record body.
pub(crate) struct RecordReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> RecordReader<'a> {
    /// Checks record count and exact byte length, returning a cursor.
    pub(crate) fn expect_one(
        context: &str,
        records: &'a [Vec<u8>],
        expected_size: usize,
    ) -> Result<Self, StarError> {
        if records.len() != 1 {
            return Err(StarError::InvalidInput(format!(
                "{context}: expected 1 photo record, got {}",
                records.len()
            )));
        }
        let rec = &records[0];
        if rec.len() != expected_size {
            return Err(StarError::InvalidInput(format!(
                "{context}: expected {expected_size}-byte photo record, got \
                 {} bytes",
                rec.len()
            )));
        }
        Ok(Self { bytes: rec, pos: 0 })
    }

    /// Checks that zero photo records were supplied.
    pub(crate) fn expect_none(
        context: &str,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        if !records.is_empty() {
            return Err(StarError::InvalidInput(format!(
                "{context}: expected 0 photo records, got {}",
                records.len()
            )));
        }
        Ok(())
    }

    pub(crate) fn read_f64(&mut self) -> Result<f64, StarError> {
        let end = self.pos + 8;
        let slice = self.bytes.get(self.pos..end).ok_or_else(|| {
            StarError::InvalidInput(String::from("truncated f64 photo record"))
        })?;
        let arr: [u8; 8] = slice.try_into().map_err(|_| {
            StarError::InvalidInput(String::from("truncated f64 photo record"))
        })?;
        self.pos = end;
        Ok(f64::from_le_bytes(arr))
    }

    pub(crate) fn read_i32(&mut self) -> Result<i32, StarError> {
        let end = self.pos + 4;
        let slice = self.bytes.get(self.pos..end).ok_or_else(|| {
            StarError::InvalidInput(String::from("truncated i32 photo record"))
        })?;
        let arr: [u8; 4] = slice.try_into().map_err(|_| {
            StarError::InvalidInput(String::from("truncated i32 photo record"))
        })?;
        self.pos = end;
        Ok(i32::from_le_bytes(arr))
    }
}

/// Reads `x_integer_ctrl(1)` as `i64`, failing loudly when unset.
pub(crate) fn x_int_1(
    model: &StarModel,
    label: &str,
) -> Result<i64, StarError> {
    model
        .controls
        .x_integer_ctrl
        .first()
        .copied()
        .ok_or_else(|| {
            StarError::InvalidInput(format!(
                "{label}: missing x_integer_ctrl(1)"
            ))
        })
}

/// Extracts the per-zone mass-fraction column for isotope `iso_name`
/// (case-insensitive) from row-major `model.xa`.
pub(crate) fn iso_column(
    model: &StarModel,
    iso_name: &str,
) -> Result<Vec<f64>, StarError> {
    let ns = model.species;
    let nz = model.nz;
    let idx = model
        .iso_names
        .iter()
        .take(ns)
        .position(|n| n.eq_ignore_ascii_case(iso_name))
        .ok_or_else(|| {
            StarError::InvalidInput(format!(
                "isotope '{iso_name}' missing from active network"
            ))
        })?;
    let mut out = Vec::with_capacity(nz);
    for k in 0..nz {
        let val = model.xa.get(k * ns + idx).copied().ok_or_else(|| {
            StarError::InvalidInput(format!(
                "model.xa short for zone {k}, isotope '{iso_name}'"
            ))
        })?;
        out.push(val);
    }
    Ok(out)
}

fn find_max_index(vals: &[f64]) -> Result<usize, StarError> {
    if vals.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "expected non-empty array when locating maximum",
        )));
    }
    let mut k_max = 0_usize;
    let mut best = vals[0];
    for (idx, &v) in vals.iter().enumerate().skip(1) {
        if v > best {
            best = v;
            k_max = idx;
        }
    }
    Ok(k_max)
}

/// Multi-stage MS/CHeB, thermal-pulse 3DUP, and 13C-pocket tracker for
/// `star/test_suite/c13_pocket`
/// (`star/test_suite/c13_pocket/src/run_star_extras.f90:30-583`).
#[derive(Debug, Default, Clone)]
pub struct C13PocketStarExtras {
    /// Main-sequence start age (yr, part 1).
    pub ms_t0: f64,
    /// Core-He-burning start age (yr, part 1).
    pub cheb_t0: f64,
    /// Main-sequence end age (yr, part 1).
    pub ms_t1: f64,
    /// Core-He-burning end age (yr, part 1).
    pub cheb_t1: f64,
    /// Minimum base mass coordinate of first dredge-up ($M_\odot$, part 1).
    pub m_1dup: f64,
    /// He-core mass at `TACHeB` ($M_\odot$, part 1).
    pub mcore_tacheb: f64,
    /// He-core mass at first thermal pulse ($M_\odot$, part 2).
    pub mcore_1tp: f64,
    /// Age at first thermal pulse (yr, part 2).
    pub age_1tp: f64,
    /// He-core mass at latest thermal pulse ($M_\odot$, part 2).
    pub mcore_at_tp: f64,
    /// Age at latest thermal pulse (yr, part 2).
    pub age_at_tp: f64,
    /// Minimum He-core mass after latest thermal pulse ($M_\odot$, part 2).
    pub mcore_min_after_tp: f64,
    /// He-core mass at 2nd thermal pulse with 3DUP ($M_\odot$, part 2).
    pub mcore_2tp_with_3dup: f64,
    /// Age at 2nd thermal pulse with 3DUP (yr, part 2).
    pub age_2tp_with_3dup: f64,
    /// Thermal-pulse counter.
    pub tp_count: i32,
    /// First thermal-pulse index exhibiting 3DUP.
    pub tp_with_3dup: i32,
    /// Whether currently inside a He-shell flash peak.
    pub in_lhe_peak: bool,
    /// Surface 12C mass fraction recorded at part 4 startup.
    pub initial_surface_c12: f64,
    /// Latest pgstar 13C abundance x-range ($M_\odot$, part 4).
    pub pg_abundance_xrange: Option<(f64, f64)>,
    /// `TestHub` summary quantities populated in `extras_after_evolve`.
    pub testhub_extras: BTreeMap<String, f64>,
    /// Whether part 4 metrics fell inside upstream tolerances.
    pub within_tolerance: Option<bool>,
}

impl C13PocketStarExtras {
    /// Constructs a zero-initialized [`C13PocketStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ms_t0: 0.0,
            cheb_t0: 0.0,
            ms_t1: 0.0,
            cheb_t1: 0.0,
            m_1dup: 0.0,
            mcore_tacheb: 0.0,
            mcore_1tp: 0.0,
            age_1tp: 0.0,
            mcore_at_tp: 0.0,
            age_at_tp: 0.0,
            mcore_min_after_tp: 0.0,
            mcore_2tp_with_3dup: 0.0,
            age_2tp_with_3dup: 0.0,
            tp_count: 0,
            tp_with_3dup: 0,
            in_lhe_peak: false,
            initial_surface_c12: 0.0,
            pg_abundance_xrange: None,
            testhub_extras: BTreeMap::new(),
            within_tolerance: None,
        }
    }

    fn finish_part1(&mut self, model: &StarModel) -> Result<(), StarError> {
        let age = model.star_age;
        let l_surf = model.surface_l_lsun();
        let powers = compute_power_categories(model)?;
        let cores = compute_core_masses(model);
        let center_h1 = center_avg_x_by_name(model, "h1")?;
        let center_he4 = center_avg_x_by_name(model, "he4")?;

        if self.ms_t0 == 0.0 {
            if powers.power_h_burn > 0.99 * l_surf {
                self.ms_t0 = age;
            }
        } else if self.ms_t1 == 0.0 && center_h1 < 1.0e-4 {
            self.ms_t1 = age;
        }

        if self.ms_t1 != 0.0 && self.cheb_t0 == 0.0 {
            if powers.power_he_burn > 0.01 * l_surf {
                self.cheb_t0 = age;
            }
        } else if self.cheb_t1 == 0.0 && center_he4 < 1.0e-4 {
            self.cheb_t1 = age;
            self.mcore_tacheb = cores.he_core_mass;
        }

        if self.ms_t1 > 0.0 && self.cheb_t0 == 0.0 {
            let mix = eval_conv_and_mx_summary(model);
            let conv_bot = mix.conv_mx_q[1];
            if mix.conv_mx_q[0] - conv_bot > 0.1 {
                self.m_1dup =
                    (conv_bot * (model.mstar / MSUN)).min(self.m_1dup);
            }
        }
        Ok(())
    }

    fn finish_part2(
        &mut self,
        model: &StarModel,
    ) -> Result<ExtrasDirective, StarError> {
        let cores = compute_core_masses(model);
        let powers = compute_power_categories(model)?;
        let he_core = cores.he_core_mass;
        let age = model.star_age;
        let p_he = powers.power_he_burn;

        if !self.in_lhe_peak {
            if p_he > 1.0e4 {
                self.in_lhe_peak = true;
                self.tp_count += 1;
                self.mcore_at_tp = he_core;
                self.age_at_tp = age;
                self.mcore_min_after_tp = self.mcore_at_tp;
                if self.tp_count == 1 {
                    self.mcore_1tp = he_core;
                    self.age_1tp = age;
                }
                if self.tp_with_3dup > 0
                    && (self.tp_count - self.tp_with_3dup) == 1
                {
                    self.mcore_2tp_with_3dup = he_core;
                    self.age_2tp_with_3dup = age;
                }
            }
        } else if (powers.power_h_burn / p_he) > 10.0 {
            self.in_lhe_peak = false;
        }

        if self.tp_count > 0 {
            self.mcore_min_after_tp = self.mcore_min_after_tp.min(he_core);
        }
        if self.tp_with_3dup == 0
            && (self.mcore_min_after_tp - self.mcore_at_tp) < -1.0e-4
        {
            self.tp_with_3dup = self.tp_count;
        }

        if !self.in_lhe_peak
            && self.tp_with_3dup > 0
            && (self.tp_count - self.tp_with_3dup) == 2
        {
            return Ok(ExtrasDirective::Terminate(String::from(
                "third pulse with 3DUP has occurred",
            )));
        }
        Ok(ExtrasDirective::KeepGoing)
    }

    fn finish_part4(
        &mut self,
        model: &StarModel,
    ) -> Result<ExtrasDirective, StarError> {
        let mut result = ExtrasDirective::KeepGoing;
        let powers = compute_power_categories(model)?;
        let p_he = powers.power_he_burn;
        if !self.in_lhe_peak {
            if p_he > 1.0e4 {
                self.in_lhe_peak = true;
                self.tp_count += 1;
                self.mcore_min_after_tp = self.mcore_at_tp;
            }
        } else if (powers.power_h_burn / p_he) > 10.0 {
            self.in_lhe_peak = false;
        }

        if !self.in_lhe_peak && self.tp_count == 1 {
            // Exact upstream MESA termination_code_str(t_xtra1) literal (:443).
            result = ExtrasDirective::Terminate(String::from(
                "one thermal pulse cycle complete",
            ));
        }

        let xa_c13 = iso_column(model, "c13")?;
        let k_max = find_max_index(&xa_c13)?;
        if xa_c13[k_max] > 0.01 {
            let m_msun = model.m[k_max] / MSUN;
            self.pg_abundance_xrange = Some((m_msun - 0.0001, m_msun + 0.0001));
        } else {
            let he_core = compute_core_masses(model).he_core_mass;
            self.pg_abundance_xrange =
                Some((he_core - 0.0125, he_core + 0.0025));
        }
        Ok(result)
    }

    fn after_evolve_part4(
        &mut self,
        model: &StarModel,
    ) -> Result<(), StarError> {
        let xa_c13 = iso_column(model, "c13")?;
        let k_max = find_max_index(&xa_c13)?;
        let max_c13 = xa_c13[k_max];
        let mass_max_c13 =
            model.mstar * (model.q[k_max] + model.dq[k_max] / 2.0) / MSUN;
        let mut pocket_dq = 0.0_f64;
        for (k, &val) in xa_c13.iter().enumerate() {
            if val > 5.0e-3 {
                pocket_dq += model.dq[k];
            }
        }
        let pocket_mass_c13 = pocket_dq * (model.mstar / MSUN);
        let delta_surface_c12 =
            surface_avg_x_by_name(model, "c12") - self.initial_surface_c12;
        self.testhub_extras.clear();
        self.testhub_extras.insert(String::from("max_c13"), max_c13);
        self.testhub_extras
            .insert(String::from("mass_max_c13"), mass_max_c13);
        self.testhub_extras
            .insert(String::from("pocket_mass_c13"), pocket_mass_c13);
        self.testhub_extras
            .insert(String::from("delta_surface_c12"), delta_surface_c12);
        let x_ctrl = &model.controls.x_ctrl;
        if x_ctrl.len() < 4 {
            return Err(StarError::InvalidInput(format!(
                "c13_pocket part 4: expected len(x_ctrl)>=4, got {}",
                x_ctrl.len()
            )));
        }
        self.within_tolerance = Some(
            !((max_c13 - x_ctrl[0]).abs() > 1.0e-2
                || (mass_max_c13 - x_ctrl[1]).abs() > 1.0e-2
                || (pocket_mass_c13 - x_ctrl[2]).abs() > 1.0e-5
                || (delta_surface_c12 - x_ctrl[3]).abs() > 6.0e-4),
        );
        Ok(())
    }
}

impl StarExtras for C13PocketStarExtras {
    fn other_photo_read(
        &mut self,
        model: &mut StarModel,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        let part = x_int_1(model, "c13_pocket")?;
        match part {
            1 => {
                let mut r = RecordReader::expect_one(
                    "c13_pocket part 1",
                    records,
                    6 * 8,
                )?;
                self.ms_t0 = r.read_f64()?;
                self.cheb_t0 = r.read_f64()?;
                self.ms_t1 = r.read_f64()?;
                self.cheb_t1 = r.read_f64()?;
                self.m_1dup = r.read_f64()?;
                self.mcore_tacheb = r.read_f64()?;
            }
            2 => {
                let mut r = RecordReader::expect_one(
                    "c13_pocket part 2",
                    records,
                    7 * 8 + 3 * 4,
                )?;
                self.mcore_at_tp = r.read_f64()?;
                self.age_at_tp = r.read_f64()?;
                self.mcore_min_after_tp = r.read_f64()?;
                self.mcore_1tp = r.read_f64()?;
                self.age_1tp = r.read_f64()?;
                self.tp_count = r.read_i32()?;
                self.in_lhe_peak = r.read_i32()? != 0;
                self.mcore_2tp_with_3dup = r.read_f64()?;
                self.age_2tp_with_3dup = r.read_f64()?;
                self.tp_with_3dup = r.read_i32()?;
            }
            4 => {
                let mut r = RecordReader::expect_one(
                    "c13_pocket part 4",
                    records,
                    2 * 4 + 8,
                )?;
                self.tp_count = r.read_i32()?;
                self.in_lhe_peak = r.read_i32()? != 0;
                self.initial_surface_c12 = r.read_f64()?;
            }
            _ => {
                RecordReader::expect_none(
                    &format!("c13_pocket part {part}"),
                    records,
                )?;
            }
        }
        Ok(())
    }

    fn other_photo_write(
        &self,
        model: &StarModel,
    ) -> Result<Vec<Vec<u8>>, StarError> {
        let part = x_int_1(model, "c13_pocket")?;
        let mut buf = Vec::new();
        match part {
            1 => {
                push_f64(&mut buf, self.ms_t0);
                push_f64(&mut buf, self.cheb_t0);
                push_f64(&mut buf, self.ms_t1);
                push_f64(&mut buf, self.cheb_t1);
                push_f64(&mut buf, self.m_1dup);
                push_f64(&mut buf, self.mcore_tacheb);
            }
            2 => {
                push_f64(&mut buf, self.mcore_at_tp);
                push_f64(&mut buf, self.age_at_tp);
                push_f64(&mut buf, self.mcore_min_after_tp);
                push_f64(&mut buf, self.mcore_1tp);
                push_f64(&mut buf, self.age_1tp);
                push_i32(&mut buf, self.tp_count);
                push_bool(&mut buf, self.in_lhe_peak);
                push_f64(&mut buf, self.mcore_2tp_with_3dup);
                push_f64(&mut buf, self.age_2tp_with_3dup);
                push_i32(&mut buf, self.tp_with_3dup);
            }
            4 => {
                push_i32(&mut buf, self.tp_count);
                push_bool(&mut buf, self.in_lhe_peak);
                push_f64(&mut buf, self.initial_surface_c12);
            }
            _ => return Ok(Vec::new()),
        }
        Ok(vec![buf])
    }

    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        if restart {
            return Ok(());
        }
        let part = x_int_1(model, "c13_pocket")?;
        match part {
            1 => {
                self.ms_t0 = 0.0;
                self.ms_t1 = 0.0;
                self.cheb_t0 = 0.0;
                self.cheb_t1 = 0.0;
                self.m_1dup = 1.0e99;
                self.mcore_tacheb = 0.0;
            }
            2 => {
                self.mcore_1tp = 0.0;
                self.age_1tp = 0.0;
                self.mcore_at_tp = 0.0;
                self.mcore_min_after_tp = 0.0;
                self.tp_count = 0;
                self.mcore_2tp_with_3dup = 0.0;
                self.age_2tp_with_3dup = 0.0;
                self.tp_with_3dup = 0;
                self.in_lhe_peak = false;
            }
            4 => {
                self.tp_count = 0;
                self.in_lhe_peak = false;
                self.initial_surface_c12 = surface_avg_x_by_name(model, "c12");
            }
            _ => {}
        }
        Ok(())
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let res = x_int_1(model, "c13_pocket").and_then(|part| match part {
            1 => {
                self.finish_part1(model)?;
                Ok(ExtrasDirective::KeepGoing)
            }
            2 => self.finish_part2(model),
            4 => self.finish_part4(model),
            _ => Ok(ExtrasDirective::KeepGoing),
        });
        match res {
            Ok(dir) => dir,
            Err(err) => ExtrasDirective::Error(err.to_string()),
        }
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let part = x_int_1(model, "c13_pocket")?;
        match part {
            1 => {
                self.testhub_extras.clear();
                self.testhub_extras.insert(
                    String::from("MS_lifetime"),
                    (self.ms_t1 - self.ms_t0) / 1.0e9,
                );
                self.testhub_extras
                    .insert(String::from("m_1DUP"), self.m_1dup);
                self.testhub_extras
                    .insert(String::from("mcore_TACHeB"), self.mcore_tacheb);
            }
            2 => {
                self.testhub_extras.clear();
                self.testhub_extras
                    .insert(String::from("mcore_1TP"), self.mcore_1tp);
                self.testhub_extras
                    .insert(String::from("age_1TP"), self.age_1tp / 1.0e9);
                self.testhub_extras.insert(
                    String::from("mcore_2TP_with_3DUP"),
                    self.mcore_2tp_with_3dup,
                );
                self.testhub_extras.insert(
                    String::from("interpulse_time"),
                    (self.age_at_tp - self.age_2tp_with_3dup) / 1.0e3,
                );
                self.testhub_extras.insert(
                    String::from("delta_mcore_TP"),
                    (self.mcore_at_tp - self.mcore_2tp_with_3dup) / 1.0e-3,
                );
                self.testhub_extras.insert(
                    String::from("mass_DUP"),
                    (self.mcore_at_tp - self.mcore_min_after_tp) / 1.0e-3,
                );
            }
            4 => self.after_evolve_part4(model)?,
            _ => {}
        }
        Ok(())
    }
}

/// Core-He-burning convective core mass at `Y_c = 0.5` tracker for
/// `star/test_suite/hb_2M`
/// (`star/test_suite/hb_2M/src/run_star_extras.f90:30-240`).
#[derive(Debug, Clone)]
pub struct Hb2MStarExtras {
    mass_conv_core_y050: f64,
    /// `TestHub` summary quantities populated in `extras_after_evolve`.
    pub testhub_extras: BTreeMap<String, f64>,
    /// Whether part 3 convective core mass fell within `x_ctrl(1:2)`.
    pub within_tolerance: Option<bool>,
}

impl Default for Hb2MStarExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl Hb2MStarExtras {
    /// Constructs a new [`Hb2MStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mass_conv_core_y050: -1.0,
            testhub_extras: BTreeMap::new(),
            within_tolerance: None,
        }
    }

    /// Returns the tracked convective core mass at `Y_c = 0.5` ($M_\odot$).
    #[must_use]
    pub const fn mass_conv_core_y050(&self) -> f64 {
        self.mass_conv_core_y050
    }
}

impl StarExtras for Hb2MStarExtras {
    fn other_photo_read(
        &mut self,
        model: &mut StarModel,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        let part = x_int_1(model, "hb_2M")?;
        if part == 3 {
            let mut r = RecordReader::expect_one("hb_2M part 3", records, 8)?;
            self.mass_conv_core_y050 = r.read_f64()?;
        } else {
            RecordReader::expect_none(&format!("hb_2M part {part}"), records)?;
        }
        Ok(())
    }

    fn other_photo_write(
        &self,
        model: &StarModel,
    ) -> Result<Vec<Vec<u8>>, StarError> {
        if x_int_1(model, "hb_2M")? != 3 {
            return Ok(Vec::new());
        }
        let mut buf = Vec::with_capacity(8);
        push_f64(&mut buf, self.mass_conv_core_y050);
        Ok(vec![buf])
    }

    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        if !restart {
            self.mass_conv_core_y050 = -1.0;
        }
        Ok(())
    }

    fn extra_history_columns(
        &self,
        _model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        Ok(vec![(
            String::from("mass_conv_core_y050"),
            self.mass_conv_core_y050,
        )])
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        let nz = model.nz;
        let mut vals = Vec::with_capacity(nz);
        for k in 0..nz {
            vals.push(model.zbar[k] / model.abar[k]);
        }
        Ok(vec![(String::from("zbar_div_abar"), vals)])
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let res = x_int_1(model, "hb_2M").and_then(|part| {
            if part == 3
                && center_avg_x_by_name(model, "he4")? < 0.5
                && self.mass_conv_core_y050 < 0.0
            {
                self.mass_conv_core_y050 =
                    eval_conv_and_mx_summary(model).mass_conv_core;
            }
            Ok(())
        });
        match res {
            Ok(()) => ExtrasDirective::KeepGoing,
            Err(err) => ExtrasDirective::Error(err.to_string()),
        }
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        if x_int_1(model, "hb_2M")? == 3 {
            self.testhub_extras.clear();
            self.testhub_extras.insert(
                String::from("mass_conv_core_y050"),
                self.mass_conv_core_y050,
            );
            let x_ctrl = &model.controls.x_ctrl;
            if x_ctrl.len() < 2 {
                return Err(StarError::InvalidInput(format!(
                    "hb_2M part 3: expected len(x_ctrl)>=2, got {}",
                    x_ctrl.len()
                )));
            }
            self.within_tolerance = Some(
                !(self.mass_conv_core_y050 < x_ctrl[0]
                    || self.mass_conv_core_y050 > x_ctrl[1]),
            );
        }
        Ok(())
    }
}

/// Extra history and profile `mixing_length_alpha` header items for
/// `star/test_suite/low_z`
/// (`star/test_suite/low_z/src/run_star_extras.f90:38-204`).
#[derive(Debug, Default, Clone, Copy)]
pub struct LowZStarExtras;

impl LowZStarExtras {
    /// Constructs a new [`LowZStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl StarExtras for LowZStarExtras {
    fn extra_history_header_items(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        Ok(vec![(
            String::from("mixing_length_alpha"),
            model.controls.mixing_length_alpha,
        )])
    }

    fn extra_profile_header_items(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        Ok(vec![(
            String::from("mixing_length_alpha"),
            model.controls.mixing_length_alpha,
        )])
    }
}

/// Post-evolution `T > 1e8 K` cell locator writing `inlist_nzhi` for
/// `star/test_suite/R_CrB_star`
/// (`star/test_suite/R_CrB_star/src/run_star_extras.f90:37-182`).
#[derive(Debug, Default, Clone)]
pub struct RCrBStarExtras {
    case_dir: Option<PathBuf>,
    /// Last 1-based `set_nzhi` index written to `inlist_nzhi` (`nz + 1` when
    /// no cell exceeds `1e8 K`).
    pub saved_nzhi: Option<usize>,
}

impl RCrBStarExtras {
    /// Constructs a new [`RCrBStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            case_dir: None,
            saved_nzhi: None,
        }
    }
}

impl StarExtras for RCrBStarExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let flag = model.controls.x_logical_ctrl.first().copied().ok_or_else(
            || {
                StarError::InvalidInput(String::from(
                    "R_CrB_star: missing x_logical_ctrl(1)",
                ))
            },
        )?;
        if !flag {
            return Ok(());
        }
        let Some(case_dir) = self.case_dir.as_ref() else {
            return Err(StarError::InvalidInput(String::from(
                "R_CrB_star: set_staged_case_dir was not called before \
                 extras_after_evolve",
            )));
        };
        let nz = model.nz;
        let mut k_1based = nz + 1;
        for (k, &t_k) in model.t.iter().take(nz).enumerate() {
            if t_k > 1.0e8 {
                k_1based = k + 1;
                break;
            }
        }
        self.saved_nzhi = Some(k_1based);
        let out_path = case_dir.join("inlist_nzhi");
        fs::write(
            &out_path,
            format!(" &star_job\n  set_nzhi = {k_1based:4}\n /\n"),
        )
        .map_err(|e| {
            StarError::IoError(format!(
                "R_CrB_star: failed writing '{}': {e}",
                out_path.display()
            ))
        })
    }
}

/// Constructs the `star/c13_pocket` [`StarExtras`] handler.
#[must_use]
pub const fn c13_pocket_extras() -> C13PocketStarExtras {
    C13PocketStarExtras::new()
}

/// Constructs the `star/hb_2M` [`StarExtras`] handler.
#[must_use]
pub const fn hb_2m_extras() -> Hb2MStarExtras {
    Hb2MStarExtras::new()
}

/// Constructs the `star/low_z` [`StarExtras`] handler.
#[must_use]
pub const fn low_z_extras() -> LowZStarExtras {
    LowZStarExtras::new()
}

/// Constructs the `star/R_CrB_star` [`StarExtras`] handler.
#[must_use]
pub const fn r_crb_star_extras() -> RCrBStarExtras {
    RCrBStarExtras::new()
}
