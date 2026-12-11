// SPDX-License-Identifier: GPL-3.0-or-later
//! `do_read_reaclib` with its file open and binary cache
//! (`rates/private/reaclib_input.f90:72-220`), `finish_rates_def_init`
//! (`rates/private/rates_initialize.f90:29-62`) and `extract_reaclib_rates`
//! (`rates/public/rates_lib.f90:214-224`).

use spyres_chem::{generate_nuclide_set, NuclideCatalog, NuclideSetEntry};

use super::{fchar, RatesInitError, RatesState, ISO_NAME_LENGTH};
use crate::fortran_unformatted::{SeqUnformattedReader, SeqUnformattedWriter};
use crate::reaclib_input::{
    do_extract_rates_with, do_read_reaclib, ExtractedRates, ReaclibData,
    MAX_NREACLIB, MAX_SPECIES_PER_REACTION, NCOEFFICIENTS,
};
use crate::reaction_parameters::WeakInfoEntry;

/// `read_reaclib_cache` (`reaclib_input.f90:176-195`): `None` where upstream
/// gets `ios /= 0`.
///
/// # Errors
/// A cache holding more than `max_nreaclib` records: upstream reads it into
/// arrays of `max_nreaclib` entries, past their end (undefined; deferred-issue
/// draft in the P5 report).
pub fn read_reaclib_cache(
    bytes: Vec<u8>,
) -> Result<Option<ReaclibData>, RatesInitError> {
    let mut r = SeqUnformattedReader::new(bytes);
    let Ok(mut rec) = r.next_record() else {
        return Ok(None);
    };
    let Ok(nreaclib) = rec.i32() else {
        return Ok(None);
    };
    drop(rec);
    let n = usize::try_from(nreaclib).unwrap_or(0);
    if n > MAX_NREACLIB {
        return Err(RatesInitError::new(
            "read_reaclib_cache",
            format!(
                "cache holds {nreaclib} records, more than max_nreaclib = \
                 {MAX_NREACLIB} (reaclib_input.f90:183-191 writes past the arrays)"
            ),
        ));
    }
    let Ok(mut rec) = r.next_record() else {
        return Ok(None);
    };
    let mut d = ReaclibData::default();
    let read =
        (|| -> Result<(), crate::fortran_unformatted::UnformattedError> {
            for _ in 0..n {
                d.chapter.push(rec.i32()?);
            }
            for _ in 0..n {
                let mut sp: [String; MAX_SPECIES_PER_REACTION] =
                    Default::default();
                for s in &mut sp {
                    let b = rec.chars(ISO_NAME_LENGTH)?;
                    *s = String::from_utf8_lossy(&b)
                        .trim_end_matches(' ')
                        .to_string();
                }
                d.species.push(sp);
            }
            for _ in 0..n {
                let b = rec.chars(ISO_NAME_LENGTH)?;
                d.label.push(
                    String::from_utf8_lossy(&b)
                        .trim_end_matches(' ')
                        .to_string(),
                );
            }
            for _ in 0..n {
                d.reaction_flag.push(char::from(rec.chars(1)?[0]));
            }
            for _ in 0..n {
                d.reverse_flag.push(char::from(rec.chars(1)?[0]));
            }
            for _ in 0..n {
                d.qvalue.push(rec.f64()?);
            }
            for _ in 0..n {
                let mut c = [0.0; NCOEFFICIENTS];
                for v in &mut c {
                    *v = rec.f64()?;
                }
                d.coefficients.push(c);
            }
            Ok(())
        })();
    Ok(read.ok().map(|()| d))
}

/// `write_reaclib_cache` (`reaclib_input.f90:198-213`).
///
/// # Errors
/// A record too long for one gfortran subrecord.
pub fn write_reaclib_cache(d: &ReaclibData) -> Result<Vec<u8>, RatesInitError> {
    let n = d.chapter.len();
    let mut w = SeqUnformattedWriter::new();
    w.i32(i32::try_from(n).unwrap_or(i32::MAX));
    let fail = |e: crate::fortran_unformatted::UnformattedError| {
        RatesInitError::new("write_reaclib_cache", e.to_string())
    };
    w.end_record().map_err(fail)?;
    for &c in &d.chapter {
        w.i32(c);
    }
    for sp in &d.species {
        for s in sp {
            w.chars(s.as_bytes(), ISO_NAME_LENGTH);
        }
    }
    for s in &d.label {
        w.chars(s.as_bytes(), ISO_NAME_LENGTH);
    }
    for &f in &d.reaction_flag {
        w.chars(&[u8::try_from(u32::from(f)).unwrap_or(b'?')], 1);
    }
    for &f in &d.reverse_flag {
        w.chars(&[u8::try_from(u32::from(f)).unwrap_or(b'?')], 1);
    }
    for &q in &d.qvalue {
        w.f64(q);
    }
    for c in &d.coefficients {
        for &v in c {
            w.f64(v);
        }
    }
    w.end_record().map_err(fail)?;
    Ok(w.into_bytes())
}

impl RatesState {
    /// `do_read_reaclib` (`rates/private/reaclib_input.f90:72-220`): open
    /// `<reaclib_dir>/<reaclib_filename>` (fatal if missing), use
    /// `<rates_cache_dir>/jina_reaclib.bin` when it reads cleanly, otherwise
    /// parse the text and write the cache.
    ///
    /// # Errors
    /// `Error opening` (upstream `stop`), the parse errors of
    /// [`do_read_reaclib`] (upstream `mesa_error`), and an oversized cache.
    pub fn do_read_reaclib(&mut self) -> Result<(), RatesInitError> {
        let cache_filename =
            fchar(&format!("{}/jina_reaclib.bin", self.rates_cache_dir), 256);
        let filename = fchar(
            &format!("{}/{}", self.reaclib_dir, self.reaclib_filename),
            256,
        );
        let Some(text) = self.open_old(&filename) else {
            return Err(RatesInitError::new(
                "do_read_reaclib",
                format!("Error opening {filename}"),
            ));
        };
        // `use_cache = .true.` (`reaclib_input.f90:86`).
        if let Some(bytes) = self.open_old_bytes(&cache_filename) {
            if let Some(d) = read_reaclib_cache(bytes)? {
                self.reaclib = d;
                return Ok(());
            }
        }
        let d = do_read_reaclib(&text).map_err(|e| {
            RatesInitError::new("do_read_reaclib", e.to_string())
        })?;
        self.reaclib = d;
        let bytes = write_reaclib_cache(&self.reaclib)?;
        // `if (ios == 0)` around the write (`reaclib_input.f90:162-169`).
        let _ = self.write_file(&cache_filename, &bytes);
        Ok(())
    }

    /// `weak_info_list_Qneu` / `_halflife` entry `j` as a [`WeakInfoEntry`].
    fn weak_info_entry(&self, j: usize) -> Option<WeakInfoEntry> {
        (j > 0).then(|| WeakInfoEntry {
            halflife: self.weak_info_list_halflife[j - 1],
            qneu: self.weak_info_list_qneu[j - 1],
        })
    }

    /// `do_extract_rates` (`rates/private/reaclib_input.f90:32-69`) on this
    /// state's `reaclib`, weak tables and `weak_info.list`.
    ///
    /// # Errors
    /// The errors of `extract_rates_from_reaclib` and `compute_rev_ratio`.
    pub fn do_extract_rates(
        &self,
        set: &[NuclideSetEntry],
        nuclides: &NuclideCatalog,
        use_weaklib: bool,
    ) -> Result<ExtractedRates, RatesInitError> {
        do_extract_rates_with(
            &self.reaclib,
            nuclides,
            set,
            use_weaklib,
            |a, b| self.do_get_weak_rate_id(a, b),
            |a, b| self.weak_info_entry(self.do_get_weak_info_list_id(a, b)),
        )
        .map_err(|e| RatesInitError::new("do_extract_rates", e.to_string()))
    }

    /// `extract_reaclib_rates` (`rates/public/rates_lib.f90:214-224`).
    ///
    /// # Errors
    /// As [`Self::do_extract_rates`].
    pub fn extract_reaclib_rates(
        &self,
        set: &[NuclideSetEntry],
        nuclides: &NuclideCatalog,
        use_weaklib: bool,
    ) -> Result<ExtractedRates, RatesInitError> {
        self.do_extract_rates(set, nuclides, use_weaklib)
    }

    /// `finish_rates_def_init` (`rates/private/rates_initialize.f90:29-62`):
    /// hash `reaction_names_dict`, then extract `reaclib_rates` for the full
    /// `chem_isos` set with `use_weaklib = .true.`.
    ///
    /// Upstream prints a FATAL message and returns without an `ierr`
    /// argument; the caller then goes on to `do_rates_init`. Here the
    /// message is the returned error, so the caller sees it.
    ///
    /// # Errors
    /// `integer_dict_create_hash` on an empty dict, or a failed extraction.
    pub fn finish_rates_def_init(
        &mut self,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        let ok = self
            .reaction_names_dict
            .as_mut()
            .is_some_and(|d| d.create_hash().is_ok());
        if !ok {
            return Err(RatesInitError::new(
                "finish_rates_def_init",
                "FATAL ERROR: rates_def_init failed in integer_dict_create_hash",
            ));
        }
        let names: Vec<&str> =
            nuclides.entries().iter().map(|e| e.name.as_str()).collect();
        let set = generate_nuclide_set(&names);
        let x = self.do_extract_rates(&set, nuclides, true).map_err(|e| {
            RatesInitError::new(
                "finish_rates_def_init",
                format!("FATAL ERROR: extract_reaclib_rates failed in rates_def_init: {e}"),
            )
        })?;
        self.reaclib_rates = Some(x);
        Ok(())
    }
}
