// SPDX-License-Identifier: GPL-3.0-or-later
//! `load_weak` (`rates/private/load_weak.f90`): the `weakreactions.tables`
//! reader with its binary cache, `weak_info.list`, and the user tables named
//! by `weak_rate_list.txt`; and `parse_weak_rate_name`
//! (`rates/private/weak_support.f90:26-82`).

use spyres_chem::NuclideCatalog;
use spyres_utils::{IntegerDict, Records, Token, Tokenizer};

use super::{
    create_weak_dict_key, fadjustl, fchar, RatesInitError, RatesState,
    WeakRateTableEntry, ISO_NAME_LENGTH,
};
use crate::fortran_unformatted::{
    SeqUnformattedReader, SeqUnformattedWriter, UnformattedError,
};
use crate::mesa_io::str_to_vector;
use crate::weaklib_setup::{setup_weaklib_table, WeaklibRateTable};

/// `weak_num_T9` (`load_weak.f90:162`).
const WEAK_NUM_T9: usize = 12;
/// `weak_num_lYeRho` (`load_weak.f90:162`).
const WEAK_NUM_LYERHO: usize = 11;
/// `weak_reaction_T9s` (`load_weak.f90:163-164`).
const WEAK_REACTION_T9S: [f64; WEAK_NUM_T9] = [
    0.01, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0,
];
/// `weak_reaction_lYeRhos` (`load_weak.f90:165-166`).
const WEAK_REACTION_LYERHOS: [f64; WEAK_NUM_LYERHO] =
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];
/// `max_num_weak_info` (`load_weak.f90:63`).
const MAX_NUM_WEAK_INFO: usize = 1000;

/// A formatted sequential input file read record by record with `'(a)'`
/// semantics: each record is cut or blank-padded to the variable's length.
struct FormattedIn<'a> {
    recs: Records<'a>,
}

impl<'a> FormattedIn<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            recs: Records::new(text),
        }
    }

    /// `read(iounit, '(a)', iostat=ierr) buf` with `character(len=n)`:
    /// `None` at end of file.
    fn read_a(&mut self, n: usize) -> Option<Vec<u8>> {
        let r = self.recs.next()?;
        let mut b: Vec<u8> = r.as_bytes().iter().copied().take(n).collect();
        b.resize(n, b' ');
        Some(b)
    }

    /// The next record as it stands (for a list-directed READ).
    fn read_raw(&mut self) -> Option<&'a str> {
        self.recs.next()
    }
}

/// `buf(i:j)` (1-based, inclusive) of a blank-padded record.
fn cols(b: &[u8], i: usize, j: usize) -> String {
    (i..=j)
        .map(|k| char::from(b.get(k - 1).copied().unwrap_or(b' ')))
        .collect()
}

/// `int(x)` of a `real(dp)` as gfortran's `cvttsd2si` computes it: values
/// outside the `integer` range and NaN give `-2**31`.
fn fortran_int(x: f64) -> i32 {
    if x.is_nan() || x >= 2_147_483_648.0 || x <= -2_147_483_649.0 {
        i32::MIN
    } else {
        x.trunc() as i32
    }
}

/// `parse_weak_rate_name` (`rates/private/weak_support.f90:26-82`):
/// `(lhs, rhs)` as `character(len=iso_name_length)` values when `ierr = 0`,
/// `None` otherwise.
#[must_use]
pub fn parse_weak_rate_name(
    name: &str,
    nuclides: &NuclideCatalog,
) -> Option<(String, String)> {
    let b = name.as_bytes();
    let at = |k: usize| -> u8 { b.get(k - 1).copied().unwrap_or(b' ') };
    let len = b.iter().rposition(|&c| c != b' ').map_or(0, |p| p + 1);
    if at(1) != b'r' || at(2) != b'_' {
        return None;
    }
    // `nxt`: j = last character of the token starting at i.
    let nxt = |i: usize| -> usize {
        let mut j = i;
        loop {
            if j >= len {
                return j;
            }
            j += 1;
            if at(j) == b'_' {
                return j - 1;
            }
        }
    };
    let sub = |i: usize, j: usize| -> String {
        if j < i {
            return String::new();
        }
        (i..=j).map(|k| char::from(at(k))).collect()
    };
    let mut i = 3;
    let mut j = nxt(i);
    let lhs = sub(i, j);
    if RatesState::chem_get_iso_id(nuclides, &lhs) <= 0 {
        return None;
    }
    i = j + 2;
    j = nxt(i);
    let mid = sub(i, j);
    let mid = mid.trim_end_matches(' ');
    if !(mid == "wk" || mid == "wk-minus") {
        return None;
    }
    i = j + 2;
    j = nxt(i);
    let rhs = sub(i, j);
    if RatesState::chem_get_iso_id(nuclides, &rhs) <= 0 {
        return None;
    }
    Some((fchar(&lhs, ISO_NAME_LENGTH), fchar(&rhs, ISO_NAME_LENGTH)))
}

impl RatesState {
    /// `load_weak_data` (`rates/private/load_weak.f90:35-49`).
    ///
    /// # Errors
    /// The first failing step.
    pub fn load_weak_data(
        &mut self,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        self.private_load_weak_tables(nuclides)?;
        self.load_user_weak_tables(nuclides)?;
        if self.use_suzuki_tables {
            self.private_load_suzuki_tables(nuclides)?;
        }
        self.load_weak_info_list()
    }

    /// `load_weak_info_list` (`rates/private/load_weak.f90:52-151`).
    ///
    /// # Errors
    /// `failed to open`, no `from ` line, no reactions or too many
    /// reactions, and a null value in the numbers of a line (undefined
    /// upstream: `vec` keeps a stale value).
    pub fn load_weak_info_list(&mut self) -> Result<(), RatesInitError> {
        let fail = |m: String| RatesInitError::new("load_weak_info_list", m);
        let filename =
            fchar(&format!("{}/weak_info.list", self.weak_data_dir), 256);
        let text = self
            .open_old(&filename)
            .ok_or_else(|| fail(format!("failed to open {filename}")))?;
        let mut f = FormattedIn::new(&text);
        loop {
            let s = f.read_a(256).ok_or_else(|| {
                fail("failed: read weak info comments".into())
            })?;
            let lt = s.iter().rposition(|&c| c != b' ').map_or(0, |p| p + 1);
            if lt > 4 && &s[..5] == b"from " {
                break;
            }
        }
        self.weak_info_list_dict = None;
        let mut halflife = Vec::new();
        let mut qneu = Vec::new();
        let mut dict: Option<IntegerDict> = None;
        self.num_weak_info_list_reactions = 0;
        for i in 1..=MAX_NUM_WEAK_INFO {
            // `(a5,a5,a)` into lhs, rhs (len 8) and string (len 256).
            let Some(rec) = f.read_a(10 + 256) else { break };
            let lhs = cols(&rec, 1, 5);
            let rhs = cols(&rec, 6, 10);
            let string = cols(&rec, 11, 266);
            let v = str_to_vector(&string, 2);
            if v.null_at.is_some() {
                return Err(fail(format!(
                    "null value in the numbers of weak_info.list line for \
                     '{lhs}{rhs}': str_to_vector leaves vec unchanged \
                     (math_io.f90:69-72; undefined here)"
                )));
            }
            if v.ierr != 0 || v.vec.len() < 2 {
                break;
            }
            halflife.push(v.vec[0]);
            qneu.push(v.vec[1]);
            let key = create_weak_dict_key(&lhs, &rhs);
            dict.get_or_insert_with(IntegerDict::new)
                .define(&key, i64::try_from(i).unwrap_or(0));
            self.num_weak_info_list_reactions = i;
        }
        self.weak_info_list_halflife = halflife;
        self.weak_info_list_qneu = qneu;
        if self.num_weak_info_list_reactions == 0 {
            self.weak_info_list_dict = dict;
            return Err(fail(
                "failed trying to read weak_info.list -- no reactions?".into(),
            ));
        }
        if self.num_weak_info_list_reactions == MAX_NUM_WEAK_INFO {
            self.weak_info_list_dict = dict;
            return Err(fail(
                "failed trying to read weak_info.list -- too many reactions?"
                    .into(),
            ));
        }
        let mut d = dict.unwrap_or_default();
        d.create_hash().map_err(fail)?;
        self.weak_info_list_dict = Some(d);
        Ok(())
    }

    /// `alloc` of `private_load_weak_tables` (`load_weak.f90:371-391`).
    fn alloc_weak(&mut self, n: usize) {
        self.weak_reaclib_id = vec![0; n];
        self.weak_lhs_nuclide_name = vec![String::new(); n];
        self.weak_rhs_nuclide_name = vec![String::new(); n];
        self.weak_lhs_nuclide_id = vec![0; n];
        self.weak_rhs_nuclide_id = vec![0; n];
        self.weak_reactions_tables = (0..n)
            .map(|_| {
                Some(WeakRateTableEntry::Weaklib(WeaklibRateTable::new(
                    &WEAK_REACTION_T9S,
                    &WEAK_REACTION_LYERHOS,
                )))
            })
            .collect();
    }

    fn weaklib_table_mut(&mut self, i: usize) -> &mut WeaklibRateTable {
        match self.weak_reactions_tables[i - 1].as_mut() {
            Some(WeakRateTableEntry::Weaklib(t)) => t,
            _ => {
                unreachable!("alloc_weak stores a weaklib table at every index")
            }
        }
    }

    /// `read_weak_cache` (`load_weak.f90:314-343`): `ios` of the last READ,
    /// and whether `alloc` ran.
    fn read_weak_cache(&mut self, bytes: Vec<u8>) -> (bool, bool) {
        let mut r = SeqUnformattedReader::new(bytes);
        let Ok(n) = r.next_record().and_then(|mut rec| rec.i32()) else {
            return (false, false);
        };
        let Ok(nu) = usize::try_from(n) else {
            // A negative count allocates zero-size arrays; nothing more is read
            // into them, and the ids record read is the last one.
            self.num_weak_reactions = 0;
            self.alloc_weak(0);
            let ok = r.next_record().is_ok();
            return (ok, true);
        };
        self.num_weak_reactions = nu;
        self.alloc_weak(nu);
        let mut ok = (|| -> Result<(), UnformattedError> {
            let mut rec = r.next_record()?;
            for slot in &mut self.weak_lhs_nuclide_id {
                *slot = rec.i32()?;
            }
            for slot in &mut self.weak_rhs_nuclide_id {
                *slot = rec.i32()?;
            }
            for slot in &mut self.weak_reaclib_id {
                *slot = rec.i32()?;
            }
            for slot in &mut self.weak_lhs_nuclide_name {
                *slot = String::from_utf8_lossy(&rec.chars(ISO_NAME_LENGTH)?)
                    .trim_end_matches(' ')
                    .to_string();
            }
            for slot in &mut self.weak_rhs_nuclide_name {
                *slot = String::from_utf8_lossy(&rec.chars(ISO_NAME_LENGTH)?)
                    .trim_end_matches(' ')
                    .to_string();
            }
            Ok(())
        })()
        .is_ok();
        for i in 1..=nu {
            // Each table READ sets `ios` again (`load_weak.f90:337-340`).
            ok = (|| -> Result<(), UnformattedError> {
                let mut rec = r.next_record()?;
                let mut vals = [0.0; WEAK_NUM_T9 * WEAK_NUM_LYERHO * 3];
                for v in &mut vals {
                    *v = rec.f64()?;
                }
                let t = self.weaklib_table_mut(i);
                let mut p = 0;
                for ii in 0..3 {
                    for j in 0..WEAK_NUM_LYERHO {
                        for k in 0..WEAK_NUM_T9 {
                            let idx = t.index(0, k, j, ii);
                            t.data[idx] = vals[p];
                            p += 1;
                        }
                    }
                }
                Ok(())
            })()
            .is_ok();
        }
        (ok, true)
    }

    /// `write_weak_cache` (`load_weak.f90:346-368`).
    fn write_weak_cache(&self) -> Option<Vec<u8>> {
        let n = self.num_weak_reactions;
        let mut w = SeqUnformattedWriter::new();
        w.i32(i32::try_from(n).ok()?);
        w.end_record().ok()?;
        for &v in &self.weak_lhs_nuclide_id {
            w.i32(v);
        }
        for &v in &self.weak_rhs_nuclide_id {
            w.i32(v);
        }
        for &v in &self.weak_reaclib_id {
            w.i32(v);
        }
        for s in &self.weak_lhs_nuclide_name {
            w.chars(s.as_bytes(), ISO_NAME_LENGTH);
        }
        for s in &self.weak_rhs_nuclide_name {
            w.chars(s.as_bytes(), ISO_NAME_LENGTH);
        }
        w.end_record().ok()?;
        for i in 1..=n {
            let Some(WeakRateTableEntry::Weaklib(t)) =
                self.weak_reactions_tables[i - 1].as_ref()
            else {
                return None;
            };
            for ii in 0..3 {
                for j in 0..WEAK_NUM_LYERHO {
                    for k in 0..WEAK_NUM_T9 {
                        w.f64(t.data[t.index(0, k, j, ii)]);
                    }
                }
            }
            w.end_record().ok()?;
        }
        Some(w.into_bytes())
    }

    /// `private_load_weak_tables` (`rates/private/load_weak.f90:154-464`).
    ///
    /// # Errors
    /// The `failed:` paths of upstream, `weaklib FATAL ERROR: unknown
    /// nuclide` (upstream `mesa_error`), and the setup of a table.
    #[allow(clippy::too_many_lines)]
    pub fn private_load_weak_tables(
        &mut self,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        let fail = |m: &str| {
            RatesInitError::new(
                "private_load_weak_tables",
                format!("failed: {m}"),
            )
        };
        let cache_filename =
            fchar(&format!("{}/weakreactions.bin", self.rates_cache_dir), 256);
        let mut cache_ok = false;
        let mut allocated = false;
        if self.rates_use_cache {
            if let Some(bytes) = self.open_old_bytes(&cache_filename) {
                (cache_ok, allocated) = self.read_weak_cache(bytes);
            }
        }

        if !cache_ok {
            if allocated {
                // `alloc` again: `allocate(weak_reactions_tables(...),
                // stat=ierr)` of an allocated array sets `ierr /= 0`
                // (`load_weak.f90:374-381`), then `failed('allocate')`.
                return Err(fail("allocate"));
            }
            let filename = fchar(
                &format!("{}/weakreactions.tables", self.weak_data_dir),
                256,
            );
            let text = self.open_old(&filename).ok_or_else(|| {
                RatesInitError::new(
                    "private_load_weak_tables",
                    format!("failed to open {filename}"),
                )
            })?;
            let mut f = FormattedIn::new(&text);
            loop {
                let s = f.read_a(256).ok_or_else(|| fail("read header"))?;
                let lt =
                    s.iter().rposition(|&c| c != b' ').map_or(0, |p| p + 1);
                if lt > 0 && s[0] == b'=' {
                    break;
                }
            }
            f.read_a(0).ok_or_else(|| fail("skip line"))?;
            // `read(iounit,*,iostat=ierr) num_weak_reactions`: list-directed,
            // blank records are skipped.
            let n = loop {
                let rec = f
                    .read_raw()
                    .ok_or_else(|| fail("read num_weak_reactions"))?;
                let t = rec.trim();
                if t.is_empty() {
                    continue;
                }
                let tok = t.split([' ', ',', '/', '\t']).next().unwrap_or("");
                break tok
                    .parse::<i32>()
                    .map_err(|_| fail("read num_weak_reactions"))?;
            };
            let nu = usize::try_from(n).unwrap_or(0);
            self.num_weak_reactions = nu;
            self.alloc_weak(nu);
            let mut lhs2 = String::new();
            let mut rhs2 = String::new();
            for i in 1..=nu {
                f.read_a(0).ok_or_else(|| fail("skip line"))?;
                let (mut weak_lhs, mut weak_rhs) =
                    (String::new(), String::new());
                if i % 2 == 1 {
                    f.read_a(0).ok_or_else(|| fail("skip line"))?;
                    f.read_a(0).ok_or_else(|| fail("skip line"))?;
                    let rec =
                        f.read_a(10).ok_or_else(|| fail("read lhs1, rhs1"))?;
                    let fix = |s: String| -> String {
                        match s.trim_end_matches(' ') {
                            "al-6" => "al26-1".to_string(),
                            "al*6" => "al26-2".to_string(),
                            _ => s,
                        }
                    };
                    let lhs1 = fix(cols(&rec, 1, 5));
                    let rhs1 = fix(cols(&rec, 6, 10));
                    let rec =
                        f.read_a(10).ok_or_else(|| fail("read lhs2, rhs2"))?;
                    lhs2 = fix(cols(&rec, 1, 5));
                    rhs2 = fix(cols(&rec, 6, 10));
                    f.read_a(0).ok_or_else(|| fail("skip line"))?;
                    f.read_a(0).ok_or_else(|| fail("skip line"))?;
                    weak_lhs = lhs1;
                    weak_rhs = rhs1;
                } else {
                    weak_lhs.clone_from(&lhs2);
                    weak_rhs.clone_from(&rhs2);
                }
                weak_lhs = adjust_name(&weak_lhs);
                weak_rhs = adjust_name(&weak_rhs);
                let id = Self::chem_get_iso_id(nuclides, &weak_lhs);
                if id <= 0 {
                    return Err(RatesInitError::new(
                        "private_load_weak_tables",
                        format!(
                            "weaklib FATAL ERROR: unknown nuclide {weak_lhs}"
                        ),
                    ));
                }
                self.weak_lhs_nuclide_id[i - 1] = id;
                let id = Self::chem_get_iso_id(nuclides, &weak_rhs);
                if id <= 0 {
                    return Err(RatesInitError::new(
                        "private_load_weak_tables",
                        format!(
                            "weaklib FATAL ERROR: unknown nuclide {weak_rhs}"
                        ),
                    ));
                }
                self.weak_reaclib_id[i - 1] = 0;
                self.weak_rhs_nuclide_id[i - 1] = id;
                self.weak_lhs_nuclide_name[i - 1] = weak_lhs;
                self.weak_rhs_nuclide_name[i - 1] = weak_rhs;
                for (ii, what) in
                    ["read ldecay", "read lcapture", "read lneutrino"]
                        .into_iter()
                        .enumerate()
                {
                    f.read_a(0).ok_or_else(|| fail("skip line"))?;
                    self.read_table(&mut f, i, ii).map_err(|()| fail(what))?;
                }
            }
            if self.rates_use_cache {
                if let Some(bytes) = self.write_weak_cache() {
                    let _ = self.write_file(&cache_filename, &bytes);
                }
            }
        }

        self.weak_reactions_dict = None;
        let mut dict: Option<IntegerDict> = None;
        for i in 1..=self.num_weak_reactions {
            let key = create_weak_dict_key(
                &self.weak_lhs_nuclide_name[i - 1],
                &self.weak_rhs_nuclide_name[i - 1],
            );
            dict.get_or_insert_with(IntegerDict::new)
                .define(&key, i64::try_from(i).unwrap_or(0));
        }
        let mut d = dict.ok_or_else(|| fail("integer_dict_create_hash"))?;
        d.create_hash()
            .map_err(|_| fail("integer_dict_create_hash"))?;
        self.weak_reactions_dict = Some(d);

        let bicubic = self.weak_bicubic;
        for i in 1..=self.num_weak_reactions {
            let t = self.weaklib_table_mut(i);
            setup_weaklib_table(t, bicubic).map_err(|e| {
                RatesInitError::new(
                    "private_load_weak_tables",
                    format!("failed: setup: {e}"),
                )
            })?;
        }
        Ok(())
    }

    /// `read_table` (`load_weak.f90:404-441`): `Err` where upstream leaves
    /// `ierr /= 0`. A row whose leading index is not `j` stops the table
    /// with `ierr = 0`, as upstream (the rest of the table keeps its
    /// previous contents).
    fn read_table(
        &mut self,
        f: &mut FormattedIn<'_>,
        i: usize,
        ii: usize,
    ) -> Result<(), ()> {
        for j in 1..=WEAK_NUM_LYERHO {
            let Some(buf) = f.read_a(256) else {
                return Err(());
            };
            let v = str_to_vector(&String::from_utf8_lossy(&buf), 50);
            let skip = v.vec.first().map_or(i32::MIN, |&x| fortran_int(x));
            let mut ierr = v.ierr;
            if v.null_at.is_some() {
                // `vec` keeps a stale value; treated like a bad row.
                ierr = 1;
            }
            if v.vec.len() < WEAK_NUM_T9 + 1 {
                ierr = -1;
            }
            if ierr != 0 {
                return Err(());
            }
            if i32::try_from(j).unwrap_or(0) != skip {
                return Ok(());
            }
            let t = self.weaklib_table_mut(i);
            for (k, &val) in v.vec.iter().enumerate().skip(1).take(WEAK_NUM_T9)
            {
                let idx = t.index(0, k - 1, j - 1, ii);
                t.data[idx] = val;
            }
        }
        Ok(())
    }

    /// `load_user_weak_tables` (`rates/private/load_weak.f90:467-707`).
    ///
    /// # Errors
    /// `failed to open weak rates list file`, a malformed list (`ierr =
    /// -1`), an unparsable rate name (upstream then uses undefined `lhs`,
    /// `rhs`), an unknown nuclide (upstream `mesa_error`) and a failed table
    /// read.
    pub fn load_user_weak_tables(
        &mut self,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        let fail = |m: String| RatesInitError::new("load_user_weak_tables", m);
        let mut dir = fchar(&self.rates_table_dir, 256);
        let mut filename = fchar(&format!("{dir}/weak_rate_list.txt"), 256);
        let text = if let Some(t) = self.open_old(&filename) {
            t
        } else {
            dir = fchar(&format!("{}/rate_tables", self.rates_dir), 256);
            filename = fchar(&format!("{dir}/weak_rate_list.txt"), 256);
            self.open_old(&filename).ok_or_else(|| {
                fail(format!("failed to open weak rates list file {filename}"))
            })?
        };
        let mut tok = Tokenizer::with_lengths(&text, 256, 256);
        loop {
            let rate_name = match tok.next_token() {
                Token::Eof => break,
                Token::Name(s) => s,
                other => {
                    return Err(fail(format!(
                        "expected a rate name, got {other:?}"
                    )))
                }
            };
            let (lhs, rhs) =
                parse_weak_rate_name(&rate_name, nuclides).ok_or_else(|| {
                    fail(format!(
                        "parse_weak_rate_name failed for '{rate_name}': lhs and \
                         rhs are then undefined (weak_support.f90:26-82)"
                    ))
                })?;
            let key = create_weak_dict_key(&lhs, &rhs);
            let ir_found = self
                .weak_reactions_dict
                .as_ref()
                .and_then(|d| d.lookup(&key))
                .unwrap_or(0);
            let ir = if ir_found <= 0 {
                // `extend` (`load_weak.f90:637-691`)
                self.num_weak_reactions += 1;
                self.weak_reaclib_id.push(0);
                self.weak_lhs_nuclide_name.push(String::new());
                self.weak_rhs_nuclide_name.push(String::new());
                self.weak_lhs_nuclide_id.push(0);
                self.weak_rhs_nuclide_id.push(0);
                self.weak_reactions_tables.push(None);
                let ir = self.num_weak_reactions;
                let id = Self::chem_get_iso_id(nuclides, &lhs);
                if id <= 0 {
                    return Err(fail(format!(
                        "weaklib FATAL ERROR: unknown nuclide {lhs}"
                    )));
                }
                self.weak_lhs_nuclide_id[ir - 1] = id;
                let id = Self::chem_get_iso_id(nuclides, &rhs);
                if id <= 0 {
                    return Err(fail(format!(
                        "weaklib FATAL ERROR: unknown nuclide {rhs}"
                    )));
                }
                self.weak_reaclib_id[ir - 1] = 0;
                self.weak_rhs_nuclide_id[ir - 1] = id;
                self.weak_lhs_nuclide_name[ir - 1] = lhs;
                self.weak_rhs_nuclide_name[ir - 1] = rhs;
                ir
            } else {
                usize::try_from(ir_found).unwrap_or(0)
            };
            let Token::String(rate_fname) = tok.next_token() else {
                return Err(fail(format!(
                    "expected a quoted file name after '{rate_name}'"
                )));
            };
            self.read_hd5_file(&dir, &rate_fname, ir)?;

            self.weak_reactions_dict = None;
            let mut dict: Option<IntegerDict> = None;
            for i in 1..=self.num_weak_reactions {
                let key = create_weak_dict_key(
                    &self.weak_lhs_nuclide_name[i - 1],
                    &self.weak_rhs_nuclide_name[i - 1],
                );
                dict.get_or_insert_with(IntegerDict::new)
                    .define(&key, i64::try_from(i).unwrap_or(0));
            }
            let mut d = dict.ok_or_else(|| {
                fail("failed: integer_dict_create_hash".into())
            })?;
            d.create_hash()
                .map_err(|_| fail("failed: integer_dict_create_hash".into()))?;
            self.weak_reactions_dict = Some(d);
            // The dict loop leaves `token`'s position `i` at
            // `num_weak_reactions + 1` (`load_weak.f90:567-572`).
            tok.set_position(self.num_weak_reactions + 1);
        }
        Ok(())
    }

    /// `read_hd5_file` of `load_user_weak_tables`
    /// (`rates/private/load_weak.f90:585-634`).
    ///
    /// # Errors
    /// A file the HDF5 reader cannot open or read, a rank or shape that
    /// differs from the table (`hdf5io_t` `error stop`), and a failed
    /// `setup`.
    pub fn read_hd5_file(
        &mut self,
        dir: &str,
        rate_fname: &str,
        ir: usize,
    ) -> Result<(), RatesInitError> {
        let fail = |m: String| RatesInitError::new("read_hd5_file", m);
        let filename = fchar(&format!("{dir}/{rate_fname}"), 256);
        let h5 = crate::h5::H5File::open(&self.path(&filename))
            .map_err(|e| fail(e.to_string()))?;
        let rank1 = |name: &str| -> Result<Vec<f64>, RatesInitError> {
            let (dims, v) =
                h5.read_f64_dataset(name).map_err(|e| fail(e.to_string()))?;
            if dims.len() != 1 {
                return Err(fail(format!("assertion SIZE(item_shape) == 1 failed for '{name}' (rank mismatch)")));
            }
            Ok(v)
        };
        let t9s = rank1("T9s")?;
        let ly = rank1("lYeRhos")?;
        let mut table = WeaklibRateTable::new(&t9s, &ly);
        let (nt, nr) = (t9s.len(), ly.len());
        for (ii, name) in
            ["ldecay", "lcapture", "lneutrino"].into_iter().enumerate()
        {
            let (dims, v) =
                h5.read_f64_dataset(name).map_err(|e| fail(e.to_string()))?;
            if dims.len() != 2 {
                return Err(fail(format!("assertion SIZE(item_shape) == 2 failed for '{name}' (rank mismatch)")));
            }
            // Fortran shape is the reversed C shape.
            if dims[1] != nt || dims[0] != nr {
                return Err(fail(format!(
                    "assertion ALL(item_shape == SHAPE(data)) failed for '{name}' (shape mismatch)"
                )));
            }
            for j in 0..nr {
                for k in 0..nt {
                    let idx = table.index(0, k, j, ii);
                    table.data[idx] = v[j * nt + k];
                }
            }
        }
        setup_weaklib_table(&mut table, self.weak_bicubic)
            .map_err(|e| fail(format!("failed: setup: {e}")))?;
        self.weak_reactions_tables[ir - 1] =
            Some(WeakRateTableEntry::Weaklib(table));
        Ok(())
    }
}

/// `adjust_name` (`load_weak.f90:393-401`).
fn adjust_name(nm: &str) -> String {
    let a = fadjustl(nm, ISO_NAME_LENGTH);
    match a.as_str() {
        "p" => "h1".to_string(),
        "n" => "neut".to_string(),
        _ => a,
    }
}
