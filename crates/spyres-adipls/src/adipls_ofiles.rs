// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS file-unit table and Fortran unit connections
//! (`adipls/adipack.c/gensr/ofiles.c.f:1-506`).
//!
//! `common/cofile/` holds the `(unit, file)` list that `ofiles` reads from the
//! parameter input, the `iopen` flags `openf` sets, and the names `filess`
//! that were actually opened. [`FortranUnits`] holds the gfortran unit
//! connections those routines open, so that ADIPLS writes its unformatted
//! output files as the reference build does:
//!
//! - an unformatted sequential record is a 4-byte little-endian length, the
//!   payload and the length again (gfortran default record markers);
//! - a formatted record is its characters followed by a newline;
//! - `OPEN` of a file that exists and is not positioned at its end writes
//!   from the start, and the first record written makes the file end after
//!   it (a sequential write leaves the written record last);
//! - a `WRITE` to a unit that is not connected opens `fort.<unit>` with
//!   status `unknown` in the form of the statement, except the preconnected
//!   units 6 (standard output) and 0 (standard error);
//! - `CLOSE` of a unit that is not connected does nothing;
//! - `OPEN` on a connected unit with the same file only checks that `STATUS`
//!   (other than `old`) and `FORM` are unchanged; with a different file it
//!   closes the unit first.
//!
//! Relative file names are resolved against the I/O directory, which stands
//! for the working directory of the MESA run (the case directory).

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::AdiplsError;
use crate::gensr_ode::length;
use crate::parser::AdiFileUnit;
use crate::print;

/// Number of entries in `common/cofile/` (`ofiles.c.f:46`, `ids(99)`).
pub const COFILE_MAX: usize = 99;
/// Length of the `character*280` file names (`ofiles.c.f:45`).
const FILE_LEN: usize = 280;

/// Form of a Fortran connection (`form=` of `OPEN`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitForm {
    /// `form='formatted'`.
    Formatted,
    /// `form='unformatted'`.
    Unformatted,
}

/// `status=` of `OPEN` as `openf` passes it (`ofiles.c.f:300-308`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitStatus {
    /// `'old'`: the file must exist.
    Old,
    /// `'new'`: the file must not exist.
    New,
    /// `'unknown'`: created if missing.
    Unknown,
}

/// A record written to a Fortran unit, in statement order.
#[derive(Debug, Clone, PartialEq)]
pub struct UnitWrite {
    /// Fortran unit number.
    pub unit: i32,
    /// Form of the data transfer statement.
    pub form: UnitForm,
    /// Record payload (without record markers or newline).
    pub payload: Vec<u8>,
}

impl UnitWrite {
    /// An unformatted record from `f64` and `i32` items in list order.
    #[must_use]
    pub fn unformatted(unit: i32, items: &[UnfItem<'_>]) -> Self {
        let mut payload = Vec::new();
        for item in items {
            match item {
                UnfItem::F64(v) => payload.extend_from_slice(&v.to_le_bytes()),
                UnfItem::F64s(vs) => {
                    for v in *vs {
                        payload.extend_from_slice(&v.to_le_bytes());
                    }
                }
                UnfItem::I32(v) => payload.extend_from_slice(&v.to_le_bytes()),
                UnfItem::Bits(ws) => {
                    for w in *ws {
                        payload.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
        }
        Self {
            unit,
            form: UnitForm::Unformatted,
            payload,
        }
    }
}

/// One item of an unformatted output list.
#[derive(Debug, Clone, Copy)]
pub enum UnfItem<'a> {
    /// A `real(dp)` scalar.
    F64(f64),
    /// `real(dp)` values in list order.
    F64s(&'a [f64]),
    /// A default `integer`.
    I32(i32),
    /// 8-byte words written as their stored bits (an array that holds
    /// integers by `equivalence`, such as `csummm`).
    Bits(&'a [u64]),
}

/// `common/cofile/` (`ofiles.c.f:45-46`), zero-initialized by `block data
/// blopen` (`ofiles.c.f:477-489`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cofile {
    /// Number of entries (`nfiles`).
    pub nfiles: usize,
    /// Unit numbers (`ids`).
    pub ids: Vec<i32>,
    /// File names (`file`, trailing blanks dropped).
    pub file: Vec<String>,
    /// Open flags (`iopen`): `0` not opened, `1`/`2` opened (2 newly),
    /// `-1` scratch.
    pub iopen: Vec<i32>,
    /// Names actually opened (`filess`).
    pub filess: Vec<String>,
}

impl Default for Cofile {
    fn default() -> Self {
        Self {
            nfiles: 0,
            ids: vec![0; COFILE_MAX],
            file: vec![String::new(); COFILE_MAX],
            iopen: vec![0; COFILE_MAX],
            filess: vec![String::new(); COFILE_MAX],
        }
    }
}

/// Assign to a `character*280` variable: truncate to 280 characters and
/// drop trailing blanks (Fortran comparisons pad with blanks).
/// `s` as a `character*280` variable holds it: blank-padded to 280.
#[must_use]
pub(crate) fn pad280(s: &str) -> String {
    format!("{s:<FILE_LEN$}")
}

fn char280(s: &str) -> String {
    let t: String = s.chars().take(FILE_LEN).collect();
    t.trim_end_matches(' ').to_owned()
}

fn cofile_overflow(routine: &str, lines: &str) -> AdiplsError {
    AdiplsError::InvalidModel {
        message: format!(
            "{routine} adds a 100th entry to common/cofile/, whose arrays \
             hold 99 (gensr/ofiles.c.f:{lines}); upstream writes past them, \
             which is undefined (#169)"
        ),
    }
}

impl Cofile {
    /// `ofiles` (`ofiles.c.f:1-87`): write the input-format notes to
    /// `istdou` (`:56-59`), append the `(unit, file)` pairs of the parameter
    /// input, which the parser has read up to the first negative unit or
    /// end of input, with `'0'` already replaced by `/dev/null` (`:61-73`),
    /// and list every entry on `istdou` (`:79-86`).
    ///
    /// # Errors
    /// Returns an error past 99 entries (#169).
    pub fn ofiles(&mut self, files: &[AdiFileUnit]) -> Result<(), AdiplsError> {
        let istdou = print::istdou();
        print::wlist(
            istdou,
            &[print::fs("Input format: <unit number>   <file name>")],
        )?;
        print::wlist(
            istdou,
            &[print::fs("input ends with EOF or a line containing -1.")],
        )?;
        print::wlist(
            istdou,
            &[print::fs(
                "if file name is given as 0, /dev/null is used for the file.",
            )],
        )?;
        for f in files {
            if self.nfiles >= COFILE_MAX {
                return Err(cofile_overflow("ofiles", "70-72"));
            }
            self.nfiles += 1;
            self.ids[self.nfiles - 1] = f.unit;
            self.file[self.nfiles - 1] = char280(&f.path);
        }
        // `100 format(/' files set in s/r ofiles:'/)`, then `110 format(i3,
        // 2x,'''',a,'''      @')` with the whole `character*280` name, and
        // `120 format('-1      ''''          @')`.
        print::wfmt(istdou, "(/' files set in s/r ofiles:'/)", &[])?;
        for n in 0..self.nfiles {
            print::wfmt(
                istdou,
                "(i3,2x,'''',a,'''      @')",
                &[print::fi(self.ids[n]), print::fs(&pad280(&self.file[n]))],
            )?;
        }
        print::wfmt(istdou, "('-1      ''''          @')", &[])?;
        Ok(())
    }

    /// The 1-based entry of unit `idsst` (the first match).
    fn find(&self, idsst: i32) -> Option<usize> {
        self.ids[..self.nfiles]
            .iter()
            .position(|&id| id == idsst)
            .map(|i| i + 1)
    }

    /// `stfile` (`ofiles.c.f:88-123`): the 1-based entry of unit `idsst`
    /// (the first match), or `None` for `nfst = -1`, after listing the
    /// files on `istdou` (`:114-118`).
    #[must_use]
    pub fn stfile(&self, idsst: i32) -> Option<usize> {
        let nfst = self.find(idsst);
        if nfst.is_none() {
            let istdou = print::istdou();
            // Fixed formats of an integer and a string: the engine
            // cannot fail on them.
            let _ = print::wfmt(
                istdou,
                "(/i4,' not found'//' List of files available:')",
                &[print::fi(idsst)],
            );
            for i in 0..self.nfiles {
                let lfile = length(&self.file[i]);
                let _ = print::wfmt(
                    istdou,
                    "(i4,3x,a)",
                    &[
                        print::fi(self.ids[i]),
                        print::fs(&self.file[i][..lfile]),
                    ],
                );
            }
        }
        nfst
    }

    /// `addfil` (`ofiles.c.f:125-163`): replace the file of unit `idsnew`
    /// or append a new entry, and clear its `iopen`.
    ///
    /// # Errors
    /// Returns an error past 99 entries (#169).
    pub fn addfil(
        &mut self,
        idsnew: i32,
        new_file: &str,
    ) -> Result<(), AdiplsError> {
        let istdpr = print::istdpr();
        let nfst = if let Some(n) = self.find(idsnew) {
            n
        } else {
            if istdpr > 0 {
                print::wfmt(
                    istdpr,
                    "(/' File number ',i3,' added to list'/)",
                    &[print::fi(idsnew)],
                )?;
            }
            if self.nfiles >= COFILE_MAX {
                return Err(cofile_overflow("addfil", "151-153"));
            }
            self.nfiles += 1;
            self.ids[self.nfiles - 1] = idsnew;
            self.nfiles
        };
        self.file[nfst - 1] = char280(new_file);
        if istdpr > 0 {
            print::wfmt(
                istdpr,
                "(/' New unit, file:',i3,2x,a/)",
                &[
                    print::fi(self.ids[nfst - 1]),
                    print::fs(&pad280(&self.file[nfst - 1])),
                ],
            )?;
        }
        self.iopen[nfst - 1] = 0;
        Ok(())
    }

    /// `opnfil` (`ofiles.c.f:165-203`): `.true.` if unit `idsst` is listed
    /// (the last match is taken, as upstream's loop has no exit).
    #[must_use]
    pub fn opnfil(&self, idsst: i32) -> bool {
        self.ids[..self.nfiles].contains(&idsst)
    }

    /// `nscfil` (`ofiles.c.f:205-231`): `.true.` if unit `idsst` is listed
    /// and was opened as a normal (not scratch) file.
    #[must_use]
    pub fn nscfil(&self, idsst: i32) -> bool {
        if idsst <= 0 {
            return false;
        }
        self.stfile(idsst)
            .is_some_and(|nfst| self.iopen[nfst - 1] > 0)
    }

    /// `newfil` (`ofiles.c.f:233-264`): `.true.` if unit `idsst` was newly
    /// opened as a normal file; marks it as old.
    pub fn newfil(&mut self, idsst: i32) -> bool {
        if idsst <= 0 {
            return false;
        }
        let Some(nfst) = self.stfile(idsst) else {
            return false;
        };
        if self.iopen[nfst - 1] < 0 {
            return false;
        }
        let newfil = self.iopen[nfst - 1] > 1;
        self.iopen[nfst - 1] = 1;
        newfil
    }
}

/// A gfortran unit connection.
#[derive(Debug)]
struct Connection {
    /// Resolved path of the connected file.
    path: PathBuf,
    /// `status=` the unit was opened with.
    status: UnitStatus,
    /// `form=` of the connection.
    form: UnitForm,
    /// Handle, opened (truncating the file) at the first write.
    handle: Option<File>,
}

/// gfortran unit connections of an ADIPLS instance.
#[derive(Debug)]
pub struct FortranUnits {
    dir: PathBuf,
    conn: BTreeMap<i32, Connection>,
}

fn io_err(path: &Path, what: &str, e: &std::io::Error) -> AdiplsError {
    AdiplsError::Io {
        path: Some(path.display().to_string()),
        message: format!("{what}: {e}"),
    }
}

impl FortranUnits {
    /// Connections resolved against `dir` (the run's working directory).
    #[must_use]
    pub fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            conn: BTreeMap::new(),
        }
    }

    /// The I/O directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Resolve later opens against `dir`; connected units keep their files.
    pub fn set_dir(&mut self, dir: PathBuf) {
        self.dir = dir;
    }

    fn resolve(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    /// Whether `unit` is connected.
    #[must_use]
    pub fn is_connected(&self, unit: i32) -> bool {
        self.conn.contains_key(&unit)
    }

    /// The file `unit` is connected to.
    #[must_use]
    pub fn connected_path(&self, unit: i32) -> Option<&Path> {
        self.conn.get(&unit).map(|c| c.path.as_path())
    }

    /// `open(unit, file=name, status=status, form=form)`.
    ///
    /// # Errors
    /// Returns the gfortran runtime errors that terminate upstream: `old`
    /// for a missing file, `new` for an existing one, a changed `STATUS` or
    /// `FORM` on a reopen of the same file, or a file that cannot be created.
    pub fn open(
        &mut self,
        unit: i32,
        name: &str,
        status: UnitStatus,
        form: UnitForm,
    ) -> Result<(), AdiplsError> {
        self.sync()?;
        let path = self.resolve(name);
        if let Some(c) = self.conn.get(&unit) {
            if c.path == path {
                if status != UnitStatus::Old && status != c.status {
                    return Err(io_err(
                        &path,
                        "Cannot change STATUS parameter in OPEN statement",
                        &std::io::Error::other("gfortran runtime error"),
                    ));
                }
                if form != c.form {
                    return Err(io_err(
                        &path,
                        "Cannot change FORM parameter in OPEN statement",
                        &std::io::Error::other("gfortran runtime error"),
                    ));
                }
                return Ok(());
            }
            self.close(unit)?;
        }
        let exists = path.exists();
        match status {
            UnitStatus::Old if !exists => {
                return Err(io_err(
                    &path,
                    "Cannot open file: STATUS='OLD' and file does not exist",
                    &std::io::Error::from(std::io::ErrorKind::NotFound),
                ));
            }
            UnitStatus::New if exists => {
                return Err(io_err(
                    &path,
                    "Cannot open file: STATUS='NEW' and file exists",
                    &std::io::Error::from(std::io::ErrorKind::AlreadyExists),
                ));
            }
            _ => {}
        }
        if !exists {
            OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)
                .map_err(|e| io_err(&path, "Cannot open file", &e))?;
        }
        self.conn.insert(
            unit,
            Connection {
                path,
                status,
                form,
                handle: None,
            },
        );
        Ok(())
    }

    /// `close(unit)`; nothing happens for a unit that is not connected.
    ///
    /// # Errors
    /// Returns an I/O error from writing the pending print records.
    pub fn close(&mut self, unit: i32) -> Result<(), AdiplsError> {
        self.sync()?;
        if let Some(mut c) = self.conn.remove(&unit) {
            if let Some(h) = c.handle.as_mut() {
                let _ = h.flush();
            }
        }
        Ok(())
    }

    /// Write the formatted records ADIPLS has printed since the last unit
    /// operation (`crate::print`), so that they reach the files their
    /// units are connected to at the time of the `WRITE`.
    ///
    /// # Errors
    /// Returns the errors of [`Self::write`].
    pub fn sync(&mut self) -> Result<(), AdiplsError> {
        for w in crate::print::take() {
            self.write_one(&w)?;
        }
        Ok(())
    }

    /// `call flush(unit)`.
    ///
    /// # Errors
    /// Returns an I/O error from the flush.
    pub fn flush(&mut self, unit: i32) -> Result<(), AdiplsError> {
        self.sync()?;
        if let Some(c) = self.conn.get_mut(&unit) {
            if let Some(h) = c.handle.as_mut() {
                h.flush().map_err(|e| io_err(&c.path, "flush", &e))?;
            }
        }
        Ok(())
    }

    /// Write one record; an unconnected unit is first opened as
    /// `fort.<unit>` with status `unknown` in the form of the statement.
    ///
    /// # Errors
    /// Returns a form mismatch (a gfortran runtime error) or an I/O error.
    pub fn write(&mut self, w: &UnitWrite) -> Result<(), AdiplsError> {
        self.sync()?;
        self.write_one(w)
    }

    fn write_one(&mut self, w: &UnitWrite) -> Result<(), AdiplsError> {
        // Units 6 and 0 are preconnected to standard output and error.
        if !self.conn.contains_key(&w.unit)
            && (w.unit == 6 || w.unit == 0)
            && w.form == UnitForm::Formatted
        {
            let text = String::from_utf8_lossy(&w.payload);
            if w.unit == 6 {
                println!("{text}");
            } else {
                eprintln!("{text}");
            }
            return Ok(());
        }
        if !self.conn.contains_key(&w.unit) {
            self.open(
                w.unit,
                &format!("fort.{}", w.unit),
                UnitStatus::Unknown,
                w.form,
            )?;
        }
        let c = self.conn.get_mut(&w.unit).ok_or_else(|| AdiplsError::Io {
            path: None,
            message: format!("unit {} not connected", w.unit),
        })?;
        if c.form != w.form {
            return Err(io_err(
                &c.path,
                "data transfer form differs from the connection form",
                &std::io::Error::other("gfortran runtime error"),
            ));
        }
        if c.handle.is_none() {
            let h = OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&c.path)
                .map_err(|e| io_err(&c.path, "Cannot write file", &e))?;
            c.handle = Some(h);
        }
        let path = c.path.clone();
        let h = c.handle.as_mut().ok_or_else(|| AdiplsError::Io {
            path: None,
            message: String::from("unit handle missing"),
        })?;
        let mut buf = Vec::with_capacity(w.payload.len() + 8);
        match w.form {
            UnitForm::Unformatted => {
                let len = i32::try_from(w.payload.len()).map_err(|_| {
                    AdiplsError::Io {
                        path: Some(path.display().to_string()),
                        message: String::from(
                            "unformatted record longer than one 4-byte \
                             record marker holds (subrecords not reproduced)",
                        ),
                    }
                })?;
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&w.payload);
                buf.extend_from_slice(&len.to_le_bytes());
            }
            UnitForm::Formatted => {
                buf.extend_from_slice(&w.payload);
                buf.push(b'\n');
            }
        }
        h.write_all(&buf).map_err(|e| io_err(&path, "write", &e))
    }
}

/// `common/cofile/`, the `save`d `nnul` of `openf` (`ofiles.c.f:291-292`),
/// the `common/trl_param/` trailer (`data trailer_par /''/`, `:288`) and the
/// unit connections: the file state of one ADIPLS instance.
#[derive(Debug)]
pub struct AdiplsIo {
    /// `common/cofile/`.
    pub cofile: Cofile,
    /// Unit connections.
    pub units: FortranUnits,
    /// `nnul` of `openf`, zero at load.
    pub nnul: i32,
    /// `trailer_par` of `common/trl_param/`.
    pub trailer_par: String,
}

/// `openf`'s full status from its first character (`ofiles.c.f:300-308`).
/// `stat1` as `openf` sets it (`ofiles.c.f:300-308, 316-320`).
const fn status_name(s: UnitStatus) -> &'static str {
    match s {
        UnitStatus::Old => "old",
        UnitStatus::New => "new",
        UnitStatus::Unknown => "unknown",
    }
}

/// `form1` as `openf` sets it (`ofiles.c.f:325-329`).
const fn form_name(f: UnitForm) -> &'static str {
    match f {
        UnitForm::Formatted => "formatted",
        UnitForm::Unformatted => "unformatted",
    }
}

fn full_status(status: &str) -> UnitStatus {
    match status.as_bytes().first() {
        Some(b'o') => UnitStatus::Old,
        Some(b'n') => UnitStatus::New,
        _ => UnitStatus::Unknown,
    }
}

fn with_trailer(status: &str) -> bool {
    let s2: String = status.chars().take(2).collect();
    s2 == "ut" || s2 == "nt" || s2 == "ot"
}

/// `system_clock` count of a default integer (milliseconds).
fn system_clock_i4() -> i32 {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    // Wrapped to the default-integer range.
    let wrapped = ms % (1_u128 << 31);
    i32::try_from(wrapped).unwrap_or(0)
}

impl AdiplsIo {
    /// The file state at load: an empty `common/cofile/` and no connections.
    #[must_use]
    pub fn new(dir: PathBuf) -> Self {
        Self {
            cofile: Cofile::default(),
            units: FortranUnits::new(dir),
            nnul: 0,
            trailer_par: String::new(),
        }
    }

    /// `openf(id, status, form)` (`ofiles.c.f:266-389`).
    ///
    /// # Errors
    /// Returns the upstream `stop` when unit `id` is not listed (`:297`,
    /// `:388`), and the runtime errors of [`FortranUnits::open`].
    pub fn openf(
        &mut self,
        id: i32,
        status: &str,
        form: &str,
    ) -> Result<(), AdiplsError> {
        let Some(nfin) = self.cofile.stfile(id) else {
            return Err(AdiplsError::Solver {
                routine: "openf",
                message: format!(
                    "unit {id} not in common/cofile/; upstream stops \
                     (adipls/adipack.c/gensr/ofiles.c.f:297, 388)"
                ),
            });
        };
        let k = nfin - 1;
        let mut stat1 = full_status(status);
        let mut scratch = status.as_bytes().first() == Some(&b's');
        if self.cofile.file[k] == "/dev/null" {
            self.nnul = (self.nnul + 1).min(9);
            if self.nnul == 1 {
                stat1 = UnitStatus::Old;
                scratch = false;
            } else {
                scratch = true;
            }
        }
        let form1 = if form.as_bytes().first() == Some(&b'u') {
            UnitForm::Unformatted
        } else {
            UnitForm::Formatted
        };
        if scratch {
            // `ofiles.c.f:328-344`: 'scratch/ttt.'//stime//'.'//ss1 with
            // `stime` the `i10` of `system_clock` and `ss1` the `i1` of
            // `nnul`, opened with status 'unknown'.
            let files =
                format!("scratch/ttt.{:>10}.{}", system_clock_i4(), self.nnul);
            if self.cofile.iopen[k] == -1 {
                print::wfmt(
                    print::istdou(),
                    "(2a)",
                    &[
                        print::fs("Scratch file already open: "),
                        print::fs(&pad280(&self.cofile.filess[k])),
                    ],
                )?;
            } else {
                print::wfmt(
                    print::istdou(),
                    "(2a)",
                    &[print::fs("Scratch file: "), print::fs(&pad280(&files))],
                )?;
                self.units.open(id, &files, UnitStatus::Unknown, form1)?;
                self.cofile.iopen[k] = -1;
                self.cofile.filess[k] = char280(&files);
            }
            let istdpr = print::istdpr();
            if istdpr > 0 {
                // `110 format(' open(',i3,',status=',a,',form=',a,')')`
                // with `stat1 = 'scratch'` (`ofiles.c.f:357, 386`).
                print::wfmt(
                    istdpr,
                    "(' open(',i3,',status=',a,',form=',a,')')",
                    &[
                        print::fi(id),
                        print::fs(&pad280("scratch")),
                        print::fs(&pad280(form_name(form1))),
                    ],
                )?;
            }
        } else {
            let mut files = self.cofile.file[k].clone();
            if with_trailer(status) && files != "/dev/null" {
                files.push_str(&self.trailer_par);
                files = char280(&files);
            }
            self.units.open(id, &files, stat1, form1)?;
            self.cofile.iopen[k] = 2;
            let istdpr = print::istdpr();
            if istdpr > 0 {
                // `100 format(' open(',i3,',file=',a30,',status=',a10,
                // ',form=',a10,')')` (`ofiles.c.f:379, 385`).
                print::wfmt(
                    istdpr,
                    "(' open(',i3,',file=',a30,',status=',a10,',form=',a10,')')",
                    &[
                        print::fi(id),
                        print::fs(&pad280(&files)),
                        print::fs(&pad280(status_name(stat1))),
                        print::fs(&pad280(form_name(form1))),
                    ],
                )?;
            }
            self.cofile.filess[k] = files;
        }
        Ok(())
    }

    /// `openfc(id, idp, status, form)` (`ofiles.c.f:391-433`): open only for
    /// a new unit or a changed trailer, closing unit `idp` first.
    ///
    /// # Errors
    /// Returns the upstream `stop 'Error in openfc'` when unit `id` is not
    /// listed (`:414`, `:432`), and the errors of [`Self::openf`].
    pub fn openfc(
        &mut self,
        id: i32,
        idp: &mut i32,
        status: &str,
        form: &str,
    ) -> Result<(), AdiplsError> {
        let Some(nfin) = self.cofile.stfile(id) else {
            return Err(AdiplsError::Solver {
                routine: "openfc",
                message: format!(
                    "unit {id} not in common/cofile/; upstream stops \
                     'Error in openfc' (adipls/adipack.c/gensr/ofiles.c.f:414, 432)"
                ),
            });
        };
        let mut newfile = false;
        if with_trailer(status) {
            let mut files = self.cofile.file[nfin - 1].clone();
            if files != "/dev/null" {
                files.push_str(&self.trailer_par);
                files = char280(&files);
            }
            newfile = files != self.cofile.filess[nfin - 1];
        }
        newfile = newfile || id != *idp;
        if newfile {
            if *idp > 0 {
                self.units.close(*idp)?;
            }
            self.openf(id, status, form)?;
            *idp = id;
        }
        Ok(())
    }

    /// `openfs(id, fn, status, form)` (`ofiles.c.f:435-454`).
    ///
    /// # Errors
    /// Returns an error past 99 entries (#169) and the errors of
    /// [`Self::openf`].
    pub fn openfs(
        &mut self,
        id: i32,
        fname: &str,
        status: &str,
        form: &str,
    ) -> Result<(), AdiplsError> {
        if self.cofile.nfiles >= COFILE_MAX {
            return Err(cofile_overflow("openfs", "448-450"));
        }
        self.cofile.nfiles += 1;
        let n = self.cofile.nfiles - 1;
        self.cofile.ids[n] = id;
        self.cofile.file[n] = char280(fname);
        self.openf(id, status, form)
    }

    /// `close_file(idsst)` (`ofiles.c.f:491-506`).
    ///
    /// # Errors
    /// Upstream writes `iopen(-1)` for a unit not listed, outside the
    /// array (#169).
    pub fn close_file(&mut self, idsst: i32) -> Result<(), AdiplsError> {
        let Some(nfs) = self.cofile.stfile(idsst) else {
            return Err(AdiplsError::InvalidModel {
                message: format!(
                    "close_file({idsst}) sets iopen(-1) for a unit not in \
                     common/cofile/ (adipls/adipack.c/gensr/ofiles.c.f:502-503), outside the \
                     array, which is undefined (#169)"
                ),
            });
        };
        self.cofile.iopen[nfs - 1] = 0;
        self.units.close(idsst)?;
        Ok(())
    }

    /// `dmpfil(idsdmp)` (`ofiles.c.f:456-475`): the records of format 100
    /// and 110 for every opened entry.
    #[must_use]
    pub fn dmpfil(&self, idsdmp: i32) -> Vec<UnitWrite> {
        let rec = |s: String| UnitWrite {
            unit: idsdmp,
            form: UnitForm::Formatted,
            payload: s.into_bytes(),
        };
        // `100 format(' Assignment of unit numbers to files:'/)`.
        let mut out = vec![
            rec(String::from(" Assignment of unit numbers to files:")),
            rec(String::new()),
        ];
        for n in 0..self.cofile.nfiles {
            if self.cofile.iopen[n] != 0 {
                // `110 format(i3,':',2x,a)` with `filout(1:ll)`.
                out.push(rec(format!(
                    "{}:  {}",
                    fmt_i3(self.cofile.ids[n]),
                    self.cofile.file[n]
                )));
            }
        }
        out
    }

    /// Write records in order.
    ///
    /// # Errors
    /// Returns the errors of [`FortranUnits::write`].
    pub fn write_all(
        &mut self,
        writes: &[UnitWrite],
    ) -> Result<(), AdiplsError> {
        for w in writes {
            self.units.write(w)?;
        }
        Ok(())
    }
}

/// gfortran `i3`: right-justified in 3 columns, `***` when it does not fit.
#[must_use]
pub fn fmt_i3(v: i32) -> String {
    let s = v.to_string();
    if s.len() > 3 {
        String::from("***")
    } else {
        format!("{s:>3}")
    }
}
