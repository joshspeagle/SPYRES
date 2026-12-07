// SPDX-License-Identifier: GPL-3.0-or-later
//! `HelmTable` data structure, grid coordinate arrays (`d`, `t`, differences,
//! and reciprocals), full `2701 x 1001` table loader, and 4-corner cell
//! stencil extraction (`eos/private/helm_alloc.f90`).

use std::io::BufRead;
use std::sync::OnceLock;

use spyres_math::exp10 as helm_exp10;

use crate::helm::table_io::{
    load_or_build_full_helm_vertices, parse_helm_ascii_reader,
};
use crate::types::EosError;

/// Number of electron density grid points (`log10(rho * Y_e)` from `-12` to `15`).
pub const HELM_IMAX: usize = 2701;
/// Number of temperature grid points (`log10(T)` from `3` to `13`).
pub const HELM_JMAX: usize = 1001;
/// Minimum `log10(T)` of the `HELM` table (`3.0`).
pub const HELM_LOGTLO: f64 = 3.0;
/// Maximum `log10(T)` of the `HELM` table (`13.0`).
pub const HELM_LOGTHI: f64 = 13.0;
/// Minimum `log10(rho * Y_e)` of the `HELM` table (`-12.0`).
pub const HELM_LOGDLO: f64 = -12.0;
/// Maximum `log10(rho * Y_e)` of the `HELM` table (`15.0`).
pub const HELM_LOGDHI: f64 = 15.0;
/// Grid spacing in `log10(T)` (`0.01`).
pub const HELM_LOGTSTP: f64 =
    (HELM_LOGTHI - HELM_LOGTLO) / ((HELM_JMAX - 1) as f64);
/// Reciprocal grid spacing in `log10(T)` (`100.0`).
pub const HELM_LOGTSTPI: f64 = 1.0 / HELM_LOGTSTP;
/// Grid spacing in `log10(rho * Y_e)` (`0.01`).
pub const HELM_LOGDSTP: f64 =
    (HELM_LOGDHI - HELM_LOGDLO) / ((HELM_IMAX - 1) as f64);
/// Reciprocal grid spacing in `log10(rho * Y_e)` (`100.0`).
pub const HELM_LOGDSTPI: f64 = 1.0 / HELM_LOGDSTP;

/// The 21 tabulated values at a single `(i, j)` grid vertex of the `HELM` table.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HelmVertex {
    /// Free energy and its 8 partial derivatives `[f, fd, ft, fdd, ftt, fdt, fddt, fdtt, fddtt]`.
    pub f: [f64; 9],
    /// Pressure derivative table `[dpdf, dpdfd, dpdft, dpdfdt]`.
    pub dpdf: [f64; 4],
    /// Electron chemical potential table `[ef, efd, eft, efdt]`.
    pub ef: [f64; 4],
    /// Electron number density table `[xf, xfd, xft, xfdt]`.
    pub xf: [f64; 4],
}

/// Extracted 4-corner stencil (`fi` in `helm.f90`) and cell geometry for one `(iat, jat)` cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HelmCell {
    /// 1-based electron density cell index (`1..HELM_IMAX`).
    pub iat: usize,
    /// 1-based temperature cell index (`1..HELM_JMAX`).
    pub jat: usize,
    /// Lower density bound `d[iat]`, upper bound `d[iat+1]`, and step widths.
    pub d_lo: f64,
    /// Upper density bound `d[iat+1]`.
    pub d_hi: f64,
    /// Density cell width `dd_sav[iat]`.
    pub dd: f64,
    /// Squared density cell width `dd2_sav[iat]`.
    pub dd2: f64,
    /// Reciprocal density cell width `ddi_sav[iat]`.
    pub ddi: f64,
    /// Reciprocal squared density cell width `dd2i_sav[iat]`.
    pub dd2i: f64,
    /// Reciprocal cubed density cell width `dd3i_sav[iat]`.
    pub dd3i: f64,
    /// Lower temperature bound `t[jat]`.
    pub t_lo: f64,
    /// Upper temperature bound `t[jat+1]`.
    pub t_hi: f64,
    /// Temperature cell width `dt_sav[jat]`.
    pub dth: f64,
    /// Squared temperature cell width `dt2_sav[jat]`.
    pub dt2: f64,
    /// Reciprocal temperature cell width `dti_sav[jat]`.
    pub dti: f64,
    /// Reciprocal squared temperature cell width `dt2i_sav[jat]`.
    pub dt2i: f64,
    /// Reciprocal cubed temperature cell width `dt3i_sav[jat]`.
    pub dt3i: f64,
    /// Packed 36-element biquintic free-energy stencil (`fi[0..36]` in `helm.f90`).
    pub fi_f: [f64; 36],
    /// Packed 16-element bicubic `dpdf` stencil (`fi[0..16]`).
    pub fi_dpdf: [f64; 16],
    /// Packed 16-element bicubic `ef` stencil (`fi[0..16]`).
    pub fi_ef: [f64; 16],
    /// Packed 16-element bicubic `xf` stencil (`fi[0..16]`).
    pub fi_xf: [f64; 16],
}

/// Complete Helmholtz (`HELM`) table state corresponding to `Helm_Table` in `eos_def.f90`.
#[derive(Debug, Clone)]
pub struct HelmTable {
    /// Number of density points (`2701`).
    pub imax: usize,
    /// Number of temperature points (`1001`).
    pub jmax: usize,
    /// Minimum `log10(T)` (`3.0`).
    pub logtlo: f64,
    /// Maximum `log10(T)` (`13.0`).
    pub logthi: f64,
    /// Minimum `log10(rho * Y_e)` (`-12.0`).
    pub logdlo: f64,
    /// Maximum `log10(rho * Y_e)` (`15.0`).
    pub logdhi: f64,
    /// Minimum temperature `10^logtlo`.
    pub templo: f64,
    /// Maximum temperature `10^logthi`.
    pub temphi: f64,
    /// Minimum electron density `10^logdlo`.
    pub denlo: f64,
    /// Maximum electron density `10^logdhi`.
    pub denhi: f64,
    /// Step in `log10(T)` (`0.01`).
    pub logtstp: f64,
    /// Reciprocal step in `log10(T)` (`100.0`).
    pub logtstpi: f64,
    /// Step in `log10(rho * Y_e)` (`0.01`).
    pub logdstp: f64,
    /// Reciprocal step in `log10(rho * Y_e)` (`100.0`).
    pub logdstpi: f64,
    /// Electron density grid `d[0..imax]`.
    pub d: Vec<f64>,
    /// Temperature grid `t[0..jmax]`.
    pub t: Vec<f64>,
    /// Temperature step widths `dt_sav[0..jmax-1]`.
    pub dt_sav: Vec<f64>,
    /// Squared temperature step widths `dt2_sav[0..jmax-1]`.
    pub dt2_sav: Vec<f64>,
    /// Reciprocal temperature step widths `dti_sav[0..jmax-1]`.
    pub dti_sav: Vec<f64>,
    /// Reciprocal squared temperature step widths `dt2i_sav[0..jmax-1]`.
    pub dt2i_sav: Vec<f64>,
    /// Reciprocal cubed temperature step widths `dt3i_sav[0..jmax-1]`.
    pub dt3i_sav: Vec<f64>,
    /// Density step widths `dd_sav[0..imax-1]`.
    pub dd_sav: Vec<f64>,
    /// Squared density step widths `dd2_sav[0..imax-1]`.
    pub dd2_sav: Vec<f64>,
    /// Reciprocal density step widths `ddi_sav[0..imax-1]`.
    pub ddi_sav: Vec<f64>,
    /// Reciprocal squared density step widths `dd2i_sav[0..imax-1]`.
    pub dd2i_sav: Vec<f64>,
    /// Reciprocal cubed density step widths `dd3i_sav[0..imax-1]`.
    pub dd3i_sav: Vec<f64>,
    /// Apply `HELM` Coulomb corrections (`Helm_Table% with_coulomb_corrections`, default `true`).
    pub with_coulomb_corrections: bool,
    /// Full dense vertex grid (`jmax * imax`).
    dense: Vec<HelmVertex>,
}

static BUILTIN_TABLE: OnceLock<Result<HelmTable, EosError>> = OnceLock::new();

impl HelmTable {
    /// Returns a reference to the lazily initialized full `2701 x 1001` [`HelmTable`].
    ///
    /// # Errors
    /// Returns [`EosError::TableIo`] if the table data directory or cache is
    /// missing, unreadable, or corrupt.
    pub fn builtin() -> Result<&'static Self, EosError> {
        BUILTIN_TABLE
            .get_or_init(Self::load_builtin)
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Returns `true` when all `2701 x 1001` vertices are populated in dense storage.
    #[inline]
    #[must_use]
    pub fn is_full_table(&self) -> bool {
        self.dense.len() == self.imax * self.jmax
    }

    /// Returns the dense `2701 x 1001` vertex slice.
    #[inline]
    #[must_use]
    pub fn dense_vertices(&self) -> &[HelmVertex] {
        &self.dense
    }

    /// Constructs temperature and density deltas (`dt_sav..dd3i_sav`) from
    /// `self.t` and `self.d` (`setup_td_deltas` in
    /// `eos/private/helm_alloc.f90:111-142`).
    pub fn setup_td_deltas(&mut self) {
        for j in 0..(self.jmax - 1) {
            let dth = self.t[j + 1] - self.t[j];
            let dt2 = dth * dth;
            let dti = 1.0 / dth;
            let dt2i = 1.0 / dt2;
            let dt3i = dt2i * dti;
            self.dt_sav[j] = dth;
            self.dt2_sav[j] = dt2;
            self.dti_sav[j] = dti;
            self.dt2i_sav[j] = dt2i;
            self.dt3i_sav[j] = dt3i;
        }
        for i in 0..(self.imax - 1) {
            let dd = self.d[i + 1] - self.d[i];
            let dd2 = dd * dd;
            let ddi = 1.0 / dd;
            let dd2i = 1.0 / dd2;
            let dd3i = dd2i * ddi;
            self.dd_sav[i] = dd;
            self.dd2_sav[i] = dd2;
            self.ddi_sav[i] = ddi;
            self.dd2i_sav[i] = dd2i;
            self.dd3i_sav[i] = dd3i;
        }
    }

    /// Constructs the coordinate grids matching `alloc_helm_table` and
    /// `setup_td_deltas` (`eos/private/helm_alloc.f90:29-142, 171-323`).
    #[must_use]
    pub fn with_dense_vertices(dense: Vec<HelmVertex>) -> Self {
        let imax = HELM_IMAX;
        let jmax = HELM_JMAX;
        let logtlo = HELM_LOGTLO;
        let logthi = HELM_LOGTHI;
        let logdlo = HELM_LOGDLO;
        let logdhi = HELM_LOGDHI;
        let templo = helm_exp10(logtlo);
        let temphi = helm_exp10(logthi);
        let denlo = helm_exp10(logdlo);
        let denhi = helm_exp10(logdhi);
        let logtstp = (logthi - logtlo) / ((jmax - 1) as f64);
        let logtstpi = 1.0 / logtstp;
        let logdstp = (logdhi - logdlo) / ((imax - 1) as f64);
        let logdstpi = 1.0 / logdstp;

        let mut d = vec![0.0; imax];
        let mut t = vec![0.0; jmax];
        for (j, tj) in t.iter_mut().enumerate() {
            *tj = helm_exp10(logtlo + (j as f64) * logtstp);
        }
        for (i, di) in d.iter_mut().enumerate() {
            *di = helm_exp10(logdlo + (i as f64) * logdstp);
        }

        let mut table = Self {
            imax,
            jmax,
            logtlo,
            logthi,
            logdlo,
            logdhi,
            templo,
            temphi,
            denlo,
            denhi,
            logtstp,
            logtstpi,
            logdstp,
            logdstpi,
            d,
            t,
            dt_sav: vec![0.0; jmax - 1],
            dt2_sav: vec![0.0; jmax - 1],
            dti_sav: vec![0.0; jmax - 1],
            dt2i_sav: vec![0.0; jmax - 1],
            dt3i_sav: vec![0.0; jmax - 1],
            dd_sav: vec![0.0; imax - 1],
            dd2_sav: vec![0.0; imax - 1],
            ddi_sav: vec![0.0; imax - 1],
            dd2i_sav: vec![0.0; imax - 1],
            dd3i_sav: vec![0.0; imax - 1],
            with_coulomb_corrections: true,
            dense,
        };
        table.setup_td_deltas();
        table
    }

    fn load_builtin() -> Result<Self, EosError> {
        load_or_build_full_helm_vertices()
            .map(Self::with_dense_vertices)
            .map_err(|detail| EosError::TableIo {
                context: "HelmTable::builtin",
                detail,
            })
    }

    /// Parses the full `helm_table.dat` stream (`eos/private/helm_alloc.f90:250-325`).
    pub fn from_ascii_reader<R: BufRead>(reader: R) -> Result<Self, String> {
        Ok(Self::with_dense_vertices(parse_helm_ascii_reader(reader)?))
    }

    /// Looks up a 1-based vertex `(i, j)` (`1 <= i <= imax`, `1 <= j <= jmax`).
    #[inline]
    #[must_use]
    pub fn vertex(&self, i: usize, j: usize) -> Option<HelmVertex> {
        if i == 0 || i > self.imax || j == 0 || j > self.jmax {
            return None;
        }
        self.dense.get((j - 1) * self.imax + (i - 1)).copied()
    }

    /// Extracts the 4-corner stencil [`HelmCell`] for `(log_temp, din)`
    /// (`eos/private/helm_electron_positron.dek:20-62`).
    #[must_use]
    pub fn cell(&self, log_temp: f64, din: f64) -> HelmCell {
        let ldin = spyres_math::log10(din);
        let iat_raw =
            crate::fortran_cvttsd2si((ldin - self.logdlo) * self.logdstpi) + 1;
        let iat = iat_raw.clamp(1, (self.imax - 1) as isize) as usize;
        let jat_raw =
            crate::fortran_cvttsd2si((log_temp - self.logtlo) * self.logtstpi)
                + 1;
        let jat = jat_raw.clamp(1, (self.jmax - 1) as isize) as usize;

        let dense = &self.dense;
        let row0 = (jat - 1) * self.imax + (iat - 1);
        let row1 = row0 + self.imax;
        let (v00, v10, v01, v11) =
            (dense[row0], dense[row0 + 1], dense[row1], dense[row1 + 1]);

        let fi_f = [
            v00.f[0], v10.f[0], v01.f[0], v11.f[0], v00.f[2], v10.f[2],
            v01.f[2], v11.f[2], v00.f[4], v10.f[4], v01.f[4], v11.f[4],
            v00.f[1], v10.f[1], v01.f[1], v11.f[1], v00.f[3], v10.f[3],
            v01.f[3], v11.f[3], v00.f[5], v10.f[5], v01.f[5], v11.f[5],
            v00.f[6], v10.f[6], v01.f[6], v11.f[6], v00.f[7], v10.f[7],
            v01.f[7], v11.f[7], v00.f[8], v10.f[8], v01.f[8], v11.f[8],
        ];
        let pack16 =
            |a: &[f64; 4], b: &[f64; 4], c: &[f64; 4], d: &[f64; 4]| {
                [
                    a[0], b[0], c[0], d[0], a[2], b[2], c[2], d[2], a[1], b[1],
                    c[1], d[1], a[3], b[3], c[3], d[3],
                ]
            };

        HelmCell {
            iat,
            jat,
            d_lo: self.d[iat - 1],
            d_hi: self.d[iat],
            dd: self.dd_sav[iat - 1],
            dd2: self.dd2_sav[iat - 1],
            ddi: self.ddi_sav[iat - 1],
            dd2i: self.dd2i_sav[iat - 1],
            dd3i: self.dd3i_sav[iat - 1],
            t_lo: self.t[jat - 1],
            t_hi: self.t[jat],
            dth: self.dt_sav[jat - 1],
            dt2: self.dt2_sav[jat - 1],
            dti: self.dti_sav[jat - 1],
            dt2i: self.dt2i_sav[jat - 1],
            dt3i: self.dt3i_sav[jat - 1],
            fi_f,
            fi_dpdf: pack16(&v00.dpdf, &v10.dpdf, &v01.dpdf, &v11.dpdf),
            fi_ef: pack16(&v00.ef, &v10.ef, &v01.ef, &v11.ef),
            fi_xf: pack16(&v00.xf, &v10.xf, &v01.xf, &v11.xf),
        }
    }
}
