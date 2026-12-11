// SPDX-License-Identifier: GPL-3.0-or-later
//! `private_load_suzuki_tables` and the `suzuki_tables` module variables
//! (`rates/private/suzuki_tables.f90:29-36, 367-553`).

use spyres_chem::NuclideCatalog;
use spyres_utils::IntegerDict;

use super::load_weak::parse_weak_rate_name;
use super::{create_weak_dict_key, fchar, RatesInitError, RatesState};

/// `suzuki_rate_table` (`rates/private/suzuki_tables.f90:39-80`).
#[derive(Debug, Clone, PartialEq)]
pub struct SuzukiRateTable {
    /// `num_T`.
    pub num_t: usize,
    /// `logTs(num_T)`.
    pub log_ts: Vec<f64>,
    /// `num_lYeRho`.
    pub num_ly_e_rho: usize,
    /// `lYeRhos(num_lYeRho)`.
    pub ly_e_rhos: Vec<f64>,
    /// `data(1, num_T, num_lYeRho, 12)`, column-major.
    pub data: Vec<f64>,
    /// `has_decay_data`.
    pub has_decay_data: bool,
    /// `has_capture_data`.
    pub has_capture_data: bool,
}

impl SuzukiRateTable {
    /// `i_capture_mu` .. `i_decay_gamma` (`suzuki_tables.f90:57-68`),
    /// 1-based, in the order the `capture` and `decay` groups are read.
    pub const MEMBERS: [&'static str; 6] =
        ["mu", "dQ", "Vs", "rate", "nu", "gamma"];
    /// `i_capture_rate`.
    pub const I_CAPTURE_RATE: usize = 4;
    /// `i_capture_nu`.
    pub const I_CAPTURE_NU: usize = 5;
    /// `i_decay_rate`.
    pub const I_DECAY_RATE: usize = 10;
    /// `i_decay_nu`.
    pub const I_DECAY_NU: usize = 11;

    /// `new_suzuki_rate_table` followed by `set_nan(table% data)`
    /// (`suzuki_tables.f90:85-98, 482-483`): every entry is `SNAN_64`.
    #[must_use]
    pub fn new(log_ts: &[f64], ly_e_rhos: &[f64]) -> Self {
        let mut data = vec![0.0; log_ts.len() * ly_e_rhos.len() * 12];
        spyres_utils::nan::set_nan_dp_1d(&mut data, None);
        Self {
            num_t: log_ts.len(),
            log_ts: log_ts.to_vec(),
            num_ly_e_rho: ly_e_rhos.len(),
            ly_e_rhos: ly_e_rhos.to_vec(),
            data,
            has_decay_data: false,
            has_capture_data: false,
        }
    }

    /// 0-based offset of `data(1, it + 1, ir + 1, k)` (`k` 1-based).
    #[must_use]
    pub fn index(&self, it: usize, ir: usize, k: usize) -> usize {
        it + self.num_t * (ir + self.num_ly_e_rho * (k - 1))
    }
}

impl RatesState {
    /// `private_load_suzuki_tables` (`rates/private/suzuki_tables.f90:367-553`).
    ///
    /// Reproduces upstream's assignments of the whole id arrays at
    /// `suzuki_tables.f90:476,478` (each reaction overwrites every entry of
    /// `suzuki_lhs_nuclide_id` and `suzuki_rhs_nuclide_id`), and leaves
    /// `suzuki_reaclib_id` unset as upstream does.
    ///
    /// # Errors
    /// A file or dataset the HDF5 reader cannot open or read, a rank or
    /// shape that differs from the table (`hdf5io_t` `ASSERT`), a group name
    /// that `parse_weak_rate_name` rejects (upstream then uses undefined
    /// `lhs` and `rhs`), and an empty file (`integer_dict_create_hash` on an
    /// unassociated dict).
    pub fn private_load_suzuki_tables(
        &mut self,
        nuclides: &NuclideCatalog,
    ) -> Result<(), RatesInitError> {
        let fail =
            |m: String| RatesInitError::new("private_load_suzuki_tables", m);
        let suzuki_data_dir = fchar(
            &format!("{}/rates_data", self.dirs.mesa_data_dir.trim_end()),
            256,
        );
        let filename =
            fchar(&format!("{suzuki_data_dir}/suzuki/Suzuki2016.h5"), 256);
        let file = spyres_hdf5::File::open(self.path(&filename))
            .map_err(|e| fail(format!("{filename}: {e}")))?;
        let root = file.root().map_err(|e| fail(e.to_string()))?;
        let group_names =
            root.group_names().map_err(|e| fail(e.to_string()))?;
        let n = group_names.len();

        // `alloc` (`suzuki_tables.f90:530-541`).
        self.suzuki_reaclib_id = vec![None; n];
        self.suzuki_lhs_nuclide_name = vec![String::new(); n];
        self.suzuki_rhs_nuclide_name = vec![String::new(); n];
        self.suzuki_lhs_nuclide_id = vec![0; n];
        self.suzuki_rhs_nuclide_id = vec![0; n];
        self.suzuki_reactions_tables = Vec::with_capacity(n);
        self.suzuki_reactions_dict = None;

        let mut dict: Option<IntegerDict> = None;
        for (i, gname) in group_names.iter().enumerate() {
            let g = root.group(gname).map_err(|e| fail(e.to_string()))?;
            let rxn_name = format!("r_{gname}");
            // `load_suzuki_rxn` (`suzuki_tables.f90:457-528`).
            let (lhs, rhs) = parse_weak_rate_name(&rxn_name, nuclides).ok_or_else(|| {
                fail(format!(
                    "parse_weak_rate_name failed for '{rxn_name}': lhs and rhs are \
                     then undefined (suzuki_tables.f90:473)"
                ))
            })?;
            let lhs_id = Self::chem_get_iso_id(nuclides, &lhs);
            self.suzuki_lhs_nuclide_id.fill(lhs_id);
            self.suzuki_lhs_nuclide_name[i].clone_from(&lhs);
            let rhs_id = Self::chem_get_iso_id(nuclides, &rhs);
            self.suzuki_rhs_nuclide_id.fill(rhs_id);
            self.suzuki_rhs_nuclide_name[i].clone_from(&rhs);
            let key = create_weak_dict_key(&lhs, &rhs);
            dict.get_or_insert_with(IntegerDict::new)
                .define(&key, i64::try_from(i + 1).unwrap_or(0));

            let rank1 = |name: &str| -> Result<Vec<f64>, RatesInitError> {
                let ds = g.dataset(name).map_err(|e| fail(e.to_string()))?;
                if ds.shape().len() != 1 {
                    return Err(fail(format!(
                        "assertion SIZE(item_shape) == 1 failed for '{name}' (rank mismatch)"
                    )));
                }
                ds.read_f64().map_err(|e| fail(e.to_string()))
            };
            let log_ts = rank1("logTs")?;
            let ly_e_rhos = rank1("lYeRhos")?;
            let mut table = SuzukiRateTable::new(&log_ts, &ly_e_rhos);
            let (nt, nr) = (table.num_t, table.num_ly_e_rho);

            for (sub, base) in [("capture", 0_usize), ("decay", 6)] {
                // `group_exists`: `h5gopen_f` succeeds.
                let Ok(h) = g.group(sub) else {
                    continue;
                };
                if sub == "capture" {
                    table.has_capture_data = true;
                } else {
                    table.has_decay_data = true;
                }
                for (m, member) in SuzukiRateTable::MEMBERS.iter().enumerate() {
                    let ds =
                        h.dataset(member).map_err(|e| fail(e.to_string()))?;
                    let shape = ds.shape();
                    if shape.len() != 2 {
                        return Err(fail(format!(
                            "assertion SIZE(item_shape) == 2 failed for '{sub}/{member}' \
                             (rank mismatch)"
                        )));
                    }
                    // The Fortran shape is the reversed C shape.
                    if usize::try_from(shape[1]).ok() != Some(nt)
                        || usize::try_from(shape[0]).ok() != Some(nr)
                    {
                        return Err(fail(format!(
                            "assertion ALL(item_shape == SHAPE(data)) failed for \
                             '{sub}/{member}' (shape mismatch)"
                        )));
                    }
                    let v = ds.read_f64().map_err(|e| fail(e.to_string()))?;
                    for ir in 0..nr {
                        for it in 0..nt {
                            let idx = table.index(it, ir, base + m + 1);
                            table.data[idx] = v[ir * nt + it];
                        }
                    }
                }
            }
            // The capture flag is set before the decay flag upstream; both
            // are fixed by the time the table is assigned.
            self.suzuki_reactions_tables.push(table);
        }

        let mut d = dict
            .ok_or_else(|| fail("failed: integer_dict_create_hash".into()))?;
        d.create_hash()
            .map_err(|_| fail("failed: integer_dict_create_hash".into()))?;
        self.suzuki_reactions_dict = Some(d);
        // `setup_suzuki_table` only sets `ierr = 0` (`suzuki_tables.f90:101-106`).
        Ok(())
    }
}
