// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration test suite `gyre` for `spyres-gyre`.

#![forbid(unsafe_code)]

mod band_oracle;
mod cov3c_gyre_coverage;
mod ext_oracle;
mod g1_vectors;
mod g2_vectors;
mod g4_zlapack_vectors;
mod g5_eig_vectors;
mod g5_gyre_in_mesa;
mod gyre_core_170;
mod gyre_module_hex;
mod hdf5io_files;
mod lapack_dsvd_oracles;
mod lapack_misc_oracle;
mod lapack_nan_oracle;
mod lapack_zeig_records;
mod lapack_zsvd_oracles;
mod minmax_oracle;
mod scale_oracle;
mod signed_zero_oracle;
mod site_oracle;
mod solvers_smoke;
mod special_oracle;
mod sysmtx_dump;
mod tar_oracle;
mod tidal_oracle;
mod wave_smoke;
mod zgesvx_vectors;
