# Audit of `not_applicable` Routine Reasons (`#2101`)

- **Baseline audit revision:** `cb2d2c4c56d968279ac33d44404ce02dad20c710` (`2012` rows across `15` categories)
- **Current tree population:** `2000` rows across `benchmarks/dashboard/port_status_na/*.toml` (`15` categories)
- **Corrections applied since `cb2d2c4c5`:** `30` rows
- **Seed:** `2101`
- **Baseline sample:** `252` / `2012` (`max(10, ceil(10%))` per category, or full category when size <= 10; pinned to `cb2d2c4c5`)
- **Audited group rows at baseline `cb2d2c4c5`:** `terminal_output` (`9`), `fortran_io` (`140`), `dead_code` (`437`) = `586` rows (`574` remaining in tree)

## 1. Baseline Category Population and Sample Summary (`cb2d2c4c5`)

| Category | Population | Sample | Sample Verdicts |
| :--- | ---: | ---: | :--- |
| `pgstar_plotting` | 603 | 61 | PASS=61 |
| `dead_code` | 437 | 44 | FAIL=1, PASS=25, PASS_REASON_MISLABELED_CAT=18 |
| `fortran_mem` | 277 | 28 | PASS=28 |
| `fortran_io` | 140 | 14 | FAIL=4, PASS=10 |
| `stub` | 138 | 14 | PASS=14 |
| `standalone_program` | 128 | 13 | PASS=13 |
| `debug` | 75 | 10 | PASS=10 |
| `offline_builder` | 69 | 10 | PASS=10 |
| `fortran_global` | 67 | 10 | PASS=10 |
| `file_output` | 33 | 10 | PASS=10 |
| `unused_library_helper` | 15 | 10 | PASS=10 |
| `superseded` | 12 | 10 | PASS=10 |
| `terminal_output` | 9 | 9 | FAIL=2, PASS=7 |
| `alternate_backend` | 8 | 8 | PASS=8 |
| `language_builtin` | 1 | 1 | PASS=1 |

## 2. Corrections Applied (diff vs `cb2d2c4c5`)

| Row | Old status/reason | New status/reason | Evidence | PR |
| :--- | :--- | :--- | :--- | :--- |
| `adipls/adipack.c/adipls/dump_obs.c.d.f::dump_obs` | not_applicable (fortran_io): Opens Fortran unit 99 and writes formatted common/cobs_param/ (obs_st) summaries to disk; replaced in Rust by AdiplsCallResult::{icobs_st, obs_st}. | ported -> crates/spyres-adipls/src/driver/io.rs::AdiplsSolver::dump_obs_output | test:spyres-adipls::program::adipls_program_irotkr_11_matches_mesa_outputs_and_rotker_byte_for_byte | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::${obj_type}$_names (L374)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): HDF5 metadata/query helper not implemented in crates/spyres-gyre/src/hdf5io.rs; no callers from cheb_fit_m, tar_fit_m, or any linked target on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::${obj_type}$_shape (L540)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): HDF5 metadata/query helper not implemented in crates/spyres-gyre/src/hdf5io.rs; no callers from cheb_fit_m, tar_fit_m, or any linked target on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::alloc_read_${obj_type}$_${suffix}$_${rank}$_ (L714)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | partial -> crates/spyres-gyre/src/hdf5io.rs::Hdf5Io::alloc_read_dset_r1+GroupRef::alloc_read_dset | test:spyres-gyre::hdf5io_files::libhdf5_tar_fit_file_reads_as_h5dump_reports | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::attr_exists (L318)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): HDF5 metadata/query helper not implemented in crates/spyres-gyre/src/hdf5io.rs; called only in standalone gsm_file_m.fypp:249, not on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::attr_names (L494)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): HDF5 metadata/query helper not implemented in crates/spyres-gyre/src/hdf5io.rs; no callers from cheb_fit_m, tar_fit_m, or any linked target on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::close_library_ (L1023)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): libhdf5 C-library lifecycle wrapper (h5open_f / compound type registration / h5close_f); no counterpart in the pure-Rust HDF5 reader/writer crates/spyres-gyre/src/hdf5io.rs. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::open_library_::create_complex_type_ (L997)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): libhdf5 C-library lifecycle wrapper (h5open_f / compound type registration / h5close_f); no counterpart in the pure-Rust HDF5 reader/writer crates/spyres-gyre/src/hdf5io.rs. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::dset_exists (L338)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): HDF5 metadata/query helper not implemented in crates/spyres-gyre/src/hdf5io.rs; no callers from cheb_fit_m, tar_fit_m, or any linked target on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::final_ (L228)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | ported -> crates/spyres-gyre/src/hdf5io.rs::Hdf5Io::final_ | test:spyres-gyre::hdf5io_files::written_files_read_back_with_the_same_content | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::group_exists (L286)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): HDF5 metadata/query helper not implemented in crates/spyres-gyre/src/hdf5io.rs; no callers from cheb_fit_m, tar_fit_m, or any linked target on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::hdf5io_t_file_ (L130)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | partial -> crates/spyres-gyre/src/hdf5io.rs::Hdf5Io::open_ro+Hdf5Io::create | test:spyres-gyre::hdf5io_files::libhdf5_tar_fit_file_reads_as_h5dump_reports | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::hdf5io_t_group_ (L186)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | partial -> crates/spyres-gyre/src/hdf5io.rs::Hdf5Io::root_read+Hdf5Io::root_write+GroupRef::group+GroupRef::subgroup | test:spyres-gyre::hdf5io_files::written_files_read_back_with_the_same_content | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::inquire (L262)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): HDF5 metadata/query helper not implemented in crates/spyres-gyre/src/hdf5io.rs; no callers from cheb_fit_m, tar_fit_m, or any linked target on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::is_hdf5 (L911)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): HDF5 metadata/query helper not implemented in crates/spyres-gyre/src/hdf5io.rs; no callers from cheb_fit_m, tar_fit_m, or any linked target on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::obj_name_ (L1052)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): HDF5 metadata/query helper not implemented in crates/spyres-gyre/src/hdf5io.rs; no callers from cheb_fit_m, tar_fit_m, or any linked target on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::${obj_type}$_names::op_len_ (L418)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): HDF5 metadata/query helper not implemented in crates/spyres-gyre/src/hdf5io.rs; no callers from cheb_fit_m, tar_fit_m, or any linked target on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::${obj_type}$_names::op_name_ (L454)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): HDF5 metadata/query helper not implemented in crates/spyres-gyre/src/hdf5io.rs; no callers from cheb_fit_m, tar_fit_m, or any linked target on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::open_library_ (L950)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): libhdf5 C-library lifecycle wrapper (h5open_f / compound type registration / h5close_f); no counterpart in the pure-Rust HDF5 reader/writer crates/spyres-gyre/src/hdf5io.rs. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::read_${obj_type}$_${suffix}$_${rank}$_ (L583)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | partial -> crates/spyres-gyre/src/hdf5io.rs::GroupRef::read_attr_real+GroupRef::read_attr_int | test:spyres-gyre::hdf5io_files::libhdf5_tar_fit_file_reads_as_h5dump_reports | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::read_${obj_type}$_${suffix}$_${rank}$_ (L630)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): Character-typed HDF5 attribute/dataset read template (hdf5io_m.fypp:630-674) is not implemented in crates/spyres-gyre/src/hdf5io.rs (Data stores only I32, F64, C128) and is not called by cheb_fit_m or tar_fit_m on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::read_${obj_type}$_${suffix}$_${rank}$_ (L680)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): Logical-typed HDF5 attribute/dataset read template (hdf5io_m.fypp:680-701) is not implemented in crates/spyres-gyre/src/hdf5io.rs (Data stores only I32, F64, C128) and is not called by cheb_fit_m or tar_fit_m on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::write_${obj_type}$_${suffix}$_${rank}$_ (L761)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | partial -> crates/spyres-gyre/src/hdf5io.rs::GroupRef::write_attr_real+GroupRef::write_attr_int+GroupRef::write_dset+GroupRef::write_dset_r+GroupRef::write_dset_int+GroupRef::write_dset_c | test:spyres-gyre::hdf5io_files::written_files_read_back_with_the_same_content | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::write_${obj_type}$_${suffix}$_${rank}$_ (L832)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): Character-typed HDF5 attribute/dataset write template (hdf5io_m.fypp:832-879) is not implemented in crates/spyres-gyre/src/hdf5io.rs (Data stores only I32, F64, C128) and is not called by cheb_fit_m or tar_fit_m on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::write_${obj_type}$_${suffix}$_${rank}$_ (L885)` | not_applicable (fortran_io): HDF5 reading and writing of the forum library, needed only for TAR fit tables, GSM models and the output writers; no shipped gyre.in selects any of them. Whether to port HDF5 reading for TAR tables is for Josh to decide (end of Phase B). | not_applicable (fortran_io): Logical-typed HDF5 attribute/dataset write template (hdf5io_m.fypp:885-902) is not implemented in crates/spyres-gyre/src/hdf5io.rs (Data stores only I32, F64, C128) and is not called by cheb_fit_m or tar_fit_m on the gyre_mesa_m path. | reason/category updated in port_status_na | PR2 |
| `star/public/star_lib.f90::show_log_description` | not_applicable (terminal_output): Writes explanatory terminal log column descriptions to Fortran stdout (`do_one_utils::do_show_log_description`). | ported -> crates/spyres-star/src/init/job_init.rs::show_log_description | case:star/R_CrB_star (8 cases in case_reached.toml) | PR1 |
| `star/job/run_star_support.f90::check_if_want_to_stop_warnings` | not_applicable (fortran_io): Opens sentinel file in mesa_dir to suppress Fortran stdout energy-error warnings. | ported -> crates/spyres-star/src/inlist/runner/helpers.rs::check_if_want_to_stop_warnings | case:astero/astero_adipls (105 cases in case_reached.toml) | PR2 |
| `star/job/run_star_support.f90::do_report_mass_not_fe56` | not_applicable (fortran_io): Diagnostic stdout dump of non-Fe56 shell mass when report_mass_not_fe56 is set. | partial -> crates/spyres-star/src/init/run_star_support_extra.rs::do_report_mass_not_fe56 | (none) | PR2 |
| `star/private/init.f90::model_builder::check_initials` | not_applicable (fortran_io): Diagnostic helper only printing WARNING -- inlist initial_mass/initial_z ignored to Fortran stdout without mutating state or ierr. | ported -> crates/spyres-star/src/init/job_init.rs::check_initials | case:astero/surface_effects (72 cases in case_reached.toml) | PR2 |
| `star/private/do_one_utils.f90::do_show_log_description` | not_applicable (terminal_output): Prints explanatory terminal column descriptions to Fortran stdout. | ported -> crates/spyres-star/src/init/job_init.rs::show_log_description | case:star/R_CrB_star (8 cases in case_reached.toml) | PR1 |

## 3. Baseline Full-Audit Counts for Audited Groups (`cb2d2c4c5`)

### `terminal_output` (9 rows)

| Verdict | Count |
| :--- | ---: |
| `confirmed_na` | 7 |
| `ported_live` | 2 |

### `fortran_io` (140 rows)

| Verdict | Count |
| :--- | ---: |
| `confirmed_na` | 112 |
| `ported_live` | 4 |
| `stale_hdf5io_implemented` | 6 |
| `stale_hdf5io_lib_lifecycle` | 3 |
| `stale_hdf5io_unimpl_type` | 4 |
| `stale_hdf5io_unused_helper` | 11 |

### `dead_code` (437 rows)

| Verdict | Count |
| :--- | ---: |
| `confirmed_dead_code` | 49 |
| `false_reason_unused_library_helper` | 3 |
| `gyre_unreachable_from_mesa_entry` | 198 |
| `relabel_offline_builder` | 175 |
| `relabel_offline_plotter` | 10 |
| `relabel_standalone_program` | 2 |

### `dead_code` Breakdown by Module

| Module | Total | Verdict Breakdown |
| :--- | ---: | :--- |
| `gyre` | 201 | false_reason_unused_library_helper=3, gyre_unreachable_from_mesa_entry=198 |
| `kap` | 108 | relabel_offline_builder=98, relabel_offline_plotter=10 |
| `atm` | 43 | relabel_offline_builder=43 |
| `adipls` | 27 | confirmed_dead_code=27 |
| `ionization` | 24 | relabel_offline_builder=22, relabel_standalone_program=2 |
| `chem` | 12 | relabel_offline_builder=12 |
| `eos` | 6 | confirmed_dead_code=6 |
| `num` | 5 | confirmed_dead_code=5 |
| `net` | 3 | confirmed_dead_code=3 |
| `star__solver` | 3 | confirmed_dead_code=3 |
| `star__step` | 3 | confirmed_dead_code=3 |
| `rates` | 1 | confirmed_dead_code=1 |
| `star__io` | 1 | confirmed_dead_code=1 |

## 4. Baseline Actionable Rows (`terminal_output`, `fortran_io`, `dead_code`)

### Live Ported or Partially Implemented Rows

- `terminal_output` | `star/public/star_lib.f90::show_log_description` (`first=None`) -> `ported_live`: crates/spyres-star/src/init/job_init.rs:1164,3914 (show_log_description)
- `terminal_output` | `star/private/do_one_utils.f90::do_show_log_description` (`first=None`) -> `ported_live`: crates/spyres-star/src/init/job_init.rs:1164,3914 (show_log_description)
- `fortran_io` | `adipls/adipack.c/adipls/dump_obs.c.d.f::dump_obs` (`first=None`) -> `ported_live`: crates/spyres-adipls/src/driver/io.rs:573,597 (dump_obs_output)
- `fortran_io` | `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::alloc_read_${obj_type}$_${suffix}$_${rank}$_` (`first=714`) -> `stale_hdf5io_implemented`: crates/spyres-gyre/src/hdf5io.rs:122,194 (alloc_read_dset_r1, alloc_read_dset; partial rank-1 subset)
- `fortran_io` | `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::final_` (`first=228`) -> `stale_hdf5io_implemented`: crates/spyres-gyre/src/hdf5io.rs:108 (Hdf5Io::final_)
- `fortran_io` | `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::hdf5io_t_file_` (`first=130`) -> `stale_hdf5io_implemented`: crates/spyres-gyre/src/hdf5io.rs:81-106 (Hdf5Io::open_ro, create; partial)
- `fortran_io` | `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::hdf5io_t_group_` (`first=186`) -> `stale_hdf5io_implemented`: crates/spyres-gyre/src/hdf5io.rs:134-155,202,249,352 (root_read, root_write, group, subgroup; partial)
- `fortran_io` | `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::read_${obj_type}$_${suffix}$_${rank}$_` (`first=583`) -> `stale_hdf5io_implemented`: crates/spyres-gyre/src/hdf5io.rs:166-192 (read_attr_real, read_attr_int; partial numeric scalar subset)
- `fortran_io` | `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::write_${obj_type}$_${suffix}$_${rank}$_` (`first=761`) -> `stale_hdf5io_implemented`: crates/spyres-gyre/src/hdf5io.rs:213-248,303-350 (write_attr_*, write_dset*; partial numeric subset)
- `fortran_io` | `star/job/run_star_support.f90::check_if_want_to_stop_warnings` (`first=None`) -> `ported_live`: crates/spyres-star/src/inlist/runner/helpers.rs:109, called at job_init.rs:2744 and stage_stepper.rs:123 (tested at mesa_dir_548.rs:436; mutates warn_when_large_rel_run_e_err = 1.0e99)
- `fortran_io` | `star/job/run_star_support.f90::do_report_mass_not_fe56` (`first=None`) -> `ported_live`: crates/spyres-star/src/init/run_star_support_extra.rs:508, called at stage_stepper.rs:1330
- `fortran_io` | `star/private/init.f90::check_initials` (`first=None`) -> `ported_live`: crates/spyres-star/src/init/job_init.rs:838, called at job_init.rs:1364,1408

### False `dead_code` Reason Rows (`string_m.fypp`)

- `gyre/gyre/src/common/string_m.fypp::parse_value_${suffix}$_`: False 'No GYRE routine calls' claim; called by standalone GYRE frontend tools (build_poly.fypp:161-173, build_tar_fit.fypp:114-118, eval_lambda.fypp:190-198, eval_love.fypp:171, eval_tidal_coeff.fypp:180-190); unreachable from gyre_mesa_m
- `gyre/gyre/src/common/string_m.fypp::parse_values_${suffix}$_`: False 'No GYRE routine calls' claim; called by standalone GYRE frontend tools (build_poly.fypp:161-173, build_tar_fit.fypp:114-118, eval_lambda.fypp:190-198, eval_love.fypp:171, eval_tidal_coeff.fypp:180-190); unreachable from gyre_mesa_m
- `gyre/gyre/src/common/string_m.fypp::parse_values_a_`: False 'No GYRE routine calls' claim; called by standalone GYRE frontend tools (build_poly.fypp:161-173, build_tar_fit.fypp:114-118, eval_lambda.fypp:190-198, eval_love.fypp:171, eval_tidal_coeff.fypp:180-190); unreachable from gyre_mesa_m

### `offline_builder` Prebuilt Data Summary

- `atm` (`43` rows): builds `data/atm_data/* tables (packed into atm_tables.bin)`; SPYRES prebuilt: Yes (in-repo: crates/spyres-atm/data/atm_tables.bin)
- `chem` (`12` rows): builds `data/chem_data/isotopes.data (packed into nuclides_full.bin)`; SPYRES prebuilt: Yes (in-repo: crates/spyres-chem/data/nuclides_full.bin)
- `ionization` (`22` rows): builds `data/ionization_data/*.data (packed into ion_tables_full.bin)`; SPYRES prebuilt: Yes (in-repo: crates/spyres-ionization/data/ion_tables_full.bin)
- `kap` (`98` rows): builds `data/kap_data/* opacity tables (packed into kap_tables_full.bin)`; SPYRES prebuilt: Yes (in-repo: crates/spyres-kap/data/condtabl.data; release bundle kap_full on data-v1)

## 5. Separate Observations in Passing Groups

- debug: star/private/rsp_def.f90::rsp_dump_for_debug cites lines 777-804, actual lines 670-709.
- fortran_global: binary/public/binary_def.f90::is_donor cites system/init.rs:557, actual line 651.
- fortran_global: utils/private/utils_openmp.f90::eval_OMP_SET_NUM_THREADS omits Rust function name utils_omp_set_num_threads at crates/spyres-utils/src/unwired.rs:77.
- pgstar_plotting (unsampled): star__init.toml tags star/private/relax.f90::failed as pgstar_plotting.

## 6. Baseline Sample Records (`cb2d2c4c5`, `seed = 2101`)

Full row-by-row JSON records live in `notes/audit/na_reasons_audit_2101.json`.

| Category | Module | File | Routine | Verdict | Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `alternate_backend` | `gyre` | `gyre/gyre/src/math/intrinsic/math_m.fypp` | `acospi_${S_X}$_` | `PASS` | gyre/gyre/Makefile:33,81-84 sets CRMATH ?= yes |
| `alternate_backend` | `gyre` | `gyre/gyre/src/math/intrinsic/math_m.fypp` | `asinpi_${S_X}$_` | `PASS` | gyre/gyre/Makefile:33,81-84 sets CRMATH ?= yes |
| `alternate_backend` | `gyre` | `gyre/gyre/src/math/intrinsic/math_m.fypp` | `atanpi_${S_X}$_` | `PASS` | gyre/gyre/Makefile:33,81-84 sets CRMATH ?= yes |
| `alternate_backend` | `gyre` | `gyre/gyre/src/math/intrinsic/math_m.fypp` | `cospi_${S_X}$_` | `PASS` | gyre/gyre/Makefile:33,81-84 sets CRMATH ?= yes |
| `alternate_backend` | `gyre` | `gyre/gyre/src/math/intrinsic/math_m.fypp` | `init_math` | `PASS` | gyre/gyre/Makefile:33,81-84 sets CRMATH ?= yes |
| `alternate_backend` | `gyre` | `gyre/gyre/src/math/intrinsic/math_m.fypp` | `pow_${S_X}$_${S_Y}$_` | `PASS` | gyre/gyre/Makefile:33,81-84 sets CRMATH ?= yes |
| `alternate_backend` | `gyre` | `gyre/gyre/src/math/intrinsic/math_m.fypp` | `sinpi_${S_X}$_` | `PASS` | gyre/gyre/Makefile:33,81-84 sets CRMATH ?= yes |
| `alternate_backend` | `gyre` | `gyre/gyre/src/math/intrinsic/math_m.fypp` | `tanpi_${S_X}$_` | `PASS` | gyre/gyre/Makefile:33,81-84 sets CRMATH ?= yes |
| `dead_code` | `adipls` | `adipls/adipack.c/gensr/craysub.d.f` | `sscal` | `PASS` | craysub.d.f excluded from adipls/make/makefile_adipls LIB_SRCS |
| `dead_code` | `atm` | `atm/preprocessor/src/create_table_atm.f90` | `eos_proc` | `PASS_REASON_MISLABELED_CAT` | Excluded from atm/make/makefile_base; builds data/atm_data/* tables (packed into atm_tables.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-atm/data/atm_tables.bin) |
| `dead_code` | `atm` | `atm/preprocessor/src/create_tau100.f90` | `eval1_Ttau` | `PASS_REASON_MISLABELED_CAT` | Excluded from atm/make/makefile_base; builds data/atm_data/* tables (packed into atm_tables.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-atm/data/atm_tables.bin) |
| `dead_code` | `chem` | `chem/preprocessor/src/chem_support.f90` | `read_mass_table` | `PASS_REASON_MISLABELED_CAT` | Excluded from chem/make/makefile_base; builds data/chem_data/isotopes.data (packed into nuclides_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-chem/data/nuclides_full.bin) |
| `dead_code` | `chem` | `chem/preprocessor/src/chem_support.f90` | `write_entry` | `PASS_REASON_MISLABELED_CAT` | Excluded from chem/make/makefile_base; builds data/chem_data/isotopes.data (packed into nuclides_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-chem/data/nuclides_full.bin) |
| `dead_code` | `chem` | `chem/preprocessor/src/create_table.f90` | `create_table` | `PASS_REASON_MISLABELED_CAT` | Excluded from chem/make/makefile_base; builds data/chem_data/isotopes.data (packed into nuclides_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-chem/data/nuclides_full.bin) |
| `dead_code` | `eos` | `eos/private/gauss_fermi.f90` | `dqleg040` | `PASS` | gauss_fermi.f90 calls commented out in dfermi (lines 120-123, 134-137, 140-143); 0 external callers |
| `dead_code` | `gyre` | `gyre/gyre/src/common/string_m.fypp` | `parse_value_${suffix}$_` | `FAIL` | false_reason_unused_library_helper: False 'No GYRE routine calls' claim; called by standalone GYRE frontend tools (build_poly.fypp:161-173, build_tar_fit.fypp:114-118, eval_lambda.fypp:190-198, eval_love.fypp:171, eval_tidal_coeff.fypp:180-190); unreachable from gyre_mesa_m |
| `dead_code` | `gyre` | `gyre/gyre/src/grid/grid_weights_m.fypp` | `geo_weights` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/mode/resp_m.fypp` | `Gbar_E` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/mode/resp_m.fypp` | `deul_Psi` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/model/anapoly_1_model_m.fypp` | `dcoeff_U_` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/model/anapoly_1_model_m.fypp` | `is_defined` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/model/anapoly_1_model_m.fypp` | `is_vacuum` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/model/anapoly_1_model_m.fypp` | `theta_` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/model/anapoly_5_1_model_m.fypp` | `anapoly_5_1_model_t_` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/model/anapoly_5_model_m.fypp` | `dcoeff_V_2_` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/model/parfait_model_m.fypp` | `coeff_U_` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/model/parfait_model_m.fypp` | `coeff_c_1_` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/model/poly_model_m.fypp` | `coeff` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/model/poly_model_m.fypp` | `dmu_` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/model/poly_model_m.fypp` | `dtheta_dx_` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/sad/sad_diff_m.fypp` | `build` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/sad/sad_eqns_m.fypp` | `xA` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/sad/sad_match_m.fypp` | `build` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/sad/sad_trans_m.fypp` | `trans_cond` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `gyre` | `gyre/gyre/src/tnad/tnad_bvp_m.fypp` | `wave_t_inhom_` | `PASS` | Unreachable from gyre_mesa_m; used only by standalone GYRE executables, analytic models, or tidal solvers |
| `dead_code` | `ionization` | `ionization/preprocessor/src/lib_rkqsstep.f90` | `rkqs` | `PASS_REASON_MISLABELED_CAT` | Excluded from ionization/make/makefile_base; builds data/ionization_data/*.data (packed into ion_tables_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-ionization/data/ion_tables_full.bin) |
| `dead_code` | `ionization` | `ionization/preprocessor/src/main.f90` | `main` | `PASS_REASON_MISLABELED_CAT` | Excluded from ionization/make/makefile_base; builds data/ionization_data/*.data (packed into ion_tables_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-ionization/data/ion_tables_full.bin) |
| `dead_code` | `ionization` | `ionization/preprocessor/src/maintest.f90` | `write_header` | `PASS` | Offline TFDH test driver excluded from ionization/make/makefile_base |
| `dead_code` | `ionization` | `ionization/preprocessor/src/mod_bi.f90` | `d_fermidirac` | `PASS_REASON_MISLABELED_CAT` | Excluded from ionization/make/makefile_base; builds data/ionization_data/*.data (packed into ion_tables_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-ionization/data/ion_tables_full.bin) |
| `dead_code` | `ionization` | `ionization/preprocessor/src/mod_fast_tfdh.f90` | `d_fasttfdh` | `PASS_REASON_MISLABELED_CAT` | Excluded from ionization/make/makefile_base; builds data/ionization_data/*.data (packed into ion_tables_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-ionization/data/ion_tables_full.bin) |
| `dead_code` | `ionization` | `ionization/preprocessor/src/root_chi.f90` | `delta_ne` | `PASS_REASON_MISLABELED_CAT` | Excluded from ionization/make/makefile_base; builds data/ionization_data/*.data (packed into ion_tables_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-ionization/data/ion_tables_full.bin) |
| `dead_code` | `kap` | `kap/preprocessor/src/create_tables.f90` | `create_tables` | `PASS_REASON_MISLABELED_CAT` | Excluded from kap/make/makefile_base; builds data/kap_data/* opacity tables (packed into kap_tables_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-kap/data/condtabl.data; release bundle kap_full on data-v1) |
| `dead_code` | `kap` | `kap/preprocessor/src/ferguson.f90` | `set_ferg_logTs` | `PASS_REASON_MISLABELED_CAT` | Excluded from kap/make/makefile_base; builds data/kap_data/* opacity tables (packed into kap_tables_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-kap/data/condtabl.data; release bundle kap_full on data-v1) |
| `dead_code` | `kap` | `kap/preprocessor/src/kap_support.f90` | `read_namelist` | `PASS_REASON_MISLABELED_CAT` | Excluded from kap/make/makefile_base; builds data/kap_data/* opacity tables (packed into kap_tables_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-kap/data/condtabl.data; release bundle kap_full on data-v1) |
| `dead_code` | `kap` | `kap/preprocessor/src/opal_type1.f` | `INTERP` | `PASS_REASON_MISLABELED_CAT` | Excluded from kap/make/makefile_base; builds data/kap_data/* opacity tables (packed into kap_tables_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-kap/data/condtabl.data; release bundle kap_full on data-v1) |
| `dead_code` | `kap` | `kap/preprocessor/xcotrin21.f` | `FITX` | `PASS_REASON_MISLABELED_CAT` | Excluded from kap/make/makefile_base; builds data/kap_data/* opacity tables (packed into kap_tables_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-kap/data/condtabl.data; release bundle kap_full on data-v1) |
| `dead_code` | `kap` | `kap/preprocessor/xcotrin21.f` | `SMOOTH` | `PASS_REASON_MISLABELED_CAT` | Excluded from kap/make/makefile_base; builds data/kap_data/* opacity tables (packed into kap_tables_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-kap/data/condtabl.data; release bundle kap_full on data-v1) |
| `dead_code` | `kap` | `kap/preprocessor/xcotrin21.f` | `opac` | `PASS_REASON_MISLABELED_CAT` | Excluded from kap/make/makefile_base; builds data/kap_data/* opacity tables (packed into kap_tables_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-kap/data/condtabl.data; release bundle kap_full on data-v1) |
| `dead_code` | `kap` | `kap/preprocessor/xztrin21.f` | `opaltab` | `PASS_REASON_MISLABELED_CAT` | Excluded from kap/make/makefile_base; builds data/kap_data/* opacity tables (packed into kap_tables_full.bin); prebuilt in SPYRES: Yes (in-repo: crates/spyres-kap/data/condtabl.data; release bundle kap_full on data-v1) |
| `dead_code` | `net` | `net/private/net_derivs.f90` | `Check` | `PASS` | 0 callers in MESA 26.4.1 net/ (checked per routine) |
| `dead_code` | `star__io` | `star/private/profile_getval.f90` | `pt` | `PASS` | 0 callers in MESA 26.4.1 (star/private/profile_getval.f90) |
| `dead_code` | `star__step` | `star/private/struct_burn_mix.f90` | `restore` | `PASS` | Unreachable after return and mesa_error at struct_burn_mix.f90:925-926 |
| `debug` | `adipls` | `adipls/adipack.c/adipls/nrtssl.d.f` | `printw` | `PASS` | Confirmed debug/diagnostic helper in MESA 26.4.1 |
| `debug` | `rates` | `rates/private/eval_weak.f90` | `show_stuff` | `PASS` | Confirmed debug/diagnostic helper in MESA 26.4.1 |
| `debug` | `star__init` | `star/private/mesh_plan.f90` | `open_debug_file` | `PASS` | Confirmed debug/diagnostic helper in MESA 26.4.1 |
| `debug` | `star__rsp` | `star/private/rsp_def.f90` | `rsp_dump_for_debug` | `PASS` | Confirmed debug/diagnostic helper in MESA 26.4.1 (bonus note: stale line ref 777-804 vs actual 670-709) |
| `debug` | `star__rsp` | `star/private/rsp_step.f90` | `store1_val` | `PASS` | Confirmed debug/diagnostic helper in MESA 26.4.1 |
| `debug` | `star__solver` | `star/private/hydro_temperature.f90` | `set_xtras` | `PASS` | Confirmed debug/diagnostic helper in MESA 26.4.1 |
| `debug` | `star__solver` | `star/private/solver_support.f90` | `dump_equ` | `PASS` | Confirmed debug/diagnostic helper in MESA 26.4.1 |
| `debug` | `star__solver` | `star/private/solver_support.f90` | `show_stuff` | `PASS` | Confirmed debug/diagnostic helper in MESA 26.4.1 |
| `debug` | `star__step` | `star/private/hydro_rotation.f90` | `check_omega` | `PASS` | Confirmed debug/diagnostic helper in MESA 26.4.1 |
| `debug` | `utils` | `utils/private/utils_idict.f90` | `show_key1_key2_entries` | `PASS` | Confirmed debug/diagnostic helper in MESA 26.4.1 |
| `file_output` | `gyre` | `gyre/gyre/src/output/detail_m.fypp` | `write_${T}$_model_` | `PASS` | gyre_mesa_m.fypp never invokes detail_m/summary_m/hdf_writer_m/txt_writer_m; 0 hits in 13 shipped gyre*.in |
| `file_output` | `gyre` | `gyre/gyre/src/output/detail_m.fypp` | `write_context_` | `PASS` | gyre_mesa_m.fypp never invokes detail_m/summary_m/hdf_writer_m/txt_writer_m; 0 hits in 13 shipped gyre*.in |
| `file_output` | `gyre` | `gyre/gyre/src/output/hdf_writer_m.fypp` | `write_${S}$_${R}$` | `PASS` | gyre_mesa_m.fypp never invokes detail_m/summary_m/hdf_writer_m/txt_writer_m; 0 hits in 13 shipped gyre*.in |
| `file_output` | `gyre` | `gyre/gyre/src/output/summary_m.fypp` | `cache` | `PASS` | gyre_mesa_m.fypp never invokes detail_m/summary_m/hdf_writer_m/txt_writer_m; 0 hits in 13 shipped gyre*.in |
| `file_output` | `gyre` | `gyre/gyre/src/output/summary_m.fypp` | `cache_context_` | `PASS` | gyre_mesa_m.fypp never invokes detail_m/summary_m/hdf_writer_m/txt_writer_m; 0 hits in 13 shipped gyre*.in |
| `file_output` | `gyre` | `gyre/gyre/src/output/summary_m.fypp` | `cache_model_` | `PASS` | gyre_mesa_m.fypp never invokes detail_m/summary_m/hdf_writer_m/txt_writer_m; 0 hits in 13 shipped gyre*.in |
| `file_output` | `gyre` | `gyre/gyre/src/output/summary_m.fypp` | `cache_wave_` | `PASS` | gyre_mesa_m.fypp never invokes detail_m/summary_m/hdf_writer_m/txt_writer_m; 0 hits in 13 shipped gyre*.in |
| `file_output` | `gyre` | `gyre/gyre/src/output/txt_writer_m.fypp` | `final` | `PASS` | gyre_mesa_m.fypp never invokes detail_m/summary_m/hdf_writer_m/txt_writer_m; 0 hits in 13 shipped gyre*.in |
| `file_output` | `gyre` | `gyre/gyre/src/output/txt_writer_m.fypp` | `write_${S}$_1` | `PASS` | gyre_mesa_m.fypp never invokes detail_m/summary_m/hdf_writer_m/txt_writer_m; 0 hits in 13 shipped gyre*.in |
| `file_output` | `gyre` | `gyre/gyre/src/output/txt_writer_m.fypp` | `write_c_0` | `PASS` | gyre_mesa_m.fypp never invokes detail_m/summary_m/hdf_writer_m/txt_writer_m; 0 hits in 13 shipped gyre*.in |
| `fortran_global` | `astero` | `astero/public/astero_def.f90` | `init_astero_def` | `PASS` | Confirmed Fortran global/handle/OpenMP wrapper |
| `fortran_global` | `binary` | `binary/public/binary_def.f90` | `is_donor` | `PASS` | Confirmed Fortran global/handle/OpenMP wrapper (bonus note: stale line ref system/init.rs:557 vs actual :651) |
| `fortran_global` | `chem` | `chem/public/chem_def.f90` | `init_chem_tables` | `PASS` | Confirmed Fortran global/handle/OpenMP wrapper |
| `fortran_global` | `ionization` | `ionization/private/mod_ionization.f90` | `do_init_ionization` | `PASS` | Confirmed Fortran global/handle/OpenMP wrapper |
| `fortran_global` | `star` | `star/private/alloc.f90` | `init_alloc` | `PASS` | Confirmed Fortran global/handle/OpenMP wrapper |
| `fortran_global` | `star` | `star/public/star_lib.f90` | `star_do_garbage_collection` | `PASS` | Confirmed Fortran global/handle/OpenMP wrapper |
| `fortran_global` | `star` | `star/public/star_lib.f90` | `star_set_colors_handles` | `PASS` | Confirmed Fortran global/handle/OpenMP wrapper |
| `fortran_global` | `star` | `star/public/star_lib.f90` | `star_set_kap_and_eos_handles` | `PASS` | Confirmed Fortran global/handle/OpenMP wrapper |
| `fortran_global` | `star` | `star/public/star_lib.f90` | `starlib_shutdown` | `PASS` | Confirmed Fortran global/handle/OpenMP wrapper |
| `fortran_global` | `utils` | `utils/private/utils_openmp.f90` | `eval_OMP_SET_NUM_THREADS` | `PASS` | Confirmed Fortran global/handle/OpenMP wrapper (bonus note: reason omits Rust name utils_omp_set_num_threads at unwired.rs:77) |
| `fortran_io` | `adipls` | `adipls/adipack.c/adiajobs/sortsum.d.f` | `prtsum` | `PASS` | Confirmed Fortran unit/file/format I/O or offline plotter helper (adipls/adipack.c/adiajobs/sortsum.d.f) |
| `fortran_io` | `astero` | `astero/public/astero_def.f90` | `read1_int` | `PASS` | Confirmed Fortran unit/file/format I/O or offline plotter helper (astero/public/astero_def.f90) |
| `fortran_io` | `gyre` | `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp` | `attr_names` | `FAIL` | stale_hdf5io_unused_helper: Unimplemented HDF5 query helper not needed by tar_fit_m.rs; stale Phase-B decision text should be replaced |
| `fortran_io` | `gyre` | `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp` | `op_name_` | `FAIL` | stale_hdf5io_unused_helper: Unimplemented HDF5 query helper not needed by tar_fit_m.rs; stale Phase-B decision text should be replaced |
| `fortran_io` | `gyre` | `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp` | `read_${obj_type}$_${suffix}$_${rank}$_` | `FAIL` | stale_hdf5io_implemented: crates/spyres-gyre/src/hdf5io.rs:166-192 (read_attr_real, read_attr_int; partial numeric scalar subset) |
| `fortran_io` | `gyre` | `gyre/gyre/src/interp/cubic_interp_m.fypp` | `read_${S}$_` | `PASS` | Confirmed Fortran unit/file/format I/O or offline plotter helper (gyre/gyre/src/interp/cubic_interp_m.fypp) |
| `fortran_io` | `gyre` | `gyre/gyre/src/model/parfaitd_file_m.fypp` | `read_parfaitd_data_v1_00_` | `PASS` | Confirmed Fortran unit/file/format I/O or offline plotter helper (gyre/gyre/src/model/parfaitd_file_m.fypp) |
| `fortran_io` | `rates` | `rates/private/load_ecapture.f90` | `failed` | `PASS` | Confirmed Fortran unit/file/format I/O or offline plotter helper (rates/private/load_ecapture.f90) |
| `fortran_io` | `rates` | `rates/private/ratelib.f90` | `show_nacre_terms` | `PASS` | Confirmed Fortran unit/file/format I/O or offline plotter helper (rates/private/ratelib.f90) |
| `fortran_io` | `rates` | `rates/private/suzuki_tables.f90` | `failed` | `PASS` | Confirmed Fortran unit/file/format I/O or offline plotter helper (rates/private/suzuki_tables.f90) |
| `fortran_io` | `star__init` | `star/job/run_star_support.f90` | `do_report_mass_not_fe56` | `FAIL` | ported_live: crates/spyres-star/src/init/run_star_support_extra.rs:508, called at stage_stepper.rs:1330 |
| `fortran_io` | `star__rsp` | `star/private/rsp.f90` | `error` | `PASS` | Confirmed Fortran unit/file/format I/O or offline plotter helper (star/private/rsp.f90) |
| `fortran_io` | `star__step` | `star/private/evolve.f90` | `failed` | `PASS` | Confirmed Fortran unit/file/format I/O or offline plotter helper (star/private/evolve.f90) |
| `fortran_io` | `star__step` | `star/private/rotation_mix_info.f90` | `failed` | `PASS` | Confirmed Fortran unit/file/format I/O or offline plotter helper (star/private/rotation_mix_info.f90) |
| `fortran_mem` | `binary` | `binary/private/binary_history_specs.f90` | `make_room` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `chem` | `chem/public/chem_def.f90` | `allocate_nuclide_data` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `colors` | `colors/private/colors_utils.f90` | `append_token` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `eos` | `eos/private/helm_alloc.f90` | `alloc_2d_array` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `eos` | `eos/public/eos_lib.f90` | `alloc_eos_handle` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `gyre` | `gyre/gyre/src/forum/src/lib/cinter_m.fypp` | `c_f_len_ptr_` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `kap` | `kap/private/kapcn.f90` | `kapCN_shutdown` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `kap` | `kap/public/kap_lib.f90` | `kap_ptr` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `net` | `net/private/net_burn.f90` | `get_pointers` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `net` | `net/public/net_def.f90` | `get_net_ptr` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `net` | `net/public/net_lib.f90` | `get_net_reaction_table_ptr` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `num` | `num/public/num_isolve.dek` | `isolve_work_sizes` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `num` | `num/public/num_ros2.dek` | `ros2_work_sizes` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `rates` | `rates/private/weaklib_tables.f90` | `new_weaklib_rate_table` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `star` | `star/private/alloc.f90` | `check_sizes` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `star` | `star/private/alloc.f90` | `do1_logical` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `star` | `star/private/alloc.f90` | `do3` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `star` | `star/private/alloc.f90` | `get1` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `star` | `star/private/alloc.f90` | `return1` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `star` | `star/private/alloc.f90` | `return_quad_array` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `star` | `star/public/star_lib.f90` | `free_star` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `star__init` | `star/private/adjust_mass.f90` | `do_work_arrays` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `star__init` | `star/private/mesh_adjust.f90` | `dealloc` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `star__rsp` | `star/private/rsp_def.f90` | `init_free` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `utils` | `utils/public/utils_lib.f90` | `enlarge_if_needed_1` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `utils` | `utils/public/utils_lib.f90` | `quad_realloc_if_needed_1` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `utils` | `utils/public/utils_lib.f90` | `realloc_quad2` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `fortran_mem` | `utils` | `utils/public/utils_lib.f90` | `realloc_real` | `PASS` | Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1 |
| `language_builtin` | `gyre` | `gyre/gyre/src/grid/point_m.fypp` | `op_eq_` | `PASS` | Point derives PartialEq at crates/spyres-gyre/src/grid.rs:10 |
| `offline_builder` | `eos` | `eos/eosCMS_builder/src/cms_mixing.f90` | `additive_volume` | `PASS` | Excluded from eos/make/makefile_base |
| `offline_builder` | `eos` | `eos/eosDT_builder/src/create_eos_files.f90` | `do_stop` | `PASS` | Excluded from eos/make/makefile_base |
| `offline_builder` | `eos` | `eos/eosDT_builder/src/eos5_xtrin_h-he.f` | `radsub_hhe` | `PASS` | Excluded from eos/make/makefile_base |
| `offline_builder` | `eos` | `eos/eosDT_builder/src/eos5_xtrin_h-he.f` | `t6rinteos_hhe` | `PASS` | Excluded from eos/make/makefile_base |
| `offline_builder` | `eos` | `eos/eosDT_builder/src/opal_core.f` | `esac` | `PASS` | Excluded from eos/make/makefile_base |
| `offline_builder` | `eos` | `eos/eosDT_builder/src/scvh_core.f90` | `alloc_for_scvh` | `PASS` | Excluded from eos/make/makefile_base |
| `offline_builder` | `eos` | `eos/eosDT_builder/src/scvh_core.f90` | `do_stop` | `PASS` | Excluded from eos/make/makefile_base |
| `offline_builder` | `eos` | `eos/eosDT_builder/src/xtrin.f` | `gmass` | `PASS` | Excluded from eos/make/makefile_base |
| `offline_builder` | `eos` | `eos/eosDT_builder/src/xtrin.f` | `radsub` | `PASS` | Excluded from eos/make/makefile_base |
| `offline_builder` | `eos` | `eos/eosFreeEOS_builder/src/free_eos_table.f90` | `mesa_eos_eval` | `PASS` | Excluded from eos/make/makefile_base |
| `pgstar_plotting` | `plotting` | `astero/private/pgstar_astero_plots.f90` | `do_echelle_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `astero/private/pgstar_astero_plots.f90` | `do_ratios_plot_in_grid` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `astero/private/pgstar_astero_plots_stub.f90` | `write_plot_to_file` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `binary/private/pgbinary_ctrls_io.f90` | `read_pgbinary` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `binary/private/pgbinary_full.f90` | `read_pgbinary_inlist` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `binary/private/pgbinary_full.f90` | `set_win_file_data` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `binary/private/pgbinary_grid.f90` | `grid2_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `binary/private/pgbinary_hist_track.f90` | `History_Track6_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `binary/private/pgbinary_hist_track.f90` | `do_History_Track7_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `binary/private/pgbinary_history_panels.f90` | `History_Panels8_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `binary/private/pgbinary_orbit.f90` | `f` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `binary/private/pgbinary_stub.f90` | `update_pgbinary_plots` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `binary/private/pgbinary_summary.f90` | `Text_Summary3_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `binary/private/pgbinary_summary.f90` | `do_Text_Summary8_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `binary/private/pgbinary_support.f90` | `show_box_pgbinary` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_color_magnitude.f90` | `Color_Magnitude4_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_color_magnitude.f90` | `Color_Magnitude6_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_color_magnitude.f90` | `Color_Magnitude7_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_color_magnitude.f90` | `do_Color_Magnitude5_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_dpg_dnu.f90` | `dPg_dnu_Plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_full.f90` | `do_read_pgstar_controls` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_full.f90` | `do_start_new_run_for_pgstar` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_full.f90` | `update_pgstar_history_file` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_grid.f90` | `do_grid6_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_grid.f90` | `grid8_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_grid.f90` | `grid9_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_hist_track.f90` | `History_Track3_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_hist_track.f90` | `do_Hist_Track` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_hist_track.f90` | `do_History_Track2_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_hist_track.f90` | `null_decorate` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_history_panels.f90` | `History_Panels4_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_kipp.f90` | `plot_L_line` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_kipp.f90` | `setup_L_yaxis` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_logg_teff.f90` | `do_logg_Teff_Plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_network.f90` | `do_network_panel` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_network.f90` | `do_network_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_power.f90` | `do_power_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_profile_panels.f90` | `Profile_Panels5_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_r_l.f90` | `do_R_L_Plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_stub.f90` | `do_show_pgstar_annotations` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_stub.f90` | `show_box_pgstar` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_stub.f90` | `show_left_yaxis_label_pgmtxt_pgstar` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_stub.f90` | `show_left_yaxis_label_pgstar` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_summary.f90` | `Summary_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_summary.f90` | `Text_Summary4_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_summary.f90` | `do_Text_Summary2_plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_summary.f90` | `show_column` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_summary_burn.f90` | `plot` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_summary_profile.f90` | `summary_profile_line_legend` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_support.f90` | `do_show_mixing_section` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_support.f90` | `show_left_yaxis_label_pgmtxt_pgstar` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_support.f90` | `show_leftover_convective_section` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_support.f90` | `show_model_number_pgstar` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_support.f90` | `show_rotation_section` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_support.f90` | `show_xaxis_name` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_trho_profile.f90` | `add_TR_line` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_trho_profile.f90` | `do_accretion_mesh_borders` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_trho_profile.f90` | `do_eos_regions` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `plotting` | `star/private/pgstar_trho_profile.f90` | `do_kap_regions` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `star` | `star/public/star_lib.f90` | `create_pgstar_file_name` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `pgstar_plotting` | `star` | `star/public/star_lib.f90` | `start_new_run_for_pgstar` | `PASS` | Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine |
| `standalone_program` | `adipls` | `adipls/adipack.c/adiajobs/form-amdl.d.f` | `main` | `PASS` | ADIPLS files excluded from makefile_adipls; GYRE files are frontend/unit-test programs |
| `standalone_program` | `adipls` | `adipls/adipack.c/adiajobs/redistrb.d.f` | `rseta4` | `PASS` | ADIPLS files excluded from makefile_adipls; GYRE files are frontend/unit-test programs |
| `standalone_program` | `adipls` | `adipls/adipack.c/adiajobs/set-asscal.d.f` | `main` | `PASS` | ADIPLS files excluded from makefile_adipls; GYRE files are frontend/unit-test programs |
| `standalone_program` | `adipls` | `adipls/adipack.c/adiajobs/sr/inrnge.f` | `inrnge` | `PASS` | ADIPLS files excluded from makefile_adipls; GYRE files are frontend/unit-test programs |
| `standalone_program` | `adipls` | `adipls/adipack.c/adiajobs/sr/wrfreq.d.f` | `wrobsf` | `PASS` | ADIPLS files excluded from makefile_adipls; GYRE files are frontend/unit-test programs |
| `standalone_program` | `gyre` | `gyre/gyre/src/forum/src/test/test_arg_parser.fypp` | `proc_opt` | `PASS` | ADIPLS files excluded from makefile_adipls; GYRE files are frontend/unit-test programs |
| `standalone_program` | `gyre` | `gyre/gyre/src/frontend/gyre/gyre.fypp` | `process_mode_nad` | `PASS` | ADIPLS files excluded from makefile_adipls; GYRE files are frontend/unit-test programs |
| `standalone_program` | `gyre` | `gyre/gyre/src/frontend/gyre/gyre_map.fypp` | `read_out_par` | `PASS` | ADIPLS files excluded from makefile_adipls; GYRE files are frontend/unit-test programs |
| `standalone_program` | `gyre` | `gyre/gyre/src/frontend/tools/build_tar_fit.fypp` | `arg_proc` | `PASS` | ADIPLS files excluded from makefile_adipls; GYRE files are frontend/unit-test programs |
| `standalone_program` | `gyre` | `gyre/gyre/src/frontend/tools/poly_to_fgong.fypp` | `print_summary` | `PASS` | ADIPLS files excluded from makefile_adipls; GYRE files are frontend/unit-test programs |
| `standalone_program` | `gyre` | `gyre/gyre/src/frontend/tools/test_gyre_mesa.fypp` | `test_gyre_mesa` | `PASS` | ADIPLS files excluded from makefile_adipls; GYRE files are frontend/unit-test programs |
| `standalone_program` | `gyre` | `gyre/gyre/src/math/unit/test_gyre_func.fpp` | `test_factorial` | `PASS` | ADIPLS files excluded from makefile_adipls; GYRE files are frontend/unit-test programs |
| `standalone_program` | `gyre` | `gyre/gyre/src/math/unit/test_gyre_func.fpp` | `test_spherical_Y` | `PASS` | ADIPLS files excluded from makefile_adipls; GYRE files are frontend/unit-test programs |
| `stub` | `adipls` | `adipls/adipack.c/adipls/user_adi.c.d.f` | `resdif` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `stub` | `astero` | `astero/private/adipls_support_procs.f90` | `resdif` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `stub` | `atm` | `atm/private/atm_t_tau_varying.f90` | `eval_solout` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `stub` | `colors` | `colors/public/colors_lib.f90` | `get_abs_mag_by_name` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `stub` | `colors` | `colors/public/colors_lib.f90` | `get_bc_id_by_name` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `stub` | `gyre` | `gyre/public/gyre_mesa_m_stub.f90` | `dW_dx` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `stub` | `ionization` | `ionization/public/ionization_lib.f90` | `create_ion_table_files` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `stub` | `mtx` | `mtx/public/mtx_decsol.dek` | `decsol` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `stub` | `num` | `num/public/newton_procs.dek` | `eval_equations` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `stub` | `num` | `num/public/num_interp_y.dek` | `interp_y` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `stub` | `num` | `num/public/num_simplex_fcn.dek` | `fcn` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `stub` | `num` | `num/public/num_solout_root_fcn.dek` | `f` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `stub` | `star__init` | `star/job/run_star_support.f90` | `null_binary_controls` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `stub` | `star__init` | `star/private/init.f90` | `null_data_for_binary_history_columns` | `PASS` | Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in MESA 26.4.1 |
| `superseded` | `adipls` | `adipls/adipack.c/gensr/ofiles.f` | `addfil` | `PASS` | adipls/make/makefile_adipls:45,94 builds ofiles_blstio.f from ofiles.c.f and blstio.f |
| `superseded` | `adipls` | `adipls/adipack.c/gensr/ofiles.f` | `close_file` | `PASS` | adipls/make/makefile_adipls:45,94 builds ofiles_blstio.f from ofiles.c.f and blstio.f |
| `superseded` | `adipls` | `adipls/adipack.c/gensr/ofiles.f` | `newfil` | `PASS` | adipls/make/makefile_adipls:45,94 builds ofiles_blstio.f from ofiles.c.f and blstio.f |
| `superseded` | `adipls` | `adipls/adipack.c/gensr/ofiles.f` | `nscfil` | `PASS` | adipls/make/makefile_adipls:45,94 builds ofiles_blstio.f from ofiles.c.f and blstio.f |
| `superseded` | `adipls` | `adipls/adipack.c/gensr/ofiles.f` | `ofiles` | `PASS` | adipls/make/makefile_adipls:45,94 builds ofiles_blstio.f from ofiles.c.f and blstio.f |
| `superseded` | `adipls` | `adipls/adipack.c/gensr/ofiles.f` | `openf` | `PASS` | adipls/make/makefile_adipls:45,94 builds ofiles_blstio.f from ofiles.c.f and blstio.f |
| `superseded` | `adipls` | `adipls/adipack.c/gensr/ofiles.f` | `openfc` | `PASS` | adipls/make/makefile_adipls:45,94 builds ofiles_blstio.f from ofiles.c.f and blstio.f |
| `superseded` | `adipls` | `adipls/adipack.c/gensr/ofiles.f` | `openfs` | `PASS` | adipls/make/makefile_adipls:45,94 builds ofiles_blstio.f from ofiles.c.f and blstio.f |
| `superseded` | `adipls` | `adipls/adipack.c/gensr/ofiles.f` | `opnfil` | `PASS` | adipls/make/makefile_adipls:45,94 builds ofiles_blstio.f from ofiles.c.f and blstio.f |
| `superseded` | `adipls` | `adipls/adipack.c/gensr/ofiles.f` | `stfile` | `PASS` | adipls/make/makefile_adipls:45,94 builds ofiles_blstio.f from ofiles.c.f and blstio.f |
| `terminal_output` | `binary` | `binary/private/binary_do_one_utils.f90` | `do_binary_terminal_summary` | `PASS` | Confirmed stdout/terminal formatting omitted by SPYRES (binary/private/binary_do_one_utils.f90) |
| `terminal_output` | `binary` | `binary/private/binary_do_one_utils.f90` | `do_show_binary_log_description` | `PASS` | Confirmed stdout/terminal formatting omitted by SPYRES (binary/private/binary_do_one_utils.f90) |
| `terminal_output` | `binary` | `binary/private/binary_do_one_utils.f90` | `do_show_binary_terminal_header` | `PASS` | Confirmed stdout/terminal formatting omitted by SPYRES (binary/private/binary_do_one_utils.f90) |
| `terminal_output` | `binary` | `binary/private/binary_do_one_utils.f90` | `output_binary_terminal_header` | `PASS` | Confirmed stdout/terminal formatting omitted by SPYRES (binary/private/binary_do_one_utils.f90) |
| `terminal_output` | `binary` | `binary/private/binary_do_one_utils.f90` | `output_binary_terminal_summary` | `PASS` | Confirmed stdout/terminal formatting omitted by SPYRES (binary/private/binary_do_one_utils.f90) |
| `terminal_output` | `binary` | `binary/private/binary_do_one_utils.f90` | `write_binary_terminal_header` | `PASS` | Confirmed stdout/terminal formatting omitted by SPYRES (binary/private/binary_do_one_utils.f90) |
| `terminal_output` | `gyre` | `gyre/gyre/src/common/util_m.fypp` | `form_header` | `PASS` | Confirmed stdout/terminal formatting omitted by SPYRES (gyre/gyre/src/common/util_m.fypp) |
| `terminal_output` | `star` | `star/public/star_lib.f90` | `show_log_description` | `FAIL` | ported_live: crates/spyres-star/src/init/job_init.rs:1164,3914 (show_log_description) |
| `terminal_output` | `star__step` | `star/private/do_one_utils.f90` | `do_show_log_description` | `FAIL` | ported_live: crates/spyres-star/src/init/job_init.rs:1164,3914 (show_log_description) |
| `unused_library_helper` | `gyre` | `gyre/gyre/src/forum/src/lib/string_m.fypp` | `get_` | `PASS` | 0 callers of these 10 string_m.fypp helpers from gyre_mesa_m path |
| `unused_library_helper` | `gyre` | `gyre/gyre/src/forum/src/lib/string_m.fypp` | `get_set_` | `PASS` | 0 callers of these 10 string_m.fypp helpers from gyre_mesa_m path |
| `unused_library_helper` | `gyre` | `gyre/gyre/src/forum/src/lib/string_m.fypp` | `get_unit_` | `PASS` | 0 callers of these 10 string_m.fypp helpers from gyre_mesa_m path |
| `unused_library_helper` | `gyre` | `gyre/gyre/src/forum/src/lib/string_m.fypp` | `insert` | `PASS` | 0 callers of these 10 string_m.fypp helpers from gyre_mesa_m path |
| `unused_library_helper` | `gyre` | `gyre/gyre/src/forum/src/lib/string_m.fypp` | `put_` | `PASS` | 0 callers of these 10 string_m.fypp helpers from gyre_mesa_m path |
| `unused_library_helper` | `gyre` | `gyre/gyre/src/forum/src/lib/string_m.fypp` | `put_line_` | `PASS` | 0 callers of these 10 string_m.fypp helpers from gyre_mesa_m path |
| `unused_library_helper` | `gyre` | `gyre/gyre/src/forum/src/lib/string_m.fypp` | `put_unit_` | `PASS` | 0 callers of these 10 string_m.fypp helpers from gyre_mesa_m path |
| `unused_library_helper` | `gyre` | `gyre/gyre/src/forum/src/lib/string_m.fypp` | `remove` | `PASS` | 0 callers of these 10 string_m.fypp helpers from gyre_mesa_m path |
| `unused_library_helper` | `gyre` | `gyre/gyre/src/forum/src/lib/string_m.fypp` | `replace_auto_` | `PASS` | 0 callers of these 10 string_m.fypp helpers from gyre_mesa_m path |
| `unused_library_helper` | `gyre` | `gyre/gyre/src/forum/src/lib/string_m.fypp` | `split` | `PASS` | 0 callers of these 10 string_m.fypp helpers from gyre_mesa_m path |

## Not Verified

- **1241 unsampled rows in the 12 passing categories** were not individually read in this audit (`185` sampled across those 12 categories had zero failures, and `586` rows were in the 3 audited groups at baseline `cb2d2c4c5`; `1241 + 185 + 586 = 2012`).
- **Open follow-up PRs (`dead_code`):** those TOML corrections are deferred to PR3 through PR7 and remain recorded as findings above.
- **Passing-group minor findings** (Section 5) were recorded without editing those TOML files.
