# interp_2d unset-hint probe (#1410)

`interp_evbicub_db` (interp_2d_lib_db.f90:165) passes its uninitialised locals `i`, `j` to `herm2xy_db`, which
reads them at bicub_db.f:2140 and 2160 on non-uniform axes. The values are stack residue.

Recipe: copy `interp_2d/`, `lib/`, `include/` of a built MESA 26.4.1 into an overlay (symlink the rest), apply
`bicub_db_hint_probe.patch` (plain stores into module arrays, no I/O before the dump, so stack residue is not
disturbed), run `./mk && ./export` in the overlay's `interp_2d`, then `make MESA_DIR=<overlay> run`. Check that the
pristine `lib/libinterp_2d.a` has no `MARKER_HERM2XY` string.

Output `mesa_26_4_1_herm2xy_hints_atm_photosphere.tsv`: hints on entry (columns `i_in`, `j_in`) for 128 photosphere
table evaluations. Result: the hints are not constant. `j_in` is 0 on the first call after a different query and
otherwise the cell index found by the previous call; `i_in` takes -1, 1, 8 and 10.
