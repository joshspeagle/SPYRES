# Finite-difference probes of MESA's own interp_2d output

Two Fortran drivers call compiled MESA 26.4.1 (pristine `libatm.a`, `libionization.a`, link line as in
`atm_oracles/Makefile` and `ionization_oracles/Makefile`) and form centred finite differences of its own values.
They show that MESA's analytic `fvbicub_db` partials do not match a finite difference of its own values to the
tolerances that the fast-mode tests `test_eval_table_fast_mode_partials_match_centered_finite_differences` (spyres-atm)
and `test_fe56_he4_methods_modes_dual_and_domain_bounds` (spyres-ionization, Fast arm) expect:

- `fd_atm.f90`: solar L, R, M, photosphere table, `eps = 1e-5` in R. MESA's `dlnP_dlnR` is -0.67225670535 and its
  finite difference is -0.67106148232 (relative difference 1.8e-3; the tests require 1e-6). SPYRES strict mode returns
  bit-identical `lnT`, `lnP` and partials at all three radii.
- `fd_ion.f90`: `eval_charge_of_Fe56_in_He4` at (26.25, 7.15), `h = 1e-6`. MESA's finite difference in log10 n_e is
  1.3160313905302701, identical to the digit to the SPYRES strict finite difference; SPYRES's analytic `df_dx` is 1.6155.

The likely cause is the implicit single-precision (`REAL`) basis scalars in upstream `fvbicub_db`
(`interp_2d/private/bicub_db.f:24,1371-1698`; #672, #680), which add value steps of order 5e-7; this was not isolated
further here.
