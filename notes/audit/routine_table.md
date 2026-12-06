# Routine-level port table (generated)

<!-- GENERATED VIA scripts/dashboard/build_routine_table.py (#611). Do not edit by hand. -->

Derived from `benchmarks/dashboard/routine_inventory.json` (MESA r26.4.1, commit `c8c2026`), the `routine_map` entries of `benchmarks/dashboard/port_manifest.toml`, the verified oracle entries of `benchmarks/dashboard/test_taxonomy.toml` (see `notes/audit/oracle_provenance.md`), and the declared gaps of `benchmarks/history_harness/known_gaps.toml`. Machine-readable copy: `notes/audit/routine_table.json`.

## Evidence levels

Every routine is at one level. Lines are credited to a routine for its own lines only (its span minus the spans of the procedures contained in it), so a mapped parent does not credit its unmapped children, and the own lines of all routines plus the lines outside any routine equal the file's line count.

* `full`: the `routine_map` names the routine, the target passes the `routine_map` gate, and the routine is not listed in `routine_map_partial`.
* `partial`: mapped as above and listed in the file's `routine_map_partial`, because the Rust counterpart implements only part of the upstream routine.
* `deferred_scope`: deferred post-`v0.1.0` target module scope (`stella`, `#172`); counted separately as in-scope deferred work, never `N/A` and never `unmapped`.
* `N/A`: declared not applicable to a Rust port in `benchmarks/dashboard/port_status_na.toml` (1,247 declared). Never counted as mapped and never removed from a denominator; both fractions are shown.
* `unmapped`: none of the above.
* `oracle exact` / `oracle print`: the routine is mapped in full and a verified `[[tests.oracles]]` entry of an `oracle` test compares it with a committed MESA 26.4.1 artifact, at 0 ULP (`exact`) or within a stated tolerance of printed MESA values (`print`). A routine with both is counted as exact. Entries are verified by `spyres.testing.inventory._oracle_provenance` (DECISIONS #80); claims that fail a check are listed in `notes/audit/oracle_provenance.md` and do not count.
* `exercised` (reached by a strict-pass history case) is not derived.

39 manifest files are not in the inventory (C sources and STELLA `.trf` files) and are excluded from every figure; none of them is in the core engine modules. Contained procedures are separate routines, counted once each.

## Core engine (`star`, `star_data`, `binary`, `astero`)

| Measure | Value |
| :--- | ---: |
| Upstream lines | 144,952 |
| Lines in routines mapped in full | 5,779 |
| Lines in routines mapped in part | 92,332 |
| Lines in deferred-scope routines | 0 |
| Lines in not-applicable routines | 8,647 |
| Lines in unmapped routines | 16,576 |
| Lines outside routines | 21,618 |
| Lines in routines with exact oracle evidence | 2,861 |
| Lines in routines with print-precision oracle evidence only | 17 |
| Line-weighted full-mapping fraction (all lines) | 4.0% |
| Line-weighted partial-mapping fraction (all lines) | 63.7% |
| Full-mapping fraction excluding not-applicable lines | 4.2% |
| Partial-mapping fraction excluding not-applicable lines | 67.7% |
| Not-applicable fraction of all lines | 6.0% |
| Line-weighted oracle fraction (exact / print) | 2.0% / 0.0% |
| Whole-file ported fraction (existing headline) | 4.5% |
| Routines (full / partial / deferred / N/A / unmapped / total) | 148 / 1,491 / 0 / 393 / 556 / 2,588 |
| Routines with oracle evidence (exact / print) | 50 / 2 |

The fractions answer different questions. The whole-file figure counts every line of a file whose hand-set status is ported; the line-weighted figures count only the own lines of routines that carry the named evidence. Neither is a statement about agreement with MESA.

## Per module

| Module | Files | Routines | Full | Partial | Deferred (#172) | N/A | Unmapped | Oracle (exact / print) | Upstream lines | Lines full | Lines partial | Lines deferred | Lines N/A | Lines unmapped | Outside routines | Full | Partial | Deferred | Full excl. N/A | Oracle (exact / print) | Whole-file ported |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `star` | 173 | 2,176 | 141 | 1,255 | 0 | 324 | 456 | 50 / 0 | 120,509 | 5,638 | 80,888 | 0 | 7,187 | 14,138 | 12,658 | 4.7% | 67.1% | 0.0% | 5.0% | 2.4% / 0.0% | 5.4% |
| `star_data` | 12 | 5 | 0 | 0 | 0 | 5 | 0 | 0 / 0 | 4,870 | 0 | 0 | 0 | 49 | 0 | 4,821 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% / 0.0% | 0.0% |
| `binary` | 47 | 218 | 4 | 120 | 0 | 24 | 70 | 0 / 2 | 11,638 | 28 | 6,226 | 0 | 869 | 1,758 | 2,757 | 0.2% | 53.5% | 0.0% | 0.3% | 0.0% / 0.1% | 0.0% |
| `astero` | 14 | 189 | 3 | 116 | 0 | 40 | 30 | 0 / 0 | 7,935 | 113 | 5,218 | 0 | 542 | 680 | 1,382 | 1.4% | 65.8% | 0.0% | 1.5% | 0.0% / 0.0% | 0.0% |
| `eos` | 57 | 326 | 106 | 79 | 0 | 28 | 113 | 36 / 2 | 28,666 | 5,597 | 6,867 | 0 | 1,186 | 7,865 | 7,151 | 19.5% | 24.0% | 0.0% | 20.4% | 8.4% / 0.5% | 0.0% |
| `kap` | 38 | 311 | 51 | 89 | 0 | 15 | 156 | 4 / 0 | 22,430 | 2,796 | 6,158 | 0 | 183 | 10,848 | 2,445 | 12.5% | 27.5% | 0.0% | 12.6% | 1.3% / 0.0% | 0.0% |
| `net` | 16 | 195 | 3 | 121 | 0 | 32 | 39 | 0 / 0 | 13,452 | 51 | 10,775 | 0 | 883 | 510 | 1,233 | 0.4% | 80.1% | 0.0% | 0.4% | 0.0% / 0.0% | 0.0% |
| `rates` | 26 | 477 | 154 | 72 | 0 | 45 | 206 | 153 / 0 | 17,217 | 4,947 | 3,628 | 0 | 742 | 4,959 | 2,941 | 28.7% | 21.1% | 0.0% | 30.0% | 28.6% / 0.0% | 0.0% |
| `neu` | 4 | 15 | 13 | 0 | 0 | 0 | 2 | 2 / 0 | 2,184 | 1,662 | 0 | 0 | 0 | 352 | 170 | 76.1% | 0.0% | 0.0% | 76.1% | 13.3% / 0.0% | 83.9% |
| `atm` | 19 | 93 | 26 | 17 | 0 | 5 | 45 | 26 / 0 | 6,853 | 1,753 | 1,429 | 0 | 75 | 2,093 | 1,503 | 25.6% | 20.9% | 0.0% | 25.9% | 25.6% / 0.0% | 18.1% |
| `turb` | 6 | 25 | 23 | 2 | 0 | 0 | 0 | 6 / 0 | 2,033 | 1,191 | 236 | 0 | 0 | 0 | 606 | 58.6% | 11.6% | 0.0% | 58.6% | 17.5% / 0.0% | 66.5% |
| `chem` | 7 | 67 | 46 | 0 | 0 | 9 | 12 | 46 / 0 | 4,195 | 2,199 | 0 | 0 | 813 | 318 | 865 | 52.4% | 0.0% | 0.0% | 65.0% | 52.4% / 0.0% | 91.1% |
| `ionization` | 22 | 67 | 1 | 31 | 0 | 3 | 32 | 0 / 0 | 3,859 | 10 | 1,251 | 0 | 67 | 1,727 | 804 | 0.3% | 32.4% | 0.0% | 0.3% | 0.0% / 0.0% | 0.0% |
| `colors` | 10 | 89 | 48 | 14 | 0 | 23 | 4 | 48 / 0 | 3,823 | 2,053 | 658 | 0 | 346 | 98 | 668 | 53.7% | 17.2% | 0.0% | 59.0% | 53.7% / 0.0% | 47.1% |
| `num` | 66 | 273 | 41 | 63 | 0 | 20 | 149 | 13 / 0 | 20,045 | 2,500 | 6,944 | 0 | 326 | 7,678 | 2,597 | 12.5% | 34.6% | 0.0% | 12.7% | 4.4% / 0.0% | 0.0% |
| `mtx` | 23 | 163 | 19 | 81 | 0 | 16 | 47 | 4 / 0 | 5,802 | 421 | 2,425 | 0 | 337 | 1,964 | 655 | 7.3% | 41.8% | 0.0% | 7.7% | 1.3% / 0.0% | 0.0% |
| `interp_1d` | 11 | 111 | 2 | 35 | 0 | 0 | 74 | 0 / 0 | 4,969 | 82 | 1,445 | 0 | 0 | 2,824 | 618 | 1.7% | 29.1% | 0.0% | 1.7% | 0.0% / 0.0% | 0.0% |
| `interp_2d` | 10 | 82 | 16 | 18 | 0 | 0 | 48 | 2 / 0 | 13,565 | 2,331 | 2,524 | 0 | 0 | 8,200 | 510 | 17.2% | 18.6% | 0.0% | 17.2% | 2.4% / 0.0% | 0.9% |
| `auto_diff` | 10 | 927 | 546 | 4 | 0 | 0 | 377 | 48 / 61 | 14,353 | 6,774 | 30 | 0 | 0 | 3,502 | 4,047 | 47.2% | 0.2% | 0.0% | 47.2% | 3.7% / 3.5% | 0.0% |
| `math` | 6 | 35 | 18 | 1 | 0 | 0 | 16 | 2 / 0 | 936 | 296 | 25 | 0 | 0 | 164 | 451 | 31.6% | 2.7% | 0.0% | 31.6% | 4.8% / 0.0% | 0.0% |
| `const` | 2 | 2 | 0 | 0 | 0 | 2 | 0 | 0 / 0 | 256 | 0 | 0 | 0 | 48 | 0 | 208 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% / 0.0% | 100.0% |
| `utils` | 11 | 150 | 17 | 10 | 0 | 40 | 83 | 0 / 0 | 3,398 | 332 | 171 | 0 | 595 | 1,516 | 784 | 9.8% | 5.0% | 0.0% | 11.8% | 0.0% / 0.0% | 0.0% |
| `gyre` | 171 | 983 | 39 | 245 | 0 | 25 | 674 | 19 / 0 | 55,708 | 792 | 12,006 | 0 | 435 | 27,508 | 14,967 | 1.4% | 21.6% | 0.0% | 1.4% | 0.7% / 0.0% | 0.0% |
| `adipls` | 133 | 221 | 9 | 39 | 0 | 32 | 141 | 1 / 0 | 30,923 | 655 | 10,365 | 0 | 1,172 | 18,572 | 159 | 2.1% | 33.5% | 0.0% | 2.2% | 0.3% / 0.0% | 0.0% |
| `stella` | 109 | 238 | 0 | 0 | 238 | 0 | 0 | 0 / 0 | 45,351 | 0 | 0 | 39,716 | 0 | 0 | 5,635 | 0.0% | 0.0% | 87.6% | 0.0% | 0.0% / 0.0% | 0.0% |
| `plotting` | 58 | 559 | 0 | 0 | 0 | 559 | 0 | 0 / 0 | 35,732 | 0 | 0 | 0 | 25,133 | 0 | 10,599 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% / 0.0% | 0.0% |

## Derived status ceiling

The ceiling is the highest status that the routine evidence of a file supports. The rule counts full mappings only, over the file's applicable routines (those not declared not applicable):

* none mapped in full or in part, or no applicable routines: no ceiling claim;
* any applicable routine partial or unmapped: `partial`, and the file is not eligible for a raise;
* all applicable routines mapped in full: `ported_unchecked`;
* all mapped in full and each has exact (0-ULP) oracle evidence: `kernel_reference_vectors` (print-precision evidence does not count).

`case_level_evidence` is never a ceiling because the `exercised` level is not derived. Contained procedures count as routines. A ceiling over the hand-set status is a candidate for review, not a raise: the table reads no status as evidence and changes none, and nothing gates on this section.

### Hand-set status above the ceiling (8 files)

Files whose status needs more than the routine evidence gives. Files with no ceiling claim are not listed; 3 files with a ported status have no ceiling claim. Largest ten:

| File | Status | Ceiling | Lines | Routines | Full | Partial | N/A | Oracle (exact / print) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `star/private/diffusion.f90` | kernel_reference_vectors | partial | 2,050 | 30 | 1 | 17 | 9 | 0 / 0 |
| `star/private/diffusion_support.f90` | kernel_reference_vectors | partial | 1,800 | 16 | 2 | 14 | 0 | 0 / 0 |
| `star/private/paquette_coeffs.f90` | kernel_reference_vectors | partial | 721 | 3 | 0 | 2 | 1 | 0 / 0 |
| `star/private/solve_omega_mix.f90` | kernel_reference_vectors | partial | 669 | 7 | 1 | 3 | 3 | 0 / 0 |
| `star/private/phase_separation.f90` | kernel_reference_vectors | partial | 400 | 7 | 2 | 5 | 0 | 0 / 0 |
| `turb/private/tdc.f90` | ported_unchecked | partial | 381 | 2 | 1 | 1 | 0 | 0 / 0 |
| `turb/private/thermohaline.f90` | ported_unchecked | partial | 363 | 6 | 5 | 1 | 0 | 0 / 0 |
| `interp_2d/private/bipm_db.f90` | ported_unchecked | partial | 120 | 2 | 0 | 2 | 0 | 0 / 0 |

### `partial` files with every applicable routine mapped in full (31 files)

Candidates for a reviewed raise to `ported_unchecked`. Largest ten:

| File | Status | Ceiling | Lines | Routines | Full | Partial | N/A | Oracle (exact / print) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `num/private/mod_newuoa.f` | partial | ported_unchecked | 1,583 | 6 | 6 | 0 | 0 | 2 / 0 |
| `eos/private/gauss_fermi.f90` | partial | ported_unchecked | 1,199 | 11 | 5 | 0 | 6 | 0 / 1 |
| `turb/private/tdc_support.f90` | partial | ported_unchecked | 681 | 11 | 11 | 0 | 0 | 0 / 0 |
| `star/private/mass_utils.f90` | partial | ported_unchecked | 594 | 9 | 9 | 0 | 0 | 0 / 0 |
| `eos/private/skye_coulomb.f90` | partial | ported_unchecked | 486 | 7 | 7 | 0 | 0 | 2 / 0 |
| `rates/private/screen5.f90` | partial | kernel_reference_vectors | 396 | 2 | 2 | 0 | 0 | 2 / 0 |
| `rates/private/load_ecapture.f90` | partial | kernel_reference_vectors | 353 | 5 | 3 | 0 | 2 | 3 / 0 |
| `rates/private/eval_coulomb.f90` | partial | kernel_reference_vectors | 350 | 9 | 9 | 0 | 0 | 9 / 0 |
| `eos/private/skye_coulomb_solid.f90` | partial | ported_unchecked | 348 | 8 | 8 | 0 | 0 | 2 / 0 |
| `rates/private/eval_ecapture.f90` | partial | kernel_reference_vectors | 334 | 1 | 1 | 0 | 0 | 1 / 0 |

## Per file (files with a non-absent status or a mapped routine)

| File | Module | Status | Ceiling | Lines | Routines | Full | Partial | N/A | Oracle (exact / print) | Lines full | Lines partial | Lines N/A | Lines unmapped | Outside |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adipls/adipack.c/adiajobs/freqdif.d.f` | `adipls` | absent | - | 1,308 | 5 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 3 | 1,305 | 0 |
| `adipls/adipack.c/adiajobs/lsqfreq.d.f` | `adipls` | absent | - | 391 | 2 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 4 | 387 | 0 |
| `adipls/adipack.c/adiajobs/sortsum.d.f` | `adipls` | absent | - | 453 | 2 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 18 | 435 | 0 |
| `adipls/adipack.c/adiajobs/sr/srdist.c.d.f` | `adipls` | partial | partial | 2,102 | 11 | 0 | 1 | 0 | 0 / 0 | 0 | 1,407 | 0 | 695 | 0 |
| `adipls/adipack.c/adipls/adipls.c.d.f` | `adipls` | partial | partial | 2,369 | 5 | 0 | 2 | 2 | 0 / 0 | 0 | 2,205 | 44 | 120 | 0 |
| `adipls/adipack.c/adipls/adirhs.c.d.f` | `adipls` | partial | ported_unchecked | 252 | 1 | 1 | 0 | 0 | 0 / 0 | 252 | 0 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/danorm.d.f` | `adipls` | partial | partial | 34 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 32 | 0 | 0 | 2 |
| `adipls/adipack.c/adipls/dmpgsm.d.f` | `adipls` | absent | - | 104 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 102 | 0 | 2 |
| `adipls/adipack.c/adipls/dmpmde.d.f` | `adipls` | absent | - | 108 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 106 | 0 | 2 |
| `adipls/adipack.c/adipls/dmpsum.d.f` | `adipls` | absent | - | 26 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 24 | 0 | 2 |
| `adipls/adipack.c/adipls/dump_obs.c.d.f` | `adipls` | absent | - | 93 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 93 | 0 | 0 |
| `adipls/adipack.c/adipls/geninh.d.f` | `adipls` | partial | partial | 60 | 2 | 0 | 1 | 1 | 0 / 0 | 0 | 51 | 9 | 0 | 0 |
| `adipls/adipack.c/adipls/kiner.n.d.f` | `adipls` | partial | kernel_reference_vectors | 87 | 1 | 1 | 0 | 0 | 1 / 0 | 85 | 0 | 0 | 0 | 2 |
| `adipls/adipack.c/adipls/mchcff.d.f` | `adipls` | partial | partial | 151 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 149 | 0 | 0 | 2 |
| `adipls/adipack.c/adipls/mchsol.n.d.f` | `adipls` | partial | partial | 166 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 166 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/nrtssl.d.f` | `adipls` | absent | - | 144 | 2 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 25 | 119 | 0 |
| `adipls/adipack.c/adipls/order.d.f` | `adipls` | partial | partial | 293 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 293 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/res_adimod.c.d.f` | `adipls` | partial | partial | 195 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 195 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/res_adipar.c.d.f` | `adipls` | partial | partial | 91 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 91 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/rsnfit.n.d.f` | `adipls` | partial | partial | 68 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 68 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/sclasl.c.d.f` | `adipls` | partial | ported_unchecked | 45 | 1 | 1 | 0 | 0 | 0 / 0 | 45 | 0 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/setbcs.n.d.f` | `adipls` | partial | partial | 774 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 774 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/setobs_st.c.d.f` | `adipls` | partial | partial | 150 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 150 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/setssm.n.d.f` | `adipls` | partial | ported_unchecked | 59 | 1 | 1 | 0 | 0 | 0 / 0 | 59 | 0 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/setups_adi.c.d.f` | `adipls` | partial | partial | 90 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 90 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/shtint.c.d.f` | `adipls` | partial | partial | 235 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 235 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/sigint.n.d.f` | `adipls` | partial | partial | 93 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 93 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/sigitc.c.d.f` | `adipls` | partial | partial | 114 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 114 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/sigitr.n.d.f` | `adipls` | partial | partial | 243 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 243 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/signew.n.d.f` | `adipls` | partial | partial | 371 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 371 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/sigout.c.d.f` | `adipls` | partial | partial | 418 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 418 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/sigscn.c.d.f` | `adipls` | partial | partial | 480 | 2 | 1 | 1 | 0 | 0 / 0 | 38 | 442 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/sigsol.c.d.f` | `adipls` | partial | partial | 470 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 470 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/stevft.n.d.f` | `adipls` | partial | partial | 152 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 152 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/sumout.d.f` | `adipls` | absent | - | 148 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 146 | 0 | 2 |
| `adipls/adipack.c/adipls/takata.d.f` | `adipls` | partial | partial | 96 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 96 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/user_adi.c.d.f` | `adipls` | absent | - | 13 | 3 | 0 | 0 | 3 | 0 / 0 | 0 | 0 | 9 | 0 | 4 |
| `adipls/adipack.c/adipls/varfrq.n.d.f` | `adipls` | partial | partial | 427 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 427 | 0 | 0 | 0 |
| `adipls/adipack.c/adipls/xlmult.d.f` | `adipls` | partial | ported_unchecked | 124 | 1 | 1 | 0 | 0 | 0 / 0 | 122 | 0 | 0 | 0 | 2 |
| `adipls/adipack.c/gensr/aramax.d.f` | `adipls` | partial | partial | 96 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 96 | 0 | 0 | 0 |
| `adipls/adipack.c/gensr/blstio.f` | `adipls` | absent | - | 23 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 23 | 0 | 0 |
| `adipls/adipack.c/gensr/cpycom.f` | `adipls` | absent | - | 58 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 58 | 0 | 0 |
| `adipls/adipack.c/gensr/derive.d.f` | `adipls` | partial | partial | 234 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 234 | 0 | 0 | 0 |
| `adipls/adipack.c/gensr/derivk.new.d.f` | `adipls` | partial | partial | 193 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 193 | 0 | 0 | 0 |
| `adipls/adipack.c/gensr/iprsgn.d.f` | `adipls` | absent | - | 46 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 46 | 0 | 0 |
| `adipls/adipack.c/gensr/leq.d.f` | `adipls` | partial | partial | 230 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 230 | 0 | 0 | 0 |
| `adipls/adipack.c/gensr/lininh4.d.f` | `adipls` | partial | partial | 259 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 259 | 0 | 0 | 0 |
| `adipls/adipack.c/gensr/lir.d.f` | `adipls` | partial | partial | 167 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 167 | 0 | 0 | 0 |
| `adipls/adipack.c/gensr/notwin.d.f` | `adipls` | partial | ported_unchecked | 21 | 1 | 1 | 0 | 0 | 0 / 0 | 21 | 0 | 0 | 0 | 0 |
| `adipls/adipack.c/gensr/notwni.f` | `adipls` | partial | ported_unchecked | 12 | 1 | 1 | 0 | 0 | 0 / 0 | 12 | 0 | 0 | 0 | 0 |
| `adipls/adipack.c/gensr/ofiles.c.f` | `adipls` | partial | partial | 506 | 12 | 0 | 2 | 10 | 0 / 0 | 0 | 115 | 391 | 0 | 0 |
| `adipls/adipack.c/gensr/rdilst.f` | `adipls` | absent | - | 43 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 43 | 0 | 0 |
| `adipls/adipack.c/gensr/skpcom.f` | `adipls` | absent | - | 28 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 28 | 0 | 0 |
| `adipls/adipack.c/gensr/store.d.f` | `adipls` | partial | ported_unchecked | 21 | 1 | 1 | 0 | 0 | 0 / 0 | 21 | 0 | 0 | 0 | 0 |
| `adipls/adipack.c/gensr/vinta.d.f` | `adipls` | partial | partial | 134 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 134 | 0 | 0 | 0 |
| `adipls/adipack.c/gensr/vintk.new.d.f` | `adipls` | partial | partial | 182 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 182 | 0 | 0 | 0 |
| `adipls/adipack.c/gensr/zero.d.f` | `adipls` | partial | partial | 23 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 23 | 0 | 0 | 0 |
| `astero/private/adipls_support.f90` | `astero` | partial | partial | 1,071 | 16 | 1 | 8 | 0 | 0 / 0 | 49 | 679 | 0 | 269 | 74 |
| `astero/private/adipls_support_procs.f90` | `astero` | partial | partial | 77 | 3 | 0 | 1 | 2 | 0 / 0 | 0 | 43 | 8 | 0 | 26 |
| `astero/private/adipls_support_procs_stub.f90` | `astero` | absent | - | 48 | 3 | 0 | 0 | 3 | 0 / 0 | 0 | 0 | 22 | 0 | 26 |
| `astero/private/adipls_support_stub.f90` | `astero` | absent | - | 266 | 12 | 0 | 0 | 12 | 0 / 0 | 0 | 0 | 189 | 0 | 77 |
| `astero/private/astero_run_support.f90` | `astero` | partial | partial | 1,127 | 22 | 0 | 20 | 0 | 0 / 0 | 0 | 1,026 | 0 | 32 | 69 |
| `astero/private/astero_support.f90` | `astero` | partial | partial | 1,530 | 43 | 2 | 38 | 2 | 0 / 0 | 64 | 1,327 | 6 | 18 | 115 |
| `astero/private/extras_support.f90` | `astero` | partial | partial | 1,238 | 28 | 0 | 17 | 7 | 0 / 0 | 0 | 1,016 | 84 | 62 | 76 |
| `astero/private/gyre_support.f90` | `astero` | partial | partial | 308 | 7 | 0 | 6 | 1 | 0 / 0 | 0 | 246 | 7 | 0 | 55 |
| `astero/private/gyre_support_stub.f90` | `astero` | absent | - | 49 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 14 | 0 | 35 |
| `astero/private/pgstar_astero_plots.f90` | `plotting` | absent | - | 645 | 13 | 0 | 0 | 13 | 0 / 0 | 0 | 0 | 600 | 0 | 45 |
| `astero/private/pgstar_astero_plots_stub.f90` | `plotting` | absent | - | 45 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 13 | 0 | 32 |
| `astero/public/astero_def.f90` | `astero` | partial | partial | 1,709 | 31 | 0 | 20 | 11 | 0 / 0 | 0 | 793 | 212 | 0 | 704 |
| `astero/public/astero_lib.f90` | `astero` | partial | partial | 146 | 6 | 0 | 6 | 0 | 0 / 0 | 0 | 88 | 0 | 0 | 58 |
| `atm/private/atm_irradiated.f90` | `atm` | kernel_reference_vectors | kernel_reference_vectors | 334 | 2 | 2 | 0 | 0 | 2 / 0 | 294 | 0 | 0 | 0 | 40 |
| `atm/private/atm_t_tau_relations.f90` | `atm` | kernel_reference_vectors | kernel_reference_vectors | 367 | 11 | 11 | 0 | 0 | 11 / 0 | 311 | 0 | 0 | 0 | 56 |
| `atm/private/atm_t_tau_uniform.f90` | `atm` | partial | partial | 702 | 6 | 2 | 4 | 0 | 2 / 0 | 335 | 320 | 0 | 0 | 47 |
| `atm/private/atm_t_tau_varying.f90` | `atm` | partial | partial | 824 | 9 | 0 | 8 | 1 | 0 / 0 | 0 | 746 | 30 | 0 | 48 |
| `atm/private/atm_table.f90` | `atm` | kernel_reference_vectors | kernel_reference_vectors | 447 | 3 | 3 | 0 | 0 | 3 / 0 | 407 | 0 | 0 | 0 | 40 |
| `atm/private/atm_utils.f90` | `atm` | partial | partial | 207 | 6 | 3 | 2 | 1 | 3 / 0 | 96 | 51 | 7 | 0 | 53 |
| `atm/private/e2_pairs.dek` | `atm` | partial | - | 581 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 581 |
| `atm/private/table_atm.f90` | `atm` | partial | partial | 684 | 8 | 2 | 3 | 3 | 2 / 0 | 294 | 312 | 38 | 0 | 40 |
| `atm/public/atm_def.f90` | `atm` | partial | - | 146 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 146 |
| `atm/public/atm_lib.f90` | `atm` | kernel_reference_vectors | kernel_reference_vectors | 93 | 3 | 3 | 0 | 0 | 3 / 0 | 16 | 0 | 0 | 0 | 77 |
| `auto_diff/private/auto_diff_real_15var_order1_module.f90` | `auto_diff` | partial | partial | 1,132 | 101 | 58 | 4 | 0 | 6 / 0 | 394 | 30 | 0 | 290 | 418 |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90` | `auto_diff` | partial | partial | 1,319 | 116 | 76 | 0 | 0 | 6 / 29 | 524 | 0 | 0 | 296 | 499 |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90` | `auto_diff` | partial | partial | 1,545 | 117 | 76 | 0 | 0 | 6 / 30 | 698 | 0 | 0 | 341 | 506 |
| `auto_diff/private/auto_diff_real_2var_order2_module.f90` | `auto_diff` | partial | partial | 2,009 | 117 | 79 | 0 | 0 | 6 / 0 | 1,119 | 0 | 0 | 381 | 509 |
| `auto_diff/private/auto_diff_real_2var_order3_module.f90` | `auto_diff` | partial | partial | 3,410 | 117 | 79 | 0 | 0 | 6 / 0 | 2,402 | 0 | 0 | 495 | 513 |
| `auto_diff/private/auto_diff_real_4var_order1_module.f90` | `auto_diff` | partial | partial | 1,751 | 119 | 76 | 0 | 0 | 6 / 0 | 830 | 0 | 0 | 401 | 520 |
| `auto_diff/private/auto_diff_real_star_order1_module.f90` | `auto_diff` | partial | partial | 1,307 | 115 | 76 | 0 | 0 | 6 / 2 | 524 | 0 | 0 | 290 | 493 |
| `auto_diff/private/auto_diff_real_tdc_module.f90` | `auto_diff` | partial | partial | 1,715 | 116 | 24 | 0 | 0 | 6 / 0 | 263 | 0 | 0 | 951 | 501 |
| `auto_diff/private/support_functions.f90` | `auto_diff` | partial | partial | 135 | 9 | 2 | 0 | 0 | 0 / 0 | 20 | 0 | 0 | 57 | 58 |
| `auto_diff/public/auto_diff.f90` | `auto_diff` | partial | - | 30 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 30 |
| `binary/job/run_binary.f90` | `binary` | partial | partial | 44 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 17 | 0 | 0 | 27 |
| `binary/other/mod_other_binary_extras.f90` | `binary` | partial | partial | 189 | 10 | 0 | 6 | 1 | 0 / 0 | 0 | 88 | 15 | 36 | 50 |
| `binary/other/mod_other_pgbinary_plots.f90` | `binary` | absent | - | 40 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 6 | 0 | 34 |
| `binary/other/pgbinary_decorator.f90` | `plotting` | absent | - | 47 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 10 | 0 | 37 |
| `binary/private/binary_ctrls_io.f90` | `binary` | partial | partial | 821 | 9 | 0 | 5 | 1 | 0 / 0 | 0 | 302 | 197 | 69 | 253 |
| `binary/private/binary_disk.f90` | `binary` | partial | partial | 318 | 7 | 2 | 5 | 0 | 0 / 0 | 11 | 254 | 0 | 0 | 53 |
| `binary/private/binary_do_one_utils.f90` | `binary` | absent | - | 373 | 6 | 0 | 0 | 6 | 0 / 0 | 0 | 0 | 330 | 0 | 43 |
| `binary/private/binary_edot.f90` | `binary` | partial | partial | 231 | 4 | 0 | 4 | 0 | 0 / 0 | 0 | 186 | 0 | 0 | 45 |
| `binary/private/binary_evolve.f90` | `binary` | partial | partial | 698 | 9 | 0 | 8 | 1 | 0 / 0 | 0 | 600 | 54 | 0 | 44 |
| `binary/private/binary_history.f90` | `binary` | partial | partial | 880 | 21 | 0 | 14 | 1 | 0 / 0 | 0 | 662 | 6 | 167 | 45 |
| `binary/private/binary_history_specs.f90` | `binary` | partial | partial | 286 | 7 | 0 | 4 | 3 | 0 / 0 | 0 | 224 | 20 | 0 | 42 |
| `binary/private/binary_irradiation.f90` | `binary` | partial | partial | 62 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 28 | 0 | 0 | 34 |
| `binary/private/binary_jdot.f90` | `binary` | partial | partial | 330 | 7 | 0 | 7 | 0 | 0 / 0 | 0 | 290 | 0 | 0 | 40 |
| `binary/private/binary_job_controls.inc` | `binary` | partial | - | 43 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 43 |
| `binary/private/binary_job_ctrls_io.f90` | `binary` | partial | partial | 331 | 8 | 0 | 4 | 1 | 0 / 0 | 0 | 118 | 46 | 80 | 87 |
| `binary/private/binary_mdot.f90` | `binary` | partial | partial | 1,023 | 14 | 0 | 14 | 0 | 0 / 0 | 0 | 973 | 0 | 0 | 50 |
| `binary/private/binary_photos.f90` | `binary` | absent | - | 324 | 5 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 9 | 276 | 39 |
| `binary/private/binary_private_def.f90` | `binary` | partial | partial | 297 | 4 | 0 | 1 | 3 | 0 / 0 | 0 | 43 | 137 | 0 | 117 |
| `binary/private/binary_roche_deformation.f90` | `binary` | partial | partial | 416 | 11 | 0 | 10 | 1 | 0 / 0 | 0 | 327 | 24 | 0 | 65 |
| `binary/private/binary_tides.f90` | `binary` | partial | partial | 461 | 8 | 0 | 8 | 0 | 0 / 0 | 0 | 414 | 0 | 0 | 47 |
| `binary/private/binary_timestep.f90` | `binary` | partial | partial | 325 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 289 | 0 | 0 | 36 |
| `binary/private/binary_utils.f90` | `binary` | partial | partial | 215 | 9 | 1 | 7 | 0 | 0 / 1 | 9 | 143 | 0 | 20 | 43 |
| `binary/private/binary_wind.f90` | `binary` | partial | partial | 173 | 3 | 0 | 3 | 0 | 0 / 0 | 0 | 137 | 0 | 0 | 36 |
| `binary/private/pgbinary_ctrls_io.f90` | `plotting` | absent | - | 2,846 | 4 | 0 | 0 | 4 | 0 / 0 | 0 | 0 | 1,470 | 0 | 1,376 |
| `binary/private/pgbinary_full.f90` | `plotting` | absent | - | 1,071 | 21 | 0 | 0 | 21 | 0 / 0 | 0 | 0 | 1,002 | 0 | 69 |
| `binary/private/pgbinary_grid.f90` | `plotting` | absent | - | 576 | 10 | 0 | 0 | 10 | 0 / 0 | 0 | 0 | 523 | 0 | 53 |
| `binary/private/pgbinary_hist_track.f90` | `plotting` | absent | - | 827 | 21 | 0 | 0 | 21 | 0 / 0 | 0 | 0 | 754 | 0 | 73 |
| `binary/private/pgbinary_history_panels.f90` | `plotting` | absent | - | 915 | 20 | 0 | 0 | 20 | 0 / 0 | 0 | 0 | 844 | 0 | 71 |
| `binary/private/pgbinary_lib.f90` | `plotting` | absent | - | 184 | 13 | 0 | 0 | 13 | 0 / 0 | 0 | 0 | 133 | 0 | 51 |
| `binary/private/pgbinary_orbit.f90` | `plotting` | absent | - | 300 | 7 | 0 | 0 | 7 | 0 / 0 | 0 | 0 | 262 | 0 | 38 |
| `binary/private/pgbinary_star.f90` | `plotting` | absent | - | 618 | 6 | 0 | 0 | 6 | 0 / 0 | 0 | 0 | 581 | 0 | 37 |
| `binary/private/pgbinary_stub.f90` | `plotting` | absent | - | 225 | 18 | 0 | 0 | 18 | 0 / 0 | 0 | 0 | 158 | 0 | 67 |
| `binary/private/pgbinary_summary.f90` | `plotting` | absent | - | 448 | 20 | 0 | 0 | 20 | 0 / 0 | 0 | 0 | 377 | 0 | 71 |
| `binary/private/pgbinary_summary_history.f90` | `plotting` | absent | - | 286 | 6 | 0 | 0 | 6 | 0 / 0 | 0 | 0 | 249 | 0 | 37 |
| `binary/private/pgbinary_support.f90` | `plotting` | absent | - | 711 | 29 | 0 | 0 | 29 | 0 / 0 | 0 | 0 | 617 | 0 | 94 |
| `binary/private/run_binary_support.f90` | `binary` | partial | partial | 1,016 | 4 | 0 | 4 | 0 | 0 / 0 | 0 | 975 | 0 | 0 | 41 |
| `binary/public/binary_controls.inc` | `binary` | partial | - | 190 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 190 |
| `binary/public/binary_data.inc` | `binary` | partial | - | 326 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 326 |
| `binary/public/binary_def.f90` | `binary` | absent | - | 292 | 4 | 0 | 0 | 4 | 0 / 0 | 0 | 0 | 25 | 0 | 267 |
| `binary/public/binary_lib.f90` | `binary` | partial | partial | 272 | 17 | 1 | 12 | 0 | 0 / 1 | 8 | 156 | 0 | 60 | 48 |
| `chem/private/chem_isos_io.f90` | `chem` | kernel_reference_vectors | kernel_reference_vectors | 233 | 4 | 4 | 0 | 0 | 4 / 0 | 200 | 0 | 0 | 0 | 33 |
| `chem/private/lodders_mod.f90` | `chem` | kernel_reference_vectors | kernel_reference_vectors | 106 | 2 | 2 | 0 | 0 | 2 / 0 | 76 | 0 | 0 | 0 | 30 |
| `chem/private/nuclide_set_mod.f90` | `chem` | kernel_reference_vectors | kernel_reference_vectors | 112 | 3 | 3 | 0 | 0 | 3 / 0 | 80 | 0 | 0 | 0 | 32 |
| `chem/public/chem_def.f90` | `chem` | kernel_reference_vectors | kernel_reference_vectors | 2,654 | 22 | 14 | 0 | 8 | 14 / 0 | 1,294 | 0 | 793 | 0 | 567 |
| `chem/public/chem_lib.f90` | `chem` | kernel_reference_vectors | kernel_reference_vectors | 717 | 24 | 23 | 0 | 1 | 23 / 0 | 549 | 0 | 20 | 0 | 148 |
| `colors/private/bolometric.f90` | `colors` | kernel_reference_vectors | kernel_reference_vectors | 191 | 4 | 4 | 0 | 0 | 4 / 0 | 149 | 0 | 0 | 0 | 42 |
| `colors/private/colors_ctrls_io.f90` | `colors` | partial | partial | 271 | 8 | 0 | 4 | 0 | 0 / 0 | 0 | 103 | 0 | 98 | 70 |
| `colors/private/colors_history.f90` | `colors` | kernel_reference_vectors | kernel_reference_vectors | 157 | 2 | 2 | 0 | 0 | 2 / 0 | 122 | 0 | 0 | 0 | 35 |
| `colors/private/colors_utils.f90` | `colors` | partial | partial | 1,111 | 25 | 16 | 8 | 1 | 16 / 0 | 540 | 459 | 20 | 0 | 92 |
| `colors/private/hermite_interp.f90` | `colors` | kernel_reference_vectors | kernel_reference_vectors | 443 | 10 | 10 | 0 | 0 | 10 / 0 | 384 | 0 | 0 | 0 | 59 |
| `colors/private/knn_interp.f90` | `colors` | kernel_reference_vectors | kernel_reference_vectors | 438 | 7 | 7 | 0 | 0 | 7 / 0 | 385 | 0 | 0 | 0 | 53 |
| `colors/private/linear_interp.f90` | `colors` | kernel_reference_vectors | kernel_reference_vectors | 342 | 4 | 4 | 0 | 0 | 4 / 0 | 290 | 0 | 0 | 0 | 52 |
| `colors/private/synthetic.f90` | `colors` | kernel_reference_vectors | kernel_reference_vectors | 230 | 5 | 5 | 0 | 0 | 5 / 0 | 183 | 0 | 0 | 0 | 47 |
| `colors/public/colors_def.f90` | `colors` | partial | - | 319 | 6 | 0 | 0 | 6 | 0 / 0 | 0 | 0 | 176 | 0 | 143 |
| `colors/public/colors_lib.f90` | `colors` | partial | partial | 321 | 18 | 0 | 2 | 16 | 0 / 0 | 0 | 96 | 150 | 0 | 75 |
| `const/public/const_def.f90` | `const` | ported_unchecked | - | 218 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 42 | 0 | 176 |
| `const/public/const_lib.f90` | `const` | ported_unchecked | - | 38 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 6 | 0 | 32 |
| `eos/private/create_EXCOR7_table.f90` | `eos` | partial | partial | 302 | 2 | 1 | 0 | 0 | 0 / 0 | 208 | 0 | 0 | 54 | 40 |
| `eos/private/eos_blend.f90` | `eos` | partial | ported_unchecked | 208 | 5 | 5 | 0 | 0 | 2 / 0 | 140 | 0 | 0 | 0 | 68 |
| `eos/private/eos_ctrls_io.f90` | `eos` | partial | partial | 697 | 8 | 0 | 2 | 0 | 0 / 0 | 0 | 121 | 0 | 293 | 283 |
| `eos/private/eos_helm_eval.f90` | `eos` | partial | partial | 361 | 4 | 0 | 4 | 0 | 0 / 0 | 0 | 319 | 0 | 0 | 42 |
| `eos/private/eoscms_eval.f90` | `eos` | partial | partial | 703 | 8 | 5 | 2 | 0 | 2 / 0 | 329 | 295 | 0 | 5 | 74 |
| `eos/private/eosde_eval.f90` | `eos` | partial | partial | 113 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 82 | 0 | 0 | 31 |
| `eos/private/eosdt_eval.f90` | `eos` | partial | partial | 2,537 | 30 | 6 | 22 | 0 | 4 / 0 | 591 | 1,719 | 0 | 105 | 122 |
| `eos/private/eosdt_load_tables.f90` | `eos` | partial | partial | 643 | 12 | 1 | 5 | 0 | 0 / 0 | 11 | 414 | 0 | 154 | 64 |
| `eos/private/eosdt_support.f90` | `eos` | partial | partial | 241 | 2 | 1 | 1 | 0 | 0 / 0 | 141 | 65 | 0 | 0 | 35 |
| `eos/private/eospc_eval.f90` | `eos` | partial | partial | 365 | 4 | 1 | 3 | 0 | 1 / 0 | 66 | 263 | 0 | 0 | 36 |
| `eos/private/eospt_eval.f90` | `eos` | partial | partial | 606 | 8 | 1 | 7 | 0 | 1 / 0 | 29 | 533 | 0 | 0 | 44 |
| `eos/private/gauss_fermi.f90` | `eos` | partial | ported_unchecked | 1,199 | 11 | 5 | 0 | 6 | 0 / 1 | 373 | 0 | 768 | 0 | 58 |
| `eos/private/helm.f90` | `eos` | partial | partial | 350 | 3 | 0 | 2 | 1 | 0 / 0 | 0 | 265 | 44 | 0 | 41 |
| `eos/private/helm_alloc.f90` | `eos` | partial | partial | 468 | 8 | 0 | 2 | 6 | 0 / 0 | 0 | 288 | 144 | 0 | 36 |
| `eos/private/helm_coulomb2.dek` | `eos` | partial | - | 420 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 420 |
| `eos/private/helm_declare_local_variables.dek` | `eos` | partial | - | 341 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 341 |
| `eos/private/helm_electron_positron.dek` | `eos` | partial | - | 641 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 641 |
| `eos/private/helm_gammas.dek` | `eos` | partial | - | 271 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 271 |
| `eos/private/helm_ideal_ions.dek` | `eos` | partial | - | 220 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 220 |
| `eos/private/helm_initialize_local_variables.dek` | `eos` | partial | - | 521 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 521 |
| `eos/private/helm_polynomials.f90` | `eos` | partial | ported_unchecked | 185 | 22 | 22 | 0 | 0 | 0 / 0 | 121 | 0 | 0 | 0 | 64 |
| `eos/private/helm_radiation.dek` | `eos` | partial | - | 67 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 67 |
| `eos/private/helm_store_results.dek` | `eos` | partial | - | 437 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 437 |
| `eos/private/helm_sum_totals.dek` | `eos` | partial | - | 169 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 169 |
| `eos/private/ideal.f90` | `eos` | partial | partial | 206 | 4 | 0 | 4 | 0 | 0 / 0 | 0 | 168 | 0 | 0 | 38 |
| `eos/private/ion_offset.f90` | `eos` | partial | partial | 84 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 43 | 0 | 0 | 41 |
| `eos/private/pc_eos.f90` | `eos` | partial | partial | 3,028 | 26 | 21 | 2 | 3 | 11 / 0 | 2,374 | 350 | 66 | 0 | 238 |
| `eos/private/pc_support.f90` | `eos` | partial | partial | 1,043 | 13 | 4 | 3 | 0 | 1 / 0 | 265 | 311 | 0 | 392 | 75 |
| `eos/private/skye.f90` | `eos` | partial | partial | 402 | 5 | 1 | 4 | 0 | 1 / 0 | 82 | 255 | 0 | 0 | 65 |
| `eos/private/skye_coulomb.f90` | `eos` | partial | ported_unchecked | 486 | 7 | 7 | 0 | 0 | 2 / 0 | 354 | 0 | 0 | 0 | 132 |
| `eos/private/skye_coulomb_liquid.f90` | `eos` | partial | ported_unchecked | 181 | 4 | 4 | 0 | 0 | 1 / 0 | 107 | 0 | 0 | 0 | 74 |
| `eos/private/skye_coulomb_solid.f90` | `eos` | partial | ported_unchecked | 348 | 8 | 8 | 0 | 0 | 2 / 0 | 236 | 0 | 0 | 0 | 112 |
| `eos/private/skye_ideal.f90` | `eos` | partial | partial | 708 | 4 | 3 | 1 | 0 | 1 / 0 | 42 | 622 | 0 | 0 | 44 |
| `eos/private/skye_thermodynamics.f90` | `eos` | partial | partial | 241 | 3 | 2 | 1 | 0 | 0 / 0 | 42 | 116 | 0 | 0 | 83 |
| `eos/public/eos_def.f90` | `eos` | partial | - | 642 | 8 | 0 | 0 | 7 | 0 / 0 | 0 | 0 | 130 | 80 | 432 |
| `eos/public/eos_lib.f90` | `eos` | partial | partial | 910 | 29 | 8 | 12 | 5 | 7 / 1 | 86 | 638 | 34 | 45 | 107 |
| `eos/public/helm_def.dek` | `eos` | partial | - | 646 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 646 |
| `gyre/gyre/src/ad/ad_bound_m.fypp` | `gyre` | partial | partial | 903 | 14 | 0 | 9 | 0 | 0 / 0 | 0 | 474 | 0 | 282 | 147 |
| `gyre/gyre/src/ad/ad_bvp_m.fypp` | `gyre` | partial | partial | 262 | 4 | 0 | 3 | 0 | 0 / 0 | 0 | 130 | 0 | 38 | 94 |
| `gyre/gyre/src/ad/ad_diff_m.fypp` | `gyre` | partial | partial | 134 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 60 | 0 | 0 | 74 |
| `gyre/gyre/src/ad/ad_eqns_m.fypp` | `gyre` | partial | partial | 271 | 4 | 0 | 4 | 0 | 0 / 0 | 0 | 173 | 0 | 0 | 98 |
| `gyre/gyre/src/ad/ad_match_m.fypp` | `gyre` | partial | partial | 222 | 3 | 0 | 3 | 0 | 0 / 0 | 0 | 136 | 0 | 0 | 86 |
| `gyre/gyre/src/ad/ad_trans_m.fypp` | `gyre` | partial | partial | 1,039 | 19 | 0 | 11 | 0 | 0 / 0 | 0 | 549 | 0 | 330 | 160 |
| `gyre/gyre/src/bvp/bvp_m.fypp` | `gyre` | partial | partial | 330 | 8 | 0 | 5 | 0 | 0 / 0 | 0 | 136 | 0 | 84 | 110 |
| `gyre/gyre/src/common/atmos_m.fypp` | `gyre` | partial | partial | 298 | 5 | 0 | 2 | 0 | 0 / 0 | 0 | 78 | 0 | 148 | 72 |
| `gyre/gyre/src/common/constants_m.fypp` | `gyre` | partial | partial | 188 | 3 | 0 | 2 | 0 | 0 / 0 | 0 | 48 | 0 | 41 | 99 |
| `gyre/gyre/src/common/freq_context_m.fypp` | `gyre` | partial | partial | 248 | 4 | 0 | 2 | 0 | 0 / 0 | 0 | 81 | 0 | 93 | 74 |
| `gyre/gyre/src/common/freq_m.fypp` | `gyre` | partial | partial | 160 | 4 | 0 | 3 | 0 | 0 / 0 | 0 | 71 | 0 | 24 | 65 |
| `gyre/gyre/src/common/string_m.fypp` | `gyre` | partial | partial | 393 | 8 | 0 | 1 | 0 | 0 / 0 | 0 | 69 | 0 | 233 | 91 |
| `gyre/gyre/src/common/util_m.fypp` | `gyre` | partial | partial | 265 | 6 | 0 | 2 | 2 | 0 / 0 | 0 | 48 | 47 | 78 | 92 |
| `gyre/gyre/src/context/context_m.fypp` | `gyre` | partial | partial | 571 | 15 | 1 | 8 | 0 | 0 / 0 | 16 | 232 | 0 | 174 | 149 |
| `gyre/gyre/src/diff/colloc_diff_m.fypp` | `gyre` | partial | partial | 391 | 6 | 0 | 5 | 0 | 0 / 0 | 0 | 231 | 0 | 21 | 139 |
| `gyre/gyre/src/diff/diff_factory_m.fypp` | `gyre` | partial | partial | 102 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 36 | 0 | 0 | 66 |
| `gyre/gyre/src/diff/magnus_diff_m.fypp` | `gyre` | partial | partial | 358 | 5 | 0 | 3 | 0 | 0 / 0 | 0 | 182 | 0 | 66 | 110 |
| `gyre/gyre/src/ext/ext_complex_m.fypp` | `gyre` | partial | partial | 921 | 33 | 7 | 17 | 0 | 7 / 0 | 124 | 401 | 0 | 133 | 263 |
| `gyre/gyre/src/ext/ext_real_m.fypp` | `gyre` | partial | partial | 810 | 27 | 12 | 12 | 0 | 12 / 0 | 252 | 283 | 0 | 44 | 231 |
| `gyre/gyre/src/forum/src/include/forum.inc` | `gyre` | absent | - | 223 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 74 | 0 | 149 |
| `gyre/gyre/src/forum/src/lib/cinter_m.fypp` | `gyre` | absent | - | 246 | 6 | 0 | 0 | 6 | 0 / 0 | 0 | 0 | 167 | 0 | 79 |
| `gyre/gyre/src/forum/src/lib/order_m.fypp` | `gyre` | partial | partial | 554 | 6 | 0 | 5 | 0 | 0 / 0 | 0 | 418 | 0 | 42 | 94 |
| `gyre/gyre/src/grid/grid_m.fypp` | `gyre` | partial | partial | 466 | 13 | 8 | 5 | 0 | 0 / 0 | 140 | 218 | 0 | 0 | 108 |
| `gyre/gyre/src/grid/grid_refine_m.fypp` | `gyre` | partial | partial | 701 | 7 | 0 | 5 | 0 | 0 / 0 | 0 | 476 | 0 | 145 | 80 |
| `gyre/gyre/src/grid/grid_scaffold_m.fypp` | `gyre` | partial | partial | 207 | 2 | 0 | 1 | 0 | 0 / 0 | 0 | 29 | 0 | 120 | 58 |
| `gyre/gyre/src/grid/grid_util_m.fypp` | `gyre` | partial | partial | 227 | 3 | 0 | 3 | 0 | 0 / 0 | 0 | 170 | 0 | 0 | 57 |
| `gyre/gyre/src/interp/cubic_interp_m.fypp` | `gyre` | partial | partial | 369 | 10 | 0 | 5 | 0 | 0 / 0 | 0 | 165 | 0 | 89 | 115 |
| `gyre/gyre/src/interp/deriv_m.fypp` | `gyre` | partial | partial | 272 | 4 | 0 | 2 | 0 | 0 / 0 | 0 | 88 | 0 | 115 | 69 |
| `gyre/gyre/src/lib/gyre_mesa_m.fypp` | `gyre` | partial | partial | 484 | 9 | 0 | 5 | 1 | 0 / 0 | 0 | 287 | 18 | 78 | 101 |
| `gyre/gyre/src/math/crmath/math_m.fypp` | `gyre` | partial | partial | 153 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 29 | 0 | 0 | 124 |
| `gyre/gyre/src/math/integ_m.fypp` | `gyre` | partial | partial | 124 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 57 | 0 | 0 | 67 |
| `gyre/gyre/src/math/root_m.fypp` | `gyre` | partial | partial | 1,030 | 9 | 0 | 2 | 0 | 0 / 0 | 0 | 383 | 0 | 539 | 108 |
| `gyre/gyre/src/matrix/block_sysmtx_m.fypp` | `gyre` | partial | partial | 744 | 13 | 3 | 6 | 0 | 0 / 0 | 75 | 376 | 0 | 166 | 127 |
| `gyre/gyre/src/matrix/linalg_m.fypp` | `gyre` | partial | partial | 872 | 19 | 0 | 6 | 0 | 0 / 0 | 0 | 361 | 0 | 344 | 167 |
| `gyre/gyre/src/matrix/sysmtx_factory_m.fypp` | `gyre` | partial | partial | 87 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 25 | 0 | 0 | 62 |
| `gyre/gyre/src/mode/mode_m.fypp` | `gyre` | partial | partial | 356 | 4 | 0 | 3 | 0 | 0 / 0 | 0 | 241 | 0 | 28 | 87 |
| `gyre/gyre/src/mode/wave_m.fypp` | `gyre` | partial | partial | 2,522 | 62 | 3 | 14 | 0 | 0 / 0 | 53 | 650 | 0 | 1,465 | 354 |
| `gyre/gyre/src/model/evol_model_m.fypp` | `gyre` | partial | partial | 790 | 17 | 0 | 10 | 0 | 0 / 0 | 0 | 494 | 0 | 157 | 139 |
| `gyre/gyre/src/model/gsm_file_m.fypp` | `gyre` | absent | - | 456 | 7 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 13 | 388 | 55 |
| `gyre/gyre/src/model/mesa_file_m.fypp` | `gyre` | partial | partial | 513 | 6 | 0 | 2 | 0 | 0 / 0 | 0 | 213 | 0 | 238 | 62 |
| `gyre/gyre/src/model/model_util_m.fypp` | `gyre` | partial | partial | 311 | 6 | 0 | 2 | 0 | 0 / 0 | 0 | 100 | 0 | 143 | 68 |
| `gyre/gyre/src/nad/nad_bound_m.fypp` | `gyre` | partial | partial | 893 | 12 | 0 | 8 | 0 | 0 / 0 | 0 | 458 | 0 | 292 | 143 |
| `gyre/gyre/src/nad/nad_bvp_m.fypp` | `gyre` | partial | partial | 231 | 4 | 0 | 3 | 0 | 0 / 0 | 0 | 104 | 0 | 36 | 91 |
| `gyre/gyre/src/nad/nad_diff_m.fypp` | `gyre` | partial | partial | 200 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 119 | 0 | 0 | 81 |
| `gyre/gyre/src/nad/nad_eqns_m.fypp` | `gyre` | partial | partial | 413 | 4 | 0 | 4 | 0 | 0 / 0 | 0 | 288 | 0 | 0 | 125 |
| `gyre/gyre/src/nad/nad_match_m.fypp` | `gyre` | partial | partial | 275 | 3 | 0 | 3 | 0 | 0 / 0 | 0 | 188 | 0 | 0 | 87 |
| `gyre/gyre/src/nad/nad_trans_m.fypp` | `gyre` | partial | partial | 1,135 | 16 | 0 | 2 | 0 | 0 / 0 | 0 | 78 | 0 | 909 | 148 |
| `gyre/gyre/src/output/hdf_writer_m.fypp` | `gyre` | absent | - | 148 | 4 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 13 | 54 | 81 |
| `gyre/gyre/src/par/grid_par_m.fypp` | `gyre` | partial | partial | 165 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 101 | 0 | 0 | 64 |
| `gyre/gyre/src/par/mode_par_m.fypp` | `gyre` | partial | partial | 117 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 65 | 0 | 0 | 52 |
| `gyre/gyre/src/par/model_par_m.fypp` | `gyre` | partial | partial | 192 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 118 | 0 | 0 | 74 |
| `gyre/gyre/src/par/num_par_m.fypp` | `gyre` | partial | partial | 146 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 86 | 0 | 0 | 60 |
| `gyre/gyre/src/par/osc_par_m.fypp` | `gyre` | partial | partial | 223 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 143 | 0 | 0 | 80 |
| `gyre/gyre/src/par/rot_par_m.fypp` | `gyre` | partial | partial | 128 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 72 | 0 | 0 | 56 |
| `gyre/gyre/src/par/scan_par_m.fypp` | `gyre` | partial | partial | 151 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 90 | 0 | 0 | 61 |
| `gyre/gyre/src/rad/rad_bound_m.fypp` | `gyre` | partial | partial | 569 | 10 | 0 | 8 | 0 | 0 / 0 | 0 | 350 | 0 | 91 | 128 |
| `gyre/gyre/src/rad/rad_bvp_m.fypp` | `gyre` | partial | partial | 341 | 4 | 0 | 3 | 0 | 0 / 0 | 0 | 209 | 0 | 38 | 94 |
| `gyre/gyre/src/rad/rad_diff_m.fypp` | `gyre` | partial | partial | 133 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 60 | 0 | 0 | 73 |
| `gyre/gyre/src/rad/rad_eqns_m.fypp` | `gyre` | partial | partial | 225 | 4 | 0 | 4 | 0 | 0 / 0 | 0 | 131 | 0 | 0 | 94 |
| `gyre/gyre/src/rad/rad_match_m.fypp` | `gyre` | partial | partial | 189 | 3 | 0 | 3 | 0 | 0 / 0 | 0 | 107 | 0 | 0 | 82 |
| `gyre/gyre/src/rad/rad_trans_m.fypp` | `gyre` | partial | partial | 614 | 14 | 3 | 8 | 0 | 0 / 0 | 100 | 293 | 0 | 85 | 136 |
| `gyre/gyre/src/rot/null_rot_m.fypp` | `gyre` | partial | partial | 123 | 3 | 2 | 1 | 0 | 0 / 0 | 32 | 14 | 0 | 0 | 77 |
| `gyre/gyre/src/rot/rot_factory_m.fypp` | `gyre` | partial | partial | 85 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 22 | 0 | 0 | 63 |
| `gyre/gyre/src/search/bracket_search_m.fypp` | `gyre` | partial | partial | 320 | 4 | 0 | 3 | 0 | 0 / 0 | 0 | 227 | 0 | 30 | 63 |
| `gyre/gyre/src/search/discrim_m.fypp` | `gyre` | partial | partial | 77 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 18 | 0 | 0 | 59 |
| `gyre/gyre/src/search/prox_search_m.fypp` | `gyre` | partial | partial | 352 | 4 | 0 | 3 | 0 | 0 / 0 | 0 | 255 | 0 | 31 | 66 |
| `gyre/gyre/src/search/scan_m.fypp` | `gyre` | partial | partial | 336 | 4 | 0 | 3 | 0 | 0 / 0 | 0 | 212 | 0 | 62 | 62 |
| `gyre/public/gyre_mesa_m_stub.f90` | `gyre` | absent | - | 171 | 12 | 0 | 0 | 12 | 0 / 0 | 0 | 0 | 103 | 0 | 68 |
| `interp_1d/private/interp_1d_misc.f90` | `interp_1d` | partial | partial | 712 | 18 | 1 | 7 | 0 | 0 / 0 | 68 | 233 | 0 | 352 | 59 |
| `interp_1d/private/interp_1d_mp.f90` | `interp_1d` | partial | partial | 388 | 2 | 0 | 1 | 0 | 0 / 0 | 0 | 181 | 0 | 172 | 35 |
| `interp_1d/private/interp_1d_pm.f90` | `interp_1d` | partial | partial | 458 | 5 | 0 | 4 | 0 | 0 / 0 | 0 | 317 | 0 | 93 | 48 |
| `interp_1d/private/interp_1d_pm_autodiff.f90` | `interp_1d` | partial | partial | 468 | 5 | 0 | 4 | 0 | 0 / 0 | 0 | 323 | 0 | 96 | 49 |
| `interp_1d/public/interp_1d_def.f90` | `interp_1d` | partial | - | 34 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 34 |
| `interp_1d/public/interp_1d_lib.f90` | `interp_1d` | partial | partial | 894 | 41 | 1 | 19 | 0 | 0 / 0 | 14 | 391 | 0 | 352 | 137 |
| `interp_2d/private/akima760_db.f` | `interp_2d` | partial | partial | 1,217 | 5 | 2 | 2 | 0 | 0 / 0 | 733 | 341 | 0 | 135 | 8 |
| `interp_2d/private/bicub_db.f` | `interp_2d` | partial | partial | 3,487 | 17 | 5 | 4 | 0 | 1 / 0 | 705 | 1,018 | 0 | 1,640 | 124 |
| `interp_2d/private/bipm_db.f90` | `interp_2d` | ported_unchecked | partial | 120 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 90 | 0 | 0 | 30 |
| `interp_2d/private/renka790_db.f` | `interp_2d` | partial | partial | 1,854 | 9 | 6 | 3 | 0 | 0 / 0 | 850 | 1,002 | 0 | 0 | 2 |
| `interp_2d/public/interp_2d_lib_db.f90` | `interp_2d` | partial | partial | 226 | 10 | 3 | 7 | 0 | 1 / 0 | 43 | 73 | 0 | 0 | 110 |
| `ionization/private/ion_tables_eval.f90` | `ionization` | partial | partial | 576 | 8 | 0 | 8 | 0 | 0 / 0 | 0 | 530 | 0 | 0 | 46 |
| `ionization/private/ion_tables_load.f90` | `ionization` | partial | partial | 556 | 14 | 0 | 14 | 0 | 0 / 0 | 0 | 510 | 0 | 0 | 46 |
| `ionization/private/mod_ionization.f90` | `ionization` | partial | partial | 237 | 8 | 1 | 6 | 1 | 0 / 0 | 10 | 174 | 7 | 0 | 46 |
| `ionization/public/ionization_def.f90` | `ionization` | partial | - | 172 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 51 | 0 | 121 |
| `ionization/public/ionization_lib.f90` | `ionization` | partial | partial | 92 | 5 | 0 | 3 | 1 | 0 / 0 | 0 | 37 | 9 | 4 | 42 |
| `kap/private/condint.f90` | `kap` | partial | partial | 449 | 5 | 1 | 4 | 0 | 0 / 0 | 45 | 355 | 0 | 0 | 49 |
| `kap/private/cubic_interpolator.f90` | `kap` | partial | partial | 185 | 5 | 1 | 4 | 0 | 0 / 0 | 5 | 125 | 0 | 0 | 55 |
| `kap/private/kap_aesopus.f90` | `kap` | partial | partial | 608 | 9 | 5 | 3 | 1 | 0 / 0 | 458 | 90 | 4 | 0 | 56 |
| `kap/private/kap_ctrls_io.f90` | `kap` | partial | partial | 527 | 8 | 0 | 2 | 0 | 0 / 0 | 0 | 169 | 0 | 205 | 153 |
| `kap/private/kap_eval.f90` | `kap` | partial | partial | 874 | 6 | 2 | 4 | 0 | 2 / 0 | 232 | 594 | 0 | 0 | 48 |
| `kap/private/kap_eval_co.f90` | `kap` | partial | partial | 1,241 | 17 | 14 | 3 | 0 | 0 / 0 | 847 | 342 | 0 | 0 | 52 |
| `kap/private/kap_eval_fixed.f90` | `kap` | partial | partial | 762 | 9 | 8 | 1 | 0 | 0 / 0 | 579 | 133 | 0 | 0 | 50 |
| `kap/private/kap_eval_support.f90` | `kap` | partial | partial | 311 | 4 | 1 | 3 | 0 | 0 / 0 | 138 | 132 | 0 | 0 | 41 |
| `kap/private/kapcn.f90` | `kap` | partial | partial | 441 | 10 | 1 | 8 | 1 | 0 / 0 | 17 | 349 | 4 | 0 | 71 |
| `kap/private/load_co_kap.f90` | `kap` | partial | partial | 913 | 15 | 1 | 13 | 0 | 0 / 0 | 4 | 797 | 0 | 53 | 59 |
| `kap/private/load_kap.f90` | `kap` | partial | partial | 765 | 12 | 0 | 11 | 0 | 0 / 0 | 0 | 674 | 0 | 36 | 55 |
| `kap/private/op_common.f` | `kap` | partial | partial | 312 | 9 | 3 | 6 | 0 | 0 / 0 | 39 | 250 | 0 | 0 | 23 |
| `kap/private/op_ev.f90` | `kap` | partial | partial | 229 | 5 | 1 | 4 | 0 | 0 / 0 | 27 | 157 | 0 | 0 | 45 |
| `kap/private/op_eval.f90` | `kap` | partial | partial | 534 | 3 | 0 | 2 | 0 | 0 / 0 | 0 | 311 | 0 | 125 | 98 |
| `kap/private/op_eval_mombarg.f90` | `kap` | partial | partial | 1,171 | 7 | 0 | 4 | 0 | 0 / 0 | 0 | 527 | 0 | 580 | 64 |
| `kap/private/op_load.f` | `kap` | partial | partial | 766 | 10 | 5 | 5 | 0 | 0 / 0 | 159 | 559 | 0 | 0 | 48 |
| `kap/private/op_load_master.f90` | `kap` | partial | partial | 80 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 46 | 0 | 0 | 34 |
| `kap/private/op_radacc.f90` | `kap` | partial | partial | 310 | 5 | 3 | 2 | 0 | 0 / 0 | 97 | 168 | 0 | 0 | 45 |
| `kap/public/kap_def.f90` | `kap` | partial | partial | 834 | 11 | 1 | 0 | 9 | 1 / 0 | 22 | 0 | 148 | 150 | 514 |
| `kap/public/kap_lib.f90` | `kap` | partial | partial | 868 | 26 | 4 | 9 | 4 | 1 / 0 | 127 | 380 | 27 | 163 | 171 |
| `math/private/math_io.f90` | `math` | partial | ported_unchecked | 107 | 3 | 3 | 0 | 0 | 0 / 0 | 68 | 0 | 0 | 0 | 39 |
| `math/private/math_pown.f90` | `math` | partial | ported_unchecked | 143 | 8 | 8 | 0 | 0 | 0 / 0 | 64 | 0 | 0 | 0 | 79 |
| `math/public/math_def.f90` | `math` | partial | - | 49 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 49 |
| `math/public/math_lib_crmath.f90` | `math` | partial | partial | 261 | 7 | 6 | 1 | 0 | 2 / 0 | 112 | 25 | 0 | 0 | 124 |
| `math/public/math_lib_intrinsic.f90` | `math` | partial | - | 324 | 16 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 164 | 160 |
| `math/public/precompute_zs.inc` | `math` | partial | ported_unchecked | 52 | 1 | 1 | 0 | 0 | 0 / 0 | 52 | 0 | 0 | 0 | 0 |
| `mtx/private/DGBSVX_wrapper.f90` | `mtx` | partial | partial | 294 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 256 | 0 | 0 | 38 |
| `mtx/private/bcyclic.f90` | `mtx` | partial | partial | 603 | 9 | 0 | 5 | 4 | 0 / 0 | 0 | 503 | 36 | 0 | 64 |
| `mtx/private/mtx_support.f90` | `mtx` | partial | partial | 1,099 | 32 | 11 | 17 | 0 | 2 / 0 | 335 | 422 | 0 | 241 | 101 |
| `mtx/private/my_lapack95.f90` | `mtx` | partial | partial | 1,414 | 24 | 0 | 10 | 2 | 0 / 0 | 0 | 301 | 99 | 938 | 76 |
| `mtx/private/pre_conditioners.f90` | `mtx` | partial | partial | 136 | 3 | 0 | 3 | 0 | 0 / 0 | 0 | 89 | 0 | 0 | 47 |
| `mtx/public/mtx_debug_decsol.dek` | `mtx` | absent | - | 68 | 4 | 0 | 0 | 4 | 0 / 0 | 0 | 0 | 60 | 0 | 8 |
| `mtx/public/mtx_def.f90` | `mtx` | partial | - | 39 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 39 |
| `mtx/public/mtx_formats.dek` | `mtx` | partial | partial | 429 | 24 | 6 | 17 | 0 | 0 / 0 | 54 | 312 | 0 | 12 | 51 |
| `mtx/public/mtx_jac.dek` | `mtx` | absent | - | 137 | 3 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 89 | 44 | 4 |
| `mtx/public/mtx_lapack95.dek` | `mtx` | partial | partial | 16 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 15 | 0 | 0 | 1 |
| `mtx/public/mtx_lib.f90` | `mtx` | partial | partial | 340 | 15 | 2 | 12 | 0 | 2 / 0 | 32 | 166 | 0 | 9 | 133 |
| `mtx/public/mtx_null_decsol.dek` | `mtx` | absent | - | 63 | 5 | 0 | 0 | 5 | 0 / 0 | 0 | 0 | 53 | 0 | 10 |
| `mtx/public/mtx_rcond.dek` | `mtx` | partial | partial | 62 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 57 | 0 | 0 | 5 |
| `mtx/public/mtx_solve_routines.inc` | `mtx` | partial | partial | 694 | 21 | 0 | 11 | 0 | 0 / 0 | 0 | 304 | 0 | 346 | 44 |
| `net/private/net_approx21.f90` | `net` | partial | partial | 3,374 | 31 | 3 | 23 | 2 | 0 / 0 | 51 | 2,854 | 173 | 30 | 266 |
| `net/private/net_burn.f90` | `net` | partial | partial | 475 | 5 | 0 | 4 | 1 | 0 / 0 | 0 | 399 | 31 | 0 | 45 |
| `net/private/net_burn_const_density.f90` | `net` | partial | partial | 502 | 5 | 0 | 4 | 1 | 0 / 0 | 0 | 427 | 30 | 0 | 45 |
| `net/private/net_burn_const_p.f90` | `net` | partial | partial | 583 | 6 | 0 | 4 | 2 | 0 / 0 | 0 | 502 | 45 | 0 | 36 |
| `net/private/net_burn_support.f90` | `net` | partial | partial | 641 | 4 | 0 | 4 | 0 | 0 / 0 | 0 | 596 | 0 | 0 | 45 |
| `net/private/net_derivs.f90` | `net` | partial | partial | 1,833 | 13 | 0 | 12 | 1 | 0 / 0 | 0 | 1,776 | 13 | 0 | 44 |
| `net/private/net_derivs_support.f90` | `net` | partial | partial | 454 | 7 | 0 | 5 | 1 | 0 / 0 | 0 | 366 | 7 | 12 | 69 |
| `net/private/net_eval.f90` | `net` | partial | partial | 852 | 13 | 0 | 12 | 1 | 0 / 0 | 0 | 778 | 22 | 0 | 52 |
| `net/private/net_initialize.f90` | `net` | partial | partial | 2,300 | 41 | 0 | 32 | 3 | 0 / 0 | 0 | 1,979 | 144 | 83 | 94 |
| `net/private/net_screen.f90` | `net` | partial | partial | 566 | 10 | 0 | 10 | 0 | 0 / 0 | 0 | 525 | 0 | 0 | 41 |
| `net/public/net_def.f90` | `net` | absent | - | 625 | 11 | 0 | 0 | 8 | 0 / 0 | 0 | 0 | 233 | 43 | 349 |
| `net/public/net_lib.f90` | `net` | partial | partial | 1,210 | 45 | 0 | 11 | 12 | 0 / 0 | 0 | 573 | 185 | 305 | 147 |
| `neu/private/mod_neu.f90` | `neu` | ported_unchecked | ported_unchecked | 1,715 | 12 | 12 | 0 | 0 | 1 / 0 | 1,628 | 0 | 0 | 0 | 87 |
| `neu/public/neu_def.f90` | `neu` | ported_unchecked | - | 46 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 46 |
| `neu/public/neu_lib.f90` | `neu` | ported_unchecked | kernel_reference_vectors | 71 | 1 | 1 | 0 | 0 | 1 / 0 | 34 | 0 | 0 | 0 | 37 |
| `num/private/mod_bobyqa.f` | `num` | partial | - | 2,243 | 7 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 2,224 | 19 |
| `num/private/mod_brent.f90` | `num` | partial | partial | 707 | 3 | 1 | 2 | 0 | 1 / 0 | 193 | 495 | 0 | 0 | 19 |
| `num/private/mod_dop853.f` | `num` | partial | partial | 836 | 4 | 0 | 3 | 0 | 0 / 0 | 0 | 760 | 0 | 42 | 34 |
| `num/private/mod_dopri5.f` | `num` | partial | partial | 645 | 5 | 0 | 4 | 0 | 0 / 0 | 0 | 551 | 0 | 55 | 39 |
| `num/private/mod_integrate.f90` | `num` | partial | partial | 114 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 80 | 0 | 0 | 34 |
| `num/private/mod_newton.f90` | `num` | partial | - | 1,536 | 24 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 1,500 | 36 |
| `num/private/mod_newuoa.f` | `num` | partial | ported_unchecked | 1,583 | 6 | 6 | 0 | 0 | 2 / 0 | 1,568 | 0 | 0 | 0 | 15 |
| `num/private/mod_qsort.f90` | `num` | partial | partial | 160 | 15 | 0 | 1 | 0 | 0 / 0 | 0 | 14 | 0 | 124 | 22 |
| `num/private/mod_random.f90` | `num` | partial | partial | 376 | 4 | 1 | 2 | 0 | 0 / 0 | 100 | 169 | 0 | 72 | 35 |
| `num/private/mod_root.f90` | `num` | partial | partial | 277 | 4 | 2 | 1 | 0 | 1 / 0 | 137 | 89 | 0 | 18 | 33 |
| `num/private/mod_rosenbrock.f` | `num` | partial | partial | 1,862 | 20 | 0 | 16 | 2 | 0 / 0 | 0 | 1,671 | 32 | 43 | 116 |
| `num/private/mod_simplex.f90` | `num` | partial | partial | 386 | 9 | 4 | 5 | 0 | 0 / 0 | 60 | 295 | 0 | 0 | 31 |
| `num/public/accurate_sum.f90` | `num` | partial | partial | 285 | 21 | 15 | 0 | 1 | 0 / 0 | 137 | 0 | 6 | 40 | 102 |
| `num/public/num_binary_search.dek` | `num` | partial | partial | 259 | 3 | 1 | 0 | 0 | 1 / 0 | 78 | 0 | 0 | 156 | 25 |
| `num/public/num_bobyqa.dek` | `num` | partial | - | 106 | 1 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 13 | 93 |
| `num/public/num_brent.dek` | `num` | partial | partial | 225 | 3 | 1 | 2 | 0 | 1 / 0 | 13 | 30 | 0 | 0 | 182 |
| `num/public/num_def.f90` | `num` | partial | - | 220 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 220 |
| `num/public/num_dfridr.dek` | `num` | partial | partial | 55 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 55 | 0 | 0 | 0 |
| `num/public/num_dop853.dek` | `num` | partial | partial | 183 | 2 | 0 | 1 | 1 | 0 / 0 | 0 | 125 | 8 | 0 | 50 |
| `num/public/num_dopri5.dek` | `num` | partial | partial | 183 | 2 | 0 | 1 | 1 | 0 / 0 | 0 | 125 | 8 | 0 | 50 |
| `num/public/num_isolve.dek` | `num` | partial | partial | 357 | 3 | 0 | 1 | 0 | 0 / 0 | 0 | 296 | 0 | 55 | 6 |
| `num/public/num_lib.f90` | `num` | partial | partial | 626 | 21 | 3 | 7 | 8 | 2 / 0 | 45 | 95 | 97 | 19 | 370 |
| `num/public/num_newton.dek` | `num` | partial | - | 322 | 14 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 283 | 39 |
| `num/public/num_newuoa.dek` | `num` | partial | kernel_reference_vectors | 64 | 1 | 1 | 0 | 0 | 1 / 0 | 13 | 0 | 0 | 0 | 51 |
| `num/public/num_rk2.dek` | `num` | partial | partial | 41 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 38 | 0 | 0 | 3 |
| `num/public/num_rk4.dek` | `num` | partial | partial | 53 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 50 | 0 | 0 | 3 |
| `num/public/num_rodas3.dek` | `num` | partial | partial | 347 | 2 | 0 | 1 | 1 | 0 / 0 | 0 | 268 | 25 | 0 | 54 |
| `num/public/num_rodas4.dek` | `num` | partial | partial | 344 | 2 | 0 | 1 | 1 | 0 / 0 | 0 | 268 | 25 | 0 | 51 |
| `num/public/num_rodasp.dek` | `num` | partial | partial | 347 | 2 | 0 | 1 | 1 | 0 / 0 | 0 | 268 | 25 | 0 | 54 |
| `num/public/num_ros2.dek` | `num` | partial | partial | 341 | 2 | 0 | 1 | 1 | 0 / 0 | 0 | 267 | 25 | 0 | 49 |
| `num/public/num_ros3p.dek` | `num` | partial | partial | 347 | 2 | 0 | 1 | 1 | 0 / 0 | 0 | 267 | 25 | 0 | 55 |
| `num/public/num_ros3pl.dek` | `num` | partial | partial | 347 | 2 | 0 | 1 | 1 | 0 / 0 | 0 | 267 | 25 | 0 | 55 |
| `num/public/num_rose2.dek` | `num` | partial | partial | 344 | 2 | 0 | 1 | 1 | 0 / 0 | 0 | 267 | 25 | 0 | 52 |
| `num/public/num_safe_root.dek` | `num` | partial | partial | 144 | 6 | 3 | 1 | 0 | 2 / 0 | 71 | 16 | 0 | 42 | 15 |
| `num/public/num_safe_root_x.dek` | `num` | partial | partial | 76 | 3 | 2 | 1 | 0 | 1 / 0 | 49 | 16 | 0 | 0 | 11 |
| `num/public/num_simplex.dek` | `num` | partial | partial | 146 | 3 | 1 | 2 | 0 | 1 / 0 | 36 | 78 | 0 | 0 | 32 |
| `num/public/num_solvers_options.dek` | `num` | partial | partial | 51 | 2 | 0 | 1 | 0 | 0 / 0 | 0 | 24 | 0 | 25 | 2 |
| `rates/private/coulomb.f90` | `rates` | partial | kernel_reference_vectors | 71 | 1 | 1 | 0 | 0 | 1 / 0 | 37 | 0 | 0 | 0 | 34 |
| `rates/private/eval_coulomb.f90` | `rates` | partial | kernel_reference_vectors | 350 | 9 | 9 | 0 | 0 | 9 / 0 | 293 | 0 | 0 | 0 | 57 |
| `rates/private/eval_ecapture.f90` | `rates` | partial | kernel_reference_vectors | 334 | 1 | 1 | 0 | 0 | 1 / 0 | 301 | 0 | 0 | 0 | 33 |
| `rates/private/eval_psi.f90` | `rates` | partial | kernel_reference_vectors | 163 | 3 | 3 | 0 | 0 | 3 / 0 | 127 | 0 | 0 | 0 | 36 |
| `rates/private/eval_weak.f90` | `rates` | partial | partial | 346 | 3 | 1 | 1 | 1 | 1 / 0 | 191 | 92 | 28 | 0 | 35 |
| `rates/private/load_ecapture.f90` | `rates` | partial | kernel_reference_vectors | 353 | 5 | 3 | 0 | 2 | 3 / 0 | 301 | 0 | 14 | 0 | 38 |
| `rates/private/load_weak.f90` | `rates` | partial | partial | 710 | 16 | 0 | 5 | 6 | 0 / 0 | 0 | 458 | 100 | 110 | 42 |
| `rates/private/pycno.f90` | `rates` | partial | kernel_reference_vectors | 308 | 1 | 1 | 0 | 0 | 1 / 0 | 276 | 0 | 0 | 0 | 32 |
| `rates/private/ratelib.f90` | `rates` | partial | partial | 4,619 | 220 | 83 | 26 | 1 | 82 / 0 | 1,404 | 538 | 22 | 1,811 | 844 |
| `rates/private/rates_initialize.f90` | `rates` | partial | partial | 1,422 | 44 | 0 | 12 | 9 | 0 / 0 | 0 | 544 | 256 | 554 | 68 |
| `rates/private/rates_names.f90` | `rates` | partial | partial | 368 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 335 | 0 | 0 | 33 |
| `rates/private/rates_support.f90` | `rates` | partial | partial | 706 | 10 | 0 | 4 | 1 | 0 / 0 | 0 | 316 | 48 | 288 | 54 |
| `rates/private/raw_rates.f90` | `rates` | partial | partial | 1,140 | 16 | 12 | 2 | 2 | 12 / 0 | 342 | 724 | 16 | 0 | 58 |
| `rates/private/reaclib_eval.f90` | `rates` | partial | kernel_reference_vectors | 292 | 6 | 6 | 0 | 0 | 6 / 0 | 245 | 0 | 0 | 0 | 47 |
| `rates/private/reaclib_input.f90` | `rates` | partial | partial | 670 | 8 | 0 | 1 | 1 | 0 / 0 | 0 | 29 | 9 | 590 | 42 |
| `rates/private/reaclib_support.f90` | `rates` | partial | partial | 766 | 19 | 0 | 3 | 0 | 0 / 0 | 0 | 197 | 0 | 527 | 42 |
| `rates/private/screen.f90` | `rates` | partial | kernel_reference_vectors | 108 | 1 | 1 | 0 | 0 | 1 / 0 | 76 | 0 | 0 | 0 | 32 |
| `rates/private/screen5.f90` | `rates` | partial | kernel_reference_vectors | 396 | 2 | 2 | 0 | 0 | 2 / 0 | 364 | 0 | 0 | 0 | 32 |
| `rates/private/screen_chugunov.f90` | `rates` | partial | kernel_reference_vectors | 309 | 1 | 1 | 0 | 0 | 1 / 0 | 239 | 0 | 0 | 0 | 70 |
| `rates/private/suzuki_tables.f90` | `rates` | partial | partial | 553 | 10 | 4 | 1 | 4 | 4 / 0 | 255 | 79 | 39 | 87 | 93 |
| `rates/private/weak_support.f90` | `rates` | partial | partial | 85 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 57 | 0 | 0 | 28 |
| `rates/private/weaklib_tables.f90` | `rates` | partial | partial | 514 | 12 | 3 | 1 | 3 | 3 / 0 | 109 | 89 | 29 | 229 | 58 |
| `rates/public/rates_def.f90` | `rates` | partial | partial | 1,295 | 24 | 4 | 0 | 13 | 4 / 0 | 53 | 0 | 157 | 167 | 918 |
| `rates/public/rates_lib.f90` | `rates` | partial | partial | 974 | 55 | 19 | 13 | 2 | 19 / 0 | 334 | 170 | 24 | 300 | 146 |
| `star/job/multi_stars_extras.inc` | `star` | partial | partial | 173 | 3 | 0 | 3 | 0 | 0 / 0 | 0 | 171 | 0 | 0 | 2 |
| `star/job/other_extras.f90` | `star` | partial | partial | 207 | 10 | 0 | 9 | 1 | 0 / 0 | 0 | 120 | 24 | 0 | 63 |
| `star/job/run_star.f90` | `star` | partial | partial | 48 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 22 | 0 | 0 | 26 |
| `star/job/run_star_support.f90` | `star` | partial | partial | 3,705 | 49 | 0 | 25 | 14 | 0 / 0 | 0 | 2,721 | 299 | 540 | 145 |
| `star/other/other_alpha_mlt.f90` | `star` | partial | partial | 41 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 10 | 0 | 0 | 31 |
| `star/other/other_cgrav.f90` | `star` | partial | partial | 45 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 11 | 0 | 0 | 34 |
| `star/other/other_pgstar_plots.f90` | `star` | absent | - | 41 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 6 | 0 | 35 |
| `star/other/other_set_pgstar_controls.f90` | `star` | absent | - | 41 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 9 | 0 | 32 |
| `star/other/pgstar_decorator.f90` | `plotting` | absent | - | 83 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 10 | 0 | 73 |
| `star/other/sample_pgstar_plot.f90` | `star` | absent | - | 423 | 6 | 0 | 0 | 6 | 0 / 0 | 0 | 0 | 329 | 0 | 94 |
| `star/private/adjust_mass.f90` | `star` | partial | partial | 1,624 | 18 | 0 | 13 | 3 | 0 / 0 | 0 | 1,461 | 22 | 72 | 69 |
| `star/private/adjust_mesh.f90` | `star` | partial | partial | 700 | 14 | 0 | 3 | 11 | 0 / 0 | 0 | 574 | 89 | 0 | 37 |
| `star/private/adjust_mesh_split_merge.f90` | `star` | partial | partial | 1,461 | 22 | 4 | 14 | 1 | 0 / 0 | 55 | 1,274 | 15 | 43 | 74 |
| `star/private/adjust_mesh_support.f90` | `star` | partial | partial | 457 | 12 | 2 | 9 | 0 | 0 / 0 | 30 | 367 | 0 | 11 | 49 |
| `star/private/adjust_net.f90` | `star` | partial | partial | 249 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 217 | 0 | 0 | 32 |
| `star/private/adjust_xyz.f90` | `star` | partial | partial | 1,468 | 31 | 0 | 19 | 4 | 0 / 0 | 0 | 1,122 | 18 | 233 | 95 |
| `star/private/alloc.f90` | `star` | partial | partial | 3,218 | 77 | 0 | 4 | 73 | 0 / 0 | 0 | 1,131 | 1,900 | 0 | 187 |
| `star/private/atm_support.f90` | `star` | partial | partial | 1,289 | 19 | 0 | 17 | 0 | 0 / 0 | 0 | 1,082 | 0 | 145 | 62 |
| `star/private/auto_diff_support.f90` | `star` | partial | partial | 1,460 | 118 | 14 | 25 | 0 | 0 / 0 | 133 | 327 | 0 | 826 | 174 |
| `star/private/brunt.f90` | `star` | partial | partial | 335 | 5 | 0 | 5 | 0 | 0 / 0 | 0 | 290 | 0 | 0 | 45 |
| `star/private/conv_premix.f90` | `star` | partial | partial | 1,561 | 16 | 0 | 14 | 2 | 0 / 0 | 0 | 1,399 | 49 | 0 | 113 |
| `star/private/create_initial_model.f90` | `star` | partial | partial | 501 | 6 | 0 | 5 | 1 | 0 / 0 | 0 | 405 | 13 | 0 | 83 |
| `star/private/ctrls_io.f90` | `star` | partial | partial | 4,272 | 10 | 0 | 6 | 0 | 0 / 0 | 0 | 1,886 | 0 | 1,812 | 574 |
| `star/private/diffusion.f90` | `star` | kernel_reference_vectors | partial | 2,050 | 30 | 1 | 17 | 9 | 0 / 0 | 33 | 1,602 | 272 | 73 | 70 |
| `star/private/diffusion_procs.f90` | `star` | partial | partial | 1,746 | 17 | 0 | 15 | 0 | 0 / 0 | 0 | 1,430 | 0 | 247 | 69 |
| `star/private/diffusion_support.f90` | `star` | kernel_reference_vectors | partial | 1,800 | 16 | 2 | 14 | 0 | 0 / 0 | 41 | 1,647 | 0 | 0 | 112 |
| `star/private/do_one_utils.f90` | `star` | partial | partial | 1,544 | 16 | 0 | 7 | 9 | 0 / 0 | 0 | 1,025 | 452 | 0 | 67 |
| `star/private/element_diffusion.f90` | `star` | partial | partial | 582 | 6 | 1 | 3 | 2 | 0 / 0 | 10 | 442 | 94 | 0 | 36 |
| `star/private/eos_support.f90` | `star` | partial | partial | 413 | 8 | 0 | 7 | 0 | 0 / 0 | 0 | 298 | 0 | 38 | 77 |
| `star/private/eps_grav.f90` | `star` | ported_unchecked | kernel_reference_vectors | 408 | 6 | 6 | 0 | 0 | 6 / 0 | 361 | 0 | 0 | 0 | 47 |
| `star/private/eps_mdot.f90` | `star` | partial | partial | 706 | 6 | 0 | 6 | 0 | 0 / 0 | 0 | 634 | 0 | 0 | 72 |
| `star/private/evolve.f90` | `star` | partial | partial | 2,403 | 26 | 0 | 16 | 9 | 0 / 0 | 0 | 2,004 | 315 | 12 | 72 |
| `star/private/evolve_support.f90` | `star` | partial | partial | 305 | 5 | 0 | 4 | 1 | 0 / 0 | 0 | 248 | 19 | 0 | 38 |
| `star/private/gravity_darkening.f90` | `star` | partial | partial | 149 | 4 | 0 | 4 | 0 | 0 / 0 | 0 | 73 | 0 | 0 | 76 |
| `star/private/history.f90` | `star` | partial | partial | 3,449 | 43 | 0 | 39 | 2 | 0 / 0 | 0 | 3,227 | 43 | 119 | 60 |
| `star/private/history_specs.f90` | `star` | partial | partial | 783 | 15 | 0 | 9 | 4 | 0 / 0 | 0 | 637 | 34 | 35 | 77 |
| `star/private/hydro_alpha_rti_eqns.f90` | `star` | kernel_reference_vectors | kernel_reference_vectors | 195 | 1 | 1 | 0 | 0 | 1 / 0 | 161 | 0 | 0 | 0 | 34 |
| `star/private/hydro_chem_eqns.f90` | `star` | ported_unchecked | kernel_reference_vectors | 224 | 3 | 2 | 0 | 1 | 2 / 0 | 175 | 0 | 13 | 0 | 36 |
| `star/private/hydro_energy.f90` | `star` | partial | partial | 879 | 17 | 10 | 6 | 1 | 8 / 0 | 312 | 512 | 7 | 0 | 48 |
| `star/private/hydro_eqns.f90` | `star` | partial | partial | 1,164 | 18 | 11 | 2 | 4 | 6 / 0 | 887 | 79 | 94 | 53 | 51 |
| `star/private/hydro_momentum.f90` | `star` | partial | partial | 603 | 15 | 9 | 5 | 1 | 8 / 0 | 295 | 239 | 15 | 0 | 54 |
| `star/private/hydro_riemann.f90` | `star` | partial | partial | 459 | 10 | 6 | 4 | 0 | 6 / 0 | 232 | 164 | 0 | 0 | 63 |
| `star/private/hydro_rotation.f90` | `star` | partial | partial | 922 | 26 | 8 | 16 | 1 | 0 / 0 | 164 | 584 | 18 | 65 | 91 |
| `star/private/hydro_rsp2.f90` | `star` | partial | partial | 1,243 | 34 | 0 | 34 | 0 | 0 / 0 | 0 | 1,135 | 0 | 0 | 108 |
| `star/private/hydro_rsp2_support.f90` | `star` | partial | partial | 445 | 14 | 0 | 14 | 0 | 0 / 0 | 0 | 407 | 0 | 0 | 38 |
| `star/private/hydro_temperature.f90` | `star` | partial | partial | 464 | 6 | 4 | 1 | 1 | 4 / 0 | 277 | 113 | 21 | 0 | 53 |
| `star/private/hydro_vars.f90` | `star` | partial | partial | 1,163 | 19 | 0 | 14 | 5 | 0 / 0 | 0 | 1,034 | 55 | 0 | 74 |
| `star/private/init.f90` | `star` | stub | partial | 1,232 | 27 | 0 | 11 | 14 | 0 / 0 | 0 | 909 | 209 | 12 | 102 |
| `star/private/init_model.f90` | `star` | partial | partial | 468 | 7 | 0 | 4 | 2 | 0 / 0 | 0 | 392 | 6 | 29 | 41 |
| `star/private/ionization_potentials.f90` | `star` | partial | - | 596 | 1 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 558 | 38 |
| `star/private/kap_support.f90` | `star` | partial | partial | 526 | 5 | 0 | 5 | 0 | 0 / 0 | 0 | 480 | 0 | 0 | 46 |
| `star/private/magnetic_diffusion.f90` | `star` | partial | partial | 137 | 5 | 4 | 1 | 0 | 0 / 0 | 31 | 31 | 0 | 0 | 75 |
| `star/private/mass_utils.f90` | `star` | partial | ported_unchecked | 594 | 9 | 9 | 0 | 0 | 0 / 0 | 441 | 0 | 0 | 0 | 153 |
| `star/private/mesh_adjust.f90` | `star` | partial | partial | 2,889 | 39 | 0 | 29 | 9 | 0 / 0 | 0 | 2,618 | 108 | 53 | 110 |
| `star/private/mesh_functions.f90` | `star` | partial | partial | 327 | 6 | 0 | 6 | 0 | 0 / 0 | 0 | 283 | 0 | 0 | 44 |
| `star/private/mesh_plan.f90` | `star` | partial | partial | 1,301 | 14 | 3 | 7 | 2 | 0 / 0 | 163 | 934 | 26 | 132 | 46 |
| `star/private/micro.f90` | `star` | partial | partial | 766 | 12 | 0 | 9 | 3 | 0 / 0 | 0 | 617 | 93 | 0 | 56 |
| `star/private/mix_info.f90` | `star` | partial | partial | 2,438 | 37 | 1 | 30 | 3 | 0 / 0 | 49 | 2,140 | 84 | 65 | 100 |
| `star/private/mod_typical_charge.f90` | `star` | partial | partial | 111 | 4 | 1 | 3 | 0 | 0 / 0 | 10 | 41 | 0 | 0 | 60 |
| `star/private/net.f90` | `star` | partial | partial | 813 | 10 | 0 | 8 | 1 | 0 / 0 | 0 | 595 | 137 | 22 | 59 |
| `star/private/neu.f90` | `star` | partial | partial | 129 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 93 | 0 | 0 | 36 |
| `star/private/overshoot.f90` | `star` | partial | partial | 329 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 292 | 0 | 0 | 37 |
| `star/private/overshoot_exp.f90` | `star` | partial | partial | 176 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 143 | 0 | 0 | 33 |
| `star/private/overshoot_step.f90` | `star` | partial | partial | 162 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 129 | 0 | 0 | 33 |
| `star/private/overshoot_utils.f90` | `star` | partial | partial | 376 | 4 | 1 | 3 | 0 | 0 / 0 | 27 | 307 | 0 | 0 | 42 |
| `star/private/paquette_coeffs.f90` | `star` | kernel_reference_vectors | partial | 721 | 3 | 0 | 2 | 1 | 0 / 0 | 0 | 632 | 24 | 0 | 65 |
| `star/private/pgstar_abundance.f90` | `plotting` | absent | - | 403 | 9 | 0 | 0 | 9 | 0 / 0 | 0 | 0 | 367 | 0 | 36 |
| `star/private/pgstar_color_magnitude.f90` | `plotting` | absent | - | 924 | 22 | 0 | 0 | 22 | 0 / 0 | 0 | 0 | 856 | 0 | 68 |
| `star/private/pgstar_colors.f90` | `plotting` | absent | - | 206 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 118 | 0 | 88 |
| `star/private/pgstar_ctrls_io.f90` | `plotting` | absent | - | 6,694 | 4 | 0 | 0 | 4 | 0 / 0 | 0 | 0 | 3,625 | 0 | 3,069 |
| `star/private/pgstar_dpg_dnu.f90` | `plotting` | absent | - | 86 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 52 | 0 | 34 |
| `star/private/pgstar_dynamo.f90` | `plotting` | absent | - | 316 | 5 | 0 | 0 | 5 | 0 / 0 | 0 | 0 | 274 | 0 | 42 |
| `star/private/pgstar_full.f90` | `plotting` | absent | - | 1,687 | 19 | 0 | 0 | 19 | 0 / 0 | 0 | 0 | 1,625 | 0 | 62 |
| `star/private/pgstar_grid.f90` | `plotting` | absent | - | 1,018 | 19 | 0 | 0 | 19 | 0 / 0 | 0 | 0 | 954 | 0 | 64 |
| `star/private/pgstar_hist_track.f90` | `plotting` | absent | - | 838 | 21 | 0 | 0 | 21 | 0 / 0 | 0 | 0 | 768 | 0 | 70 |
| `star/private/pgstar_history_panels.f90` | `plotting` | absent | - | 966 | 20 | 0 | 0 | 20 | 0 / 0 | 0 | 0 | 898 | 0 | 68 |
| `star/private/pgstar_hr.f90` | `plotting` | absent | - | 177 | 3 | 0 | 0 | 3 | 0 / 0 | 0 | 0 | 137 | 0 | 40 |
| `star/private/pgstar_kipp.f90` | `plotting` | absent | - | 816 | 20 | 0 | 0 | 20 | 0 / 0 | 0 | 0 | 778 | 0 | 38 |
| `star/private/pgstar_l_r.f90` | `plotting` | absent | - | 89 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 55 | 0 | 34 |
| `star/private/pgstar_l_teff.f90` | `plotting` | absent | - | 89 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 55 | 0 | 34 |
| `star/private/pgstar_l_v.f90` | `plotting` | absent | - | 89 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 55 | 0 | 34 |
| `star/private/pgstar_logg_logt.f90` | `plotting` | absent | - | 90 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 56 | 0 | 34 |
| `star/private/pgstar_logg_teff.f90` | `plotting` | absent | - | 90 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 56 | 0 | 34 |
| `star/private/pgstar_logl_r.f90` | `plotting` | absent | - | 98 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 64 | 0 | 34 |
| `star/private/pgstar_logl_teff.f90` | `plotting` | absent | - | 89 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 55 | 0 | 34 |
| `star/private/pgstar_logl_v.f90` | `plotting` | absent | - | 95 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 61 | 0 | 34 |
| `star/private/pgstar_mixing_ds.f90` | `plotting` | absent | - | 563 | 6 | 0 | 0 | 6 | 0 / 0 | 0 | 0 | 523 | 0 | 40 |
| `star/private/pgstar_mode_prop.f90` | `plotting` | absent | - | 291 | 6 | 0 | 0 | 6 | 0 / 0 | 0 | 0 | 255 | 0 | 36 |
| `star/private/pgstar_network.f90` | `plotting` | absent | - | 284 | 5 | 0 | 0 | 5 | 0 / 0 | 0 | 0 | 243 | 0 | 41 |
| `star/private/pgstar_power.f90` | `plotting` | absent | - | 280 | 6 | 0 | 0 | 6 | 0 / 0 | 0 | 0 | 244 | 0 | 36 |
| `star/private/pgstar_production.f90` | `plotting` | absent | - | 351 | 5 | 0 | 0 | 5 | 0 / 0 | 0 | 0 | 315 | 0 | 36 |
| `star/private/pgstar_profile_panels.f90` | `plotting` | absent | - | 1,008 | 19 | 0 | 0 | 19 | 0 / 0 | 0 | 0 | 939 | 0 | 69 |
| `star/private/pgstar_r_l.f90` | `plotting` | absent | - | 89 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 55 | 0 | 34 |
| `star/private/pgstar_r_teff.f90` | `plotting` | absent | - | 89 | 2 | 0 | 0 | 2 | 0 / 0 | 0 | 0 | 55 | 0 | 34 |
| `star/private/pgstar_rti.f90` | `plotting` | absent | - | 483 | 13 | 0 | 0 | 13 | 0 / 0 | 0 | 0 | 449 | 0 | 34 |
| `star/private/pgstar_stub.f90` | `plotting` | absent | - | 187 | 20 | 0 | 0 | 20 | 0 / 0 | 0 | 0 | 120 | 0 | 67 |
| `star/private/pgstar_summary.f90` | `plotting` | absent | - | 449 | 20 | 0 | 0 | 20 | 0 / 0 | 0 | 0 | 381 | 0 | 68 |
| `star/private/pgstar_summary_burn.f90` | `plotting` | absent | - | 303 | 3 | 0 | 0 | 3 | 0 / 0 | 0 | 0 | 269 | 0 | 34 |
| `star/private/pgstar_summary_history.f90` | `plotting` | absent | - | 283 | 6 | 0 | 0 | 6 | 0 / 0 | 0 | 0 | 249 | 0 | 34 |
| `star/private/pgstar_summary_profile.f90` | `plotting` | absent | - | 307 | 6 | 0 | 0 | 6 | 0 / 0 | 0 | 0 | 271 | 0 | 36 |
| `star/private/pgstar_support.f90` | `plotting` | absent | - | 1,758 | 66 | 0 | 0 | 66 | 0 / 0 | 0 | 0 | 1,589 | 0 | 169 |
| `star/private/pgstar_tmaxrho.f90` | `plotting` | absent | - | 109 | 3 | 0 | 0 | 3 | 0 / 0 | 0 | 0 | 69 | 0 | 40 |
| `star/private/pgstar_trho.f90` | `plotting` | absent | - | 109 | 3 | 0 | 0 | 3 | 0 / 0 | 0 | 0 | 69 | 0 | 40 |
| `star/private/pgstar_trho_profile.f90` | `plotting` | absent | - | 566 | 15 | 0 | 0 | 15 | 0 / 0 | 0 | 0 | 526 | 0 | 40 |
| `star/private/phase_separation.f90` | `star` | kernel_reference_vectors | partial | 400 | 7 | 2 | 5 | 0 | 0 / 0 | 62 | 292 | 0 | 0 | 46 |
| `star/private/photo_in.f90` | `star` | partial | partial | 320 | 3 | 0 | 1 | 2 | 0 / 0 | 0 | 269 | 19 | 0 | 32 |
| `star/private/photo_out.f90` | `star` | partial | partial | 179 | 2 | 0 | 1 | 1 | 0 / 0 | 0 | 142 | 5 | 0 | 32 |
| `star/private/pre_ms_model.f90` | `star` | partial | partial | 738 | 6 | 1 | 4 | 1 | 0 / 0 | 12 | 682 | 3 | 0 | 41 |
| `star/private/predictive_mix.f90` | `star` | partial | partial | 965 | 6 | 0 | 6 | 0 | 0 / 0 | 0 | 919 | 0 | 0 | 46 |
| `star/private/profile.f90` | `star` | partial | partial | 1,186 | 23 | 0 | 17 | 4 | 0 / 0 | 0 | 1,059 | 23 | 38 | 66 |
| `star/private/profile_getval.f90` | `star` | partial | partial | 2,466 | 14 | 0 | 7 | 1 | 0 / 0 | 0 | 2,217 | 9 | 168 | 72 |
| `star/private/pulse.f90` | `star` | partial | partial | 185 | 3 | 0 | 3 | 0 | 0 / 0 | 0 | 138 | 0 | 0 | 47 |
| `star/private/pulse_cafein.f90` | `star` | partial | partial | 722 | 6 | 0 | 5 | 0 | 0 / 0 | 0 | 578 | 0 | 102 | 42 |
| `star/private/pulse_fgong.f90` | `star` | partial | partial | 710 | 5 | 0 | 5 | 0 | 0 / 0 | 0 | 660 | 0 | 0 | 50 |
| `star/private/pulse_gr1d.f90` | `star` | partial | partial | 182 | 3 | 0 | 3 | 0 | 0 / 0 | 0 | 144 | 0 | 0 | 38 |
| `star/private/pulse_gsm.f90` | `star` | partial | partial | 130 | 1 | 0 | 1 | 0 | 0 / 0 | 0 | 97 | 0 | 0 | 33 |
| `star/private/pulse_gyre.f90` | `star` | partial | partial | 476 | 5 | 0 | 4 | 0 | 0 / 0 | 0 | 391 | 0 | 44 | 41 |
| `star/private/pulse_osc.f90` | `star` | partial | partial | 608 | 5 | 0 | 4 | 0 | 0 / 0 | 0 | 458 | 0 | 101 | 49 |
| `star/private/pulse_saio.f90` | `star` | partial | partial | 347 | 4 | 0 | 4 | 0 | 0 / 0 | 0 | 307 | 0 | 0 | 40 |
| `star/private/pulse_utils.f90` | `star` | partial | partial | 525 | 9 | 0 | 9 | 0 | 0 / 0 | 0 | 466 | 0 | 0 | 59 |
| `star/private/read_model.f90` | `star` | partial | partial | 986 | 13 | 0 | 9 | 0 | 0 / 0 | 0 | 786 | 0 | 110 | 90 |
| `star/private/relax.f90` | `star` | stub | partial | 4,340 | 128 | 2 | 72 | 6 | 0 / 0 | 23 | 2,750 | 41 | 1,282 | 244 |
| `star/private/remove_shells.f90` | `star` | partial | partial | 1,406 | 32 | 0 | 8 | 0 | 0 / 0 | 0 | 643 | 0 | 636 | 127 |
| `star/private/report.f90` | `star` | partial | partial | 1,419 | 23 | 0 | 17 | 1 | 0 / 0 | 0 | 1,099 | 7 | 253 | 60 |
| `star/private/rotation_mix_info.f90` | `star` | partial | partial | 1,371 | 13 | 1 | 11 | 1 | 0 / 0 | 10 | 1,294 | 11 | 0 | 56 |
| `star/private/rsp.f90` | `star` | partial | partial | 1,030 | 19 | 0 | 18 | 1 | 0 / 0 | 0 | 956 | 4 | 0 | 70 |
| `star/private/rsp_build.f90` | `star` | partial | partial | 986 | 18 | 0 | 17 | 1 | 0 / 0 | 0 | 918 | 15 | 0 | 53 |
| `star/private/rsp_def.f90` | `star` | partial | partial | 863 | 22 | 2 | 15 | 2 | 0 / 0 | 42 | 511 | 82 | 44 | 184 |
| `star/private/rsp_eval_eos_and_kap.f90` | `star` | partial | partial | 1,047 | 16 | 0 | 16 | 0 | 0 / 0 | 0 | 972 | 0 | 0 | 75 |
| `star/private/rsp_lina.f90` | `star` | partial | partial | 1,269 | 3 | 1 | 2 | 0 | 0 / 0 | 55 | 1,170 | 0 | 0 | 44 |
| `star/private/rsp_relax_env.f90` | `star` | partial | partial | 1,335 | 2 | 0 | 2 | 0 | 0 / 0 | 0 | 1,296 | 0 | 0 | 39 |
| `star/private/rsp_step.f90` | `star` | partial | partial | 3,834 | 53 | 13 | 31 | 7 | 2 / 0 | 854 | 2,199 | 274 | 220 | 287 |
| `star/private/set_flags.f90` | `star` | stub | partial | 806 | 30 | 0 | 13 | 1 | 0 / 0 | 0 | 527 | 5 | 223 | 51 |
| `star/private/solve_omega_mix.f90` | `star` | kernel_reference_vectors | partial | 669 | 7 | 1 | 3 | 3 | 0 / 0 | 142 | 428 | 66 | 0 | 33 |
| `star/private/solver_support.f90` | `star` | partial | partial | 1,547 | 21 | 4 | 9 | 8 | 4 / 0 | 154 | 1,188 | 131 | 0 | 74 |
| `star/private/star_bcyclic.f90` | `star` | partial | partial | 981 | 15 | 3 | 8 | 4 | 0 / 0 | 146 | 738 | 25 | 0 | 72 |
| `star/private/star_history_def.f90` | `star` | absent | - | 1,385 | 3 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 4 | 700 | 681 |
| `star/private/star_job_ctrls_io.f90` | `star` | partial | partial | 1,763 | 9 | 0 | 4 | 0 | 0 / 0 | 0 | 591 | 0 | 620 | 552 |
| `star/private/star_private_def.f90` | `star` | absent | - | 548 | 7 | 0 | 0 | 5 | 0 / 0 | 0 | 0 | 66 | 430 | 52 |
| `star/private/star_profile_def.f90` | `star` | absent | - | 1,452 | 3 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 4 | 720 | 728 |
| `star/private/star_solver.f90` | `star` | partial | partial | 1,940 | 35 | 5 | 9 | 21 | 0 / 0 | 85 | 942 | 872 | 0 | 41 |
| `star/private/star_utils.f90` | `star` | partial | partial | 4,149 | 156 | 2 | 118 | 8 | 0 / 0 | 27 | 2,969 | 174 | 490 | 489 |
| `star/private/starspots.f90` | `star` | partial | partial | 104 | 3 | 0 | 3 | 0 | 0 / 0 | 0 | 60 | 0 | 0 | 44 |
| `star/private/struct_burn_mix.f90` | `star` | partial | partial | 1,213 | 19 | 0 | 16 | 2 | 0 / 0 | 0 | 1,103 | 39 | 8 | 63 |
| `star/private/tdc_hydro.f90` | `star` | partial | partial | 658 | 16 | 3 | 9 | 1 | 3 / 0 | 131 | 365 | 15 | 84 | 63 |
| `star/private/timestep.f90` | `star` | partial | partial | 2,432 | 64 | 1 | 63 | 0 | 0 / 0 | 8 | 2,263 | 0 | 0 | 161 |
| `star/private/turb_info.f90` | `star` | partial | partial | 608 | 12 | 0 | 11 | 0 | 0 / 0 | 0 | 545 | 0 | 7 | 56 |
| `star/private/turb_support.f90` | `star` | partial | partial | 512 | 5 | 0 | 5 | 0 | 0 / 0 | 0 | 458 | 0 | 0 | 54 |
| `star/private/winds.f90` | `star` | partial | partial | 706 | 14 | 0 | 14 | 0 | 0 / 0 | 0 | 663 | 0 | 0 | 43 |
| `star/private/write_model.f90` | `star` | partial | partial | 281 | 4 | 0 | 4 | 0 | 0 / 0 | 0 | 246 | 0 | 0 | 35 |
| `star/public/star_def.f90` | `star` | partial | - | 26 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 26 |
| `star/public/star_lib.f90` | `star` | partial | partial | 3,343 | 244 | 0 | 133 | 38 | 0 / 0 | 0 | 1,629 | 381 | 653 | 680 |
| `star_data/private/star_controls.inc` | `star_data` | partial | - | 1,412 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 1,412 |
| `star_data/private/star_controls_dev.inc` | `star_data` | partial | - | 49 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 49 |
| `star_data/private/star_job_controls.inc` | `star_data` | partial | - | 368 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 368 |
| `star_data/private/star_job_controls_dev.inc` | `star_data` | partial | - | 25 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 25 |
| `star_data/private/star_job_controls_params.inc` | `star_data` | partial | - | 2 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 2 |
| `star_data/public/star_data.inc` | `star_data` | partial | - | 14 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 14 |
| `star_data/public/star_data_def.f90` | `star_data` | partial | - | 161 | 4 | 0 | 0 | 4 | 0 / 0 | 0 | 0 | 42 | 0 | 119 |
| `star_data/public/star_data_def.inc` | `star_data` | partial | - | 1,195 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 1,195 |
| `star_data/public/star_data_lib.f90` | `star_data` | absent | - | 34 | 1 | 0 | 0 | 1 | 0 / 0 | 0 | 0 | 7 | 0 | 27 |
| `star_data/public/star_data_procedures.inc` | `star_data` | partial | - | 210 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 210 |
| `star_data/public/star_data_step_input.inc` | `star_data` | partial | - | 208 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 208 |
| `star_data/public/star_data_step_work.inc` | `star_data` | partial | - | 1,192 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 1,192 |
| `turb/private/mlt.f90` | `turb` | ported_unchecked | kernel_reference_vectors | 183 | 1 | 1 | 0 | 0 | 1 / 0 | 129 | 0 | 0 | 0 | 54 |
| `turb/private/semiconvection.f90` | `turb` | ported_unchecked | kernel_reference_vectors | 131 | 1 | 1 | 0 | 0 | 1 / 0 | 75 | 0 | 0 | 0 | 56 |
| `turb/private/tdc.f90` | `turb` | ported_unchecked | partial | 381 | 2 | 1 | 1 | 0 | 0 / 0 | 167 | 150 | 0 | 0 | 64 |
| `turb/private/tdc_support.f90` | `turb` | partial | ported_unchecked | 681 | 11 | 11 | 0 | 0 | 0 / 0 | 448 | 0 | 0 | 0 | 233 |
| `turb/private/thermohaline.f90` | `turb` | ported_unchecked | partial | 363 | 6 | 5 | 1 | 0 | 0 / 0 | 221 | 86 | 0 | 0 | 56 |
| `turb/public/turb.f90` | `turb` | ported_unchecked | kernel_reference_vectors | 294 | 4 | 4 | 0 | 0 | 4 / 0 | 151 | 0 | 0 | 0 | 143 |
| `utils/private/utils_dict.f90` | `utils` | partial | partial | 522 | 20 | 3 | 2 | 4 | 0 / 0 | 77 | 49 | 80 | 263 | 53 |
| `utils/private/utils_idict.f90` | `utils` | partial | partial | 525 | 20 | 3 | 2 | 4 | 0 / 0 | 75 | 48 | 83 | 266 | 53 |
| `utils/private/utils_nan.f90` | `utils` | partial | - | 32 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 32 |
| `utils/private/utils_nan_dp.f90` | `utils` | partial | partial | 270 | 8 | 1 | 0 | 0 | 0 / 0 | 12 | 0 | 0 | 179 | 79 |
| `utils/public/utils_def.f90` | `utils` | partial | - | 62 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 0 | 62 |
| `utils/public/utils_lib.f90` | `utils` | partial | partial | 1,189 | 75 | 10 | 6 | 32 | 0 / 0 | 168 | 74 | 432 | 341 | 174 |

## Backlog of unmapped core-engine routines

553 routines in core-engine files with status `stub`, `partial`, or `absent` have no gate-checked `routine_map` entry (16,503 own lines). Partial and not-applicable routines are not in the backlog. Some may already be implemented without a map entry; the table cannot tell.

### How cases are attributed, and its limits

The 0 declared gaps in `known_gaps.toml` are the non-passing cases. A routine is attributed to a case only when that case's gap `reason` names the routine (an identifier equal to its Fortran name, at least eight characters or containing an underscore), basis `routine`, or names its upstream file, basis `file`, which attributes every unmapped routine of that file. A name found in several backlog files counts only when the reason also names one of the files. No other signal is used: the unsupported-controls report and `extras_status.toml` name controls and cases but no routines, so a missing control or an unported extras hook cannot be tied to a routine mechanically. Most gap reasons name neither a routine nor a file, so most routines are unattributed. Unattributed does not mean unneeded, and the case counts are lower bounds. Rows are sorted by number of cases named, then lines.

0 backlog routines are attributed to at least one case.

### Attributed routines

| # | Upstream file | Routine | Cases | Lines | Basis | Cases named |
| ---: | :--- | :--- | ---: | ---: | :--- | :--- |
| - | none | - | 0 | 0 | - | - |

### Largest unattributed routines

The 40 largest backlog routines with no case named. The full list is in the JSON file.

| # | Upstream file | Routine | Cases | Lines | Basis | Cases named |
| ---: | :--- | :--- | ---: | ---: | :--- | :--- |
| 1 | `star/private/ctrls_io.f90` | `set_controls_for_writing` | 0 | 1,716 | - | - |
| 2 | `star/private/star_profile_def.f90` | `profile_column_names_init` | 0 | 710 | - | - |
| 3 | `star/private/star_history_def.f90` | `history_column_names_init` | 0 | 690 | - | - |
| 4 | `star/private/ionization_potentials.f90` | `set_ionization_potentials` | 0 | 558 | - | - |
| 5 | `star/private/star_job_ctrls_io.f90` | `set_star_job_controls_for_writing` | 0 | 504 | - | - |
| 6 | `star/private/star_private_def.f90` | `star_private_def_init` | 0 | 277 | - | - |
| 7 | `star/private/rsp_step.f90` | `calc_Fr` | 0 | 173 | - | - |
| 8 | `binary/private/binary_ce.f90` | `CE_init` | 0 | 164 | - | - |
| 9 | `star/private/diffusion_procs.f90` | `calc_g_rad_mombarg` | 0 | 161 | - | - |
| 10 | `star/job/gyre_in_mesa_extras_set_velocities.inc` | `gyre_in_mesa_extras_set_velocities` | 0 | 157 | - | - |
| 11 | `star/private/star_private_def.f90` | `stardata_init` | 0 | 153 | - | - |
| 12 | `star/job/run_star_support.f90` | `do_remove_initial_surface` | 0 | 123 | - | - |
| 13 | `binary/private/binary_photos.f90` | `binary_photo_read` | 0 | 115 | - | - |
| 14 | `star/private/atm_support.f90` | `get_legacy` | 0 | 108 | - | - |
| 15 | `star/job/run_star_support.f90` | `do_remove_surface` | 0 | 107 | - | - |
| 16 | `star/private/tdc_hydro_support.f90` | `set_xm_new2` | 0 | 105 | - | - |
| 17 | `star/private/pulse_cafein.f90` | `store_point_data_atm` | 0 | 102 | - | - |
| 18 | `star/private/pulse_osc.f90` | `store_point_data_atm` | 0 | 101 | - | - |
| 19 | `binary/private/binary_ce.f90` | `CE_binary_evolve_step` | 0 | 100 | - | - |
| 20 | `star/private/history.f90` | `get_int_k_r_dr` | 0 | 97 | - | - |
| 21 | `star/job/gyre_in_mesa_extras_finish_step.inc` | `process_mode_` | 0 | 95 | - | - |
| 22 | `star/job/run_star_support.f90` | `create_merger_model` | 0 | 94 | - | - |
| 23 | `star/private/adjust_xyz.f90` | `read_xa` | 0 | 94 | - | - |
| 24 | `star/private/tdc_hydro_support.f90` | `revise_lnT_for_QHSE2` | 0 | 92 | - | - |
| 25 | `binary/private/binary_photos.f90` | `binary_photo_write` | 0 | 90 | - | - |
| 26 | `star/private/diffusion_procs.f90` | `set1_g_rad_mombarg` | 0 | 86 | - | - |
| 27 | `astero/private/adipls_support.f90` | `dump` | 0 | 85 | - | - |
| 28 | `star/private/profile_getval.f90` | `get_k_r_integral` | 0 | 82 | - | - |
| 29 | `star/private/mesh_plan.f90` | `check_before_smooth` | 0 | 81 | - | - |
| 30 | `star/private/remove_shells.f90` | `do_remove_center_to_reduce_co56_ni56` | 0 | 80 | - | - |
| 31 | `star/private/report.f90` | `get_mach1_location_info` | 0 | 80 | - | - |
| 32 | `binary/private/binary_ce.f90` | `CE_binary_finish_step` | 0 | 79 | - | - |
| 33 | `star/private/relax.f90` | `do_relax_to_xaccrete` | 0 | 76 | - | - |
| 34 | `star/job/gyre_in_mesa_extras_set_velocities.inc` | `process_mode_` | 0 | 73 | - | - |
| 35 | `star/private/tdc_hydro_support.f90` | `remesh_for_TDC_pulsations` | 0 | 72 | - | - |
| 36 | `astero/work/src/run_star_extras.f90` | `set_param` | 0 | 70 | - | - |
| 37 | `star/job/gyre_in_mesa_extras_finish_step.inc` | `gyre_in_mesa_extras_finish_step` | 0 | 70 | - | - |
| 38 | `star/private/report.f90` | `volume_at_q` | 0 | 67 | - | - |
| 39 | `binary/job/binary_test_suite_extras.inc` | `test_suite_testhub_end` | 0 | 66 | - | - |
| 40 | `star/private/hydro_rotation.f90` | `compute_j_fluxes_and_extra_jdot` | 0 | 65 | - | - |
