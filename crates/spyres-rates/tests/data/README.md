# Test data fixtures

- `reactions.list`: copy of `data/rates_data/reactions.list` from MESA release
  26.4.1 (git tag `26.4.1`), 392 lines, SHA-256
  `3d906f219e836b1631436cd329bfb1d72fb0670f84ae5a48a64929b1d76348c9`. It is
  the input of `read_reaction_parameters`
  (`rates/private/rates_initialize.f90`) and is not part of the MESA test-input
  bundle. It is used only by `tests/reaction_parameters.rs`.
- `reaclib_handles_light_nuclei.txt`, `hdf5_min/`: see the tests that read them.
- `reaclib_excerpt`: the 578 records of `data/rates_data/jina_reaclib_results_20171020_default`
  (MESA release 26.4.1, git tag `26.4.1`, SHA-256
  `231826ada52714373ff59061b05bab9f7c7f8f436bb3783bdc6d20f91e924e89`) in which
  every species is one of the light and CNO-group nuclides (`n p d t he3 he4 li6 li7
  be7 be9 b8 b10 b11 c12 c13 n13 n14 n15 o15 o16 o17 o18 f17 f18 f19 ne20 ne21 ne22
  na23 mg24 mg25 mg26 al-6 al*6 al27 si28 p31 s32 fe56 co55 al26`). Records are
  copied unchanged in file order; the excerpt has SHA-256
  `e17498a6a8abda50f05f6120b2bff83d76b4dde24d1eb9dbfefb5a7eed9bd1e7`. It is the
  input of `do_read_reaclib` for `tests/reaclib_input.rs`, and of the Fortran
  oracle `gen_reaclib_extract_oracle.f90`.
