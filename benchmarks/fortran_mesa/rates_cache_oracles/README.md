# Rate-table cache oracles (`#1656`)

MESA `26.4.1` reads each reaction's rate table from the rates cache when the
file is there and creates it otherwise (`rates/private/rates_support.f90`,
`do_make_rate_tables`). Creating a table evaluates the REACLIB rate, which
fills the global caches `reverse_reaction_id`, `reaction_is_reverse` and
`reaction_reaclib_lo`/`hi` (`rates/private/raw_rates.f90`,
`get_reaclib_rate_and_dlnT`). A net defined after that gets a different
reaction order, and the `approx21` rate positions, which are module variables
shared by every net handle, follow the last net defined.

`gen_rates_cache_oracle.f90` defines two nets from one net file in a single
process, as two stars of one run do, and writes for each net the reaction
order, the `approx21` rate positions and every nonzero entry of the lazily
filled caches. `make generate` runs it twice against a scratch cache
directory: first empty (`mesa_26_4_1_rates_cache_cold.tsv`), then with the
files the first run wrote (`mesa_26_4_1_rates_cache_warm.tsv`). It also keeps
one cache file MESA wrote (`mesa_26_4_1_rate_cache_r_c12_pg_n13_1.bin`) as the
file-format oracle. The recipe is `../recipes/rates_cache_oracles.toml`; it
runs on a pristine MESA `26.4.1` build.

`crates/spyres-net/tests/net/rates_cache_1656.rs` compares SPYRES with these
files: the same orders, lazy entries and `approx21` positions for a cold and
a warm run, and a byte-identical cache file.

`twin_studies_cold.sh` runs `star/twin_studies` from an empty cache with the
reference runner and keeps the shared `LOGS/history.data` both stars write
under `twin_studies_cold/` (`created_tables.txt` counts the tables MESA
created: 94). With the empty cache the history has 309 rows; star 1 runs
past model 850, where the warm reference takes 80 steps per star. SPYRES
does not yet reproduce this: `--rates-cache cold` gives the same orders and
lazy entries as MESA (above) but a history identical to the warm run, so a
later use of the reordered net in MESA is still unported (`#1675`).
This is the run `spyres trace star twin_studies --rates-cache cold` is
compared with.
