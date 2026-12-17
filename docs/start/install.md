# Installation & Data Setup

`SPYRES` pairs Safe Rust workspace crates (`crates/spyres-*`) with a Python front end (`src/spyres/`) built through [`PyO3`](https://pyo3.rs) and [`maturin`](https://www.maturin.rs). Prebuilt wheels require Python `>= 3.12` and do not need a Rust toolchain, Fortran compiler, or MESA SDK.

## 1. Install Prebuilt Wheels (PyPI)

Prebuilt `cp312-abi3` limited-API wheels target Python `>= 3.12` (smoke-tested on `3.12`, `3.13`, and `3.14`) on:

- **Linux (`x86_64`)**: `manylinux_2_28_x86_64`
- **Linux (`aarch64`)**: `manylinux_2_28_aarch64`
- **macOS (`arm64`)**: Apple Silicon (`macosx_11_0_arm64` / `macosx_arm64`)

Install `spyres` into a clean virtual environment:

=== "Using `uv` (recommended)"

    ```bash
    uv venv --python 3.12
    source .venv/bin/activate
    uv pip install spyres
    ```

=== "Using `pip`"

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install spyres
    ```

Source distributions (`sdist`) compile `crates/` with Cargo and require Rust `1.100.0` (`rust-toolchain.toml`) and a C99 compiler (`gcc` or `clang`) for `crates/spyres-crlibm-sys`.

After installing, fetch the required `SHA-256`-verified physics bundles before running evolutions (see [Fetch and Verify Physics Data Bundles](#6-fetch-and-verify-physics-data-bundles)):

```bash
spyres data fetch
spyres data verify
```

## 2. Prerequisites (Source Builds)

Check that your machine provides:

- **Python (`>= 3.12`)**: Required for typed annotations and standard-library `tomllib` support.
- **Rust toolchain (`1.100.0`, pinned in `rust-toolchain.toml`)**: Compiles all Cargo workspace crates and the `spyres._rust` extension (`rustup` selects this channel automatically inside the repository).
- **C compiler and linker (`gcc` or `clang`)**: Compiles the vendored `crlibm 1.0beta4` C99 math library with committed target headers.

Check your toolchains before building:

```bash
python3 --version
rustc --version
cargo --version
```

If Rust is missing, install the stable toolchain via [rustup](https://rustup.rs):

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
```

## 3. Build and Install from Source

Clone the repository and install `SPYRES` in editable release mode. Because `pyproject.toml` configures `maturin` as the PEP 517 backend, installing compiles `spyres._rust` automatically.

=== "Using `uv` (Recommended)"

    ```bash
    git clone https://github.com/joshspeagle/SPYRES.git
    cd SPYRES
    uv pip install -e ".[test,docs]"
    ```

=== "Using `pip`"

    ```bash
    git clone https://github.com/joshspeagle/SPYRES.git
    cd SPYRES
    pip install -e ".[test,docs]"
    ```

=== "Recompiling Rust in Place (`maturin develop`)"

    If you edit crates under `crates/`, rebuild the release PyO3 extension directly:

    ```bash
    maturin develop --release
    ```

## 4. Verify Your Build

Check that `spyres._rust` imports and defaults to `"strict"` numerics mode:

```bash
python3 -c "import spyres; print('SPYRES', spyres.__version__, '| mode:', spyres.get_numerics_mode())"
```

Run the Python and Rust test suites:

```bash
pytest -q
cargo test --workspace --release
```

## 5. Configure CPU Thread Pools

Multi-zone microphysics evaluators (`neu`, `turb`, `chem`, `ionization`, `colors`, `eos`, `kap`, `rates`, `net`, `atm`) and the `bcyclic` solver parallelize across shells using [`rayon`](https://docs.rs/rayon). Set thread limits before running scripts:

```bash
export RAYON_NUM_THREADS=4
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
```

Match `RAYON_NUM_THREADS` to physical core count, typically 4 to 8 threads for one star. If you run many models concurrently, set `RAYON_NUM_THREADS=1` per process to avoid contention.

## 6. Fetch and Verify Physics Data Bundles

`SPYRES` stores full-resolution `EOS`, opacity, and MESA `26.4.1` data in `SHA-256`-verified binary tables (`FMHELM01`, `FMKAP001`/`FMKAP002`, `FMDTRW01`, `FMCMSR01`, raw `rates_data`) and `.safetensors` archives.

### Required Physics Tables (`data-v1`)

Fetch and verify the required `HELM`, `kap`, `rates_data`, and 4D `OPAL`/`SCVH`/`FreeEOS`/`CMS` tables:

```bash
spyres data fetch
spyres data verify
spyres data status
```

Files install into `$SPYRES_DATA_DIR`, defaulting to `$XDG_CACHE_HOME/spyres/data` or `~/.cache/spyres/data`. Runtime derived spline caches go separately into `$SPYRES_CACHE_DIR/v1`, wrapped in `FMCENV01` headers that check payload and source digests.

If you run without local disk writes, set `SPYRES_DISABLE_RUNTIME_CACHE=1`. To remove derived caches, run `spyres data clean-cache --purge-legacy-in-data`.

### Reference Test Inputs and Full Histories (`--include-test-inputs`)

If you run the 106-case harness or upstream checks, fetch the MESA `26.4.1` test bundles:

```bash
spyres data fetch --include-test-inputs
```

This fetches `mesa-test-inputs-v2`, `mesa-module-hex-v1`, `mesa-histories-v4`, `mesa-stepdumps-v3`, `mesa-astero-tracks-v1`, `mesa-adipls-captures-v1`, and `mesa-pulse-export-v1`. Built-in catalogs (nuclides, solar scales, Kurucz SEDs, network topologies, and `ZAMS` anchors) ship directly inside the repository, while `rates_data` (`spyres data fetch`) supplies the 317 MESA catalog reactions (`1..=317`), `JINA REACLIB` fits, and weak-rate tables.

### Opt-In Reference and Opacity Bundles

Large replay archives and external `OP` monochromatic grids stay opt-in and never block `spyres data verify`:

- **Declared reference artifacts (`mesa_artifacts`)**: Non-history outputs across all 106 cases (1.21 GB compressed, 7.43 GB unpacked). Includes profiles, `.mod` files, binary photos, and extras/astero outputs.
- **Record/replay oracles (`mesa_replay`)**: First two models of 18 `star` cases (664 MB compressed, 4.7 GB unpacked).
- **Mid-run solver windows (`mesa_stepdump_windows`)**: 31 solver windows across 15 cases (56 MB compressed, 243 MB unpacked).
- **Regenerated part-6 provenance (`mesa_13bvn_full_chain`)**: Full 6-part MESA `26.4.1` chain for `star/make_pre_ccsn_13bvn` (4 MB compressed, 31 MB unpacked).
- **Monochromatic opacity data (`op_mono_op4stars`, `op_mono_master_grid`)**: Upstream Zenodo files (`4390522` and `6858178`) installed with `--source-dir`.

Fetch opt-in bundles explicitly by name:

```bash
spyres data fetch --bundle mesa_replay
spyres data verify --bundle mesa_replay
```

### Inspecting Bundle Manifests in Python

List checksummed artifacts from `src/spyres/data/manifest.toml` and `bundles.toml`:

```python
from spyres.data import fetch, manifest

catalog = manifest.load_default_manifest()
for name, artifact in catalog.items():
    print(f"{name}: {artifact.filename} ({artifact.size_bytes} bytes, sha256={artifact.sha256[:12]}...)")

repo, tag, bundles = fetch.load_bundles_manifest()
print(f"Release {repo}@{tag}: {len(bundles)} checked archives")
```
