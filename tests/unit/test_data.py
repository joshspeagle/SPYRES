# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and property-based tests for `spyres.data` (`Wave 0C`).

Verifies:
1. `manifest.toml` parsing, `SHA-256` digest computation, and integrity
   rejection on corrupted files or invalid digests.
2. Memory-mapped `.safetensors` saving and loading with `float64`/`int64`
   enforcement and non-finite (`NaN`/`Inf`) rejection.
3. Bit-exact conversion of MESA `lodders03.data`, `isotopes.data`, and
   `helm_table.dat` fixtures into row-major `.safetensors` bundles.
4. Property-based round-trip invariants via `hypothesis`.
"""

from __future__ import annotations

import pathlib
from typing import Any

import hypothesis
import numpy as np
import pytest
import safetensors.numpy
from hypothesis import strategies as st

from spyres import cli
from spyres.data import _archive, converters, fetch, loader, manifest, verify

_SAMPLE_LODDERS03 = """\
! Table 6 of Lodders (2003), ApJ, 591: 1220
! Z El     A     %            N(Si= 1e6)
!=======================================
  1 H      1     99.99806     2.431e10
  1 H      2      0.00194     4.716e5
  2 He     4     99.983403    2.343e9
 26 Fe    56     91.754       768,900
"""

_ONES_ROW = "  ".join(["1.00000E+00"] * 8)
_AL26_ROW2 = (
    "1.00000E+00 1.00000E+00 1.00000E+00 1.01000E+00 "
    "1.02000E+00 1.04000E+00 1.06000E+00 1.08000E+00"
)
_AL26_ROW3 = (
    "1.11000E+00 1.14000E+00 1.17000E+00 1.21000E+00 "
    "1.25000E+00 1.30000E+00 1.36000E+00 1.43000E+00"
)
_SAMPLE_ISOTOPES = "\n".join(
    [
        "",
        "neut        1.0086649    0    1   0.5   8.071317100",
        _ONES_ROW,
        _ONES_ROW,
        _ONES_ROW,
        "al26-1     25.9868919   13   13   5.0 -12.210151000",
        _ONES_ROW,
        _AL26_ROW2,
        _AL26_ROW3,
        "",
    ]
)


def _build_synthetic_helm_text(imax: int = 3, jmax: int = 2) -> str:
    """Build a synthetic `helm_table.dat` fixture of size `(imax, jmax)`.

    Populates all four sections (`f`, `dpdf`, `ef`, `xf`) in MESA's outer `j`
    (temperature), inner `i` (density) row ordering so transpose parity can be
    tested against known cell formulas.
    """
    lines: list[str] = []
    for sec, n_cols in ((0, 9), (1, 4), (2, 4), (3, 4)):
        for j in range(jmax):
            for i in range(imax):
                base = float(1000 * sec + 100 * j + 10 * i)
                vals = [f"{base + k + 1:.16E}" for k in range(n_cols)]
                lines.append("  ".join(vals))
    return "\n".join(lines) + "\n"


def test_default_manifest_loads_and_validates_entries() -> None:
    """Verify `load_default_manifest` parses `manifest.toml` cleanly.

    Checks that `lodders03`, `isotopes`, and `helm_table` entries exist with
    valid 64-character `SHA-256` hex digests and that duplicate table names are
    rejected.
    """
    tables = manifest.load_default_manifest()
    assert {"lodders03", "isotopes", "helm_table"} <= set(tables.keys())
    lod = tables["lodders03"]
    assert lod.filename == "lodders03.safetensors"
    assert manifest.is_valid_sha256_hex(lod.sha256)
    assert "isotopic_percent" in lod.tensors

    sha_a = "a" * 64
    sha_b = "b" * 64
    with pytest.raises(ValueError, match="Duplicate table name"):
        manifest.parse_manifest_text(
            f'[[tables]]\nname="a"\nfilename="a.st"\n'
            f'sha256="{sha_a}"\nsize_bytes=1\ntensors=["x"]\n'
            f'[[tables]]\nname="a"\nfilename="b.st"\n'
            f'sha256="{sha_b}"\nsize_bytes=1\ntensors=["x"]\n'
        )


def test_safetensors_bundle_roundtrips_and_enforces_integrity(
    tmp_path: pathlib.Path,
) -> None:
    """Verify `.safetensors` saving, SHA-256 checks, and NaN/dtype rejection.

    Confirms memory-mapped loading via `load_safetensors_bundle` and verifies
    that corrupted `SHA-256` digests, missing required tensors, `NaN` values,
    and `float32` tensors raise appropriate exceptions.
    """
    st_path = tmp_path / "sample.safetensors"
    f_arr = np.array([[1.25, -2.5], [3.75, 4.0]], dtype=np.float64)
    i_arr = np.array([10, 20, 30], dtype=np.int64)
    digest = loader.save_safetensors_bundle(
        st_path,
        {"grid": f_arr, "indices": i_arr},
        metadata={"source": "unit_test"},
    )
    loaded = loader.load_safetensors_bundle(
        st_path,
        expected_sha256=digest,
        required_tensors=("grid", "indices"),
    )
    assert np.array_equal(loaded.tensors["grid"], f_arr)
    assert np.array_equal(loaded.tensors["indices"], i_arr)
    assert loaded.metadata["source"] == "unit_test"

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        loader.load_safetensors_bundle(st_path, expected_sha256="0" * 64)
    with pytest.raises(KeyError, match="Missing required tensor"):
        loader.load_safetensors_bundle(
            st_path, required_tensors=("grid", "missing_tensor")
        )
    with pytest.raises(ValueError, match="non-finite"):
        loader.save_safetensors_bundle(
            tmp_path / "nan.safetensors",
            {"bad": np.array([1.0, np.nan], dtype=np.float64)},
        )
    with pytest.raises(TypeError, match="Unsupported tensor dtype"):
        bad_f32: Any = {"bad": np.array([1.0, 2.0], dtype=np.float32)}
        loader.save_safetensors_bundle(
            tmp_path / "f32.safetensors",
            bad_f32,
        )


def test_converters_parse_lodders03_isotopes_and_helm_table(
    tmp_path: pathlib.Path,
) -> None:
    """Verify conversion of `lodders03`, `isotopes`, and `helm_table`.

    Checks thousands-separator handling (`768,900`), isomeric state parsing
    (`al26-1`), and `(imax, jmax)` row-major indexing for `helm_table`.
    """
    lod = converters.parse_lodders03_text(_SAMPLE_LODDERS03)
    assert np.array_equal(
        lod.tensors["atomic_number_z"], np.array([1, 1, 2, 26], dtype=np.int64)
    )
    assert lod.tensors["number_abundance_si"][3] == pytest.approx(768900.0)
    assert lod.metadata["isotopes"] == "h1,h2,he4,fe56"
    lod_in = tmp_path / "lodders03.data"
    lod_out = tmp_path / "lodders03.safetensors"
    lod_in.write_text(_SAMPLE_LODDERS03, encoding="utf-8")
    assert (
        converters.convert_lodders03_file(lod_in, lod_out)
        == "877856c26bf3eec3a187b6977e37b9c6bef811116d6f3655a9a35d6261c126d3"
    )

    iso = converters.parse_isotopes_text(_SAMPLE_ISOTOPES)
    assert np.array_equal(
        iso.tensors["isomeric_state"], np.array([0, 1], dtype=np.int64)
    )
    assert iso.tensors["partition_function"].shape == (2, 24)
    assert iso.tensors["partition_function"][1, 23] == pytest.approx(1.43)

    helm_text = _build_synthetic_helm_text(imax=3, jmax=2)
    helm = converters.parse_helm_table_text(helm_text, imax=3, jmax=2)
    assert helm.tensors["f"].shape == (3, 2)
    assert helm.tensors["f_jet"].shape == (3, 2, 9)
    assert helm.tensors["f"][2, 1] == pytest.approx(121.0)
    assert helm.tensors["fddtt"][2, 1] == pytest.approx(129.0)
    assert helm.tensors["xfdt"][2, 1] == pytest.approx(3124.0)

    out_path = tmp_path / "helm.safetensors"
    sha = loader.save_safetensors_bundle(out_path, helm.tensors, helm.metadata)
    reloaded = loader.load_safetensors_bundle(out_path, expected_sha256=sha)
    assert np.array_equal(reloaded.tensors["f_jet"], helm.tensors["f_jet"])


@hypothesis.given(
    rows=st.integers(min_value=1, max_value=8),
    cols=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
)
@hypothesis.settings(max_examples=40)
def test_safetensors_float64_and_int64_roundtrip_bit_exact(
    rows: int,
    cols: int,
    seed: int,
) -> None:
    """Property test: finite `float64` and `int64` arrays round-trip.

    Generates random 2D `float64` and 1D `int64` arrays using `default_rng` and
    verifies bit-exact serialization via `loader.encode_safetensors_bytes` and
    deserialization via `safetensors.numpy.load`.
    """
    rng = np.random.default_rng(seed)
    f_arr = rng.standard_normal((rows, cols), dtype=np.float64)
    i_arr = rng.integers(-1_000_000, 1_000_000, size=(rows,), dtype=np.int64)
    raw_bytes = loader.encode_safetensors_bytes(
        {"f": f_arr, "i": i_arr}, metadata={"seed": str(seed)}
    )
    decoded = safetensors.numpy.load(raw_bytes)
    assert np.array_equal(decoded["f"], f_arr)
    assert np.array_equal(decoded["i"], i_arr)


def _compress_zst_bytes(raw: bytes) -> bytes:
    """Compress `raw` into Zstandard format across Python 3.12+."""
    try:
        from compression import zstd as std_zstd

        return bytes(std_zstd.compress(raw))
    except ImportError:
        import zstandard

        return bytes(zstandard.ZstdCompressor().compress(raw))


def test_bundles_manifest_and_directory_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Verify `bundles.toml` integrity and directory resolution precedence."""
    ref = fetch.load_upstream_reference()
    assert ref.name == "MESA 26.4.1"
    assert ref.version_number == "r26.4.1"
    assert ref.git_tag == "26.4.1"
    assert ref.git_commit == "c8c202662922a22b3efefa824473ad615c623afd"
    assert ref.zenodo_record == "19722306"
    assert ref.zenodo_doi == "10.5281/zenodo.19722306"
    assert "MESA 26.4.1" in ref.summary_line()

    repo, tag, bundles = fetch.load_bundles_manifest()
    assert repo == "joshspeagle/SPYRES"
    assert tag == "data-v1"
    names = {b.name for b in bundles}
    assert names == {
        "helm_full",
        "kap_full",
        "eos_opal_scvh",
        "eos_cms",
        "eos_free_eos",
        "rates_data",
        "roche_data",
        "mesa_test_inputs",
        "mesa_histories",
        "mesa_artifacts",
        "mesa_module_hex",
        "mesa_stepdumps",
        "mesa_pulse_export",
        "mesa_replay",
        "mesa_stepdump_windows",
        "mesa_adipls_captures",
        "mesa_stella",
        "mesa_13bvn_full_chain",
        "mesa_12m_full_chain",
        "op_mono_op4stars",
        "op_mono_master_grid",
    }
    on_demand = {b.name for b in bundles if b.on_demand}
    assert on_demand == {
        "mesa_artifacts",
        "mesa_replay",
        "mesa_stepdump_windows",
        "mesa_stella",
        "mesa_13bvn_full_chain",
        "mesa_12m_full_chain",
        "op_mono_op4stars",
        "op_mono_master_grid",
    }
    # The OP mono data are the verbatim Zenodo archives, located upstream
    # through environment variables (run_star_support.f90:407-417).
    env_of = {
        b.name: (b.kind, b.environment_variable, b.environment_relpath)
        for b in bundles
        if b.environment_variable
    }
    assert env_of == {
        "op_mono_op4stars": (
            "tar_xz",
            "MESA_OP_MONO_DATA_PATH",
            "OP4STARS_1.3/mono",
        ),
        "op_mono_master_grid": (
            "single_xz",
            "MESA_OP_MONO_MASTER_GRID",
            "OP_mono_master_grid_MESA_emesh.txt",
        ),
    }
    data_pkg_dir = pathlib.Path(fetch.__file__).resolve().parent
    for b in bundles:
        assert manifest.is_valid_sha256_hex(b.archive_sha256)
        assert b.archive_size_bytes > 0
        assert b.unpacked_size_bytes > 0
        assert b.manifest_file.startswith("bundle_hashes/")
        mfile = data_pkg_dir / b.manifest_file
        assert mfile.is_file()
        total_sz = 0
        row_count = 0
        for ln in mfile.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            sha_s, sz_s, rel_s = s.split("\t")
            assert manifest.is_valid_sha256_hex(sha_s)
            assert int(sz_s) >= 0
            assert rel_s
            total_sz += int(sz_s)
            row_count += 1
        assert row_count >= 1
        assert total_sz == b.unpacked_size_bytes
        assert b.kind in _archive.SINGLE_FILE_KINDS | _archive.TAR_KINDS
        if b.kind in _archive.SINGLE_FILE_KINDS:
            assert manifest.is_valid_sha256_hex(b.unpacked_sha256)

    ion_asset = fetch.load_embedded_ionization_asset()
    assert ion_asset.name == "ion_tables_full"
    assert ion_asset.format == "FMION001"
    assert manifest.is_valid_sha256_hex(ion_asset.sha256)
    assert ion_asset.size_bytes == 17389152
    assert ion_asset.z1_suffix == ""
    assert ion_asset.z1_suffix_choices == ("", "_CO_0", "_CO_1")
    assert ion_asset.ion_version == 51
    assert ion_asset.min_version == 49
    assert (
        ion_asset.num_tables,
        ion_asset.num_vals,
        ion_asset.num_log_qs,
        ion_asset.num_log_ts,
    ) == (22, 28, 175, 102)
    assert (
        ion_asset.log_q_min,
        ion_asset.log_q_max,
        ion_asset.del_log_q,
    ) == (-10.0, 5.66, 0.09)
    assert (
        ion_asset.log_t_min,
        ion_asset.log_t_max,
        ion_asset.del_log_t,
    ) == (2.1, 8.16, 0.06)
    assert ion_asset.value_scale == 1000
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    ion_bin = repo_root / ion_asset.crate_relpath
    assert ion_bin.is_file()
    assert ion_bin.stat().st_size == ion_asset.size_bytes
    assert manifest.compute_sha256_file(ion_bin) == ion_asset.sha256

    exp_dir = tmp_path / "explicit_data"
    env_dir = tmp_path / "env_data"
    xdg_dir = tmp_path / "xdg"
    monkeypatch.setenv("SPYRES_DATA_DIR", str(env_dir))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))
    assert fetch.resolve_data_dir(exp_dir) == exp_dir.resolve()
    assert fetch.resolve_data_dir() == env_dir.resolve()
    monkeypatch.delenv("SPYRES_DATA_DIR")
    assert fetch.resolve_data_dir() == (xdg_dir / "spyres" / "data").resolve()

    mesa_env = tmp_path / "mesa_env"
    monkeypatch.setenv("MESA_DIR", str(mesa_env))
    assert fetch.resolve_mesa_test_inputs_dir() == mesa_env.resolve()
    monkeypatch.delenv("MESA_DIR")
    assert (
        fetch.resolve_mesa_test_inputs_dir(data_dir=exp_dir)
        == (tmp_path / "mesa_test_inputs").resolve()
    )
    hist_env = tmp_path / "hist_env"
    monkeypatch.setenv("SPYRES_HISTORIES_DIR", str(hist_env))
    assert fetch.resolve_mesa_histories_dir() == hist_env.resolve()
    monkeypatch.delenv("SPYRES_HISTORIES_DIR")
    assert (
        fetch.resolve_mesa_histories_dir(data_dir=exp_dir)
        == (tmp_path / "mesa_histories").resolve()
    )
    art_env = tmp_path / "art_env"
    monkeypatch.setenv("SPYRES_ARTIFACTS_DIR", str(art_env))
    assert fetch.resolve_mesa_artifacts_dir() == art_env.resolve()
    monkeypatch.delenv("SPYRES_ARTIFACTS_DIR")
    assert (
        fetch.resolve_mesa_artifacts_dir(data_dir=exp_dir)
        == (tmp_path / "mesa_artifacts").resolve()
    )
    hex_env = tmp_path / "hex_env"
    monkeypatch.setenv("SPYRES_MODULE_HEX_DIR", str(hex_env))
    assert fetch.resolve_mesa_module_hex_dir() == hex_env.resolve()
    monkeypatch.delenv("SPYRES_MODULE_HEX_DIR")
    assert (
        fetch.resolve_mesa_module_hex_dir(data_dir=exp_dir)
        == (tmp_path / "mesa_module_hex").resolve()
    )


def test_fetch_and_cli_verify_unpack_and_reject_corrupted_archives(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Verify `fetch_bundles`, `cli.main`, and SHA-256 corruption rejection."""
    import hashlib
    import io
    import tarfile

    src_dir = tmp_path / "staging"
    src_dir.mkdir()
    data_dest = tmp_path / "dest_data"
    test_dest = tmp_path / "dest_tests"

    # 1. Single .zst payload
    payload = b"FMHELM01_TEST_PAYLOAD"
    payload_sha = hashlib.sha256(payload).hexdigest()
    single_zst = _compress_zst_bytes(payload)
    single_sha = hashlib.sha256(single_zst).hexdigest()
    (src_dir / "mini_helm.bin.zst").write_bytes(single_zst)

    # 2. Tar .zst payload
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        info = tarfile.TarInfo("neu/test/test_output")
        data_bytes = b"golden_row 1.0\n"
        info.size = len(data_bytes)
        tf.addfile(info, io.BytesIO(data_bytes))
    tar_raw = tar_buf.getvalue()
    tar_zst = _compress_zst_bytes(tar_raw)
    tar_sha = hashlib.sha256(tar_zst).hexdigest()
    (src_dir / "mini_tests.tar.zst").write_bytes(tar_zst)

    hashes_dir = tmp_path / "bundle_hashes"
    hashes_dir.mkdir()
    data_sha = hashlib.sha256(data_bytes).hexdigest()
    (hashes_dir / "mini_tests.sha256.tsv").write_text(
        f"# sha256\tsize_bytes\trelpath\n"
        f"{data_sha}\t{len(data_bytes)}\tneu/test/test_output\n",
        encoding="utf-8",
    )

    custom_toml = tmp_path / "bundles.toml"
    custom_toml.write_text(
        f'[release]\nrepo = "joshspeagle/SPYRES"\ntag = "data-v1"\n\n'
        f'[[bundles]]\nname = "mini_helm"\narchive = "mini_helm.bin.zst"\n'
        f'kind = "single_zst"\ntarget_relpath = "helm_table_full.bin"\n'
        f'archive_sha256 = "{single_sha}"\n'
        f"archive_size_bytes = {len(single_zst)}\n"
        f'unpacked_sha256 = "{payload_sha}"\n'
        f"unpacked_size_bytes = {len(payload)}\ntest_only = false\n\n"
        f'[[bundles]]\nname = "mini_tests"\narchive = "mini_tests.tar.zst"\n'
        f'kind = "tar_zst"\ntarget_relpath = "neu"\n'
        f'sentinel_relpaths = ["neu/test/test_output"]\n'
        f'archive_sha256 = "{tar_sha}"\n'
        f"archive_size_bytes = {len(tar_zst)}\n"
        f'unpacked_sha256 = ""\nunpacked_size_bytes = {len(data_bytes)}\n'
        f'manifest_file = "bundle_hashes/mini_tests.sha256.tsv"\n'
        f"test_only = true\n",
        encoding="utf-8",
    )
    orig_loader = fetch.load_bundles_manifest
    monkeypatch.setattr(
        fetch,
        "load_bundles_manifest",
        lambda manifest_path=None: orig_loader(custom_toml),
    )

    rc = cli.main(
        [
            "data",
            "fetch",
            "--data-dir",
            str(data_dest),
            "--mesa-test-dest",
            str(test_dest),
            "--include-test-inputs",
            "--source-dir",
            str(src_dir),
            "--quiet",
        ]
    )
    assert rc == 0
    assert (data_dest / "helm_table_full.bin").read_bytes() == payload
    assert (test_dest / "neu" / "test" / "test_output").is_file()
    assert (
        cli.main(
            [
                "data",
                "status",
                "--dest",
                str(data_dest),
                "--mesa-test-dest",
                str(test_dest),
            ]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "data",
                "verify",
                "--data-dir",
                str(data_dest),
                "--mesa-test-dest",
                str(test_dest),
                "--include-test-inputs",
                "--quiet",
            ]
        )
        == 0
    )
    assert (
        verify.verify_bundles(
            dest=data_dest,
            mesa_test_dest=test_dest,
            include_test_inputs=True,
            manifest_path=custom_toml,
            quiet=True,
        )
        is True
    )
    # Same-size 1-byte mutation in unpacked tar file must fail per-file SHA-256.
    unpacked_file = test_dest / "neu" / "test" / "test_output"
    unpacked_file.write_bytes(b"golden_row 2.0\n")
    assert (
        verify.verify_bundles(
            dest=data_dest,
            mesa_test_dest=test_dest,
            include_test_inputs=True,
            manifest_path=custom_toml,
            quiet=True,
        )
        is False
    )
    unpacked_file.write_bytes(data_bytes)
    assert cli.main(["data", "path", "--data-dir", str(data_dest)]) == 0
    assert (
        cli.main(
            [
                "data",
                "path",
                "--data-dir",
                str(data_dest),
                "--mesa-test-dest",
                str(test_dest),
                "--test-inputs",
            ]
        )
        == 0
    )
    assert cli.main(["--version"]) == 0

    # Corrupt archive SHA-256 must raise ValueError
    bad_src = tmp_path / "bad_staging"
    bad_src.mkdir()
    (bad_src / "mini_helm.bin.zst").write_bytes(single_zst + b"x")
    with pytest.raises(ValueError, match="Archive SHA-256 mismatch"):
        fetch.fetch_bundles(
            dest=tmp_path / "bad_dest",
            source_dir=bad_src,
            quiet=True,
        )


def _write_on_demand_fixture(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Write a staging dir and `bundles.toml` with an on-demand bundle."""
    import hashlib
    import io
    import tarfile

    src_dir = tmp_path / "staging"
    src_dir.mkdir()
    (tmp_path / "bundle_hashes").mkdir()
    blocks = []
    for name, rel, body, od in [
        ("mini_big", "mini_big/a.replay", b"big oracle\n", True),
        ("mini_small", "mini_small/b.dump", b"small\n", False),
    ]:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            info = tarfile.TarInfo(rel)
            info.size = len(body)
            tf.addfile(info, io.BytesIO(body))
        arc = _compress_zst_bytes(buf.getvalue())
        (src_dir / f"{name}.tar.zst").write_bytes(arc)
        (tmp_path / "bundle_hashes" / f"{name}.sha256.tsv").write_text(
            f"# sha256\tsize_bytes\trelpath\n"
            f"{hashlib.sha256(body).hexdigest()}\t{len(body)}\t{rel}\n",
            encoding="utf-8",
        )
        blocks.append(
            f'[[bundles]]\nname = "{name}"\narchive = "{name}.tar.zst"\n'
            f'kind = "tar_zst"\nbundle_root = "data"\n'
            f'target_relpath = "{name}"\n'
            f'sentinel_relpaths = ["{rel}"]\n'
            f'manifest_file = "bundle_hashes/{name}.sha256.tsv"\n'
            f'archive_sha256 = "{hashlib.sha256(arc).hexdigest()}"\n'
            f"archive_size_bytes = {len(arc)}\n"
            f'unpacked_sha256 = ""\nunpacked_size_bytes = {len(body)}\n'
            f"test_only = true\non_demand = {str(od).lower()}\n"
        )
    toml = tmp_path / "bundles.toml"
    toml.write_text(
        '[release]\nrepo = "joshspeagle/SPYRES"\ntag = "data-v1"\n\n'
        + "\n".join(blocks),
        encoding="utf-8",
    )
    return src_dir, toml


def test_on_demand_bundles_are_opt_in_for_selection_fetch_and_verify(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """On-demand bundles are only fetched, verified and listed when named."""
    src_dir, toml = _write_on_demand_fixture(tmp_path)
    orig_loader = fetch.load_bundles_manifest
    monkeypatch.setattr(
        fetch,
        "load_bundles_manifest",
        lambda manifest_path=None: orig_loader(toml),
    )
    bundles = orig_loader(toml)[2]
    by_name = {b.name: b for b in bundles}
    assert by_name["mini_big"].on_demand
    assert not by_name["mini_small"].on_demand

    def chosen(**kw: Any) -> list[str]:
        return [b.name for b in fetch.select_bundles(bundles, **kw)]

    assert chosen() == []
    assert chosen(include_test_inputs=True) == ["mini_small"]
    assert chosen(names=["mini_big"]) == ["mini_big"]
    assert chosen(include_test_inputs=True, names=["mini_big"]) == ["mini_big"]
    with pytest.raises(ValueError, match=r"Unknown bundle.*no_such"):
        fetch.select_bundles(bundles, names=["no_such"])

    dd = tmp_path / "data"
    base = ["data", "fetch", "--data-dir", str(dd), "--quiet"]
    base += ["--source-dir", str(src_dir)]
    assert cli.main([*base, "--include-test-inputs"]) == 0
    assert (dd / "mini_small" / "b.dump").is_file()
    assert not (dd / "mini_big").exists()

    # Default verify neither requires nor reports the absent on-demand bundle.
    vbase = ["data", "verify", "--data-dir", str(dd), "--quiet"]
    assert cli.main([*vbase, "--include-test-inputs"]) == 0
    capsys.readouterr()
    assert cli.main(["data", "status", "--data-dir", str(dd)]) == 0
    out = capsys.readouterr().out
    assert "mini_big" in out and "ABSENT" in out and "--bundle mini_big" in out

    assert cli.main([*vbase, "--bundle", "mini_big"]) == 1
    assert cli.main([*base, "--bundle", "mini_big"]) == 0
    assert (dd / "mini_big" / "a.replay").is_file()
    assert cli.main([*vbase, "--bundle", "mini_big"]) == 0
    # Once installed, its files are expected by the default verification.
    assert cli.main([*vbase, "--include-test-inputs"]) == 0
    assert cli.main(["data", "status", "--data-dir", str(dd)]) == 0
    assert "PRESENT" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        cli.main([*base, "--bundle", "no_such"])
    assert exc.value.code == 2
    assert "Unknown bundle" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main([*vbase, "--bundle", "no_such"])


def _write_xz_fixture(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Write `tar_xz` and `single_xz` on-demand bundles and a `bundles.toml`.

    The tar archive mirrors a verbatim upstream archive: one top-level file
    beside its top directory, both extracted as they are.
    """
    import hashlib
    import io
    import lzma
    import tarfile

    src_dir = tmp_path / "staging"
    src_dir.mkdir()
    hashes = tmp_path / "bundle_hashes"
    hashes.mkdir()
    members = [("._TOP", b"meta\n"), ("TOP/mono/m01.index", b"1 1.0\n")]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for rel, body in members:
            info = tarfile.TarInfo(rel)
            info.size = len(body)
            tf.addfile(info, io.BytesIO(body))
    tar_xz = lzma.compress(buf.getvalue())
    (src_dir / "TOP.tar.xz").write_bytes(tar_xz)
    (hashes / "mini_tar_xz.sha256.tsv").write_text(
        "# sha256\tsize_bytes\trelpath\n"
        + "".join(
            f"{hashlib.sha256(b).hexdigest()}\t{len(b)}\t{r}\n"
            for r, b in members
        ),
        encoding="utf-8",
    )
    grid = b"grid row 1\ngrid row 2\n"
    single_xz = lzma.compress(grid)
    (src_dir / "grid.txt.xz").write_bytes(single_xz)
    grid_sha = hashlib.sha256(grid).hexdigest()
    (hashes / "mini_single_xz.sha256.tsv").write_text(
        f"# sha256\tsize_bytes\trelpath\n{grid_sha}\t{len(grid)}\tgrid.txt\n",
        encoding="utf-8",
    )
    toml = tmp_path / "bundles.toml"
    toml.write_text(
        '[release]\nrepo = "joshspeagle/SPYRES"\ntag = "data-v1"\n\n'
        '[[bundles]]\nname = "mini_tar_xz"\narchive = "TOP.tar.xz"\n'
        'kind = "tar_xz"\nbundle_root = "data"\ntarget_relpath = "TOP"\n'
        'sentinel_relpaths = ["TOP/mono/m01.index"]\n'
        'manifest_file = "bundle_hashes/mini_tar_xz.sha256.tsv"\n'
        f'archive_sha256 = "{hashlib.sha256(tar_xz).hexdigest()}"\n'
        f"archive_size_bytes = {len(tar_xz)}\n"
        'unpacked_sha256 = ""\n'
        f"unpacked_size_bytes = {sum(len(b) for _, b in members)}\n"
        "test_only = false\non_demand = true\n"
        'environment_variable = "MINI_DATA_PATH"\n'
        'environment_relpath = "TOP/mono"\n\n'
        '[[bundles]]\nname = "mini_single_xz"\narchive = "grid.txt.xz"\n'
        'kind = "single_xz"\nbundle_root = "data"\n'
        'target_relpath = "grid.txt"\n'
        'manifest_file = "bundle_hashes/mini_single_xz.sha256.tsv"\n'
        f'archive_sha256 = "{hashlib.sha256(single_xz).hexdigest()}"\n'
        f"archive_size_bytes = {len(single_xz)}\n"
        f'unpacked_sha256 = "{grid_sha}"\n'
        f"unpacked_size_bytes = {len(grid)}\n"
        "test_only = false\non_demand = true\n"
        'environment_variable = "MINI_GRID"\n'
        'environment_relpath = "grid.txt"\n',
        encoding="utf-8",
    )
    return src_dir, toml


def test_xz_bundles_install_verify_and_export_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """`tar_xz` and `single_xz` bundles unpack verbatim, verify per file,
    reject corruption, and map their environment variables once installed.
    """
    src_dir, toml = _write_xz_fixture(tmp_path)
    orig_loader = fetch.load_bundles_manifest
    monkeypatch.setattr(
        fetch,
        "load_bundles_manifest",
        lambda manifest_path=None: orig_loader(toml),
    )
    dd = tmp_path / "data"
    assert fetch.bundle_environment(dd) == {}
    # Neither on-demand bundle is part of a default fetch.
    base = ["data", "fetch", "--data-dir", str(dd), "--quiet"]
    base += ["--source-dir", str(src_dir)]
    assert cli.main([*base, "--include-test-inputs"]) == 0
    assert not (dd / "TOP").exists()

    names = ["--bundle", "mini_tar_xz", "--bundle", "mini_single_xz"]
    assert cli.main([*base, *names]) == 0
    assert (dd / "._TOP").read_bytes() == b"meta\n"
    assert (dd / "TOP/mono/m01.index").read_bytes() == b"1 1.0\n"
    assert (dd / "grid.txt").read_bytes() == b"grid row 1\ngrid row 2\n"
    vbase = ["data", "verify", "--data-dir", str(dd), "--quiet"]
    assert cli.main([*vbase, *names]) == 0
    assert cli.main([*vbase, "--include-test-inputs"]) == 0
    assert fetch.bundle_environment(dd) == {
        "MINI_DATA_PATH": str(dd.resolve() / "TOP/mono"),
        "MINI_GRID": str(dd.resolve() / "grid.txt"),
    }

    (dd / "TOP/mono/m01.index").write_bytes(b"2 2.0\n")
    assert cli.main([*vbase, "--bundle", "mini_tar_xz"]) == 1
    (dd / "grid.txt").write_bytes(b"grid row 1\ngrid row X\n")
    assert cli.main([*vbase, "--bundle", "mini_single_xz"]) == 1

    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "grid.txt.xz").write_bytes(b"not the archive")
    with pytest.raises(ValueError, match="Archive SHA-256 mismatch"):
        fetch.fetch_bundles(
            dest=tmp_path / "data2",
            source_dir=bad,
            quiet=True,
            names=["mini_single_xz"],
        )


def test_open_decompressed_rejects_unknown_kind(tmp_path: pathlib.Path) -> None:
    """An unknown bundle kind is an explicit error."""
    arc = tmp_path / "x.bin"
    arc.write_bytes(b"")
    with pytest.raises(ValueError, match="Unsupported bundle kind"):
        with _archive._open_decompressed(arc, "single_gz"):
            pass


def test_worker_env_exports_bundle_variables_unless_already_set(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Harness workers get the installed bundles' variables; a non-blank
    value the caller set is kept, as upstream reads the caller's environment.
    """
    from spyres.testing.harness import harness_runner

    monkeypatch.setattr(
        fetch,
        "bundle_environment",
        lambda *_a, **_k: {"MESA_OP_MONO_DATA_PATH": "/bundle/mono"},
    )
    var = "MESA_OP_MONO_DATA_PATH"
    monkeypatch.delenv(var, raising=False)
    env = harness_runner._build_worker_env(tmp_path, "strict")
    assert env[var] == "/bundle/mono"
    monkeypatch.setenv(var, "  ")
    env = harness_runner._build_worker_env(tmp_path, "strict")
    assert env[var] == "/bundle/mono"
    monkeypatch.setenv(var, "/user/mono")
    env = harness_runner._build_worker_env(tmp_path, "strict")
    assert env[var] == "/user/mono"


def test_op_mono_bundles_carry_zenodo_doi_licence_and_citation() -> None:
    """The OP mono bundles credit their CC-BY-4.0 Zenodo sources (#286)."""
    _, _, bundles = fetch.load_bundles_manifest()
    by_name = {b.name: b for b in bundles}
    expected = {
        "op_mono_op4stars": "10.5281/zenodo.4390522",
        "op_mono_master_grid": "10.5281/zenodo.6858178",
    }
    for name, doi in expected.items():
        bundle = by_name[name]
        assert bundle.source_doi == doi
        assert bundle.license == "CC-BY-4.0"
        assert doi in bundle.citation


def test_fetch_bundles_empty_data_url_falls_back_to_bundles_toml(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Empty or blank ``SPYRES_DATA_URL`` falls back to ``bundles.toml``."""
    import shutil

    src_dir, toml = _write_xz_fixture(tmp_path)
    orig_loader = fetch.load_bundles_manifest
    monkeypatch.setattr(
        fetch,
        "load_bundles_manifest",
        lambda manifest_path=None: orig_loader(toml),
    )
    seen_urls: list[str] = []

    def _fake_download(url: str, dst: pathlib.Path, expected_size: int) -> None:
        del expected_size
        seen_urls.append(url)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_dir / "grid.txt.xz", dst)

    monkeypatch.setattr(_archive, "_download_archive", _fake_download)

    expected_default = (
        "https://github.com/joshspeagle/SPYRES/"
        "releases/download/data-v1/grid.txt.xz"
    )
    for raw_env, expected_url in [
        ("", expected_default),
        ("   ", expected_default),
        (
            "https://example.org/custom/",
            "https://example.org/custom/grid.txt.xz",
        ),
    ]:
        seen_urls.clear()
        monkeypatch.setenv("SPYRES_DATA_URL", raw_env)
        dest = tmp_path / f"dest_{len(raw_env)}"
        fetch.fetch_bundles(
            dest=dest,
            quiet=True,
            names=["mini_single_xz"],
        )
        assert seen_urls == [expected_url]


def test_resolve_upstream_reference_rejects_unlisted_release(
    tmp_path: pathlib.Path,
) -> None:
    """Unlisted releases raise ValueError without inheriting 26.4.1."""
    del tmp_path
    with pytest.raises(ValueError, match="missing:"):
        fetch.resolve_upstream_reference(mesa_release="26.8.1")

    with pytest.raises(ValueError, match="archive_md5"):
        fetch.resolve_upstream_reference(
            mesa_release="26.8.1",
            git_commit="1234567890abcdef",
            sdk_version="x86_64-linux-26.8.0",
        )

    with pytest.raises(ValueError, match="missing:"):
        fetch.resolve_upstream_reference(git_tag="26.8.1")


def test_resolve_upstream_reference_explicit_and_manifest_release(
    tmp_path: pathlib.Path,
) -> None:
    """Explicit full provenance or [[upstream_releases]] resolves cleanly."""
    explicit = fetch.resolve_upstream_reference(
        mesa_release="26.8.1",
        git_commit="deadbeefcafebabe",
        release_date="2026-08-01",
        zenodo_record="22222222",
        zenodo_doi="10.5281/zenodo.22222222",
        archive_md5="0011223344556677",
        sdk_version="x86_64-linux-26.8.0",
        sdk_zenodo_record="33333333",
        compiler="gfortran 16.1.0",
        math_backend="CRMATH",
    )
    assert explicit.git_tag == "26.8.1"
    assert explicit.version_number == "r26.8.1"
    assert explicit.git_commit == "deadbeefcafebabe"
    assert explicit.zenodo_record == "22222222"
    assert explicit.archive_md5 == "0011223344556677"
    assert explicit.sdk_zenodo_record == "33333333"
    assert explicit.compiler == "gfortran 16.1.0"

    custom_manifest = tmp_path / "bundles.toml"
    custom_manifest.write_text(
        "[upstream_reference]\n"
        'name = "MESA 26.4.1"\n'
        'version_number = "r26.4.1"\n'
        'git_tag = "26.4.1"\n'
        'git_commit = "c8c202662922a22b3efefa824473ad615c623afd"\n'
        'release_date = "2026-04-23"\n'
        'zenodo_record = "19722306"\n'
        'zenodo_doi = "10.5281/zenodo.19722306"\n'
        'archive = "mesa-26.04.1.zip"\n'
        'archive_md5 = "994fd28f38da92efc80e38ca11d8317b"\n'
        'sdk_version = "x86_64-linux-26.6.1"\n'
        'sdk_zenodo_record = "20598423"\n'
        'compiler = "gfortran 15.2.0"\n'
        'math_backend = "CRMATH"\n\n'
        "[release]\n"
        'repo = "joshspeagle/SPYRES"\n'
        'tag = "data-v1"\n\n'
        "[[upstream_releases]]\n"
        'name = "MESA 27.1.0"\n'
        'version_number = "r27.1.0"\n'
        'git_tag = "27.1.0"\n'
        'git_commit = "cafebabe12345678"\n'
        'release_date = "2027-01-15"\n'
        'zenodo_record = "99999999"\n'
        'zenodo_doi = "10.5281/zenodo.99999999"\n'
        'archive = "mesa-27.01.0.tar.xz"\n'
        'archive_md5 = "fedcba9876543210"\n'
        'sdk_version = "x86_64-linux-27.1.0"\n'
        'sdk_zenodo_record = "88888888"\n'
        'compiler = "gfortran 16.0.0"\n'
        'math_backend = "CRMATH"\n',
        encoding="utf-8",
    )
    cfg = fetch.load_release_config(
        custom_manifest, mesa_release="27.1.0", bundle_tag="data-v2"
    )
    assert cfg.upstream.git_commit == "cafebabe12345678"
    assert cfg.upstream.sdk_zenodo_record == "88888888"
    assert cfg.release.tag == "data-v2"
