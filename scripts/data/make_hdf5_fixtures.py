# SPDX-License-Identifier: GPL-3.0-or-later
"""Write the h5py fixtures for the spyres-hdf5 reader tests.

Each file exercises one family of HDF5 format features. The expected
values are not computed here: the MESA 26.4.1 ``hdf5io_t`` oracle
(``benchmarks/fortran_mesa/hdf5io_oracles``) reads every fixture with the
MESA SDK's libhdf5 and writes them, and ``layout.json`` (written here)
records only how each file was made.

Usage (from the repository root)::

    python scripts/data/make_hdf5_fixtures.py crates/spyres-hdf5/tests/data
"""

from __future__ import annotations

import json
import pathlib
import sys

import h5py
import numpy as np

RNG = np.random.default_rng(20261210)


def values(shape: tuple[int, ...], dtype: str) -> np.ndarray:
    """Deterministic test values of a given shape and dtype."""
    n = int(np.prod(shape)) if shape else 1
    if np.dtype(dtype).kind == "f":
        v = RNG.standard_normal(n) * 10.0 ** RNG.integers(-30, 30, n)
        v = v.astype(dtype)
        if n > 6:
            v[:6] = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0], dtype)
    else:
        native = np.dtype(dtype).newbyteorder("=")
        info = np.iinfo(native)
        v = RNG.integers(info.min, info.max, n, dtype=native, endpoint=True)
        v = v.astype(dtype)
    return v.reshape(shape)


def earliest(path: pathlib.Path) -> None:
    """Superblock 0, symbol-table groups, the layouts MESA's files use."""
    with h5py.File(path, "w", libver="earliest") as f:
        f.attrs["title"] = np.bytes_("earliest layout fixture")
        f.attrs["n_int"] = np.int32(42)
        f.attrs["x_dbl"] = np.float64(1.5)
        f.attrs["vec"] = np.arange(5, dtype=np.float64)
        g = f.create_group("rxn_b")
        f.create_group("rxn_a")
        g.attrs["label"] = "variable-length string"
        g.create_dataset("contig_f64", data=values((7, 5), "<f8"))
        g.create_dataset(
            "chunk_gzip_f64",
            data=values((152, 39), "<f8"),
            chunks=(76, 20),
            compression="gzip",
            compression_opts=2,
        )
        g.create_dataset("contig_f32", data=values((11,), "<f4"))
        g.create_dataset("contig_i32", data=values((3, 4), "<i4"))
        g.create_dataset("scalar_f64", data=np.float64(2.718281828459045))
        g.create_dataset(
            "chunk_shuffle_f32",
            data=values((33, 17), "<f4"),
            chunks=(8, 8),
            shuffle=True,
            compression="gzip",
        )
        g.create_dataset(
            "chunk_fletcher_i64",
            data=values((50,), "<i8"),
            chunks=(16,),
            fletcher32=True,
        )
        g.create_dataset("be_f64", data=values((9,), ">f8"))
        g.create_dataset("be_i32", data=values((9,), ">i4"))
        g.create_dataset("u16", data=values((6,), "<u2"))
        g.create_dataset("f16", data=values((8,), "<f2"))
        g.create_dataset(
            "fixed_str", data=np.array([b"ab", b"cdef", b""], dtype="S6")
        )
        d = g.create_dataset(
            "fill_unwritten", shape=(10, 10), dtype="<f8", chunks=(4, 4),
            fillvalue=-7.25,
        )
        d[0:4, 0:4] = 1.0
        cplx = np.zeros(4, dtype=[("re", "<f8"), ("im", "<f8")])
        cplx["re"] = [1.0, 2.0, 3.0, 4.0]
        cplx["im"] = [-1.0, 0.5, 0.0, 9.0]
        g.create_dataset("complex", data=cplx)
        g["soft"] = h5py.SoftLink("/rxn_b/contig_f64")


def latest(path: pathlib.Path) -> None:
    """Superblock 3, new-style groups, version 4 layouts and indices

    (format bounded at HDF5 1.14 so the MESA SDK library can read it).
    """
    with h5py.File(path, "w", libver=("v114", "v114")) as f:
        f.attrs["version"] = np.int32(3)
        # Dense attribute storage (more than 8 attributes).
        for k in range(12):
            f.attrs[f"a{k:02d}"] = np.float64(k) / 3.0
        compact = f.create_group("compact")
        for k in range(3):
            compact.create_dataset(f"d{k}", data=np.arange(k + 1, dtype="<i4"))
        dense = f.create_group("dense")
        for k in range(20):
            dense.create_group(f"g{k:02d}")
        # Single chunk, filtered single chunk.
        f.create_dataset("single", data=values((6, 6), "<f8"), chunks=(6, 6))
        f.create_dataset(
            "single_gzip", data=values((6, 6), "<f8"), chunks=(6, 6),
            compression="gzip",
        )
        # Implicit index: early allocation, fixed size, no filters.
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((4, 3))
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
        space = h5py.h5s.create_simple((10, 7))
        did = h5py.h5d.create(
            f.id, b"implicit", h5py.h5t.IEEE_F64LE, space, dcpl=dcpl
        )
        imp = h5py.Dataset(did)
        imp[...] = values((10, 7), "<f8")
        # Fixed array, unpaged and paged (more than 1024 chunks).
        f.create_dataset("farray", data=values((30, 20), "<f8"), chunks=(7, 6))
        f.create_dataset(
            "farray_paged", data=values((2100,), "<i4"), chunks=(2,),
            compression="gzip",
        )
        # Extensible array (one unlimited dimension), with super blocks.
        f.create_dataset(
            "earray", data=values((3, 900), "<f8"), chunks=(2, 3),
            maxshape=(3, None),
        )
        f.create_dataset(
            "earray_dim0", data=values((700, 4), "<f4"), chunks=(5, 4),
            maxshape=(None, 4), compression="gzip", shuffle=True,
        )
        # Version 2 B-tree index (two unlimited dimensions).
        f.create_dataset(
            "bt2", data=values((40, 30), "<f8"), chunks=(6, 7),
            maxshape=(None, None),
        )
        f.create_dataset(
            "bt2_gzip", data=values((40, 30), "<i8"), chunks=(6, 7),
            maxshape=(None, None), compression="gzip",
        )
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_layout(h5py.h5d.COMPACT)
        space = h5py.h5s.create_simple((6,))
        did = h5py.h5d.create(
            f.id, b"compact_layout", h5py.h5t.STD_I16LE, space, dcpl=dcpl
        )
        h5py.Dataset(did)[...] = np.arange(6, dtype="<i2")
        f["vlen"] = np.array(["one", "two", ""], dtype=h5py.string_dtype())


def filters(path: pathlib.Path) -> None:
    """The scaleoffset filter (h5py has no nbit or partial-chunk options)."""
    with h5py.File(path, "w", libver="earliest") as f:
        f.create_dataset(
            "so_int", data=np.arange(40, dtype="<i4") * 7 - 100,
            chunks=(16,), scaleoffset=0,
        )
        f.create_dataset(
            "so_f64", data=np.linspace(-3.0, 4.0, 30), chunks=(10,),
            scaleoffset=3,
        )


def userblock(path: pathlib.Path) -> None:
    """A 512-byte user block before the superblock."""
    with h5py.File(path, "w", libver="earliest", userblock_size=512) as f:
        f.create_dataset("x", data=np.arange(4, dtype="<f8"))


def elink(path: pathlib.Path) -> None:
    """External links into the other fixtures, resolved by file search."""
    with h5py.File(path, "w", libver="earliest") as f:
        f["ext_x"] = h5py.ExternalLink("userblock.h5", "/x")
        g = f.create_group("g")
        g["ext_grp"] = h5py.ExternalLink("earliest.h5", "/rxn_b")


def main() -> None:
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    makers = {
        "earliest.h5": earliest,
        "latest.h5": latest,
        "filters.h5": filters,
        "userblock.h5": userblock,
        "elink.h5": elink,
    }
    for name, fn in makers.items():
        fn(out / name)
    (out / "layout.json").write_text(
        json.dumps(
            {
                "h5py": h5py.version.version,
                "hdf5": h5py.version.hdf5_version,
                "files": sorted(makers),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
