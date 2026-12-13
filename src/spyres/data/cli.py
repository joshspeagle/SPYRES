# SPDX-License-Identifier: GPL-3.0-or-later
"""CLI entry point for ``spyres data`` and standalone bundle scripts."""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spyres.data import fetch, verify
elif __package__:
    from spyres.data import fetch, verify
else:
    _data_dir = str(pathlib.Path(__file__).resolve().parent)
    if _data_dir not in sys.path:
        sys.path.insert(0, _data_dir)
    import fetch
    import verify


def _add_dir_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--dest",
        "--data-dir",
        dest="dest",
        type=pathlib.Path,
        default=None,
        help=(
            "Physics data directory ($SPYRES_DATA_DIR or ~/.cache/spyres/data)."
        ),
    )
    p.add_argument(
        "--mesa-test-dest",
        type=pathlib.Path,
        default=None,
        help="Upstream MESA test inputs directory.",
    )


def build_parser(
    prog: str = "spyres data",
) -> argparse.ArgumentParser:
    """Construct the ``argparse.ArgumentParser`` for ``spyres data``."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Manage SHA-256-verified SPYRES physics & test bundles.",
    )
    sub = parser.add_subparsers(dest="subcommand")

    p_fetch = sub.add_parser(
        "fetch",
        help="Download, SHA-256-verify, and unpack data-v1 bundles.",
    )
    _add_dir_args(p_fetch)
    p_fetch.add_argument(
        "--include-test-inputs",
        action="store_true",
        help=(
            "Also fetch and unpack MESA 26.4.1 test-input, history, and "
            "module-hex bundles."
        ),
    )
    p_fetch.add_argument(
        "--bundle",
        action="append",
        dest="bundle",
        metavar="NAME",
        default=None,
        help=(
            "Fetch only this bundle (repeatable), including opt-in "
            "on-demand bundles such as mesa_replay. Replaces the default "
            "selection."
        ),
    )
    p_fetch.add_argument(
        "--source-dir",
        type=pathlib.Path,
        default=None,
        help="Optional local directory containing release archives.",
    )
    p_fetch.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress messages.",
    )

    p_status = sub.add_parser(
        "status",
        help="Report installation status of all data-v1 bundles.",
    )
    _add_dir_args(p_status)

    p_verify = sub.add_parser(
        "verify",
        help="Verify stamps, sentinel files, byte sizes, and unpacked SHA-256.",
    )
    _add_dir_args(p_verify)
    p_verify.add_argument(
        "--include-test-inputs",
        action="store_true",
        help="Also verify MESA 26.4.1 test-input, history, and hex bundles.",
    )
    p_verify.add_argument(
        "--bundle",
        action="append",
        dest="bundle",
        metavar="NAME",
        default=None,
        help=(
            "Verify only this bundle (repeatable), including opt-in "
            "on-demand bundles such as mesa_replay."
        ),
    )
    p_verify.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-bundle verification lines.",
    )

    p_path = sub.add_parser(
        "path",
        help="Print the resolved physics data (or --test-inputs) directory.",
    )
    _add_dir_args(p_path)
    p_path.add_argument(
        "--test-inputs",
        action="store_true",
        help="Print the resolved MESA test inputs directory instead.",
    )

    p_clean = sub.add_parser(
        "clean-cache",
        help="Remove runtime derived caches and optional legacy data caches.",
    )
    _add_dir_args(p_clean)
    p_clean.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=None,
        help="Runtime derived-cache root to remove ($SPYRES_CACHE_DIR/v1).",
    )
    p_clean.add_argument(
        "--purge-legacy-in-data",
        action="store_true",
        help=(
            "Also remove legacy eos_4d_slices/, ionization_full.bin, and "
            "aesopus_section.bin inside SPYRES_DATA_DIR."
        ),
    )
    p_clean.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress removal lines.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``python -m spyres.data``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "bundle", None):
        try:
            fetch.select_bundles(
                fetch.load_bundles_manifest()[2], names=args.bundle
            )
        except ValueError as exc:
            parser.error(str(exc))
    if args.subcommand == "fetch":
        fetch.fetch_bundles(
            dest=args.dest,
            include_test_inputs=bool(args.include_test_inputs),
            mesa_test_dest=args.mesa_test_dest,
            source_dir=args.source_dir,
            quiet=bool(args.quiet),
            names=args.bundle,
        )
        return 0
    if args.subcommand == "status":
        data_root = fetch.resolve_data_dir(args.dest)
        test_root = fetch.resolve_mesa_test_inputs_dir(
            args.mesa_test_dest, data_dir=data_root
        )
        _, tag, bundles = fetch.load_bundles_manifest()
        try:
            ref = fetch.load_upstream_reference()
            print(f"Upstream ref:    {ref.summary_line()}")
        except (KeyError, OSError):
            pass
        print(f"Release tag:     {tag}")
        print(f"Data directory:  {data_root}")
        c_root = fetch.resolve_cache_dir()
        print(
            f"Cache directory: {c_root if c_root is not None else '(disabled)'}"
        )
        print(f"Test inputs dir: {test_root}")
        print(
            "Histories dir:   "
            f"{fetch.resolve_mesa_histories_dir(data_dir=data_root)}"
        )
        print(
            "Artifacts dir:   "
            f"{fetch.resolve_mesa_artifacts_dir(data_dir=data_root)}"
        )
        print(
            "Module hex dir:  "
            f"{fetch.resolve_mesa_module_hex_dir(data_dir=data_root)}"
        )
        for b in bundles:
            root = fetch._resolve_bundle_target_root(b, data_root, test_root)
            ready = verify.is_bundle_ready(root, b)
            if b.on_demand:
                state = "PRESENT" if ready else "ABSENT"
                kind_tag = (
                    f" [optional, on demand: "
                    f"spyres data fetch --bundle {b.name}]"
                )
            else:
                state = "READY" if ready else "MISSING"
                kind_tag = " [test-only]" if b.test_only else ""
            print(f"  - {b.name:18s} {state:8s} ({b.archive}){kind_tag}")
        return 0
    if args.subcommand == "verify":
        ok = verify.verify_bundles(
            dest=args.dest,
            include_test_inputs=bool(args.include_test_inputs),
            mesa_test_dest=args.mesa_test_dest,
            quiet=bool(args.quiet),
            names=args.bundle,
        )
        return 0 if ok else 1
    if args.subcommand == "path":
        data_root = fetch.resolve_data_dir(args.dest)
        if args.test_inputs:
            print(
                fetch.resolve_mesa_test_inputs_dir(
                    args.mesa_test_dest, data_dir=data_root
                )
            )
        else:
            print(data_root)
        return 0
    if args.subcommand == "clean-cache":
        verify.clean_runtime_cache(
            cache_dir=args.cache_dir,
            data_dir=args.dest,
            purge_legacy_in_data=bool(args.purge_legacy_in_data),
            quiet=bool(args.quiet),
        )
        return 0
    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
