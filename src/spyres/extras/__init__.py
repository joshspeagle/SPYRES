# SPDX-License-Identifier: GPL-3.0-or-later
"""Public Python extras base classes and handler loader (``#2003``).

Provides one base class per suite (:class:`StarExtras`, :class:`BinaryExtras`,
:class:`AsteroExtras`), the read-only :class:`FieldReadable` view protocol
(``s.get(name)`` / ``b.get(name)`` from ``#1832``), the ``hooks.toml`` method
mapping (:data:`HOOK_REGISTRY`), and the fail-closed ``"pkg.mod:factory"``
loader (:func:`load_handler`).

Aligned with the frozen Rust extras traits (``#1833``, ``c197de63c``) and
``spyres-config/1`` intake (``#1827``, ``ca227656d``). Runtime wiring in
``spyres run`` (``#1828``), migration of ``tests/case_extras/`` onto these
base classes, ``hooks.toml`` ``python_name`` population (after ``#2056``),
and the negative-control gate follow in subsequent PRs under ``#2003``.
"""

from __future__ import annotations

from spyres.extras import astero, binary, loader, registry, star, types

AsteroExtras = astero.AsteroExtras
BinaryExtras = binary.BinaryExtras
ExtrasError = loader.ExtrasError
ExtrasFactoryError = loader.ExtrasFactoryError
ExtrasHandler = loader.ExtrasHandler
ExtrasImportError = loader.ExtrasImportError
ExtrasSignatureError = loader.ExtrasSignatureError
ExtrasSpecError = loader.ExtrasSpecError
ExtrasSuiteMismatchError = loader.ExtrasSuiteMismatchError
FieldReadable = types.FieldReadable
HOOK_REGISTRY = registry.HOOK_REGISTRY
SUITE_BASE_CLASSES = loader.SUITE_BASE_CLASSES
StarExtras = star.StarExtras
hook_is_active = loader.hook_is_active
load_handler = loader.load_handler
parse_handler_spec = loader.parse_handler_spec
validate_handler = loader.validate_handler

__all__ = [
    "HOOK_REGISTRY",
    "SUITE_BASE_CLASSES",
    "AsteroExtras",
    "BinaryExtras",
    "ExtrasError",
    "ExtrasFactoryError",
    "ExtrasHandler",
    "ExtrasImportError",
    "ExtrasSignatureError",
    "ExtrasSpecError",
    "ExtrasSuiteMismatchError",
    "FieldReadable",
    "StarExtras",
    "hook_is_active",
    "load_handler",
    "parse_handler_spec",
    "validate_handler",
]
