# SPDX-License-Identifier: GPL-3.0-or-later
"""Validated loader for ``handler = "pkg.mod:factory"`` Python extras specs."""

from __future__ import annotations

import importlib
import inspect
import pathlib
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from spyres.extras.astero import AsteroExtras
from spyres.extras.binary import BinaryExtras
from spyres.extras.star import StarExtras
from spyres.extras.types import SuiteName

ExtrasHandler = StarExtras | BinaryExtras | AsteroExtras

SUITE_BASE_CLASSES: dict[SuiteName, type[ExtrasHandler]] = {
    "star": StarExtras,
    "binary": BinaryExtras,
    "astero": AsteroExtras,
}

# Check ``AsteroExtras`` before ``StarExtras`` because ``AsteroExtras``
# inherits ``StarExtras``.
_INFER_SUITE_ORDER: tuple[SuiteName, ...] = ("astero", "binary", "star")

_REQUIRED_ASTERO_HOOKS: tuple[str, ...] = ("set_param", "set_constraint_value")


class ExtrasError(Exception):
    """Base exception for invalid or unloadable Python extras handlers."""


class ExtrasSpecError(ExtrasError, ValueError):
    """Raised when a ``pkg.mod:factory`` handler specification is malformed."""


class ExtrasImportError(ExtrasError, ImportError):
    """Raised when the module named in a handler spec cannot be imported."""


class ExtrasFactoryError(ExtrasError, AttributeError):
    """Raised when the factory is missing, non-callable, or invalid."""


class ExtrasSuiteMismatchError(ExtrasError, TypeError):
    """Raised when a loaded handler does not match the configured suite."""


class ExtrasSignatureError(ExtrasError, TypeError):
    """Raised when an overridden hook method has an incompatible signature."""


def _is_valid_dotted_path(dotted: str) -> bool:
    """Return ``True`` when ``dotted`` consists of valid Python identifiers."""
    parts = dotted.split(".")
    return all(part.isidentifier() for part in parts)


def parse_handler_spec(spec: str) -> tuple[str, str]:
    """Parse and validate a ``"pkg.mod:factory"`` handler specification.

    Args:
        spec: Handler specification from ``[extras] handler`` in
            ``spyres-config/1``.

    Returns:
        Tuple ``(module_name, factory_name)``.

    Raises:
        ExtrasSpecError: If ``spec`` is empty, lacks exactly one ``:``,
            contains whitespace, or uses invalid Python identifiers.
    """
    if not isinstance(spec, str):
        raise ExtrasSpecError(
            f"handler spec must be a string, got {type(spec).__name__}"
        )
    if spec != spec.strip() or not spec:
        raise ExtrasSpecError(
            f"handler spec must use 'pkg.mod:factory' without surrounding "
            f"whitespace, got {spec!r}"
        )
    if spec.count(":") != 1:
        raise ExtrasSpecError(
            f"handler spec must contain exactly one ':' in 'pkg.mod:factory' "
            f"form, got {spec!r}"
        )
    mod_name, factory_name = spec.split(":", 1)
    if not mod_name or not _is_valid_dotted_path(mod_name):
        raise ExtrasSpecError(
            f"invalid module path {mod_name!r} in handler spec {spec!r}"
        )
    if not factory_name or not _is_valid_dotted_path(factory_name):
        raise ExtrasSpecError(
            f"invalid factory name {factory_name!r} in handler spec {spec!r}"
        )
    return mod_name, factory_name


@contextmanager
def _temporary_search_paths(
    search_paths: Sequence[pathlib.Path | str] | None,
) -> Iterator[None]:
    """Temporarily prepend import search directories to ``sys.path``."""
    if not search_paths:
        yield
        return
    added: list[str] = []
    for raw in reversed(search_paths):
        resolved = str(pathlib.Path(raw).resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
            added.append(resolved)
    try:
        # Refresh finder caches so modules created in the same mtime tick
        # under search_paths are visible immediately.
        importlib.invalidate_caches()
        yield
    finally:
        for entry in added:
            try:
                sys.path.remove(entry)
            except ValueError:
                pass


def _infer_suite(handler: object) -> SuiteName | None:
    """Return the suite name for an instance of a public extras base class."""
    for suite in _INFER_SUITE_ORDER:
        if isinstance(handler, SUITE_BASE_CLASSES[suite]):
            return suite
    return None


def hook_is_active(handler: object, name: str) -> bool:
    """Return ``True`` when hook ``name`` is active on ``handler``.

    Mirrors ``crates/spyres-py`` adapter probing: for instances of
    ``StarExtras``, ``BinaryExtras``, or ``AsteroExtras``, a hook declared on
    the matching base class (including methods inherited by ``AsteroExtras``
    from ``StarExtras``) is active only when overridden on the subclass or
    present in ``handler.__dict__``. Non-subclass duck-typed objects and
    side-channel attributes absent from the base class keep ``hasattr``
    semantics.

    Args:
        handler: Extras handler instance.
        name: Hook or attribute name to probe.

    Returns:
        ``True`` if the adapter should treat ``name`` as active.
    """
    suite = _infer_suite(handler)
    if suite is None:
        return hasattr(handler, name)
    base_cls = SUITE_BASE_CLASSES[suite]
    sentinel = object()
    base_attr = getattr(base_cls, name, sentinel)
    if base_attr is sentinel:
        return hasattr(handler, name)
    inst_dict = getattr(handler, "__dict__", None)
    if isinstance(inst_dict, dict) and name in inst_dict:
        return True
    return getattr(type(handler), name, sentinel) is not base_attr


def _base_hook_methods(base_cls: type[ExtrasHandler]) -> dict[str, object]:
    """Collect public hook callables across ``spyres.extras`` base classes."""
    methods: dict[str, object] = {}
    for cls in reversed(base_cls.__mro__):
        if cls is object:
            continue
        for name, attr in vars(cls).items():
            if name.startswith("_"):
                continue
            if callable(attr):
                methods[name] = attr
    return methods


def _check_hook_signature(
    method_name: str,
    base_fn: object,
    handler: object,
    *,
    spec_label: str,
) -> None:
    """Check that ``handler.<method_name>`` binds the base call shape."""
    bound = getattr(handler, method_name, None)
    if not callable(bound):
        raise ExtrasSignatureError(
            f"{spec_label}: hook '{method_name}' must be callable, got "
            f"{type(bound).__name__}"
        )
    try:
        base_sig = inspect.signature(base_fn)  # type: ignore[arg-type]
        handler_sig = inspect.signature(bound)
    except (TypeError, ValueError) as exc:
        raise ExtrasSignatureError(
            f"{spec_label}: cannot inspect signature of hook "
            f"'{method_name}': {exc}"
        ) from exc

    base_params = [
        p
        for idx, p in enumerate(base_sig.parameters.values())
        if not (idx == 0 and p.name == "self")
    ]
    pos_args: list[object] = []
    kw_args: dict[str, object] = {}
    for param in base_params:
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            pos_args.append(object())
        elif param.kind is inspect.Parameter.KEYWORD_ONLY:
            kw_args[param.name] = object()
    try:
        handler_sig.bind(*pos_args, **kw_args)
    except TypeError as exc:
        raise ExtrasSignatureError(
            f"{spec_label}: hook '{method_name}' has incompatible signature "
            f"{handler_sig}; expected call shape compatible with {base_sig} "
            f"({exc})"
        ) from exc


def validate_handler(
    handler: object,
    *,
    expected_suite: SuiteName | None = None,
    spec_label: str = "<handler>",
    require_astero_callbacks: bool = True,
) -> ExtrasHandler:
    """Validate that an instantiated handler matches its suite and signatures.

    Args:
        handler: Object returned by a handler factory.
        expected_suite: Required suite (``"star"``, ``"binary"``, or
            ``"astero"``), or ``None`` to infer from the base class.
        spec_label: Human-readable spec label used in error messages.
        require_astero_callbacks: If ``True``, require ``AsteroExtras``
            subclasses to override ``set_param`` and ``set_constraint_value``.

    Returns:
        The validated handler instance.

    Raises:
        ExtrasFactoryError: If ``handler`` is not an instance of
            ``StarExtras``, ``BinaryExtras``, or ``AsteroExtras``.
        ExtrasSuiteMismatchError: If ``handler`` belongs to a different suite
            than ``expected_suite``.
        ExtrasSignatureError: If any overridden hook is non-callable, has an
            incompatible signature, or omits required astero callbacks.
    """
    actual_suite = _infer_suite(handler)
    if expected_suite is not None:
        if expected_suite not in SUITE_BASE_CLASSES:
            raise ExtrasSpecError(
                f"unknown expected_suite {expected_suite!r}; expected one of "
                f"{sorted(SUITE_BASE_CLASSES)}"
            )
        expected_cls = SUITE_BASE_CLASSES[expected_suite]
        if actual_suite != expected_suite:
            if actual_suite is not None:
                raise ExtrasSuiteMismatchError(
                    f"{spec_label}: expected a {expected_cls.__name__} "
                    f"handler for suite {expected_suite!r}, got "
                    f"{type(handler).__name__} (suite {actual_suite!r})"
                )
            raise ExtrasFactoryError(
                f"{spec_label}: factory returned {type(handler).__name__}, "
                f"expected an instance of spyres.extras.{expected_cls.__name__}"
            )
        suite = expected_suite
    else:
        if actual_suite is None:
            raise ExtrasFactoryError(
                f"{spec_label}: factory returned {type(handler).__name__}, "
                "expected an instance of StarExtras, BinaryExtras, or "
                "AsteroExtras"
            )
        suite = actual_suite

    base_cls = SUITE_BASE_CLASSES[suite]
    base_methods = _base_hook_methods(base_cls)
    handler_cls = type(handler)
    for name, base_fn in base_methods.items():
        in_instance = (
            isinstance(getattr(handler, "__dict__", None), dict)
            and name in handler.__dict__
        )
        overridden = getattr(handler_cls, name, None) is not base_fn
        if overridden or in_instance:
            _check_hook_signature(name, base_fn, handler, spec_label=spec_label)

    if suite == "astero" and require_astero_callbacks:
        missing = [
            name
            for name in _REQUIRED_ASTERO_HOOKS
            if getattr(handler_cls, name, None) is getattr(AsteroExtras, name)
            and not (
                isinstance(getattr(handler, "__dict__", None), dict)
                and name in handler.__dict__
            )
        ]
        if missing:
            raise ExtrasSignatureError(
                f"{spec_label}: AsteroExtras handler {handler_cls.__name__} "
                f"must override required method(s): {', '.join(missing)}"
            )

    return handler  # type: ignore[return-value]


def load_handler(
    spec: str,
    *,
    expected_suite: SuiteName | None = None,
    search_paths: Sequence[pathlib.Path | str] | None = None,
    require_astero_callbacks: bool = True,
) -> ExtrasHandler:
    """Import, instantiate, and validate a ``"pkg.mod:factory"`` handler.

    Args:
        spec: Handler specification from ``spyres-config/1``
            (``[extras] handler``).
        expected_suite: Expected suite (``"star"``, ``"binary"``, or
            ``"astero"``), or ``None`` to infer from the returned base class.
        search_paths: Optional directories temporarily prepended to
            ``sys.path`` during import (restored after import returns).
        require_astero_callbacks: If ``True``, require ``AsteroExtras``
            subclasses to override ``set_param`` and ``set_constraint_value``.

    Returns:
        Validated ``StarExtras``, ``BinaryExtras``, or ``AsteroExtras``
        instance.

    Raises:
        ExtrasSpecError: Malformed ``spec`` or unknown ``expected_suite``.
        ExtrasImportError: Target module could not be imported.
        ExtrasFactoryError: Missing attribute, non-callable factory, failing
            factory call, or wrong return type.
        ExtrasSuiteMismatchError: Handler suite does not match
            ``expected_suite``.
        ExtrasSignatureError: Incompatible overridden hook signature or
            missing required astero callback.
    """
    mod_name, factory_name = parse_handler_spec(spec)
    with _temporary_search_paths(search_paths):
        try:
            module = importlib.import_module(mod_name)
        except ImportError as exc:
            raise ExtrasImportError(
                f"{spec}: failed to import module {mod_name!r}: {exc}"
            ) from exc

    obj: object = module
    for part in factory_name.split("."):
        if not hasattr(obj, part):
            raise ExtrasFactoryError(
                f"{spec}: module {mod_name!r} has no attribute "
                f"{factory_name!r} (missing {part!r})"
            )
        obj = getattr(obj, part)

    if not callable(obj):
        raise ExtrasFactoryError(
            f"{spec}: attribute {factory_name!r} is not callable "
            f"(got {type(obj).__name__})"
        )

    try:
        handler = obj()
    except Exception as exc:
        raise ExtrasFactoryError(
            f"{spec}: factory {factory_name!r} raised "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    return validate_handler(
        handler,
        expected_suite=expected_suite,
        spec_label=spec,
        require_astero_callbacks=require_astero_callbacks,
    )
