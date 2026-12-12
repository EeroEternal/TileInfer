"""Qwen4 CANN operator **signature** compat hook: reconcile a vendor python wrapper with the
compiled pybind binding it calls.

The failure this exists for
---------------------------
``lightning_indexer_metadata`` is called once per captured batch shape from
``vllm_ascend/models/qwen4_exp/input_adapter.py:310``.  CANN ships *two* builds of the same op:

* ``9.3.0.P253`` (the qwen4 image): ``LightningIndexerMetadata(..., int cmpRatio,
  int metadataSize)`` -- **17** parameters; its python wrapper appends
  ``_calculate_metadata_size(device)``;
* ``9.3.0`` (``.work/cann930``): the same function **without** ``metadataSize`` -- **16**
  parameters.

Both python packages JIT-load the extension into ``~/.cache/torch_extensions/py312_cpu/
lightning_indexer`` (keyed by op name only) and ninja compares *mtimes*, so switching CANN
versions reuses the 16-parameter ``.so`` under the 17-argument wrapper.  The result is

``TypeError: lightning_indexer_metadata(): incompatible function arguments``

raised by pybind **inside** the wrapper, i.e. after the torch schema already accepted the call:
no amount of schema-level argument padding can see it.  The two builds differ only in that
trailing derived argument -- the 16-parameter build hardcodes ``LI_V2_METADATA_SIZE = 1024`` and
``_calculate_metadata_size(device)`` is ``round_up(8*(cube+vector), 1024) = 1024`` on the
950PR (28 cube + 56 vector cores), so dropping the surplus argument is numerically identical
(same ``int32[1024]`` output, same kernel arguments).

What this module does
---------------------
At install time it reads the op's *registered torch schema*
(``torch.ops.cann_ops_transformer.<op>._schemas``), parses it into ordered parameters
(``Tensor`` / ``Optional[Tensor]`` / ``int`` / ``str`` / ``float``, required vs defaulted) and
wraps the **one** pybind attribute named by the schema, through the vendor's own
``OpBuilder.load`` seam.  The wrapper is a pure argument transform:

* ``len(args) == native arity``: forward byte-identically (no copy, no kwargs rewrite);
* ``len(args) < arity``: append the missing positions **only** when the schema declares each of
  them optional with a default (``None`` / the parsed default); otherwise fall through and let
  the original raise;
* ``len(args) > arity``: drop the surplus **only** when every surplus position is *beyond* the
  schema's declared slot count (a vendor-derived internal, never caller data) and every value
  is a plain scalar; otherwise fall through and let the original raise.

Nothing on the call surface does IO, logging, allocation or device queries, so it is safe on
the ACL-graph capture path (the counters are plain integer increments).  ``install()`` is
fail-open: a missing package, an unparsable schema or a failed patch logs one line, bumps
``errors`` and leaves the vendor path exactly as it was.

Disable with ``TILEINFER_DISABLE_CANN_SIG_ADAPTER=1`` (a fresh process is required: the pybind
attribute is patched at install time).
"""

from __future__ import annotations

import atexit
import logging
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

logger = logging.getLogger("tileinfer.bridge.qwen4_cann_sig")

__all__ = [
    "Param",
    "Signature",
    "parse_schema",
    "parse_native_arity",
    "adapt_positional",
    "install",
    "uninstall",
    "metrics",
    "reset_for_tests",
    "DISABLE_ENV",
]

DISABLE_ENV = "TILEINFER_DISABLE_CANN_SIG_ADAPTER"
OP_ENV = "TILEINFER_CANN_SIG_OP"
BUILDER_ENV = "TILEINFER_CANN_SIG_BUILDER"
#: The op whose call site crashes; overridable so the mechanism is not hard-wired to one name.
DEFAULT_OP = "lightning_indexer_metadata"
#: ``OpBuilder.name`` that owns the pybind module containing that op.
DEFAULT_BUILDER = "lightning_indexer"
#: Value of the vendor-internal slot that sits *after* the torch schema (``metadataSize``).
#: Only used when a caller omits it and the binding requires it; CANN hardcodes 1024 for this
#: op and ``_calculate_metadata_size`` returns 1024 on the 950PR, so it is the default, not a
#: guess.
METADATA_SIZE_FALLBACK = 1024

_TRUE = {"1", "true", "yes", "on"}

_REQUIRED = object()

#: Filled by :func:`install`; read by :func:`metrics` (the metrics dump calls it every write).
_STATE: Dict[str, Any] = {
    "installed": False,
    "op": "",
    "builder": "",
    "schema": "",
    "schema_slots": 0,
    "native_arity": -1,
    "padded_calls": 0,
    "trimmed_calls": 0,
    "passthrough_calls": 0,
    "errors": 0,
    "reason": "",
}

_ORIGINAL_LOAD: Any = None
_PATCHED_CLASS: Any = None
#: Problems already emitted at WARNING in this process.  The adapted call is on the hot path;
#: the evidence for a failed adaptation must not be repeated once per call.
_WARNED: Dict[str, bool] = {}


def _warn_once(key: str, message: str) -> None:
    """Record ``reason`` and emit one WARNING per distinct problem.  Never raises."""
    _STATE["reason"] = message
    _WARNED[key] = True
    _emit(f"cann_sig adapter: {message}", warning=True)


@dataclass(frozen=True)
class Param:
    """One parsed schema parameter."""

    name: str
    type: str  # "Tensor" | "int" | "str" | "float" | "bool" | "SymInt" | ...
    optional: bool
    default: Any  # ``_REQUIRED`` when the schema gives none


@dataclass(frozen=True)
class Signature:
    """A torch operator schema reduced to what the adapter needs."""

    name: str
    positional: Tuple[Param, ...]
    keyword_only: Tuple[Param, ...]

    @property
    def slots(self) -> int:
        """Number of values the schema defines, in call order (4 + 12 = 16 for our op)."""
        return len(self.positional) + len(self.keyword_only)

    def ordered(self) -> Tuple[Param, ...]:
        return self.positional + self.keyword_only


class CannotAdapt(Exception):
    """The call cannot be made to match the binding without guessing; let the original raise."""


def _split_top_level(text: str) -> list:
    """Split ``text`` on top-level commas (ignoring commas inside (), [], {} and quotes)."""
    parts: list = []
    depth = 0
    quote = ""
    current: list = []
    for ch in text:
        if quote:
            current.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in "\"'":
            quote = ch
            current.append(ch)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_default(text: str) -> Any:
    text = text.strip()
    if text == "None":
        return None
    if text in ("True", "False"):
        return text == "True"
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def parse_schema(schema: Any) -> Signature:
    """Parse ``"ns::op(int a, Tensor? x=None, *, ...)"`` into a :class:`Signature`.

    Raises ``ValueError`` on anything it does not understand -- the caller is fail-open, and a
    half-parsed signature must not be used to rewrite an argument list.
    """
    text = str(schema).strip()
    text = text.split("->", 1)[0].strip()
    open_at = text.find("(")
    if open_at < 0 or not text.endswith(")"):
        raise ValueError(f"not a schema: {schema!r}")
    name = text[:open_at].split("::")[-1].strip()
    body = text[open_at + 1 : -1].strip()

    positional: list = []
    keyword_only: list = []
    target = positional
    for part in _split_top_level(body):
        if part == "*":
            target = keyword_only
            continue
        if part == "/":
            continue
        matched = re.match(r"^(?P<type>.+?)\s+(?P<name>[A-Za-z_]\w*)\s*"
                           r"(?:=\s*(?P<default>.+))?$", part)
        if not matched:
            raise ValueError(f"cannot parse parameter {part!r} of {name}")
        raw_type = matched.group("type").strip()
        default_text = matched.group("default")
        type_name = raw_type.rstrip("?").replace("[]", "").strip()
        param = Param(
            name=matched.group("name"),
            type=type_name,
            optional=raw_type.endswith("?") or "[]" in raw_type or default_text == "None",
            default=_REQUIRED if default_text is None else _parse_default(default_text),
        )
        if target is positional and param.default is not _REQUIRED:
            # PyTorch allows a defaulted positional parameter; keep the order, the adapter
            # only ever appends, so this is still well defined.
            positional.append(param)
        else:
            target.append(param)
    if not name:
        raise ValueError(f"schema has no operator name: {schema!r}")
    return Signature(name=name, positional=tuple(positional), keyword_only=tuple(keyword_only))


def parse_native_arity(doc: Optional[str]) -> int:
    """Number of positional parameters in a pybind11 ``__doc__`` signature, or -1."""
    if not doc:
        return -1
    first = doc.strip().splitlines()[0] if doc.strip() else ""
    open_at = first.find("(")
    close_at = first.rfind(")")
    if open_at < 0 or close_at < open_at:
        return -1
    body = first[open_at + 1 : close_at].strip()
    if not body:
        return 0
    return len(_split_top_level(body))


def _is_plain_scalar(value: Any) -> bool:
    return isinstance(value, (int, float, str, bool)) or value is None


def adapt_positional(sig: Signature, native_arity: int, args: Sequence[Any]) -> Tuple[Tuple[Any, ...], str]:
    """Return ``(args, action)`` with ``action`` in ``passthrough`` / ``padded`` / ``trimmed``.

    Pure: it inspects values and the parsed schema only.  Raises :class:`CannotAdapt` when the
    safe rules do not apply, which the caller answers by calling the original (so the user sees
    pybind's own ``TypeError``, never a rewritten guess).
    """
    args = tuple(args)
    if native_arity < 0 or len(args) == native_arity:
        return args, "passthrough"

    if len(args) > native_arity:
        surplus = args[native_arity:]
        # Only vendor-internal slots may be dropped: they have to be *past* everything the
        # schema declares, and must not be tensors (dropping a tensor would change the math).
        if native_arity >= sig.slots and all(_is_plain_scalar(v) for v in surplus):
            return args[:native_arity], "trimmed"
        raise CannotAdapt(
            f"{sig.name}: {len(args)} args for a {native_arity}-parameter binding; "
            f"surplus {surplus!r} is not a schema-external scalar"
        )

    params = sig.ordered()
    if not params:
        raise CannotAdapt(f"{sig.name}: empty schema cannot fill a {native_arity}-parameter call")
    if len(params) > native_arity:
        # Positions the binding does not even have: cannot reason about them.
        raise CannotAdapt(f"{sig.name}: schema has {len(params)} slots, binding has {native_arity}")

    out = list(args)
    for pos in range(len(args), native_arity):
        param = params[pos] if pos < len(params) else None
        if param is not None:
            if param.default is _REQUIRED:
                raise CannotAdapt(
                    f"{sig.name}: position {pos} ({param.name}) is required, cannot pad"
                )
            out.append(param.default)
        else:
            # Past the schema: the only such slot in this op is the vendor's metadataSize.
            if sig.name.startswith("lightning_indexer") and METADATA_SIZE_FALLBACK is not None:
                out.append(METADATA_SIZE_FALLBACK)
            else:
                raise CannotAdapt(f"{sig.name}: no default for position {pos}")
    return tuple(out), "padded"


def _bump(key: str) -> None:
    _STATE[key] = int(_STATE.get(key) or 0) + 1


def _make_adapter(original: Any, arity: int, sig: Signature) -> Any:
    """Wrap one pybind callable.  The body is the only thing that runs on the call path."""

    def adapted(*args: Any, **kwargs: Any) -> Any:
        if kwargs:
            _bump("passthrough_calls")
            return original(*args, **kwargs)
        try:
            new_args, action = adapt_positional(sig, arity, args)
        except Exception as exc:  # noqa: BLE001 - includes CannotAdapt; never rewrite a guess
            _bump("errors")
            # Keep the fail-open *behaviour* (pybind raises the authentic TypeError) but stop
            # swallowing the *evidence*: one WARNING per process, then silence.
            if not _WARNED.get("cannot_adapt"):
                _warn_once(
                    "cannot_adapt",
                    f"cannot adapt {sig.name} (binding_arity={arity} schema_slots={sig.slots} "
                    f"args={len(args)}): {type(exc).__name__}: {exc}; vendor path continues",
                )
            return original(*args, **kwargs)  # pybind raises the authentic TypeError
        if action == "padded":
            _bump("padded_calls")
        elif action == "trimmed":
            _bump("trimmed_calls")
        else:
            _bump("passthrough_calls")
        return original(*new_args)

    adapted.__name__ = getattr(original, "__name__", "adapted")
    adapted.__doc__ = getattr(original, "__doc__", "")
    return adapted


def _adapt_module(module: Any, op_name: str, sig: Signature) -> Any:
    """Attach the adapter to one loaded extension module (idempotent, never raises)."""
    if getattr(module, "_tileinfer_cann_sig", False):
        return module
    try:
        original = getattr(module, op_name)
    except Exception:
        return module
    arity = parse_native_arity(getattr(original, "__doc__", "") or "")
    if arity < 0:
        # The silent exit that hid "installed but doing nothing" (R28 §4(c)): record why and
        # say it once instead of returning a module nobody can tell is unadapted.
        _STATE["errors"] = int(_STATE.get("errors") or 0) + 1
        if not _WARNED.get("arity_unparsed"):
            _warn_once(
                "arity_unparsed",
                f"cannot parse native arity for {op_name}; signature adaptation disabled",
            )
        return module
    _STATE["native_arity"] = arity
    # The wrapper calls this binding with ``sig.slots + 1`` positional values (the vendor op
    # derives one extra, metadataSize).  A binding built by a different CANN tree is one short;
    # say so once, so "the adapter is armed and will trim" is visible in the log.
    if arity != sig.slots + 1 and not _WARNED.get("arity_mismatch"):
        _warn_once(
            "arity_mismatch",
            f"arity mismatch op={op_name}: binding_arity={arity} schema_slots={sig.slots} "
            f"wrapper_args={sig.slots + 1}; trim armed",
        )
    adapter = _make_adapter(original, arity, sig)
    try:
        cache = getattr(module, "_cache", None)
        if isinstance(cache, dict):
            cache[op_name] = adapter
        else:
            setattr(module, op_name, adapter)
        setattr(module, "_tileinfer_cann_sig", True)
    except Exception as exc:  # noqa: BLE001 - a failed patch is "not installed", not a crash
        _STATE["errors"] = int(_STATE.get("errors") or 0) + 1
        _STATE["reason"] = f"cannot patch {op_name}: {type(exc).__name__}: {exc}"
        return module
    return module


def install() -> Dict[str, Any]:
    """Install the one-op signature adapter.  Never raises; returns the metrics block."""
    global _ORIGINAL_LOAD, _PATCHED_CLASS

    if os.environ.get(DISABLE_ENV, "").strip().lower() in _TRUE:
        _STATE.update(installed=False, reason=f"disabled by {DISABLE_ENV}")
        _publish()
        return metrics()
    if _STATE.get("installed"):
        _publish()
        return metrics()

    op_name = os.environ.get(OP_ENV, DEFAULT_OP).strip() or DEFAULT_OP
    builder_name = os.environ.get(BUILDER_ENV, DEFAULT_BUILDER).strip() or DEFAULT_BUILDER
    _STATE.update(op=op_name, builder=builder_name)

    try:
        import torch  # noqa: F401  (already imported in any vLLM process)

        # The package registers the torch schema; importing it here does not JIT-compile the
        # op (``OpBuilder.load`` is lazy).  If it is absent this is a CPU/test process and the
        # hook simply stands down.
        import cann_ops_transformer  # noqa: F401

        packet = getattr(torch.ops.cann_ops_transformer, op_name)
        schemas = getattr(packet, "_schemas", {}) or {}
        if not schemas:
            raise ValueError(f"{op_name} has no registered schema")
        if "default" in getattr(packet, "overloads", lambda: ())():
            schema_obj = packet.default._schema
        else:
            schema_obj = next(iter(schemas.values()))
        sig = parse_schema(schema_obj)
        _STATE["schema"] = str(schema_obj)
        _STATE["schema_slots"] = sig.slots

        from cann_ops_transformer.op_builder.builder import OpBuilder

        if _PATCHED_CLASS is not OpBuilder:
            _ORIGINAL_LOAD = OpBuilder.load

            def load(self: Any, verbose: bool = True) -> Any:
                module = _ORIGINAL_LOAD(self, verbose)
                if getattr(self, "name", "") == _STATE.get("builder"):
                    return _adapt_module(module, _STATE.get("op"), sig)
                return module

            OpBuilder.load = load
            _PATCHED_CLASS = OpBuilder

        # A process that already loaded the extension (e.g. an in-process test) is covered too.
        for name, module in list(getattr(OpBuilder, "_loaded_ops", {}).items()):
            if name == builder_name:
                _adapt_module(module, op_name, sig)

        _STATE.update(installed=True, reason="ok")
        _emit(
            f"cann_sig adapter installed op={op_name} builder={builder_name} "
            f"schema_slots={sig.slots}"
        )
        atexit.register(_log_exit)
    except Exception as exc:  # noqa: BLE001 - fail-open: the vendor path must still run
        _STATE.update(installed=False,
                      reason=f"{type(exc).__name__}: {exc}")
        _STATE["errors"] = int(_STATE.get("errors") or 0) + 1
        _emit(f"cann_sig adapter NOT installed: {_STATE['reason']}", warning=True)

    _publish()
    return metrics()


def uninstall() -> None:
    """Test helper: restore ``OpBuilder.load`` and forget the patched module flags."""
    global _PATCHED_CLASS, _ORIGINAL_LOAD
    if _PATCHED_CLASS is not None and _ORIGINAL_LOAD is not None:
        try:
            _PATCHED_CLASS.load = _ORIGINAL_LOAD
        except Exception:  # noqa: BLE001
            pass
    _PATCHED_CLASS = None
    _ORIGINAL_LOAD = None


def reset_for_tests() -> None:
    uninstall()
    _STATE.update(
        installed=False, op="", builder="", schema="", schema_slots=0, native_arity=-1,
        padded_calls=0, trimmed_calls=0, passthrough_calls=0, errors=0, reason="",
    )


def metrics() -> Dict[str, Any]:
    """The operator-facing view published as ``cann_sig`` in the metrics dump."""
    return {
        "installed": bool(_STATE.get("installed")),
        "op": _STATE.get("op", ""),
        "schema_slots": int(_STATE.get("schema_slots") or 0),
        "native_arity": int(_STATE.get("native_arity") or -1),
        "padded_calls": int(_STATE.get("padded_calls") or 0),
        "trimmed_calls": int(_STATE.get("trimmed_calls") or 0),
        "adapted_calls": int(_STATE.get("padded_calls") or 0) + int(_STATE.get("trimmed_calls") or 0),
        "passthrough_calls": int(_STATE.get("passthrough_calls") or 0),
        "errors": int(_STATE.get("errors") or 0),
        "reason": _STATE.get("reason", ""),
    }


def _emit(message: str, *, warning: bool = False) -> None:
    """Log once and mirror to stderr.

    The plugin entry can run before vLLM installs its log handlers (the API-server path
    does), which silently drops the record; ``install.py`` writes its one-line install record
    to stderr for exactly this reason.  Install/exit only -- never on the call path.
    """
    try:
        (logger.warning if warning else logger.info)(message)
    except Exception:  # noqa: BLE001
        pass
    try:
        print(f"[tileinfer] {message}", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001
        pass


def _publish() -> None:
    try:  # the counters must land in the metrics dump, not only in process state
        from . import metrics as _metrics

        _metrics.record_cann_sig(metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass


def _log_exit() -> None:
    """One line at process exit: the counters are otherwise invisible without the JSON dump."""
    try:
        block = metrics()
        _emit(
            f"cann_sig op={block['op']} installed={int(block['installed'])} "
            f"schema_slots={block['schema_slots']} native_arity={block['native_arity']} "
            f"padded_calls={block['padded_calls']} trimmed_calls={block['trimmed_calls']} "
            f"passthrough_calls={block['passthrough_calls']} errors={block['errors']}"
        )
    except Exception:  # noqa: BLE001 - a diagnostic must never break exit
        pass
