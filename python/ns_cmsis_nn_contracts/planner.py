# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""The host planner library (Planner/) built from a checkout and called through ctypes.

``build_planner`` compiles ``Planner/sources.txt`` with the host C compiler for one target toolchain and caches the
shared library by the content of every input; a release wheel carries the libraries prebuilt (``bundle``).
``Planner`` loads one, refuses a library whose ABI or toolchain is not the one asked for, and returns plans that name
the manifest implementation they reach.
"""

from __future__ import annotations

import ctypes
import hashlib
import operator
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Optional, Sequence

from .errors import ContractError, PlannerError, PlanRefused
from .implementations import Implementation, ImplementationSet

if TYPE_CHECKING:
    from .build_target import BuildTarget

ABI_VERSION = 1
TOOLCHAINS = {"gcc": 0, "armclang": 1}
ISAS = {"scalar": 0, "dsp": 1, "mve": 2}
CTX_ROLES = {0: "none", 1: "scratch", 2: "kernel_sums"}
STATUSES = {0: "ok", 1: "null", 2: "target", 3: "shape", 4: "range", 5: "unsupported"}
INT32_MAX = 2**31 - 1
WERROR_ENV = "NS_CMSIS_NN_PLAN_WERROR"


class _Dims(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int32), ("h", ctypes.c_int32), ("w", ctypes.c_int32), ("c", ctypes.c_int32)]


class _Tile(ctypes.Structure):
    _fields_ = [("w", ctypes.c_int32), ("h", ctypes.c_int32)]


class _Activation(ctypes.Structure):
    _fields_ = [("min", ctypes.c_int32), ("max", ctypes.c_int32)]


class _DwConvParams(ctypes.Structure):
    _fields_ = [("input_offset", ctypes.c_int32), ("output_offset", ctypes.c_int32), ("ch_mult", ctypes.c_int32),
                ("stride", _Tile), ("padding", _Tile), ("dilation", _Tile), ("activation", _Activation)]


class _PoolParams(ctypes.Structure):
    _fields_ = [("stride", _Tile), ("padding", _Tile), ("activation", _Activation)]


class _FcParams(ctypes.Structure):
    _fields_ = [("input_offset", ctypes.c_int32), ("filter_offset", ctypes.c_int32), ("output_offset", ctypes.c_int32),
                ("activation", _Activation)]


class _QuantParams(ctypes.Structure):
    _fields_ = [("multiplier", ctypes.POINTER(ctypes.c_int32)), ("shift", ctypes.POINTER(ctypes.c_int32)),
                ("is_per_channel", ctypes.c_int32)]


class _PerChannelQuant(ctypes.Structure):
    _fields_ = [("multiplier", ctypes.POINTER(ctypes.c_int32)), ("shift", ctypes.POINTER(ctypes.c_int32))]


class _Target(ctypes.Structure):
    _fields_ = [("isa", ctypes.c_int32), ("autovectorize", ctypes.c_int32), ("single_rounding", ctypes.c_int32),
                ("toolchain", ctypes.c_int32)]


class _Plan(ctypes.Structure):
    _fields_ = [("kernel", ctypes.c_char_p), ("route_id", ctypes.c_char_p), ("route", ctypes.c_int32),
                ("ctx_role", ctypes.c_int32), ("ctx_bytes", ctypes.c_int32), ("prepared_bytes", ctypes.c_int32)]


class _SizeOperands(ctypes.Structure):
    _fields_ = [("dw_conv_params", ctypes.POINTER(_DwConvParams)), ("input_dims", ctypes.POINTER(_Dims)),
                ("filter_dims", ctypes.POINTER(_Dims)), ("output_dims", ctypes.POINTER(_Dims)),
                ("dim_dst_width", ctypes.POINTER(ctypes.c_int32)), ("ch_src", ctypes.POINTER(ctypes.c_int32))]


_DIMS_OPERANDS = frozenset({"input_dims", "filter_dims", "output_dims"})
_INT_OPERANDS = frozenset({"dim_dst_width", "ch_src"})
_DW_PARAM_KEYS = frozenset({"ch_mult", "stride", "padding", "dilation"})


@dataclass(frozen=True)
class Target:
    """The build of the target library: isa is scalar, dsp or mve."""

    isa: str
    autovectorize: bool = False
    single_rounding: bool = False

    def __post_init__(self) -> None:
        if self.isa not in ISAS:
            raise ValueError(f"isa {self.isa!r} is not one of {sorted(ISAS)}")
        for flag in ("autovectorize", "single_rounding"):
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f"{flag} must be a bool, got {getattr(self, flag)!r}")
        if self.autovectorize and self.isa != "mve":
            raise ValueError("autovectorize applies to an mve target only")


@dataclass(frozen=True)
class Plan:
    """route is the manifest route id; route_value the selector's enum value (what the wrapper's
    arm_nn_*_select() returns on the target) and route_name its constant in Include/Internal/arm_nn_dispatch.h.
    All three are None for a direct entry; route_name is None when the planner has no manifest."""

    kernel: str
    route: Optional[str]
    implementation: Optional[Implementation]
    ctx_role: str
    ctx_bytes: int
    prepared_bytes: int
    route_value: Optional[int] = None
    route_name: Optional[str] = None


def _dims(value: Sequence[int], what: str) -> _Dims:
    if len(value) != 4 or not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        raise ValueError(f"{what} must be four integers (n, h, w, c), got {value!r}")
    if not all(-2**31 <= v <= INT32_MAX for v in value):
        raise ValueError(f"{what} {value!r} does not fit int32")
    return _Dims(*value)


def _int32(value, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not -2**31 <= value <= INT32_MAX:
        raise ValueError(f"{what} must be an int32, got {value!r}")
    return value


def _pair(value, what: str) -> tuple[int, int]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{what} must be an (h, w) pair, got {value!r}")
    return _int32(value[0], what), _int32(value[1], what)


def _dw_params(ch_mult, stride, padding, dilation) -> _DwConvParams:
    """stride, padding and dilation are (h, w)."""
    (sh, sw), (ph, pw), (dh, dw) = _pair(stride, "stride"), _pair(padding, "padding"), _pair(dilation, "dilation")
    return _DwConvParams(0, 0, _int32(ch_mult, "ch_mult"), _Tile(sw, sh), _Tile(pw, ph), _Tile(dw, dh),
                         _Activation(-128, 127))


def _integers(values, what: str, low: int, high: int, kind: str) -> list[int]:
    """The elements as ints; operator.index() takes numpy integers and refuses floats, so nothing is truncated."""
    out = []
    for v in values:
        try:
            if isinstance(v, bool):
                raise TypeError
            n = operator.index(v)
        except TypeError:
            raise ValueError(f"{what} holds {v!r}, which is not an integer") from None
        if not low <= n <= high:
            raise ValueError(f"{what} holds {n}, which is outside {kind}")
        out.append(n)
    return out


def _int32_array(values: Sequence[int], what: str):
    checked = _integers(values, what, -2**31, INT32_MAX, "int32")
    return (ctypes.c_int32 * len(checked))(*checked)


def _int8_array(values, what: str):
    data = bytes(values) if isinstance(values, (bytes, bytearray, memoryview)) else None
    if data is None:
        data = bytes(v & 0xFF for v in _integers(values, what, -128, 127, "int8"))
    return (ctypes.c_int8 * len(data)).from_buffer_copy(data), len(data)


DISPATCH_RELPATH = Path("Include") / "Internal" / "arm_nn_dispatch.h"
# A route enum of arm_nn_dispatch.h: its doc comment names the function whose route it is.
_ROUTE_ENUM_RE = re.compile(
    r"/\*\*\s*The (?:kernel|path) (\w+)\(\) (?:calls|runs)\.\s*\*/\s*typedef enum\s*\{(.*?)\}\s*\w+;", re.S)
_ENUMERATOR_RE = re.compile(r"\b(ARM_NN_\w+)\s*=\s*(\d+)")


def route_enums(root: Path) -> dict[str, dict[int, str]]:
    """Per routing function, its route enum's constants by value, read from the checkout's arm_nn_dispatch.h."""
    path = Path(root) / DISPATCH_RELPATH
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise PlannerError(f"{path}: cannot be read ({error})") from None
    enums: dict[str, dict[int, str]] = {}
    for match in _ROUTE_ENUM_RE.finditer(text):
        constants: dict[int, str] = {}
        for name, value in _ENUMERATOR_RE.findall(match.group(2)):
            if int(value) in constants:
                raise PlannerError(f"{path}: {match.group(1)}'s route enum gives {value} twice")
            constants[int(value)] = name
        if not constants or match.group(1) in enums:
            raise PlannerError(f"{path}: cannot read the route enum of {match.group(1)}")
        enums[match.group(1)] = constants
    if not enums:
        raise PlannerError(f"{path}: declares no route enum")
    return enums


def _sources(root: Path) -> list[Path]:
    listing = root / "Planner" / "sources.txt"
    try:
        lines = listing.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise PlannerError(f"{listing}: cannot be read ({error}); the checkout has no planner") from None
    sources = [root / line.strip() for line in lines if line.strip() and not line.startswith("#")]
    missing = [str(s) for s in sources if not s.is_file()]
    if not sources or missing:
        raise PlannerError(f"{listing}: lists sources the checkout does not have: {missing or 'none listed'}")
    return sources


def _default_cache_dir() -> Path:
    """A per-user cache: the library is loaded with ctypes, so it must not live where another user can plant one."""
    base = os.environ.get("XDG_CACHE_HOME")
    if base:
        return Path(base) / "ns_cmsis_nn_plan"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "ns_cmsis_nn_plan"
    return Path.home() / ".cache" / "ns_cmsis_nn_plan"


def _prepare_cache_dir(cache: Path) -> None:
    """Create ``cache`` private to this user, or refuse an existing one that is not (owned by someone else or
    group/world writable), since whatever it holds will be executed in this process."""
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        try:
            cache.mkdir(mode=0o700)
        except FileExistsError:
            pass
    if os.name != "posix":
        return
    info = cache.stat()
    if info.st_uid != os.getuid():
        raise PlannerError(f"planner cache {cache} is owned by uid {info.st_uid}, not this user; pass cache_dir")
    if info.st_mode & 0o022:
        raise PlannerError(f"planner cache {cache} is group or world writable; pass cache_dir")


def library_suffix() -> str:
    """The host's shared library suffix."""
    if sys.platform == "darwin":
        return ".dylib"
    return ".dll" if os.name == "nt" else ".so"


def _werror() -> bool:
    """Warnings fail the build only where ``NS_CMSIS_NN_PLAN_WERROR=1`` (CI and the wheel build); on a consumer's
    machine a newer compiler's new warning must not stop model generation."""
    value = os.environ.get(WERROR_ENV, "")
    if value not in ("", "0", "1"):
        raise PlannerError(f"{WERROR_ENV}={value!r}; expected 0 or 1")
    return value == "1"


def _toolchain(toolchain: str) -> int:
    if toolchain not in TOOLCHAINS:
        raise ValueError(f"toolchain {toolchain!r} is not one of {sorted(TOOLCHAINS)}")
    return TOOLCHAINS[toolchain]


def _compile_inputs(root: Path, toolchain: str, cc: Optional[str],
                    extra_flags: Sequence[str]) -> tuple[str, list[str], list[Path], list[Path]]:
    compiler = cc or os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if compiler is None:
        raise PlannerError("no host C compiler found (set CC)")
    sources = _sources(root)
    includes = [root / "Include", root / "Planner" / "include", root / "Planner" / "src"]
    # MinGW exports every symbol of a DLL and links libgcc statically, so the library loads without its runtime.
    linkage = ["-static-libgcc"] if os.name == "nt" else ["-fPIC"]
    flags = ["-std=c11", "-O2", "-Wall", "-Wextra", *(["-Werror"] if _werror() else []), *linkage, "-shared",
             *extra_flags, f"-DARM_NN_TOOLCHAIN_ARMCLANG={_toolchain(toolchain)}", *[f"-I{i}" for i in includes]]
    return compiler, flags, sources, includes


def _compile(compiler: str, flags: Sequence[str], sources: Sequence[Path], output: Path) -> None:
    """Build to a temporary name and rename into place, so concurrent builders end with one complete file."""
    handle, name = tempfile.mkstemp(prefix=output.name + ".", suffix=".tmp", dir=output.parent)
    os.close(handle)
    partial = Path(name)
    try:
        result = subprocess.run([compiler, *flags, *map(str, sources), "-o", str(partial)], capture_output=True,
                                text=True)
    except OSError as error:
        partial.unlink(missing_ok=True)
        raise PlannerError(f"host compiler {compiler!r} does not run ({error})") from None
    if result.returncode != 0:
        partial.unlink(missing_ok=True)
        raise PlannerError(f"building the planner failed:\n{result.stderr.strip()}")
    os.replace(partial, output)


def compile_planner(root: Path, toolchain: str, output: Path, cc: Optional[str] = None,
                    extra_flags: Sequence[str] = ()) -> Path:
    """Compile the planner library of the checkout ``root`` for ``toolchain`` to ``output``, uncached (the wheel
    build). ``extra_flags`` go to the compiler, e.g. a cross build's ``-arch`` list."""
    compiler, flags, sources, _ = _compile_inputs(Path(root).resolve(), toolchain, cc, extra_flags)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    _compile(compiler, flags, sources, output)
    return output


def build_planner(root: Path, toolchain: str = "gcc", cc: Optional[str] = None,
                  cache_dir: Optional[Path] = None) -> Path:
    """Build (or reuse) the planner library of the checkout ``root`` for ``toolchain``; return its path.

    The cache key covers the compiler, the flags and the bytes of every source and header the build can read, so a
    changed checkout never reuses a stale library.
    """
    root = Path(root).resolve()
    compiler, flags, sources, includes = _compile_inputs(root, toolchain, cc, ())
    digest = hashlib.sha256()
    try:
        version = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise PlannerError(f"host compiler {compiler!r} does not run ({error})") from None
    digest.update(version.encode())
    digest.update("\0".join(flags).encode())
    inputs = sorted(set(sources) | {p for d in includes for p in d.rglob("*") if p.suffix in (".h", ".inc")})
    for path in inputs:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    cache = Path(cache_dir) if cache_dir else _default_cache_dir()
    _prepare_cache_dir(cache)
    library = cache / f"libns_cmsis_nn_plan_{toolchain}_{digest.hexdigest()[:16]}{library_suffix()}"
    if not library.is_file():
        _compile(compiler, flags, sources, library)
    return library


# Planner functions added after ABI 1 was published; a library without them still opens.
_ADDED_SYMBOLS = frozenset({"arm_nn_plan_depthwise_conv_s8_entry", "arm_nn_plan_fully_connected_s8_entry"})


class Planner:
    """Plans for one target toolchain. ``implementations`` (the same checkout's manifest) resolves each plan to the
    implementation it reaches and pins the planner ABI the manifest was exported with."""

    def __init__(self, library: Path, toolchain: str = "gcc",
                 implementations: Optional[ImplementationSet] = None) -> None:
        if toolchain not in TOOLCHAINS:
            raise ValueError(f"toolchain {toolchain!r} is not one of {sorted(TOOLCHAINS)}")
        try:
            self._lib = ctypes.CDLL(str(library))
        except OSError as error:
            raise PlannerError(f"{library}: cannot be loaded ({error})") from None
        self._bind()
        abi = self._lib.arm_nn_plan_abi_version()
        if abi != ABI_VERSION:
            raise PlannerError(f"{library}: planner ABI {abi}, this package reads {ABI_VERSION}")
        if implementations is not None and implementations.planner_abi != abi:
            raise PlannerError(f"{implementations.path} was exported for planner ABI {implementations.planner_abi}, "
                               f"the library is {abi}")
        built = self._lib.arm_nn_plan_toolchain_built()
        if built != TOOLCHAINS[toolchain]:
            raise PlannerError(f"{library}: built for toolchain {built}, asked for {toolchain}")
        self.toolchain = toolchain
        self.implementations = implementations
        self._route_enums: Optional[dict[str, dict[int, str]]] = None

    def _bind(self) -> None:
        lib = self._lib
        lib.arm_nn_plan_abi_version.restype = ctypes.c_int32
        lib.arm_nn_plan_toolchain_built.restype = ctypes.c_int32
        ptr = ctypes.POINTER
        for name, args in {
            "arm_nn_plan_depthwise_conv_wrapper_s8": [ptr(_Target), ptr(_DwConvParams), ptr(_Dims), ptr(_Dims),
                                                      ptr(_Dims), ptr(_Plan)],
            "arm_nn_plan_depthwise_conv_s8_entry": [ptr(_Target), ctypes.c_char_p, ptr(_DwConvParams), ptr(_Dims),
                                                    ptr(_Dims), ptr(_Dims), ptr(_Plan)],
            "arm_nn_plan_fully_connected_wrapper_s8": [ptr(_Target), ptr(_QuantParams), ptr(_Dims), ptr(_Dims),
                                                       ptr(_Dims), ptr(_Plan)],
            "arm_nn_plan_fully_connected_s8_entry": [ptr(_Target), ctypes.c_char_p, ptr(_Dims), ptr(_Dims), ptr(_Dims),
                                                     ptr(_Plan)],
            "arm_nn_plan_fully_connected_per_channel_packed_s8": [ptr(_Target), ptr(_FcParams), ptr(_PerChannelQuant),
                                                                  ptr(_Dims), ptr(_Plan)],
            "arm_nn_plan_pool_s8": [ptr(_Target), ctypes.c_int32, ptr(_PoolParams), ptr(_Dims), ptr(_Dims),
                                    ptr(_Dims), ptr(_Plan)],
            "arm_nn_plan_depthwise_conv_s8_opt": [ptr(_Target), ptr(_DwConvParams), ptr(_Dims), ptr(_Dims), ptr(_Dims),
                                                  ctypes.c_int32, ptr(_Plan)],
            "arm_nn_plan_buffer_bytes": [ptr(_Target), ctypes.c_char_p, ptr(_SizeOperands), ptr(ctypes.c_int32)],
            "arm_vector_sum_s8": [ptr(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32, ptr(ctypes.c_int8),
                                  ctypes.c_int32, ctypes.c_int32, ptr(ctypes.c_int32)],
            "arm_fully_connected_per_channel_packed_s8_pack": [ptr(_Dims), ptr(ctypes.c_int8), ptr(ctypes.c_int32),
                                                               ptr(_PerChannelQuant), ptr(ctypes.c_int8)],
            "arm_fully_connected_per_channel_packed_s8_get_packed_size": [ptr(_Dims)],
        }.items():
            try:
                fn = getattr(lib, name)
            except AttributeError:
                if name in _ADDED_SYMBOLS:  # a library older than the call; _call() names it when it is used
                    continue
                raise
            fn.argtypes = args
            fn.restype = ctypes.c_int32

    def _call(self, name: str, *args) -> int:
        fn = getattr(self._lib, name, None)
        if fn is None:
            raise PlannerError(f"{name} is not in this planner library: it predates the call; build a newer one")
        return fn(*args)

    def check_build(self, build: "BuildTarget") -> Target:
        """The Target of a probed build (build_target.probe_compiler), refused when that build's toolchain is not the
        one this planner routes and sizes for."""
        if build.toolchain != self.toolchain:
            raise PlannerError(f"the probed build uses toolchain {build.toolchain}, this planner plans for "
                               f"{self.toolchain}; open the planner for {build.toolchain}")
        return build.target

    def _target(self, target: Target) -> _Target:
        return _Target(ISAS[target.isa], int(target.autovectorize), int(target.single_rounding),
                       TOOLCHAINS[self.toolchain])

    def _result(self, status: int, plan: _Plan, what: str, wrapper: Optional[str],
                implementation_id: Optional[str] = None) -> Plan:
        if status != 0:
            name = STATUSES.get(status, f"status {status}")
            raise PlanRefused(name, f"{what}: the planner refused the layer ({name})")
        kernel = plan.kernel.decode()
        route = plan.route_id.decode() if plan.route_id else None
        if (route is None) != (plan.route == -1) or (route is not None and wrapper is None):
            raise PlannerError(f"{what}: the planner returned route {plan.route} with route id {route!r}")
        impl = route_name = None
        if self.implementations is not None:
            impl = (self.implementations.by_route(wrapper, route) if route is not None
                    else self.implementations.require(implementation_id) if implementation_id is not None
                    else self.implementations.by_direct_entry(kernel))
            if implementation_id is not None and impl.entry != kernel:
                raise PlannerError(f"{what}: the planner planned {kernel}, the manifest names {impl.entry}")
            if route is not None:
                route_name = self._route_name(wrapper, plan.route)
        return Plan(kernel=kernel, route=route, implementation=impl, ctx_role=CTX_ROLES[plan.ctx_role],
                    ctx_bytes=plan.ctx_bytes, prepared_bytes=plan.prepared_bytes,
                    route_value=None if route is None else plan.route, route_name=route_name)

    def _route_name(self, wrapper: str, value: int) -> str:
        if self._route_enums is None:
            self._route_enums = route_enums(self.implementations.path.parents[2])
        try:
            return self._route_enums[wrapper][value]
        except KeyError:
            raise PlannerError(f"{DISPATCH_RELPATH} has no route {value} of {wrapper}") from None

    def depthwise_conv_wrapper_s8(self, target: Target, *, input_dims, filter_dims, output_dims, ch_mult: int,
                                  stride=(1, 1), padding=(0, 0), dilation=(1, 1)) -> Plan:
        """stride, padding and dilation are (h, w)."""
        params = _dw_params(ch_mult, stride, padding, dilation)
        plan = _Plan()
        status = self._lib.arm_nn_plan_depthwise_conv_wrapper_s8(
            self._target(target), params, _dims(input_dims, "input_dims"), _dims(filter_dims, "filter_dims"),
            _dims(output_dims, "output_dims"), plan)
        return self._result(status, plan, "arm_depthwise_conv_wrapper_s8", "arm_depthwise_conv_wrapper_s8")

    def depthwise_conv_s8_opt(self, target: Target, *, input_dims, filter_dims, output_dims, ctx_size: int,
                              ch_mult: int = 1, stride=(1, 1), padding=(0, 0), dilation=(1, 1)) -> Plan:
        """The path arm_depthwise_conv_s8_opt() runs for a call whose ctx->size is ``ctx_size`` and whose ctx->buf and
        weight_sum_ctx->buf are set (dw_opt_s8:planar or dw_opt_s8:channelwise). stride, padding and dilation are
        (h, w). A call the entry rejects, such as a non-zero ctx_size below the channelwise scratch, is refused, as is
        N != 1 on a DSP or MVE target, where the channelwise kernel computes only the first batch."""
        params = _dw_params(ch_mult, stride, padding, dilation)
        plan = _Plan()
        status = self._lib.arm_nn_plan_depthwise_conv_s8_opt(
            self._target(target), params, _dims(input_dims, "input_dims"), _dims(filter_dims, "filter_dims"),
            _dims(output_dims, "output_dims"), _int32(ctx_size, "ctx_size"), plan)
        return self._result(status, plan, "arm_depthwise_conv_s8_opt", "arm_depthwise_conv_s8_opt")

    def buffer_bytes(self, target: Target, implementation_id: str, buffer_name: str, **operands) -> int:
        """Bytes the size query of a manifest buffer returns for ``target``, from the library's own query for its ISA.

        ``operands`` are the entry operands the query's arguments name, each given once: dims as (n, h, w, c) and
        dw_conv_params as a mapping of ch_mult and optional (h, w) stride, padding and dilation. The size holds on the
        target whether or not the implementation runs there.
        """
        if self.implementations is None:
            raise PlannerError("buffer_bytes reads the implementation manifest; open the planner with open_planner()")
        impl = self.implementations.require(implementation_id)
        try:
            buffer = impl.buffer(buffer_name)
        except KeyError:
            raise ContractError(f"{implementation_id} has no buffer {buffer_name!r}") from None
        if buffer.size_query is None:
            raise ContractError(f"{implementation_id}.{buffer_name} has no size query")
        roots = {ref.split(".", 1)[0] for ref in buffer.size_args.values()}
        missing, extra = sorted(roots - set(operands)), sorted(set(operands) - roots)
        if missing or extra:
            raise ValueError(f"{buffer.size_query} for {implementation_id}.{buffer_name} takes operands "
                             f"{sorted(roots)}; missing {missing}, unexpected {extra}")
        fields = {}
        for param, ref in buffer.size_args.items():
            root, _, member = ref.partition(".")
            value = operands[root]
            if member:
                if root not in _DIMS_OPERANDS or member not in ("n", "h", "w", "c"):
                    raise PlannerError(f"{buffer.size_query}: cannot resolve {ref!r}")
                value = getattr(_dims(value, root), member)
            if param in _DIMS_OPERANDS:
                fields[param] = ctypes.pointer(_dims(value, root))
            elif param in _INT_OPERANDS:
                fields[param] = ctypes.pointer(ctypes.c_int32(_int32(value, ref)))
            elif param == "dw_conv_params" and not member:
                if not isinstance(value, Mapping) or "ch_mult" not in value or set(value) - _DW_PARAM_KEYS:
                    raise ValueError(f"dw_conv_params must map ch_mult and optionally stride, padding and dilation, "
                                     f"got {value!r}")
                fields[param] = ctypes.pointer(_dw_params(value["ch_mult"], value.get("stride", (1, 1)),
                                                          value.get("padding", (0, 0)), value.get("dilation", (1, 1))))
            else:
                raise PlannerError(f"{buffer.size_query}: the planner takes no argument {param!r}")
        out = ctypes.c_int32()
        status = self._lib.arm_nn_plan_buffer_bytes(self._target(target), buffer.size_query.encode(),
                                                    _SizeOperands(**fields), out)
        if status != 0:
            name = STATUSES.get(status, f"status {status}")
            raise PlanRefused(name, f"{buffer.size_query} for {implementation_id}.{buffer_name}: the planner refused "
                                    f"the operands ({name})")
        return out.value

    def depthwise_conv_s8_entry(self, target: Target, implementation_id: str, *, input_dims, filter_dims,
                                output_dims, ch_mult: int, stride=(1, 1), padding=(0, 0), dilation=(1, 1)) -> Plan:
        """A direct call of the depthwise entry the manifest's ``implementation_id`` names, refused unless the entry
        computes the whole layer on the target with its buffers set. stride, padding and dilation are (h, w)."""
        params = _dw_params(ch_mult, stride, padding, dilation)
        plan = _Plan()
        status = self._call(
            "arm_nn_plan_depthwise_conv_s8_entry",
            self._target(target), implementation_id.encode(), params, _dims(input_dims, "input_dims"),
            _dims(filter_dims, "filter_dims"), _dims(output_dims, "output_dims"), plan)
        return self._result(status, plan, implementation_id, None, implementation_id)

    def fully_connected_s8_entry(self, target: Target, implementation_id: str, *, input_dims, filter_dims,
                                 output_dims) -> Plan:
        """A direct call of arm_fully_connected_s8() (fully_connected_s8) or arm_fully_connected_per_channel_s8()
        (fully_connected_per_channel_s8). filter_dims is (accumulation depth, 1, 1, output depth)."""
        plan = _Plan()
        status = self._call(
            "arm_nn_plan_fully_connected_s8_entry",
            self._target(target), implementation_id.encode(), _dims(input_dims, "input_dims"),
            _dims(filter_dims, "filter_dims"), _dims(output_dims, "output_dims"), plan)
        return self._result(status, plan, implementation_id, None, implementation_id)

    def fully_connected_wrapper_s8(self, target: Target, *, input_dims, filter_dims, output_dims,
                                   per_channel: bool) -> Plan:
        """filter_dims is (accumulation depth, 1, 1, output depth)."""
        one = (ctypes.c_int32 * 1)(0)
        plan = _Plan()
        status = self._lib.arm_nn_plan_fully_connected_wrapper_s8(
            self._target(target), _QuantParams(one, one, int(bool(per_channel))), _dims(input_dims, "input_dims"),
            _dims(filter_dims, "filter_dims"), _dims(output_dims, "output_dims"), plan)
        return self._result(status, plan, "arm_fully_connected_wrapper_s8", "arm_fully_connected_wrapper_s8")

    def fully_connected_per_channel_packed_s8(self, target: Target, *, filter_dims, filter_offset: int,
                                              multipliers: Sequence[int], shifts: Sequence[int]) -> Plan:
        """filter_dims is (accumulation depth, 1, 1, output depth); one multiplier and shift per output channel."""
        dims = _dims(filter_dims, "filter_dims")
        if len(multipliers) != dims.c or len(shifts) != dims.c:
            raise ValueError(f"need {dims.c} multipliers and shifts, got {len(multipliers)} and {len(shifts)}")
        mult, shift = _int32_array(multipliers, "multipliers"), _int32_array(shifts, "shifts")
        plan = _Plan()
        status = self._lib.arm_nn_plan_fully_connected_per_channel_packed_s8(
            self._target(target), _FcParams(0, _int32(filter_offset, "filter_offset"), 0, _Activation(-128, 127)),
            _PerChannelQuant(mult, shift), dims, plan)
        return self._result(status, plan, "arm_fully_connected_per_channel_packed_s8", None)

    def pool_s8(self, target: Target, *, max_pool: bool, input_dims, kernel_hw, output_dims, stride=(1, 1),
                padding=(0, 0)) -> Plan:
        """kernel_hw, stride and padding are (h, w)."""
        (sh, sw), (ph, pw) = _pair(stride, "stride"), _pair(padding, "padding")
        params = _PoolParams(_Tile(sw, sh), _Tile(pw, ph), _Activation(-128, 127))
        plan = _Plan()
        status = self._lib.arm_nn_plan_pool_s8(
            self._target(target), int(max_pool), params, _dims(input_dims, "input_dims"),
            _dims((1, kernel_hw[0], kernel_hw[1], 1), "kernel_hw"), _dims(output_dims, "output_dims"), plan)
        return self._result(status, plan, "arm_max_pool_s8" if max_pool else "arm_avgpool_s8", None)

    def vector_sum_s8(self, data, *, cols: int, rows: int, lhs_offset: int, rhs_offset: int,
                      bias: Optional[Sequence[int]] = None) -> list[int]:
        """arm_vector_sum_s8: per row, bias + lhs_offset * sum(data + rhs_offset) (the library's own code)."""
        cols, rows = _int32(cols, "cols"), _int32(rows, "rows")
        lhs_offset, rhs_offset = _int32(lhs_offset, "lhs_offset"), _int32(rhs_offset, "rhs_offset")
        if cols < 1 or rows < 1:
            raise ValueError(f"cols and rows must be positive, got {cols} and {rows}")
        matrix, length = _int8_array(data, "data")
        if length != cols * rows:
            raise ValueError(f"data holds {length} values, cols * rows is {cols * rows}")
        if bias is not None and len(bias) != rows:
            raise ValueError(f"bias holds {len(bias)} values, rows is {rows}")
        out = (ctypes.c_int32 * rows)()
        status = self._lib.arm_vector_sum_s8(out, cols, rows, matrix, lhs_offset, rhs_offset,
                                             None if bias is None else _int32_array(bias, "bias"))
        if status != 0:
            raise PlanRefused("library", f"arm_vector_sum_s8 returned {status}")
        return list(out)

    def pack_fully_connected_per_channel_packed_s8(self, filter_data, *, filter_dims, kernel_sums: Sequence[int],
                                                   multipliers: Sequence[int], shifts: Sequence[int]) -> bytes:
        """The stream arm_fully_connected_per_channel_packed_s8_pack writes (filter [output depth][accumulation depth],
        one row of filter_dims n values per output channel, as the kernel takes it)."""
        dims = _dims(filter_dims, "filter_dims")
        if dims.n < 1 or dims.c < 1:
            raise ValueError(f"filter_dims {filter_dims!r} must have positive depths")
        weights, length = _int8_array(filter_data, "filter_data")
        if length != dims.n * dims.c:
            raise ValueError(f"filter_data holds {length} values, the filter has {dims.n * dims.c}")
        for name, values in (("kernel_sums", kernel_sums), ("multipliers", multipliers), ("shifts", shifts)):
            if len(values) != dims.c:
                raise ValueError(f"{name} holds {len(values)} values, the output depth is {dims.c}")
        size = self._lib.arm_fully_connected_per_channel_packed_s8_get_packed_size(dims)
        if size <= 0:
            raise PlanRefused("range", f"no packed stream for filter_dims {filter_dims!r}")
        out = (ctypes.c_int8 * size)()
        status = self._lib.arm_fully_connected_per_channel_packed_s8_pack(
            dims, weights, _int32_array(kernel_sums, "kernel_sums"),
            _PerChannelQuant(_int32_array(multipliers, "multipliers"), _int32_array(shifts, "shifts")), out)
        if status != 0:
            raise PlanRefused("library", f"arm_fully_connected_per_channel_packed_s8_pack returned {status}")
        return bytes(out)
