"""ctypes bridge to the zero-dependency Rust `bsub_engine` shared library."""

from __future__ import annotations

import array
import ctypes
import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    import numpy as _np
except ImportError:
    _np = None


class _CStats(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("total_nodes", ctypes.c_uint32),
        ("evaluated_nodes", ctypes.c_uint32),
        ("cached_nodes", ctypes.c_uint32),
        ("elapsed_ms", ctypes.c_double),
        ("seam_albedo", ctypes.c_float),
        ("seam_normal", ctypes.c_float),
        ("seam_height", ctypes.c_float),
    ]


@dataclass
class EvalStats:
    width: int
    height: int
    total_nodes: int
    evaluated_nodes: int
    cached_nodes: int
    elapsed_ms: float
    seam_albedo: float
    seam_normal: float
    seam_height: float


def _lib_filename() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        return "bsub_engine.dll"
    if sys_name == "Darwin":
        return "libbsub_engine.dylib"
    return "libbsub_engine.so"


def find_engine_library() -> Path:
    """Locate libbsub_engine in extension/lib/ or dev target/release/."""
    env_override = os.environ.get("BSUB_ENGINE_LIB")
    if env_override and Path(env_override).is_file():
        return Path(env_override)

    here = Path(__file__).resolve().parent
    fname = _lib_filename()
    candidates = [
        here / "lib" / fname,
        here.parent.parent / "target" / "release" / fname,
        here.parent.parent / "target" / "debug" / fname,
    ]
    for p in candidates:
        if p.is_file():
            return p
    tried = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find {fname}. Build with `cargo build --release`.\nSearched:\n  {tried}"
    )


class BSubEngine:
    """Wrapper around a persistent Rust Merkle-cached GraphSession."""

    def __init__(self, lib_path: Optional[Path] = None):
        self.lib_path = lib_path or find_engine_library()
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._setup_signatures()
        self._sess = self._lib.bsub_session_new()
        if not self._sess:
            raise RuntimeError("bsub_session_new returned null")
        self._rgba_buf = None
        self._rgba_cap = 0

    def _setup_signatures(self) -> None:
        lib = self._lib
        lib.bsub_session_new.argtypes = []
        lib.bsub_session_new.restype = ctypes.c_void_p

        lib.bsub_session_free.argtypes = [ctypes.c_void_p]
        lib.bsub_session_free.restype = None

        lib.bsub_session_last_error.argtypes = [ctypes.c_void_p]
        lib.bsub_session_last_error.restype = ctypes.c_char_p

        lib.bsub_session_eval_dsl.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.POINTER(_CStats),
        ]
        lib.bsub_session_eval_dsl.restype = ctypes.c_int

        lib.bsub_session_copy_channel_rgba_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.bsub_session_copy_channel_rgba_f32.restype = ctypes.c_int

        lib.bsub_session_copy_preview_rgba_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.bsub_session_copy_preview_rgba_f32.restype = ctypes.c_int

        lib.bsub_session_get_channel_hash.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        lib.bsub_session_get_channel_hash.restype = ctypes.c_uint64

        lib.bsub_session_export_pbr.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(_CStats),
        ]
        lib.bsub_session_export_pbr.restype = ctypes.c_int

        lib.bsub_parse_dsl_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.bsub_parse_dsl_json.restype = ctypes.c_void_p

        lib.bsub_format_dsl.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.bsub_format_dsl.restype = ctypes.c_void_p

        lib.bsub_free_string.argtypes = [ctypes.c_void_p]
        lib.bsub_free_string.restype = None

    def close(self) -> None:
        if getattr(self, "_sess", None):
            self._lib.bsub_session_free(self._sess)
            self._sess = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _last_error(self) -> str:
        raw = self._lib.bsub_session_last_error(self._sess)
        return raw.decode("utf-8", errors="replace") if raw else "unknown error"

    def parse_dsl_ast(self, dsl: str) -> dict:
        ptr = self._lib.bsub_parse_dsl_json(self._sess, dsl.encode("utf-8"))
        if not ptr:
            raise ValueError(self._last_error())
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            return json.loads(raw.decode("utf-8"))
        finally:
            self._lib.bsub_free_string(ptr)

    def format_dsl(self, dsl: str) -> str:
        ptr = self._lib.bsub_format_dsl(self._sess, dsl.encode("utf-8"))
        if not ptr:
            raise ValueError(self._last_error())
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            return raw.decode("utf-8")
        finally:
            self._lib.bsub_free_string(ptr)

    def eval_dsl(self, dsl: str, res_override: int = 0) -> EvalStats:
        cstats = _CStats()
        rc = self._lib.bsub_session_eval_dsl(
            self._sess,
            dsl.encode("utf-8"),
            int(res_override),
            ctypes.byref(cstats),
        )
        if rc != 0:
            raise RuntimeError(self._last_error())
        return EvalStats(
            width=cstats.width,
            height=cstats.height,
            total_nodes=cstats.total_nodes,
            evaluated_nodes=cstats.evaluated_nodes,
            cached_nodes=cstats.cached_nodes,
            elapsed_ms=cstats.elapsed_ms,
            seam_albedo=cstats.seam_albedo,
            seam_normal=cstats.seam_normal,
            seam_height=cstats.seam_height,
        )

    def get_channel_rgba_f32(
        self,
        channel: str,
        width: int,
        height: int,
        flip_y: bool = True,
        encode_srgb_color: bool = False,
    ):
        """Return a reusable native-float ('f') buffer (`width * height * 4`) suitable for
        Blender `image.pixels.foreach_set(...)`."""
        needed = width * height * 4
        if self._rgba_buf is None or self._rgba_cap != needed:
            if _np is not None:
                self._rgba_buf = _np.empty(needed, dtype=_np.float32)
            else:
                self._rgba_buf = array.array("f", [0.0]) * needed
            self._rgba_cap = needed

        if _np is not None:
            ptr = self._rgba_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            addr, _ = self._rgba_buf.buffer_info()
            ptr = ctypes.cast(addr, ctypes.POINTER(ctypes.c_float))

        rc = self._lib.bsub_session_copy_channel_rgba_f32(
            self._sess,
            channel.encode("utf-8"),
            1 if flip_y else 0,
            1 if encode_srgb_color else 0,
            ptr,
            needed,
        )
        if rc != 0:
            raise RuntimeError(self._last_error())
        return self._rgba_buf

    def get_channel_hash(self, channel: str) -> int:
        return int(self._lib.bsub_session_get_channel_hash(self._sess, channel.encode("utf-8")))

    def get_preview_rgba_f32(
        self,
        channel: str,
        target_size: int,
        flip_y: bool = True,
        encode_srgb_color: bool = True,
        tile_2x2: bool = False,
    ):
        """Return a native-float ('f') buffer of size `target_size x target_size x 4`."""
        needed = target_size * target_size * 4
        if _np is not None:
            buf = _np.empty(needed, dtype=_np.float32)
            ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            buf = array.array("f", [0.0]) * needed
            addr, _ = buf.buffer_info()
            ptr = ctypes.cast(addr, ctypes.POINTER(ctypes.c_float))

        rc = self._lib.bsub_session_copy_preview_rgba_f32(
            self._sess,
            channel.encode("utf-8"),
            int(target_size),
            1 if flip_y else 0,
            1 if encode_srgb_color else 0,
            1 if tile_2x2 else 0,
            ptr,
            needed,
        )
        if rc != 0:
            raise RuntimeError(self._last_error())
        return buf

    def export_pbr(
        self,
        dsl: str,
        out_dir: str,
        prefix: str,
        res_override: int = 0,
    ) -> EvalStats:
        cstats = _CStats()
        rc = self._lib.bsub_session_export_pbr(
            self._sess,
            dsl.encode("utf-8"),
            int(res_override),
            str(out_dir).encode("utf-8"),
            str(prefix).encode("utf-8"),
            ctypes.byref(cstats),
        )
        if rc != 0:
            raise RuntimeError(self._last_error())
        return EvalStats(
            width=cstats.width,
            height=cstats.height,
            total_nodes=cstats.total_nodes,
            evaluated_nodes=cstats.evaluated_nodes,
            cached_nodes=cstats.cached_nodes,
            elapsed_ms=cstats.elapsed_ms,
            seam_albedo=cstats.seam_albedo,
            seam_normal=cstats.seam_normal,
            seam_height=cstats.seam_height,
        )


# Per-nodetree persistent sessions so each graph keeps its own Merkle cache
_SESSIONS: dict[str, BSubEngine] = {}


def get_session(key: str = "default") -> BSubEngine:
    eng = _SESSIONS.get(key)
    if eng is None:
        eng = BSubEngine()
        _SESSIONS[key] = eng
    return eng


def clear_sessions() -> None:
    for eng in _SESSIONS.values():
        eng.close()
    _SESSIONS.clear()
