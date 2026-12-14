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

        lib.bsub_overlay_uv_grid_rgba_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int,
        ]
        lib.bsub_overlay_uv_grid_rgba_f32.restype = ctypes.c_int

        lib.bsub_write_rgba_f32_png.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int,
        ]
        lib.bsub_write_rgba_f32_png.restype = ctypes.c_int

        # --- Spatial 3D Compositor FFI ---
        lib.bsub_spatial_has_mesh_bake.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
        lib.bsub_spatial_has_mesh_bake.restype = ctypes.c_int

        lib.bsub_spatial_upload_mesh.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.bsub_spatial_upload_mesh.restype = ctypes.c_int

        lib.bsub_spatial_has_tile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.bsub_spatial_has_tile.restype = ctypes.c_int

        lib.bsub_spatial_register_last_pbr.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_float,
            ctypes.c_float,
        ]
        lib.bsub_spatial_register_last_pbr.restype = ctypes.c_int

        lib.bsub_spatial_register_tile_raw.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
        ]
        lib.bsub_spatial_register_tile_raw.restype = ctypes.c_int

        lib.bsub_spatial_compile.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.bsub_spatial_compile.restype = ctypes.c_int

        lib.bsub_spatial_copy_output_rgba.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.bsub_spatial_copy_output_rgba.restype = ctypes.c_int

        lib.bsub_spatial_export_pngs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        lib.bsub_spatial_export_pngs.restype = ctypes.c_int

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

    def overlay_uv_grid_rgba_f32(
        self,
        rgba_buf,
        width: int,
        height: int,
        major_steps: int = 10,
        bottom_up: bool = True,
    ) -> None:
        """Overlay a 0..1 diagnostic UV coordinate grid onto an RGBA f32 buffer in-place."""
        if _np is not None and isinstance(rgba_buf, _np.ndarray):
            ptr = rgba_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            addr, _ = rgba_buf.buffer_info()
            ptr = ctypes.cast(addr, ctypes.POINTER(ctypes.c_float))
        rc = self._lib.bsub_overlay_uv_grid_rgba_f32(
            ptr,
            int(width),
            int(height),
            int(major_steps),
            1 if bottom_up else 0,
        )
        if rc != 0:
            raise RuntimeError("bsub_overlay_uv_grid_rgba_f32 failed")

    def write_rgba_f32_png(
        self,
        filepath: str,
        rgba_buf,
        width: int,
        height: int,
        bottom_up: bool = True,
    ) -> None:
        """Write an RGBA f32 buffer (0..1 display values) to an 8-bit RGB PNG file."""
        if _np is not None and isinstance(rgba_buf, _np.ndarray):
            ptr = rgba_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            addr, _ = rgba_buf.buffer_info()
            ptr = ctypes.cast(addr, ctypes.POINTER(ctypes.c_float))
        rc = self._lib.bsub_write_rgba_f32_png(
            str(filepath).encode("utf-8"),
            ptr,
            int(width),
            int(height),
            1 if bottom_up else 0,
        )
        if rc != 0:
            raise RuntimeError(f"Failed to write PNG: {filepath}")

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

    # --- Spatial 3D Compositor methods ---

    def _f32_ptr(self, buf):
        if buf is None:
            return ctypes.POINTER(ctypes.c_float)()
        if _np is not None and isinstance(buf, _np.ndarray):
            arr = _np.ascontiguousarray(buf, dtype=_np.float32)
            return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arr
        addr, _ = buf.buffer_info()
        return ctypes.cast(addr, ctypes.POINTER(ctypes.c_float)), buf

    def spatial_has_mesh_bake(self, mesh_hash: int, res: int) -> bool:
        return bool(self._lib.bsub_spatial_has_mesh_bake(self._sess, int(mesh_hash), int(res)))

    def spatial_upload_mesh(
        self,
        verts,
        normals,
        uvs,
        mesh_ids,
        tri_count: int,
        res: int,
        mesh_hash: int,
        orig_uvs=None,
        ao_rays: int = 16,
    ) -> float:
        vp, _vref = self._f32_ptr(verts)
        np_, _nref = self._f32_ptr(normals)
        up, _uref = self._f32_ptr(uvs)
        if orig_uvs is not None:
            oup, _ouref = self._f32_ptr(orig_uvs)
            has_orig = 1
        else:
            oup, _ouref = ctypes.POINTER(ctypes.c_float)(), None
            has_orig = 0

        if _np is not None and isinstance(mesh_ids, _np.ndarray):
            m_arr = _np.ascontiguousarray(mesh_ids, dtype=_np.uint32)
            mp = m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        else:
            m_arr = array.array("I", mesh_ids)
            addr, _ = m_arr.buffer_info()
            mp = ctypes.cast(addr, ctypes.POINTER(ctypes.c_uint32))

        ms = ctypes.c_double(0.0)
        rc = self._lib.bsub_spatial_upload_mesh(
            self._sess,
            vp,
            np_,
            up,
            oup,
            mp,
            int(tri_count),
            has_orig,
            int(res),
            int(mesh_hash),
            int(ao_rays),
            ctypes.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(self._last_error())
        return float(ms.value)

    def spatial_has_tile(self, key: str) -> bool:
        return bool(self._lib.bsub_spatial_has_tile(self._sess, key.encode("utf-8")))

    def spatial_register_last_pbr(self, key: str, tile_w: float, tile_h: float) -> None:
        rc = self._lib.bsub_spatial_register_last_pbr(
            self._sess,
            key.encode("utf-8"),
            float(tile_w),
            float(tile_h),
        )
        if rc != 0:
            raise RuntimeError(self._last_error())

    def spatial_register_tile_raw(
        self,
        key: str,
        w: int,
        h: int,
        tile_w: float,
        tile_h: float,
        albedo_rgba,
        albedo_is_srgb: bool = True,
        rough_f=None,
        metal_f=None,
        normal_rgb=None,
        height_f=None,
        default_rough: float = 0.5,
        default_metal: float = 0.0,
        flip_y: bool = True,
    ) -> None:
        ap, _aref = self._f32_ptr(albedo_rgba)
        rp, _rref = self._f32_ptr(rough_f) if rough_f is not None else (ctypes.POINTER(ctypes.c_float)(), None)
        mp, _mref = self._f32_ptr(metal_f) if metal_f is not None else (ctypes.POINTER(ctypes.c_float)(), None)
        np_, _nref = self._f32_ptr(normal_rgb) if normal_rgb is not None else (ctypes.POINTER(ctypes.c_float)(), None)
        hp, _href = self._f32_ptr(height_f) if height_f is not None else (ctypes.POINTER(ctypes.c_float)(), None)
        rc = self._lib.bsub_spatial_register_tile_raw(
            self._sess,
            key.encode("utf-8"),
            int(w),
            int(h),
            float(tile_w),
            float(tile_h),
            ap,
            1 if albedo_is_srgb else 0,
            rp,
            mp,
            np_,
            hp,
            float(default_rough),
            float(default_metal),
            1 if flip_y else 0,
        )
        if rc != 0:
            raise RuntimeError(self._last_error())

    def spatial_compile(self, mesh_hash: int, res: int, program_str: str) -> float:
        ms = ctypes.c_double(0.0)
        rc = self._lib.bsub_spatial_compile(
            self._sess,
            int(mesh_hash),
            int(res),
            program_str.encode("utf-8"),
            ctypes.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(self._last_error())
        return float(ms.value)

    def spatial_get_output_rgba_f32(self, channel: int, res: int):
        """Return reusable native-float buffer (`res * res * 4`, bottom-up) for Blender `img.pixels.foreach_set`."""
        needed = res * res * 4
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
        rc = self._lib.bsub_spatial_copy_output_rgba(self._sess, int(channel), ptr, needed)
        if rc != 0:
            raise RuntimeError(self._last_error())
        return self._rgba_buf

    def spatial_export_pngs(self, out_dir: str, prefix: str) -> None:
        rc = self._lib.bsub_spatial_export_pngs(
            self._sess,
            str(out_dir).encode("utf-8"),
            str(prefix).encode("utf-8"),
        )
        if rc != 0:
            raise RuntimeError(self._last_error())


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
