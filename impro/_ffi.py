"""ctypes declarations for the ImPro Python bridge library."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import platform
import sys
from pathlib import Path
from typing import Iterable, Optional


IMPRO_MAX_CUSTOM_KERNEL_ROWS = 16
IMPRO_MAX_CUSTOM_KERNEL_COLS = 16
IMPRO_MAX_CUSTOM_SHAPE_ROWS = 16
IMPRO_MAX_CUSTOM_SHAPE_COLS = 16
IMPRO_MAX_CUSTOM_NONLINEAR_ROWS = 9
IMPRO_MAX_CUSTOM_NONLINEAR_COLS = 9

IMPRO_NONLINEAR_MAX = 0
IMPRO_NONLINEAR_MIN = 1
IMPRO_NONLINEAR_AVG = 2
IMPRO_NONLINEAR_HARM_AVG = 3
IMPRO_NONLINEAR_GEOM_AVG = 4
IMPRO_NONLINEAR_AND = 5
IMPRO_NONLINEAR_OR = 6
IMPRO_NONLINEAR_XOR = 7
IMPRO_NONLINEAR_MEDIAN = 8



class Img256(ctypes.Structure):
    """Two-dimensional 8-bit grayscale image from ``impro_types.h``."""


class ImgBw(ctypes.Structure):
    """Packed binary image from ``impro_types.h``."""


class ImgRgb(ctypes.Structure):
    """Packed 24-bit RGB image from ``impro_types.h``."""


class Img16(ctypes.Structure):
    """Packed 4-bit grayscale image from ``impro_types.h``."""


class Freq256(ctypes.Structure):
    """Two-dimensional frequency-domain image from ``impro_types.h``."""


class Fft(ctypes.Structure):
    """Scratch + precomputed twiddle workspace shared by ``Freq256`` forward
    and inverse transforms (``Fft`` from ``impro_types.h``)."""


class Freq16(ctypes.Structure):
    """Two-dimensional frequency-domain image for ``Img16`` from ``impro_types.h``."""


class Hist256(ctypes.Structure):
    """Fixed 256-bin grayscale histogram from ``impro_types.h``."""


class ImproFeature(ctypes.Structure):
    """Per-component descriptor from ``impro_types.h``."""

    _fields_ = [
        ("x_min", ctypes.c_uint16),
        ("y_min", ctypes.c_uint16),
        ("x_max", ctypes.c_uint16),
        ("y_max", ctypes.c_uint16),
        ("area", ctypes.c_uint32),
        ("perimeter", ctypes.c_uint32),
        ("sum_x", ctypes.c_uint32),
        ("sum_y", ctypes.c_uint32),
        ("holes", ctypes.c_uint16),
        ("parts", ctypes.c_uint16),
    ]


class ImproFeatures(ctypes.Structure):
    """Fixed-capacity result of ``impro_bw_measure`` from ``impro_types.h``."""

    _fields_ = [
        ("count", ctypes.c_uint8),
        ("items", ImproFeature * 256),
    ]




Img256._fields_ = [
    ("cols", ctypes.c_uint16),
    ("rows", ctypes.c_uint16),
    ("size", ctypes.c_size_t),
    ("pixels", ctypes.POINTER(ctypes.c_uint8)),
]
ImgBw._fields_ = [
    ("cols", ctypes.c_uint16),
    ("rows", ctypes.c_uint16),
    ("stride", ctypes.c_uint16),
    ("total_words", ctypes.c_uint32),
    ("pixels", ctypes.POINTER(ctypes.c_uint32)),
]
ImgRgb._fields_ = [
    ("cols", ctypes.c_uint16),
    ("rows", ctypes.c_uint16),
    ("size", ctypes.c_size_t),
    ("pixels", ctypes.POINTER(ctypes.c_uint8)),
]
Freq256._fields_ = [
    ("cols", ctypes.c_uint16),
    ("rows", ctypes.c_uint16),
    ("orig_cols", ctypes.c_uint16),
    ("orig_rows", ctypes.c_uint16),
    ("size", ctypes.c_size_t),
    ("real", ctypes.POINTER(ctypes.c_int32)),
    ("imag", ctypes.POINTER(ctypes.c_int32)),
]
Fft._fields_ = [
    ("cols", ctypes.c_uint16),
    ("rows", ctypes.c_uint16),
    ("size", ctypes.c_size_t),
    ("scratch_real", ctypes.POINTER(ctypes.c_int32)),
    ("scratch_imag", ctypes.POINTER(ctypes.c_int32)),
    ("tw_cols_r", ctypes.POINTER(ctypes.c_int32)),
    ("tw_cols_i", ctypes.POINTER(ctypes.c_int32)),
    ("tw_rows_r", ctypes.POINTER(ctypes.c_int32)),
    ("tw_rows_i", ctypes.POINTER(ctypes.c_int32)),
]
Img16._fields_ = [
    ("cols", ctypes.c_uint16),
    ("rows", ctypes.c_uint16),
    ("size", ctypes.c_size_t),
    ("byte_len", ctypes.c_size_t),
    ("pixels", ctypes.POINTER(ctypes.c_uint8)),
]
Freq16._fields_ = [
    ("cols", ctypes.c_uint16),
    ("rows", ctypes.c_uint16),
    ("size", ctypes.c_size_t),
    ("real", ctypes.POINTER(ctypes.c_int32)),
    ("imag", ctypes.POINTER(ctypes.c_int32)),
    ("scratch_real", ctypes.POINTER(ctypes.c_int32)),
    ("scratch_imag", ctypes.POINTER(ctypes.c_int32)),
    ("tw_cols_r", ctypes.POINTER(ctypes.c_int32)),
    ("tw_cols_i", ctypes.POINTER(ctypes.c_int32)),
    ("tw_rows_r", ctypes.POINTER(ctypes.c_int32)),
    ("tw_rows_i", ctypes.POINTER(ctypes.c_int32)),
]
Hist256._fields_ = [
    ("size", ctypes.c_uint32),
    ("counts", ctypes.c_uint32 * 256),
]

Img256Ptr = ctypes.POINTER(Img256)
ImgBwPtr = ctypes.POINTER(ImgBw)
ImgRgbPtr = ctypes.POINTER(ImgRgb)
Img16Ptr = ctypes.POINTER(Img16)
Freq256Ptr = ctypes.POINTER(Freq256)
FftPtr = ctypes.POINTER(Fft)
Freq16Ptr = ctypes.POINTER(Freq16)
Hist256Ptr = ctypes.POINTER(Hist256)
OpaquePtr = ctypes.c_void_p


def _library_names() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("impro_python.dll", "libimpro_python.dll")
    if sys.platform == "darwin":
        return ("libimpro_python.dylib",)
    return ("libimpro_python.so",)


def _target_subdir() -> str:
    """Map the running platform to the ``<os>-<arch>`` layout shipped by the
    ``impro.c`` binary distribution (``impro.c/lib/<os>-<arch>/``)."""
    machine = platform.machine().lower()
    arch = "aarch64" if machine in ("arm64", "aarch64") else "x86_64"
    if sys.platform == "darwin":
        return f"macos-{arch}"
    if sys.platform == "win32":
        return f"windows-{arch}"
    return f"linux-{arch}"


def _candidate_dirs() -> Iterable[Path]:
    env_dir = os.environ.get("IMPRO_LIB_DIR")
    if env_dir:
        yield Path(env_dir)

    package_path = Path(__file__).resolve()
    yield package_path.parent
    # Prebuilt desktop binaries vendored as the `impro.c` git submodule.
    yield package_path.parents[1] / "impro.c" / "lib" / _target_subdir()
    yield package_path.parents[2] / "zig-out" / "lib"
    yield Path.cwd() / "zig-out" / "lib"


def _find_library_path() -> Optional[Path]:
    for directory in _candidate_dirs():
        for name in _library_names():
            path = directory / name
            if path.is_file():
                return path
    return None


def _load_library() -> ctypes.CDLL:
    path = _find_library_path()
    if path is not None:
        return ctypes.CDLL(str(path))

    discovered = ctypes.util.find_library("impro_python")
    if discovered:
        return ctypes.CDLL(discovered)

    names = ", ".join(_library_names())
    raise RuntimeError(
        "unable to load ImPro Python bridge library "
        f"({names}); run `zig build python-libs` or set IMPRO_LIB_DIR"
    )


lib = _load_library()


def _proto(name: str, restype: object, argtypes: list[object]) -> object:
    function = getattr(lib, name)
    function.restype = restype
    function.argtypes = argtypes
    return function


impro_img256_alloc = _proto("impro_img256_alloc", Img256Ptr, [ctypes.c_uint16, ctypes.c_uint16])
impro_img256_free = _proto("impro_img256_free", None, [Img256Ptr])
impro_freq256_alloc = _proto("impro_freq256_alloc", Freq256Ptr, [ctypes.c_uint16, ctypes.c_uint16])
impro_freq256_free = _proto("impro_freq256_free", None, [Freq256Ptr])
impro_fft_alloc = _proto("impro_fft_alloc", FftPtr, [ctypes.c_uint16, ctypes.c_uint16])
impro_fft_free = _proto("impro_fft_free", None, [FftPtr])
impro_img16_alloc = _proto("impro_img16_alloc", Img16Ptr, [ctypes.c_uint16, ctypes.c_uint16])
impro_img16_free = _proto("impro_img16_free", None, [Img16Ptr])
impro_freq16_alloc = _proto("impro_freq16_alloc", Freq16Ptr, [ctypes.c_uint16, ctypes.c_uint16])
impro_freq16_free = _proto("impro_freq16_free", None, [Freq16Ptr])
impro_bw_alloc = _proto("impro_bw_alloc", ImgBwPtr, [ctypes.c_uint16, ctypes.c_uint16])
impro_bw_free = _proto("impro_bw_free", None, [ImgBwPtr])
impro_rgb_alloc = _proto("impro_rgb_alloc", ImgRgbPtr, [ctypes.c_uint16, ctypes.c_uint16])
impro_rgb_free = _proto("impro_rgb_free", None, [ImgRgbPtr])
impro_rgb_split_channels = _proto(
    "impro_rgb_split_channels",
    None,
    [ImgRgbPtr, Img256Ptr, Img256Ptr, Img256Ptr],
)

impro_img256_threshold = _proto("impro_img256_threshold", None, [Img256Ptr, ImgBwPtr, ctypes.c_uint8])
impro_img256_histogram = _proto("impro_img256_histogram", None, [Img256Ptr, Hist256Ptr])
impro_img256_add_saturate = _proto("impro_img256_add_saturate", None, [Img256Ptr, Img256Ptr])
impro_img256_add_wrap = _proto("impro_img256_add_wrap", None, [Img256Ptr, Img256Ptr])
impro_img256_diff_saturate = _proto("impro_img256_diff_saturate", None, [Img256Ptr, Img256Ptr])
impro_img256_diff_wrap = _proto("impro_img256_diff_wrap", None, [Img256Ptr, Img256Ptr])
impro_img256_avg = _proto("impro_img256_avg", None, [Img256Ptr, Img256Ptr])
impro_img256_min = _proto("impro_img256_min", None, [Img256Ptr, Img256Ptr])
impro_img256_max = _proto("impro_img256_max", None, [Img256Ptr, Img256Ptr])
impro_img256_harm_avg = _proto("impro_img256_harm_avg", None, [Img256Ptr, Img256Ptr])
impro_img256_geom_avg = _proto("impro_img256_geom_avg", None, [Img256Ptr, Img256Ptr])
impro_img256_and = _proto("impro_img256_and", None, [Img256Ptr, Img256Ptr])
impro_img256_or = _proto("impro_img256_or", None, [Img256Ptr, Img256Ptr])
impro_img256_xor = _proto("impro_img256_xor", None, [Img256Ptr, Img256Ptr])
impro_img256_not = _proto("impro_img256_not", None, [Img256Ptr])
impro_img256_hist_scale = _proto("impro_img256_hist_scale", None, [Img256Ptr, ctypes.c_uint8, ctypes.c_uint8])
impro_img256_hist_mask = _proto(
    "impro_img256_hist_mask",
    None,
    [Img256Ptr, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8],
)
impro_img256_hist_equalize = _proto("impro_img256_hist_equalize", None, [Img256Ptr])
impro_fft_forward = _proto("impro_fft_forward", None, [FftPtr, Freq256Ptr, Img256Ptr])
impro_fft_inverse = _proto("impro_fft_inverse", None, [FftPtr, Img256Ptr, Freq256Ptr])
impro_img16_from_gray = _proto("impro_img16_from_gray", None, [Img256Ptr, Img16Ptr])
impro_img16_to_gray = _proto("impro_img16_to_gray", None, [Img16Ptr, Img256Ptr])
impro_img16_threshold = _proto("impro_img16_threshold", None, [Img16Ptr, ImgBwPtr, ctypes.c_uint8])
impro_freq16_fft = _proto("impro_freq16_fft", None, [Freq16Ptr, Img16Ptr])
impro_img16_inverse_fft = _proto("impro_img16_inverse_fft", None, [Img16Ptr, Freq16Ptr])
impro_img16_add_saturate = _proto("impro_img16_add_saturate", None, [Img16Ptr, Img16Ptr])
impro_img16_add_wrap = _proto("impro_img16_add_wrap", None, [Img16Ptr, Img16Ptr])
impro_img16_diff_saturate = _proto("impro_img16_diff_saturate", None, [Img16Ptr, Img16Ptr])
impro_img16_diff_wrap = _proto("impro_img16_diff_wrap", None, [Img16Ptr, Img16Ptr])
impro_img16_avg = _proto("impro_img16_avg", None, [Img16Ptr, Img16Ptr])
impro_img16_min = _proto("impro_img16_min", None, [Img16Ptr, Img16Ptr])
impro_img16_max = _proto("impro_img16_max", None, [Img16Ptr, Img16Ptr])
impro_img16_harm_avg = _proto("impro_img16_harm_avg", None, [Img16Ptr, Img16Ptr])
impro_img16_geom_avg = _proto("impro_img16_geom_avg", None, [Img16Ptr, Img16Ptr])
impro_img16_and = _proto("impro_img16_and", None, [Img16Ptr, Img16Ptr])
impro_img16_or = _proto("impro_img16_or", None, [Img16Ptr, Img16Ptr])
impro_img16_xor = _proto("impro_img16_xor", None, [Img16Ptr, Img16Ptr])
impro_img16_not = _proto("impro_img16_not", None, [Img16Ptr])

impro_hist_alloc = _proto("impro_hist_alloc", Hist256Ptr, [])
impro_hist_free = _proto("impro_hist_free", None, [Hist256Ptr])
impro_hist_clear = _proto("impro_hist_clear", None, [Hist256Ptr])
impro_hist_size = _proto("impro_hist_size", ctypes.c_uint32, [Hist256Ptr])
impro_hist_bin = _proto("impro_hist_bin", ctypes.c_uint32, [Hist256Ptr, ctypes.c_uint8])
impro_hist_copy_counts = _proto("impro_hist_copy_counts", None, [Hist256Ptr, ctypes.POINTER(ctypes.c_uint32)])
impro_hist_add_saturate = _proto("impro_hist_add_saturate", None, [Hist256Ptr, Hist256Ptr])
impro_hist_diff_saturate = _proto("impro_hist_diff_saturate", None, [Hist256Ptr, Hist256Ptr])
impro_hist_and = _proto("impro_hist_and", None, [Hist256Ptr, Hist256Ptr])
impro_hist_or = _proto("impro_hist_or", None, [Hist256Ptr, Hist256Ptr])
impro_hist_xor = _proto("impro_hist_xor", None, [Hist256Ptr, Hist256Ptr])
impro_hist_not = _proto("impro_hist_not", None, [Hist256Ptr])
impro_ca_alloc = _proto("impro_ca_alloc", OpaquePtr, [ctypes.c_uint16, ctypes.POINTER(ctypes.c_int16), ctypes.c_uint32])
impro_ca_free = _proto("impro_ca_free", None, [OpaquePtr])
impro_hist_convolve = _proto("impro_hist_convolve", None, [OpaquePtr, Hist256Ptr, Hist256Ptr])

impro_bw_to_gray = _proto("impro_bw_to_gray", None, [ImgBwPtr, Img256Ptr])
impro_bw_skeletonize = _proto("impro_bw_skeletonize", None, [ImgBwPtr, ImgBwPtr])
impro_bw_and = _proto("impro_bw_and", None, [ImgBwPtr, ImgBwPtr])
impro_bw_or = _proto("impro_bw_or", None, [ImgBwPtr, ImgBwPtr])
impro_bw_xor = _proto("impro_bw_xor", None, [ImgBwPtr, ImgBwPtr])
impro_bw_not = _proto("impro_bw_not", None, [ImgBwPtr])
impro_bw_segment = _proto("impro_bw_segment", None, [ImgBwPtr, Img256Ptr, ctypes.c_uint8])
impro_bw_segment4 = _proto("impro_bw_segment4", None, [ImgBwPtr, Img256Ptr])
impro_bw_segment8 = _proto("impro_bw_segment8", None, [ImgBwPtr, Img256Ptr])
impro_bw_measure = _proto(
    "impro_bw_measure",
    ctypes.c_uint8,
    [Img256Ptr, ctypes.c_uint8, ctypes.POINTER(ImproFeatures)],
)
impro_bw_fill_holes = _proto("impro_bw_fill_holes", None, [ImgBwPtr, ImgBwPtr, ctypes.c_uint8])
impro_bw_fill_holes4 = _proto("impro_bw_fill_holes4", None, [ImgBwPtr, ImgBwPtr])
impro_bw_fill_holes8 = _proto("impro_bw_fill_holes8", None, [ImgBwPtr, ImgBwPtr])
impro_bw_erode = _proto("impro_bw_erode", None, [ImgBwPtr, ImgBwPtr, OpaquePtr])
impro_bw_dilate = _proto("impro_bw_dilate", None, [ImgBwPtr, ImgBwPtr, OpaquePtr])

impro_shape_free = _proto("impro_shape_free", None, [OpaquePtr])
impro_shape_alloc = _proto("impro_shape_alloc", OpaquePtr, [ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint32)])

impro_filter = _proto("impro_filter", None, [OpaquePtr, Img256Ptr, Img256Ptr])
impro_filter16 = _proto("impro_filter16", None, [OpaquePtr, Img16Ptr, Img16Ptr])

impro_img256_resample = _proto("impro_img256_resample", None, [Img256Ptr, Img256Ptr, ctypes.c_uint8])
impro_img256_resample_kernel = _proto("impro_img256_resample_kernel", None, [OpaquePtr, Img256Ptr, Img256Ptr])
impro_img256_crop = _proto("impro_img256_crop", None, [Img256Ptr, Img256Ptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint8])

impro_img16_resample = _proto("impro_img16_resample", None, [Img16Ptr, Img16Ptr, ctypes.c_uint8])
impro_img16_resample_kernel = _proto("impro_img16_resample_kernel", None, [OpaquePtr, Img16Ptr, Img16Ptr])
impro_img16_crop = _proto("impro_img16_crop", None, [Img16Ptr, Img16Ptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint8])
impro_kernel_free = _proto("impro_kernel_free", None, [OpaquePtr])
impro_kernel_zero_alloc = _proto("impro_kernel_zero_alloc", OpaquePtr, [ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(ctypes.c_int8)])
impro_kernel_unit_alloc = _proto("impro_kernel_unit_alloc", OpaquePtr, [ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32])
impro_kernel_nonlinear_alloc = _proto(
    "impro_kernel_nonlinear_alloc",
    OpaquePtr,
    [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32],
)
impro_kernel_nonlinear_custom_alloc = _proto(
    "impro_kernel_nonlinear_custom_alloc",
    OpaquePtr,
    [ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32],
)
