"""Safe Python wrappers for the ImPro C API."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Iterable, Sequence, Union

from . import _ffi as ffi

ByteSource = Union[bytes, bytearray, memoryview, Sequence[int]]


@dataclass(frozen=True)
class ImageDimensions:
    """Two-dimensional image extent accepted by ImPro."""

    cols: int
    rows: int

    def __post_init__(self) -> None:
        _uint("cols", self.cols, 16)
        _uint("rows", self.rows, 16)

    def is_valid(self) -> bool:
        """Returns true when both dimensions are non-zero."""

        return self.cols > 0 and self.rows > 0

    def element_count(self) -> int:
        """Returns the number of pixels represented by this extent."""

        return self.cols * self.rows


class Resampling(IntEnum):
    """Classic reconstruction strategy for resampling."""

    NEAREST = 0
    BILINEAR = 1
    BICUBIC = 2


class ImProError(Exception):
    """Base class for Python wrapper validation and conversion errors."""

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and getattr(other, "__dict__", None) == self.__dict__


class InvalidDimensions(ImProError):
    """At least one image dimension is zero."""

    def __init__(self, dimensions: ImageDimensions):
        self.dimensions = dimensions
        super().__init__(str(self))

    def __str__(self) -> str:
        return f"invalid image dimensions {self.dimensions.cols}x{self.dimensions.rows}"


class AllocationFailed(ImProError):
    """The C allocator failed to create the requested object."""

    def __init__(self, kind: str):
        self.kind = kind
        super().__init__(str(self))

    def __str__(self) -> str:
        return f"failed to allocate {self.kind}"


class IncompatibleDimensions(ImProError):
    """Two images have incompatible dimensions for the requested operation."""

    def __init__(self, expected: ImageDimensions, actual: ImageDimensions):
        self.expected = expected
        self.actual = actual
        super().__init__(str(self))

    def __str__(self) -> str:
        return (
            f"expected dimensions {self.expected.cols}x{self.expected.rows}, "
            f"got {self.actual.cols}x{self.actual.rows}"
        )


class InvalidElementCount(ImProError):
    """A replacement buffer does not match the image storage size."""

    def __init__(self, expected: int, actual: int):
        self.expected = expected
        self.actual = actual
        super().__init__(str(self))

    def __str__(self) -> str:
        return f"expected {self.expected} elements, got {self.actual}"


class IndexOutOfBounds(ImProError):
    """A row/column index is outside image bounds."""

    def __init__(self, row: int, col: int, dimensions: ImageDimensions):
        self.row = row
        self.col = col
        self.dimensions = dimensions
        super().__init__(str(self))

    def __str__(self) -> str:
        return f"index ({self.row}, {self.col}) is outside {self.dimensions.cols}x{self.dimensions.rows}"


class AliasingNotSupported(ImProError):
    """The underlying C API requires distinct source and destination images."""

    def __init__(self, operation: str):
        self.operation = operation
        super().__init__(str(self))

    def __str__(self) -> str:
        return f"{self.operation} requires distinct source and destination images"




class InvalidKernel(ImProError):
    """A histogram or grayscale kernel definition is invalid."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(str(self))

    def __str__(self) -> str:
        return f"invalid kernel: {self.reason}"


class InvalidShape(ImProError):
    """A binary morphology shape definition is invalid."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(str(self))

    def __str__(self) -> str:
        return f"invalid shape: {self.reason}"




class GrayOperation(Enum):
    """In-place grayscale operations exposed by the C API."""

    ADD_SATURATE = "add_saturate"
    ADD_WRAP = "add_wrap"
    DIFF_SATURATE = "diff_saturate"
    DIFF_WRAP = "diff_wrap"
    AVERAGE = "average"
    MINIMUM = "minimum"
    MAXIMUM = "maximum"
    HARMONIC_AVERAGE = "harmonic_average"
    GEOMETRIC_AVERAGE = "geometric_average"
    AND = "and"
    OR = "or"
    XOR = "xor"


class HistogramOperation(Enum):
    """In-place histogram operations exposed by the C API."""

    ADD_SATURATE = "add_saturate"
    DIFF_SATURATE = "diff_saturate"
    AND = "and"
    OR = "or"
    XOR = "xor"


class BinaryOperation(Enum):
    """In-place packed binary image operations exposed by the C API."""

    AND = "and"
    OR = "or"
    XOR = "xor"


class SegConn(Enum):
    """Pixel adjacency used by binary connected-component segmentation."""

    CROSS = "cross"
    SQUARE = "square"


class NonlinearOp(Enum):
    """Nonlinear reducer applied by a custom-dimension nonlinear kernel.

    ``MEDIAN`` requires the ``rows * cols`` window to be odd; even windows are
    rejected with :class:`InvalidKernel`.
    """

    MAX = "max"
    MIN = "min"
    AVG = "avg"
    HARM_AVG = "harm_avg"
    GEOM_AVG = "geom_avg"
    AND = "and"
    OR = "or"
    XOR = "xor"
    MEDIAN = "median"


class Img256:
    """Owned 8-bit grayscale image backed by ``Img256`` from the C API."""

    def __init__(self, cols: int, rows: int, pixels: ByteSource = None):
        dimensions = ImageDimensions(cols, rows)
        if not dimensions.is_valid():
            raise InvalidDimensions(dimensions)

        pointer = ffi.impro_img256_alloc(dimensions.cols, dimensions.rows)
        if not pointer:
            raise AllocationFailed("Img256")

        self._ptr = pointer
        self._dimensions = ImageDimensions(pointer.contents.cols, pointer.contents.rows)
        self._count = int(pointer.contents.size)
        self._assert_invariants()
        if pixels is not None:
            self.replace_pixels(pixels)

    @classmethod
    def from_pixels(cls, cols: int, rows: int, pixels: ByteSource) -> "Img256":
        """Allocates a grayscale image and copies row-major pixels into it."""

        return cls(cols, rows, pixels)


    @property
    def dimensions(self) -> ImageDimensions:
        """Image dimensions."""

        return self._dimensions

    @property
    def cols(self) -> int:
        """Number of columns in the image."""

        return self._dimensions.cols

    @property
    def rows(self) -> int:
        """Number of rows in the image."""

        return self._dimensions.rows

    def __len__(self) -> int:
        return self._count

    def close(self) -> None:
        """Frees the owned C image if it has not already been freed."""

        pointer = getattr(self, "_ptr", None)
        if not pointer:
            return
        ffi.impro_img256_free(pointer)
        self._ptr = None

    def read_pixels(self) -> list[int]:
        """Copies all pixels into a Python list."""

        return list(self._pixel_array())

    def replace_pixels(self, pixels: ByteSource) -> None:
        """Replaces all pixels from row-major byte data."""

        data = bytes(pixels)
        if len(data) != self._count:
            raise InvalidElementCount(self._count, len(data))
        ctypes.memmove(self._raw().pixels, data, self._count)


    def fft(self) -> "Freq256":
        """Computes the forward FFT of this image into a frequency-domain image.

        Allocates a fresh :class:`Fft` workspace internally; callers performing
        many transforms should allocate their own workspace and call
        :meth:`Fft.forward` directly.
        """

        return Freq256.from_image(self)

    @classmethod
    def from_inverse_fft(cls, source: "Freq256") -> "Img256":
        """Allocates and reconstructs a grayscale image from a frequency-domain image.

        Allocates a fresh :class:`Fft` workspace internally; callers performing
        many transforms should allocate their own workspace and call
        :meth:`Fft.inverse` directly.
        """

        _require_type("source", source, Freq256)
        image = cls(source.cols, source.rows)
        with Fft(source.cols, source.rows) as work:
            work.inverse(image, source)
        return image

    def apply(self, operation: GrayOperation, source: "Img256") -> None:
        """Applies an in-place binary grayscale operation using ``source``."""

        _require_type("source", source, Img256)
        self._require_same_dimensions(source.dimensions)
        _GRAY_FUNCTIONS[GrayOperation(operation)](self._ptr, source._ptr)

    def invert(self) -> None:
        """Applies bitwise NOT to this image in place."""

        ffi.impro_img256_not(self._ptr)

    def hist_scale(self, lo: int, hi: int) -> None:
        """Linearly stretches the ``[lo, hi]`` intensity range onto the full ``0..255`` diapason."""

        lo_v = _uint("lo", lo, 8)
        hi_v = _uint("hi", hi, 8)
        if lo_v >= hi_v:
            raise ValueError(f"invalid intensity range [{lo_v}, {hi_v}]")
        ffi.impro_img256_hist_scale(self._ptr, lo_v, hi_v)

    def hist_mask(self, lo: int, hi: int, replacement: int) -> None:
        """Replaces every pixel outside the inclusive ``[lo, hi]`` range with ``replacement``."""

        lo_v = _uint("lo", lo, 8)
        hi_v = _uint("hi", hi, 8)
        repl_v = _uint("replacement", replacement, 8)
        if lo_v > hi_v:
            raise ValueError(f"invalid intensity range [{lo_v}, {hi_v}]")
        ffi.impro_img256_hist_mask(self._ptr, lo_v, hi_v, repl_v)

    def hist_equalize(self) -> None:
        """Equalises the grayscale histogram of this image in-place."""

        ffi.impro_img256_hist_equalize(self._ptr)

    def threshold(self, destination: "ImgBw", threshold: int) -> None:
        """Thresholds this grayscale image into an existing packed binary image."""

        _require_type("destination", destination, ImgBw)
        self._require_same_dimensions(destination.dimensions)
        ffi.impro_img256_threshold(self._ptr, destination._ptr, _uint("threshold", threshold, 8))

    def thresholded(self, threshold: int) -> "ImgBw":
        """Creates a packed binary image by thresholding this grayscale image."""

        destination = ImgBw(self.cols, self.rows)
        self.threshold(destination, threshold)
        return destination

    def histogram_into(self, destination: "Hist256") -> None:
        """Builds a 256-bin histogram from this grayscale image."""

        _require_type("destination", destination, Hist256)
        ffi.impro_img256_histogram(self._ptr, destination._ptr)

    def histogram(self) -> "Hist256":
        """Creates a 256-bin histogram from this grayscale image."""

        destination = Hist256()
        self.histogram_into(destination)
        return destination

    def filter(self, kernel: "Kernel256", destination: "Img256") -> None:
        """Applies ``kernel`` to this image and writes into ``destination``."""

        _require_type("kernel", kernel, Kernel256)
        _require_type("destination", destination, Img256)
        self._require_same_dimensions(destination.dimensions)
        if _same_ptr(self._ptr, destination._ptr):
            raise AliasingNotSupported("filter")
        ffi.impro_filter(kernel._ptr, self._ptr, destination._ptr)

    def filtered(self, kernel: "Kernel256") -> "Img256":
        """Creates a grayscale image by applying ``kernel`` to this image."""

        destination = Img256(self.cols, self.rows)
        self.filter(kernel, destination)
        return destination

    def resample_into(self, strategy: Resampling, destination: "Img256") -> None:
        """Resamples this image into ``destination`` using ``strategy``."""

        _require_type("destination", destination, Img256)
        if _same_ptr(self._ptr, destination._ptr):
            raise AliasingNotSupported("resample")
        ffi.impro_img256_resample(self._ptr, destination._ptr, int(strategy))

    def resample(self, cols: int, rows: int, strategy: Resampling) -> "Img256":
        """Creates a resampled image with the specified columns and rows using ``strategy``."""

        destination = Img256(cols, rows)
        self.resample_into(strategy, destination)
        return destination

    def resample_kernel_into(self, kernel: "Kernel256", destination: "Img256") -> None:
        """Resamples this image into ``destination`` using ``kernel``."""

        _require_type("kernel", kernel, Kernel256)
        _require_type("destination", destination, Img256)
        if _same_ptr(self._ptr, destination._ptr):
            raise AliasingNotSupported("resample_kernel")
        ffi.impro_img256_resample_kernel(kernel._ptr, self._ptr, destination._ptr)

    def resample_kernel(self, cols: int, rows: int, kernel: "Kernel256") -> "Img256":
        """Creates a resampled image with the specified columns and rows using ``kernel``."""

        destination = Img256(cols, rows)
        self.resample_kernel_into(kernel, destination)
        return destination

    def crop_into(self, off_x: int, off_y: int, fill: int, destination: "Img256") -> None:
        """Crops or pads this image into ``destination`` at the specified offsets with a fill value."""

        _require_type("destination", destination, Img256)
        if _same_ptr(self._ptr, destination._ptr):
            raise AliasingNotSupported("crop")
        ffi.impro_img256_crop(
            self._ptr,
            destination._ptr,
            _sint("off_x", off_x, 32),
            _sint("off_y", off_y, 32),
            _uint("fill", fill, 8),
        )

    def crop(self, cols: int, rows: int, off_x: int, off_y: int, fill: int) -> "Img256":
        """Creates a cropped/padded image with the specified columns and rows."""

        destination = Img256(cols, rows)
        self.crop_into(off_x, off_y, fill, destination)
        return destination

    def _pixel_array(self) -> ctypes.Array:
        raw = self._raw()
        array_type = ctypes.c_uint8 * self._count
        return ctypes.cast(raw.pixels, ctypes.POINTER(array_type)).contents

    def _raw(self) -> ffi.Img256:
        if not self._ptr:
            raise ValueError("Img256 is closed")
        self._assert_invariants()
        return self._ptr.contents

    def _require_same_dimensions(self, actual: ImageDimensions) -> None:
        if self._dimensions != actual:
            raise IncompatibleDimensions(self._dimensions, actual)

    def _assert_invariants(self) -> None:
        raw = self._ptr.contents
        assert raw.cols == self._dimensions.cols, "Img256 column count must be immutable"
        assert raw.rows == self._dimensions.rows, "Img256 row count must be immutable"
        assert raw.size == self._count, "Img256 size field must be immutable while owned by Img256"
        assert self._count == self._dimensions.element_count(), "Img256 size must equal cols * rows"
        assert bool(raw.pixels), "Img256 pixel storage must be allocated"

    @classmethod
    def _from_owned_pointer(cls, pointer: ffi.Img256Ptr) -> "Img256":
        image = cls.__new__(cls)
        image._ptr = pointer
        image._dimensions = ImageDimensions(pointer.contents.cols, pointer.contents.rows)
        image._count = int(pointer.contents.size)
        image._assert_invariants()
        return image

    def __enter__(self) -> "Img256":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


@dataclass(frozen=True)
class Rgb:
    """One RGB pixel triplet (``u24``-equivalent) exposed by :class:`ImgRgb`."""

    r: int
    g: int
    b: int


class ImgRgb:
    """Owned 24-bit RGB image backed by ``ImgRgb`` from the C API.

    The packed byte buffer is ``len(self) * 3`` bytes long with three interleaved
    R/G/B channels per pixel. The only image-processing operation exposed is
    :meth:`split_channels`, which deinterleaves into three pre-allocated
    :class:`Img256` planes — every other algorithm consumes the grayscale planes.
    """

    def __init__(self, cols: int, rows: int, pixels: ByteSource = None):
        dimensions = ImageDimensions(cols, rows)
        if not dimensions.is_valid():
            raise InvalidDimensions(dimensions)

        pointer = ffi.impro_rgb_alloc(dimensions.cols, dimensions.rows)
        if not pointer:
            raise AllocationFailed("ImgRgb")

        self._ptr = pointer
        self._dimensions = ImageDimensions(pointer.contents.cols, pointer.contents.rows)
        self._count = int(pointer.contents.size)
        self._assert_invariants()
        if pixels is not None:
            self.replace_bytes(pixels)

    @classmethod
    def from_bytes(cls, cols: int, rows: int, bytes_in: ByteSource) -> "ImgRgb":
        """Allocates an RGB image and copies ``cols * rows * 3`` row-major bytes."""

        return cls(cols, rows, bytes_in)

    @property
    def dimensions(self) -> ImageDimensions:
        """Image dimensions."""

        return self._dimensions

    @property
    def cols(self) -> int:
        """Number of columns in the image."""

        return self._dimensions.cols

    @property
    def rows(self) -> int:
        """Number of rows in the image."""

        return self._dimensions.rows

    @property
    def byte_count(self) -> int:
        """Length of the packed pixel byte buffer (always ``len(self) * 3``)."""

        return self._count * 3

    def __len__(self) -> int:
        return self._count

    def close(self) -> None:
        """Frees the owned C image if it has not already been freed."""

        pointer = getattr(self, "_ptr", None)
        if not pointer:
            return
        ffi.impro_rgb_free(pointer)
        self._ptr = None

    def read_bytes(self) -> bytes:
        """Copies the packed pixel buffer into a Python ``bytes`` value."""

        return bytes(self._byte_array())

    def replace_bytes(self, bytes_in: ByteSource) -> None:
        """Replaces all packed pixels from ``cols * rows * 3`` row-major bytes."""

        data = bytes(bytes_in)
        if len(data) != self.byte_count:
            raise InvalidElementCount(self.byte_count, len(data))
        ctypes.memmove(self._raw().pixels, data, self.byte_count)

    def pixel(self, i: int) -> Rgb:
        """Returns the i-th RGB pixel triplet."""

        if i < 0 or i >= self._count:
            raise IndexError(i)
        buffer = self._byte_array()
        base = i * 3
        return Rgb(buffer[base], buffer[base + 1], buffer[base + 2])

    def set_pixel(self, i: int, value: Rgb) -> None:
        """Writes the i-th RGB pixel triplet."""

        if i < 0 or i >= self._count:
            raise IndexError(i)
        buffer = self._byte_array()
        base = i * 3
        buffer[base] = value.r
        buffer[base + 1] = value.g
        buffer[base + 2] = value.b

    def split_channels(self, dst_r: "Img256", dst_g: "Img256", dst_b: "Img256") -> None:
        """Deinterleaves this image into three pre-allocated grayscale planes.

        The three destinations must share this image's dimensions and must be
        three distinct, non-aliasing :class:`Img256` instances.
        """

        for name, value in (("dst_r", dst_r), ("dst_g", dst_g), ("dst_b", dst_b)):
            _require_type(name, value, Img256)
            self._require_same_dimensions(value.dimensions)
        pointers = {ctypes.addressof(dst_r._ptr.contents),
                    ctypes.addressof(dst_g._ptr.contents),
                    ctypes.addressof(dst_b._ptr.contents)}
        if len(pointers) != 3:
            raise AliasingNotSupported("split_channels")
        ffi.impro_rgb_split_channels(self._ptr, dst_r._ptr, dst_g._ptr, dst_b._ptr)

    def split(self) -> tuple["Img256", "Img256", "Img256"]:
        """Convenience wrapper that allocates the three destination planes."""

        dst_r = Img256(self.cols, self.rows)
        dst_g = Img256(self.cols, self.rows)
        dst_b = Img256(self.cols, self.rows)
        self.split_channels(dst_r, dst_g, dst_b)
        return dst_r, dst_g, dst_b

    def _byte_array(self) -> ctypes.Array:
        raw = self._raw()
        array_type = ctypes.c_uint8 * self.byte_count
        return ctypes.cast(raw.pixels, ctypes.POINTER(array_type)).contents

    def _raw(self) -> ffi.ImgRgb:
        if not self._ptr:
            raise ValueError("ImgRgb is closed")
        self._assert_invariants()
        return self._ptr.contents

    def _require_same_dimensions(self, actual: ImageDimensions) -> None:
        if self._dimensions != actual:
            raise IncompatibleDimensions(self._dimensions, actual)

    def _assert_invariants(self) -> None:
        raw = self._ptr.contents
        assert raw.cols == self._dimensions.cols, "ImgRgb column count must be immutable"
        assert raw.rows == self._dimensions.rows, "ImgRgb row count must be immutable"
        assert raw.size == self._count, "ImgRgb size field must be immutable while owned by ImgRgb"
        assert self._count == self._dimensions.element_count(), "ImgRgb size must equal cols * rows"
        assert bool(raw.pixels), "ImgRgb pixel storage must be allocated"

    def __enter__(self) -> "ImgRgb":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Fft:
    """Owned FFT scratch + precomputed twiddle workspace backed by ``Fft`` from
    the C API. Allocate once for a given ``cols x rows`` and reuse across many
    transforms of the same size; the scratch planes are cleared on entry to
    every transform so the workspace serves both forward and inverse FFTs.
    """

    def __init__(self, cols: int, rows: int):
        dimensions = ImageDimensions(cols, rows)
        if not dimensions.is_valid():
            raise InvalidDimensions(dimensions)

        pointer = ffi.impro_fft_alloc(dimensions.cols, dimensions.rows)
        if not pointer:
            raise AllocationFailed("Fft")

        self._ptr = pointer
        self._dimensions = ImageDimensions(pointer.contents.cols, pointer.contents.rows)

    @property
    def dimensions(self) -> ImageDimensions:
        """Workspace dimensions."""

        return self._dimensions

    @property
    def cols(self) -> int:
        """Number of columns in the workspace."""

        return self._dimensions.cols

    @property
    def rows(self) -> int:
        """Number of rows in the workspace."""

        return self._dimensions.rows

    def close(self) -> None:
        """Frees the owned C workspace if it has not already been freed."""

        pointer = getattr(self, "_ptr", None)
        if pointer:
            ffi.impro_fft_free(pointer)
            self._ptr = None

    def forward(self, frequency: "Freq256", image: "Img256") -> None:
        """Computes the forward FFT of ``image`` into ``frequency`` using this
        workspace's precomputed twiddles and scratch buffers.
        """

        _require_type("frequency", frequency, Freq256)
        _require_type("image", image, Img256)
        if frequency.dimensions != self._dimensions:
            raise IncompatibleDimensions(self._dimensions, frequency.dimensions)
        if frequency.dimensions != image.dimensions:
            raise IncompatibleDimensions(frequency.dimensions, image.dimensions)
        ffi.impro_fft_forward(self._ptr, frequency._ptr, image._ptr)

    def inverse(self, image: "Img256", frequency: "Freq256") -> None:
        """Reconstructs ``image`` from ``frequency`` using this workspace's
        scratch + twiddle buffers (cleared on entry).
        """

        _require_type("image", image, Img256)
        _require_type("frequency", frequency, Freq256)
        if frequency.dimensions != self._dimensions:
            raise IncompatibleDimensions(self._dimensions, frequency.dimensions)
        if image.dimensions != frequency.dimensions:
            raise IncompatibleDimensions(frequency.dimensions, image.dimensions)
        ffi.impro_fft_inverse(self._ptr, image._ptr, frequency._ptr)

    def __enter__(self) -> "Fft":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Freq256:
    """Owned 2D frequency spectrum backed by ``Freq256`` from the C API."""

    def __init__(self, cols: int, rows: int):
        dimensions = ImageDimensions(cols, rows)
        if not dimensions.is_valid():
            raise InvalidDimensions(dimensions)

        pointer = ffi.impro_freq256_alloc(dimensions.cols, dimensions.rows)
        if not pointer:
            raise AllocationFailed("Freq256")

        self._ptr = pointer
        self._dimensions = ImageDimensions(pointer.contents.cols, pointer.contents.rows)
        self._count = int(pointer.contents.size)
        self._assert_invariants()

    @classmethod
    def from_image(cls, image: Img256) -> "Freq256":
        """Allocates and fills a frequency-domain image from a grayscale image.

        Allocates a fresh :class:`Fft` workspace internally.
        """

        _require_type("image", image, Img256)
        frequency = cls(image.cols, image.rows)
        with Fft(image.cols, image.rows) as work:
            work.forward(frequency, image)
        return frequency

    @property
    def dimensions(self) -> ImageDimensions:
        """Spectrum dimensions."""

        return self._dimensions

    @property
    def cols(self) -> int:
        """Number of columns in the spectrum."""

        return self._dimensions.cols

    @property
    def rows(self) -> int:
        """Number of rows in the spectrum."""

        return self._dimensions.rows

    def __len__(self) -> int:
        return self._count

    def close(self) -> None:
        """Frees the owned C spectrum if it has not already been freed."""

        pointer = getattr(self, "_ptr", None)
        if pointer:
            ffi.impro_freq256_free(pointer)
            self._ptr = None

    def read_real(self) -> list[int]:
        """Copies the real coefficient plane into a Python list."""

        return list(self._plane_array("real"))

    def read_imag(self) -> list[int]:
        """Copies the imaginary coefficient plane into a Python list."""

        return list(self._plane_array("imag"))

    def _plane_array(self, field: str) -> ctypes.Array:
        raw = self._raw()
        array_type = ctypes.c_int32 * self._count
        return ctypes.cast(getattr(raw, field), ctypes.POINTER(array_type)).contents

    def _raw(self) -> ffi.Freq256:
        if not self._ptr:
            raise ValueError("Freq256 is closed")
        self._assert_invariants()
        return self._ptr.contents

    def _require_same_dimensions(self, actual: ImageDimensions) -> None:
        if self._dimensions != actual:
            raise IncompatibleDimensions(self._dimensions, actual)

    def _assert_invariants(self) -> None:
        raw = self._ptr.contents
        assert raw.cols == self._dimensions.cols, "Freq256 column count must be immutable"
        assert raw.rows == self._dimensions.rows, "Freq256 row count must be immutable"
        assert raw.size == self._count, "Freq256 size field must be immutable while owned by Freq256"
        assert self._count == self._dimensions.element_count(), "Freq256 size must equal cols * rows"
        assert bool(raw.real), "Freq256 real storage must be allocated"
        assert bool(raw.imag), "Freq256 imaginary storage must be allocated"

    def __enter__(self) -> "Freq256":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Img16:
    """Owned packed 4-bit grayscale image backed by ``Img16`` from the C API."""

    def __init__(self, cols: int, rows: int, pixels: ByteSource = None):
        dimensions = ImageDimensions(cols, rows)
        if not dimensions.is_valid():
            raise InvalidDimensions(dimensions)

        pointer = ffi.impro_img16_alloc(dimensions.cols, dimensions.rows)
        if not pointer:
            raise AllocationFailed("Img16")

        self._ptr = pointer
        self._dimensions = ImageDimensions(pointer.contents.cols, pointer.contents.rows)
        self._count = int(pointer.contents.size)
        self._byte_len = int(pointer.contents.byte_len)
        self._assert_invariants()
        if pixels is not None:
            self.replace_pixels(pixels)

    @classmethod
    def from_pixels(cls, cols: int, rows: int, pixels: ByteSource) -> "Img16":
        """Allocates a 4-bit grayscale image and copies row-major pixels into it."""

        return cls(cols, rows, pixels)

    @classmethod
    def from_img256(cls, source: Img256) -> "Img16":
        """Allocates and quantizes an 8-bit grayscale image into 4-bit grayscale."""

        _require_type("source", source, Img256)
        image = cls(source.cols, source.rows)
        ffi.impro_img16_from_gray(source._ptr, image._ptr)
        return image

    @property
    def dimensions(self) -> ImageDimensions:
        """Image dimensions."""

        return self._dimensions

    @property
    def cols(self) -> int:
        """Number of columns in the image."""

        return self._dimensions.cols

    @property
    def rows(self) -> int:
        """Number of rows in the image."""

        return self._dimensions.rows

    def __len__(self) -> int:
        return self._count

    def close(self) -> None:
        """Frees the owned C image if it has not already been freed."""

        pointer = getattr(self, "_ptr", None)
        if pointer:
            ffi.impro_img16_free(pointer)
            self._ptr = None

    def read_pixels(self) -> list[int]:
        """Unpacks all 4-bit pixels into a Python list."""

        raw = self._raw()
        packed = ctypes.cast(raw.pixels, ctypes.POINTER(ctypes.c_uint8 * self._byte_len)).contents
        out: list[int] = []
        for byte in packed:
            out.append(byte & 0x0F)
            if len(out) == self._count:
                break
            out.append((byte >> 4) & 0x0F)
        return out

    def replace_pixels(self, pixels: ByteSource) -> None:
        """Packs and replaces all pixels from row-major 4-bit values."""

        values = [_uint("pixel", int(pixel), 4) for pixel in pixels]
        if len(values) != self._count:
            raise InvalidElementCount(self._count, len(values))
        packed = bytearray(self._byte_len)
        for index, value in enumerate(values):
            byte_index = index >> 1
            if (index & 1) == 0:
                packed[byte_index] = value
            else:
                packed[byte_index] |= value << 4
        ctypes.memmove(self._raw().pixels, bytes(packed), self._byte_len)

    def to_img256(self) -> Img256:
        """Expands this 4-bit image into an 8-bit grayscale image."""

        destination = Img256(self.cols, self.rows)
        ffi.impro_img16_to_gray(self._ptr, destination._ptr)
        return destination

    def fft(self) -> "Freq16":
        """Computes the forward FFT of this image into a frequency-domain image."""

        return Freq16.from_image(self)

    def inverse_fft(self, source: "Freq16") -> None:
        """Reconstructs this image from a 4-bit frequency-domain image."""

        _require_type("source", source, Freq16)
        self._require_same_dimensions(source.dimensions)
        ffi.impro_img16_inverse_fft(self._ptr, source._ptr)

    @classmethod
    def from_inverse_fft(cls, source: "Freq16") -> "Img16":
        """Allocates and reconstructs a 4-bit image from a frequency-domain image."""

        _require_type("source", source, Freq16)
        image = cls(source.cols, source.rows)
        image.inverse_fft(source)
        return image

    def apply(self, operation: GrayOperation, source: "Img16") -> None:
        """Applies an in-place binary 4-bit grayscale operation using ``source``."""

        _require_type("source", source, Img16)
        self._require_same_dimensions(source.dimensions)
        _GRAY16_FUNCTIONS[GrayOperation(operation)](self._ptr, source._ptr)

    def invert(self) -> None:
        """Applies bitwise NOT to this image in place."""

        ffi.impro_img16_not(self._ptr)

    def threshold(self, destination: "ImgBw", threshold: int) -> None:
        """Thresholds this 4-bit image into an existing packed binary image."""

        _require_type("destination", destination, ImgBw)
        self._require_same_dimensions(destination.dimensions)
        ffi.impro_img16_threshold(self._ptr, destination._ptr, _uint("threshold", threshold, 4))

    def thresholded(self, threshold: int) -> "ImgBw":
        """Creates a packed binary image by thresholding this 4-bit image."""

        destination = ImgBw(self.cols, self.rows)
        self.threshold(destination, threshold)
        return destination

    def filter(self, kernel: "Kernel256", destination: "Img16") -> None:
        """Applies ``kernel`` to this image and writes into ``destination``."""

        _require_type("kernel", kernel, Kernel256)
        _require_type("destination", destination, Img16)
        self._require_same_dimensions(destination.dimensions)
        if _same_ptr(self._ptr, destination._ptr):
            raise AliasingNotSupported("filter")
        ffi.impro_filter16(kernel._ptr, self._ptr, destination._ptr)

    def filtered(self, kernel: "Kernel256") -> "Img16":
        """Creates a 4-bit grayscale image by applying ``kernel`` to this image."""

        destination = Img16(self.cols, self.rows)
        self.filter(kernel, destination)
        return destination

    def resample_into(self, strategy: Resampling, destination: "Img16") -> None:
        """Resamples this image into ``destination`` using ``strategy``."""

        _require_type("destination", destination, Img16)
        if _same_ptr(self._ptr, destination._ptr):
            raise AliasingNotSupported("resample")
        ffi.impro_img16_resample(self._ptr, destination._ptr, int(strategy))

    def resample(self, cols: int, rows: int, strategy: Resampling) -> "Img16":
        """Creates a resampled image with the specified columns and rows using ``strategy``."""

        destination = Img16(cols, rows)
        self.resample_into(strategy, destination)
        return destination

    def resample_kernel_into(self, kernel: "Kernel256", destination: "Img16") -> None:
        """Resamples this image into ``destination`` using ``kernel``."""

        _require_type("kernel", kernel, Kernel256)
        _require_type("destination", destination, Img16)
        if _same_ptr(self._ptr, destination._ptr):
            raise AliasingNotSupported("resample_kernel")
        ffi.impro_img16_resample_kernel(kernel._ptr, self._ptr, destination._ptr)

    def resample_kernel(self, cols: int, rows: int, kernel: "Kernel256") -> "Img16":
        """Creates a resampled image with the specified columns and rows using ``kernel``."""

        destination = Img16(cols, rows)
        self.resample_kernel_into(kernel, destination)
        return destination

    def crop_into(self, off_x: int, off_y: int, fill: int, destination: "Img16") -> None:
        """Crops or pads this image into ``destination`` at the specified offsets with a fill value."""

        _require_type("destination", destination, Img16)
        if _same_ptr(self._ptr, destination._ptr):
            raise AliasingNotSupported("crop")
        ffi.impro_img16_crop(
            self._ptr,
            destination._ptr,
            _sint("off_x", off_x, 32),
            _sint("off_y", off_y, 32),
            _uint("fill", fill, 4),
        )

    def crop(self, cols: int, rows: int, off_x: int, off_y: int, fill: int) -> "Img16":
        """Creates a cropped/padded image with the specified columns and rows."""

        destination = Img16(cols, rows)
        self.crop_into(off_x, off_y, fill, destination)
        return destination

    def _raw(self) -> ffi.Img16:
        if not self._ptr:
            raise ValueError("Img16 is closed")
        self._assert_invariants()
        return self._ptr.contents

    def _require_same_dimensions(self, actual: ImageDimensions) -> None:
        if self._dimensions != actual:
            raise IncompatibleDimensions(self._dimensions, actual)

    def _assert_invariants(self) -> None:
        raw = self._ptr.contents
        assert raw.cols == self._dimensions.cols, "Img16 column count must be immutable"
        assert raw.rows == self._dimensions.rows, "Img16 row count must be immutable"
        assert raw.size == self._count, "Img16 size field must be immutable while owned by Img16"
        assert raw.byte_len == self._byte_len, "Img16 byte_len field must be immutable while owned by Img16"
        assert self._count == self._dimensions.element_count(), "Img16 size must equal cols * rows"
        assert self._byte_len == ((self._count + 1) >> 1), "Img16 byte_len must pack two pixels per byte"
        assert bool(raw.pixels), "Img16 pixel storage must be allocated"

    def __enter__(self) -> "Img16":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Freq16:
    """Owned 2D frequency spectrum backed by ``Freq16`` from the C API."""

    def __init__(self, cols: int, rows: int):
        dimensions = ImageDimensions(cols, rows)
        if not dimensions.is_valid():
            raise InvalidDimensions(dimensions)

        pointer = ffi.impro_freq16_alloc(dimensions.cols, dimensions.rows)
        if not pointer:
            raise AllocationFailed("Freq16")

        self._ptr = pointer
        self._dimensions = ImageDimensions(pointer.contents.cols, pointer.contents.rows)
        self._count = int(pointer.contents.size)
        self._assert_invariants()

    @classmethod
    def from_image(cls, image: Img16) -> "Freq16":
        """Allocates and fills a frequency-domain image from a 4-bit grayscale image."""

        _require_type("image", image, Img16)
        frequency = cls(image.cols, image.rows)
        frequency.fft(image)
        return frequency

    @property
    def dimensions(self) -> ImageDimensions:
        """Spectrum dimensions."""

        return self._dimensions

    @property
    def cols(self) -> int:
        """Number of columns in the spectrum."""

        return self._dimensions.cols

    @property
    def rows(self) -> int:
        """Number of rows in the spectrum."""

        return self._dimensions.rows

    def __len__(self) -> int:
        return self._count

    def close(self) -> None:
        """Frees the owned C spectrum if it has not already been freed."""

        pointer = getattr(self, "_ptr", None)
        if pointer:
            ffi.impro_freq16_free(pointer)
            self._ptr = None

    def read_real(self) -> list[int]:
        """Copies the real coefficient plane into a Python list."""

        return list(self._plane_array("real"))

    def read_imag(self) -> list[int]:
        """Copies the imaginary coefficient plane into a Python list."""

        return list(self._plane_array("imag"))

    def fft(self, image: Img16) -> None:
        """Computes the forward FFT of ``image`` into this spectrum."""

        _require_type("image", image, Img16)
        self._require_same_dimensions(image.dimensions)
        ffi.impro_freq16_fft(self._ptr, image._ptr)

    def _plane_array(self, field: str) -> ctypes.Array:
        raw = self._raw()
        array_type = ctypes.c_int32 * self._count
        return ctypes.cast(getattr(raw, field), ctypes.POINTER(array_type)).contents

    def _raw(self) -> ffi.Freq16:
        if not self._ptr:
            raise ValueError("Freq16 is closed")
        self._assert_invariants()
        return self._ptr.contents

    def _require_same_dimensions(self, actual: ImageDimensions) -> None:
        if self._dimensions != actual:
            raise IncompatibleDimensions(self._dimensions, actual)

    def _assert_invariants(self) -> None:
        raw = self._ptr.contents
        assert raw.cols == self._dimensions.cols, "Freq16 column count must be immutable"
        assert raw.rows == self._dimensions.rows, "Freq16 row count must be immutable"
        assert raw.size == self._count, "Freq16 size field must be immutable while owned by Freq16"
        assert self._count == self._dimensions.element_count(), "Freq16 size must equal cols * rows"
        assert bool(raw.real), "Freq16 real storage must be allocated"
        assert bool(raw.imag), "Freq16 imaginary storage must be allocated"

    def __enter__(self) -> "Freq16":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Hist256:
    """Owned fixed 256-bin histogram backed by ``Hist256`` from the C API."""

    BIN_COUNT = 256

    def __init__(self) -> None:
        pointer = ffi.impro_hist_alloc()
        if not pointer:
            raise AllocationFailed("Hist256")
        self._ptr = pointer

    @classmethod
    def from_image(cls, image: Img256) -> "Hist256":
        """Allocates and fills a histogram from a grayscale image."""

        histogram = cls()
        image.histogram_into(histogram)
        return histogram

    @property
    def size(self) -> int:
        """Number of pixels in the source image used to build this histogram."""

        return int(ffi.impro_hist_size(self._ptr))

    def close(self) -> None:
        """Frees the owned C histogram if it has not already been freed."""

        pointer = getattr(self, "_ptr", None)
        if pointer:
            ffi.impro_hist_free(pointer)
            self._ptr = None

    def clear(self) -> None:
        """Clears all bins and resets the source size to zero."""

        ffi.impro_hist_clear(self._ptr)

    def count(self, bin: int) -> int:
        """Reads one bin count."""

        return int(ffi.impro_hist_bin(self._ptr, _uint("bin", bin, 8)))

    def counts(self) -> list[int]:
        """Copies all 256 bin counts into a Python list."""

        counts = (ctypes.c_uint32 * self.BIN_COUNT)()
        ffi.impro_hist_copy_counts(self._ptr, counts)
        return list(counts)

    def apply(self, operation: HistogramOperation, source: "Hist256") -> None:
        """Applies an in-place histogram operation using ``source``."""

        _require_type("source", source, Hist256)
        _HISTOGRAM_FUNCTIONS[HistogramOperation(operation)](self._ptr, source._ptr)

    def invert(self) -> None:
        """Applies bin-wise bitwise NOT in place."""

        ffi.impro_hist_not(self._ptr)

    def convolve(self, kernel: "Ca256", destination: "Hist256") -> None:
        """Applies ``kernel`` to this histogram and writes into ``destination``."""

        _require_type("kernel", kernel, Ca256)
        _require_type("destination", destination, Hist256)
        ffi.impro_hist_convolve(kernel._ptr, self._ptr, destination._ptr)

    def convolved(self, kernel: "Ca256") -> "Hist256":
        """Creates a histogram by applying ``kernel`` to this histogram."""

        destination = Hist256()
        self.convolve(kernel, destination)
        return destination

    def __enter__(self) -> "Hist256":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class ImgBw:
    """Owned packed one-bit image backed by ``ImgBw`` from the C API."""

    def __init__(self, cols: int, rows: int) -> None:
        dimensions = ImageDimensions(cols, rows)
        if not dimensions.is_valid():
            raise InvalidDimensions(dimensions)

        pointer = ffi.impro_bw_alloc(dimensions.cols, dimensions.rows)
        if not pointer:
            raise AllocationFailed("ImgBw")

        self._ptr = pointer
        self._dimensions = ImageDimensions(pointer.contents.cols, pointer.contents.rows)
        self._stride = int(pointer.contents.stride)
        self._word_count = int(pointer.contents.total_words)
        self._assert_invariants()

    @property
    def dimensions(self) -> ImageDimensions:
        """Image dimensions."""

        return self._dimensions

    @property
    def cols(self) -> int:
        """Number of columns in the image."""

        return self._dimensions.cols

    @property
    def rows(self) -> int:
        """Number of rows in the image."""

        return self._dimensions.rows

    @property
    def stride(self) -> int:
        """Number of 32-bit words per row."""

        return self._stride

    @property
    def word_count(self) -> int:
        """Total number of 32-bit storage words."""

        return self._word_count

    def close(self) -> None:
        """Frees the owned C image if it has not already been freed."""

        pointer = getattr(self, "_ptr", None)
        if pointer:
            ffi.impro_bw_free(pointer)
            self._ptr = None

    def read_words(self) -> list[int]:
        """Copies all packed storage words into a Python list."""

        return list(self._word_array())

    def replace_words(self, words: Iterable[int]) -> None:
        """Replaces all packed storage words."""

        values = [_uint("word", word, 32) for word in words]
        if len(values) != self._word_count:
            raise InvalidElementCount(self._word_count, len(values))
        source = (ctypes.c_uint32 * self._word_count)(*values)
        ctypes.memmove(self._raw().pixels, source, ctypes.sizeof(source))

    def bit(self, row: int, col: int) -> bool:
        """Reads a single unpacked bit."""

        self._require_in_bounds(row, col)
        return bool(self._word_array()[self._word_index(row, col)] & self._bit_mask(col))

    def set_bit(self, row: int, col: int, value: bool = True) -> None:
        """Writes a single unpacked bit."""

        self._require_in_bounds(row, col)
        index = self._word_index(row, col)
        mask = self._bit_mask(col)
        fill = 0xFFFF_FFFF if value else 0
        words = self._word_array()
        words[index] = (int(words[index]) & ~mask) | (fill & mask)


    def apply(self, operation: BinaryOperation, source: "ImgBw") -> None:
        """Applies an in-place packed binary operation using ``source``."""

        _require_type("source", source, ImgBw)
        self._require_same_dimensions(source.dimensions)
        _BINARY_FUNCTIONS[BinaryOperation(operation)](self._ptr, source._ptr)

    def invert(self) -> None:
        """Applies bitwise NOT in place and clears row padding bits."""

        ffi.impro_bw_not(self._ptr)

    def to_img256_into(self, destination: Img256) -> None:
        """Expands this packed binary image into ``destination`` (one bits -> 255)."""

        _require_type("destination", destination, Img256)
        self._require_same_dimensions(destination.dimensions)
        ffi.impro_bw_to_gray(self._ptr, destination._ptr)

    def to_gray(self) -> Img256:
        """Creates a new 8-bit grayscale image by expanding this packed binary image."""

        destination = Img256(self.cols, self.rows)
        self.to_img256_into(destination)
        return destination

    def segment(self, destination: Img256, connection: SegConn) -> None:
        """Labels connected foreground components into ``destination``."""

        _require_type("destination", destination, Img256)
        self._require_same_dimensions(destination.dimensions)
        _SEGMENTATION_CONNECTION_FUNCTIONS[SegConn(connection)](self._ptr, destination._ptr)

    def segmented(self, connection: SegConn) -> Img256:
        """Creates a grayscale label image from binary connected components."""

        destination = Img256(self.cols, self.rows)
        self.segment(destination, connection)
        return destination

    def fill_holes_from(self, source: "ImgBw", connection: SegConn) -> None:
        """Fills holes in foreground components from ``source`` into this image."""

        _require_type("source", source, ImgBw)
        self._require_same_dimensions(source.dimensions)
        _FILL_HOLES_CONNECTION_FUNCTIONS[SegConn(connection)](source._ptr, self._ptr)

    def filled_holes(self, connection: SegConn) -> "ImgBw":
        """Creates a binary image by filling holes in this image."""

        destination = ImgBw(self.cols, self.rows)
        destination.fill_holes_from(self, connection)
        return destination

    def erode_from(self, source: "ImgBw", shape: "ShapeBw") -> None:
        """Applies binary erosion from ``source`` into this image."""

        self._apply_morphology("erosion", source, shape, ffi.impro_bw_erode)

    def dilate_from(self, source: "ImgBw", shape: "ShapeBw") -> None:
        """Applies binary dilation from ``source`` into this image."""

        self._apply_morphology("dilation", source, shape, ffi.impro_bw_dilate)

    def eroded(self, shape: "ShapeBw") -> "ImgBw":
        """Creates a binary image by eroding this image with ``shape``."""

        destination = ImgBw(self.cols, self.rows)
        destination.erode_from(self, shape)
        return destination

    def dilated(self, shape: "ShapeBw") -> "ImgBw":
        """Creates a binary image by dilating this image with ``shape``."""

        destination = ImgBw(self.cols, self.rows)
        destination.dilate_from(self, shape)
        return destination

    def skeletonize_from(self, source: "ImgBw") -> None:
        """Applies binary skeletonization (thinning) from ``source`` into this image."""

        _require_type("source", source, ImgBw)
        self._require_same_dimensions(source.dimensions)
        ffi.impro_bw_skeletonize(source._ptr, self._ptr)

    def skeletonized(self) -> "ImgBw":
        """Creates a binary image by skeletonizing this image."""

        destination = ImgBw(self.cols, self.rows)
        destination.skeletonize_from(self)
        return destination

    def _apply_morphology(self, operation: str, source: "ImgBw", shape: "ShapeBw", function: object) -> None:
        _require_type("source", source, ImgBw)
        _require_type("shape", shape, ShapeBw)
        self._require_same_dimensions(source.dimensions)
        if _same_ptr(self._ptr, source._ptr):
            raise AliasingNotSupported(operation)
        function(self._ptr, source._ptr, shape._ptr)

    def _word_array(self) -> ctypes.Array:
        raw = self._raw()
        array_type = ctypes.c_uint32 * self._word_count
        return ctypes.cast(raw.pixels, ctypes.POINTER(array_type)).contents

    def _raw(self) -> ffi.ImgBw:
        if not self._ptr:
            raise ValueError("ImgBw is closed")
        self._assert_invariants()
        return self._ptr.contents

    def _require_same_dimensions(self, actual: ImageDimensions) -> None:
        if self._dimensions != actual:
            raise IncompatibleDimensions(self._dimensions, actual)

    def _require_in_bounds(self, row: int, col: int) -> None:
        _uint("row", row, 16)
        _uint("col", col, 16)
        if row >= self.rows or col >= self.cols:
            raise IndexOutOfBounds(row, col, self._dimensions)

    def _word_index(self, row: int, col: int) -> int:
        return row * self._stride + (col >> 5)

    @staticmethod
    def _bit_mask(col: int) -> int:
        return 1 << (col & 31)

    def _assert_invariants(self) -> None:
        raw = self._ptr.contents
        assert raw.cols == self._dimensions.cols, "ImgBw column count must be immutable"
        assert raw.rows == self._dimensions.rows, "ImgBw row count must be immutable"
        assert raw.stride == self._stride, "ImgBw stride must be immutable"
        assert raw.total_words == self._word_count, "ImgBw word count must be immutable"
        assert self._word_count == self._stride * self.rows, "ImgBw total words must equal stride * rows"
        assert bool(raw.pixels), "ImgBw word storage must be allocated"

    def __enter__(self) -> "ImgBw":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Ca256:
    """Owned signed 1D histogram cellular-automation kernel backed by the C API."""

    def __init__(self, weights: Sequence[int], denominator: int = 1) -> None:
        values = [_sint("weight", weight, 16) for weight in weights]
        if not values:
            raise InvalidKernel("width must be greater than zero")
        if len(values) > Hist256.BIN_COUNT:
            raise InvalidKernel("width must not exceed 256")
        denominator = _uint("denominator", denominator, 32)
        if denominator == 0:
            raise InvalidKernel("denominator must be greater than zero")

        array = (ctypes.c_int16 * len(values))(*values)
        pointer = ffi.impro_ca_alloc(len(values), array, denominator)
        if not pointer:
            raise AllocationFailed("Ca256")
        self._ptr = pointer

    def close(self) -> None:
        """Frees the owned C kernel if it has not already been freed."""

        pointer = getattr(self, "_ptr", None)
        if pointer:
            ffi.impro_ca_free(pointer)
            self._ptr = None

    def __enter__(self) -> "Ca256":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class ShapeBw:
    """Owned binary morphology shape backed by the opaque C API type."""

    MAX_CUSTOM_ROWS = ffi.IMPRO_MAX_CUSTOM_SHAPE_ROWS
    MAX_CUSTOM_COLS = ffi.IMPRO_MAX_CUSTOM_SHAPE_COLS

    @classmethod
    def custom(cls, rows: int, cols: int, mask_words: Iterable[int]) -> "ShapeBw":
        """Allocates a custom packed binary morphology shape."""

        rows = _uint("rows", rows, 8)
        cols = _uint("cols", cols, 8)
        expected = cls._validate_custom_dimensions(rows, cols)
        values = [_uint("mask word", word, 32) for word in mask_words]
        if len(values) != expected:
            raise InvalidElementCount(expected, len(values))

        array = (ctypes.c_uint32 * len(values))(*values)
        pointer = ffi.impro_shape_alloc(rows, cols, array)
        if not pointer:
            raise AllocationFailed("ShapeBw")
        shape = cls.__new__(cls)
        shape._ptr = pointer
        return shape

    def close(self) -> None:
        """Frees the owned C shape if it has not already been freed."""

        pointer = getattr(self, "_ptr", None)
        if pointer:
            ffi.impro_shape_free(pointer)
            self._ptr = None

    @classmethod
    def _validate_custom_dimensions(cls, rows: int, cols: int) -> int:
        if rows == 0 or rows > cls.MAX_CUSTOM_ROWS:
            raise InvalidShape("rows must be in 1..=16")
        if cols == 0 or cols > cls.MAX_CUSTOM_COLS:
            raise InvalidShape("cols must be in 1..=16")
        return rows * ((cols + 31) >> 5)

    def __enter__(self) -> "ShapeBw":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Kernel256:
    """Owned grayscale filter kernel backed by the opaque C API type."""

    MAX_CUSTOM_ROWS = ffi.IMPRO_MAX_CUSTOM_KERNEL_ROWS
    MAX_CUSTOM_COLS = ffi.IMPRO_MAX_CUSTOM_KERNEL_COLS
    MAX_CUSTOM_NONLINEAR_ROWS = ffi.IMPRO_MAX_CUSTOM_NONLINEAR_ROWS
    MAX_CUSTOM_NONLINEAR_COLS = ffi.IMPRO_MAX_CUSTOM_NONLINEAR_COLS

    @classmethod
    def zero_sum(cls, rows: int, cols: int, weights: Sequence[int]) -> "Kernel256":
        """Allocates a custom signed zero-sum ``Kernel256``."""

        rows, cols = cls._validate_custom_dimensions(rows, cols, len(weights))
        values = [_sint("weight", weight, 8) for weight in weights]
        if sum(values) != 0:
            raise InvalidKernel("zero-sum weights must sum to zero")

        array = (ctypes.c_int8 * len(values))(*values)
        pointer = ffi.impro_kernel_zero_alloc(rows, cols, array)
        if not pointer:
            raise AllocationFailed("Kernel256")
        return cls._from_owned_pointer(pointer)

    @classmethod
    def unit_sum(cls, rows: int, cols: int, weights: Sequence[int], denominator: int) -> "Kernel256":
        """Allocates a custom unsigned unit-sum ``Kernel256``."""

        rows, cols = cls._validate_custom_dimensions(rows, cols, len(weights))
        values = [_uint("weight", weight, 8) for weight in weights]
        denominator = _uint("denominator", denominator, 32)
        if denominator == 0:
            raise InvalidKernel("denominator must be greater than zero")
        if sum(values) != denominator:
            raise InvalidKernel("unit weights must sum to denominator")

        array = (ctypes.c_uint8 * len(values))(*values)
        pointer = ffi.impro_kernel_unit_alloc(rows, cols, array, denominator)
        if not pointer:
            raise AllocationFailed("Kernel256")
        return cls._from_owned_pointer(pointer)

    @classmethod
    def nonlinear(cls, rows: int, cols: int, op: NonlinearOp) -> "Kernel256":
        """Allocates a custom-dimension nonlinear reducer kernel."""

        op = NonlinearOp(op)
        rows, cols = cls._validate_nonlinear_dimensions(rows, cols, op)
        pointer = ffi.impro_kernel_nonlinear_alloc(rows, cols, _NONLINEAR_OP_VALUES[op])
        if not pointer:
            raise AllocationFailed("Kernel256")
        return cls._from_owned_pointer(pointer)

    @classmethod
    def nonlinear_shape(
        cls,
        rows: int,
        cols: int,
        shape: Sequence[int],
        op: NonlinearOp,
    ) -> "Kernel256":
        """Allocates a custom-shape nonlinear kernel from a row-major 0/1 mask.

        Only ``MAX``/``MIN``/``AND``/``OR``/``XOR`` ops are supported;
        ``AVG``/``HARM_AVG``/``GEOM_AVG``/``MEDIAN`` raise ``InvalidKernel``
        because their reducers are not invariant under per-tap identity
        masking.
        """

        op = NonlinearOp(op)
        values = list(shape)
        rows, cols = cls._validate_nonlinear_shape(rows, cols, values, op)
        array = (ctypes.c_uint8 * len(values))(*values)
        pointer = ffi.impro_kernel_nonlinear_custom_alloc(
            rows, cols, array, _NONLINEAR_OP_VALUES[op]
        )
        if not pointer:
            raise AllocationFailed("Kernel256")
        return cls._from_owned_pointer(pointer)

    def close(self) -> None:
        """Frees the owned C kernel if it has not already been freed."""

        pointer = getattr(self, "_ptr", None)
        if pointer:
            ffi.impro_kernel_free(pointer)
            self._ptr = None

    @classmethod
    def _validate_custom_dimensions(cls, rows: int, cols: int, count: int) -> tuple[int, int]:
        rows = _uint("rows", rows, 8)
        cols = _uint("cols", cols, 8)
        if rows == 0 or rows > cls.MAX_CUSTOM_ROWS:
            raise InvalidKernel("rows must be in 1..=16")
        if cols == 0 or cols > cls.MAX_CUSTOM_COLS:
            raise InvalidKernel("cols must be in 1..=16")
        expected = rows * cols
        if count != expected:
            raise InvalidElementCount(expected, count)
        return rows, cols

    @classmethod
    def _validate_nonlinear_dimensions(cls, rows: int, cols: int, op: NonlinearOp) -> tuple[int, int]:
        rows = _uint("rows", rows, 8)
        cols = _uint("cols", cols, 8)
        if rows == 0 or rows > cls.MAX_CUSTOM_NONLINEAR_ROWS:
            raise InvalidKernel(
                f"rows must be in 1..={cls.MAX_CUSTOM_NONLINEAR_ROWS}"
            )
        if cols == 0 or cols > cls.MAX_CUSTOM_NONLINEAR_COLS:
            raise InvalidKernel(
                f"cols must be in 1..={cls.MAX_CUSTOM_NONLINEAR_COLS}"
            )
        if op is NonlinearOp.MEDIAN and (rows * cols) % 2 == 0:
            raise InvalidKernel("median requires an odd-sized window")
        return rows, cols

    @classmethod
    def _validate_nonlinear_shape(
        cls,
        rows: int,
        cols: int,
        shape: Sequence[int],
        op: NonlinearOp,
    ) -> tuple[int, int]:
        rows = _uint("rows", rows, 8)
        cols = _uint("cols", cols, 8)
        if rows == 0 or rows > cls.MAX_CUSTOM_NONLINEAR_ROWS:
            raise InvalidKernel(
                f"rows must be in 1..={cls.MAX_CUSTOM_NONLINEAR_ROWS}"
            )
        if cols == 0 or cols > cls.MAX_CUSTOM_NONLINEAR_COLS:
            raise InvalidKernel(
                f"cols must be in 1..={cls.MAX_CUSTOM_NONLINEAR_COLS}"
            )
        expected = rows * cols
        if len(shape) != expected:
            raise InvalidElementCount(expected, len(shape))
        if op in (
            NonlinearOp.AVG,
            NonlinearOp.HARM_AVG,
            NonlinearOp.GEOM_AVG,
            NonlinearOp.MEDIAN,
        ):
            raise InvalidKernel(
                "custom-shape nonlinear kernel supports only MAX/MIN/AND/OR/XOR"
            )
        any_active = False
        for weight in shape:
            if not isinstance(weight, int):
                raise TypeError("shape weights must be integers")
            if weight < 0 or weight > 1:
                raise InvalidKernel(
                    "custom-shape nonlinear weights must be 0 or 1"
                )
            if weight == 1:
                any_active = True
        if not any_active:
            raise InvalidKernel(
                "custom-shape nonlinear kernel requires at least one active tap"
            )
        return rows, cols

    @classmethod
    def _from_owned_pointer(cls, pointer: int) -> "Kernel256":
        kernel = cls.__new__(cls)
        kernel._ptr = pointer
        return kernel

    def __enter__(self) -> "Kernel256":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()




def _uint(name: str, value: int, bits: int) -> int:
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    upper = (1 << bits) - 1
    if value < 0 or value > upper:
        raise ValueError(f"{name} must be in 0..={upper}")
    return value


def _sint(name: str, value: int, bits: int) -> int:
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    lower = -(1 << (bits - 1))
    upper = (1 << (bits - 1)) - 1
    if value < lower or value > upper:
        raise ValueError(f"{name} must be in {lower}..={upper}")
    return value


def _same_ptr(lhs: ctypes._Pointer, rhs: ctypes._Pointer) -> bool:
    return ctypes.addressof(lhs.contents) == ctypes.addressof(rhs.contents)


def _require_type(name: str, value: object, expected_type: type) -> None:
    if not isinstance(value, expected_type):
        raise TypeError(f"{name} must be {expected_type.__name__}")


_GRAY_FUNCTIONS = {
    GrayOperation.ADD_SATURATE: ffi.impro_img256_add_saturate,
    GrayOperation.ADD_WRAP: ffi.impro_img256_add_wrap,
    GrayOperation.DIFF_SATURATE: ffi.impro_img256_diff_saturate,
    GrayOperation.DIFF_WRAP: ffi.impro_img256_diff_wrap,
    GrayOperation.AVERAGE: ffi.impro_img256_avg,
    GrayOperation.MINIMUM: ffi.impro_img256_min,
    GrayOperation.MAXIMUM: ffi.impro_img256_max,
    GrayOperation.HARMONIC_AVERAGE: ffi.impro_img256_harm_avg,
    GrayOperation.GEOMETRIC_AVERAGE: ffi.impro_img256_geom_avg,
    GrayOperation.AND: ffi.impro_img256_and,
    GrayOperation.OR: ffi.impro_img256_or,
    GrayOperation.XOR: ffi.impro_img256_xor,
}

_GRAY16_FUNCTIONS = {
    GrayOperation.ADD_SATURATE: ffi.impro_img16_add_saturate,
    GrayOperation.ADD_WRAP: ffi.impro_img16_add_wrap,
    GrayOperation.DIFF_SATURATE: ffi.impro_img16_diff_saturate,
    GrayOperation.DIFF_WRAP: ffi.impro_img16_diff_wrap,
    GrayOperation.AVERAGE: ffi.impro_img16_avg,
    GrayOperation.MINIMUM: ffi.impro_img16_min,
    GrayOperation.MAXIMUM: ffi.impro_img16_max,
    GrayOperation.HARMONIC_AVERAGE: ffi.impro_img16_harm_avg,
    GrayOperation.GEOMETRIC_AVERAGE: ffi.impro_img16_geom_avg,
    GrayOperation.AND: ffi.impro_img16_and,
    GrayOperation.OR: ffi.impro_img16_or,
    GrayOperation.XOR: ffi.impro_img16_xor,
}

_HISTOGRAM_FUNCTIONS = {
    HistogramOperation.ADD_SATURATE: ffi.impro_hist_add_saturate,
    HistogramOperation.DIFF_SATURATE: ffi.impro_hist_diff_saturate,
    HistogramOperation.AND: ffi.impro_hist_and,
    HistogramOperation.OR: ffi.impro_hist_or,
    HistogramOperation.XOR: ffi.impro_hist_xor,
}

_BINARY_FUNCTIONS = {
    BinaryOperation.AND: ffi.impro_bw_and,
    BinaryOperation.OR: ffi.impro_bw_or,
    BinaryOperation.XOR: ffi.impro_bw_xor,
}

_SEGMENTATION_CONNECTION_FUNCTIONS = {
    SegConn.CROSS: ffi.impro_bw_segment4,
    SegConn.SQUARE: ffi.impro_bw_segment8,
}

_FILL_HOLES_CONNECTION_FUNCTIONS = {
    SegConn.CROSS: ffi.impro_bw_fill_holes4,
    SegConn.SQUARE: ffi.impro_bw_fill_holes8,
}

_NONLINEAR_OP_VALUES = {
    NonlinearOp.MAX: ffi.IMPRO_NONLINEAR_MAX,
    NonlinearOp.MIN: ffi.IMPRO_NONLINEAR_MIN,
    NonlinearOp.AVG: ffi.IMPRO_NONLINEAR_AVG,
    NonlinearOp.HARM_AVG: ffi.IMPRO_NONLINEAR_HARM_AVG,
    NonlinearOp.GEOM_AVG: ffi.IMPRO_NONLINEAR_GEOM_AVG,
    NonlinearOp.AND: ffi.IMPRO_NONLINEAR_AND,
    NonlinearOp.OR: ffi.IMPRO_NONLINEAR_OR,
    NonlinearOp.XOR: ffi.IMPRO_NONLINEAR_XOR,
    NonlinearOp.MEDIAN: ffi.IMPRO_NONLINEAR_MEDIAN,
}

@dataclass(frozen=True)
class Feature:
    """Per-component descriptor returned by :func:`measure`.

    Mirrors the C ``ImproFeature`` layout. ``sum_x`` / ``sum_y`` are raw
    coordinate sums; the centroid is ``cx = sum_x / area``,
    ``cy = sum_y / area``.
    """

    x_min: int
    y_min: int
    x_max: int
    y_max: int
    area: int
    perimeter: int
    sum_x: int
    sum_y: int
    holes: int
    parts: int

    @classmethod
    def _from_ffi(cls, raw: ffi.ImproFeature) -> "Feature":
        return cls(
            x_min=int(raw.x_min), y_min=int(raw.y_min),
            x_max=int(raw.x_max), y_max=int(raw.y_max),
            area=int(raw.area), perimeter=int(raw.perimeter),
            sum_x=int(raw.sum_x), sum_y=int(raw.sum_y),
            holes=int(raw.holes), parts=int(raw.parts),
        )


@dataclass(frozen=True)
class Features:
    """Fixed-capacity result of :func:`measure`. ``items[0]`` is background
    (always zeroed); ``items[1:count + 1]`` are populated in label order."""

    count: int
    items: tuple

    @classmethod
    def _from_ffi(cls, raw: ffi.ImproFeatures) -> "Features":
        return cls(
            count=int(raw.count),
            items=tuple(Feature._from_ffi(raw.items[i]) for i in range(256)),
        )


def measure(seg: Img256, connection: SegConn) -> Features:
    """Extracts per-component features from the segmented label image ``seg``.

    ``seg`` must be the output of :meth:`ImgBw.segmented` (background `0`,
    labels `1..=255`). ``connection`` must match the adjacency used during
    segmentation; the dual connectivity is used internally to count holes.
    """

    _require_type("seg", seg, Img256)
    square = 1 if SegConn(connection) is SegConn.SQUARE else 0
    out = ffi.ImproFeatures()
    ok = ffi.impro_bw_measure(seg._ptr, square, ctypes.byref(out))
    if not ok:
        raise AllocationFailed("Features")
    return Features._from_ffi(out)


GrayImage = Img256
FrequencyImage = Freq256
Gray16Image = Img16
Frequency16Image = Freq16
BinaryImage = ImgBw
Histogram = Hist256
Kernel = Kernel256
Shape = ShapeBw
CaKernel = Ca256
Error = ImProError

__all__ = [
    "AliasingNotSupported",
    "AllocationFailed",
    "BinaryImage",
    "BinaryOperation",
    "Ca256",
    "Feature",
    "Features",
    "CaKernel",
    "Error",
    "Fft",
    "Freq256",
    "Freq16",
    "Frequency16Image",
    "FrequencyImage",
    "Gray16Image",
    "GrayImage",
    "GrayOperation",
    "Hist256",
    "Histogram",
    "HistogramOperation",
    "ImageDimensions",
    "ImProError",
    "Img256",
    "Img16",
    "ImgBw",
    "ImgRgb",
    "IncompatibleDimensions",
    "IndexOutOfBounds",
    "InvalidDimensions",
    "InvalidElementCount",
    "InvalidKernel",
    "InvalidShape",
    "Kernel",
    "Kernel256",
    "measure",
    "NonlinearOp",
    "Rgb",
    "Shape",
    "ShapeBw",
]
