# impro.python — Python bindings for ImPro

`ctypes` wrappers for the [ImPro](https://github.com/AlgoCV/ipas.zig)
image-processing C library. The public API lives in `impro/__init__.py`
(`Img256`, `ImgBw`, `Hist256`, enums, ...); `impro/_ffi.py` loads the dynamic
bridge library `libimpro_python.{dylib,so,dll}` at import time.

## Loading the C library

The prebuilt, desktop-only C binaries live in the [`impro.c`](../impro.c) binary
distribution, vendored here as the `impro.c` git submodule:

```sh
git submodule update --init
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

`_ffi.py` searches `impro.c/lib/<os>-<arch>/` for the bridge library based on the
running platform. Set `IMPRO_LIB_DIR` to override the directory that contains it
(e.g. to point at a fresh `zig build python-libs` output).
