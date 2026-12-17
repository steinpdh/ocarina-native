"""libocn_unpack through ctypes, for the zbic and lz4.block stand-ins beside this file (dm/android/ondevice/unpack/README.md). The library is
OCN_UNPACK_LIB when it is set (the Mac's tests), else libocn_unpack.so from the app's own native libraries."""
import ctypes, os

_lib = None


def lib():
    global _lib
    if _lib is None:
        L = ctypes.CDLL(os.environ.get('OCN_UNPACK_LIB') or 'libocn_unpack.so')
        L.ocn_zbic_size.restype = ctypes.c_longlong
        L.ocn_zbic_size.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        L.ocn_zbic_decompress.restype = ctypes.c_longlong
        L.ocn_zbic_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        L.ocn_lz4_decompress.restype = ctypes.c_longlong
        L.ocn_lz4_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        L.ocn_unpack_error.restype = ctypes.c_char_p
        L.ocn_unpack_error.argtypes = [ctypes.c_longlong]
        _lib = L
    return _lib


def message(code):
    return lib().ocn_unpack_error(code).decode()
