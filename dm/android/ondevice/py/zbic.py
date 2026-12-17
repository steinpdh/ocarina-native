"""The packing app's stand-in for PyPI's zbic (GPL-2.0, not in the APK), with the one call the rewriter's nso.py makes: decompress, for the ZBIC segments of
system 22.0.0+ NSO modules. It runs libocn_unpack (dm/android/ondevice/unpack: upstream zstd's decoder with our own ZBIC table reader); errors are zbic.error,
as the package's."""
import ctypes
import _ocn_unpack


class error(Exception):
    pass


def decompress(data):
    data = bytes(data)
    L = _ocn_unpack.lib()
    n = L.ocn_zbic_size(data, len(data))
    if n < 0: raise error('ZBIC data is invalid' if n == -2 else 'ZBIC frame does not give its size')
    out = ctypes.create_string_buffer(max(n, 1))
    r = L.ocn_zbic_decompress(out, n, data, len(data))
    if r < 0: raise error(_ocn_unpack.message(r))
    if r != n: raise error(f'ZBIC frame gives {n} bytes, its blocks {r}')
    return out.raw[:r]
