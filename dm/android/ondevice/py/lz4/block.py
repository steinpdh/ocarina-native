"""The packing app's stand-in for python-lz4's lz4.block, with the call the rewriter's nso.py and the shader split make: decompress (an LZ4 block, the room
for its output given, or a 4-byte size in front as python-lz4's store_size writes; dict: the bytes before it). It runs libocn_unpack's own LZ4 block decoder
(dm/android/ondevice/unpack); errors are LZ4BlockError, as python-lz4's."""
import ctypes, struct
import _ocn_unpack


class LZ4BlockError(Exception):
    pass


def decompress(source, uncompressed_size=-1, return_bytearray=False, dict=None):
    source = bytes(source)
    if uncompressed_size < 0:
        if len(source) < 4: raise LZ4BlockError('Input source data size too small')
        uncompressed_size, source = struct.unpack_from('<I', source)[0], source[4:]
    d = bytes(dict or b'')
    out = ctypes.create_string_buffer(max(uncompressed_size, 1))
    r = _ocn_unpack.lib().ocn_lz4_decompress(out, uncompressed_size, source, len(source), d, len(d))
    if r < 0: raise LZ4BlockError(f'Decompression failed: {_ocn_unpack.message(r)}')
    return bytearray(out.raw[:r]) if return_bytearray else out.raw[:r]
