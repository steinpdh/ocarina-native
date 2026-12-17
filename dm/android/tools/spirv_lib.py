# SPIRV-Tools' optimizer and validator as calls in this process (libocn_spirv: dm/android/ondevice/spirv/ocn_spirv.cpp, built by build_spirv_tools.sh), in place
# of the spirv-opt and spirv-val programs. The phone's packing app may not start programs, so it sets SPIRV_LIB to the library. Unset (the Mac's packs), the tools run the
# programs as before.
#
# A call gives what the program gives for the same command line (ocn_spirv.cpp follows the programs' own handling of the tools' flags). The output was checked byte
# for byte against Homebrew's programs on the Mac and on the phone (dm/android/ondevice/README.md).
# ctypes releases the GIL for the call. Each interpreter loads the library through its own ctypes, and the library takes calls from several threads at once.
import ctypes, os

IN_PROCESS = 'SPIRV-Tools in this process ($SPIRV_LIB)'   # what spv_android.spirv_opt() / spirv_val() return in place of a program's path when SPIRV_LIB is set
MSG = 4096
_lib = None


def path():
    return os.environ.get('SPIRV_LIB') or None


def _load():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(path())
        u32p = ctypes.POINTER(ctypes.c_uint32)
        lib.ocn_spirv_opt.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(u32p),
                                      ctypes.POINTER(ctypes.c_size_t), ctypes.c_char_p, ctypes.c_size_t]
        lib.ocn_spirv_opt.restype = ctypes.c_int
        lib.ocn_spirv_val.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        lib.ocn_spirv_val.restype = ctypes.c_int
        lib.ocn_spirv_free.argtypes = [ctypes.c_void_p]
        lib.ocn_spirv_version.restype = ctypes.c_char_p
        _lib = lib
    return _lib


def version():
    return _load().ocn_spirv_version().decode()


def opt(flags, data):
    """data (a module's bytes) through spirv-opt <flags> → (the optimized bytes, or None where spirv-opt exits 1; its messages).
    A flag the library doesn't take raises ValueError: the tools' flags changed without ocn_spirv.cpp"""
    if len(data) % 4: return None, 'error: the module is not a whole number of words'   # spirv-opt's reader refuses it too
    lib = _load()
    fl = (ctypes.c_char_p * len(flags))(*[f.encode() for f in flags])
    out, n, msg = ctypes.POINTER(ctypes.c_uint32)(), ctypes.c_size_t(), ctypes.create_string_buffer(MSG)
    r = lib.ocn_spirv_opt(fl, len(flags), data, len(data) // 4, ctypes.byref(out), ctypes.byref(n), msg, MSG)
    text = msg.value.decode(errors='replace')
    if r < 0: raise ValueError(f'libocn_spirv refused spirv-opt {" ".join(flags)}: {text.strip()}')
    try: return (ctypes.string_at(out, n.value * 4) if r == 1 else None), text
    finally:
        if out: lib.ocn_spirv_free(out)


def val(env, data):
    """data validated as spirv-val --target-env <env> validates a file → (valid, its error lines)"""
    if len(data) % 4: return False, 'error: the module is not a whole number of words'
    msg = ctypes.create_string_buffer(MSG)
    r = _load().ocn_spirv_val(env.encode(), data, len(data) // 4, msg, MSG)
    text = msg.value.decode(errors='replace')
    if r < 0: raise ValueError(f'libocn_spirv refused --target-env {env}: {text.strip()}')
    return r == 1, text
