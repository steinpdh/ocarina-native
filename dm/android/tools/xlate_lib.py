# dmsh_xlate's library form (dm/android/ondevice/xlate/Entry.cs: libdmsh_xlate.so on the phone, libdmsh_xlate.dylib on the Mac for tests), called in this
# process in place of the program: the phone's packing app may not start programs. spv_build.py takes it as --xlate <the library>.
# run() gives what subprocess.run gives for the program (exit code, standard output, standard error as text), through two files a call. ctypes releases the GIL for
# the call, so spv_build.py's threads translate at once, as its programs did. The library's output was checked byte for byte against the Mac's program
# (dm/android/ondevice/README.md).
import ctypes, os, subprocess, tempfile, threading
from pathlib import Path
import interp_pool   # beside this file

_libs, _lock = {}, threading.Lock()


def is_lib(path):
    return str(path).endswith(('.so', '.dylib'))


def _load(path):
    with _lock:
        if path not in _libs:
            interp_pool.malloc_caches()   # (Android: the translator's threads share Scudo's caches too; 5.9 s to 5.1 s for 2,041 shaders on the Odin 3)
            lib = ctypes.CDLL(path)
            lib.ocn_xlate_main.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.c_char_p, ctypes.c_char_p]
            lib.ocn_xlate_main.restype = ctypes.c_int
            _libs[path] = lib
        return _libs[path]


def run(path, args):
    """The translator's library at path with the program's arguments args → subprocess.CompletedProcess, as subprocess.run(..., capture_output=True, text=True)"""
    lib = _load(str(path))
    where = os.path.dirname(str(args[0])) if args and os.path.isfile(str(args[0])) else None   # beside the job file (the build's work folder on the game's drive)
    names = []
    for what in ('out', 'err'):
        fd, p = tempfile.mkstemp(prefix=f'xlate_{what}_', suffix='.txt', dir=where); os.close(fd); names.append(p)
    try:
        argv = (ctypes.c_char_p * len(args))(*[str(a).encode() for a in args])
        rc = lib.ocn_xlate_main(len(args), argv, names[0].encode(), names[1].encode())
        out, err = (Path(p).read_text(encoding='utf-8', errors='replace') for p in names)
    finally:
        for p in names:
            try: os.unlink(p)
            except OSError: pass
    return subprocess.CompletedProcess([str(path), *map(str, args)], rc, out, err)
