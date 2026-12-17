# Pools of interpreters of this process (Python 3.14's InterpreterPoolExecutor, each with its own GIL) for the packing app (spv_android.pool), safe for ctypes.
#
# CPython 3.14.10's ctypes keeps the table of its simple types in one process-wide static (Modules/_ctypes/cfield.c `formattable`), with no lock, and every
# interpreter's _ctypes writes it again when it loads (_ctypes_mod_exec calls _ctypes_init_fielddesc). The native integer types pass through code 0 there: their
# entry is copied from a fixed-width one with code 0, then given its code. An interpreter that makes a ctypes type in that moment gets NULL from
# _ctypes_get_fielddesc: "AttributeError: class must define a '_type_' attribute which must be a single character string ..." at ctypes/__init__.py's
# `class c_ushort`. Measured on the Mac: 8 workers importing spv_build.py (spirv_lib.py and xlate_lib.py import ctypes), 2 pools of 300 failed; importing ctypes in
# the main interpreter first did not prevent it. CPython's main branch fixes the cause (the table written once: _PyOnceFlag_CallOnce); 3.14.10, which the app
# carries, does not. So here each worker imports ctypes alone (a token in a queue), and no worker takes a job until every worker has: the table isn't written while
# any worker reads it (0 pools of 300 failed; a pool starts about 0.1 s later). Nothing else in this process may load ctypes in a new interpreter, or make a ctypes
# type, while a pool starts (spv_build.py's own ctypes calls run before and after its pools, not during their start).
#
# This module must not import ctypes, nor a module that does: a worker imports it to run _start.
import concurrent.futures as cf, os, sys

M_TSDS_COUNT_MAX = -202   # bionic's malloc.h (API 31)
_caches = False


def malloc_caches():
    """On Android, once in this process: Scudo's thread caches one a core. Android's Scudo shares 2 caches among all of a process's threads by default (its
    TSDRegistrySharedT<..., 8, 2>): 8 spirv-opt calls at once in this process waited on them. Measured on the Odin 3, 2,041 shaders' post-pass with 8 workers:
    5 min 5 s with libocn_spirv (37 min CPU), 1 min 59 s with 8 caches (15 min), 1 min 40 s with spirv-opt programs (12.4 min, each a process of its own: what
    remains is the contention 8 caches still have; one worker alone is faster with the library, 38.6 s to 42.4 s). Scudo takes up to 8 (its array)"""
    global _caches
    if _caches or sys.platform != 'android': return
    import ctypes   # (in the main interpreter: pool() calls this before its workers start)
    ctypes.CDLL(None).mallopt(M_TSDS_COUNT_MAX, os.cpu_count() or 8); _caches = True


def _start(lock, arrived, go, init=None, initargs=()):   # each worker, once, before its first job; then the pool's own initializer, if it has one
    try:
        lock.get()
        try: import ctypes   # noqa: F401
        finally: lock.put(None)
    finally: arrived.put(None)   # (also when the import failed: pool() would wait for it otherwise; the pool is then broken and its jobs fail)
    go.get()
    if init: init(*initargs)


def _executor(n, path, **k):
    """An InterpreterPoolExecutor whose interpreters start with this one's sys.path. A new interpreter has the path the process started with (the script's folder
    first): one put on sys.path since (a test's, or the app's if it sets the path so) was missing, and a worker could not import the module of its initializer or of
    its job ("No module named 'spv_android'"). The pool's initializer can't be a script in 3.14, so its worker context sets the path first (concurrent.futures.
    interpreter's WorkerContext, Python 3.14's own: the app carries 3.14.10)"""
    import concurrent.futures.interpreter as cfi

    class Context(cfi.WorkerContext):
        def initialize(self):
            init, self.initdata = self.initdata, None
            super().initialize()   # the interpreter and its results queue
            try:
                self.interp.exec(f'import sys; sys.path[:] = {path!r}')
                if init: self.run(init)
            except BaseException:
                self.finalize()
                raise

    class Pool(cf.InterpreterPoolExecutor):
        @classmethod
        def prepare_context(cls, initializer, initargs): return Context.prepare(initializer, initargs)

    return Pool(n, **k)


def pool(n, initializer=None, initargs=()):
    """A pool of n interpreters, with this one's sys.path, each started (ctypes imported, alone) before any of them takes a job. initializer(*initargs) then runs
    in each, as a process pool's does: it and the jobs are passed by name (a module's function, not a script's), their arguments pickled"""
    malloc_caches()
    from concurrent import interpreters
    lock, arrived, go = interpreters.create_queue(), interpreters.create_queue(), interpreters.create_queue()
    lock.put(None)
    ex = _executor(n, list(sys.path), initializer=_start, initargs=(lock, arrived, go, initializer, initargs))
    for _ in range(n): ex.submit(int)   # a worker a job, while none is idle: all n start now (they wait in _start)
    for _ in range(n): arrived.get()
    for _ in range(n): go.put(None)
    return ex
