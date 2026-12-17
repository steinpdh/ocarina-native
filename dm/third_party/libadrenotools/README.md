# libadrenotools

From [bylaws/libadrenotools](https://github.com/bylaws/libadrenotools) at commit `8fae8ce` (2024-09-10), with its submodule `lib/linkernsbypass`
([bylaws/liblinkernsbypass](https://github.com/bylaws/liblinkernsbypass)) at `aa39758` (2024-09-07). BSD 2-Clause: `LICENSE`, and `lib/linkernsbypass/LICENSE` for the submodule.

Only what loading a custom Vulkan driver takes is kept, unmodified: `src/driver.cpp` with `include/adrenotools/`, the hook implementation and the `android_dlopen_ext` hook
(`src/hook/hook_impl.*`, `hook_impl_params.h`, `kgsl.h`, `main_hook.c`) and liblinkernsbypass's sources. Left out: the BC enabler (`bcenabler.*`, `gen/`), the file-redirect
and GSL-allocation hooks (`file_redirect_hook.c`, `gsl_alloc_hook.c`, which only `ADRENOTOOLS_DRIVER_FILE_REDIRECT` and `ADRENOTOOLS_DRIVER_GPU_MAPPING_IMPORT` load), `tools/`
and the CMake files.

`dm/android/CMakeLists.txt` builds three libraries from it, which every APK carries in `lib/arm64-v8a/`: `libadrenotools.so` (liblinkernsbypass inside), `libhook_impl.so` and
`libmain_hook.so`. The host opens `libadrenotools.so` only when `DM_VK_DRIVER` names a driver (`dm/android/vk_driver.c`): liblinkernsbypass's constructor patches the
linker's `dlopen` page as it loads, which a run on the system's driver should not do.

## The driver experiment's changes (branch `drv-experiment`, 2026-12-12)

Not upstream's code any more in two places, for running Qualcomm's driver 512.891.17 unmodified on Android 15:

- `src/hook/file_redirect_hook.c` is back (upstream's, unchanged): `libfile_redirect_hook.so`, loaded into the driver's namespace with `ADRENOTOOLS_DRIVER_FILE_REDIRECT`, whose
  `fopen` goes to `hook_fopen`. `hook_fopen` (`hook_impl.cpp`) now redirects only a file that exists under the redirect folder and opens every other path as it is: the
  driver also opens `/sys` and `/proc` files, and only its settings file (`/data/vendor/gpu/qgl_config.txt`, `DM_VK_DRIVER_QGL`) is given to it.
- `src/hook/binder36_hook.c` is new: `libbinder36_hook.so`, one function, `AIBinder_Class_setTransactionCodeToFunctionNameMap`, which does nothing. `hook_impl.cpp` loads
  it into a custom driver's namespace (globally, ahead of the driver) when the system's `libbinder_ndk.so` has no such function (Android 15 and older): the driver's AIDL
  stub library calls it from a static constructor (a name table for tracing), and without it the driver cannot be linked.

`dm/android/CMakeLists.txt` builds both, and `scripts/build_android_from_nsp.py` (`VK_DRIVER_LIBS`) packs them.
