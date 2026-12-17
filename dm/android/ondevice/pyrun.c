// A command-line Python for adb shell tests on the phone: python.org's Android build (libpython3.14.so) behind a main(), as python3 is.
// Run as: PYTHONHOME=<prefix> LD_LIBRARY_PATH=<prefix>/lib ./pyrun <script> [args]
// The app embeds the same library through its own entry instead of this program: an app may not start programs from its data folder.
// Build: clang --target=aarch64-linux-android31 -I<prefix>/include/python3.14 pyrun.c -L<prefix>/lib -lpython3.14 -o pyrun
#include <Python.h>

int main(int argc, char **argv) { return Py_BytesMain(argc, argv); }
