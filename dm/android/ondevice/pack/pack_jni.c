// The packing app's Python: python.org's Android build (libpython3.14.so) run in PackService's own process (PackService.java), as pyrun.c runs it under adb.
// PackService.python(vars, args, log): each "KEY=VALUE" of vars set in the environment (PYTHONHOME, PYTHONMALLOC=mimalloc and the tools' own: PackService.java says
// which), stdout and stderr appended to the file log, then Python's own main with args (args[0] the program's name, then a script and its arguments). Returns its exit
// status. Python is started once a process: the service's process ends after the run (PackService.java), so the next run gets a fresh one.
#include <Python.h>
#include <fcntl.h>
#include <jni.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

JNIEXPORT jint JNICALL Java_org_nxnative_android_PackService_python(JNIEnv *env, jclass cls, jobjectArray vars, jobjectArray args, jstring log) {
    (void)cls;
    jsize nv = (*env)->GetArrayLength(env, vars), na = (*env)->GetArrayLength(env, args);
    for (jsize i = 0; i < nv; i++) {
        jstring s = (jstring)(*env)->GetObjectArrayElement(env, vars, i); const char *kv = (*env)->GetStringUTFChars(env, s, NULL);
        const char *eq = strchr(kv, '=');
        if (eq && eq > kv) { char *k = strndup(kv, (size_t)(eq - kv)); if (k) { setenv(k, eq + 1, 1); free(k); } }
        (*env)->ReleaseStringUTFChars(env, s, kv); (*env)->DeleteLocalRef(env, s);
    }
    const char *lp = (*env)->GetStringUTFChars(env, log, NULL);
    int fd = open(lp, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    (*env)->ReleaseStringUTFChars(env, log, lp);
    if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); close(fd); }
    char **argv = calloc((size_t)na + 1, sizeof *argv);
    if (!argv) return 120;
    for (jsize i = 0; i < na; i++) {
        jstring s = (jstring)(*env)->GetObjectArrayElement(env, args, i); const char *a = (*env)->GetStringUTFChars(env, s, NULL);
        argv[i] = strdup(a);
        (*env)->ReleaseStringUTFChars(env, s, a); (*env)->DeleteLocalRef(env, s);
        if (!argv[i]) return 120;
    }
    return Py_BytesMain((int)na, argv);
}
