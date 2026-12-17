// (nxnative, not part of libadrenotools) AIBinder_Class_setTransactionCodeToFunctionNameMap, which Android 16's libbinder_ndk.so has (LIBBINDER_NDK36) and older ones
// lack: an AIDL stub built for Android 16 calls it once per interface to name its transactions for traces. Defined here, doing nothing, for a driver package whose
// stubs import it; hook_impl.cpp loads this library into the driver's namespace (RTLD_GLOBAL) when the system's libbinder_ndk.so has no such symbol
#include <stddef.h>

struct AIBinder_Class;
__attribute__((visibility("default"))) void AIBinder_Class_setTransactionCodeToFunctionNameMap(struct AIBinder_Class *clazz, const char **map, size_t n) {
	(void)clazz; (void)map; (void)n;
}
