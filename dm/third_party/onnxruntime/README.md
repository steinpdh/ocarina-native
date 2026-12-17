# ONNX Runtime's C API header

`onnxruntime_c_api.h` from ONNX Runtime 1.21.0 (`ORT_API_VERSION` 21), as Maven Central's `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.21.0` ships it in its `headers/` folder, unmodified. MIT (`LICENSE`).

`dm/android/npu_rt.c` includes it to call the ONNX Runtime library the player downloads from the launcher's NPU section (with Qualcomm's QNN runtime, which runs the upscaler network's matrix work on the NPU). The library itself is not in the repository or the APK.
