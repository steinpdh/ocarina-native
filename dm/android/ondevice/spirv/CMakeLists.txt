# SPIRV-Tools for the phone (../build_spirv_tools.sh): libocn_spirv (ocn_spirv.cpp: the optimizer and the validator as calls, for the packing app), and
# spirv-opt and spirv-val for adb tests. SPIRV-Tools leaves its tools out of an Android build (its CMakeLists.txt turns SPIRV_SKIP_EXECUTABLES on for ANDROID),
# so this project builds its libraries and makes the two tools from its tool sources, as its tools/CMakeLists.txt does. Built for the Mac, it makes the library
# for tests (libocn_spirv.dylib).
# -DSPIRV_TOOLS_DIR=<SPIRV-Tools source> -DSPIRV_HEADERS_DIR=<SPIRV-Headers source>
cmake_minimum_required(VERSION 3.22)
project(ocn_spirv_tools C CXX)
set(SPIRV_SKIP_TESTS ON CACHE BOOL "" FORCE)
set(SPIRV_WERROR OFF CACHE BOOL "" FORCE)
set(SPIRV_BUILD_FUZZER OFF CACHE BOOL "" FORCE)
set(SPIRV-Headers_SOURCE_DIR ${SPIRV_HEADERS_DIR} CACHE PATH "" FORCE)
set(SPIRV_SKIP_EXECUTABLES ON CACHE BOOL "" FORCE)   # (the Mac's build would make SPIRV-Tools' own; Android's never does)
add_subdirectory(${SPIRV_TOOLS_DIR} spirv-tools)
set(T ${SPIRV_TOOLS_DIR}/tools)
if(ANDROID)
add_executable(spirv-opt ${T}/util/flags.cpp ${T}/opt/opt.cpp ${T}/util/cli_consumer.cpp ${T}/io.cpp)
target_link_libraries(spirv-opt PRIVATE SPIRV-Tools-opt SPIRV-Tools-static)
add_executable(spirv-val ${T}/util/flags.cpp ${T}/val/val.cpp ${T}/util/cli_consumer.cpp ${T}/io.cpp)
target_link_libraries(spirv-val PRIVATE SPIRV-Tools-static)
foreach(t spirv-opt spirv-val)
  spvtools_default_compile_options(${t})
  target_include_directories(${t} PRIVATE ${SPIRV_TOOLS_DIR} ${CMAKE_BINARY_DIR}/spirv-tools)
endforeach()
endif()
add_library(ocn_spirv SHARED ${CMAKE_CURRENT_SOURCE_DIR}/ocn_spirv.cpp)
target_link_libraries(ocn_spirv PRIVATE SPIRV-Tools-opt SPIRV-Tools-static)
target_include_directories(ocn_spirv PRIVATE ${SPIRV_TOOLS_DIR}/include)
set_target_properties(ocn_spirv PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(ANDROID)
  target_link_options(ocn_spirv PRIVATE -Wl,--exclude-libs,ALL -Wl,--gc-sections)   # only ocn_spirv's own calls exported
endif()
