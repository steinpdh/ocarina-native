# libocn_unpack (README.md): upstream zstd's decoder (ZSTD_DIR: the lib/ folder of Zstandard v1.5.7) with ZBIC's table reader and magic, and the LZ4 block
# decoder. Built by ../build_unpack.sh for the phone and for the Mac's tests.
cmake_minimum_required(VERSION 3.20)
project(ocn_unpack C)
set(Z ${ZSTD_DIR})
if(NOT EXISTS ${Z}/zstd.h)
  message(FATAL_ERROR "ZSTD_DIR must be the lib/ folder of Zstandard v1.5.7")
endif()
add_library(ocn_unpack SHARED
  ocn_unpack.c zbic_tables.c
  ${Z}/common/debug.c ${Z}/common/entropy_common.c ${Z}/common/error_private.c ${Z}/common/fse_decompress.c ${Z}/common/xxhash.c ${Z}/common/zstd_common.c
  ${Z}/decompress/huf_decompress.c ${Z}/decompress/zstd_ddict.c ${Z}/decompress/zstd_decompress.c ${Z}/decompress/zstd_decompress_block.c)
target_include_directories(ocn_unpack PRIVATE ${Z} ${Z}/common)
# The decoder only, in C, single-threaded, no legacy formats; zstd's names kept inside the library (only ocn_* are exported, below)
target_compile_definitions(ocn_unpack PRIVATE ZSTD_DISABLE_ASM ZSTD_LEGACY_SUPPORT=0 XXH_NAMESPACE=ZSTD_ ZSTD_NO_TRACE ZSTDLIB_VISIBLE= ZSTDERRORLIB_VISIBLE=)
# Upstream's own table reader is renamed out of the way in its file, so every caller reaches zbic_tables.c's
set_source_files_properties(${Z}/common/entropy_common.c PROPERTIES COMPILE_DEFINITIONS "FSE_readNCount=zstd_upstream_FSE_readNCount;FSE_readNCount_bmi2=zstd_upstream_FSE_readNCount_bmi2")
set_source_files_properties(${Z}/decompress/zstd_decompress.c PROPERTIES COMPILE_OPTIONS "-include;${CMAKE_CURRENT_SOURCE_DIR}/zbic_magic.h")
set_target_properties(ocn_unpack PROPERTIES C_STANDARD 11 C_VISIBILITY_PRESET hidden)
target_compile_options(ocn_unpack PRIVATE -O2)
if(ANDROID)
  # Its own calls bound inside it, so a stock libzstd in the same process (Python's _zstd) cannot stand in for the ZBIC reader; 16 KB pages
  target_link_options(ocn_unpack PRIVATE -Wl,-Bsymbolic -Wl,--gc-sections -Wl,-z,max-page-size=16384)
endif()
