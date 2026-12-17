/* Included ahead of upstream's decompress/zstd_decompress.c (CMakeLists.txt): a ZBIC frame starts with "ZBIC" (0x4349425A little-endian) where a Zstandard
 * frame has 0xFD2FB528. zstd.h's include guard keeps the redefinition when zstd_decompress.c includes it again. Nothing else of upstream's frame code changes. */
#include "zstd.h"
#undef ZSTD_MAGICNUMBER
#define ZSTD_MAGICNUMBER 0x4349425AU
