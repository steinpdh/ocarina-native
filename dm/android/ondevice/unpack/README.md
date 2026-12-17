# libocn_unpack

The two decoders the packing app needs that python.org's Android Python lacks: ZBIC (the compression of system 22.0.0+ code modules; Ocarina of Time's `main` uses
it) and LZ4 blocks (older code modules, some shader archives). On a computer the rewriter gets them from PyPI's `zbic` and `lz4`. In the app,
`dm/android/ondevice/py` has modules of the same names (`zbic`, `lz4.block`) that call this library through ctypes (`OCN_UNPACK_LIB`). `../build_unpack.sh` builds it for
the phone and for the Mac's tests.

| Part | Where from | Licence |
|---|---|---|
| `ocn_unpack.c`: the calls, and the LZ4 block decoder | written here from LZ4's block format | this repository's |
| `zbic_tables.c`: ZBIC's table reader | written here from a description of the format in prose (Banana Native's notes); no code from another ZBIC implementation. The format was found and documented by Atmosphère and Yannik Marchand's `zbic` | this repository's |
| `zbic_magic.h`: ZBIC's frame magic for upstream's frame code | written here | this repository's |
| the Zstandard decoder (`common/`, `decompress/` of lib/) | Zstandard v1.5.7, downloaded at build time (`build_unpack.sh` gives the URL and its SHA-256); not in this repository | BSD (zstd's `LICENSE`; dual-licensed with GPLv2) |

The library exports only `ocn_*`. zstd's own names stay inside it (`-Bsymbolic`), so Python's `_zstd` in the same process can't stand in for the ZBIC reader.

`dm/tools/tests/test_ondevice.py` checks it as a black box against PyPI's `zbic` and `lz4`, with the Mac's build of this library.
