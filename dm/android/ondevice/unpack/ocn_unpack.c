/* libocn_unpack: the two decoders the packing app needs that Android's Python lacks, as calls (dm/android/ondevice/py: the zbic and lz4.block modules the
 * rewriter's nso.py and the shader split import, which load this library through ctypes). unpack/README.md has the parts and their licences.
 *   ocn_zbic_decompress   a ZBIC stream (system 22.0.0+ NSO segments): upstream zstd's decoder with ZBIC's magic and table reader (zbic_tables.c)
 *   ocn_lz4_decompress    an LZ4 block (older NSO segments, some shader archives), optionally after a dictionary: written here from LZ4's block format
 * Both return the bytes written, or a negative error whose text ocn_unpack_error gives. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define ZSTD_STATIC_LINKING_ONLY
#include "zstd.h"

#define EXPORT __attribute__((visibility("default")))

enum { LZ4_DAMAGED = -1, LZ4_TOO_LONG = -2, LZ4_BAD_OFFSET = -3, ZBIC_BASE = -1000 };

EXPORT long long ocn_zbic_size(const void *src, size_t size)   /* the content size a stream's frame header gives: -1 unknown, -2 not a ZBIC stream */
{
    unsigned long long n = ZSTD_getFrameContentSize(src, size);
    if (n == ZSTD_CONTENTSIZE_ERROR) return -2;
    if (n == ZSTD_CONTENTSIZE_UNKNOWN) return -1;
    return (long long)n;
}

EXPORT long long ocn_zbic_decompress(void *dst, size_t capacity, const void *src, size_t size)
{
    size_t r = ZSTD_decompress(dst, capacity, src, size);
    if (ZSTD_isError(r)) return ZBIC_BASE - (long long)ZSTD_getErrorCode(r);
    return (long long)r;
}

/* LZ4's block format: sequences of a token (literal count in the high nibble, match length - 4 in the low), the literals, a 16-bit little-endian
 * offset back into what was written (or into the dictionary before it) and the match; a nibble of 15 continues in bytes that add up until one is not
 * 255. The last sequence has literals only.
 * Its end has rules of its own (LZ4's lz4_Block_format.md, "End of block conditions"), which every encoder keeps and which this decoder holds a block to:
 * the last 5 bytes of the input are literals, the last match starts at least 12 bytes before the output's end (the room given), and no match ends in the
 * output's last 5 bytes. So the last sequence is the one whose literals end within 8 bytes of the input's end (an offset, a token and 5 literals) or
 * within 12 bytes of the output's end, and it must end the input exactly. Without them, a block cut short after a run of literals decoded as a shorter
 * one, where python-lz4 on the Mac refuses it (liblz4 checks these rules near the block's end). dm/tools/tests/test_ondevice.py compares every cut. */
enum { MFLIMIT = 12, LASTLITERALS = 5, LAST_IN = 2 + 1 + LASTLITERALS };
static int more(const uint8_t **p, const uint8_t *end, size_t *n)   /* the bytes may reach up to end */
{
    for (;;) {
        if (*p >= end) return 0;
        uint8_t b = *(*p)++;
        *n += b;
        if (b != 255) return 1;
    }
}

EXPORT long long ocn_lz4_decompress(void *dst, size_t capacity, const void *src, size_t size, const void *dict, size_t dict_size)
{
    const uint8_t *p = (const uint8_t *)src, *end = p + size;
    const uint8_t *d = (const uint8_t *)dict;
    uint8_t *out = (uint8_t *)dst;
    size_t w = 0;
    if (!size) return LZ4_DAMAGED;
    for (;;) {
        if (p >= end) return LZ4_DAMAGED;
        uint8_t token = *p++;
        size_t lit = token >> 4;
        if (lit == 15 && !more(&p, end, &lit)) return LZ4_DAMAGED;
        size_t in = (size_t)(end - p), room = capacity - w;
        if (in < LAST_IN || lit > in - LAST_IN || room < MFLIMIT || lit > room - MFLIMIT) {   /* the last sequence */
            if (lit != in) return LZ4_DAMAGED;
            if (lit > room) return LZ4_TOO_LONG;
            memcpy(out + w, p, lit);
            return (long long)(w + lit);
        }
        memcpy(out + w, p, lit); p += lit; w += lit;
        size_t back = (size_t)p[0] | (size_t)p[1] << 8;   /* LAST_IN bytes were left */
        p += 2;
        size_t len = token & 15;
        if (len == 15 && !more(&p, end - (LASTLITERALS - 1), &len)) return LZ4_DAMAGED;   /* at least 4 bytes left after them */
        len += 4;
        if (!back || back > w + dict_size) return LZ4_BAD_OFFSET;
        if (capacity - w < len) return LZ4_TOO_LONG;
        if (capacity - w - len < LASTLITERALS) return LZ4_DAMAGED;   /* a match in the last 5 bytes: they are literals */
        if (back > w) {   /* starts in the dictionary: its tail, then (w is back by then) the output from its start */
            size_t first = back - w < len ? back - w : len;
            memcpy(out + w, d + dict_size - (back - w), first); w += first; len -= first;
        }
        for (; len; len--, w++) out[w] = out[w - back];   /* byte by byte: a match may overlap what it writes */
    }
}

EXPORT const char *ocn_unpack_error(long long code)
{
    if (code == LZ4_DAMAGED) return "LZ4 block damaged or cut short";
    if (code == LZ4_TOO_LONG) return "LZ4 block decompresses to more than the room given";
    if (code == LZ4_BAD_OFFSET) return "LZ4 match before the start of the data";
    if (code <= ZBIC_BASE) return ZSTD_getErrorString((ZSTD_ErrorCode)(ZBIC_BASE - code));
    return "no error";
}
