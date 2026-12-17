/* The FSE table descriptions of ZBIC frames, for upstream zstd's decoder (libocn_unpack: unpack/README.md).
 *
 * ZBIC, the compression of system 22.0.0+ NSO segments (NSO flag bit 7; Ocarina of Time's main module uses it), is a Zstandard frame with another magic and
 * another way of writing each FSE normalized-count table: the sequence tables in FSE_Compressed mode and the FSE header of compressed Huffman weights. This
 * file is that reader. It defines FSE_readNCount and FSE_readNCount_bmi2, the two entry points zstd's decoder calls for every such description, with zstd's
 * contract: the counts of symbols 0..S (-1: "less than one"), S and the table log through the pointers, the bytes taken as the result, or an error code.
 *
 * It was written for Ocarina Native from a description of the format in prose (Banana Native's dm/third_party/zstd-zbic/README.md and the comment at the
 * top of its reader), with no code from any other ZBIC implementation, and checked as a black box against PyPI's zbic (tests/test_ondevice.py). The format
 * was found and documented by Atmosphère and Yannik Marchand's zbic.
 *
 * The description, as this reader takes it:
 *   byte 0     bit 7: L, the low-probability flag; bits 0..6: R, the number of payload bytes that follow
 *   bytes 1..R one mixed-radix number, read from byte R down to byte 1 into a 64-bit state topped up a byte at a time while it is below 2^40; each digit
 *              is the state modulo its radix, and the state is divided by the radix
 *   digits     S - 1 (radix 52); the table log - 5 (radix 8); T less one, or less S + 2 when L is set (radix 2^table log), where T is the sum of
 *              (count + L) over symbols 0..S; then the running sums C of (count + L) at the inner points of [0, N], N the smallest power of two above
 *              S, C[0] = 0 and C[N] = T: for each interval, its middle point as a digit of radix (C[right] - C[left] + 1) above C[left], then its right
 *              half, then its left half; an interval whose two ends are equal has no digit, and its inner points take that value; then one more digit
 *              of radix 1, which only tops the state up with the last bytes
 *   checks     every payload byte taken, symbols above S without counts, and the counts adding up to 2^table log in absolute value
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define FSE_STATIC_LINKING_ONLY
#include "common/fse.h"
#include "common/error_private.h"

enum { SYMBOLS_RADIX = 52, LOG_RADIX = 8, MAX_POINTS = 64 };   /* S <= 52, so N <= 64 */

typedef struct {
    const uint8_t *bytes;   /* bytes[1..left] are still to be read, from the top down */
    size_t left;
    uint64_t state;
} digits;

static uint32_t digit(digits *d, uint32_t radix)
{
    while (d->left && d->state < ((uint64_t)1 << 40)) d->state = d->state << 8 | d->bytes[d->left--];
    uint32_t v = (uint32_t)(d->state % radix);
    d->state /= radix;
    return v;
}

size_t FSE_readNCount(short *counts, unsigned *max_symbol, unsigned *table_log, const void *src, size_t size)
{
    const uint8_t *in = (const uint8_t *)src;
    if (!size) return ERROR(srcSize_wrong);
    unsigned low = in[0] >> 7;
    size_t payload = in[0] & 0x7F;
    if (payload + 1 > size) return ERROR(srcSize_wrong);
    digits d = { in, payload, 0 };

    unsigned s = digit(&d, SYMBOLS_RADIX) + 1;
    unsigned log = digit(&d, LOG_RADIX) + FSE_MIN_TABLELOG;
    if (s > *max_symbol) return ERROR(maxSymbolValue_tooSmall);
    if (log > FSE_TABLELOG_ABSOLUTE_MAX) return ERROR(tableLog_tooLarge);
    uint32_t total = digit(&d, 1u << log) + (low ? s + 2 : 1);

    unsigned n = 1;
    while (n <= s) n <<= 1;
    uint32_t sum[MAX_POINTS + 1];
    sum[0] = 0; sum[n] = total;
    struct { uint8_t left, right; } todo[16];   /* depth-first: at most one pending left half per level, plus the current one */
    int pending = 0;
    todo[pending].left = 0; todo[pending].right = (uint8_t)n; pending++;
    while (pending) {
        pending--;
        unsigned a = todo[pending].left, b = todo[pending].right;
        if (b - a < 2) continue;
        if (sum[a] == sum[b]) {
            for (unsigned i = a + 1; i < b; i++) sum[i] = sum[a];
            continue;
        }
        unsigned m = (a + b) / 2;
        sum[m] = sum[a] + digit(&d, sum[b] - sum[a] + 1);
        todo[pending].left = (uint8_t)a; todo[pending].right = (uint8_t)m; pending++;   /* the left half, after */
        todo[pending].left = (uint8_t)m; todo[pending].right = (uint8_t)b; pending++;   /* the right half, first */
    }
    digit(&d, 1);
    if (d.left) return ERROR(corruption_detected);
    if (sum[s + 1] != total) return ERROR(corruption_detected);

    memset(counts, 0, (*max_symbol + 1) * sizeof counts[0]);
    uint32_t cells = 0;
    for (unsigned i = 0; i <= s; i++) {
        int c = (int)(sum[i + 1] - sum[i]) - (int)low;
        counts[i] = (short)c;
        cells += c < 0 ? 1 : (uint32_t)c;
    }
    if (cells != 1u << log) return ERROR(corruption_detected);
    *max_symbol = s;
    *table_log = log;
    return payload + 1;
}

size_t FSE_readNCount_bmi2(short *counts, unsigned *max_symbol, unsigned *table_log, const void *src, size_t size, int bmi2)
{
    (void)bmi2;
    return FSE_readNCount(counts, max_symbol, table_log, src, size);
}
