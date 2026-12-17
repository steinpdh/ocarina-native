// The record field walk: every pointer or address an NVN command record's payload holds (hle_nvn.c rec), named by its offset. The queue scheduler (nvn_queue.inc nq_flatten)
// walks each submitted record with it to snapshot the programs and textures the record names, which the replay reads after the game may have changed them; the unit test
// (dm/gfx/tests/t_capture.c) relocates synthetic records with it. Plain C: no GPU here. nxnative's frame capture to a file and its Metal replayer (DM_NVN_CAPTURE, the
// chunk file, the layout fingerprint) were built on the same walk and went with the Mac host; the file keeps its name.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include "nvn_obj.h"

// Object kinds the walk names (ops->obj's kind)
enum { CAP_K_TEX = 1, CAP_K_TEXIN, CAP_K_PROG, CAP_K_DPOOL, CAP_K_SYNC, CAP_K_SEG, CAP_K_POOL, CAP_K_N };   // CAP_K_TEXIN: a tex_t snapshot inside the record (hle_nvn.c tex_snap); index = byte offset from the payload

// addr: an address field; len is how many bytes the record uses there when known (0 = a buffer of unknown extent), writable: the replay writes there (events)
// obj: an object pointer of the given kind (CAP_K_*), payload / size: the record's payload, for snapshots inside it
typedef struct {
    int (*addr)(void *ctx, uint64_t *field, uint64_t len, int writable);
    int (*obj)(void *ctx, int kind, uint64_t *field, uint8_t *payload, uint32_t size);
} cap_ops;
// Walks one record (op, payload of size - 8 bytes); 0 = an op the walk does not know, or a record too short for its fields
int cap_rec_fields(uint32_t op, uint8_t *payload, uint32_t size, const cap_ops *ops, void *ctx);
// The pointers inside a tex_t snapshot: mem (an address) and pool (a pool object)
int cap_tex_fields(tex_t *t, const cap_ops *ops, void *ctx);
