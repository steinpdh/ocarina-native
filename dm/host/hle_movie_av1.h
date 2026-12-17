// AV1 decoding on Android's MediaCodec (dm/android/av1_android.c), for the nn::codec decoders of the Switch 2's SDK (hle_codec_video.c)
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct mav1 mav1;
// What one decode gave: an NV12 picture of w x h in the decoder's memory, valid until the next call, its matrix as libvpx's vpx_color_space_t values (BT.601 = 1, BT.709 = 2, BT.2020 = 5),
// and the time its temporal unit came with: a decoder that decodes on its own time (Android's MediaCodec) gives a picture calls after its unit went in
typedef struct { const uint8_t *y, *uv; size_t ystride, uvstride; int w, h, matrix, full_range; int64_t ts; } mav1_picture;

mav1 *mav1_new(void);
void mav1_free(mav1 *a);
void mav1_reset(mav1 *a);   // a new stream starts at the next packet with a sequence header
// One temporal unit (OBUs with their sizes) and its time. 1 and *out set: a picture, the oldest not yet given; 0: nothing to show now (no sequence header seen yet, a unit
// without a shown frame, or the decoder still decodes it); -1: the decoder refused it
int mav1_decode(mav1 *a, const uint8_t *data, size_t n, int64_t ts, mav1_picture *out);
// More pictures after mav1_decode, one a call until it returns 0. wait 0: those already decoded; wait 1: also one the decoder is still decoding, waited for a moment (a
// client with no picture to take; the end of the stream)
int mav1_next(mav1 *a, int wait, mav1_picture *out);
const char *mav1_backend(const mav1 *a);   // the decoder's name, for the log
