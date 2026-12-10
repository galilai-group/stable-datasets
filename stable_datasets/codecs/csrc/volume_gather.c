/* Fused volume chunk decode + crop + flip + cast/normalize + cubelet gather (codecs/volume_gather.py).
 *
 * One call fills K output boxes of one sample's one array straight from its chunk grid: no per-chunk Python, no decoded
 * crop canvas, no intermediate flips or casts. A box is an axis-aligned window of the crop (the whole crop for a dense
 * crop, one cubelet of a sparse patch mask); output coordinate j along an axis reads voxel A + S * j of the volume
 * (S = +1 or -1: the flips and the crop offset folded together). Chunks are (C, cd, ch, cw) row-major blocks of a
 * (D, H, W) volume (edge chunks cut, not padded), raw or zstd-compressed (decompressed once, on first touch, into a
 * caller-owned arena; the zstd function and context come from libzstd through ctypes).
 *
 * Built and loaded by _native.load; called through ctypes (the GIL is released for the whole call).
 */
#include <stdint.h>
#include <string.h>

#ifndef SDS_NATIVE_KEY
#define SDS_NATIVE_KEY ""
#endif
const char *sds_native_key(void) { return SDS_NATIVE_KEY; }

typedef size_t (*sds_zstd_fn)(void *dctx, void *dst, size_t cap, const void *src, size_t n);

enum { MODE_COPY = 0, MODE_F32_NORM = 1, MODE_LUT = 2 };

/* Parameter block layout (int64): see _P_* in volume_gather.py */
enum {
    P_SHAPE = 0,   /* D H W */
    P_CHUNK = 3,   /* cd ch cw */
    P_GRID = 6,    /* gd gh gw */
    P_CHANNELS = 9,
    P_ITEM = 10,   /* source bytes per element */
    P_DITEM = 11,  /* destination bytes per element */
    P_BOXES = 12,
    P_BOXDIM = 13, /* bd bh bw */
    P_A = 16,      /* source voxel of output coordinate 0, per axis */
    P_S = 19,      /* +1 / -1 per axis */
    P_MODE = 22,
    P_ZSTD = 23,   /* 1: chunk bytes are zstd frames */
    P_CSTRIDE = 24 /* elements between a box's channels in the output */
};

/* `blob` is a buffer base, or 0 with `off` holding absolute addresses (chunks read straight out of mapped files). */
static inline const uint8_t *at(const uint8_t *blob, int64_t off) { return (const uint8_t *)((uintptr_t)blob + (uintptr_t)off); }
static inline int64_t imin(int64_t a, int64_t b) { return a < b ? a : b; }
static inline int64_t imax(int64_t a, int64_t b) { return a > b ? a : b; }

/* Pointer to chunk `cell`'s decoded bytes, decompressing it into the arena on first touch (and counting it in
 * *touched); NULL when it is absent or cannot be decompressed (*err set). */
static const uint8_t *chunk_bytes(int64_t cell, const uint8_t *blob, const int64_t *off, const int64_t *len,
                                  int64_t zstd, sds_zstd_fn fn, void *dctx, uint8_t *arena, int64_t arena_size,
                                  int64_t *slot, int64_t *next, int64_t *touched, int64_t raw_size, int64_t *err) {
    if (off[cell] < 0) return NULL;
    if (slot[cell] >= 0) return zstd ? arena + slot[cell] : at(blob, off[cell]);
    if (!zstd) {
        if (len[cell] < raw_size) {
            *err = -4;
            return NULL;
        }
        slot[cell] = 0;
        (*touched)++;
        return at(blob, off[cell]);
    }
    if (*next + raw_size > arena_size) {
        *err = -2;
        return NULL;
    }
    size_t got = fn(dctx, arena + *next, (size_t)raw_size, at(blob, off[cell]), (size_t)len[cell]);
    if (got != (size_t)raw_size) {
        *err = -1;
        return NULL;
    }
    slot[cell] = *next;
    *next += raw_size;
    (*touched)++;
    return arena + slot[cell];
}

/* Returns the number of distinct chunks read (decompressed, for zstd), or -1 (zstd failed), -2 (arena too small),
 * -3 (unsupported mode), -4 (a raw chunk shorter than its decoded size). */
int64_t sds_vol_gather(const int64_t *p, const double *norm, const uint8_t *blob, const int64_t *off,
                       const int64_t *len, uint8_t *arena, int64_t arena_size, int64_t *slot, sds_zstd_fn zfn,
                       void *dctx, const int64_t *box_org, const int64_t *box_dst, const void *lut, uint8_t *out) {
    const int64_t *shape = p + P_SHAPE, *chunk = p + P_CHUNK, *grid = p + P_GRID;
    const int64_t C = p[P_CHANNELS], item = p[P_ITEM], ditem = p[P_DITEM], K = p[P_BOXES];
    const int64_t *bd = p + P_BOXDIM, *A = p + P_A, *S = p + P_S;
    const int64_t mode = p[P_MODE], zstd = p[P_ZSTD], cstride = p[P_CSTRIDE];
    const float mean = (float)norm[0], stdv = (float)norm[1];
    const int64_t box_elems = bd[0] * bd[1] * bd[2];
    int64_t next = 0, err = 0, touched = 0;
    if (mode != MODE_COPY && mode != MODE_F32_NORM && mode != MODE_LUT) return -3;
    if (mode == MODE_LUT && !lut) return -3;

    for (int64_t k = 0; k < K; k++) {
        uint8_t *obox = out + box_dst[k] * ditem;
        /* valid output range per axis, and the chunks it reads */
        int64_t jl[3], jh[3], c0[3], c1[3];
        int full = 1, empty = 0;
        for (int a = 0; a < 3; a++) {
            int64_t o = box_org[k * 3 + a];
            int64_t lo, hi; /* output coordinates (within the box) whose source voxel is inside the volume */
            if (S[a] > 0) {
                lo = -A[a] - o;
                hi = shape[a] - A[a] - o;
            } else {
                lo = A[a] - (shape[a] - 1) - o;
                hi = A[a] + 1 - o;
            }
            jl[a] = imax(lo, 0);
            jh[a] = imin(hi, bd[a]);
            if (jh[a] <= jl[a]) empty = 1;
            if (jl[a] != 0 || jh[a] != bd[a]) full = 0;
        }
        if (empty) {
            for (int64_t c = 0; c < C; c++) memset(obox + c * cstride * ditem, 0, (size_t)box_elems * ditem);
            continue;
        }
        for (int a = 0; a < 3; a++) {
            int64_t o = box_org[k * 3 + a];
            int64_t v0 = A[a] + S[a] * (o + jl[a]), v1 = A[a] + S[a] * (o + jh[a] - 1);
            c0[a] = imin(v0, v1) / chunk[a];
            c1[a] = imax(v0, v1) / chunk[a];
        }
        if (full) { /* every needed chunk must be present, else the box has holes to zero */
            for (int64_t cz = c0[0]; cz <= c1[0] && full; cz++)
                for (int64_t cy = c0[1]; cy <= c1[1] && full; cy++)
                    for (int64_t cx = c0[2]; cx <= c1[2]; cx++)
                        if (off[(cz * grid[1] + cy) * grid[2] + cx] < 0) {
                            full = 0;
                            break;
                        }
        }
        if (!full)
            for (int64_t c = 0; c < C; c++) memset(obox + c * cstride * ditem, 0, (size_t)box_elems * ditem);

        for (int64_t cz = c0[0]; cz <= c1[0]; cz++)
            for (int64_t cy = c0[1]; cy <= c1[1]; cy++)
                for (int64_t cx = c0[2]; cx <= c1[2]; cx++) {
                    int64_t cell = (cz * grid[1] + cy) * grid[2] + cx;
                    int64_t lo[3] = {cz * chunk[0], cy * chunk[1], cx * chunk[2]}, ext[3];
                    for (int a = 0; a < 3; a++) ext[a] = imin(chunk[a], shape[a] - lo[a]);
                    int64_t raw_size = C * ext[0] * ext[1] * ext[2] * item;
                    const uint8_t *src =
                        chunk_bytes(cell, blob, off, len, zstd, zfn, dctx, arena, arena_size, slot, &next, &touched, raw_size, &err);
                    if (err) return err;
                    if (!src) continue;
                    /* output range of this chunk inside the box, per axis */
                    int64_t ja[3], jb[3];
                    for (int a = 0; a < 3; a++) {
                        int64_t o = box_org[k * 3 + a], l = lo[a], h = lo[a] + ext[a];
                        int64_t x0, x1;
                        if (S[a] > 0) {
                            x0 = l - A[a] - o;
                            x1 = h - A[a] - o;
                        } else {
                            x0 = A[a] - (h - 1) - o;
                            x1 = A[a] - l + 1 - o;
                        }
                        ja[a] = imax(x0, jl[a]);
                        jb[a] = imin(x1, jh[a]);
                    }
                    if (jb[0] <= ja[0] || jb[1] <= ja[1] || jb[2] <= ja[2]) continue;
                    const int64_t n = jb[2] - ja[2];
                    for (int64_t c = 0; c < C; c++) {
                        const uint8_t *sc = src + c * ext[0] * ext[1] * ext[2] * item;
                        uint8_t *dc = obox + c * cstride * ditem;
                        for (int64_t jz = ja[0]; jz < jb[0]; jz++) {
                            int64_t vz = A[0] + S[0] * (box_org[k * 3 + 0] + jz) - lo[0];
                            for (int64_t jy = ja[1]; jy < jb[1]; jy++) {
                                int64_t vy = A[1] + S[1] * (box_org[k * 3 + 1] + jy) - lo[1];
                                int64_t vx = A[2] + S[2] * (box_org[k * 3 + 2] + ja[2]) - lo[2];
                                const uint8_t *row = sc + ((vz * ext[1] + vy) * ext[2] + vx) * item;
                                uint8_t *dst = dc + ((jz * bd[1] + jy) * bd[2] + ja[2]) * ditem;
                                int64_t step = S[2];
                                if (mode == MODE_COPY) {
                                    if (step > 0) {
                                        memcpy(dst, row, (size_t)(n * item));
                                    } else if (item == 4) {
                                        for (int64_t i = 0; i < n; i++) memcpy(dst + i * 4, row - i * 4, 4);
                                    } else if (item == 2) {
                                        for (int64_t i = 0; i < n; i++) memcpy(dst + i * 2, row - i * 2, 2);
                                    } else if (item == 1) {
                                        for (int64_t i = 0; i < n; i++) dst[i] = row[-i];
                                    } else {
                                        for (int64_t i = 0; i < n; i++) memcpy(dst + i * item, row - i * item, (size_t)item);
                                    }
                                } else if (mode == MODE_F32_NORM) {
                                    float *d = (float *)dst;
                                    if (step > 0) {
                                        for (int64_t i = 0; i < n; i++) {
                                            float x;
                                            memcpy(&x, row + i * 4, 4);
                                            d[i] = (x - mean) / stdv;
                                        }
                                    } else {
                                        for (int64_t i = 0; i < n; i++) {
                                            float x;
                                            memcpy(&x, row - i * 4, 4);
                                            d[i] = (x - mean) / stdv;
                                        }
                                    }
                                } else if (item == 2) { /* LUT, 2-byte source */
                                    for (int64_t i = 0; i < n; i++) {
                                        uint16_t x;
                                        memcpy(&x, row + step * i * 2, 2);
                                        if (ditem == 2) memcpy(dst + i * 2, (const uint16_t *)lut + x, 2);
                                        else memcpy(dst + i * 4, (const uint32_t *)lut + x, 4);
                                    }
                                } else { /* LUT, 1-byte source */
                                    for (int64_t i = 0; i < n; i++) {
                                        uint8_t x = row[step * i];
                                        if (ditem == 2) memcpy(dst + i * 2, (const uint16_t *)lut + x, 2);
                                        else memcpy(dst + i * 4, (const uint32_t *)lut + x, 4);
                                    }
                                }
                            }
                        }
                    }
                }
    }
    return touched;
}
