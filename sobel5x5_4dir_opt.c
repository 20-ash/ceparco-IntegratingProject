/*
 * sobel5x5_4dir_opt.c - Version 4: 5x5 four-direction Sobel, optimized scalar C
 *
 * Same algorithm, buffers and border rule as sobel5x5_4dir_avx2.asm, one
 * pixel at a time, so AVX2 is timed against this version and the speedup shows only
 * the gain from SIMD. It uses the transformations from the README:
 *
 *   Gx, Gy  separable:  Gx = [1 4 6 4 1]^T  x [-1 -2 0 2 1]     (smooth down, difference across)
 *                       Gy = [-1 -2 0 2 1]^T x [ 1  4 6 4 1]
 *   S, D    sum-difference of the diagonals:  S = Gd + Gdt,  D = Gd - Gdt
 *                       S(y) = A(y-2) + B(y-1) - B(y+1) - A(y+2)          (A, B filter rows)
 *                       D(x) = V0(x-2) + V1(x-1) - V1(x+1) - V0(x+2)      (V0, V1 filter columns)
 *   combine, no halving:  |Gd| + |Gdt| = max(|S|, |D|)
 *
 *       G = min(255, |Gx| + |Gy| + max(|S|, |D|))
 *
 * Row buffers (all int16), width = w:
 *   hx, hy, A, B : horizontal pass of one input row, kept for 5 rows in a ring
 *                  (each input row is filtered once and reused by 5 output rows)
 *   V0, V1       : vertical pass of the 5 input rows around the current output row
 *
 * scratch must hold sobel5x5_scratch_size(width) bytes (22 rows of int16 are used).
 * Border (2 pixels) is written as 0.
 */
#include <stdlib.h>
#include "sobel.h"

 /* Horizontal pass of one input row for columns 2 .. w-3. */
static void hpass(const uint8_t* in, int w,
    int16_t* hx, int16_t* hy, int16_t* A, int16_t* B)
{
    for (int x = 2; x < w - 2; x++) {
        int p0 = in[x - 2], p1 = in[x - 1], p2 = in[x], p3 = in[x + 1], p4 = in[x + 2];
        int e = p0 + p4;            /* outer pair  */
        int f = p1 + p3;            /* inner pair  */

        hx[x] = (int16_t)((p4 - p0) + 2 * (p3 - p1));           /* -1 -2  0  2  1 */
        hy[x] = (int16_t)(e + 4 * f + 6 * p2);                  /*  1  4  6  4  1 */
        A[x] = (int16_t)(-(6 * (e + f) + 2 * p2));             /* -6 -6 -2 -6 -6 */
        B[x] = (int16_t)(-(2 * e + 12 * f + 16 * p2));         /* -2 -12 -16 -12 -2 */
    }
}

void sobel5x5_4dir_opt(const uint8_t* src, uint8_t* dst, int width, int height,
    int16_t* scratch)
{
    sobel_zero_border(dst, width, height, 2);
    if (width <= 4 || height <= 4)
        return;                                   /* no interior: everything is border */

    const int w = width;
    int16_t* hx = scratch;                        /* 5 rows each */
    int16_t* hy = hx + 5 * (size_t)w;
    int16_t* A = hy + 5 * (size_t)w;
    int16_t* B = A + 5 * (size_t)w;
    int16_t* V0 = B + 5 * (size_t)w;             /* 1 row each  */
    int16_t* V1 = V0 + w;

    /* Prefill the ring with input rows 0..3 (row r lives in slot r % 5). */
    for (int r = 0; r < 4; r++) {
        size_t o = (size_t)r * (size_t)w;
        hpass(src + o, w, hx + o, hy + o, A + o, B + o);
    }

    for (int y = 2; y < height - 2; y++) {
        /* New row y+2 enters the ring; row y-3 (same slot) is no longer needed. */
        {
            size_t o = (size_t)((y + 2) % 5) * (size_t)w;
            hpass(src + (size_t)(y + 2) * (size_t)w, w, hx + o, hy + o, A + o, B + o);
        }

        /* Vertical pass for D: V0 and V1 for every column of this output row. */
        const uint8_t* q0 = src + (size_t)(y - 2) * (size_t)w;
        const uint8_t* q1 = q0 + w, * q2 = q1 + w, * q3 = q2 + w, * q4 = q3 + w;

        for (int x = 0; x < w; x++) {
            int e = q0[x] + q4[x];
            int f = q1[x] + q3[x];
            int c = q2[x];
            V0[x] = (int16_t)(-(6 * (e + f) + 2 * c));
            V1[x] = (int16_t)(-(2 * e + 12 * f + 16 * c));
        }

        /* Ring slots of rows y-2 .. y+2, oldest first. */
        const int s0 = ((y - 2) % 5) * w;
        const int s1 = ((y - 1) % 5) * w;
        const int s2 = (y % 5) * w;
        const int s3 = ((y + 1) % 5) * w;
        const int s4 = ((y + 2) % 5) * w;
        uint8_t* out = dst + (size_t)y * (size_t)w;

        for (int x = 2; x < w - 2; x++) {
            /* vertical pass of Gx (smooth) and Gy (difference) over the 5 rows */
            int gx = hx[s0 + x] + hx[s4 + x] + 4 * (hx[s1 + x] + hx[s3 + x]) + 6 * hx[s2 + x];
            int gy = (hy[s4 + x] - hy[s0 + x]) + 2 * (hy[s3 + x] - hy[s1 + x]);

            /* S from the row buffers, D from the column buffers (middle row/column skipped) */
            int s = (A[s0 + x] - A[s4 + x]) + (B[s1 + x] - B[s3 + x]);
            int d = (V0[x - 2] - V0[x + 2]) + (V1[x - 1] - V1[x + 1]);

            int diag = abs(s) > abs(d) ? abs(s) : abs(d);       /* |Gd| + |Gdt| */
            int g = abs(gx) + abs(gy) + diag;
            out[x] = (uint8_t)(g > 255 ? 255 : g);
        }
    }
}