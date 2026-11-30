#include <stdlib.h>
#include "sobel.h"

// horizontal pass of one input row, columns 2 .. w-3
static void hpass(const uint8_t* in, int w, int16_t* hx, int16_t* hy, int16_t* A, int16_t* B)
{
    #pragma loop(no_vector)
    for (int x = 2; x < w - 2; x++) {
        int p0 = in[x - 2], p1 = in[x - 1], p2 = in[x], p3 = in[x + 1], p4 = in[x + 2];
        int e = p0 + p4; //outer pair
        int f = p1 + p3; //inner pair

        hx[x] = (int16_t)((p4 - p0) + 2 * (p3 - p1));           // -1 -2  0  2  1
        hy[x] = (int16_t)(e + 4 * f + 6 * p2);                  //  1  4  6  4  1
        A[x] = (int16_t)(-(6 * (e + f) + 2 * p2));             // -6 -6 -2 -6 -6
        B[x] = (int16_t)(-(2 * e + 12 * f + 16 * p2));         // -2 -12 -16 -12 -2
    }
}

#ifdef _MSC_VER
#define SOBEL_INLINE static __forceinline
#else
#define SOBEL_INLINE static inline __attribute__((always_inline))
#endif

/* the whole algorithm, g = NULL for the timed version
 * forceinlined with a constant g so the compiler removes the test stores from the timed one */
SOBEL_INLINE void opt_core(const uint8_t* src, uint8_t* dst, int width, int height,
    int16_t* scratch, int16_t* g)
{
    sobel_zero_border(dst, width, height, 2);
    if (width <= 4 || height <= 4)
        return; //no interior: everything is border

    const int w = width;
    /* ring rows are w+32 apart, not w: at w = 2048 (4096 bytes) they all hit the
     * same L1 cache set and keep evicting each other, the padding is never read */
    const int st = SOBEL_RING_STRIDE(w);
    int16_t* hx = scratch; //5 rows each
    int16_t* hy = hx + 5 * (size_t)st;
    int16_t* A = hy + 5 * (size_t)st;
    int16_t* B = A + 5 * (size_t)st;
    int16_t* V0 = B + 5 * (size_t)st; //1 row each
    int16_t* V1 = V0 + w;

    // prefill the ring with rows 0..3 (row r goes in slot r % 5)
    #pragma loop(no_vector)
    for (int r = 0; r < 4; r++) {
        size_t o = (size_t)r * (size_t)st;
        hpass(src + (size_t)r * (size_t)w, w, hx + o, hy + o, A + o, B + o);
    }

    #pragma loop(no_vector)
    for (int y = 2; y < height - 2; y++) {
        // row y+2 enters the ring, replacing row y-3
        {
            size_t o = (size_t)((y + 2) % 5) * (size_t)st;
            hpass(src + (size_t)(y + 2) * (size_t)w, w, hx + o, hy + o, A + o, B + o);
        }

        // vertical pass for D: V0 and V1 for every column of this row
        const uint8_t* q0 = src + (size_t)(y - 2) * (size_t)w;
        const uint8_t* q1 = q0 + w, * q2 = q1 + w, * q3 = q2 + w, * q4 = q3 + w;

        #pragma loop(no_vector)
        for (int x = 0; x < w; x++) {
            int e = q0[x] + q4[x];
            int f = q1[x] + q3[x];
            int c = q2[x];
            V0[x] = (int16_t)(-(6 * (e + f) + 2 * c));
            V1[x] = (int16_t)(-(2 * e + 12 * f + 16 * c));
        }

        // ring slots of rows y-2 .. y+2, oldest first
        const int s0 = ((y - 2) % 5) * st;
        const int s1 = ((y - 1) % 5) * st;
        const int s2 = (y % 5) * st;
        const int s3 = ((y + 1) % 5) * st;
        const int s4 = ((y + 2) % 5) * st;
        uint8_t* out = dst + (size_t)y * (size_t)w;

        #pragma loop(no_vector)
        for (int x = 2; x < w - 2; x++) {
            // vertical pass of Gx (smooth) and Gy (difference) over the 5 rows
            int gx = hx[s0 + x] + hx[s4 + x] + 4 * (hx[s1 + x] + hx[s3 + x]) + 6 * hx[s2 + x];
            int gy = (hy[s4 + x] - hy[s0 + x]) + 2 * (hy[s3 + x] - hy[s1 + x]);

            // S from the row buffers, D from the column buffers
            int s = (A[s0 + x] - A[s4 + x]) + (B[s1 + x] - B[s3 + x]);
            int d = (V0[x - 2] - V0[x + 2]) + (V1[x - 1] - V1[x + 1]);

            int diag = abs(s) > abs(d) ? abs(s) : abs(d);       // |Gd| + |Gdt|
            int sum = abs(gx) + abs(gy) + diag;
            int o = sum >> SOBEL5_4DIR_SHIFT;
            out[x] = (uint8_t)(o > 255 ? 255 : o);

            if (g) {   // test mode only: raw gradients before abs/clamp
                const size_t n = (size_t)w * (size_t)height;
                const size_t k = (size_t)y * (size_t)w + (size_t)x;
                g[0 * n + k] = (int16_t)gx;
                g[1 * n + k] = (int16_t)gy;
                g[2 * n + k] = (int16_t)s;
                g[3 * n + k] = (int16_t)d;
                g[4 * n + k] = (int16_t)((s + d) / 2);   // Gd  (S + D is always even)
                g[5 * n + k] = (int16_t)((s - d) / 2);   // Gdt
                g[6 * n + k] = (int16_t)(uint16_t)sum;   // sum before clamp
            }
        }
    }
}

void sobel5x5_4dir_opt(const uint8_t* src, uint8_t* dst, int width, int height, int16_t* scratch)
{
    opt_core(src, dst, width, height, scratch, NULL);
}

/* test mode: same as sobel5x5_4dir_opt, also stores the raw gradients
 * g = [Gx | Gy | S | D | Gd | Gdt | Sum], interior pixels only */
void sobel5x5_4dir_opt_grad(const uint8_t* src, uint8_t* dst, int width, int height,
    int16_t* scratch, int16_t* g)
{
    opt_core(src, dst, width, height, scratch, g);
}