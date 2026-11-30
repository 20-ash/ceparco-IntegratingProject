#include <stdlib.h>
#include "sobel.h"

static const int GX[5][5] = {
    { -1,  -2, 0,  2,  1 },
    { -4,  -8, 0,  8,  4 },
    { -6, -12, 0, 12,  6 },
    { -4,  -8, 0,  8,  4 },
    { -1,  -2, 0,  2,  1 }
};

static const int GY[5][5] = {
    { -1, -4,  -6, -4, -1 },
    { -2, -8, -12, -8, -2 },
    {  0,  0,   0,  0,  0 },
    {  2,  8,  12,  8,  2 },
    {  1,  4,   6,  4,  1 }
};

static const int GD[5][5] = {
    { -6,  -4, -1, -2, 0 },
    { -4, -12, -8,  0, 2 },
    { -1,  -8,  0,  8, 1 },
    { -2,   0,  8, 12, 4 },
    {  0,   2,  1,  4, 6 }
};

static const int GDT[5][5] = {
    { 0, -2, -1,  -4, -6 },
    { 2,  0, -8, -12, -4 },
    { 1,  8,  0,  -8, -1 },
    { 4, 12,  8,   0, -2 },
    { 6,  4,  1,   2,  0 }
};

void sobel5x5_4dir_direct(const uint8_t* src, uint8_t* dst, int width, int height)
{
    sobel_zero_border(dst, width, height, 2);

    for (int y = 2; y < height - 2; y++) {
        for (int x = 2; x < width - 2; x++) {
            int gx = 0, gy = 0, gd = 0, gdt = 0;

            for (int j = 0; j < 5; j++) {
                for (int i = 0; i < 5; i++) {
                    int p = src[(size_t)(y + j - 2) * (size_t)width + (size_t)(x + i - 2)];
                    gx += GX[j][i] * p;
                    gy += GY[j][i] * p;
                    gd += GD[j][i] * p;
                    gdt += GDT[j][i] * p;
                }
            }

            int g = (abs(gx) + abs(gy) + abs(gd) + abs(gdt)) >> SOBEL5_4DIR_SHIFT;
            dst[(size_t)y * (size_t)width + (size_t)x] = (uint8_t)(g > 255 ? 255 : g);
        }
    }
}

/* test mode: same direct computation, stores the raw gradients instead of the image
 * g = [Gx | Gy | S | D | Gd | Gdt | Sum], interior pixels only */
void sobel5x5_4dir_direct_grad(const uint8_t* src, int width, int height, int16_t* g)
{
    const size_t n = (size_t)width * (size_t)height;

    for (int y = 2; y < height - 2; y++) {
        for (int x = 2; x < width - 2; x++) {
            int gx = 0, gy = 0, gd = 0, gdt = 0;

            for (int j = 0; j < 5; j++) {
                for (int i = 0; i < 5; i++) {
                    int p = src[(size_t)(y + j - 2) * (size_t)width + (size_t)(x + i - 2)];
                    gx += GX[j][i] * p;
                    gy += GY[j][i] * p;
                    gd += GD[j][i] * p;
                    gdt += GDT[j][i] * p;
                }
            }

            size_t k = (size_t)y * (size_t)width + (size_t)x;
            g[0 * n + k] = (int16_t)gx;
            g[1 * n + k] = (int16_t)gy;
            g[2 * n + k] = (int16_t)(gd + gdt);   // S
            g[3 * n + k] = (int16_t)(gd - gdt);   // D
            g[4 * n + k] = (int16_t)gd;
            g[5 * n + k] = (int16_t)gdt;
            g[6 * n + k] = (int16_t)(uint16_t)(abs(gx) + abs(gy) + abs(gd) + abs(gdt));   // sum before clamp
        }
    }
}
