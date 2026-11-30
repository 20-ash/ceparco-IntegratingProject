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

void sobel5x5_2dir(const uint8_t* src, uint8_t* dst, int width, int height)
{
    sobel_zero_border(dst, width, height, 2);

    for (int y = 2; y < height - 2; y++) {
        for (int x = 2; x < width - 2; x++) {
            int gx = 0, gy = 0;

            for (int j = 0; j < 5; j++) {
                for (int i = 0; i < 5; i++) {
                    int p = src[(size_t)(y + j - 2) * (size_t)width + (size_t)(x + i - 2)];
                    gx += GX[j][i] * p;
                    gy += GY[j][i] * p;
                }
            }

            int g = (abs(gx) + abs(gy)) >> SOBEL5_2DIR_SHIFT;
            dst[(size_t)y * (size_t)width + (size_t)x] = (uint8_t)(g > 255 ? 255 : g);
        }
    }
}