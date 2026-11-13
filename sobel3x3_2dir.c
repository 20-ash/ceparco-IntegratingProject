/*
 * sobel3x3_2dir.c - Version 1: 3x3 two-direction Sobel, scalar C
 *
 * Every output pixel is computed from the nine kernel weights exactly as printed
 * in the README, with no algebraic shortcuts:
 *
 *      Gx = [-1 0 1; -2 0 2; -1 0 1] * I        Gy = [-1 -2 -1; 0 0 0; 1 2 1] * I
 *      G  = min(255, |Gx| + |Gy|)
 *
 * Border (1 pixel) is written as 0.
 */
#include <stdlib.h>
#include "sobel.h"

static const int KX[3][3] = {
    { -1, 0, 1 },
    { -2, 0, 2 },
    { -1, 0, 1 }
};

static const int KY[3][3] = {
    { -1, -2, -1 },
    {  0,  0,  0 },
    {  1,  2,  1 }
};

void sobel3x3_2dir(const uint8_t* src, uint8_t* dst, int width, int height)
{
    sobel_zero_border(dst, width, height, 1);

    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {
            int gx = 0, gy = 0;

            for (int j = 0; j < 3; j++) {
                for (int i = 0; i < 3; i++) {
                    int p = src[(size_t)(y + j - 1) * (size_t)width + (size_t)(x + i - 1)];
                    gx += KX[j][i] * p;
                    gy += KY[j][i] * p;
                }
            }

            int g = abs(gx) + abs(gy);
            dst[(size_t)y * (size_t)width + (size_t)x] = (uint8_t)(g > 255 ? 255 : g);
        }
    }
}