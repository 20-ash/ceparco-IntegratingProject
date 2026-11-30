/*
 * sobel.h - shared declarations for the Sobel edge detection kernels
 * Multi-Directional 5x5 Sobel Edge Detection with AVX2 (Group 4)
 *
 * The four implementation versions:
 *
 *   1. sobel3x3_2dir          3x3 2-direction                      sobel3x3_2dir.c
 *   2. sobel5x5_2dir          5x5 2-direction                      sobel5x5_2dir.c
 *   3. sobel5x5_4dir_direct   5x5 4-direction, direct reference    sobel5x5_4dir_direct.c
 *   4. sobel5x5_4dir_opt      5x5 4-direction, optimized scalar C  sobel5x5_4dir_opt.c
 *   5. sobel5x5_4dir_avx2     5x5 4-direction, AVX2/SIMD           sobel5x5_4dir_avx2.asm
 */
#ifndef SOBEL_H
#define SOBEL_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

 /* The .asm file follows the Windows x64 calling convention. On Windows nothing is
  * needed. (Only if you ever test on Linux/WSL with gcc, build with
  * -DSOBEL_ASMCALL="__attribute__((ms_abi))".) */
#ifndef SOBEL_ASMCALL
#define SOBEL_ASMCALL
#endif

  /* ------------------------------------------------------------------------- */
  /*  The four versions                                                        */
  /* ------------------------------------------------------------------------- */

  /* 1. 3x3 two-direction (Gx, Gy), weights applied directly */
void sobel3x3_2dir(const uint8_t* src, uint8_t* dst, int width, int height);

/* 2. 5x5 two-direction (Gx, Gy), weights applied directly */
void sobel5x5_2dir(const uint8_t* src, uint8_t* dst, int width, int height);

/* 3. 5x5 four-direction (Gx, Gy, Gd, Gdt), every filter from its 25 weights:
 *    the golden reference for version 4. */
void sobel5x5_4dir_direct(const uint8_t* src, uint8_t* dst, int width, int height);

/* 4. 5x5 four-direction, optimized scalar C (separable Gx/Gy, S/D diagonal trick).
 *    Needs a scratch buffer of sobel5x5_scratch_size(width) bytes. */
void sobel5x5_4dir_opt(const uint8_t* src, uint8_t* dst, int width, int height,
    int16_t* scratch);

/* bytes of scratch that sobel5x5_4dir_opt needs: 22 rows of int16 */
static inline size_t sobel5x5_scratch_size(int width)
{
    return 22u * (size_t)width * sizeof(int16_t);
}

/* 5. 5x5 four-direction, AVX2 (16 pixels per step), NASM, Windows x64 ABI.
 *    Same method as version 3: every filter from its 25 weights. */
void SOBEL_ASMCALL sobel5x5_4dir_avx2(const uint8_t* src, uint8_t* dst, int width,
    int height);

/* ------------------------------------------------------------------------- */
/*  Helpers                                                                  */
/* ------------------------------------------------------------------------- */

/* Zero the border (b = 1 for 3x3, b = 2 for 5x5). If the image has no interior
 * (width or height <= 2*b) the whole image is zeroed. */
static inline void sobel_zero_border(uint8_t* dst, int w, int h, int b)
{
    if (w <= 2 * b || h <= 2 * b) {
        memset(dst, 0, (size_t)w * (size_t)h);
        return;
    }
    memset(dst, 0, (size_t)b * (size_t)w);                         /* top rows    */
    memset(dst + (size_t)(h - b) * (size_t)w, 0, (size_t)b * (size_t)w); /* bottom rows */
    for (int y = b; y < h - b; y++) {                              /* side columns */
        uint8_t* row = dst + (size_t)y * (size_t)w;
        memset(row, 0, (size_t)b);
        memset(row + w - b, 0, (size_t)b);
    }
}

#endif /* SOBEL_H */