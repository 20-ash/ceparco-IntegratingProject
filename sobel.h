/*
 * sobel.h - shared declarations for the Sobel edge detection kernels
 * Multi-Directional 5x5 Sobel Edge Detection with AVX2 (Group 4)
 *
 * The five implementation versions (README, "Implementation Versions"):
 *
 *   1. sobel3x3_2dir          3x3 2-direction                      sobel3x3_2dir.c
 *   2. sobel5x5_2dir          5x5 2-direction                      sobel5x5_2dir.c
 *   3. sobel5x5_4dir_direct   5x5 4-direction, direct reference    sobel5x5_4dir_direct.c
 *   4. sobel5x5_4dir_opt      5x5 4-direction, optimized scalar    sobel5x5_4dir_opt.c
 *   5. sobel5x5_4dir_avx2     5x5 4-direction, AVX2/SIMD           sobel5x5_4dir_avx2.asm
 *
 * Conventions used by EVERY kernel
 *   - src and dst are width*height arrays of 8-bit grayscale pixels, row stride = width.
 *   - src and dst must not overlap.
 *   - Output = min(255, sum of |gradients|), integer arithmetic only.
 *   - Cross-correlation with the kernels printed in the README (no kernel flip).
 *   - The border is written as 0: 1 pixel wide for 3x3, 2 pixels wide for 5x5.
 *     (Images smaller than the kernel come out entirely 0.)
 *   - Every kernel writes the whole dst, so dst does not need to be cleared first.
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
  /*  The five versions                                                        */
  /* ------------------------------------------------------------------------- */

  /* 1. 3x3 two-direction (Gx, Gy), weights applied directly */
void sobel3x3_2dir(const uint8_t* src, uint8_t* dst, int width, int height);

/* 2. 5x5 two-direction (Gx, Gy), weights applied directly */
void sobel5x5_2dir(const uint8_t* src, uint8_t* dst, int width, int height);

/* 3. 5x5 four-direction (Gx, Gy, Gd, Gdt), every filter from its 25 weights:
 *    the golden reference for versions 4 and 5. */
void sobel5x5_4dir_direct(const uint8_t* src, uint8_t* dst, int width, int height);

/* 4. 5x5 four-direction, optimized scalar: separable Gx/Gy + sum-difference S/D with
 *    row buffers (the same algorithm as the AVX2 version, one pixel at a time).
 *    scratch must point to at least sobel5x5_scratch_size(width) bytes. */
void sobel5x5_4dir_opt(const uint8_t* src, uint8_t* dst, int width, int height,
    int16_t* scratch);

/* 5. 5x5 four-direction, AVX2 (16 pixels per step), NASM, Windows x64 ABI.
 *    scratch: at least sobel5x5_scratch_size(width) bytes, any alignment. */
void SOBEL_ASMCALL sobel5x5_4dir_avx2(const uint8_t* src, uint8_t* dst, int width,
    int height, int16_t* scratch);

/* Scratch memory needed by versions 4 and 5. No alignment required (the assembly
 * aligns it internally). Allocate once and reuse it for every call. */
static inline size_t sobel5x5_scratch_size(int width)
{
    return 48u * (size_t)(width > 0 ? width : 0) + 1024u;
}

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