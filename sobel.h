/* sobel.h - shared declarations for the Sobel kernels
 * Multi-Directional 5x5 Sobel Edge Detection with AVX2 (Group 4)
 *
 *   sobel3x3_2dir          3x3 2-direction                      sobel3x3_2dir.c
 *   sobel5x5_2dir          5x5 2-direction                      sobel5x5_2dir.c
 *   sobel5x5_4dir_direct   5x5 4-direction, direct reference    sobel5x5_4dir_direct.c
 *   sobel5x5_4dir_opt      5x5 4-direction, optimized scalar C  sobel5x5_4dir_opt.c
 *   sobel5x5_4dir_avx2     5x5 4-direction, AVX2                sobel5x5_4dir_avx2.asm */
#ifndef SOBEL_H
#define SOBEL_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* the .asm uses the Windows x64 calling convention, nothing needed on Windows
 * (for gcc on Linux/WSL build with -DSOBEL_ASMCALL="__attribute__((ms_abi))") */
#ifndef SOBEL_ASMCALL
#define SOBEL_ASMCALL
#endif

// the five versions

// 3x3 two-direction (Gx, Gy)
void sobel3x3_2dir(const uint8_t* src, uint8_t* dst, int width, int height);

// 5x5 two-direction (Gx, Gy)
void sobel5x5_2dir(const uint8_t* src, uint8_t* dst, int width, int height);

// 5x5 four-direction, every filter from its 25 weights (golden reference)
void sobel5x5_4dir_direct(const uint8_t* src, uint8_t* dst, int width, int height);

// 5x5 four-direction, optimized scalar C (separable Gx/Gy, S/D trick)
void sobel5x5_4dir_opt(const uint8_t* src, uint8_t* dst, int width, int height,
    int16_t* scratch);

// scratch bytes for the optimized and AVX2 versions, same buffer can be used for both
// output scaling before the 255 clamp, so the bigger kernels do not saturate to white
#define SOBEL5_2DIR_SHIFT 3   // 5x5 two-direction: divide by 8
#define SOBEL5_4DIR_SHIFT 4   // 5x5 four-direction (direct, optimized, AVX2): divide by 16

#define SOBEL_RING_STRIDE(w) ((w) + 32)   // ring row stride, padded so w = 2048 doesnt hit cache set conflicts
static inline size_t sobel5x5_scratch_size(int width)
{
    return 48u * (size_t)(width > 0 ? width : 0) + 2048u;
}

// 5x5 four-direction, AVX2 (16 pixels per step), same method as the optimized version
void SOBEL_ASMCALL sobel5x5_4dir_avx2(const uint8_t* src, uint8_t* dst, int width,
    int height, int16_t* scratch);

/* test mode: raw gradients before abs/sum/clamp
 * g = 7 int16 planes of width*height: Gx, Gy, S, D, Gd, Gdt, Sum
 * Sum is |Gx|+|Gy|+|Gd|+|Gdt| before the 255 clamp (uint16, max 42330)
 * only interior pixels are written, zero the planes first */
enum { GRAD_GX, GRAD_GY, GRAD_S, GRAD_D, GRAD_GD, GRAD_GDT, GRAD_SUM, GRAD_COUNT };
void sobel5x5_4dir_direct_grad(const uint8_t* src, int width, int height, int16_t* g);
void sobel5x5_4dir_opt_grad(const uint8_t* src, uint8_t* dst, int width, int height,
    int16_t* scratch, int16_t* g);
void SOBEL_ASMCALL sobel5x5_4dir_avx2_grad(const uint8_t* src, uint8_t* dst, int width,
    int height, int16_t* scratch, int16_t* g);

// helpers

// zero the border (b = 1 for 3x3, b = 2 for 5x5), whole image if there is no interior
static inline void sobel_zero_border(uint8_t* dst, int w, int h, int b)
{
    if (w <= 2 * b || h <= 2 * b) {
        memset(dst, 0, (size_t)w * (size_t)h);
        return;
    }
    memset(dst, 0, (size_t)b * (size_t)w);                                // top rows
    memset(dst + (size_t)(h - b) * (size_t)w, 0, (size_t)b * (size_t)w);  // bottom rows
    for (int y = b; y < h - b; y++) {                                     // side columns
        uint8_t* row = dst + (size_t)y * (size_t)w;
        memset(row, 0, (size_t)b);
        memset(row + w - b, 0, (size_t)b);
    }
}

#endif // SOBEL_H
