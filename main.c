#define _CRT_SECURE_NO_WARNINGS // need for visual studio for some reason

#define STBI_ONLY_PNG
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "stb_image.h"
#include "stb_image_write.h"
#include "sobel.h"

/* usage
 *   sobel.exe <image.png> [runs] [tag]   gradient checks, image checks, save PNGs, timing
 *   sobel.exe --selftest                 8x8 hand-checked image + awkward sizes (random)
 * output files are named <version>_<tag>.png (tag defaults to "1") */

static double now_ms(void)
{
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return 1000.0 * (double)t.QuadPart / (double)freq.QuadPart;
}

#define NV 5   // number of versions

// one common signature so the versions can be handled in a loop
typedef void (*kernel_fn)(const uint8_t* src, uint8_t* dst, int w, int h);

// scratch buffer for the optimized and AVX2 versions
static int16_t* g_scratch = NULL;

static void run1(const uint8_t* s, uint8_t* d, int w, int h) { sobel3x3_2dir(s, d, w, h); }
static void run2(const uint8_t* s, uint8_t* d, int w, int h) { sobel5x5_2dir(s, d, w, h); }
static void run3(const uint8_t* s, uint8_t* d, int w, int h) { sobel5x5_4dir_direct(s, d, w, h); }
static void run4(const uint8_t* s, uint8_t* d, int w, int h) { sobel5x5_4dir_opt(s, d, w, h, g_scratch); }
static void run5(const uint8_t* s, uint8_t* d, int w, int h) { sobel5x5_4dir_avx2(s, d, w, h, g_scratch); }

typedef struct {
    const char* label;     // shown in the table
    const char* prefix;    // output file name = prefix_tag.png
    kernel_fn   fn;
} Version;

static const Version versions[NV] = {
    { "1. 3x3 2-dir",              "sobel3x3",        run1 },
    { "2. 5x5 2-dir",              "sobel5x5",        run2 },
    { "3. 5x5 4-dir direct",       "sobel5x54dir",    run3 },
    { "4. 5x5 4-dir optimized C",  "sobel5x54diropt", run4 },
    { "5. 5x5 4-dir AVX2",         "sobelavx",        run5 }
};

static const char* grad_names[GRAD_COUNT] = { "Gx", "Gy", "S", "D", "Gd", "Gdt", "Sum" };

// comparisons

// compare two 8-bit images, returns the number of differing pixels
static size_t report_u8(const char* what, const uint8_t* ref, const uint8_t* got, int w, int h)
{
    size_t n = (size_t)w * (size_t)h, bad = 0, first = 0;
    int maxdiff = 0;
    for (size_t i = 0; i < n; i++) {
        int d = abs((int)ref[i] - (int)got[i]);
        if (d) { if (!bad) first = i; bad++; }
        if (d > maxdiff) maxdiff = d;
    }
    if (!bad)
        printf("  %-28s identical (all %zu pixels)\n", what, n);
    else
        printf("  %-28s MISMATCH: %zu of %zu pixels differ (max %d); first at (x=%d, y=%d): expected %d, got %d\n",
            what, bad, n, maxdiff, (int)(first % (size_t)w), (int)(first / (size_t)w), ref[first], got[first]);
    return bad;
}

/* compare the raw gradient planes and the sum before the clamp, returns the number of differing values
 * quiet = only print mismatches */
static size_t report_grad(const char* who, const int16_t* ref, const int16_t* got, int w, int h, int quiet)
{
    size_t n = (size_t)w * (size_t)h, total = 0;
    for (int k = 0; k < GRAD_COUNT; k++) {
        const int16_t* a = ref + (size_t)k * n;
        const int16_t* b = got + (size_t)k * n;
        size_t bad = 0, first = 0;
        for (size_t i = 0; i < n; i++)
            if (a[i] != b[i]) { if (!bad) first = i; bad++; }
        total += bad;
        // Sum plane is uint16 (up to 42330), print unsigned
        int ea = (k == GRAD_SUM) ? (int)(uint16_t)a[first] : a[first];
        int eb = (k == GRAD_SUM) ? (int)(uint16_t)b[first] : b[first];
        if (bad)
            printf("  %-24s %-3s MISMATCH: %zu of %zu differ; first at (x=%d, y=%d): expected %d, got %d\n",
                who, grad_names[k], bad, n, (int)(first % (size_t)w), (int)(first / (size_t)w), ea, eb);
        else if (!quiet)
            printf("  %-24s %-3s identical\n", who, grad_names[k]);
    }
    return total;
}

/* run the 3 gradient test functions, compare optimized and AVX2 against direct,
 * then compare the final images, returns 1 if everything matched */
static int check_all(const uint8_t* src, int w, int h, int quiet)
{
    const size_t n = (size_t)w * (size_t)h;
    const size_t gbytes = (size_t)GRAD_COUNT * n * sizeof(int16_t);
    int16_t* gref = (int16_t*)calloc(1, gbytes);
    int16_t* gopt = (int16_t*)calloc(1, gbytes);
    int16_t* gavx = (int16_t*)calloc(1, gbytes);
    uint8_t* dref = (uint8_t*)malloc(n ? n : 1);
    uint8_t* dopt = (uint8_t*)malloc(n ? n : 1);
    uint8_t* davx = (uint8_t*)malloc(n ? n : 1);
    int16_t* scratch = (int16_t*)malloc(sobel5x5_scratch_size(w));
    if (!gref || !gopt || !gavx || !dref || !dopt || !davx || !scratch) {
        printf("Out of memory.\n");
        exit(1);
    }

    // gradients first, before any abs, sum or clamp
    sobel5x5_4dir_direct_grad(src, w, h, gref);
    sobel5x5_4dir_opt_grad(src, dopt, w, h, scratch, gopt);
    sobel5x5_4dir_avx2_grad(src, davx, w, h, scratch, gavx);
    size_t gbad = report_grad("4. optimized C", gref, gopt, w, h, quiet);
    gbad += report_grad("5. AVX2", gref, gavx, w, h, quiet);

    // final image, using the timed functions (not the _grad ones)
    size_t ibad = 0;
    sobel5x5_4dir_direct(src, dref, w, h);
    sobel5x5_4dir_opt(src, dopt, w, h, scratch);
    sobel5x5_4dir_avx2(src, davx, w, h, scratch);
    if (!quiet || gbad) printf("\n");
    if (!quiet) {
        ibad += report_u8("4. optimized C (image)", dref, dopt, w, h);
        ibad += report_u8("5. AVX2 (image)", dref, davx, w, h);
    } else {
        // quiet: only print on mismatch
        size_t a = 0, b = 0;
        for (size_t i = 0; i < n; i++) { a += dref[i] != dopt[i]; b += dref[i] != davx[i]; }
        if (a) ibad += report_u8("4. optimized C (image)", dref, dopt, w, h);
        if (b) ibad += report_u8("5. AVX2 (image)", dref, davx, w, h);
    }

    free(gref); free(gopt); free(gavx); free(dref); free(dopt); free(davx); free(scratch);
    return gbad == 0 && ibad == 0;
}

// self test: hand-checked 8x8 image + awkward sizes

static int expect(const char* what, int got, int want)
{
    printf("  %-40s expected %4d, got %4d  %s\n", what, want, got, got == want ? "OK" : "WRONG");
    return got == want;
}

static int selftest(void)
{
    int ok = 1;

    // 8x8 hand-checked image: 4x4 square of 1s at x,y = 2..5
    printf("8x8 hand-checked image (square of 1s at x,y = 2..5):\n");
    uint8_t img[64];
    for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++)
            img[y * 8 + x] = (x >= 2 && x <= 5 && y >= 2 && y <= 5) ? 1 : 0;

    uint8_t out[64];
    sobel3x3_2dir(img, out, 8, 8);
    ok &= expect("3x3 2-dir, pixel (2,2): |3| + |3|", out[2 * 8 + 2], 6);
    sobel5x5_2dir(img, out, 8, 8);
    ok &= expect("5x5 2-dir, pixel (3,3): (|15| + |15|) / 8", out[3 * 8 + 3], 3);

    int16_t g[GRAD_COUNT * 64];
    memset(g, 0, sizeof g);
    sobel5x5_4dir_direct_grad(img, 8, 8, g);
    const int k = 3 * 8 + 3;
    ok &= expect("5x5 4-dir direct, Gx  at (3,3)", g[GRAD_GX * 64 + k], 15);
    ok &= expect("5x5 4-dir direct, Gy  at (3,3)", g[GRAD_GY * 64 + k], 15);
    ok &= expect("5x5 4-dir direct, Gd  at (3,3)", g[GRAD_GD * 64 + k], 20);
    ok &= expect("5x5 4-dir direct, Gdt at (3,3)", g[GRAD_GDT * 64 + k], 0);
    ok &= expect("5x5 4-dir direct, S   at (3,3)", g[GRAD_S * 64 + k], 20);
    ok &= expect("5x5 4-dir direct, D   at (3,3)", g[GRAD_D * 64 + k], 20);
    ok &= expect("5x5 4-dir direct, sum at (3,3)", (uint16_t)g[GRAD_SUM * 64 + k], 50);
    sobel5x5_4dir_direct(img, out, 8, 8);
    ok &= expect("5x5 4-dir direct, G   at (3,3): 50 / 16", out[k], 3);

    printf("\n  optimized C and AVX2 against direct on the 8x8 image:\n");
    ok &= check_all(img, 8, 8, 0);

    // awkward sizes, random pixels
    static const int sizes[][2] = {
        { 1, 1 }, { 3, 3 }, { 4, 4 }, { 5, 5 }, { 6, 5 }, { 5, 9 }, { 7, 7 },
        { 15, 9 }, { 19, 6 }, { 20, 20 }, { 21, 13 }, { 31, 17 }, { 33, 33 },
        { 37, 40 }, { 64, 3 }, { 100, 7 }, { 127, 63 }, { 255, 31 }, { 513, 37 },
        { 1000, 11 }, { 2048, 6 }
    };
    const int ns = (int)(sizeof sizes / sizeof sizes[0]);
    printf("\nAwkward sizes, random images (gradients + final image; mismatches only):\n");
    srand(12345);
    for (int t = 0; t < ns; t++) {
        int w = sizes[t][0], h = sizes[t][1];
        size_t n = (size_t)w * (size_t)h;
        uint8_t* r = (uint8_t*)malloc(n);
        for (int pass = 0; pass < 2; pass++) {
            // pass 0: 0..255 (lots of clamping), pass 1: 0..15 (no clamping)
            for (size_t i = 0; i < n; i++)
                r[i] = (uint8_t)(pass == 0 ? rand() & 255 : rand() & 15);
            int pass_ok = check_all(r, w, h, 1);
            ok &= pass_ok;
            printf("  %4d x %-4d %-12s %s\n", w, h, pass == 0 ? "(0..255)" : "(0..15)",
                pass_ok ? "all 6 gradients + sum + image match" : "FAILED");
        }
        free(r);
    }

    printf(ok ? "\nSELFTEST OK\n" : "\nSELFTEST FAILED\n");
    return ok ? 0 : 2;
}

int main(int argc, char** argv)
{
    if (argc > 1 && strcmp(argv[1], "--selftest") == 0)
        return selftest();

    const char* path = (argc > 1) ? argv[1] : "input.png";
    int runs = (argc > 2) ? atoi(argv[2]) : 30;
    if (runs < 1) runs = 1;
    const char* tag = (argc > 3) ? argv[3] : "1";   // output files are named <version>_<tag>.png

    // load, grayscale
    int w = 0, h = 0, channels = 0;
    uint8_t* src = stbi_load(path, &w, &h, &channels, 1);     // 1 = force grayscale
    if (!src) {
        printf("Could not load '%s': %s\n", path, stbi_failure_reason());
        printf("Put the image in the working directory (the project folder in Visual Studio),\n"
            "or pass its full path as the first argument.\n");
        return 1;
    }
    const size_t n = (size_t)w * (size_t)h;
    printf("Loaded '%s': %d x %d, %d channel(s) -> 8-bit grayscale\n", path, w, h, channels);

    uint8_t* dst[NV];
    int alloc_ok = 1;
    for (int v = 0; v < NV; v++) {
        dst[v] = (uint8_t*)malloc(n);
        if (!dst[v]) alloc_ok = 0;
    }
    g_scratch = (int16_t*)malloc(sobel5x5_scratch_size(w));
    if (!alloc_ok || !g_scratch) {
        printf("Out of memory.\n");
        return 1;
    }

    // gradient checks first, then the final image
    printf("\nGradient check: raw int16 before abs/clamp, and the sum before the 255 clamp\n"
        "(against version 3, the direct reference):\n");
    int all_ok = check_all(src, w, h, 0);

    // run once, save
    printf("\nSaving results:\n");
    for (int v = 0; v < NV; v++) {
        char fname[256];
        snprintf(fname, sizeof fname, "%s_%s.png", versions[v].prefix, tag);
        versions[v].fn(src, dst[v], w, h);
        if (stbi_write_png(fname, w, h, 1, dst[v], w))
            printf("  %s\n", fname);
        else
            printf("  FAILED to write %s\n", fname);
    }

    // timing
    printf("\nTiming, %d run(s) each, kernel only:\n", runs);
    printf("  %-28s %10s %10s\n", "version", "avg (ms)", "min (ms)");
    double avg[NV] = { 0 }, best[NV] = { 0 };
    for (int v = 0; v < NV; v++) {
        versions[v].fn(src, dst[v], w, h);   // one untimed warm-up run
        double sum = 0.0, mn = 1e300;
        for (int r = 0; r < runs; r++) {
            double t0 = now_ms();
            versions[v].fn(src, dst[v], w, h);
            double t = now_ms() - t0;
            sum += t;
            if (t < mn) mn = t;
        }
        avg[v] = sum / runs;
        best[v] = mn;
    }
    for (int v = 0; v < NV; v++) {
        printf("  %-28s %10.3f %10.3f\n", versions[v].label, avg[v], best[v]);
    }

    // speedups (from the averages)
    printf("\nSpeedup (5x5 4-dir, from avg):\n");
    printf("  transformations  direct / optimized C  = %6.2fx\n", avg[2] / avg[3]);
    printf("  SIMD             optimized C / AVX2    = %6.2fx\n", avg[3] / avg[4]);
    printf("  total            direct / AVX2         = %6.2fx\n", avg[2] / avg[4]);
    printf("Cost relative to 3x3 2-dir (scalar):\n");
    printf("  5x5 2-dir        = %6.2fx\n", avg[1] / avg[0]);
    printf("  5x5 4-dir direct = %6.2fx\n", avg[2] / avg[0]);

    printf(all_ok ? "\nALL OK\n" : "\nCORRECTNESS CHECK FAILED\n");

    stbi_image_free(src);
    for (int v = 0; v < NV; v++) free(dst[v]);
    free(g_scratch);
    return all_ok ? 0 : 2;
}
