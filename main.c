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

static double now_ms(void)
{
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return 1000.0 * (double)t.QuadPart / (double)freq.QuadPart;
}

#define NV 5   /* number of versions */

/* ---- one common signature so the versions can be handled in a loop ---- */
typedef void (*kernel_fn)(const uint8_t* src, uint8_t* dst, int w, int h);

/* scratch buffer for the optimized version (allocated in main) */
static int16_t* g_scratch = NULL;

static void run1(const uint8_t* s, uint8_t* d, int w, int h) { sobel3x3_2dir(s, d, w, h); }
static void run2(const uint8_t* s, uint8_t* d, int w, int h) { sobel5x5_2dir(s, d, w, h); }
static void run3(const uint8_t* s, uint8_t* d, int w, int h) { sobel5x5_4dir_direct(s, d, w, h); }
static void run4(const uint8_t* s, uint8_t* d, int w, int h) { sobel5x5_4dir_opt(s, d, w, h, g_scratch); }
static void run5(const uint8_t* s, uint8_t* d, int w, int h) { sobel5x5_4dir_avx2(s, d, w, h); }

typedef struct {
    const char* label;     /* shown in the table */
    const char* prefix;    /* output file name = prefix_tag.png */
    kernel_fn   fn;
} Version;

static const Version versions[NV] = {
    { "1. 3x3 2-dir",              "sobel3x3",        run1 },
    { "2. 5x5 2-dir",              "sobel5x5",        run2 },
    { "3. 5x5 4-dir direct",       "sobel5x54dir",    run3 },
    { "4. 5x5 4-dir optimized C",  "sobel5x54diropt", run4 },
    { "5. 5x5 4-dir AVX2",         "sobelavx",        run5 }
};

/* returns the number of differing pixels, and the largest difference in *maxdiff */
static size_t compare(const uint8_t* a, const uint8_t* b, size_t n, int* maxdiff)
{
    size_t bad = 0;
    *maxdiff = 0;
    for (size_t i = 0; i < n; i++) {
        int d = abs((int)a[i] - (int)b[i]);
        if (d) bad++;
        if (d > *maxdiff) *maxdiff = d;
    }
    return bad;
}

int main(int argc, char** argv)
{
    const char* path = (argc > 1) ? argv[1] : "input.png";
    int runs = (argc > 2) ? atoi(argv[2]) : 20;
    if (runs < 1) runs = 1;
    const char* tag = (argc > 3) ? argv[3] : "1";   /* output files are named <version>_<tag>.png */

    /* ---- 1. load, grayscale ---- */
    int w = 0, h = 0, channels = 0;
    uint8_t* src = stbi_load(path, &w, &h, &channels, 1);     /* 1 = force grayscale */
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

    /* ---- 2. run once, save ---- */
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

    /* ---- 3. verify against the direct reference (version 3) ---- */
    printf("\nCorrectness (against version 3, the direct reference):\n");
    int all_ok = 1;
    for (int v = 3; v < NV; v++) {   /* optimized C and AVX2 */
        int maxdiff;
        size_t bad = compare(dst[2], dst[v], n, &maxdiff);
        if (bad) {
            all_ok = 0;
            printf("  %-24s MISMATCH: %zu of %zu pixels differ (max difference %d)\n",
                versions[v].label, bad, n, maxdiff);
        }
        else {
            printf("  %-24s identical (all %zu pixels)\n", versions[v].label, n);
        }
    }

    /* ---- 4. timing ---- */
    printf("\nTiming, %d run(s) each, kernel only:\n", runs);
    printf("  %-24s %10s %10s\n", "version", "avg (ms)", "min (ms)");
    double avg[NV] = { 0 }, best[NV] = { 0 };
    for (int v = 0; v < NV; v++) {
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
        printf("  %-24s %10.3f %10.3f\n", versions[v].label, avg[v], best[v]);
    }

    printf(all_ok ? "\nALL OK\n" : "\nCORRECTNESS CHECK FAILED\n");

    stbi_image_free(src);
    for (int v = 0; v < NV; v++) free(dst[v]);
    free(g_scratch);
    return all_ok ? 0 : 2;
}